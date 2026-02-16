#pragma once

#include "utils.cuh"

// ============================================================
// Grouped-Query Attention (GQA) with KV Cache
//
// Qwen3-0.6B: 16 Q heads, 8 KV heads (GQA ratio 2:1)
// Each pair of Q heads shares one KV head.
//
// For decoding (single new token at position `pos`):
// 1. Write new K, V to KV cache at position `pos`
// 2. For each Q head:
//    a. Compute attention scores: Q[h] · K_cache[kv_h, 0:pos+1]^T / sqrt(HEAD_DIM)
//    b. Softmax over scores
//    c. Weighted sum of V_cache[kv_h, 0:pos+1]
// 3. Concatenate all head outputs → attention output [HIDDEN_DIM]
// ============================================================

// Write K and V vectors into the KV cache at the current position
__device__ void kv_cache_write(
    half* __restrict__ kv_cache,
    const half* __restrict__ k_vec,   // [NUM_KV_HEADS * HEAD_DIM]
    const half* __restrict__ v_vec,   // [NUM_KV_HEADS * HEAD_DIM]
    int layer,
    int pos,
    int num_blocks
) {
    int total_kv_elems = NUM_KV_HEADS * HEAD_DIM;  // 512
    int elems_per_block = (total_kv_elems + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * elems_per_block;
    int end = min(start + elems_per_block, total_kv_elems);

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        kv_cache_k(kv_cache, layer, pos)[i] = k_vec[i];
        kv_cache_v(kv_cache, layer, pos)[i] = v_vec[i];
    }
}

// ============================================================
// Single-head attention computation
// Computes attention for one Q head against its corresponding KV head
//
// attn_scores: temporary buffer for scores [seq_len]
// output: where to write the HEAD_DIM result
// ============================================================
__device__ void single_head_attention(
    const half* __restrict__ q_head,       // [HEAD_DIM] — query for this head
    const half* __restrict__ kv_cache_ptr, // full KV cache
    float* __restrict__ attn_scores,       // [MAX_SEQ_LEN] temp buffer
    half* __restrict__ output,             // [HEAD_DIM] output
    float* __restrict__ shared_buf,        // for reductions
    int layer,
    int kv_head_idx,                       // which KV head to use
    int seq_len                            // positions 0..seq_len-1 are valid
) {
    float scale = 1.0f / sqrtf((float)HEAD_DIM);

    // --- Compute attention scores ---
    // score[t] = dot(q_head, K_cache[kv_head, t]) * scale
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        const half* k_t = kv_cache_k(kv_cache_ptr, layer, t) + kv_head_idx * HEAD_DIM;
        float dot = 0.0f;
        for (int d = 0; d < HEAD_DIM; d++) {
            dot += h2f(q_head[d]) * h2f(k_t[d]);
        }
        attn_scores[t] = dot * scale;
    }
    __syncthreads();

    // --- Causal masking is implicit: we only have positions 0..seq_len-1 ---

    // --- Online softmax ---
    // Step 1: Find max for numerical stability
    float local_max = -INFINITY;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        local_max = fmaxf(local_max, attn_scores[t]);
    }
    float global_max = block_reduce_max(local_max, shared_buf);
    // Broadcast max to all threads
    __shared__ float s_max;
    if (threadIdx.x == 0) s_max = global_max;
    __syncthreads();
    global_max = s_max;

    // Step 2: Compute exp(score - max) and sum
    float local_sum = 0.0f;
    for (int t = threadIdx.x; t < seq_len; t += blockDim.x) {
        float e = expf(attn_scores[t] - global_max);
        attn_scores[t] = e;
        local_sum += e;
    }
    float total_sum = block_reduce_sum(local_sum, shared_buf);
    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = total_sum;
    __syncthreads();
    float inv_sum = 1.0f / s_sum;

    // Step 3: Normalize (optional — we can fold into weighted sum)
    // Actually let's just use inv_sum in the weighted sum

    // --- Weighted sum of V ---
    // output[d] = sum_t(attn_scores[t] * V_cache[kv_head, t, d]) * inv_sum
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            const half* v_t = kv_cache_v(kv_cache_ptr, layer, t) + kv_head_idx * HEAD_DIM;
            acc += attn_scores[t] * h2f(v_t[d]);
        }
        output[d] = f2h(acc * inv_sum);
    }
    __syncthreads();
}

// ============================================================
// Full GQA attention: distribute Q heads across blocks
//
// Each block processes one or more Q heads.
// The KV head used is: kv_head = q_head / GQA_RATIO
// ============================================================
__device__ void gqa_attention(
    const half* __restrict__ q,            // [NUM_Q_HEADS * HEAD_DIM]
    half* __restrict__ kv_cache_ptr,       // full KV cache
    float* __restrict__ attn_score_buf,    // [NUM_Q_HEADS * MAX_SEQ_LEN]
    half* __restrict__ attn_out,           // [HIDDEN_DIM] output
    float* __restrict__ shared_buf,
    int layer,
    int seq_len,                           // current sequence length (pos + 1)
    int num_blocks
) {
    // Distribute Q heads across blocks
    int heads_per_block = (NUM_Q_HEADS + num_blocks - 1) / num_blocks;
    int head_start = blockIdx.x * heads_per_block;
    int head_end = min(head_start + heads_per_block, NUM_Q_HEADS);

    for (int qh = head_start; qh < head_end; qh++) {
        int kv_h = qh / GQA_RATIO;

        single_head_attention(
            q + qh * HEAD_DIM,
            kv_cache_ptr,
            attn_score_buf + qh * MAX_SEQ_LEN,
            attn_out + qh * HEAD_DIM,
            shared_buf,
            layer,
            kv_h,
            seq_len
        );
    }
}
