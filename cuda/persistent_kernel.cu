// ============================================================
// OneLaunchLM — Persistent Megakernel
//
// Full autoregressive decoding in a SINGLE kernel launch.
// The device-side while loop generates tokens until EOS or max_tokens.
// Zero host roundtrips during generation.
//
// Supports:
//   - Greedy decoding (argmax)
//   - Stochastic sampling (temperature + top-k + top-p)
//
// Compiled with:
//   nvcc -arch=sm_75 -O3 persistent_kernel.cu -o persistent_kernel.so \
//        --shared -lcurand
// ============================================================

#include "utils.cuh"
#include "rmsnorm.cuh"
#include "vecmat.cuh"
#include "rope.cuh"
#include "attention.cuh"
#include "mlp.cuh"
#include "sampling.cuh"

// ============================================================
// Persistent Megakernel — Greedy Decoding
// ============================================================
extern "C" __global__ void onelaunch_generate_greedy(
    // Model weights
    const half* __restrict__ embed_table,       // [VOCAB_SIZE, HIDDEN_DIM]
    const half* __restrict__ layer_weights_all,  // [NUM_LAYERS * LAYER_WEIGHTS_SIZE]
    const half* __restrict__ final_norm_weight,  // [HIDDEN_DIM]
    const half* __restrict__ lm_head_weight,     // [HIDDEN_DIM, VOCAB_SIZE]

    // KV cache
    half* __restrict__ kv_cache,

    // Activation buffers
    half* __restrict__ act_half_buf,
    float* __restrict__ act_float_buf,

    // Scratch buffers
    float* __restrict__ rms_scale_buf,
    float* __restrict__ argmax_vals_buf,    // [num_blocks]
    int* __restrict__ argmax_idxs_buf,      // [num_blocks]

    // Grid barrier
    GridBarrier* __restrict__ barrier,

    // Token I/O
    int* __restrict__ token_buffer,         // [MAX_SEQ_LEN] — prompt + generated
    int* __restrict__ step,                 // Current position (scalar)
    int* __restrict__ eos_flag,             // EOS detected (scalar)
    int max_tokens,                         // Maximum tokens to generate
    int prompt_len,                         // Length of the prompt
    int num_blocks                          // Grid size
) {
    __shared__ float shared_buf[THREADS_PER_BLOCK / WARP_SIZE];

    ActivationBuffers act;
    init_activation_buffers(&act, act_half_buf, act_float_buf);

    GridBarrier* gb = barrier;
    const int NUM_BLOCKS = num_blocks;

    // ========================================
    // Prefill: process all prompt tokens
    // (Simple sequential approach for correctness)
    // ========================================
    for (int p = 0; p < prompt_len; p++) {
        int tok = token_buffer[p];

        // Embedding lookup
        {
            const half* embed_row = embed_table + (long long)tok * HIDDEN_DIM;
            int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
            int s = blockIdx.x * elems_per_block;
            int e = min(s + elems_per_block, HIDDEN_DIM);
            for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                act.hidden[i] = embed_row[i];
            }
        }
        BARRIER();

        // Transformer layers
        for (int L = 0; L < NUM_LAYERS; L++) {
            const half* lw = layer_weights_all + (long long)L * LAYER_WEIGHTS_SIZE;

            // Save residual
            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            // Input LayerNorm
            rmsnorm(act.hidden, lw + OFF_INPUT_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            // QKV projections
            vecmat(act.norm_out, lw + OFF_Q_PROJ, act.q,
                   HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_K_PROJ, act.k,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_V_PROJ, act.v,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            // RoPE
            apply_rope(act.q, act.k, p, NUM_BLOCKS);
            BARRIER();

            // Write KV cache
            kv_cache_write(kv_cache, act.k, act.v, L, p, NUM_BLOCKS);
            BARRIER();

            // GQA Attention
            gqa_attention(act.q, kv_cache, act.attn_scores, act.attn_out,
                          shared_buf, L, p + 1, NUM_BLOCKS);
            BARRIER();

            // Output projection + residual
            vecmat_residual(act.attn_out, lw + OFF_O_PROJ, act.residual, act.hidden,
                            HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            // Save residual for MLP
            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            // Post-attention LayerNorm
            rmsnorm(act.hidden, lw + OFF_POST_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            // SwiGLU MLP
            swiglu_mlp(act.norm_out, lw + OFF_GATE_PROJ, lw + OFF_UP_PROJ,
                       lw + OFF_DOWN_PROJ, act.gate_buf, act.up_buf,
                       act.residual, act.hidden, gb, NUM_BLOCKS);
            BARRIER();
        }

        // Only compute logits + argmax for the last prompt token
        // (to get the first generated token)
        // For earlier tokens, we just needed to fill the KV cache
    }

    // After prefill, compute logits from last prompt token's hidden state
    // Final RMSNorm
    rmsnorm(act.hidden, final_norm_weight, act.norm_out,
            rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
    BARRIER();

    // LM Head
    vecmat_logits(act.norm_out, lm_head_weight, act.logits, NUM_BLOCKS, shared_buf);
    BARRIER();

    // Argmax for first generated token
    block_argmax_logits(act.logits, argmax_vals_buf, argmax_idxs_buf,
                        shared_buf, NUM_BLOCKS);
    BARRIER();

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int next_tok = final_argmax(argmax_vals_buf, argmax_idxs_buf, NUM_BLOCKS);
        token_buffer[prompt_len] = next_tok;
        *step = prompt_len;
        if (next_tok == EOS_TOKEN_ID) *eos_flag = 1;
    }
    BARRIER();

    // ========================================
    // Autoregressive Decoding Loop
    // ========================================
    while (*step < max_tokens - 1 && !(*eos_flag)) {
        int cur_pos = *step;
        int tok = token_buffer[cur_pos];

        // Embedding lookup
        {
            const half* embed_row = embed_table + (long long)tok * HIDDEN_DIM;
            int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
            int s = blockIdx.x * elems_per_block;
            int e = min(s + elems_per_block, HIDDEN_DIM);
            for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                act.hidden[i] = embed_row[i];
            }
        }
        BARRIER();

        // Transformer layers
        for (int L = 0; L < NUM_LAYERS; L++) {
            const half* lw = layer_weights_all + (long long)L * LAYER_WEIGHTS_SIZE;

            // Save residual
            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            // Input LayerNorm
            rmsnorm(act.hidden, lw + OFF_INPUT_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            // QKV
            vecmat(act.norm_out, lw + OFF_Q_PROJ, act.q,
                   HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_K_PROJ, act.k,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_V_PROJ, act.v,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            // RoPE
            apply_rope(act.q, act.k, cur_pos, NUM_BLOCKS);
            BARRIER();

            // Write KV cache
            kv_cache_write(kv_cache, act.k, act.v, L, cur_pos, NUM_BLOCKS);
            BARRIER();

            // GQA Attention
            gqa_attention(act.q, kv_cache, act.attn_scores, act.attn_out,
                          shared_buf, L, cur_pos + 1, NUM_BLOCKS);
            BARRIER();

            // Output projection + residual
            vecmat_residual(act.attn_out, lw + OFF_O_PROJ, act.residual, act.hidden,
                            HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            // Save residual for MLP
            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            // Post-attention LayerNorm
            rmsnorm(act.hidden, lw + OFF_POST_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            // SwiGLU MLP
            swiglu_mlp(act.norm_out, lw + OFF_GATE_PROJ, lw + OFF_UP_PROJ,
                       lw + OFF_DOWN_PROJ, act.gate_buf, act.up_buf,
                       act.residual, act.hidden, gb, NUM_BLOCKS);
            BARRIER();
        }

        // Final RMSNorm
        rmsnorm(act.hidden, final_norm_weight, act.norm_out,
                rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
        BARRIER();

        // LM Head
        vecmat_logits(act.norm_out, lm_head_weight, act.logits, NUM_BLOCKS, shared_buf);
        BARRIER();

        // Greedy argmax
        block_argmax_logits(act.logits, argmax_vals_buf, argmax_idxs_buf,
                            shared_buf, NUM_BLOCKS);
        BARRIER();

        if (blockIdx.x == 0 && threadIdx.x == 0) {
            int next_tok = final_argmax(argmax_vals_buf, argmax_idxs_buf, NUM_BLOCKS);
            token_buffer[cur_pos + 1] = next_tok;
            if (next_tok == EOS_TOKEN_ID) {
                *eos_flag = 1;
            }
            atomicAdd(step, 1);
        }
        BARRIER();
    }
}

// ============================================================
// Persistent Megakernel — Stochastic Sampling
// Same structure but with temperature + top-k + top-p sampling
// ============================================================
extern "C" __global__ void onelaunch_generate_sample(
    // Model weights
    const half* __restrict__ embed_table,
    const half* __restrict__ layer_weights_all,
    const half* __restrict__ final_norm_weight,
    const half* __restrict__ lm_head_weight,

    // KV cache
    half* __restrict__ kv_cache,

    // Activation buffers
    half* __restrict__ act_half_buf,
    float* __restrict__ act_float_buf,

    // Scratch buffers
    float* __restrict__ rms_scale_buf,
    float* __restrict__ argmax_vals_buf,
    int* __restrict__ argmax_idxs_buf,

    // Sampling scratch
    float* __restrict__ softmax_max_buf,    // scalar
    float* __restrict__ softmax_sum_buf,    // scalar
    float* __restrict__ topk_scratch_buf,   // scalar

    // Grid barrier
    GridBarrier* __restrict__ barrier,

    // Token I/O
    int* __restrict__ token_buffer,
    int* __restrict__ step,
    int* __restrict__ eos_flag,
    int max_tokens,
    int prompt_len,
    int num_blocks,

    // Sampling parameters
    float temperature,
    int top_k,
    float top_p,
    unsigned long long rng_seed
) {
    __shared__ float shared_buf[THREADS_PER_BLOCK / WARP_SIZE];
    __shared__ curandState rng_state;

    ActivationBuffers act;
    init_activation_buffers(&act, act_half_buf, act_float_buf);

    GridBarrier* gb = barrier;
    const int NUM_BLOCKS = num_blocks;

    // Initialize RNG
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        curand_init(rng_seed, 0, 0, &rng_state);
        // Initialize softmax buffers
        *softmax_max_buf = __int_as_float(0xff800000); // -inf
        *softmax_sum_buf = 0.0f;
        *topk_scratch_buf = 0.0f;
    }
    BARRIER();

    // ========================================
    // Prefill (same as greedy)
    // ========================================
    for (int p = 0; p < prompt_len; p++) {
        int tok = token_buffer[p];

        {
            const half* embed_row = embed_table + (long long)tok * HIDDEN_DIM;
            int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
            int s = blockIdx.x * elems_per_block;
            int e = min(s + elems_per_block, HIDDEN_DIM);
            for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                act.hidden[i] = embed_row[i];
            }
        }
        BARRIER();

        for (int L = 0; L < NUM_LAYERS; L++) {
            const half* lw = layer_weights_all + (long long)L * LAYER_WEIGHTS_SIZE;

            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            rmsnorm(act.hidden, lw + OFF_INPUT_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            vecmat(act.norm_out, lw + OFF_Q_PROJ, act.q,
                   HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_K_PROJ, act.k,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_V_PROJ, act.v,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            apply_rope(act.q, act.k, p, NUM_BLOCKS);
            BARRIER();

            kv_cache_write(kv_cache, act.k, act.v, L, p, NUM_BLOCKS);
            BARRIER();

            gqa_attention(act.q, kv_cache, act.attn_scores, act.attn_out,
                          shared_buf, L, p + 1, NUM_BLOCKS);
            BARRIER();

            vecmat_residual(act.attn_out, lw + OFF_O_PROJ, act.residual, act.hidden,
                            HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            rmsnorm(act.hidden, lw + OFF_POST_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            swiglu_mlp(act.norm_out, lw + OFF_GATE_PROJ, lw + OFF_UP_PROJ,
                       lw + OFF_DOWN_PROJ, act.gate_buf, act.up_buf,
                       act.residual, act.hidden, gb, NUM_BLOCKS);
            BARRIER();
        }
    }

    // Logits from last prefill token
    rmsnorm(act.hidden, final_norm_weight, act.norm_out,
            rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
    BARRIER();

    vecmat_logits(act.norm_out, lm_head_weight, act.logits, NUM_BLOCKS, shared_buf);
    BARRIER();

    // Sample first token
    apply_temperature(act.logits, temperature, NUM_BLOCKS);
    BARRIER();

    compute_softmax(act.logits, shared_buf, softmax_max_buf, softmax_sum_buf,
                    gb, NUM_BLOCKS);
    BARRIER();

    if (top_k > 0) {
        topk_filter(act.logits, shared_buf, topk_scratch_buf, top_k, gb, NUM_BLOCKS);
        BARRIER();
    }

    if (top_p < 1.0f) {
        topp_filter(act.logits, shared_buf, topk_scratch_buf, top_p, gb, NUM_BLOCKS);
        BARRIER();
    }

    {
        int sampled = sample_from_probs(act.logits, &rng_state, shared_buf,
                                         softmax_sum_buf, gb, NUM_BLOCKS);
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            token_buffer[prompt_len] = sampled;
            *step = prompt_len;
            if (sampled == EOS_TOKEN_ID) *eos_flag = 1;
        }
    }
    BARRIER();

    // ========================================
    // Autoregressive Decoding Loop with Sampling
    // ========================================
    while (*step < max_tokens - 1 && !(*eos_flag)) {
        int cur_pos = *step;
        int tok = token_buffer[cur_pos];

        // Embedding
        {
            const half* embed_row = embed_table + (long long)tok * HIDDEN_DIM;
            int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
            int s = blockIdx.x * elems_per_block;
            int e = min(s + elems_per_block, HIDDEN_DIM);
            for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                act.hidden[i] = embed_row[i];
            }
        }
        BARRIER();

        // Transformer layers
        for (int L = 0; L < NUM_LAYERS; L++) {
            const half* lw = layer_weights_all + (long long)L * LAYER_WEIGHTS_SIZE;

            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            rmsnorm(act.hidden, lw + OFF_INPUT_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            vecmat(act.norm_out, lw + OFF_Q_PROJ, act.q,
                   HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_K_PROJ, act.k,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();
            vecmat(act.norm_out, lw + OFF_V_PROJ, act.v,
                   HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            apply_rope(act.q, act.k, cur_pos, NUM_BLOCKS);
            BARRIER();

            kv_cache_write(kv_cache, act.k, act.v, L, cur_pos, NUM_BLOCKS);
            BARRIER();

            gqa_attention(act.q, kv_cache, act.attn_scores, act.attn_out,
                          shared_buf, L, cur_pos + 1, NUM_BLOCKS);
            BARRIER();

            vecmat_residual(act.attn_out, lw + OFF_O_PROJ, act.residual, act.hidden,
                            HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
            BARRIER();

            {
                int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
                int s = blockIdx.x * elems_per_block;
                int e = min(s + elems_per_block, HIDDEN_DIM);
                for (int i = s + threadIdx.x; i < e; i += blockDim.x) {
                    act.residual[i] = act.hidden[i];
                }
            }
            BARRIER();

            rmsnorm(act.hidden, lw + OFF_POST_LN, act.norm_out,
                    rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
            BARRIER();

            swiglu_mlp(act.norm_out, lw + OFF_GATE_PROJ, lw + OFF_UP_PROJ,
                       lw + OFF_DOWN_PROJ, act.gate_buf, act.up_buf,
                       act.residual, act.hidden, gb, NUM_BLOCKS);
            BARRIER();
        }

        // Final norm + LM head
        rmsnorm(act.hidden, final_norm_weight, act.norm_out,
                rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
        BARRIER();

        vecmat_logits(act.norm_out, lm_head_weight, act.logits, NUM_BLOCKS, shared_buf);
        BARRIER();

        // Sampling pipeline
        apply_temperature(act.logits, temperature, NUM_BLOCKS);
        BARRIER();

        compute_softmax(act.logits, shared_buf, softmax_max_buf, softmax_sum_buf,
                        gb, NUM_BLOCKS);
        BARRIER();

        if (top_k > 0) {
            topk_filter(act.logits, shared_buf, topk_scratch_buf, top_k, gb, NUM_BLOCKS);
            BARRIER();
        }

        if (top_p < 1.0f) {
            topp_filter(act.logits, shared_buf, topk_scratch_buf, top_p, gb, NUM_BLOCKS);
            BARRIER();
        }

        {
            int sampled = sample_from_probs(act.logits, &rng_state, shared_buf,
                                             softmax_sum_buf, gb, NUM_BLOCKS);
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                token_buffer[cur_pos + 1] = sampled;
                if (sampled == EOS_TOKEN_ID) {
                    *eos_flag = 1;
                }
                atomicAdd(step, 1);
            }
        }
        BARRIER();
    }
}
