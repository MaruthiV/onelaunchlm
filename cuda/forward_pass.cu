// ============================================================
// OneLaunchLM — Single Forward Pass Kernel
//
// Runs one complete Qwen3-0.6B forward pass (embedding → logits)
// in a single kernel launch. No persistent loop — this is the
// building block for Phase 3.
//
// Input: token ID at current position
// Output: float logits over vocabulary
//
// Compiled with: nvcc -arch=sm_75 -O3 forward_pass.cu -o forward_pass.so --shared
// ============================================================

#include "utils.cuh"
#include "rmsnorm.cuh"
#include "vecmat.cuh"
#include "rope.cuh"
#include "attention.cuh"
#include "mlp.cuh"

// ============================================================
// Main Forward Pass Kernel
// ============================================================
extern "C" __global__ void forward_pass(
    // Model weights
    const half* __restrict__ embed_table,      // [VOCAB_SIZE, HIDDEN_DIM]
    const half* __restrict__ layer_weights_all, // [NUM_LAYERS * LAYER_WEIGHTS_SIZE]
    const half* __restrict__ final_norm_weight, // [HIDDEN_DIM]
    const half* __restrict__ lm_head_weight,    // [HIDDEN_DIM, VOCAB_SIZE]

    // KV cache (read/write)
    half* __restrict__ kv_cache,               // [NUM_LAYERS, 2, MAX_SEQ_LEN, NUM_KV_HEADS, HEAD_DIM]

    // Activation buffers (pre-allocated)
    half* __restrict__ act_half_buf,           // Half-precision activation buffer
    float* __restrict__ act_float_buf,         // Float activation buffer (logits + attn scores)

    // Scratch buffers for reductions
    float* __restrict__ rms_scale_buf,         // [1] — scalar for RMSNorm
    float* __restrict__ argmax_vals_buf,       // [NUM_BLOCKS_MAX]
    int* __restrict__ argmax_idxs_buf,         // [NUM_BLOCKS_MAX]

    // Grid barrier
    GridBarrier* __restrict__ barrier,

    // Input/output
    int input_token,                           // Current token ID
    int pos,                                   // Current position in sequence
    int num_blocks                             // Number of blocks in grid
) {
    // Shared memory for block-level reductions
    __shared__ float shared_buf[THREADS_PER_BLOCK / WARP_SIZE];

    // Initialize activation buffer pointers
    ActivationBuffers act;
    init_activation_buffers(&act, act_half_buf, act_float_buf);

    GridBarrier* gb = barrier;
    const int NUM_BLOCKS = num_blocks;

    // ========================================
    // Step 1: Embedding Lookup
    // ========================================
    {
        const half* embed_row = embed_table + (long long)input_token * HIDDEN_DIM;
        int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
        int start = blockIdx.x * elems_per_block;
        int end = min(start + elems_per_block, HIDDEN_DIM);

        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            act.hidden[i] = embed_row[i];
        }
    }
    BARRIER();

    // ========================================
    // Step 2: Transformer Layers (0..27)
    // ========================================
    for (int L = 0; L < NUM_LAYERS; L++) {
        const half* lw = layer_weights_all + (long long)L * LAYER_WEIGHTS_SIZE;

        // --- Save residual ---
        {
            int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
            int start = blockIdx.x * elems_per_block;
            int end = min(start + elems_per_block, HIDDEN_DIM);
            for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
                act.residual[i] = act.hidden[i];
            }
        }
        BARRIER();

        // --- Input LayerNorm ---
        rmsnorm(act.hidden, lw + OFF_INPUT_LN, act.norm_out,
                rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
        BARRIER();

        // --- Q, K, V Projections ---
        vecmat(act.norm_out, lw + OFF_Q_PROJ, act.q,
               HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
        BARRIER();

        vecmat(act.norm_out, lw + OFF_K_PROJ, act.k,
               HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
        BARRIER();

        vecmat(act.norm_out, lw + OFF_V_PROJ, act.v,
               HIDDEN_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_BLOCKS, shared_buf);
        BARRIER();

        // --- RoPE on Q and K ---
        apply_rope(act.q, act.k, pos, NUM_BLOCKS);
        BARRIER();

        // --- Write K, V to cache ---
        kv_cache_write(kv_cache, act.k, act.v, L, pos, NUM_BLOCKS);
        BARRIER();

        // --- GQA Attention ---
        gqa_attention(act.q, kv_cache, act.attn_scores, act.attn_out,
                      shared_buf, L, pos + 1, NUM_BLOCKS);
        BARRIER();

        // --- Output projection + residual ---
        vecmat_residual(act.attn_out, lw + OFF_O_PROJ, act.residual, act.hidden,
                        HIDDEN_DIM, HIDDEN_DIM, NUM_BLOCKS, shared_buf);
        BARRIER();

        // --- Save residual for MLP ---
        {
            int elems_per_block = (HIDDEN_DIM + NUM_BLOCKS - 1) / NUM_BLOCKS;
            int start = blockIdx.x * elems_per_block;
            int end = min(start + elems_per_block, HIDDEN_DIM);
            for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
                act.residual[i] = act.hidden[i];
            }
        }
        BARRIER();

        // --- Post-attention LayerNorm ---
        rmsnorm(act.hidden, lw + OFF_POST_LN, act.norm_out,
                rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
        BARRIER();

        // --- SwiGLU MLP ---
        swiglu_mlp(act.norm_out, lw + OFF_GATE_PROJ, lw + OFF_UP_PROJ,
                   lw + OFF_DOWN_PROJ, act.gate_buf, act.up_buf,
                   act.residual, act.hidden, gb, NUM_BLOCKS);
        BARRIER();
    }

    // ========================================
    // Step 3: Final RMSNorm
    // ========================================
    rmsnorm(act.hidden, final_norm_weight, act.norm_out,
            rms_scale_buf, shared_buf, gb, NUM_BLOCKS);
    BARRIER();

    // ========================================
    // Step 4: LM Head — project to vocabulary logits
    // ========================================
    vecmat_logits(act.norm_out, lm_head_weight, act.logits, NUM_BLOCKS, shared_buf);
    BARRIER();

    // Logits are now in act.logits (float), ready for argmax/sampling on host
}

// ============================================================
// Convenience kernel for argmax after forward pass
// Can be launched separately or integrated into persistent kernel
// ============================================================
extern "C" __global__ void argmax_kernel(
    const float* __restrict__ logits,
    int* __restrict__ result,
    int vocab_size
) {
    __shared__ float s_vals[32];
    __shared__ int s_idxs[32];

    float best_val = -INFINITY;
    int best_idx = 0;

    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }

    // Warp reduction
    warp_reduce_argmax(best_val, best_idx);

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    if (lane == 0) {
        s_vals[warp_id] = best_val;
        s_idxs[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        best_val = (lane < num_warps) ? s_vals[lane] : -INFINITY;
        best_idx = (lane < num_warps) ? s_idxs[lane] : 0;
        warp_reduce_argmax(best_val, best_idx);
        if (lane == 0) {
            *result = best_idx;
        }
    }
}
