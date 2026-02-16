#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

// ============================================================
// OneLaunchLM — Utility Header
// Grid sync, memory helpers, constants for Qwen3-0.6B
// ============================================================

// --- Qwen3-0.6B Model Constants ---
#define HIDDEN_DIM       1024
#define INTERMEDIATE_DIM 3072    // SwiGLU: 3072 (gate/up), 3072 (down)
#define NUM_LAYERS       28
#define NUM_Q_HEADS      16
#define NUM_KV_HEADS     8
#define HEAD_DIM         64      // HIDDEN_DIM / NUM_Q_HEADS
#define GQA_RATIO        2       // NUM_Q_HEADS / NUM_KV_HEADS
#define VOCAB_SIZE       151936  // Qwen3-0.6B actual vocab size
#define RMS_EPS          1e-6f
#define ROPE_THETA       1000000.0f  // Qwen3 uses 1M base

// --- Kernel Launch Constants ---
#define THREADS_PER_BLOCK 256
#define MAX_SEQ_LEN       2048
#define WARP_SIZE         32

// --- EOS Token ---
#define EOS_TOKEN_ID      151645  // Qwen3 <|endoftext|>

// ============================================================
// Grid-wide Barrier using Atomics
// Compatible with sm_75 (T4) and sm_80 (A100)
//
// Uses a sense-reversing barrier:
//   - Each barrier invocation toggles a "sense" bit
//   - Last block to arrive flips the global sense
//   - All other blocks spin until they see the flipped sense
//
// Requirements:
//   - barrier_counter must be initialized to 0
//   - barrier_sense must be initialized to 0
//   - All blocks in the grid must participate
// ============================================================

struct GridBarrier {
    int counter;
    int sense;
};

__device__ __forceinline__ void grid_barrier(
    GridBarrier* barrier,
    int num_blocks
) {
    __syncthreads();  // Ensure all threads in block are ready

    if (threadIdx.x == 0) {
        // Thread-fence to ensure all prior global writes are visible
        __threadfence();

        // Each block's thread-0 atomically increments the counter
        int old = atomicAdd(&barrier->counter, 1);

        if (old == num_blocks - 1) {
            // Last block to arrive: reset counter and flip sense
            barrier->counter = 0;
            __threadfence();
            atomicExch(&barrier->sense, 1 - atomicAdd(&barrier->sense, 0));
        } else {
            // Not the last block: spin until sense flips
            // We detect the flip by checking if sense changed
            int expected = atomicAdd(&barrier->sense, 0);
            while (atomicAdd(&barrier->sense, 0) == expected) {
                // spin
            }
        }
    }

    __syncthreads();  // Ensure all threads in block see the barrier completion
}

// Simplified barrier macro — requires `gb` and `NUM_BLOCKS` in scope
#define BARRIER() grid_barrier(gb, NUM_BLOCKS)

// ============================================================
// Half-precision Utility Functions
// ============================================================

// Convert half to float
__device__ __forceinline__ float h2f(half x) {
    return __half2float(x);
}

// Convert float to half
__device__ __forceinline__ half f2h(float x) {
    return __float2half(x);
}

// ============================================================
// Warp-level Reduction Primitives
// ============================================================

// Warp-level sum reduction
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// Warp-level max reduction
__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

// Warp-level argmax reduction (returns index of max)
__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xffffffff, val, offset);
        int other_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (other_val > val) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// ============================================================
// Block-level Reduction using Shared Memory
// ============================================================

// Block-level sum reduction (threads_per_block must be multiple of WARP_SIZE)
__device__ __forceinline__ float block_reduce_sum(float val, float* shared_buf) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared_buf[warp_id] = val;
    }
    __syncthreads();

    // First warp reduces across warps
    if (warp_id == 0) {
        val = (lane < num_warps) ? shared_buf[lane] : 0.0f;
        val = warp_reduce_sum(val);
    }
    __syncthreads();

    return val;  // Only thread 0 has the correct result
}

// Block-level max reduction
__device__ __forceinline__ float block_reduce_max(float val, float* shared_buf) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared_buf[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        val = (lane < num_warps) ? shared_buf[lane] : -INFINITY;
        val = warp_reduce_max(val);
    }
    __syncthreads();

    return val;
}

// ============================================================
// Weight Offset Calculation Helpers
// Per-layer weight layout in the flat buffer:
//   0: q_proj  [HIDDEN_DIM, HIDDEN_DIM]         = 1024*1024
//   1: k_proj  [HIDDEN_DIM, NUM_KV_HEADS*HEAD_DIM] = 1024*512
//   2: v_proj  [HIDDEN_DIM, NUM_KV_HEADS*HEAD_DIM] = 1024*512
//   3: o_proj  [HIDDEN_DIM, HIDDEN_DIM]         = 1024*1024
//   4: gate_proj [HIDDEN_DIM, INTERMEDIATE_DIM]  = 1024*3072
//   5: up_proj   [HIDDEN_DIM, INTERMEDIATE_DIM]  = 1024*3072
//   6: down_proj [INTERMEDIATE_DIM, HIDDEN_DIM]  = 3072*1024
//   7: input_layernorm  [HIDDEN_DIM]             = 1024
//   8: post_attention_layernorm [HIDDEN_DIM]     = 1024
//
// Total per layer (in half elements):
//   1024*1024 + 1024*512 + 1024*512 + 1024*1024
//   + 1024*3072 + 1024*3072 + 3072*1024
//   + 1024 + 1024
//   = 1048576 + 524288 + 524288 + 1048576
//   + 3145728 + 3145728 + 3145728
//   + 1024 + 1024
//   = 12,584,960 half elements per layer
// ============================================================

#define LAYER_Q_PROJ_SIZE    (HIDDEN_DIM * HIDDEN_DIM)             // 1048576
#define LAYER_K_PROJ_SIZE    (HIDDEN_DIM * NUM_KV_HEADS * HEAD_DIM) // 524288
#define LAYER_V_PROJ_SIZE    (HIDDEN_DIM * NUM_KV_HEADS * HEAD_DIM) // 524288
#define LAYER_O_PROJ_SIZE    (HIDDEN_DIM * HIDDEN_DIM)             // 1048576
#define LAYER_GATE_PROJ_SIZE (HIDDEN_DIM * INTERMEDIATE_DIM)       // 3145728
#define LAYER_UP_PROJ_SIZE   (HIDDEN_DIM * INTERMEDIATE_DIM)       // 3145728
#define LAYER_DOWN_PROJ_SIZE (INTERMEDIATE_DIM * HIDDEN_DIM)       // 3145728
#define LAYER_NORM_SIZE      HIDDEN_DIM                            // 1024

#define LAYER_WEIGHTS_SIZE ( \
    LAYER_Q_PROJ_SIZE + LAYER_K_PROJ_SIZE + LAYER_V_PROJ_SIZE + LAYER_O_PROJ_SIZE + \
    LAYER_GATE_PROJ_SIZE + LAYER_UP_PROJ_SIZE + LAYER_DOWN_PROJ_SIZE + \
    LAYER_NORM_SIZE + LAYER_NORM_SIZE \
)

// Get pointer to a specific layer's weights within the flat weight buffer
__device__ __forceinline__ half* layer_weights(half* all_weights, int layer) {
    return all_weights + (long long)layer * LAYER_WEIGHTS_SIZE;
}

// Offsets within a layer's weight block
#define OFF_Q_PROJ    0
#define OFF_K_PROJ    (OFF_Q_PROJ + LAYER_Q_PROJ_SIZE)
#define OFF_V_PROJ    (OFF_K_PROJ + LAYER_K_PROJ_SIZE)
#define OFF_O_PROJ    (OFF_V_PROJ + LAYER_V_PROJ_SIZE)
#define OFF_GATE_PROJ (OFF_O_PROJ + LAYER_O_PROJ_SIZE)
#define OFF_UP_PROJ   (OFF_GATE_PROJ + LAYER_GATE_PROJ_SIZE)
#define OFF_DOWN_PROJ (OFF_UP_PROJ + LAYER_UP_PROJ_SIZE)
#define OFF_INPUT_LN  (OFF_DOWN_PROJ + LAYER_DOWN_PROJ_SIZE)
#define OFF_POST_LN   (OFF_INPUT_LN + LAYER_NORM_SIZE)

// ============================================================
// KV Cache Layout
// Shape: [NUM_LAYERS, 2, MAX_SEQ_LEN, NUM_KV_HEADS, HEAD_DIM]
// The '2' dimension is for K (index 0) and V (index 1)
// ============================================================

#define KV_LAYER_SIZE  (2 * MAX_SEQ_LEN * NUM_KV_HEADS * HEAD_DIM)
#define KV_SEQ_STRIDE  (NUM_KV_HEADS * HEAD_DIM)

__device__ __forceinline__ half* kv_cache_k(half* kv_cache, int layer, int pos) {
    return kv_cache + (long long)layer * KV_LAYER_SIZE + pos * KV_SEQ_STRIDE;
}

__device__ __forceinline__ half* kv_cache_v(half* kv_cache, int layer, int pos) {
    return kv_cache + (long long)layer * KV_LAYER_SIZE + MAX_SEQ_LEN * KV_SEQ_STRIDE + pos * KV_SEQ_STRIDE;
}

// ============================================================
// Activation Buffer Layout
// All intermediate activations are stored in a pre-allocated buffer.
// Since batch=1, we reuse buffers across layers.
// ============================================================

struct ActivationBuffers {
    half* hidden;        // [HIDDEN_DIM]           - current hidden state
    half* residual;      // [HIDDEN_DIM]           - residual connection
    half* norm_out;      // [HIDDEN_DIM]           - RMSNorm output
    half* q;             // [NUM_Q_HEADS * HEAD_DIM] = [HIDDEN_DIM]
    half* k;             // [NUM_KV_HEADS * HEAD_DIM] = [512]
    half* v;             // [NUM_KV_HEADS * HEAD_DIM] = [512]
    half* attn_out;      // [HIDDEN_DIM]
    half* gate_buf;      // [INTERMEDIATE_DIM]
    half* up_buf;        // [INTERMEDIATE_DIM]
    half* down_buf;      // [HIDDEN_DIM]
    float* logits;       // [VOCAB_SIZE] — float for numerical stability
    float* attn_scores;  // [NUM_Q_HEADS * MAX_SEQ_LEN] — attention weights
};

// Total activation memory needed (in bytes):
// 10 * HIDDEN_DIM * 2 + 2 * INTERMEDIATE_DIM * 2 + VOCAB_SIZE * 4 + NUM_Q_HEADS * MAX_SEQ_LEN * 4
// ≈ 20KB + 12KB + 608KB + 128KB ≈ 768KB

__device__ __forceinline__ void init_activation_buffers(
    ActivationBuffers* act, half* base_ptr, float* float_base_ptr
) {
    int offset = 0;
    act->hidden    = base_ptr + offset; offset += HIDDEN_DIM;
    act->residual  = base_ptr + offset; offset += HIDDEN_DIM;
    act->norm_out  = base_ptr + offset; offset += HIDDEN_DIM;
    act->q         = base_ptr + offset; offset += HIDDEN_DIM;           // NUM_Q_HEADS * HEAD_DIM
    act->k         = base_ptr + offset; offset += NUM_KV_HEADS * HEAD_DIM;
    act->v         = base_ptr + offset; offset += NUM_KV_HEADS * HEAD_DIM;
    act->attn_out  = base_ptr + offset; offset += HIDDEN_DIM;
    act->gate_buf  = base_ptr + offset; offset += INTERMEDIATE_DIM;
    act->up_buf    = base_ptr + offset; offset += INTERMEDIATE_DIM;
    act->down_buf  = base_ptr + offset; offset += HIDDEN_DIM;
    // Float buffers
    act->logits      = float_base_ptr;
    act->attn_scores = float_base_ptr + VOCAB_SIZE;
}

#define HALF_ACT_BUF_SIZE (5 * HIDDEN_DIM + 2 * NUM_KV_HEADS * HEAD_DIM + 2 * INTERMEDIATE_DIM)
#define FLOAT_ACT_BUF_SIZE (VOCAB_SIZE + NUM_Q_HEADS * MAX_SEQ_LEN)
