#pragma once

#include "utils.cuh"
#include <curand_kernel.h>

// ============================================================
// Sampling Strategies for Token Selection
//
// 1. Greedy (argmax) — deterministic, used in Phase 3
// 2. Top-K + Top-P rejection sampling — stochastic, used in Phase 4
//
// All operations work on float logits [VOCAB_SIZE] in global memory.
// ============================================================

// ============================================================
// Greedy Argmax
// Parallel reduction across all blocks to find the token with
// the highest logit value.
// ============================================================

// Per-block argmax: each block finds the best token in its chunk
// Writes to global argmax_val[blockIdx.x] and argmax_idx[blockIdx.x]
__device__ void block_argmax_logits(
    const float* __restrict__ logits,   // [VOCAB_SIZE]
    float* __restrict__ argmax_vals,    // [num_blocks] — per-block max values
    int* __restrict__ argmax_idxs,      // [num_blocks] — per-block max indices
    float* __restrict__ shared_buf,
    int num_blocks
) {
    int chunk = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, VOCAB_SIZE);

    float best_val = -INFINITY;
    int best_idx = start;

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    // Warp-level argmax
    warp_reduce_argmax(best_val, best_idx);

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    int num_warps = blockDim.x / WARP_SIZE;

    // Store warp winners in shared memory
    __shared__ float s_vals[32];   // max 32 warps
    __shared__ int s_idxs[32];

    if (lane == 0) {
        s_vals[warp_id] = best_val;
        s_idxs[warp_id] = best_idx;
    }
    __syncthreads();

    // First warp reduces across warps
    if (warp_id == 0) {
        best_val = (lane < num_warps) ? s_vals[lane] : -INFINITY;
        best_idx = (lane < num_warps) ? s_idxs[lane] : 0;
        warp_reduce_argmax(best_val, best_idx);
    }

    // Thread 0 writes block result
    if (threadIdx.x == 0) {
        argmax_vals[blockIdx.x] = best_val;
        argmax_idxs[blockIdx.x] = best_idx;
    }
}

// Final reduction: block 0 thread 0 finds the global argmax
// Call after barrier following block_argmax_logits
__device__ int final_argmax(
    const float* __restrict__ argmax_vals,
    const int* __restrict__ argmax_idxs,
    int num_blocks
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return -1;

    float best_val = -INFINITY;
    int best_idx = 0;
    for (int b = 0; b < num_blocks; b++) {
        if (argmax_vals[b] > best_val) {
            best_val = argmax_vals[b];
            best_idx = argmax_idxs[b];
        }
    }
    return best_idx;
}

// ============================================================
// Top-K + Top-P Rejection Sampling (FlashInfer-style)
//
// Algorithm:
// 1. Find max logit (parallel reduction) for numerical stability
// 2. Compute softmax probabilities
// 3. Find top-k threshold using partial sort
// 4. Apply top-p (nucleus) filtering
// 5. Sample from filtered distribution using curand
//
// This avoids full sorting by using rejection sampling:
//   - Draw uniform u
//   - Walk through probabilities in descending order
//   - Accept when cumulative probability exceeds u * total_filtered_prob
// ============================================================

// Initialize curand state for sampling warps
// Called once at kernel start, not per token
__device__ void init_sampling_rng(
    curandState* state,
    unsigned long long seed
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        curand_init(seed, 0, 0, state);
    }
}

// Softmax in-place: logits[i] = exp(logits[i] - max) / sum
// Uses pre-computed max and sum from parallel reductions
__device__ void compute_softmax(
    float* __restrict__ logits,         // [VOCAB_SIZE] — modified in place to probs
    float* __restrict__ shared_buf,
    float* __restrict__ global_max_buf, // scalar
    float* __restrict__ global_sum_buf, // scalar
    GridBarrier* gb,
    int num_blocks
) {
    int chunk = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, VOCAB_SIZE);

    // Phase 1: find max
    float local_max = -INFINITY;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        local_max = fmaxf(local_max, logits[i]);
    }
    local_max = block_reduce_max(local_max, shared_buf);
    if (threadIdx.x == 0) {
        // Atomic max isn't directly available for float; use atomicMax with int reinterpretation
        // Since all logit values are finite, we can use the int trick
        int* addr = (int*)global_max_buf;
        int val = __float_as_int(local_max);
        int old = *addr;
        while (val > old) {
            old = atomicCAS(addr, old, val);
        }
    }

    grid_barrier(gb, num_blocks);

    float gmax = *global_max_buf;

    // Phase 2: exp and sum
    float local_sum = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float e = expf(logits[i] - gmax);
        logits[i] = e;
        local_sum += e;
    }
    local_sum = block_reduce_sum(local_sum, shared_buf);
    if (threadIdx.x == 0) {
        atomicAdd(global_sum_buf, local_sum);
    }

    grid_barrier(gb, num_blocks);

    float inv_sum = 1.0f / (*global_sum_buf);

    // Phase 3: normalize
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        logits[i] *= inv_sum;
    }

    // Reset buffers
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *global_max_buf = __int_as_float(0xff800000); // -inf
        *global_sum_buf = 0.0f;
    }
}

// ============================================================
// Top-K filtering: zero out all probabilities below the k-th largest
// Uses an iterative threshold approach (no full sort needed)
// ============================================================
__device__ void topk_filter(
    float* __restrict__ probs,     // [VOCAB_SIZE] — probabilities
    float* __restrict__ shared_buf,
    float* __restrict__ global_buf, // scratch scalar
    int k,
    GridBarrier* gb,
    int num_blocks
) {
    // Find the k-th largest probability using iterative threshold
    // Start with no threshold, count how many are above, narrow down

    int chunk = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, VOCAB_SIZE);

    // Simple approach: find the k-th largest by repeated max-finding
    // For k<=50, this is fast enough
    // We'll find the threshold by: sort-free selection

    // Alternative: Use a probabilistic approach
    // Find max, then binary search for threshold where count >= k

    float lo = 0.0f, hi = 1.0f;

    for (int iter = 0; iter < 32; iter++) {  // 32 iterations for precision
        float mid = (lo + hi) * 0.5f;

        // Count elements > mid
        int local_count = 0;
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            if (probs[i] > mid) local_count++;
        }

        // Block-level sum
        float count_f = block_reduce_sum((float)local_count, shared_buf);
        if (threadIdx.x == 0) {
            atomicAdd(global_buf, count_f);
        }

        grid_barrier(gb, num_blocks);

        int total_count = (int)(*global_buf);
        if (threadIdx.x == 0 && blockIdx.x == 0) *global_buf = 0.0f;

        grid_barrier(gb, num_blocks);

        if (total_count >= k) {
            lo = mid;  // threshold too low, raise it
        } else {
            hi = mid;  // threshold too high, lower it
        }
    }

    // Zero out everything below threshold
    float threshold = lo;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        if (probs[i] < threshold) probs[i] = 0.0f;
    }
}

// ============================================================
// Top-P (nucleus) filtering: keep smallest set of tokens whose
// cumulative probability exceeds p
// Applied after top-k filtering
// ============================================================
__device__ void topp_filter(
    float* __restrict__ probs,
    float* __restrict__ shared_buf,
    float* __restrict__ global_buf,
    float p,
    GridBarrier* gb,
    int num_blocks
) {
    // Similar binary search: find threshold such that
    // sum of probs > threshold >= p

    int chunk = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, VOCAB_SIZE);

    float lo = 0.0f, hi = 1.0f;

    for (int iter = 0; iter < 32; iter++) {
        float mid = (lo + hi) * 0.5f;

        float local_sum = 0.0f;
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
            if (probs[i] > mid) local_sum += probs[i];
        }

        local_sum = block_reduce_sum(local_sum, shared_buf);
        if (threadIdx.x == 0) {
            atomicAdd(global_buf, local_sum);
        }

        grid_barrier(gb, num_blocks);

        float total_sum = *global_buf;
        if (threadIdx.x == 0 && blockIdx.x == 0) *global_buf = 0.0f;

        grid_barrier(gb, num_blocks);

        if (total_sum >= p) {
            lo = mid;  // can raise threshold
        } else {
            hi = mid;
        }
    }

    float threshold = lo;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        if (probs[i] < threshold) probs[i] = 0.0f;
    }
}

// ============================================================
// Sample from filtered probability distribution
// Only block 0 thread 0 performs the sampling
// Returns the sampled token index
// ============================================================
__device__ int sample_from_probs(
    const float* __restrict__ probs,  // [VOCAB_SIZE] — filtered & unnormalized
    curandState* rng_state,
    float* __restrict__ shared_buf,
    float* __restrict__ global_sum_buf,
    GridBarrier* gb,
    int num_blocks
) {
    // Re-normalize after filtering
    int chunk = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, VOCAB_SIZE);

    float local_sum = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        local_sum += probs[i];
    }
    local_sum = block_reduce_sum(local_sum, shared_buf);
    if (threadIdx.x == 0) {
        atomicAdd(global_sum_buf, local_sum);
    }

    grid_barrier(gb, num_blocks);

    float total = *global_sum_buf;
    if (threadIdx.x == 0 && blockIdx.x == 0) *global_sum_buf = 0.0f;

    grid_barrier(gb, num_blocks);

    // Block 0, thread 0 does the sampling
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float u = curand_uniform(rng_state) * total;
        float cumsum = 0.0f;

        for (int i = 0; i < VOCAB_SIZE; i++) {
            cumsum += probs[i];
            if (cumsum >= u) {
                return i;
            }
        }
        return VOCAB_SIZE - 1;  // fallback
    }
    return -1;
}

// ============================================================
// Temperature scaling — applied before softmax
// ============================================================
__device__ void apply_temperature(
    float* __restrict__ logits,
    float temperature,
    int num_blocks
) {
    if (temperature == 1.0f) return;

    float inv_temp = 1.0f / temperature;
    int chunk = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * chunk;
    int end = min(start + chunk, VOCAB_SIZE);

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        logits[i] *= inv_temp;
    }
}
