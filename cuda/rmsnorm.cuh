#pragma once

#include "utils.cuh"

// ============================================================
// RMSNorm — Fused Root Mean Square Layer Normalization
//
// RMSNorm(x) = x * rsqrt(mean(x^2) + eps) * weight
//
// For batch-1 with HIDDEN_DIM=1024:
//   - All blocks cooperate to compute the variance (sum of squares)
//   - Then all blocks apply the scaling in parallel
//   - Uses grid barrier between reduction and application
//
// This avoids a separate kernel launch for the two phases.
// ============================================================

// Phase 1: Compute sum of squares across the hidden dimension
// Each block handles a chunk of the hidden dim, accumulates partial sum
// After barrier, block 0 finalizes the RMS scale factor
__device__ void rmsnorm_compute_scale(
    const half* __restrict__ input,    // [HIDDEN_DIM]
    float* __restrict__ scale_out,      // scalar output (shared via global mem)
    float* __restrict__ shared_buf,     // shared memory for reductions
    int num_blocks
) {
    // Each block processes a stripe of the hidden dimension
    int elements_per_block = (HIDDEN_DIM + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * elements_per_block;
    int end = min(start + elements_per_block, HIDDEN_DIM);

    float local_sum = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float val = h2f(input[i]);
        local_sum += val * val;
    }

    // Block-level reduction
    local_sum = block_reduce_sum(local_sum, shared_buf);

    // Thread 0 of each block atomically adds to global accumulator
    if (threadIdx.x == 0) {
        atomicAdd(scale_out, local_sum);
    }
}

// Phase 2: Apply normalization after barrier
// scale_out should contain sum-of-squares from phase 1
__device__ void rmsnorm_apply(
    const half* __restrict__ input,     // [HIDDEN_DIM]
    const half* __restrict__ weight,    // [HIDDEN_DIM]
    half* __restrict__ output,          // [HIDDEN_DIM]
    float* __restrict__ scale_buf,      // contains sum-of-squares, will be reset
    int num_blocks
) {
    // Compute the RMS scale: rsqrt(mean(x^2) + eps)
    float rms_scale = rsqrtf((*scale_buf) / (float)HIDDEN_DIM + RMS_EPS);

    // Each block handles a stripe
    int elements_per_block = (HIDDEN_DIM + num_blocks - 1) / num_blocks;
    int start = blockIdx.x * elements_per_block;
    int end = min(start + elements_per_block, HIDDEN_DIM);

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float val = h2f(input[i]);
        float w = h2f(weight[i]);
        output[i] = f2h(val * rms_scale * w);
    }

    // Reset the scale buffer for next use
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *scale_buf = 0.0f;
    }
}

// ============================================================
// Fused RMSNorm: full operation with built-in barrier
// Requires grid barrier between phases
// ============================================================
__device__ void rmsnorm(
    const half* __restrict__ input,
    const half* __restrict__ weight,
    half* __restrict__ output,
    float* __restrict__ scale_buf,     // pre-zeroed global scalar
    float* __restrict__ shared_buf,    // blockDim.x / WARP_SIZE floats
    GridBarrier* gb,
    int num_blocks
) {
    // Phase 1: compute sum of squares
    rmsnorm_compute_scale(input, scale_buf, shared_buf, num_blocks);

    // Barrier: ensure all blocks have written their partial sums
    grid_barrier(gb, num_blocks);

    // Phase 2: apply normalization
    rmsnorm_apply(input, weight, output, scale_buf, num_blocks);
}
