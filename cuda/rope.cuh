#pragma once

#include "utils.cuh"

// ============================================================
// Rotary Positional Embeddings (RoPE)
//
// Qwen3 uses RoPE with theta=1,000,000
//
// For each head, pairs of elements (2i, 2i+1) are rotated:
//   q[2i]   = q[2i] * cos(θ) - q[2i+1] * sin(θ)
//   q[2i+1] = q[2i] * sin(θ) + q[2i+1] * cos(θ)
//
// where θ_i = pos / (theta^(2i/head_dim))
//
// Applied to both Q and K vectors after projection.
// ============================================================

// Compute RoPE angle for a given position and dimension index
__device__ __forceinline__ float rope_angle(int pos, int dim_idx) {
    // freq = 1.0 / (theta ^ (dim_idx / head_dim))
    // angle = pos * freq
    float freq = 1.0f / powf(ROPE_THETA, (float)(dim_idx) / (float)HEAD_DIM);
    return (float)pos * freq;
}

// Apply RoPE to a single head's Q or K vector in-place
// head_vec points to HEAD_DIM consecutive half values
__device__ void apply_rope_to_head(
    half* __restrict__ head_vec,  // [HEAD_DIM]
    int pos,
    int tid,           // thread index within work assignment
    int num_threads    // number of threads assigned to this head
) {
    // Each thread handles one or more pairs of dimensions
    // HEAD_DIM = 64, so 32 pairs
    int num_pairs = HEAD_DIM / 2;

    for (int p = tid; p < num_pairs; p += num_threads) {
        float angle = rope_angle(pos, 2 * p);
        float cos_val = cosf(angle);
        float sin_val = sinf(angle);

        float x0 = h2f(head_vec[2 * p]);
        float x1 = h2f(head_vec[2 * p + 1]);

        head_vec[2 * p]     = f2h(x0 * cos_val - x1 * sin_val);
        head_vec[2 * p + 1] = f2h(x0 * sin_val + x1 * cos_val);
    }
}

// ============================================================
// Apply RoPE to all Q heads and all K heads
// Distributes work across all blocks in the grid
// ============================================================
__device__ void apply_rope(
    half* __restrict__ q,    // [NUM_Q_HEADS * HEAD_DIM]
    half* __restrict__ k,    // [NUM_KV_HEADS * HEAD_DIM]
    int pos,
    int num_blocks
) {
    // Total heads to process: NUM_Q_HEADS + NUM_KV_HEADS = 24
    int total_heads = NUM_Q_HEADS + NUM_KV_HEADS;

    // Distribute heads across blocks
    int heads_per_block = (total_heads + num_blocks - 1) / num_blocks;
    int head_start = blockIdx.x * heads_per_block;
    int head_end = min(head_start + heads_per_block, total_heads);

    for (int h = head_start; h < head_end; h++) {
        half* head_ptr;
        if (h < NUM_Q_HEADS) {
            head_ptr = q + h * HEAD_DIM;
        } else {
            head_ptr = k + (h - NUM_Q_HEADS) * HEAD_DIM;
        }
        apply_rope_to_head(head_ptr, pos, threadIdx.x, blockDim.x);
    }
}
