#pragma once

#include "utils.cuh"

// ============================================================
// Vector-Matrix Multiply for Batch-1 Inference
//
// Computes: output[j] = sum_i(input[i] * weight[i * out_dim + j])
//
// For batch-1, every "matmul" is [1, D_in] x [D_in, D_out].
// This is just D_out independent dot products, each of length D_in.
//
// Each thread block computes a tile of output dimensions.
// Within a block, threads cooperate on dot products using
// sequential accumulation + warp/block reduction.
//
// Weight layout: row-major [D_in, D_out] (matches HuggingFace convention)
// ============================================================

// General vector-matrix multiply
// All blocks in the grid cooperate to produce the full output vector
__device__ void vecmat(
    const half* __restrict__ input,    // [in_dim]
    const half* __restrict__ weight,   // [in_dim, out_dim] row-major
    half* __restrict__ output,         // [out_dim]
    int in_dim,
    int out_dim,
    int num_blocks,
    float* __restrict__ shared_buf     // blockDim.x / WARP_SIZE floats
) {
    // Distribute output columns across blocks
    // Each block handles a contiguous chunk of output dimensions
    int cols_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int col_start = blockIdx.x * cols_per_block;
    int col_end = min(col_start + cols_per_block, out_dim);

    // Each thread within the block processes one or more output columns
    for (int col = col_start + threadIdx.x; col < col_end; col += blockDim.x) {
        float acc = 0.0f;

        // Dot product: input[i] * weight[i, col] for i in [0, in_dim)
        for (int i = 0; i < in_dim; i++) {
            acc += h2f(input[i]) * h2f(weight[i * out_dim + col]);
        }

        output[col] = f2h(acc);
    }
}

// Vector-matrix multiply with bias addition
__device__ void vecmat_bias(
    const half* __restrict__ input,
    const half* __restrict__ weight,   // [in_dim, out_dim]
    const half* __restrict__ bias,     // [out_dim]
    half* __restrict__ output,
    int in_dim,
    int out_dim,
    int num_blocks,
    float* __restrict__ shared_buf
) {
    int cols_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int col_start = blockIdx.x * cols_per_block;
    int col_end = min(col_start + cols_per_block, out_dim);

    for (int col = col_start + threadIdx.x; col < col_end; col += blockDim.x) {
        float acc = h2f(bias[col]);

        for (int i = 0; i < in_dim; i++) {
            acc += h2f(input[i]) * h2f(weight[i * out_dim + col]);
        }

        output[col] = f2h(acc);
    }
}

// Vecmat with residual add: output = input @ weight + residual
__device__ void vecmat_residual(
    const half* __restrict__ input,
    const half* __restrict__ weight,   // [in_dim, out_dim]
    const half* __restrict__ residual, // [out_dim]
    half* __restrict__ output,         // [out_dim]
    int in_dim,
    int out_dim,
    int num_blocks,
    float* __restrict__ shared_buf
) {
    int cols_per_block = (out_dim + num_blocks - 1) / num_blocks;
    int col_start = blockIdx.x * cols_per_block;
    int col_end = min(col_start + cols_per_block, out_dim);

    for (int col = col_start + threadIdx.x; col < col_end; col += blockDim.x) {
        float acc = 0.0f;

        for (int i = 0; i < in_dim; i++) {
            acc += h2f(input[i]) * h2f(weight[i * out_dim + col]);
        }

        output[col] = f2h(acc + h2f(residual[col]));
    }
}

// ============================================================
// Specialized vecmat for LM head (projects to vocab)
// Uses float accumulation and outputs float logits for
// numerical stability in softmax
// ============================================================
__device__ void vecmat_logits(
    const half* __restrict__ input,    // [HIDDEN_DIM]
    const half* __restrict__ weight,   // [HIDDEN_DIM, VOCAB_SIZE]
    float* __restrict__ logits,        // [VOCAB_SIZE] — float output
    int num_blocks,
    float* __restrict__ shared_buf
) {
    int cols_per_block = (VOCAB_SIZE + num_blocks - 1) / num_blocks;
    int col_start = blockIdx.x * cols_per_block;
    int col_end = min(col_start + cols_per_block, VOCAB_SIZE);

    for (int col = col_start + threadIdx.x; col < col_end; col += blockDim.x) {
        float acc = 0.0f;

        for (int i = 0; i < HIDDEN_DIM; i++) {
            acc += h2f(input[i]) * h2f(weight[i * VOCAB_SIZE + col]);
        }

        logits[col] = acc;
    }
}
