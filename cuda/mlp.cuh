#pragma once

#include "utils.cuh"

// ============================================================
// SwiGLU MLP — Qwen3-0.6B Feed-Forward Network
//
// SwiGLU(x) = (x @ gate_proj * silu(x @ up_proj)) @ down_proj
//
// Wait — Qwen/LLaMA convention:
//   gate = x @ gate_proj          [HIDDEN_DIM] → [INTERMEDIATE_DIM]
//   up   = x @ up_proj            [HIDDEN_DIM] → [INTERMEDIATE_DIM]
//   hidden = silu(gate) * up      element-wise [INTERMEDIATE_DIM]
//   output = hidden @ down_proj   [INTERMEDIATE_DIM] → [HIDDEN_DIM]
//
// where silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
//
// Dimensions: HIDDEN_DIM=1024, INTERMEDIATE_DIM=3072
// ============================================================

// SiLU activation: x * sigmoid(x)
__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================
// Phase 1: Compute gate and up projections
// gate_buf[j] = dot(input, gate_proj[:, j])
// up_buf[j]   = dot(input, up_proj[:, j])
// ============================================================
__device__ void mlp_gate_up(
    const half* __restrict__ input,       // [HIDDEN_DIM]
    const half* __restrict__ gate_proj,   // [HIDDEN_DIM, INTERMEDIATE_DIM]
    const half* __restrict__ up_proj,     // [HIDDEN_DIM, INTERMEDIATE_DIM]
    half* __restrict__ gate_buf,          // [INTERMEDIATE_DIM]
    half* __restrict__ up_buf,            // [INTERMEDIATE_DIM]
    int num_blocks
) {
    // Distribute intermediate dim across blocks
    int cols_per_block = (INTERMEDIATE_DIM + num_blocks - 1) / num_blocks;
    int col_start = blockIdx.x * cols_per_block;
    int col_end = min(col_start + cols_per_block, INTERMEDIATE_DIM);

    for (int col = col_start + threadIdx.x; col < col_end; col += blockDim.x) {
        float gate_acc = 0.0f;
        float up_acc = 0.0f;

        for (int i = 0; i < HIDDEN_DIM; i++) {
            float inp = h2f(input[i]);
            gate_acc += inp * h2f(gate_proj[i * INTERMEDIATE_DIM + col]);
            up_acc   += inp * h2f(up_proj[i * INTERMEDIATE_DIM + col]);
        }

        // Apply SiLU to gate and multiply with up
        gate_buf[col] = f2h(silu(gate_acc) * up_acc);
    }
}

// ============================================================
// Phase 2: Down projection with residual add
// output[j] = residual[j] + dot(gate_buf, down_proj[:, j])
// ============================================================
__device__ void mlp_down_residual(
    const half* __restrict__ gate_buf,     // [INTERMEDIATE_DIM] — after SiLU*up
    const half* __restrict__ down_proj,    // [INTERMEDIATE_DIM, HIDDEN_DIM]
    const half* __restrict__ residual,     // [HIDDEN_DIM]
    half* __restrict__ output,             // [HIDDEN_DIM] — becomes next residual
    int num_blocks
) {
    int cols_per_block = (HIDDEN_DIM + num_blocks - 1) / num_blocks;
    int col_start = blockIdx.x * cols_per_block;
    int col_end = min(col_start + cols_per_block, HIDDEN_DIM);

    for (int col = col_start + threadIdx.x; col < col_end; col += blockDim.x) {
        float acc = 0.0f;

        for (int i = 0; i < INTERMEDIATE_DIM; i++) {
            acc += h2f(gate_buf[i]) * h2f(down_proj[i * HIDDEN_DIM + col]);
        }

        output[col] = f2h(acc + h2f(residual[col]));
    }
}

// ============================================================
// Full MLP: gate/up projection, SiLU activation, down projection
// Requires barriers between phases since gate_buf is read by all
// blocks in the down projection.
// ============================================================
__device__ void swiglu_mlp(
    const half* __restrict__ input,       // [HIDDEN_DIM] (normed)
    const half* __restrict__ gate_proj,
    const half* __restrict__ up_proj,
    const half* __restrict__ down_proj,
    half* __restrict__ gate_buf,
    half* __restrict__ up_buf,            // unused (fused into gate_buf)
    const half* __restrict__ residual,
    half* __restrict__ output,
    GridBarrier* gb,
    int num_blocks
) {
    // Phase 1: gate/up projections + SiLU fusion
    mlp_gate_up(input, gate_proj, up_proj, gate_buf, up_buf, num_blocks);

    // Barrier: all blocks must finish computing gate_buf before down projection
    grid_barrier(gb, num_blocks);

    // Phase 2: down projection + residual add
    mlp_down_residual(gate_buf, down_proj, residual, output, num_blocks);
}
