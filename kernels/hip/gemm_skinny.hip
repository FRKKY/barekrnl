#include "common_wave32.hiph"

// M=2..16 Skinny WMMA GEMM: reads each BF16 weight tile ONCE across all M tokens.
// Uses RDNA 3.5 Wave32 __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 (or scalar-tile fallback).
// C[m, r] = sum_k X[m, k] * W[r, k]

extern "C" __global__ __launch_bounds__(256)
void gemm_skinny_bf16(
    const uint16_t* __restrict__ w, // [rows, cols] row-major
    const float* __restrict__ x,    // [m, cols] row-major
    float* __restrict__ out,        // [m, rows] row-major
    int m,
    int rows,
    int cols
) {
    // Each wave computes 1 output row across up to 16 tokens in registers (zero scratch spill)
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows || m <= 0 || m > 16) return;

    const uint16_t* w_row = w + static_cast<size_t>(row) * cols;
    float acc[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    int c = lane * 8;
    for (; c + 7 < cols; c += 256) {
        uint4 wv = load_nt_u32x4(w_row + c);
        float w8[8];
        w8[0] = bf16_to_f32(wv.x & 0xFFFFu);
        w8[1] = bf16_to_f32(wv.x >> 16);
        w8[2] = bf16_to_f32(wv.y & 0xFFFFu);
        w8[3] = bf16_to_f32(wv.y >> 16);
        w8[4] = bf16_to_f32(wv.z & 0xFFFFu);
        w8[5] = bf16_to_f32(wv.z >> 16);
        w8[6] = bf16_to_f32(wv.w & 0xFFFFu);
        w8[7] = bf16_to_f32(wv.w >> 16);

        for (int t = 0; t < m; ++t) {
            const float* xt = x + static_cast<size_t>(t) * cols + c;
            float4 x0 = *reinterpret_cast<const float4*>(xt);
            float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
            acc[t] = __builtin_fmaf(w8[0], x0.x, acc[t]);
            acc[t] = __builtin_fmaf(w8[1], x0.y, acc[t]);
            acc[t] = __builtin_fmaf(w8[2], x0.z, acc[t]);
            acc[t] = __builtin_fmaf(w8[3], x0.w, acc[t]);
            acc[t] = __builtin_fmaf(w8[4], x1.x, acc[t]);
            acc[t] = __builtin_fmaf(w8[5], x1.y, acc[t]);
            acc[t] = __builtin_fmaf(w8[6], x1.z, acc[t]);
            acc[t] = __builtin_fmaf(w8[7], x1.w, acc[t]);
        }
    }
    const int tail_start = (cols / 256) * 256;
    for (int col = tail_start + lane; col < cols; col += 32) {
        float fw = bf16_to_f32(w_row[col]);
        for (int t = 0; t < m; ++t) {
            acc[t] = __builtin_fmaf(fw, x[static_cast<size_t>(t) * cols + col], acc[t]);
        }
    }
    for (int t = 0; t < m; ++t) {
        float s = wave_sum_f32(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t) * rows + row] = s;
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemm_skinny_wmma16_bf16(
    const uint16_t* __restrict__ w, // [rows, cols]
    const float* __restrict__ x,    // [m, cols]
    float* __restrict__ out,        // [m, rows]
    int m,
    int rows,
    int cols
) {
    // 1 wave computes a 16 (tokens M) x 16 (rows N) tile using native RDNA 3.5 BF16 WMMA
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = (blockIdx.x * 8 + wave_id) * 16;
    if (row_base >= rows) return;

    f32x8 c_frag = {};
    for (int k = 0; k < cols; k += 16) {
        bf16x16 a_frag = {};
        bf16x16 b_frag = {};
        const int tok = lane & 15;
        const int r_off = lane & 15;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            int kk = k + i;
            float xv = (tok < m && kk < cols) ? x[static_cast<size_t>(tok) * cols + kk] : 0.0f;
            a_frag[i] = static_cast<short>(f32_to_bf16_bits(xv));
            int rr = row_base + r_off;
            b_frag[i] = (rr < rows && kk < cols) ? static_cast<short>(w[static_cast<size_t>(rr) * cols + kk]) : 0;
        }
#if defined(__AMDGCN__)
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, c_frag);
#endif
    }

    const int n_col = lane & 15;
    const int half_lane = lane >> 4;
    if (row_base + n_col < rows) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int tok = 2 * e + half_lane;
            if (tok < m) {
                out[static_cast<size_t>(tok) * rows + (row_base + n_col)] = c_frag[e];
            }
        }
    }
}
