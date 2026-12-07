#include "common_wave32.hiph"

// Prefill WMMA GEMM (M >= 32) using LDS double-buffered 16x16 tiles.
// Out[m, r] = sum_k X[m, k] * W[r, k]
extern "C" __global__ __launch_bounds__(128)
void gemm_prefill_bf16_wmma(
    const uint16_t* __restrict__ w, // [rows, cols]
    const float* __restrict__ x,    // [m, cols]
    float* __restrict__ out,        // [m, rows]
    int m,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5; // 4 waves per block -> 2x2 grid of 16x16 tiles = 32x32
    const int lane = threadIdx.x & 31;
    const int w_m = wave_id >> 1;
    const int w_n = wave_id & 1;

    const int tile_m = blockIdx.y * 32 + w_m * 16;
    const int tile_n = blockIdx.x * 32 + w_n * 16;
    if (tile_m >= m || tile_n >= rows) return;

    __shared__ uint16_t lds_a[32][16];
    __shared__ uint16_t lds_b[32][16];

    f32x8 acc = {};
    for (int k_base = 0; k_base < cols; k_base += 16) {
        __syncthreads();
        // Cooperatively load 32x16 A and 32x16 B tiles (512 elems each, 128 threads -> 4 each)
        for (int idx = threadIdx.x; idx < 32 * 16; idx += 128) {
            int r = idx >> 4;
            int c = idx & 15;
            int gm = blockIdx.y * 32 + r;
            int gn = blockIdx.x * 32 + r;
            int gk = k_base + c;
            lds_a[r][c] = (gm < m && gk < cols) ? f32_to_bf16_bits(x[static_cast<size_t>(gm) * cols + gk]) : 0;
            lds_b[r][c] = (gn < rows && gk < cols) ? w[static_cast<size_t>(gn) * cols + gk] : 0;
        }
        __syncthreads();

        bf16x16 a_frag = {};
        bf16x16 b_frag = {};
        const int r16 = lane & 15;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            a_frag[i] = static_cast<short>(lds_a[w_m * 16 + r16][i]);
            b_frag[i] = static_cast<short>(lds_b[w_n * 16 + r16][i]);
        }
#if defined(__AMDGCN__)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
#endif
    }

    const int n_col = tile_n + (lane & 15);
    const int half_lane = lane >> 4;
    if (n_col < rows) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int gm = tile_m + 2 * e + half_lane;
            if (gm < m) {
                out[static_cast<size_t>(gm) * rows + n_col] = acc[e];
            }
        }
    }
}
