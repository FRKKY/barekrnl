#include "common_wave32.hiph"
#include "dequant_tile.hiph"

__device__ __forceinline__ uint32_t nvfp4_load_nt_u32(const void* ptr) {
#if defined(__AMDGCN__)
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

// Bit-Plane Split Projection (BPSP) for NVFP4 E2M1 (`rows` x `cols`, `cols % 16 == 0`, 16-elem E4M3FN block scales).
// Any NVFP4 nibble `b` has `h2 = (b >> 2) & 3` (sign + exp MSB, 2 bits/wt) and `l2 = b & 3` (exp LSB + mantissa, 2 bits/wt),
// so reading BOTH planes reconstructs `b = (h2 << 2) | l2` bit-for-bit (`0` error), while adaptive `Plane H`-only cuts DRAM reads 2x.

// Repack standard packed NVFP4 nibbles `[rows, cols / 2]` (`2` nibbles per byte, low first) into contiguous
// `plane_h [rows, cols / 4]` (`4` x 2-bit codes/byte) and `plane_l [rows, cols / 4]` (`4` x 2-bit codes/byte).
// Launch with `grid = ((cols / 8).div_ceil(256), rows, 1)`, `block = (256, 1, 1)` (1 thread packs 8 weights).
extern "C" __global__ __launch_bounds__(256)
void nvfp4_repack_planes_k(
    const uint32_t* __restrict__ src_u4,
    uint16_t* __restrict__ plane_h,
    uint16_t* __restrict__ plane_l,
    int rows,
    int cols
) {
    const int g8 = static_cast<int>(blockIdx.x * 256 + threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int cols8 = cols >> 3;
    if (r >= rows || g8 >= cols8) return;

    const uint32_t w = src_u4[static_cast<size_t>(r) * cols8 + g8];
    uint32_t ph = 0u;
    uint32_t pl = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t nib = (w >> (4 * i)) & 0xFu;
        ph |= ((nib >> 2) & 3u) << (2 * i);
        pl |= (nib & 3u) << (2 * i);
    }
    const size_t dst_idx = static_cast<size_t>(r) * cols8 + g8;
    plane_h[dst_idx] = static_cast<uint16_t>(ph);
    plane_l[dst_idx] = static_cast<uint16_t>(pl);
}

// BPSP GEMV (`M=1`, 16-elem E4M3FN block scales): set `use_plane_l = 1` for bit-exact NVFP4 E2M1, or `0` for 2-bit Plane H.
// Launch with `grid = (rows.div_ceil(8), 1, 1)`, `block = (256, 1, 1)` (1 wave per row).
extern "C" __global__ __launch_bounds__(256)
void nvfp4_bpsp_gemv_k(
    const uint8_t* __restrict__ plane_h,
    const uint8_t* __restrict__ plane_l,
    const uint8_t* __restrict__ scales_e4m3,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int use_plane_l
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= rows) return;

    const uint8_t* rh = plane_h + static_cast<size_t>(row) * (cols >> 2);
    const uint8_t* rl = use_plane_l ? (plane_l + static_cast<size_t>(row) * (cols >> 2)) : nullptr;
    const uint8_t* rsc = scales_e4m3 + static_cast<size_t>(row) * (cols >> 4);

    static constexpr float kPlaneHCentroids[4] = {0.75f, 3.50f, -0.75f, -3.50f};
    float acc = 0.0f;

    int c0 = 0;
    for (; c0 + 511 < cols; c0 += 512) {
        const int col = c0 + lane * 16;
        const float sc = DequantTile<TileFormat::Fp8E4M3>::decode(rsc[col >> 4]);
        const uint32_t ph = nvfp4_load_nt_u32(rh + (col >> 2));
        const uint32_t pl = use_plane_l ? nvfp4_load_nt_u32(rl + (col >> 2)) : 0u;
        const float4 x0 = *reinterpret_cast<const float4*>(x + col);
        const float4 x1 = *reinterpret_cast<const float4*>(x + col + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(x + col + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(x + col + 12);

        float block_sum = 0.0f;
        const float xv[16] = {
            x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w,
            x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w
        };
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t h2 = static_cast<uint8_t>((ph >> (2 * i)) & 3u);
            float w;
            if (use_plane_l) {
                const uint8_t l2 = static_cast<uint8_t>((pl >> (2 * i)) & 3u);
                const uint8_t nib = static_cast<uint8_t>((h2 << 2) | l2);
                w = mxfp4_nibble_to_f32(nib);
            } else {
                w = kPlaneHCentroids[h2];
            }
            block_sum = __builtin_fmaf(w, xv[i], block_sum);
        }
        acc = __builtin_fmaf(sc, block_sum, acc);
    }
    if (c0 < cols) {
        const int col = c0 + lane * 16;
        if (col + 15 < cols) {
            const float sc = DequantTile<TileFormat::Fp8E4M3>::decode(rsc[col >> 4]);
            const uint32_t ph = *reinterpret_cast<const uint32_t*>(rh + (col >> 2));
            const uint32_t pl = use_plane_l ? *reinterpret_cast<const uint32_t*>(rl + (col >> 2)) : 0u;
            float block_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t h2 = static_cast<uint8_t>((ph >> (2 * i)) & 3u);
                const float w = use_plane_l
                    ? mxfp4_nibble_to_f32(static_cast<uint8_t>((h2 << 2) | ((pl >> (2 * i)) & 3u)))
                    : kPlaneHCentroids[h2];
                block_sum = __builtin_fmaf(w, x[col + i], block_sum);
            }
            acc = __builtin_fmaf(sc, block_sum, acc);
        }
    }

    acc = wave_sum_f32(acc);
    if (lane == 0) y[row] = acc;
}

// Batched BPSP GEMM (`1 <= M <= 8`, 16-elem E4M3FN block scales): loads weights once per M tokens.
// `x` is `[M, cols]` float32, `y` is `[M, rows]` float32.
// Launch with `grid = (rows.div_ceil(8), 1, 1)`, `block = (256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void nvfp4_bpsp_gemm_m_k(
    const uint8_t* __restrict__ plane_h,
    const uint8_t* __restrict__ plane_l,
    const uint8_t* __restrict__ scales_e4m3,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    int use_plane_l,
    int M
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (M <= 0 || M > 8 || row >= rows) return;

    const uint8_t* rh = plane_h + static_cast<size_t>(row) * (cols >> 2);
    const uint8_t* rl = use_plane_l ? (plane_l + static_cast<size_t>(row) * (cols >> 2)) : nullptr;
    const uint8_t* rsc = scales_e4m3 + static_cast<size_t>(row) * (cols >> 4);

    static constexpr float kPlaneHCentroids[4] = {0.75f, 3.50f, -0.75f, -3.50f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    int c0 = 0;
    for (; c0 + 511 < cols; c0 += 512) {
        const int col = c0 + lane * 16;
        const float sc = DequantTile<TileFormat::Fp8E4M3>::decode(rsc[col >> 4]);
        const uint32_t ph = nvfp4_load_nt_u32(rh + (col >> 2));
        const uint32_t pl = use_plane_l ? nvfp4_load_nt_u32(rl + (col >> 2)) : 0u;
        float w[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t h2 = static_cast<uint8_t>((ph >> (2 * i)) & 3u);
            const float rw = use_plane_l
                ? mxfp4_nibble_to_f32(static_cast<uint8_t>((h2 << 2) | ((pl >> (2 * i)) & 3u)))
                : kPlaneHCentroids[h2];
            w[i] = sc * rw;
        }
        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * cols + col;
            const float4 x0 = *reinterpret_cast<const float4*>(xm);
            const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
            const float4 x2 = *reinterpret_cast<const float4*>(xm + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xm + 12);
            float a = acc[m];
            a = __builtin_fmaf(w[0], x0.x, a);
            a = __builtin_fmaf(w[1], x0.y, a);
            a = __builtin_fmaf(w[2], x0.z, a);
            a = __builtin_fmaf(w[3], x0.w, a);
            a = __builtin_fmaf(w[4], x1.x, a);
            a = __builtin_fmaf(w[5], x1.y, a);
            a = __builtin_fmaf(w[6], x1.z, a);
            a = __builtin_fmaf(w[7], x1.w, a);
            a = __builtin_fmaf(w[8], x2.x, a);
            a = __builtin_fmaf(w[9], x2.y, a);
            a = __builtin_fmaf(w[10], x2.z, a);
            a = __builtin_fmaf(w[11], x2.w, a);
            a = __builtin_fmaf(w[12], x3.x, a);
            a = __builtin_fmaf(w[13], x3.y, a);
            a = __builtin_fmaf(w[14], x3.z, a);
            a = __builtin_fmaf(w[15], x3.w, a);
            acc[m] = a;
        }
    }
    if (c0 < cols) {
        const int col = c0 + lane * 16;
        if (col + 15 < cols) {
            const float sc = DequantTile<TileFormat::Fp8E4M3>::decode(rsc[col >> 4]);
            const uint32_t ph = *reinterpret_cast<const uint32_t*>(rh + (col >> 2));
            const uint32_t pl = use_plane_l ? *reinterpret_cast<const uint32_t*>(rl + (col >> 2)) : 0u;
            float w[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint8_t h2 = static_cast<uint8_t>((ph >> (2 * i)) & 3u);
                const float rw = use_plane_l
                    ? mxfp4_nibble_to_f32(static_cast<uint8_t>((h2 << 2) | ((pl >> (2 * i)) & 3u)))
                    : kPlaneHCentroids[h2];
                w[i] = sc * rw;
            }
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<size_t>(m) * cols + col;
                float a = acc[m];
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    a = __builtin_fmaf(w[i], xm[i], a);
                }
                acc[m] = a;
            }
        }
    }

    for (int m = 0; m < M; ++m) {
        const float s = wave_sum_f32(acc[m]);
        if (lane == 0) y[static_cast<size_t>(m) * rows + row] = s;
    }
}

// ================================================================================================
// GGML NVFP4 (type=40, 36 B / 64 weights) + Latent-MoE Q8_0/Q4_0 kernels for Strata v3 packs
// ================================================================================================

__device__ __forceinline__ float ggml_ue4m3_to_f32_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const uint32_t exp = (x >> 3) & 0xFu;
    const uint32_t man = x & 0x7u;
    if (exp == 0u) return static_cast<float>(man) * 0.0009765625f;
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ float ggml_fp4_doubled(uint32_t nib) {
    static constexpr float kTab[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        -0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    return kTab[nib & 0xFu];
}

__device__ __forceinline__ float ggml_nvfp4_row_dot_f32(
    const uint32_t* __restrict__ row_u32,
    const float* __restrict__ x,
    int cols,
    int lane
) {
    const int nb = cols >> 6;
    const int b_in_wave = lane >> 3; // 0..3
    const int t8 = lane & 7;         // sb * 2 + half
    const int sb = t8 >> 1;          // 0..3
    const int half4 = (t8 & 1) * 4;  // 0 or 4
    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + b_in_wave;
        if (b < nb) {
            const uint32_t* blk = row_u32 + static_cast<size_t>(b) * 9u;
            const uint32_t d_w = blk[0];
            const float sc = ggml_ue4m3_to_f32_half(static_cast<uint8_t>((d_w >> (8 * sb)) & 0xFFu));
            const uint32_t qs_w = blk[1 + t8];
            const int xb = b * 64 + sb * 16 + half4;
            const float4 x_lo = *reinterpret_cast<const float4*>(x + xb);
            const float4 x_hi = *reinterpret_cast<const float4*>(x + xb + 8);
            float dsum = 0.0f;
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w), x_lo.x, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 8), x_lo.y, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 16), x_lo.z, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 24), x_lo.w, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 4), x_hi.x, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 12), x_hi.y, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 20), x_hi.z, dsum);
            dsum = __builtin_fmaf(ggml_fp4_doubled(qs_w >> 28), x_hi.w, dsum);
            acc = __builtin_fmaf(sc, dsum, acc);
        }
    }
    return wave_sum_f32(acc);
}

// General GGML NVFP4 matrix-vector (`cols % 64 == 0`), grid `(rows.div_ceil(8), M, 1)`, block `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void ggml_nvfp4_gemv_m_k(
    const uint8_t* __restrict__ w_nvfp4,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    float tensor_scale,
    int rows,
    int cols,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || row >= rows) return;
    const size_t row_u32_stride = static_cast<size_t>(cols >> 6) * 9u;
    const uint32_t* rw = reinterpret_cast<const uint32_t*>(w_nvfp4) + static_cast<size_t>(row) * row_u32_stride;
    const float dot = ggml_nvfp4_row_dot_f32(rw, x_f32 + static_cast<size_t>(m) * cols, cols, lane);
    if (lane == 0) {
        y_f32[static_cast<size_t>(m) * rows + row] = dot * tensor_scale;
    }
}

// Fused GGML NVFP4 Gate + Up + SwiGLU across active routed slots (`M * top_k`).
// Grid: `(inter.div_ceil(8), M * top_k, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void ggml_nvfp4_latent_moe_gu_swiglu_k(
    const uint8_t* __restrict__ layer_experts_base,
    uint64_t up_off,
    uint64_t blob_bytes,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ labels_l,
    const float* __restrict__ x_lat_f32,
    float* __restrict__ mid_f32,
    int top_k,
    int n_groups,
    int ell,
    int inter,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const int route_idx = static_cast<int>(blockIdx.y);
    if (route_idx >= M * top_k || row >= inter) return;

    const int e = expert_ids[route_idx];
    if (e < 0) return;
    const int tok = route_idx / top_k;
    const int g = labels_l ? labels_l[e] : 0;
    const uint8_t* blob = layer_experts_base + static_cast<size_t>(e) * blob_bytes;
    const uint64_t tail_off = up_off * 3u;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);
    const float s_gate = tail[0];
    const float s_up = tail[1];

    const size_t row_u32_stride = static_cast<size_t>(ell >> 6) * 9u;
    const uint32_t* rg = reinterpret_cast<const uint32_t*>(blob) + static_cast<size_t>(row) * row_u32_stride;
    const uint32_t* ru = reinterpret_cast<const uint32_t*>(blob + up_off) + static_cast<size_t>(row) * row_u32_stride;
    const float* x = x_lat_f32 + static_cast<size_t>(tok * n_groups + g) * ell;

    const float gv = ggml_nvfp4_row_dot_f32(rg, x, ell, lane) * s_gate;
    const float uv = ggml_nvfp4_row_dot_f32(ru, x, ell, lane) * s_up;
    if (lane == 0) {
        const float silu = gv / (1.0f + expf(-gv));
        mid_f32[static_cast<size_t>(route_idx) * inter + row] = silu * uv;
    }
}

// GGML NVFP4 Latent Expert Down projection (`ell` rows x `inter` cols).
// Grid: `(ell.div_ceil(8), M * top_k, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void ggml_nvfp4_latent_moe_down_k(
    const uint8_t* __restrict__ layer_experts_base,
    uint64_t down_off,
    uint64_t up_off,
    uint64_t blob_bytes,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ mid_f32,
    float* __restrict__ y_lat_f32,
    int top_k,
    int ell,
    int inter,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const int route_idx = static_cast<int>(blockIdx.y);
    if (route_idx >= M * top_k || row >= ell) return;

    const int e = expert_ids[route_idx];
    if (e < 0) return;
    const uint8_t* blob = layer_experts_base + static_cast<size_t>(e) * blob_bytes;
    const float s_down = reinterpret_cast<const float*>(blob + up_off * 3u)[2];
    const size_t row_u32_stride = static_cast<size_t>(inter >> 6) * 9u;
    const uint32_t* rd = reinterpret_cast<const uint32_t*>(blob + down_off) + static_cast<size_t>(row) * row_u32_stride;
    const float* xm = mid_f32 + static_cast<size_t>(route_idx) * inter;
    const float dv = ggml_nvfp4_row_dot_f32(rd, xm, inter, lane) * s_down;
    if (lane == 0) {
        y_lat_f32[static_cast<size_t>(route_idx) * ell + row] = dv;
    }
}

__device__ __forceinline__ float q8_0_row_dot_f32(
    const uint8_t* __restrict__ w_row,
    const float* __restrict__ x,
    int cols,
    int lane
) {
    const int nb = cols >> 5;
    float acc = 0.0f;
    for (int b = lane >> 3; b < nb; b += 4) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * 34u;
        const float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
        const int qs_off = (lane & 7) * 4;
        const int base = b * 32 + qs_off;
        const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(blk + 2 + qs_off);
        const uint16_t hi16 = *reinterpret_cast<const uint16_t*>(blk + 4 + qs_off);
        const uint32_t packed = static_cast<uint32_t>(lo16) | (static_cast<uint32_t>(hi16) << 16);
        const float4 xv = *reinterpret_cast<const float4*>(x + base);
        float s = 0.0f;
        s = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(packed & 0xFFu)), xv.x, s);
        s = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)), xv.y, s);
        s = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)), xv.z, s);
        s = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(packed >> 24)), xv.w, s);
        acc = __builtin_fmaf(d, s, acc);
    }
    return wave_sum_f32(acc);
}

// Latent D projection (`Q8_0` weights `[out_rows, in_dim]`) for `M` tokens.
// Grid: `(out_rows.div_ceil(8), M, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void q8_0_latent_down_f32_k(
    const uint8_t* __restrict__ w_q8_d,
    const float* __restrict__ x_f32,
    float* __restrict__ out_f32,
    int out_rows,
    int in_dim,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || row >= out_rows) return;
    const size_t row_bytes = static_cast<size_t>(in_dim >> 5) * 34u;
    const float dot = q8_0_row_dot_f32(
        w_q8_d + static_cast<size_t>(row) * row_bytes,
        x_f32 + static_cast<size_t>(m) * in_dim,
        in_dim,
        lane
    );
    if (lane == 0) {
        out_f32[static_cast<size_t>(m) * out_rows + row] = dot;
    }
}

// Fused Latent U projection (`Q8_0`) + Top-K weighted combine + optional shared expert add.
// Grid: `(hidden.div_ceil(8), M, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void q8_0_latent_up_combine_k(
    const uint8_t* __restrict__ w_q8_u,
    const float* __restrict__ y_lat_f32,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_wts,
    const int32_t* __restrict__ labels_l,
    const float* __restrict__ y_sh_opt,
    const float* __restrict__ sh_weight_opt,
    float* __restrict__ y_out_f32,
    int top_k,
    int n_groups,
    int ell,
    int hidden,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int h = static_cast<int>(blockIdx.x) * 8 + wave;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || h >= hidden) return;

    const size_t u_row_bytes = static_cast<size_t>(ell >> 5) * 34u;
    const size_t u_grp_bytes = static_cast<size_t>(hidden) * u_row_bytes;
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int route_idx = m * top_k + k;
        const int e = expert_ids[route_idx];
        const float w = expert_wts[route_idx];
        if (e < 0 || w == 0.0f) continue;
        const int g = labels_l ? labels_l[e] : 0;
        const uint8_t* u_row = w_q8_u + static_cast<size_t>(g) * u_grp_bytes + static_cast<size_t>(h) * u_row_bytes;
        const float dot = q8_0_row_dot_f32(u_row, y_lat_f32 + static_cast<size_t>(route_idx) * ell, ell, lane);
        sum = __builtin_fmaf(w, dot, sum);
    }
    if (lane == 0) {
        if (y_sh_opt) {
            const float sw = sh_weight_opt ? sh_weight_opt[m] : 1.0f;
            sum = __builtin_fmaf(sw, y_sh_opt[static_cast<size_t>(m) * hidden + h], sum);
        }
        y_out_f32[static_cast<size_t>(m) * hidden + h] = sum;
    }
}

// Per-stream HC RMSNorm (`H[s, d] * inv_rms[s]`, matching Qwen4 HC down/inject input).
// Grid: `(S, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void edge0_hc_norm_f32_k(
    const float* __restrict__ H,
    float* __restrict__ N_out,
    int D,
    int S,
    float eps
) {
    __shared__ float s_red[8];
    const int s = static_cast<int>(blockIdx.x);
    if (s >= S) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* hs = H + static_cast<size_t>(s) * D;
    float* ns = N_out + static_cast<size_t>(s) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = hs[d];
        sq += v * v;
    }
    const int lane = tid & 31;
    const int wave = tid >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o, 32);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float wv = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) wv += __shfl_xor(wv, o, 32);
        if (lane == 0) s_red[0] = rsqrtf(wv / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < D; d += 256) {
        ns[d] = hs[d] * inv;
    }
}

// SiLU(v / S) on down logits and 2 * sigmoid(v / S) on inject logits (1 block of 512 threads).
extern "C" __global__ __launch_bounds__(512)
void edge0_hc_act_f32_k(
    float* __restrict__ down_io,
    float* __restrict__ inj_io,
    int L,
    int S,
    int has_inject
) {
    const int tid = static_cast<int>(threadIdx.x);
    const float inv_s = 1.0f / static_cast<float>(S);
    if (tid < L) {
        const float xs = down_io[tid] * inv_s;
        down_io[tid] = xs / (1.0f + expf(-xs));
    }
    if (has_inject && tid < S) {
        const float z = inj_io[tid] * inv_s;
        inj_io[tid] = 2.0f / (1.0f + expf(-z));
    }
}

// Mix `sum_s sigmoid(up_logits[s, d]) * N_raw[s, d] * norm_w[s, d] * (1/S)` into `x_out[d]`.
// Grid: `(D.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void edge0_hc_mix_f32_k(
    const float* __restrict__ up_logits,
    const float* __restrict__ N_raw,
    const float* __restrict__ norm_w_f32,
    float* __restrict__ x_out,
    int D,
    int S
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (d >= D) return;
    float mix = 0.0f;
    for (int s = 0; s < S; ++s) {
        const size_t idx = static_cast<size_t>(s) * D + d;
        const float sig = 1.0f / (1.0f + expf(-up_logits[idx]));
        mix = __builtin_fmaf(sig, N_raw[idx] * norm_w_f32[idx], mix);
    }
    x_out[d] = mix / static_cast<float>(S);
}

// Edge0 GDN step using modulo head pairing (`kh = h % k_heads`, matching Edge0/GGUF semantics).
// Grid: `(v_heads, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void edge0_gdn_step_full_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ a_logits,
    const float* __restrict__ b_logits,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int dk,
    int dv,
    float eps
) {
    __shared__ float s_red[4];
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (h >= v_heads || tid >= dv) return;

    const int kh = h % k_heads;
    const int qk_dim = k_heads * dk;
    const float* q_raw = qkv_conv + static_cast<size_t>(kh) * dk;
    const float* k_raw = qkv_conv + qk_dim + static_cast<size_t>(kh) * dk;
    const float* v_raw = qkv_conv + 2 * qk_dim + static_cast<size_t>(h) * dv;

    const float qv = (tid < dk) ? q_raw[tid] : 0.0f;
    const float kv = (tid < dk) ? k_raw[tid] : 0.0f;
    const float q_sq = block_sum_f32<128>(qv * qv, s_red);
    const float k_sq = block_sum_f32<128>(kv * kv, s_red);

    if (tid < dk) {
        s_q[tid] = qv * rsqrtf(q_sq + eps) * rsqrtf(static_cast<float>(dk));
        s_k[tid] = kv * rsqrtf(k_sq + eps);
    }
    __syncthreads();

    const float ax = a_logits[h] + bf16_to_f32(dt_bias_bf16[h]);
    const float sp = (ax > 20.0f) ? ax : log1pf(expf(ax));
    const float decay = expf(-expf(bf16_to_f32(a_log_bf16[h])) * sp);
    const float beta = 1.0f / (1.0f + expf(-b_logits[h]));

    float* S_h = state_f32 + static_cast<size_t>(h) * dk * dv + tid;
    float mem = 0.0f;
    for (int i = 0; i < dk; ++i) {
        mem = __builtin_fmaf(S_h[static_cast<size_t>(i) * dv] * decay, s_k[i], mem);
    }

    const float delta = beta * (v_raw[tid] - mem);
    float y_col = 0.0f;
    for (int i = 0; i < dk; ++i) {
        float* dst = S_h + static_cast<size_t>(i) * dv;
        const float nval = __builtin_fmaf(s_k[i], delta, (*dst) * decay);
        *dst = nval;
        y_col = __builtin_fmaf(nval, s_q[i], y_col);
    }

    const float y_sq = block_sum_f32<128>(y_col * y_col, s_red);
    const float inv_y = rsqrtf(y_sq / static_cast<float>(dv) + eps);
    const float nw = bf16_to_f32(norm_w_bf16[tid]);
    const float zv = z[static_cast<size_t>(h) * dv + tid];
    out_f32[static_cast<size_t>(h) * dv + tid] = (y_col * inv_y * nw) / (1.0f + expf(-zv));
}
