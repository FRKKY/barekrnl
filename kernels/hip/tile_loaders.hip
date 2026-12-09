#include "dequant_tile.hiph"

// Quant-agnostic Wave32 TileLoader<Fmt> templates (zero MALL thrashing, 0 B spill).
// Supports: GGUF (Q8_0, Q4_K, Q6_K), SafeTensors (F16, BF16, FP8_E4M3FN, FP8_E4M3FNUZ).

struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct __attribute__((packed)) BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct __attribute__((packed)) BlockQ6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t sc[16];
    uint16_t d;
};

__device__ __forceinline__ void gguf_scale_min_k4(int j, const uint8_t* scales, float& sc, float& mn) {
    uint8_t s_u, m_u;
    if (j < 4) {
        s_u = scales[j] & 63u;
        m_u = scales[j + 4] & 63u;
    } else {
        s_u = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
        m_u = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    sc = static_cast<float>(s_u);
    mn = static_cast<float>(m_u);
}

enum class TileWeightFmt : int {
    Q8_0 = 0,
    Q4_K = 1,
    Q6_K = 2,
    F16 = 3,
    BF16 = 4,
    FP8E4M3FN = 5,
    FP8E4M3FNUZ = 6,
};

template <TileWeightFmt Fmt, int MaxM>
__device__ __forceinline__ void tile_row_dot_m(
    const uint8_t* __restrict__ row_ptr,
    const float* __restrict__ x_m,
    int in_dim,
    int M,
    int lane,
    float (&acc)[MaxM]
) {
    if constexpr (Fmt == TileWeightFmt::Q8_0) {
        const int nb = in_dim >> 5;
        const BlockQ8_0* __restrict__ blks = reinterpret_cast<const BlockQ8_0*>(row_ptr);
        for (int b = 0; b < nb; ++b) {
            const float w = static_cast<float>(blks[b].qs[lane]) * f16_bits_to_f32(blks[b].d);
            const int k = (b << 5) + lane;
#pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) acc[m] = __builtin_fmaf(w, x_m[static_cast<size_t>(m) * in_dim + k], acc[m]);
            }
        }
    } else if constexpr (Fmt == TileWeightFmt::Q4_K) {
        const int nb = in_dim >> 8;
        const BlockQ4_K* __restrict__ blks = reinterpret_cast<const BlockQ4_K*>(row_ptr);
        for (int b = 0; b < nb; ++b) {
            const BlockQ4_K& blk = blks[b];
            const float d = f16_bits_to_f32(blk.d);
            const float dmin = f16_bits_to_f32(blk.dmin);
            int is = 0;
#pragma unroll
            for (int j = 0; j < 256; j += 64) {
                float sc1, mn1, sc2, mn2;
                gguf_scale_min_k4(is, blk.scales, sc1, mn1);
                gguf_scale_min_k4(is + 1, blk.scales, sc2, mn2);
                const float d1 = d * sc1, dm1 = dmin * mn1;
                const float d2 = d * sc2, dm2 = dmin * mn2;
                const uint8_t q = blk.qs[(j >> 1) + lane];
                const float w0 = __builtin_fmaf(d1, static_cast<float>(q & 0x0Fu), -dm1);
                const float w1 = __builtin_fmaf(d2, static_cast<float>(q >> 4), -dm2);
                const int k0 = (b << 8) + j + lane;
                const int k1 = k0 + 32;
#pragma unroll
                for (int m = 0; m < MaxM; ++m) {
                    if (m < M) {
                        const float* xm = x_m + static_cast<size_t>(m) * in_dim;
                        acc[m] = __builtin_fmaf(w0, xm[k0], acc[m]);
                        acc[m] = __builtin_fmaf(w1, xm[k1], acc[m]);
                    }
                }
                is += 2;
            }
        }
    } else if constexpr (Fmt == TileWeightFmt::Q6_K) {
        // Each lane owns four consecutive `ql` bytes (eight weights) per block, so a block costs one
        // u32 of low nibbles, one u32 of high bits and two float4 of x instead of byte-wide loads.
        // Half n, byte column l: weight l uses ql[l] low nibble, l+32 uses ql[l+32] low, l+64 and
        // l+96 use the high nibbles; qh[l] carries the four 2-bit tops; scale index (l>>4) + {0,2,4,6}.
        const int nb = in_dim >> 8;
        const BlockQ6_K* __restrict__ blks = reinterpret_cast<const BlockQ6_K*>(row_ptr);
        const int half = lane >> 4;
        const int hi_col = (lane >> 3) & 1;
        const int g4 = (lane & 7) << 2;
        const int ql_off = half * 64 + hi_col * 32 + g4;
        const int qh_off = half * 32 + g4;
        const int sc_off = half * 8 + (g4 >> 4) + hi_col * 2;
        const int qh_sh = hi_col * 2;
        const int k_off = half * 128 + hi_col * 32 + g4;
        for (int b = 0; b < nb; ++b) {
            const BlockQ6_K& blk = blks[b];
            uint32_t qlw, qhw;
            __builtin_memcpy(&qlw, blk.ql + ql_off, 4);
            __builtin_memcpy(&qhw, blk.qh + qh_off, 4);
            const float d = f16_bits_to_f32(blk.d);
            const float d_lo = d * static_cast<float>(blk.sc[sc_off]);
            const float d_hi = d * static_cast<float>(blk.sc[sc_off + 4]);
            float w_lo[4], w_hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qb = (qlw >> (8 * i)) & 0xFFu;
                const uint32_t hb = ((qhw >> (8 * i)) & 0xFFu) >> qh_sh;
                w_lo[i] = d_lo * static_cast<float>(static_cast<int>((qb & 0x0Fu) | ((hb & 3u) << 4)) - 32);
                w_hi[i] = d_hi * static_cast<float>(static_cast<int>((qb >> 4) | (((hb >> 4) & 3u) << 4)) - 32);
            }
            const int k = (b << 8) + k_off;
#pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    const float* xm = x_m + static_cast<size_t>(m) * in_dim + k;
                    float4 xl, xh;
                    __builtin_memcpy(&xl, xm, 16);
                    __builtin_memcpy(&xh, xm + 64, 16);
                    float t = acc[m];
                    t = __builtin_fmaf(w_lo[0], xl.x, t);
                    t = __builtin_fmaf(w_lo[1], xl.y, t);
                    t = __builtin_fmaf(w_lo[2], xl.z, t);
                    t = __builtin_fmaf(w_lo[3], xl.w, t);
                    t = __builtin_fmaf(w_hi[0], xh.x, t);
                    t = __builtin_fmaf(w_hi[1], xh.y, t);
                    t = __builtin_fmaf(w_hi[2], xh.z, t);
                    t = __builtin_fmaf(w_hi[3], xh.w, t);
                    acc[m] = t;
                }
            }
        }
    } else if constexpr (Fmt == TileWeightFmt::F16 || Fmt == TileWeightFmt::BF16) {
        const uint16_t* __restrict__ w16 = reinterpret_cast<const uint16_t*>(row_ptr);
        for (int k = lane * 8; k + 7 < in_dim; k += 256) {
            const uint4 raw = load_nt_u32x4(w16 + k);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            float wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t lo = static_cast<uint16_t>(words[i] & 0xFFFFu);
                const uint16_t hi = static_cast<uint16_t>(words[i] >> 16);
                if constexpr (Fmt == TileWeightFmt::F16) {
                    wv[2 * i + 0] = f16_bits_to_f32(lo);
                    wv[2 * i + 1] = f16_bits_to_f32(hi);
                } else {
                    wv[2 * i + 0] = bf16_to_f32(lo);
                    wv[2 * i + 1] = bf16_to_f32(hi);
                }
            }
#pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    const float4 x0 = *reinterpret_cast<const float4*>(x_m + static_cast<size_t>(m) * in_dim + k);
                    const float4 x1 = *reinterpret_cast<const float4*>(x_m + static_cast<size_t>(m) * in_dim + k + 4);
                    acc[m] = __builtin_fmaf(wv[0], x0.x, acc[m]);
                    acc[m] = __builtin_fmaf(wv[1], x0.y, acc[m]);
                    acc[m] = __builtin_fmaf(wv[2], x0.z, acc[m]);
                    acc[m] = __builtin_fmaf(wv[3], x0.w, acc[m]);
                    acc[m] = __builtin_fmaf(wv[4], x1.x, acc[m]);
                    acc[m] = __builtin_fmaf(wv[5], x1.y, acc[m]);
                    acc[m] = __builtin_fmaf(wv[6], x1.z, acc[m]);
                    acc[m] = __builtin_fmaf(wv[7], x1.w, acc[m]);
                }
            }
        }
        const int tail0 = (in_dim & ~255) + lane;
        for (int k = tail0; k < in_dim; k += 32) {
            const float w = (Fmt == TileWeightFmt::F16) ? f16_bits_to_f32(w16[k]) : bf16_to_f32(w16[k]);
#pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) acc[m] = __builtin_fmaf(w, x_m[static_cast<size_t>(m) * in_dim + k], acc[m]);
            }
        }
    } else {
        for (int k = lane * 16; k + 15 < in_dim; k += 512) {
            const uint4 raw = load_nt_u32x4(row_ptr + k);
            const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
            float wv[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t u = words[i];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint8_t byte = static_cast<uint8_t>((u >> (8 * b)) & 0xFFu);
                    wv[i * 4 + b] = (Fmt == TileWeightFmt::FP8E4M3FN)
                        ? fp8_e4m3fn_to_f32(byte)
                        : fp8_e4m3fnuz_to_f32(byte);
                }
            }
#pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) {
                    const float* xm = x_m + static_cast<size_t>(m) * in_dim + k;
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float4 xv = *reinterpret_cast<const float4*>(xm + g * 4);
                        acc[m] = __builtin_fmaf(wv[g * 4 + 0], xv.x, acc[m]);
                        acc[m] = __builtin_fmaf(wv[g * 4 + 1], xv.y, acc[m]);
                        acc[m] = __builtin_fmaf(wv[g * 4 + 2], xv.z, acc[m]);
                        acc[m] = __builtin_fmaf(wv[g * 4 + 3], xv.w, acc[m]);
                    }
                }
            }
        }
        const int tail0 = (in_dim & ~511) + lane;
        for (int k = tail0; k < in_dim; k += 32) {
            const float w = (Fmt == TileWeightFmt::FP8E4M3FN)
                ? fp8_e4m3fn_to_f32(row_ptr[k])
                : fp8_e4m3fnuz_to_f32(row_ptr[k]);
#pragma unroll
            for (int m = 0; m < MaxM; ++m) {
                if (m < M) acc[m] = __builtin_fmaf(w, x_m[static_cast<size_t>(m) * in_dim + k], acc[m]);
            }
        }
    }
}

template <TileWeightFmt Fmt, int MaxM>
__device__ __forceinline__ void tile_gemm_m_core(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x_m,
    float* __restrict__ y_m,
    int out_dim,
    int in_dim,
    int row_stride_bytes,
    int M
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= out_dim) return;

    float acc[MaxM] = {};
    const uint8_t* row_ptr = w_bytes + static_cast<size_t>(row) * row_stride_bytes;
    tile_row_dot_m<Fmt, MaxM>(row_ptr, x_m, in_dim, M, lane, acc);

#pragma unroll
    for (int m = 0; m < MaxM; ++m) {
        if (m < M) {
            const float sum = wave_sum_f32(acc[m]);
            if (lane == 0) y_m[static_cast<size_t>(m) * out_dim + row] = sum;
        }
    }
}

#define DEFINE_TILE_GEMM_KERNEL(NAME, FMT, MAXM) \
extern "C" __global__ __launch_bounds__(256) \
void NAME( \
    const uint8_t* __restrict__ w_bytes, \
    const float* __restrict__ x_m, \
    float* __restrict__ y_m, \
    int out_dim, \
    int in_dim, \
    int row_stride_bytes, \
    int M \
) { \
    /* A full batch folds M to a constant, which removes the per-element row guard. */ \
    if (M == MAXM) tile_gemm_m_core<FMT, MAXM>(w_bytes, x_m, y_m, out_dim, in_dim, row_stride_bytes, MAXM); \
    else tile_gemm_m_core<FMT, MAXM>(w_bytes, x_m, y_m, out_dim, in_dim, row_stride_bytes, M); \
}

DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_q8_0_f32, TileWeightFmt::Q8_0, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_q4_k_f32, TileWeightFmt::Q4_K, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_q6_k_f32, TileWeightFmt::Q6_K, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_f16_f32, TileWeightFmt::F16, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_bf16_f32, TileWeightFmt::BF16, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_fp8_fn_f32, TileWeightFmt::FP8E4M3FN, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m8_fp8_fnuz_f32, TileWeightFmt::FP8E4M3FNUZ, 8)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m1_q8_0_f32, TileWeightFmt::Q8_0, 1)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m1_q6_k_f32, TileWeightFmt::Q6_K, 1)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m1_bf16_f32, TileWeightFmt::BF16, 1)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m2_q8_0_f32, TileWeightFmt::Q8_0, 2)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m2_q6_k_f32, TileWeightFmt::Q6_K, 2)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m2_bf16_f32, TileWeightFmt::BF16, 2)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m4_q8_0_f32, TileWeightFmt::Q8_0, 4)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m4_q6_k_f32, TileWeightFmt::Q6_K, 4)
DEFINE_TILE_GEMM_KERNEL(tile_gemm_m4_bf16_f32, TileWeightFmt::BF16, 4)

template <TileWeightFmt Fmt>
__device__ __forceinline__ void tile_moe_grouped_core(
    const uint64_t* __restrict__ expert_ptrs,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const int* __restrict__ tok_ids,
    const float* __restrict__ x_m,
    float* __restrict__ y_out_m,
    int out_dim,
    int in_dim,
    int row_stride_bytes,
    int n_pairs
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const int pair = static_cast<int>(blockIdx.y);
    if (row >= out_dim || pair >= n_pairs) return;

    const int ex = expert_ids[pair];
    if (ex < 0) return;
    const int tok = tok_ids[pair];
    const float wt = expert_weights[pair];
    const uint8_t* w_base = reinterpret_cast<const uint8_t*>(expert_ptrs[ex]);
    const uint8_t* row_ptr = w_base + static_cast<size_t>(row) * row_stride_bytes;
    const float* x_tok = x_m + static_cast<size_t>(tok) * in_dim;

    float acc[1] = {0.0f};
    tile_row_dot_m<Fmt, 1>(row_ptr, x_tok, in_dim, 1, lane, acc);
    const float sum = wave_sum_f32(acc[0]);
    if (lane == 0) {
        atomicAdd(&y_out_m[static_cast<size_t>(tok) * out_dim + row], sum * wt);
    }
}

#define DEFINE_TILE_MOE_KERNEL(NAME, FMT) \
extern "C" __global__ __launch_bounds__(256) \
void NAME( \
    const uint64_t* __restrict__ expert_ptrs, \
    const int* __restrict__ expert_ids, \
    const float* __restrict__ expert_weights, \
    const int* __restrict__ tok_ids, \
    const float* __restrict__ x_m, \
    float* __restrict__ y_out_m, \
    int out_dim, \
    int in_dim, \
    int row_stride_bytes, \
    int n_pairs \
) { \
    tile_moe_grouped_core<FMT>(expert_ptrs, expert_ids, expert_weights, tok_ids, x_m, y_out_m, out_dim, in_dim, row_stride_bytes, n_pairs); \
}

DEFINE_TILE_MOE_KERNEL(tile_moe_grouped_q8_0_f32, TileWeightFmt::Q8_0)
DEFINE_TILE_MOE_KERNEL(tile_moe_grouped_q4_k_f32, TileWeightFmt::Q4_K)
DEFINE_TILE_MOE_KERNEL(tile_moe_grouped_q6_k_f32, TileWeightFmt::Q6_K)
DEFINE_TILE_MOE_KERNEL(tile_moe_grouped_f16_f32, TileWeightFmt::F16)
DEFINE_TILE_MOE_KERNEL(tile_moe_grouped_bf16_f32, TileWeightFmt::BF16)
DEFINE_TILE_MOE_KERNEL(tile_moe_grouped_fp8_fn_f32, TileWeightFmt::FP8E4M3FN)


// Single-token routed MoE straight from raw GGUF expert stacks ([num_experts, rows, cols] contiguous).
// gate/up: mid[slot * inter + r] = silu(Wg[e][r] . x) * (Wu[e][r] . x), e = expert_ids[slot].
template <TileWeightFmt Fmt>
__device__ __forceinline__ void moe_gguf_gate_up_core(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const int* __restrict__ expert_ids,
    const float* __restrict__ x,
    float* __restrict__ mid,
    int inter,
    int in_dim,
    int row_stride_bytes,
    uint64_t expert_stride_bytes,
    int top_k
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    const int slot = static_cast<int>(blockIdx.y);
    if (row >= inter || slot >= top_k) return;
    // blockIdx.z selects the token; the single-token launch uses grid z = 1.
    const size_t tok = blockIdx.z;
    expert_ids += tok * top_k;
    x += tok * in_dim;
    mid += tok * top_k * inter;
    const size_t off = static_cast<size_t>(expert_ids[slot]) * expert_stride_bytes
        + static_cast<size_t>(row) * row_stride_bytes;
    float ag[1] = {0.0f};
    float au[1] = {0.0f};
    tile_row_dot_m<Fmt, 1>(wg + off, x, in_dim, 1, lane, ag);
    tile_row_dot_m<Fmt, 1>(wu + off, x, in_dim, 1, lane, au);
    const float g = wave_sum_f32(ag[0]);
    const float u = wave_sum_f32(au[0]);
    if (lane == 0) {
        mid[static_cast<size_t>(slot) * inter + row] = g / (1.0f + expf(-g)) * u;
    }
}

// down + combine: out[r] = shared_weight * shared_down[r] + sum_slot expert_weights[slot] * (Wd[e][r] . mid[slot]).
template <TileWeightFmt Fmt>
__device__ __forceinline__ void moe_gguf_down_combine_core(
    const uint8_t* __restrict__ wd,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const float* __restrict__ mid,
    const float* __restrict__ shared_down,
    const float* __restrict__ shared_weight,
    float* __restrict__ out,
    int out_dim,
    int inter,
    int row_stride_bytes,
    uint64_t expert_stride_bytes,
    int top_k
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    if (row >= out_dim) return;
    const size_t tok = blockIdx.z;
    expert_ids += tok * top_k;
    expert_weights += tok * top_k;
    mid += tok * top_k * inter;
    shared_down += tok * out_dim;
    shared_weight += tok;
    out += tok * out_dim;
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const size_t off = static_cast<size_t>(expert_ids[slot]) * expert_stride_bytes
            + static_cast<size_t>(row) * row_stride_bytes;
        float acc[1] = {0.0f};
        tile_row_dot_m<Fmt, 1>(wd + off, mid + static_cast<size_t>(slot) * inter, inter, 1, lane, acc);
        total = __builtin_fmaf(expert_weights[slot], acc[0], total);
    }
    total = wave_sum_f32(total);
    if (lane == 0) {
        out[row] = __builtin_fmaf(shared_weight[0], shared_down[row], total);
    }
}

#define DEFINE_MOE_GGUF_KERNELS(GU_NAME, DN_NAME, FMT) \
extern "C" __global__ __launch_bounds__(256) \
void GU_NAME(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, const int* __restrict__ expert_ids, \
    const float* __restrict__ x, float* __restrict__ mid, int inter, int in_dim, int row_stride_bytes, \
    uint64_t expert_stride_bytes, int top_k) { \
    moe_gguf_gate_up_core<FMT>(wg, wu, expert_ids, x, mid, inter, in_dim, row_stride_bytes, expert_stride_bytes, top_k); \
} \
extern "C" __global__ __launch_bounds__(256) \
void DN_NAME(const uint8_t* __restrict__ wd, const int* __restrict__ expert_ids, const float* __restrict__ expert_weights, \
    const float* __restrict__ mid, const float* __restrict__ shared_down, const float* __restrict__ shared_weight, \
    float* __restrict__ out, int out_dim, int inter, int row_stride_bytes, uint64_t expert_stride_bytes, int top_k) { \
    moe_gguf_down_combine_core<FMT>(wd, expert_ids, expert_weights, mid, shared_down, shared_weight, out, out_dim, inter, \
        row_stride_bytes, expert_stride_bytes, top_k); \
}

DEFINE_MOE_GGUF_KERNELS(moe_gguf_gate_up_q6_k_f32, moe_gguf_down_combine_q6_k_f32, TileWeightFmt::Q6_K)
DEFINE_MOE_GGUF_KERNELS(moe_gguf_gate_up_q8_0_f32, moe_gguf_down_combine_q8_0_f32, TileWeightFmt::Q8_0)

// Raw GGUF rows -> row-major f16 `[out_dim][in_dim]`. Drop-in for `exl3_dequant_wht_experts_f16_k`:
// same argument list and grid `(out_dim / 128, in_dim / 128, batch_experts)`, block `(256, 1, 1)`.
// The k2 slot carries the ggml type (8 = Q8_0, 14 = Q6_K, 30 = BF16); the expert stride is in u32 units.
extern "C" __global__ __launch_bounds__(256)
void gguf_dequant_f16_k(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__,
    const uint16_t* __restrict__,
    const int* __restrict__ rank_expert_opt,
    __half* __restrict__ dst_w_f16,
    int rank_start_idx,
    int batch_experts,
    int in_dim,
    int out_dim,
    int ggml_type,
    int,
    int,
    int,
    size_t stride_u32,
    size_t,
    size_t,
    size_t dst_exp_stride_u16,
    size_t dst_row_offset_u16
) {
    const int b = static_cast<int>(blockIdx.z);
    const int n0 = static_cast<int>(blockIdx.x) * 128;
    const int k0 = static_cast<int>(blockIdx.y) * 128;
    if (b >= batch_experts || n0 >= out_dim || k0 >= in_dim) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int eid = rank_expert_opt ? rank_expert_opt[rank_start_idx + b] : 0;
    const size_t row_bytes = ggml_type == 8 ? static_cast<size_t>(in_dim >> 5) * 34
        : ggml_type == 14 ? static_cast<size_t>(in_dim >> 8) * 210
        : static_cast<size_t>(in_dim) * 2;
    const uint8_t* const src = w + static_cast<size_t>(eid) * stride_u32 * 4;
    __half* const dst = dst_w_f16 + static_cast<size_t>(b) * dst_exp_stride_u16 + dst_row_offset_u16;
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int r = n0 + p * 8 + wave;
        if (r >= out_dim) return;
        const uint8_t* const row = src + static_cast<size_t>(r) * row_bytes;
        float v[4];
        if (ggml_type == 8) {
            const BlockQ8_0* const blks = reinterpret_cast<const BlockQ8_0*>(row) + (k0 >> 5);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = static_cast<float>(blks[i].qs[lane]) * f16_bits_to_f32(blks[i].d);
            }
        } else if (ggml_type == 14) {
            const BlockQ6_K& blk = reinterpret_cast<const BlockQ6_K*>(row)[k0 >> 8];
            const int n128 = (k0 >> 7) & 1;
            const float d = f16_bits_to_f32(blk.d);
            const int is = lane >> 4;
            const uint8_t* const qlp = blk.ql + n128 * 64;
            const int8_t* const scp = blk.sc + n128 * 8;
            const uint8_t qlo0 = qlp[lane];
            const uint8_t qlo1 = qlp[lane + 32];
            const uint8_t qh = blk.qh[n128 * 32 + lane];
            const int q[4] = {
                static_cast<int>((qlo0 & 0x0Fu) | ((qh & 3u) << 4)) - 32,
                static_cast<int>((qlo1 & 0x0Fu) | (((qh >> 2) & 3u) << 4)) - 32,
                static_cast<int>((qlo0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32,
                static_cast<int>((qlo1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32,
            };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = d * static_cast<float>(scp[is + 2 * i]) * static_cast<float>(q[i]);
            }
        } else {
            const uint16_t* const w16 = reinterpret_cast<const uint16_t*>(row) + k0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i] = bf16_to_f32(w16[i * 32 + lane]);
            }
        }
        __half* const out = dst + static_cast<size_t>(r) * in_dim + k0 + lane;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i * 32] = __float2half_rn(v[i]);
        }
    }
}

// Undo the 128-wide Walsh-Hadamard rotation of an f16 activation: `xh [M][dim]` f16 -> `y [M][dim]` f32.
// The rotation is its own inverse under the 1/sqrt(128) scale. Grid `(dim / 128, M)`, block `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void gguf_unwht128_f16_m_k(const uint16_t* __restrict__ xh, float* __restrict__ y, int dim, int M) {
    const int j = static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int blk = static_cast<int>(blockIdx.x);
    if (m >= M || (blk + 1) * 128 > dim) return;
    const size_t base = static_cast<size_t>(m) * dim + static_cast<size_t>(blk) * 128;
    float acc = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float v = f16_bits_to_f32(xh[base + i]);
        acc += (__builtin_popcount(i & j) & 1) ? -v : v;
    }
    y[base + j] = acc * 0.088388347648f;
}

// Residual write into every hyper-connection stream: `h[m][s][i] += inj[m][s] * y[m][i]`.
// Grid `(ceil(d / 256), M)`, block `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gguf_hc_inject_m_k(const float* __restrict__ y, float* __restrict__ h, const float* __restrict__ inj, int d, int s, int M) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (i >= d || m >= M) return;
    const float v = y[static_cast<size_t>(m) * d + i];
    for (int st = 0; st < s; ++st) {
        float* dst = h + (static_cast<size_t>(m) * s + st) * d + i;
        *dst = __builtin_fmaf(inj[m * s + st], v, *dst);
    }
}
