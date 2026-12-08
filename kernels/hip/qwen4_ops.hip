#include "common_wave32.hiph"
#include <math.h>

__device__ __forceinline__ uint32_t load_nt_u32_q4(const void* ptr) {
#if defined(__AMDGCN__)
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint2 load_nt_u32x2_q4(const void* ptr) {
#if defined(__AMDGCN__)
    const uint64_t v = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(ptr));
    return make_uint2(static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32));
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ float f16_round_f32(float v) {
    return __half2float(__float2half_rn(v));
}

template <typename KvT>
__device__ __forceinline__ float qsa_kv_load(const KvT* p, size_t idx);
template <>
__device__ __forceinline__ float qsa_kv_load<float>(const float* p, size_t idx) {
    return p[idx];
}
template <>
__device__ __forceinline__ float qsa_kv_load<__half>(const __half* p, size_t idx) {
    return __half2float(p[idx]);
}

template <typename KvT>
__device__ __forceinline__ void qsa_kv_store(KvT* p, size_t idx, float v);
template <>
__device__ __forceinline__ void qsa_kv_store<float>(float* p, size_t idx, float v) {
    p[idx] = v;
}
template <>
__device__ __forceinline__ void qsa_kv_store<__half>(__half* p, size_t idx, float v) {
    p[idx] = __float2half_rn(v);
}

typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void hc8_dequant4_h2(
    uint32_t w_u32,
    uint16_t sc_u16,
    f16x2& out_a,
    f16x2& out_b
) {
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const f16x2 bias = {(_Float16)1152.0f, (_Float16)1152.0f};
    const f16x2 sc = {sc_h, sc_h};
#if defined(__AMDGCN__)
    const f16x2 lo = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04010400u));
    const f16x2 hi = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04030402u));
#else
    const f16x2 lo = {(_Float16)(1024 + (w_u32 & 0xFFu)), (_Float16)(1024 + ((w_u32 >> 8) & 0xFFu))};
    const f16x2 hi = {(_Float16)(1024 + ((w_u32 >> 16) & 0xFFu)), (_Float16)(1024 + (w_u32 >> 24))};
#endif
    out_a = (lo - bias) * sc;
    out_b = (hi - bias) * sc;
}

__device__ __forceinline__ float4 hc8_dequant4_f32(
    uint32_t w_u32,
    uint16_t sc_u16
) {
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const f16x2 bias = {(_Float16)1152.0f, (_Float16)1152.0f};
    const f16x2 sc = {sc_h, sc_h};
#if defined(__AMDGCN__)
    const f16x2 lo = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04010400u));
    const f16x2 hi = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04030402u));
#else
    const f16x2 lo = {(_Float16)(1024 + (w_u32 & 0xFFu)), (_Float16)(1024 + ((w_u32 >> 8) & 0xFFu))};
    const f16x2 hi = {(_Float16)(1024 + ((w_u32 >> 16) & 0xFFu)), (_Float16)(1024 + (w_u32 >> 24))};
#endif
    const f16x2 a = (lo - bias) * sc;
    const f16x2 b = (hi - bias) * sc;
    return make_float4(static_cast<float>(a[0]), static_cast<float>(a[1]), static_cast<float>(b[0]), static_cast<float>(b[1]));
}

__device__ __forceinline__ float hc8_dequant4_fdot2_f32(
    uint32_t w_u32,
    uint16_t sc_u16,
    const __half* t_ptr,
    float acc
) {
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const f16x2 bias = {(_Float16)1152.0f, (_Float16)1152.0f};
    const f16x2 sc = {sc_h, sc_h};
#if defined(__AMDGCN__)
    const f16x2 lo = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04010400u));
    const f16x2 hi = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04030402u));
    const f16x2 a = (lo - bias) * sc;
    const f16x2 b = (hi - bias) * sc;
    const f16x2 t0 = *reinterpret_cast<const f16x2*>(t_ptr);
    const f16x2 t1 = *reinterpret_cast<const f16x2*>(t_ptr + 2);
    acc = __builtin_amdgcn_fdot2(a, t0, acc, false);
    acc = __builtin_amdgcn_fdot2(b, t1, acc, false);
    return acc;
#else
    const float4 w = hc8_dequant4_f32(w_u32, sc_u16);
    acc = __builtin_fmaf(w.x, __half2float(t_ptr[0]), acc);
    acc = __builtin_fmaf(w.y, __half2float(t_ptr[1]), acc);
    acc = __builtin_fmaf(w.z, __half2float(t_ptr[2]), acc);
    acc = __builtin_fmaf(w.w, __half2float(t_ptr[3]), acc);
    return acc;
#endif
}

__device__ __forceinline__ void hc4_dequant4_f16x2(
    uint32_t w_u32,
    uint16_t sc_u16,
    f16x2& a0,
    f16x2& b0,
    f16x2& a1,
    f16x2& b1
) {
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const f16x2 bias = {(_Float16)1032.0f, (_Float16)1032.0f};
    const f16x2 sc = {sc_h, sc_h};
#if defined(__AMDGCN__)
    const uint32_t ev = w_u32 & 0x0F0F0F0Fu;
    const uint32_t od = (w_u32 >> 4) & 0x0F0F0F0Fu;
    const uint32_t e02 = __builtin_amdgcn_perm(0x64646464u, ev, 0x04010400u);
    const uint32_t o13 = __builtin_amdgcn_perm(0x64646464u, od, 0x04010400u);
    const uint32_t e46 = __builtin_amdgcn_perm(0x64646464u, ev, 0x04030402u);
    const uint32_t o57 = __builtin_amdgcn_perm(0x64646464u, od, 0x04030402u);
    const f16x2 p01 = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(o13, e02, 0x05040100u));
    const f16x2 p23 = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(o13, e02, 0x07060302u));
    const f16x2 p45 = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(o57, e46, 0x05040100u));
    const f16x2 p67 = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(o57, e46, 0x07060302u));
#else
    const f16x2 p01 = {(_Float16)(1024 + (w_u32 & 0xFu)), (_Float16)(1024 + ((w_u32 >> 4) & 0xFu))};
    const f16x2 p23 = {(_Float16)(1024 + ((w_u32 >> 8) & 0xFu)), (_Float16)(1024 + ((w_u32 >> 12) & 0xFu))};
    const f16x2 p45 = {(_Float16)(1024 + ((w_u32 >> 16) & 0xFu)), (_Float16)(1024 + ((w_u32 >> 20) & 0xFu))};
    const f16x2 p67 = {(_Float16)(1024 + ((w_u32 >> 24) & 0xFu)), (_Float16)(1024 + (w_u32 >> 28))};
#endif
    a0 = (p01 - bias) * sc;
    b0 = (p23 - bias) * sc;
    a1 = (p45 - bias) * sc;
    b1 = (p67 - bias) * sc;
}

__device__ __forceinline__ void hc8_dequant4_f16x2(
    uint32_t w_u32,
    uint16_t sc_u16,
    f16x2& a,
    f16x2& b
) {
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const f16x2 bias = {(_Float16)1152.0f, (_Float16)1152.0f};
    const f16x2 sc = {sc_h, sc_h};
#if defined(__AMDGCN__)
    const f16x2 lo = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04010400u));
    const f16x2 hi = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04030402u));
#else
    const f16x2 lo = {(_Float16)(1024 + (w_u32 & 0xFFu)), (_Float16)(1024 + ((w_u32 >> 8) & 0xFFu))};
    const f16x2 hi = {(_Float16)(1024 + ((w_u32 >> 16) & 0xFFu)), (_Float16)(1024 + (w_u32 >> 24))};
#endif
    a = (lo - bias) * sc;
    b = (hi - bias) * sc;
}

__device__ __forceinline__ float hc8_fdot2_f32x4(
    f16x2 w_a,
    f16x2 w_b,
    const float4 x,
    float acc
) {
    const f16x2 x01 = {static_cast<_Float16>(x.x), static_cast<_Float16>(x.y)};
    const f16x2 x23 = {static_cast<_Float16>(x.z), static_cast<_Float16>(x.w)};
#if defined(__AMDGCN__)
    acc = __builtin_amdgcn_fdot2(w_a, x01, acc, false);
    acc = __builtin_amdgcn_fdot2(w_b, x23, acc, false);
#else
    acc = __builtin_fmaf(static_cast<float>(w_a[0]), static_cast<float>(x01[0]), acc);
    acc = __builtin_fmaf(static_cast<float>(w_a[1]), static_cast<float>(x01[1]), acc);
    acc = __builtin_fmaf(static_cast<float>(w_b[0]), static_cast<float>(x23[0]), acc);
    acc = __builtin_fmaf(static_cast<float>(w_b[1]), static_cast<float>(x23[1]), acc);
#endif
    return acc;
}

__device__ __forceinline__ float hc8_fdot2_h4_f32(
    f16x2 w_a,
    f16x2 w_b,
    uint32_t x_lo,
    uint32_t x_hi,
    float acc
) {
    const f16x2 x01 = *reinterpret_cast<const f16x2*>(&x_lo);
    const f16x2 x23 = *reinterpret_cast<const f16x2*>(&x_hi);
#if defined(__AMDGCN__)
    acc = __builtin_amdgcn_fdot2(w_a, x01, acc, false);
    acc = __builtin_amdgcn_fdot2(w_b, x23, acc, false);
#else
    acc = __builtin_fmaf(static_cast<float>(w_a[0]), static_cast<float>(x01[0]), acc);
    acc = __builtin_fmaf(static_cast<float>(w_a[1]), static_cast<float>(x01[1]), acc);
    acc = __builtin_fmaf(static_cast<float>(w_b[0]), static_cast<float>(x23[0]), acc);
    acc = __builtin_fmaf(static_cast<float>(w_b[1]), static_cast<float>(x23[1]), acc);
#endif
    return acc;
}

__device__ __forceinline__ float hc8_dequant4_dot_f32(
    uint32_t w_u32,
    uint16_t sc_u16,
    const float4 x,
    float acc
) {
    const float4 w = hc8_dequant4_f32(w_u32, sc_u16);
    acc = __builtin_fmaf(w.x, x.x, acc);
    acc = __builtin_fmaf(w.y, x.y, acc);
    acc = __builtin_fmaf(w.z, x.z, acc);
    acc = __builtin_fmaf(w.w, x.w, acc);
    return acc;
}

__device__ __forceinline__ float hc8_dequant4_dot_ptr_f32(
    uint32_t w_u32,
    uint16_t sc_u16,
    const float* __restrict__ xp,
    float acc
) {
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const f16x2 bias = {(_Float16)1152.0f, (_Float16)1152.0f};
    const f16x2 sc = {sc_h, sc_h};
#if defined(__AMDGCN__)
    const f16x2 lo = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04010400u));
    const f16x2 hi = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, w_u32, 0x04030402u));
#else
    const f16x2 lo = {(_Float16)(1024 + (w_u32 & 0xFFu)), (_Float16)(1024 + ((w_u32 >> 8) & 0xFFu))};
    const f16x2 hi = {(_Float16)(1024 + ((w_u32 >> 16) & 0xFFu)), (_Float16)(1024 + (w_u32 >> 24))};
#endif
    const f16x2 a = (lo - bias) * sc;
    const f16x2 b = (hi - bias) * sc;
    acc = __builtin_fmaf(static_cast<float>(a[0]), xp[0], acc);
    acc = __builtin_fmaf(static_cast<float>(a[1]), xp[1], acc);
    acc = __builtin_fmaf(static_cast<float>(b[0]), xp[2], acc);
    acc = __builtin_fmaf(static_cast<float>(b[1]), xp[3], acc);
    return acc;
}

__device__ __forceinline__ uint4 load_nt_u32x4_q4(const void* ptr) {
    return load_nt_u32x4(ptr);
}

// Fast Wave32 F16 GEMV (2 rows/wave, 16 rows/WG, zero LDS, preserves 32 MB MALL).
extern "C" __global__ __launch_bounds__(256)
void gemv_m1_f16(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave_id) * 2;
    if (row0 >= rows) return;
    const bool has_r1 = (row0 + 1) < rows;

    const uint16_t* w0 = w + static_cast<size_t>(row0) * cols;
    const uint16_t* w1 = has_r1 ? (w0 + cols) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;

    int c = lane * 8;
    for (; c + 7 < cols; c += 256) {
        const float4 x0 = *reinterpret_cast<const float4*>(x + c);
        const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4);
        const uint4 wv0 = load_nt_u32x4_q4(w0 + c);
        const uint4 wv1 = has_r1 ? load_nt_u32x4_q4(w1 + c) : make_uint4(0, 0, 0, 0);

        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.x & 0xFFFFu), x0.x, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.x >> 16), x0.y, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.y & 0xFFFFu), x0.z, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.y >> 16), x0.w, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.z & 0xFFFFu), x1.x, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.z >> 16), x1.y, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.w & 0xFFFFu), x1.z, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.w >> 16), x1.w, acc0);

        if (has_r1) {
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.x & 0xFFFFu), x0.x, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.x >> 16), x0.y, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.y & 0xFFFFu), x0.z, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.y >> 16), x0.w, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.z & 0xFFFFu), x1.x, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.z >> 16), x1.y, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.w & 0xFFFFu), x1.z, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.w >> 16), x1.w, acc1);
        }
    }
    const int tail_start = (cols / 256) * 256;
    for (int col = tail_start + lane; col < cols; col += 32) {
        const float xv = x[col];
        acc0 = __builtin_fmaf(f16_bits_to_f32(w0[col]), xv, acc0);
        if (has_r1) acc1 = __builtin_fmaf(f16_bits_to_f32(w1[col]), xv, acc1);
    }
    acc0 = wave_sum_f32(acc0);
    if (has_r1) acc1 = wave_sum_f32(acc1);
    if (lane == 0) {
        out[row0] = acc0;
        if (has_r1) out[row0 + 1] = acc1;
    }
}

// Step metadata layout: step_meta[0] = token_id, step_meta[1] = pos
extern "C" __global__ __launch_bounds__(256)
void embed_tile_bf16_to_f32(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ step_meta,
    float* __restrict__ H_out,
    int D,
    int S
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    const int token_id = step_meta[0];
    const float v = bf16_to_f32(embed_bf16[static_cast<size_t>(token_id) * D + d]);
    for (int s = 0; s < S; ++s) {
        H_out[static_cast<size_t>(s) * D + d] = v;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_norm_streams_f32(
    const float* __restrict__ H,
    const uint16_t* __restrict__ w_f16,
    float* __restrict__ N_out,
    int D,
    float eps
) {
    __shared__ float s_red[8];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const float* hs = H + static_cast<size_t>(s) * D;
    const uint16_t* ws = w_f16 + static_cast<size_t>(s) * D;
    float* ns = N_out + static_cast<size_t>(s) * D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = hs[d];
        sq = __builtin_fmaf(v, v, sq);
    }
    sq = block_sum_f32<256>(sq, s_red);
    const float inv = rsqrtf(sq / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        const float gamma = 1.0f + f16_bits_to_f32(ws[d]);
        ns[d] = hs[d] * inv * gamma;
    }
}

// High-occupancy split-K F16 GEMV (for small-row dense matrices like GDN in_proj_ab).
extern "C" __global__ __launch_bounds__(256)
void gemv_f16_part_f32(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ part_out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave_id) * 2;
    if (row0 >= rows) return;
    const bool has_r1 = (row0 + 1) < rows;

    const int split_idx = blockIdx.y;
    const int split_k = gridDim.y;
    const int c_blk_start = ((cols >> 3) * split_idx) / split_k * 8;
    const int c_blk_end = ((cols >> 3) * (split_idx + 1)) / split_k * 8;

    const uint16_t* w0 = w + static_cast<size_t>(row0) * cols;
    const uint16_t* w1 = has_r1 ? (w0 + cols) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int c = c_blk_start + lane * 8; c + 7 < c_blk_end; c += 256) {
        const float4 x0 = *reinterpret_cast<const float4*>(x + c);
        const float4 x1 = *reinterpret_cast<const float4*>(x + c + 4);
        const uint4 wv0 = load_nt_u32x4_q4(w0 + c);
        const uint4 wv1 = has_r1 ? load_nt_u32x4_q4(w1 + c) : make_uint4(0, 0, 0, 0);

        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.x & 0xFFFFu), x0.x, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.x >> 16), x0.y, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.y & 0xFFFFu), x0.z, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.y >> 16), x0.w, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.z & 0xFFFFu), x1.x, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.z >> 16), x1.y, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.w & 0xFFFFu), x1.z, acc0);
        acc0 = __builtin_fmaf(f16_bits_to_f32(wv0.w >> 16), x1.w, acc0);

        if (has_r1) {
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.x & 0xFFFFu), x0.x, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.x >> 16), x0.y, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.y & 0xFFFFu), x0.z, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.y >> 16), x0.w, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.z & 0xFFFFu), x1.x, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.z >> 16), x1.y, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.w & 0xFFFFu), x1.z, acc1);
            acc1 = __builtin_fmaf(f16_bits_to_f32(wv1.w >> 16), x1.w, acc1);
        }
    }
    acc0 = wave_sum_f32(acc0);
    if (has_r1) acc1 = wave_sum_f32(acc1);
    if (lane == 0) {
        part_out[static_cast<size_t>(split_idx) * rows + row0] = acc0;
        if (has_r1) part_out[static_cast<size_t>(split_idx) * rows + row0 + 1] = acc1;
    }
}

__device__ __forceinline__ float dot_q8_64_range_wave(
    const int8_t* __restrict__ row_q,
    const uint16_t* __restrict__ row_sc,
    const float* __restrict__ x,
    int g_start,
    int g_end,
    int lane
) {
    float acc = 0.0f;
    int g = g_start;
    // 4 groups (256 cols) per iter: 8 bytes/lane non-temporal
    const int g_in_4 = lane >> 3;        // 0..3
    const int off_in_4 = (lane & 7) * 8; // 0,8,...,56
    for (; g + 3 < g_end; g += 4) {
        const int col = (g + g_in_4) * 64 + off_in_4;
        const float sc = f16_bits_to_f32(row_sc[g + g_in_4]);
        const uint2 qw2 = load_nt_u32x2_q4(row_q + col);
        const float4 x0 = *reinterpret_cast<const float4*>(x + col);
        const float4 x1 = *reinterpret_cast<const float4*>(x + col + 4);
        float p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.x & 0xFFu)), x0.x, 0.0f);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.x >> 8) & 0xFFu)), x0.y, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.x >> 16) & 0xFFu)), x0.z, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.x >> 24)), x0.w, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.y & 0xFFu)), x1.x, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.y >> 8) & 0xFFu)), x1.y, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.y >> 16) & 0xFFu)), x1.z, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.y >> 24)), x1.w, p);
        acc = __builtin_fmaf(sc, p, acc);
    }
    const int g_in_2 = lane >> 4;
    const int off_in_g = (lane & 15) * 4;
    for (; g + 1 < g_end; g += 2) {
        const int col = (g + g_in_2) * 64 + off_in_g;
        const float sc = f16_bits_to_f32(row_sc[g + g_in_2]);
        const uint32_t qw = load_nt_u32_q4(row_q + col);
        const float4 xv = *reinterpret_cast<const float4*>(x + col);
        float p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw & 0xFFu)), xv.x, 0.0f);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu)), xv.y, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu)), xv.z, p);
        p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw >> 24)), xv.w, p);
        acc = __builtin_fmaf(sc, p, acc);
    }
    if (g < g_end) {
        const int col = g * 64 + lane * 2;
        const float sc = f16_bits_to_f32(row_sc[g]);
        const uint16_t q2 = *reinterpret_cast<const uint16_t*>(row_q + col);
        const float x0 = x[col], x1 = x[col + 1];
        float p = static_cast<float>(static_cast<int8_t>(q2 & 0xFFu)) * x0 +
                  static_cast<float>(static_cast<int8_t>(q2 >> 8)) * x1;
        acc = __builtin_fmaf(sc, p, acc);
    }
    return wave_sum_f32(acc);
}

__device__ __forceinline__ float dot_q8_64_row_wave(
    const int8_t* __restrict__ row_q,
    const uint16_t* __restrict__ row_sc,
    const float* __restrict__ x,
    int cols,
    int lane
) {
    return dot_q8_64_range_wave(row_q, row_sc, x, 0, cols >> 6, lane);
}

// Fused Q8_64 down projection + SiLU(/S) + optional F16 block_inject projection
extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_f32(
    const int8_t* __restrict__ down_i8,
    const uint16_t* __restrict__ down_sc,
    const uint16_t* __restrict__ inject_f16,
    const float* __restrict__ N,
    float* __restrict__ a_out,
    float* __restrict__ inject_out,
    int L,
    int W,
    int S,
    int has_inject
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int l_blocks = (L + 7) >> 3;

    if (blockIdx.x < l_blocks) {
        const int row = blockIdx.x * 8 + wave_id;
        if (row >= L) return;
        const int n_groups = W >> 6;
        const float v = dot_q8_64_row_wave(
            down_i8 + static_cast<size_t>(row) * W,
            down_sc + static_cast<size_t>(row) * n_groups,
            N, W, lane);
        if (lane == 0) {
            const float xs = v / static_cast<float>(S);
            a_out[row] = xs / (1.0f + expf(-xs));
        }
        return;
    }

    if (has_inject && wave_id < S) {
        const int s = wave_id;
        const uint16_t* wr = inject_f16 + static_cast<size_t>(s) * W;
        float acc = 0.0f;
        for (int c = lane * 8; c + 7 < W; c += 256) {
            const float4 x0 = *reinterpret_cast<const float4*>(N + c);
            const float4 x1 = *reinterpret_cast<const float4*>(N + c + 4);
            const uint4 wv = load_nt_u32x4_q4(wr + c);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.x & 0xFFFFu), x0.x, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.x >> 16), x0.y, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.y & 0xFFFFu), x0.z, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.y >> 16), x0.w, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.z & 0xFFFFu), x1.x, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.z >> 16), x1.y, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.w & 0xFFFFu), x1.z, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.w >> 16), x1.w, acc);
        }
        acc = wave_sum_f32(acc);
        if (lane == 0) {
            const float z = acc / static_cast<float>(S);
            inject_out[s] = 2.0f / (1.0f + expf(-z));
        }
    }
}

// Generic fallback for non-packed HC up mix (reading folded fn dots + ss + raw H)
extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q8_f32(
    const uint8_t* __restrict__ up_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots,
    const float* __restrict__ ss,
    const float* __restrict__ H,
    float* __restrict__ x_out,
    float* __restrict__ inject_out,
    int D,
    int L,
    int S,
    int has_inject,
    float eps
) {
    __shared__ float s_inv[8];
    __shared__ float s_t[1024];
    const int tid = threadIdx.x;
    if (tid < S) {
        s_inv[tid] = rsqrtf(ss[tid] / static_cast<float>(D) + eps);
    }
    __syncthreads();
    for (int l = tid; l < L && l < 1024; l += blockDim.x) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        s_t[l] = f16_round_f32(xs / (1.0f + expf(-xs)));
    }
    if (blockIdx.x == 0 && has_inject && tid < S) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(L + tid) * S + st], a);
        }
        inject_out[tid] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
    }
    __syncthreads();

    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int d = blockIdx.x * 8 + wave_id;
    if (d >= D) return;

    const int n_groups = L >> 6;
    float mix = 0.0f;
    for (int s = 0; s < S; ++s) {
        const size_t row = static_cast<size_t>(s) * D + d;
        const uint8_t* rq = up_u8 + row * L;
        const uint16_t* rsc = up_sc + row * n_groups;
        float acc = 0.0f;
        for (int g = 0; g < n_groups; ++g) {
            const uint16_t sc_u16 = rsc[g];
            const int col = g * 64 + lane * 2;
            const uint16_t q2 = *reinterpret_cast<const uint16_t*>(rq + col);
            const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
            const _Float16 w0 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 & 0xFFu) - 128) * static_cast<float>(sc_h));
            const _Float16 w1 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 >> 8) - 128) * static_cast<float>(sc_h));
            acc = __builtin_fmaf(static_cast<float>(w0), s_t[col], acc);
            acc = __builtin_fmaf(static_cast<float>(w1), s_t[col + 1], acc);
        }
        const float logit = wave_sum_f32(acc);
        if (lane == 0) {
            const float sig = 1.0f / (1.0f + expf(-logit));
            const float nrm = 1.0f + f16_bits_to_f32(norm_f16[row]);
            mix = __builtin_fmaf(sig * H[row] * s_inv[s] * nrm, 1.0f, mix);
        }
    }
    if (lane == 0) {
        x_out[d] = f16_round_f32(mix / static_cast<float>(S));
    }
}

// Per-(row, stream) folded Q8_64 HcDots + stream sum-of-squares kernel (`Hc8Dequant` + `uint4` 16B loads).
// Grid: (((M * S + S) + 7) / 8, 1, 1), Block: (256, 1, 1). Zero split_k reduction overhead!
extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_part_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H,
    float* __restrict__ dots_out,
    float* __restrict__ ss_out,
    int M,
    int D,
    int S
) {
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_dots = M * S;

    if (w >= total_dots) {
        if (w < total_dots + S) {
            const int s = w - total_dots;
            const float* hs = H + static_cast<size_t>(s) * D;
            float sq = 0.0f;
            for (int c = lane * 4; c + 3 < D; c += 128) {
                const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                sq = __builtin_fmaf(hv.x, hv.x, sq);
                sq = __builtin_fmaf(hv.y, hv.y, sq);
                sq = __builtin_fmaf(hv.z, hv.z, sq);
                sq = __builtin_fmaf(hv.w, hv.w, sq);
            }
            const int tail = (D / 128) * 128;
            for (int c = tail + lane; c < D; c += 32) {
                const float hv = hs[c];
                sq = __builtin_fmaf(hv, hv, sq);
            }
            sq = wave_sum_f32(sq);
            if (lane == 0) ss_out[s] = sq;
        }
        return;
    }

    const int m = w / S;
    const int s = w % S;
    const int W = S * D;
    const uint8_t* row_u8 = fn_u8 + static_cast<size_t>(m) * W + static_cast<size_t>(s) * D;
    const uint16_t* row_sc = fn_sc + static_cast<size_t>(m) * (W >> 6) + static_cast<size_t>(s) * (D >> 6);
    const float* hs = H + static_cast<size_t>(s) * D;

    float acc = 0.0f;
    int c0 = 0;
    for (; c0 + 511 < D; c0 += 512) {
        const int col = c0 + lane * 16;
        const uint16_t sc_u16 = row_sc[(c0 >> 6) + (lane >> 2)];
        const uint4 w4 = load_nt_u32x4_q4(row_u8 + col);
        const float4 x0 = *reinterpret_cast<const float4*>(hs + col);
        const float4 x1 = *reinterpret_cast<const float4*>(hs + col + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(hs + col + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(hs + col + 12);
        f16x2 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
        hc8_dequant4_f16x2(w4.x, sc_u16, w0a, w0b);
        hc8_dequant4_f16x2(w4.y, sc_u16, w1a, w1b);
        hc8_dequant4_f16x2(w4.z, sc_u16, w2a, w2b);
        hc8_dequant4_f16x2(w4.w, sc_u16, w3a, w3b);
        acc = hc8_fdot2_f32x4(w0a, w0b, x0, acc);
        acc = hc8_fdot2_f32x4(w1a, w1b, x1, acc);
        acc = hc8_fdot2_f32x4(w2a, w2b, x2, acc);
        acc = hc8_fdot2_f32x4(w3a, w3b, x3, acc);
    }
    for (; c0 < D; c0 += 64) {
        const int col = c0 + lane * 2;
        const uint16_t sc_u16 = row_sc[c0 >> 6];
        const uint16_t q2 = *reinterpret_cast<const uint16_t*>(row_u8 + col);
        const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
        const _Float16 w0 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 & 0xFFu) - 128) * static_cast<float>(sc_h));
        const _Float16 w1 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 >> 8) - 128) * static_cast<float>(sc_h));
        acc = __builtin_fmaf(static_cast<float>(w0), hs[col], acc);
        acc = __builtin_fmaf(static_cast<float>(w1), hs[col + 1], acc);
    }

    acc = wave_sum_f32(acc);
    if (lane == 0) {
        dots_out[w] = acc;
    }
}

// Coalesced Q8_32 HC up-mix: up_packed_u8 layout [S][L/32][D/32][2_k16][32_d][16B], up_sc [S][L/32][D].
// Grid: (D / 32, 1, 1), Block: (S * 64, 1, 1). Computes inv[s], t_hi = f16(silu), inject_out[s], and RoundH(mix/S).
extern "C" __global__ __launch_bounds__(512)
void hc_up_mix_q8_packed_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots,
    const float* __restrict__ ss,
    const float* __restrict__ H,
    float* __restrict__ x_out,
    float* __restrict__ inject_out,
    int D,
    int L,
    int S,
    int has_inject,
    float eps
) {
    __shared__ float s_inv[8];
    __shared__ __half s_t[512];
    __shared__ float s_mix[8 * 32];
    const int tid = threadIdx.x;
    const int w_id = tid >> 5;
    const int s = w_id >> 1;
    const int g_half = w_id & 1;
    const int lane = tid & 31;
    const int db = blockIdx.x;
    const int d = db * 32 + lane;

    if (tid < S) {
        s_inv[tid] = rsqrtf(ss[tid] / static_cast<float>(D) + eps);
    }
    __syncthreads();

    for (int l = tid; l < L; l += blockDim.x) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        s_t[l] = __float2half_rn(xs / (1.0f + expf(-xs)));
    }
    if (blockIdx.x == 0 && has_inject && tid < S) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(L + tid) * S + st], a);
        }
        inject_out[tid] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
    }
    __syncthreads();

    const int G = L >> 5;
    const int half_g = G >> 1;
    const int g_begin = g_half ? half_g : 0;
    const int g_end = g_half ? G : half_g;
    const int d_blocks = D >> 5;
    float logit = 0.0f;
    if (s < S && d < D) {
        for (int g = g_begin; g < g_end; ++g) {
            const uint16_t sc_u16 = up_sc[(static_cast<size_t>(s) * G + g) * D + d];
            const size_t q_base = ((((static_cast<size_t>(s) * G + g) * d_blocks + db) * 2) * 32 + lane) * 16;
            const uint4 w0 = load_nt_u32x4_q4(up_packed_u8 + q_base);
            const uint4 w1 = load_nt_u32x4_q4(up_packed_u8 + q_base + 512);
            const __half* t_grp = s_t + g * 32;
            logit = hc8_dequant4_fdot2_f32(w0.x, sc_u16, t_grp, logit);
            logit = hc8_dequant4_fdot2_f32(w0.y, sc_u16, t_grp + 4, logit);
            logit = hc8_dequant4_fdot2_f32(w0.z, sc_u16, t_grp + 8, logit);
            logit = hc8_dequant4_fdot2_f32(w0.w, sc_u16, t_grp + 12, logit);
            logit = hc8_dequant4_fdot2_f32(w1.x, sc_u16, t_grp + 16, logit);
            logit = hc8_dequant4_fdot2_f32(w1.y, sc_u16, t_grp + 20, logit);
            logit = hc8_dequant4_fdot2_f32(w1.z, sc_u16, t_grp + 24, logit);
            logit = hc8_dequant4_fdot2_f32(w1.w, sc_u16, t_grp + 28, logit);
        }
    }
    if (g_half == 1 && s < S && d < D) {
        s_mix[s * 32 + lane] = logit;
    }
    __syncthreads();

    if (g_half == 0 && s < S && d < D) {
        logit += s_mix[s * 32 + lane];
        const float sig = 1.0f / (1.0f + expf(-logit));
        const size_t hd_off = static_cast<size_t>(s) * D + d;
        const float nrm = 1.0f + f16_bits_to_f32(norm_f16[hd_off]);
        s_mix[s * 32 + lane] = sig * H[hd_off] * s_inv[s] * nrm;
    }
    __syncthreads();

    if (s == 0 && g_half == 0 && d < D) {
        float mix = 0.0f;
        for (int st = 0; st < S; ++st) {
            mix += s_mix[st * 32 + lane];
        }
        x_out[d] = f16_round_f32(mix / static_cast<float>(S));
    }
}

// Fused HC residual write + next HC RMSNorm (`H_s += inj_s * y; N_out = rmsnorm(H_s) * (1 + next_norm_w)`).
// Saves 1 barrier & 1 global read of H per fused site (`grid = (S, 1)`, `block = (256, 1)`).
extern "C" __global__ __launch_bounds__(256)
void hc_write_norm_f32(
    float* __restrict__ H,
    const float* __restrict__ y,
    const float* __restrict__ inject,
    const uint16_t* __restrict__ next_norm_f16,
    float* __restrict__ N_out,
    int D,
    float eps
) {
    __shared__ float s_red[8];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    float* hs = H + static_cast<size_t>(s) * D;
    const uint16_t* ws = next_norm_f16 + static_cast<size_t>(s) * D;
    float* ns = N_out + static_cast<size_t>(s) * D;
    const float inj = inject[s];

    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float hv = __builtin_fmaf(inj, y[d], hs[d]);
        hs[d] = hv;
        sq = __builtin_fmaf(hv, hv, sq);
    }
    sq = block_sum_f32<256>(sq, s_red);
    const float inv = rsqrtf(sq / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        const float gamma = 1.0f + f16_bits_to_f32(ws[d]);
        ns[d] = hs[d] * inv * gamma;
    }
}

// Generic high-occupancy split-K Q8_64 GEMV (used for MoE router).
extern "C" __global__ __launch_bounds__(256)
void gemv_q8_64_part_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc,
    const float* __restrict__ x,
    float* __restrict__ part_out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows) return;

    const int n_groups = cols >> 6;
    const int split_idx = blockIdx.y;
    const int split_k = gridDim.y;
    const int g_start = (n_groups * split_idx) / split_k;
    const int g_end = (n_groups * (split_idx + 1)) / split_k;
    const float v = dot_q8_64_range_wave(
        w_i8 + static_cast<size_t>(row) * cols,
        w_sc + static_cast<size_t>(row) * n_groups,
        x, g_start, g_end, lane);
    if (lane == 0) {
        part_out[static_cast<size_t>(split_idx) * rows + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_write_f32(
    float* __restrict__ H,
    const float* __restrict__ y,
    const float* __restrict__ inject,
    int D,
    int S
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    const float yd = y[d];
    for (int s = 0; s < S; ++s) {
        H[static_cast<size_t>(s) * D + d] = __builtin_fmaf(inject[s], yd, H[static_cast<size_t>(s) * D + d]);
    }
}

extern "C" __global__ __launch_bounds__(256)
void ple_score_u_f32(
    const float* __restrict__ K_raw,
    const float* __restrict__ V,
    const float* __restrict__ H,
    const uint16_t* __restrict__ norm_k,
    const uint16_t* __restrict__ norm_q,
    const uint16_t* __restrict__ norm_conv,
    float* __restrict__ U_out,
    float* __restrict__ N_out,
    int D,
    float eps
) {
    __shared__ float s_red[8];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = static_cast<size_t>(s) * D;

    float k_sq = 0.0f, q_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float kv = K_raw[base + d];
        const float qv = H[base + d];
        k_sq = __builtin_fmaf(kv, kv, k_sq);
        q_sq = __builtin_fmaf(qv, qv, q_sq);
    }
    const float inv_k = rsqrtf(block_sum_f32<256>(k_sq, s_red) / static_cast<float>(D) + eps);
    const float inv_q = rsqrtf(block_sum_f32<256>(q_sq, s_red) / static_cast<float>(D) + eps);

    float dot_kq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float kn = K_raw[base + d] * inv_k * (1.0f + f16_bits_to_f32(norm_k[base + d]));
        const float qn = H[base + d] * inv_q * (1.0f + f16_bits_to_f32(norm_q[base + d]));
        dot_kq = __builtin_fmaf(kn, qn, dot_kq);
    }
    const float score = block_sum_f32<256>(dot_kq, s_red) / sqrtf(static_cast<float>(D));
    float a = 0.0f;
    if (score != 0.0f) {
        const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
        a = (score < 0.0f) ? -mag : mag;
    }
    const float gate = 1.0f / (1.0f + expf(-a));

    float u_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float u = gate * V[d];
        U_out[base + d] = u;
        u_sq = __builtin_fmaf(u, u, u_sq);
    }
    const float inv_u = rsqrtf(block_sum_f32<256>(u_sq, s_red) / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        N_out[base + d] = f16_round_f32(U_out[base + d] * inv_u * (1.0f + f16_bits_to_f32(norm_conv[base + d])));
    }
}

extern "C" __global__ __launch_bounds__(256)
void ple_conv_add_f32(
    float* __restrict__ H,
    const float* __restrict__ U,
    const float* __restrict__ N_cur,
    float* __restrict__ ple_hist_9,
    const uint16_t* __restrict__ conv_w_f16,
    int W,
    const int* __restrict__ step_meta
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= W) return;

    const int ple_step = step_meta[1];
    const int slot0 = ple_step % 9;
    const int slot3 = (ple_step + 3) % 9;
    const int slot6 = (ple_step + 6) % 9;

    const float h0 = ple_hist_9[static_cast<size_t>(slot0) * W + c];
    const float h1 = ple_hist_9[static_cast<size_t>(slot3) * W + c];
    const float h2 = ple_hist_9[static_cast<size_t>(slot6) * W + c];
    const float h3 = N_cur[c];

    const uint16_t* cw = conv_w_f16 + static_cast<size_t>(c) * 4;
    float sum = f16_bits_to_f32(cw[0]) * h0;
    sum = __builtin_fmaf(f16_bits_to_f32(cw[1]), h1, sum);
    sum = __builtin_fmaf(f16_bits_to_f32(cw[2]), h2, sum);
    sum = __builtin_fmaf(f16_bits_to_f32(cw[3]), h3, sum);
    const float silu_conv = sum / (1.0f + expf(-sum));

    ple_hist_9[static_cast<size_t>(slot0) * W + c] = h3;
    H[c] += U[c] + silu_conv;
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_silu_f32(
    const float* __restrict__ raw_qkv,
    float* __restrict__ qkv_conv_out,
    float* __restrict__ conv_hist_3,
    const uint16_t* __restrict__ conv_w_bf16,
    int C,
    const int* __restrict__ step_meta
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;

    const int conv_step = step_meta[1];
    const int s0 = conv_step % 3;
    const int s1 = (conv_step + 1) % 3;
    const int s2 = (conv_step + 2) % 3;

    const float h0 = conv_hist_3[static_cast<size_t>(s0) * C + c];
    const float h1 = conv_hist_3[static_cast<size_t>(s1) * C + c];
    const float h2 = conv_hist_3[static_cast<size_t>(s2) * C + c];
    const float h3 = raw_qkv[c];

    const uint16_t* cw = conv_w_bf16 + static_cast<size_t>(c) * 4;
    float sum = bf16_to_f32(cw[0]) * h0;
    sum = __builtin_fmaf(bf16_to_f32(cw[1]), h1, sum);
    sum = __builtin_fmaf(bf16_to_f32(cw[2]), h2, sum);
    sum = __builtin_fmaf(bf16_to_f32(cw[3]), h3, sum);

    conv_hist_3[static_cast<size_t>(s0) * C + c] = h3;
    qkv_conv_out[c] = sum / (1.0f + expf(-sum));
}

// Vectorized Wave32 float4 GDN recurrence (128 threads/head = 4 waves/head -> 1 col/thread, high CU occupancy).
extern "C" __global__ __launch_bounds__(128)
void gdn_step_full_f32(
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

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    if (h >= v_heads || tid >= dv) return;

    const int kh = h / (v_heads / k_heads);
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

typedef float f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float4 load_nt_f32x4(const float* ptr) {
#if defined(__AMDGCN__)
    const f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(ptr));
    return make_float4(v.x, v.y, v.z, v.w);
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ void store_nt_f32x4(float* ptr, float4 v) {
#if defined(__AMDGCN__)
    const f32x4 fv = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(fv, reinterpret_cast<f32x4*>(ptr));
#else
    *reinterpret_cast<float4*>(ptr) = v;
#endif
}

// Shared 512-thread float4 non-temporal GDN recurrence core (`8` rows/wave x `32` float4 cols = 128x128 S_h).
template <bool ApplyGate>
__device__ __forceinline__ void gdn_step_v2_core(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    __shared__ float s_red[16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_buf[16 * 128];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_off = lane * 4;
    if (h >= v_heads) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const float* q_raw = qkv_conv + static_cast<size_t>(kh) * 128;
    const float* k_raw = qkv_conv + qk_dim + static_cast<size_t>(kh) * 128;
    const float* v_raw = qkv_conv + 2 * qk_dim + static_cast<size_t>(h) * 128;

    const float qv = (tid < 128) ? q_raw[tid] : 0.0f;
    const float kv = (tid < 128) ? k_raw[tid] : 0.0f;
    const float q_sq = block_sum_f32<512>(qv * qv, s_red);
    const float k_sq = block_sum_f32<512>(kv * kv, s_red);
    if (tid < 128) {
        s_q[tid] = qv * rsqrtf(q_sq + eps) * 0.088388347648f; // rsqrt(128)
        s_k[tid] = kv * rsqrtf(k_sq + eps);
    }
    __syncthreads();

    float a_val = 0.0f, b_val = 0.0f;
    const int ab_stride = 2 * v_heads;
    for (int sp = 0; sp < ab_split_k; ++sp) {
        a_val += ab_part[static_cast<size_t>(sp) * ab_stride + h];
        b_val += ab_part[static_cast<size_t>(sp) * ab_stride + v_heads + h];
    }
    const float ax = a_val + bf16_to_f32(dt_bias_bf16[h]);
    const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
    const float decay = expf(-expf(bf16_to_f32(a_log_bf16[h])) * sp_val);
    const float beta = 1.0f / (1.0f + expf(-b_val));

    float* S_h = state_f32 + static_cast<size_t>(h) * 128 * 128;
    const int r0 = wave * 8;
    float4 s_reg[8];
    float4 mem_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float4 raw_s = load_nt_f32x4(S_h + static_cast<size_t>(r0 + r) * 128 + v_off);
        const float4 sv = make_float4(raw_s.x * decay, raw_s.y * decay, raw_s.z * decay, raw_s.w * decay);
        s_reg[r] = sv;
        const float kr = s_k[r0 + r];
        mem_part.x = __builtin_fmaf(sv.x, kr, mem_part.x);
        mem_part.y = __builtin_fmaf(sv.y, kr, mem_part.y);
        mem_part.z = __builtin_fmaf(sv.z, kr, mem_part.z);
        mem_part.w = __builtin_fmaf(sv.w, kr, mem_part.w);
    }
    *reinterpret_cast<float4*>(s_buf + wave * 128 + v_off) = mem_part;
    __syncthreads();

    if (tid < 128) {
        float mem = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            mem += s_buf[w * 128 + tid];
        }
        s_delta[tid] = beta * (v_raw[tid] - mem);
    }
    __syncthreads();

    const float4 d4 = *reinterpret_cast<const float4*>(s_delta + v_off);
    float4 y_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float kr = s_k[r0 + r];
        const float qr = s_q[r0 + r];
        const float4 nv = make_float4(
            __builtin_fmaf(kr, d4.x, s_reg[r].x),
            __builtin_fmaf(kr, d4.y, s_reg[r].y),
            __builtin_fmaf(kr, d4.z, s_reg[r].z),
            __builtin_fmaf(kr, d4.w, s_reg[r].w)
        );
        store_nt_f32x4(S_h + static_cast<size_t>(r0 + r) * 128 + v_off, nv);
        y_part.x = __builtin_fmaf(nv.x, qr, y_part.x);
        y_part.y = __builtin_fmaf(nv.y, qr, y_part.y);
        y_part.z = __builtin_fmaf(nv.z, qr, y_part.z);
        y_part.w = __builtin_fmaf(nv.w, qr, y_part.w);
    }
    *reinterpret_cast<float4*>(s_buf + wave * 128 + v_off) = y_part;
    __syncthreads();

    float y_col = 0.0f;
    if (tid < 128) {
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            y_col += s_buf[w * 128 + tid];
        }
    }
    const float y_sq = block_sum_f32<512>(y_col * y_col, s_red);
    if (tid < 128) {
        const float inv_y = rsqrtf(y_sq * (1.0f / 128.0f) + eps);
        const float nw = bf16_to_f32(norm_w_bf16[tid]);
        float out_v = y_col * inv_y * nw;
        if (ApplyGate) {
            const float zv = z[static_cast<size_t>(h) * 128 + tid];
            out_v /= (1.0f + expf(-zv));
        }
        out_f32[static_cast<size_t>(h) * 128 + tid] = out_v;
    }
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_full_v2_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    gdn_step_v2_core<true>(
        qkv_conv, z, ab_part, a_log_bf16, dt_bias_bf16, norm_w_bf16, state_f32, out_f32,
        k_heads, v_heads, ab_split_k, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_full_v2_nogate_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_f32,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    gdn_step_v2_core<false>(
        qkv_conv, nullptr, ab_part, a_log_bf16, dt_bias_bf16, norm_w_bf16, state_f32, out_f32,
        k_heads, v_heads, ab_split_k, eps
    );
}

template <typename KvT>
__device__ __forceinline__ void qsa_prep_cache_core(
    const float* __restrict__ q_proj_interleaved,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ idx_qk_raw,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ idx_q_out,
    KvT* __restrict__ k_cache,
    KvT* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    const int* __restrict__ step_meta,
    int compress_ratio,
    float eps
) {
    __shared__ float s_red[8];
    __shared__ float s_vec[256];
    const int blk = blockIdx.x;
    const int d = threadIdx.x;
    const int half_rot = rotary_dim >> 1;
    const int pos = step_meta[1];
    const int rope_pos = pos + step_meta[2];

    if (blk < num_q_heads) {
        if (d >= hd) return;
        const size_t in_base = static_cast<size_t>(blk) * (2 * hd);
        const float qv = q_proj_interleaved[in_base + d];
        gate_out[static_cast<size_t>(blk) * hd + d] = q_proj_interleaved[in_base + hd + d];
        const float sq = block_sum_f32<256>(qv * qv, s_red);
        const float qn = qv * rsqrtf(sq / static_cast<float>(hd) + eps) * (1.0f + bf16_to_f32(q_norm_bf16[d]));
        s_vec[d] = qn;
        __syncthreads();
        float res = qn;
        if (d < rotary_dim) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
            const float ang = static_cast<float>(static_cast<double>(rope_pos) * freq);
            const float c = cosf(ang), s = sinf(ang);
            res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                 : (s_vec[j + half_rot] * c + s_vec[j] * s);
        }
        q_out[static_cast<size_t>(blk) * hd + d] = res;
        return;
    }

    const int kv_blk = blk - num_q_heads;
    if (kv_blk < num_kv_heads) {
        if (d >= hd) return;
        const float kv = k_raw[static_cast<size_t>(kv_blk) * hd + d];
        const float sq = block_sum_f32<256>(kv * kv, s_red);
        const float kn = kv * rsqrtf(sq / static_cast<float>(hd) + eps) * (1.0f + bf16_to_f32(k_norm_bf16[d]));
        s_vec[d] = kn;
        __syncthreads();
        float res = kn;
        if (d < rotary_dim) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
            const float ang = static_cast<float>(static_cast<double>(rope_pos) * freq);
            const float c = cosf(ang), s = sinf(ang);
            res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                 : (s_vec[j + half_rot] * c + s_vec[j] * s);
        }
        const size_t dst = (static_cast<size_t>(pos) * num_kv_heads + kv_blk) * hd + d;
        qsa_kv_store(k_cache, dst, res);
        qsa_kv_store(v_cache, dst, v_raw[static_cast<size_t>(kv_blk) * hd + d]);
        return;
    }

    const int iq_blk = kv_blk - num_kv_heads;
    if (iq_blk < idx_heads) {
        const float qv = (d < idx_hd) ? idx_qk_raw[static_cast<size_t>(iq_blk) * idx_hd + d] : 0.0f;
        const float sq = block_sum_f32<256>(qv * qv, s_red);
        if (d < idx_hd) {
            const float qn = qv * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * (1.0f + bf16_to_f32(idx_q_norm_bf16[d]));
            s_vec[d] = qn;
        }
        __syncthreads();
        if (d < idx_hd) {
            float res = s_vec[d];
            if (d < rotary_dim) {
                const int j = (d < half_rot) ? d : (d - half_rot);
                const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
                const float ang = static_cast<float>(static_cast<double>(rope_pos) * freq);
                const float c = cosf(ang), s = sinf(ang);
                res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                     : (s_vec[j + half_rot] * c + s_vec[j] * s);
            }
            idx_q_out[static_cast<size_t>(iq_blk) * idx_hd + d] = res;
        }
        return;
    }

    if (d < idx_hd) {
        idx_k_raw_cache[static_cast<size_t>(pos) * idx_hd + d] =
            idx_qk_raw[static_cast<size_t>(idx_heads) * idx_hd + d];
    }
    __syncthreads();
    if (((pos + 1) % compress_ratio) == 0) {
        const int b_id = pos / compress_ratio;
        const int p0 = b_id * compress_ratio;
        const int rope_p0 = p0 + step_meta[2];
        float pooled = 0.0f;
        if (d < idx_hd) {
            for (int r = 0; r < compress_ratio; ++r) {
                pooled += idx_k_raw_cache[static_cast<size_t>(p0 + r) * idx_hd + d];
            }
            pooled /= static_cast<float>(compress_ratio);
        }
        const float sq = block_sum_f32<256>(pooled * pooled, s_red);
        if (d < idx_hd) {
            const float kn = pooled * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * (1.0f + bf16_to_f32(idx_k_norm_bf16[d]));
            s_vec[d] = kn;
        }
        __syncthreads();
        if (d < idx_hd) {
            float res = s_vec[d];
            if (d < rotary_dim) {
                const int j = (d < half_rot) ? d : (d - half_rot);
                const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
                const float ang = static_cast<float>(static_cast<double>(rope_p0) * freq);
                const float c = cosf(ang), s = sinf(ang);
                res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                     : (s_vec[j + half_rot] * c + s_vec[j] * s);
            }
            idx_k_pool_cache[static_cast<size_t>(b_id) * idx_hd + d] = res;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_f32(
    const float* __restrict__ q_proj_interleaved,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ idx_qk_raw,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ idx_q_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    const int* __restrict__ step_meta,
    int compress_ratio,
    float eps
) {
    qsa_prep_cache_core(
        q_proj_interleaved, k_raw, v_raw, idx_qk_raw,
        q_norm_bf16, k_norm_bf16, idx_q_norm_bf16, idx_k_norm_bf16,
        q_out, gate_out, idx_q_out, k_cache, v_cache, idx_k_raw_cache, idx_k_pool_cache,
        num_q_heads, num_kv_heads, hd, idx_heads, idx_hd, rotary_dim, rope_theta, step_meta, compress_ratio, eps
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_f16kv_f32(
    const float* __restrict__ q_proj_interleaved,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ idx_qk_raw,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    float* __restrict__ idx_q_out,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    const int* __restrict__ step_meta,
    int compress_ratio,
    float eps
) {
    qsa_prep_cache_core(
        q_proj_interleaved, k_raw, v_raw, idx_qk_raw,
        q_norm_bf16, k_norm_bf16, idx_q_norm_bf16, idx_k_norm_bf16,
        q_out, gate_out, idx_q_out, k_cache, v_cache, idx_k_raw_cache, idx_k_pool_cache,
        num_q_heads, num_kv_heads, hd, idx_heads, idx_hd, rotary_dim, rope_theta, step_meta, compress_ratio, eps
    );
}

extern "C" __global__ __launch_bounds__(128)
void qsa_score_blocks_f32(
    const float* __restrict__ idx_q,
    const float* __restrict__ idx_k_pool,
    float* __restrict__ scores_out,
    int n_blocks,
    int idx_heads,
    int idx_hd
) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= n_blocks) return;

    __shared__ float s_red[4];
    const float k_val = (d < idx_hd) ? idx_k_pool[static_cast<size_t>(b) * idx_hd + d] : 0.0f;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float qv = (d < idx_hd) ? idx_q[static_cast<size_t>(h) * idx_hd + d] : 0.0f;
        const float dot = block_sum_f32<128>(qv * k_val, s_red);
        if (d == 0 && dot > 0.0f) total += dot;
        __syncthreads();
    }
    if (d == 0) {
        scores_out[b] = total / sqrtf(static_cast<float>(idx_hd));
    }
}

template <typename KvT>
__device__ __forceinline__ void qsa_attend_gated_core(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const KvT* __restrict__ k_cache,
    const KvT* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens
) {
    __shared__ float s_red[8];
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= num_q_heads) return;

    const int dyn_len = sel_lens ? sel_lens[0] : explicit_sel_len;
    const int eff_full = sel_lens ? (dyn_len == 0 ? 1 : 0) : full_attend;
    const int sel_len = eff_full ? (step_meta[1] + 1) : dyn_len;
    const int kvh = h / (num_q_heads / num_kv_heads);
    const float qv = (d < hd) ? q[static_cast<size_t>(h) * hd + d] : 0.0f;
    const float scale = rsqrtf(static_cast<float>(hd));

    float running_max = -1e30f;
    float running_denom = 0.0f;
    float running_val = 0.0f;

    for (int idx = 0; idx < sel_len; ++idx) {
        const int p = eff_full ? idx : sel_positions[idx];
        const size_t kv_off = (static_cast<size_t>(p) * num_kv_heads + kvh) * hd + d;
        const float k_val = (d < hd) ? qsa_kv_load(k_cache, kv_off) : 0.0f;
        const float v_val = (d < hd) ? qsa_kv_load(v_cache, kv_off) : 0.0f;
        const float logit = block_sum_f32<256>(qv * k_val, s_red) * scale;

        if (logit > running_max) {
            const float corr = __expf(running_max - logit);
            running_val = running_val * corr + v_val;
            running_denom = running_denom * corr + 1.0f;
            running_max = logit;
        } else {
            const float w = __expf(logit - running_max);
            running_val = __builtin_fmaf(w, v_val, running_val);
            running_denom += w;
        }
    }

    if (d < hd) {
        const float ctx = (running_denom > 0.0f) ? (running_val / running_denom) : 0.0f;
        const float g = __builtin_amdgcn_rcpf(1.0f + __expf(-gate[static_cast<size_t>(h) * hd + d]));
        out[static_cast<size_t>(h) * hd + d] = ctx * g;
    }
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_gated_f32(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens
) {
    qsa_attend_gated_core(
        q, gate, k_cache, v_cache, sel_positions, out,
        num_q_heads, num_kv_heads, hd, step_meta, explicit_sel_len, full_attend, sel_lens
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_gated_f16kv_f32(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens
) {
    qsa_attend_gated_core(
        q, gate, k_cache, v_cache, sel_positions, out,
        num_q_heads, num_kv_heads, hd, step_meta, explicit_sel_len, full_attend, sel_lens
    );
}

extern "C" __global__ __launch_bounds__(32)
void moe_route_topk_f32(
    const float* __restrict__ router_logits,
    const float* __restrict__ shared_gate_logit,
    int* __restrict__ expert_ids_out,
    float* __restrict__ expert_weights_out,
    float* __restrict__ shared_weight_out,
    int num_experts,
    int top_k,
    int split_k
) {
    __shared__ float s_logits[1024];
    __shared__ float cv[1024];
    __shared__ int ci[1024];
    __shared__ float s_top_val[32];
    __shared__ int s_top_id[32];
    const int lane = threadIdx.x & 31;
    const int stride = (shared_gate_logit == nullptr) ? (num_experts + 1) : num_experts;

    float mx = -1e38f;
    for (int i = lane; i < num_experts; i += 32) {
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            sum += router_logits[static_cast<size_t>(s) * stride + i];
        }
        s_logits[i] = sum;
        mx = fmaxf(mx, sum);
    }
    if (lane < top_k) {
        s_top_id[lane] = 0;
        s_top_val[lane] = 0.0f;
    }

    int rk = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float o = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mx), j));
        rk += (o > mx) || (o == mx && j < lane);
    }
    const unsigned at = static_cast<unsigned>(__ballot(rk == top_k - 1));
    const float T = at ? __int_as_float(__builtin_amdgcn_readlane(__float_as_int(mx), __builtin_ctz(at))) : -1e38f;

    int n_cand = 0;
    const unsigned lower = (1u << lane) - 1u;
    for (int b = 0; b < num_experts; b += 32) {
        const int i = b + lane;
        const bool active = i < num_experts;
        const float x = active ? s_logits[i] : -1e38f;
        const bool c = active && (x >= T);
        const unsigned m = static_cast<unsigned>(__ballot(c));
        if (c) {
            const int q = n_cand + __popc(m & lower);
            cv[q] = x;
            ci[q] = i;
        }
        n_cand += __popc(m);
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    __builtin_amdgcn_wave_barrier();

    for (int i = lane; i < n_cand; i += 32) {
        const float x = cv[i];
        const int e = ci[i];
        int rank = 0;
        for (int q = 0; q < n_cand; ++q) {
            const float o = cv[q];
            rank += (o > x) || (o == x && ci[q] < e);
        }
        if (rank < top_k) {
            s_top_val[rank] = x;
            s_top_id[rank] = e;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    __builtin_amdgcn_wave_barrier();

    if (lane == 0) {
        const float max_v = s_top_val[0];
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            denom += expf(s_top_val[k] - max_v);
        }
        for (int k = 0; k < top_k; ++k) {
            expert_ids_out[k] = s_top_id[k];
            expert_weights_out[k] = expf(s_top_val[k] - max_v) / denom;
        }
        float sh_logit = 0.0f;
        if (shared_gate_logit == nullptr) {
            for (int s = 0; s < split_k; ++s) {
                sh_logit += router_logits[static_cast<size_t>(s) * stride + num_experts];
            }
        } else {
            sh_logit = shared_gate_logit[0];
        }
        shared_weight_out[0] = 1.0f / (1.0f + expf(-sh_logit));
    }
}

// Fast 2-stage GPU argmax avoiding 1 MB logits D2H transfer
extern "C" __global__ __launch_bounds__(256)
void argmax_partial_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    uint32_t* __restrict__ part_ids,
    int vocab_size
) {
    __shared__ float w_val[8];
    __shared__ uint32_t w_id[8];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;

    float best_v = -1e38f;
    uint32_t best_i = 0u;
    for (int idx = blockIdx.x * 256 + tid; idx < vocab_size; idx += stride) {
        const float v = logits[idx];
        const uint32_t ui = static_cast<uint32_t>(idx);
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const uint32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        w_val[tid >> 5] = best_v;
        w_id[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = w_val[0];
        uint32_t bi = w_id[0];
        for (int w = 1; w < 8; ++w) {
            if (w_val[w] > bv || (w_val[w] == bv && w_id[w] < bi)) {
                bv = w_val[w];
                bi = w_id[w];
            }
        }
        part_vals[blockIdx.x] = bv;
        part_ids[blockIdx.x] = bi;
    }
}

extern "C" __global__ __launch_bounds__(128)
void argmax_final_f32(
    const float* __restrict__ part_vals,
    const uint32_t* __restrict__ part_ids,
    uint32_t* __restrict__ out_pair_uma,
    int n_parts
) {
    __shared__ float w_val[4];
    __shared__ uint32_t w_id[4];
    const int tid = threadIdx.x;
    float bv = (tid < n_parts) ? part_vals[tid] : -1e38f;
    uint32_t bi = (tid < n_parts) ? part_ids[tid] : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((tid & 31) == 0) {
        w_val[tid >> 5] = bv;
        w_id[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fbv = w_val[0];
        uint32_t fbi = w_id[0];
        for (int w = 1; w < 4; ++w) {
            if (w_val[w] > fbv || (w_val[w] == fbv && w_id[w] < fbi)) {
                fbv = w_val[w];
                fbi = w_id[w];
            }
        }
        out_pair_uma[0] = fbi;
        out_pair_uma[1] = __float_as_uint(fbv);
    }
}

struct Top2Val {
    float v1;
    uint32_t i1;
    float v2;
    uint32_t i2;
};

__device__ __forceinline__ Top2Val top2_merge_disjoint(Top2Val a, Top2Val b) {
    const bool b1_gt_a1 = (b.v1 > a.v1) || (b.v1 == a.v1 && b.i1 < a.i1);
    const bool a1_gt_b2 = (a.v1 > b.v2) || (a.v1 == b.v2 && a.i1 < b.i2);
    const bool b1_gt_a2 = (b.v1 > a.v2) || (b.v1 == a.v2 && b.i1 < a.i2);
    Top2Val out;
    out.v1 = b1_gt_a1 ? b.v1 : a.v1;
    out.i1 = b1_gt_a1 ? b.i1 : a.i1;
    const float cand_v2_a = a1_gt_b2 ? a.v1 : b.v2;
    const uint32_t cand_i2_a = a1_gt_b2 ? a.i1 : b.i2;
    const float cand_v2_b = b1_gt_a2 ? b.v1 : a.v2;
    const uint32_t cand_i2_b = b1_gt_a2 ? b.i1 : a.i2;
    out.v2 = b1_gt_a1 ? cand_v2_a : cand_v2_b;
    out.i2 = b1_gt_a1 ? cand_i2_a : cand_i2_b;
    return out;
}

// Single-pass top-1 + top-2 margin & id partial reduction.
extern "C" __global__ __launch_bounds__(256)
void argmax_top2_partial_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_v1,
    uint32_t* __restrict__ part_i1,
    float* __restrict__ part_v2,
    uint32_t* __restrict__ part_i2,
    int vocab_size
) {
    __shared__ float w_v1[8];
    __shared__ float w_v2[8];
    __shared__ uint32_t w_i1[8];
    __shared__ uint32_t w_i2[8];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * 256;

    Top2Val cur = {-1e38f, 0u, -1e38f, 0u};
    for (int idx = blockIdx.x * 256 + tid; idx < vocab_size; idx += stride) {
        const float v = logits[idx];
        const uint32_t ui = static_cast<uint32_t>(idx);
        const bool gt1 = (v > cur.v1) || (v == cur.v1 && ui < cur.i1);
        const bool gt2 = (v > cur.v2) || (v == cur.v2 && ui < cur.i2);
        const float next_v2 = gt1 ? cur.v1 : (gt2 ? v : cur.v2);
        const uint32_t next_i2 = gt1 ? cur.i1 : (gt2 ? ui : cur.i2);
        cur.v1 = gt1 ? v : cur.v1;
        cur.i1 = gt1 ? ui : cur.i1;
        cur.v2 = next_v2;
        cur.i2 = next_i2;
    }
    for (int off = 16; off > 0; off >>= 1) {
        Top2Val oth = {
            __shfl_xor(cur.v1, off, 32),
            __shfl_xor(cur.i1, off, 32),
            __shfl_xor(cur.v2, off, 32),
            __shfl_xor(cur.i2, off, 32),
        };
        cur = top2_merge_disjoint(cur, oth);
    }
    if ((tid & 31) == 0) {
        w_v1[tid >> 5] = cur.v1;
        w_v2[tid >> 5] = cur.v2;
        w_i1[tid >> 5] = cur.i1;
        w_i2[tid >> 5] = cur.i2;
    }
    __syncthreads();
    if (tid == 0) {
        Top2Val best = {w_v1[0], w_i1[0], w_v2[0], w_i2[0]};
        for (int w = 1; w < 8; ++w) {
            Top2Val oth = {w_v1[w], w_i1[w], w_v2[w], w_i2[w]};
            best = top2_merge_disjoint(best, oth);
        }
        part_v1[blockIdx.x] = best.v1;
        part_i1[blockIdx.x] = best.i1;
        part_v2[blockIdx.x] = best.v2;
        part_i2[blockIdx.x] = best.i2;
    }
}

// Writes [top1_id, top1_val_bits, margin_bits, top2_val_bits, top2_id] into out_uma[0..5].
extern "C" __global__ __launch_bounds__(128)
void argmax_top2_final_f32(
    const float* __restrict__ part_v1,
    const uint32_t* __restrict__ part_i1,
    const float* __restrict__ part_v2,
    const uint32_t* __restrict__ part_i2,
    uint32_t* __restrict__ out_uma,
    int n_parts
) {
    __shared__ float w_v1[4];
    __shared__ float w_v2[4];
    __shared__ uint32_t w_i1[4];
    __shared__ uint32_t w_i2[4];
    const int tid = threadIdx.x;
    Top2Val cur = {
        (tid < n_parts) ? part_v1[tid] : -1e38f,
        (tid < n_parts) ? part_i1[tid] : 0u,
        (tid < n_parts) ? part_v2[tid] : -1e38f,
        (tid < n_parts) ? part_i2[tid] : 0u,
    };
    for (int off = 16; off > 0; off >>= 1) {
        Top2Val oth = {
            __shfl_xor(cur.v1, off, 32),
            __shfl_xor(cur.i1, off, 32),
            __shfl_xor(cur.v2, off, 32),
            __shfl_xor(cur.i2, off, 32),
        };
        cur = top2_merge_disjoint(cur, oth);
    }
    if ((tid & 31) == 0) {
        w_v1[tid >> 5] = cur.v1;
        w_v2[tid >> 5] = cur.v2;
        w_i1[tid >> 5] = cur.i1;
        w_i2[tid >> 5] = cur.i2;
    }
    __syncthreads();
    if (tid == 0) {
        Top2Val best = {w_v1[0], w_i1[0], w_v2[0], w_i2[0]};
        for (int w = 1; w < 4; ++w) {
            Top2Val oth = {w_v1[w], w_i1[w], w_v2[w], w_i2[w]};
            best = top2_merge_disjoint(best, oth);
        }
        out_uma[0] = best.i1;
        out_uma[1] = __float_as_uint(best.v1);
        out_uma[2] = __float_as_uint(fmaxf(0.0f, best.v1 - best.v2));
        out_uma[3] = __float_as_uint(best.v2);
        out_uma[4] = best.i2;
    }
}

// Multi-wave (256 threads) parallel MoE Top-K selection & softmax normalization.
extern "C" __global__ __launch_bounds__(256)
void moe_route_topk_v2_f32(
    const float* __restrict__ router_logits,
    const float* __restrict__ shared_gate_logit,
    int* __restrict__ expert_ids_out,
    float* __restrict__ expert_weights_out,
    float* __restrict__ shared_weight_out,
    int num_experts,
    int top_k,
    int split_k
) {
    __shared__ float s_logits[1024];
    __shared__ float s_wmax[8];
    __shared__ float cv[256];
    __shared__ int ci[256];
    __shared__ int s_cand;
    __shared__ float s_top_val[32];
    __shared__ int s_top_id[32];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int stride = (shared_gate_logit == nullptr) ? (num_experts + 1) : num_experts;

    if (tid == 0) s_cand = 0;

    // Step 1: 8 waves sum partials for num_experts in parallel
    float mx = -1e38f;
    for (int i = tid; i < num_experts; i += 256) {
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            sum += router_logits[static_cast<size_t>(s) * stride + i];
        }
        s_logits[i] = sum;
        mx = fmaxf(mx, sum);
    }
    if (tid < top_k) {
        s_top_id[tid] = 0;
        s_top_val[tid] = 0.0f;
    }
    // Note: if each wave reduces its local chunk or we find exact top-k iteratively across 256 threads:
    // Find max-k threshold on wave 0 over column maxima? No: find k-th element exact via 10 parallel wave-max peels? Wait:
    // Actually 8 waves scanning 64 elements with ballot pruning is slightly tricky; 10 max-arg reductions over 512 elements on 256 threads = 2 elems/thread!
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 32));
    if (lane == 0) s_wmax[wave] = mx;
    __syncthreads();

    // Since 2 elems/thread (num_experts <= 512), use top-1 argmax peel in registers OR top_k=10 parallel rank count!
    // Wait: exact O(N/8) with zero tie risk: each thread checks if its value >= T_approx? No, parallel top_k iterative peel:
    // Only 10 iterations over `2` registers per thread in 256 threads!
    float v0 = (tid < num_experts) ? s_logits[tid] : -1e38f;
    float v1 = (tid + 256 < num_experts) ? s_logits[tid + 256] : -1e38f;
    if (num_experts > 512) {
        // Fallback: wave 0 handles >512 sequentially (Qwen4 uses 512)
        if (wave == 0) {
            for (int k = 0; k < top_k; ++k) {
                float bval = -1e38f;
                int bid = num_experts;
                for (int i = lane; i < num_experts; i += 32) {
                    const float val = s_logits[i];
                    if (val > bval || (val == bval && i < bid)) {
                        bval = val;
                        bid = i;
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor(bval, off, 32);
                    const int oi = __shfl_xor(bid, off, 32);
                    if (ov > bval || (ov == bval && oi < bid)) {
                        bval = ov;
                        bid = oi;
                    }
                }
                if (lane == 0) {
                    s_top_val[k] = bval;
                    s_top_id[k] = bid;
                    s_logits[bid] = -1e38f;
                }
                __builtin_amdgcn_wave_barrier();
            }
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            float bval = (v0 > v1 || (v0 == v1 && tid < tid + 256)) ? v0 : v1;
            int bid = (v0 > v1 || (v0 == v1 && tid < tid + 256)) ? tid : (tid + 256);
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bval, off, 32);
                const int oi = __shfl_xor(bid, off, 32);
                if (ov > bval || (ov == bval && oi < bid)) {
                    bval = ov;
                    bid = oi;
                }
            }
            if (lane == 0) {
                s_wmax[wave] = bval;
                cv[wave] = bval;
                ci[wave] = bid;
            }
            __syncthreads();
            if (wave == 0 && lane == 0) {
                float fv = cv[0];
                int fi = ci[0];
                for (int w = 1; w < 8; ++w) {
                    if (cv[w] > fv || (cv[w] == fv && ci[w] < fi)) {
                        fv = cv[w];
                        fi = ci[w];
                    }
                }
                s_top_val[k] = fv;
                s_top_id[k] = fi;
                s_cand = fi;
            }
            __syncthreads();
            const int chosen = s_cand;
            if (chosen == tid) v0 = -1e38f;
            if (chosen == tid + 256) v1 = -1e38f;
        }
    }

    if (tid < top_k) {
        const float max_v = s_top_val[0];
        const float w_unnorm = expf(s_top_val[tid] - max_v);
        s_wmax[0] = 0.0f;
        cv[tid] = w_unnorm;
    }
    __syncthreads();
    if (tid == 0) {
        float denom = 0.0f;
        for (int k = 0; k < top_k; ++k) denom += cv[k];
        s_wmax[0] = 1.0f / denom;

        float sh_logit = 0.0f;
        if (shared_gate_logit == nullptr) {
            for (int s = 0; s < split_k; ++s) {
                sh_logit += router_logits[static_cast<size_t>(s) * stride + num_experts];
            }
        } else {
            sh_logit = shared_gate_logit[0];
        }
        shared_weight_out[0] = 1.0f / (1.0f + expf(-sh_logit));
    }
    __syncthreads();
    if (tid < top_k) {
        expert_ids_out[tid] = s_top_id[tid];
        expert_weights_out[tid] = cv[tid] * s_wmax[0];
    }
}

__device__ __forceinline__ float hc4_dequant8_dot_f32(
    uint32_t w_u32,
    float sc,
    const float4 x0,
    const float4 x1,
    float acc
) {
    float p = static_cast<float>(static_cast<int>(w_u32 & 0xFu) - 8) * x0.x;
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 4) & 0xFu) - 8), x0.y, p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 8) & 0xFu) - 8), x0.z, p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 12) & 0xFu) - 8), x0.w, p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 16) & 0xFu) - 8), x1.x, p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 20) & 0xFu) - 8), x1.y, p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 24) & 0xFu) - 8), x1.z, p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>(w_u32 >> 28) - 8), x1.w, p);
    return __builtin_fmaf(sc, p, acc);
}

__device__ __forceinline__ float hc4_dequant8_dot_h2_f32(
    uint32_t w_u32,
    float sc,
    const f16x2* __restrict__ xp,
    float acc
) {
    const f16x2 t0 = xp[0];
    const f16x2 t1 = xp[1];
    const f16x2 t2 = xp[2];
    const f16x2 t3 = xp[3];
    float p = static_cast<float>(static_cast<int>(w_u32 & 0xFu) - 8) * static_cast<float>(t0[0]);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 4) & 0xFu) - 8), static_cast<float>(t0[1]), p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 8) & 0xFu) - 8), static_cast<float>(t1[0]), p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 12) & 0xFu) - 8), static_cast<float>(t1[1]), p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 16) & 0xFu) - 8), static_cast<float>(t2[0]), p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 20) & 0xFu) - 8), static_cast<float>(t2[1]), p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>((w_u32 >> 24) & 0xFu) - 8), static_cast<float>(t3[0]), p);
    p = __builtin_fmaf(static_cast<float>(static_cast<int>(w_u32 >> 28) - 8), static_cast<float>(t3[1]), p);
    return __builtin_fmaf(sc, p, acc);
}

__device__ __forceinline__ float hc4_dequant8_dot_ptr_f32(
    uint32_t w_u32,
    float sc,
    const float* __restrict__ xp,
    float acc
) {
    return hc4_dequant8_dot_f32(
        w_u32,
        sc,
        *reinterpret_cast<const float4*>(xp),
        *reinterpret_cast<const float4*>(xp + 4),
        acc
    );
}

// Q4_64 HC down + inject dot product (`cols / 2` bytes per row, 2x less DRAM than Q8_64).
extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q4_part_f32(
    const uint8_t* __restrict__ fn_u4,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H,
    float* __restrict__ dots_out,
    float* __restrict__ ss_out,
    int M,
    int D,
    int S
) {
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_dots = M * S;

    if (w >= total_dots) {
        if (w < total_dots + S) {
            const int s = w - total_dots;
            const float* hs = H + static_cast<size_t>(s) * D;
            float sq = 0.0f;
            for (int c = lane * 4; c + 3 < D; c += 128) {
                const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                sq = __builtin_fmaf(hv.x, hv.x, sq);
                sq = __builtin_fmaf(hv.y, hv.y, sq);
                sq = __builtin_fmaf(hv.z, hv.z, sq);
                sq = __builtin_fmaf(hv.w, hv.w, sq);
            }
            const int tail = (D / 128) * 128;
            for (int c = tail + lane; c < D; c += 32) {
                const float hv = hs[c];
                sq = __builtin_fmaf(hv, hv, sq);
            }
            sq = wave_sum_f32(sq);
            if (lane == 0) ss_out[s] = sq;
        }
        return;
    }

    const int m = w / S;
    const int s = w % S;
    const int W = S * D;
    const uint8_t* row_u4 = fn_u4 + static_cast<size_t>(m) * (W >> 1) + static_cast<size_t>(s) * (D >> 1);
    const uint16_t* row_sc = fn_sc + static_cast<size_t>(m) * (W >> 6) + static_cast<size_t>(s) * (D >> 6);
    const float* hs = H + static_cast<size_t>(s) * D;

    float acc = 0.0f;
    int c0 = 0;
    for (; c0 + 511 < D; c0 += 512) {
        const int col = c0 + lane * 16;
        const float sc = f16_bits_to_f32(row_sc[(c0 >> 6) + (lane >> 2)]);
        const uint2 w2 = load_nt_u32x2_q4(row_u4 + (col >> 1));
        const float4 x0 = *reinterpret_cast<const float4*>(hs + col);
        const float4 x1 = *reinterpret_cast<const float4*>(hs + col + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(hs + col + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(hs + col + 12);
        acc = hc4_dequant8_dot_f32(w2.x, sc, x0, x1, acc);
        acc = hc4_dequant8_dot_f32(w2.y, sc, x2, x3, acc);
    }
    for (; c0 < D; c0 += 64) {
        const int col = c0 + lane * 2;
        const float sc = f16_bits_to_f32(row_sc[c0 >> 6]);
        const uint8_t b = row_u4[col >> 1];
        const float w0 = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * sc;
        const float w1 = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
        acc = __builtin_fmaf(w0, hs[col], acc);
        acc = __builtin_fmaf(w1, hs[col + 1], acc);
    }

    acc = wave_sum_f32(acc);
    if (lane == 0) dots_out[w] = acc;
}

// Coalesced Q4_32 HC up-mix: layout `[S][L/32][D/32][32_d][16B]`, scales `[S][L/32][D]`.
extern "C" __global__ __launch_bounds__(512)
void hc_up_mix_q4_packed_f32(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots,
    const float* __restrict__ ss,
    const float* __restrict__ H,
    float* __restrict__ x_out,
    float* __restrict__ inject_out,
    int D,
    int L,
    int S,
    int has_inject,
    float eps
) {
    __shared__ float s_inv[8];
    __shared__ float s_t[512];
    __shared__ float s_mix[8 * 32];
    const int tid = threadIdx.x;
    const int w_id = tid >> 5;
    const int s = w_id >> 1;
    const int g_half = w_id & 1;
    const int lane = tid & 31;
    const int db = blockIdx.x;
    const int d = db * 32 + lane;

    if (tid < S) {
        s_inv[tid] = rsqrtf(ss[tid] / static_cast<float>(D) + eps);
    }
    __syncthreads();

    for (int l = tid; l < L; l += blockDim.x) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        s_t[l] = f16_round_f32(xs / (1.0f + expf(-xs)));
    }
    if (blockIdx.x == 0 && has_inject && tid < S) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(L + tid) * S + st], a);
        }
        inject_out[tid] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
    }
    __syncthreads();

    const int G = L >> 5;
    const int half_g = G >> 1;
    const int g_begin = g_half ? half_g : 0;
    const int g_end = g_half ? G : half_g;
    const int d_blocks = D >> 5;
    float logit = 0.0f;
    if (s < S && d < D) {
        for (int g = g_begin; g < g_end; ++g) {
            const float sc = f16_bits_to_f32(up_sc[(static_cast<size_t>(s) * G + g) * D + d]);
            const size_t q_base = ((((static_cast<size_t>(s) * G + g) * d_blocks + db) * 32) + lane) * 16;
            const uint4 w4 = load_nt_u32x4_q4(up_packed_u4 + q_base);
            const float* t_grp = s_t + g * 32;
            logit = hc4_dequant8_dot_ptr_f32(w4.x, sc, t_grp, logit);
            logit = hc4_dequant8_dot_ptr_f32(w4.y, sc, t_grp + 8, logit);
            logit = hc4_dequant8_dot_ptr_f32(w4.z, sc, t_grp + 16, logit);
            logit = hc4_dequant8_dot_ptr_f32(w4.w, sc, t_grp + 24, logit);
        }
    }
    if (g_half == 1 && s < S && d < D) {
        s_mix[s * 32 + lane] = logit;
    }
    __syncthreads();

    if (g_half == 0 && s < S && d < D) {
        logit += s_mix[s * 32 + lane];
        const float sig = 1.0f / (1.0f + expf(-logit));
        const size_t hd_off = static_cast<size_t>(s) * D + d;
        const float nrm = 1.0f + f16_bits_to_f32(norm_f16[hd_off]);
        s_mix[s * 32 + lane] = sig * H[hd_off] * s_inv[s] * nrm;
    }
    __syncthreads();

    if (s == 0 && g_half == 0 && d < D) {
        float mix = 0.0f;
        for (int st = 0; st < S; ++st) {
            mix += s_mix[st * 32 + lane];
        }
        x_out[d] = f16_round_f32(mix / static_cast<float>(S));
    }
}

// Adaptive whole-expert routing: selects top_k, drops tail experts below `tau` while keeping `>= k_min`,
// writes surviving `active_k` to `active_k_out`, and renormalizes weights to sum to `1.0`.
extern "C" __global__ __launch_bounds__(256)
void moe_route_topk_adaptive_f32(
    const float* __restrict__ router_logits,
    const float* __restrict__ shared_gate_logit,
    int* __restrict__ expert_ids_out,
    float* __restrict__ expert_weights_out,
    float* __restrict__ shared_weight_out,
    int* __restrict__ active_k_out,
    int num_experts,
    int top_k,
    int k_min,
    int split_k,
    float tau
) {
    __shared__ float s_logits[1024];
    __shared__ float s_wmax[8];
    __shared__ float cv[256];
    __shared__ int ci[256];
    __shared__ int s_cand;
    __shared__ float s_top_val[32];
    __shared__ int s_top_id[32];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int stride = (shared_gate_logit == nullptr) ? (num_experts + 1) : num_experts;

    if (tid == 0) s_cand = 0;
    for (int i = tid; i < num_experts; i += 256) {
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            sum += router_logits[static_cast<size_t>(s) * stride + i];
        }
        s_logits[i] = sum;
    }
    if (tid < top_k) {
        s_top_id[tid] = 0;
        s_top_val[tid] = 0.0f;
    }
    __syncthreads();

    float v0 = (tid < num_experts) ? s_logits[tid] : -1e38f;
    float v1 = (tid + 256 < num_experts) ? s_logits[tid + 256] : -1e38f;
    for (int k = 0; k < top_k; ++k) {
        float bval = (v0 >= v1) ? v0 : v1;
        int bid = (v0 >= v1) ? tid : (tid + 256);
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bval, off, 32);
            const int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            cv[wave] = bval;
            ci[wave] = bid;
        }
        __syncthreads();
        if (wave == 0 && lane == 0) {
            float fv = cv[0];
            int fi = ci[0];
            for (int w = 1; w < 8; ++w) {
                if (cv[w] > fv || (cv[w] == fv && ci[w] < fi)) {
                    fv = cv[w];
                    fi = ci[w];
                }
            }
            s_top_val[k] = fv;
            s_top_id[k] = fi;
            s_cand = fi;
        }
        __syncthreads();
        const int chosen = s_cand;
        if (chosen == tid) v0 = -1e38f;
        if (chosen == tid + 256) v1 = -1e38f;
    }

    if (tid == 0) {
        const float max_v = s_top_val[0];
        float full_denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            cv[k] = expf(s_top_val[k] - max_v);
            full_denom += cv[k];
        }
        int keep = 0;
        float kept_denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float w = cv[k] / full_denom;
            if (k < k_min || w >= tau) {
                keep = k + 1;
                kept_denom += cv[k];
            } else {
                break;
            }
        }
        if (keep < 1) keep = 1;
        *active_k_out = keep;
        for (int k = 0; k < top_k; ++k) {
            expert_ids_out[k] = s_top_id[k];
            expert_weights_out[k] = (k < keep) ? (cv[k] / kept_denom) : 0.0f;
        }
        float sh_logit = 0.0f;
        if (shared_gate_logit == nullptr) {
            for (int s = 0; s < split_k; ++s) {
                sh_logit += router_logits[static_cast<size_t>(s) * stride + num_experts];
            }
        } else {
            sh_logit = shared_gate_logit[0];
        }
        shared_weight_out[0] = 1.0f / (1.0f + expf(-sh_logit));
    }
    (void)s_wmax;
}

typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

template <bool IsBf16>
__device__ __forceinline__ void gdn_step_full_v2_u16_core(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_u16,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    __shared__ float s_red[16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_buf[16 * 128];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_off = lane * 4;
    if (h >= v_heads) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const float* q_raw = qkv_conv + static_cast<size_t>(kh) * 128;
    const float* k_raw = qkv_conv + qk_dim + static_cast<size_t>(kh) * 128;
    const float* v_raw = qkv_conv + 2 * qk_dim + static_cast<size_t>(h) * 128;

    const float qv = (tid < 128) ? q_raw[tid] : 0.0f;
    const float kv = (tid < 128) ? k_raw[tid] : 0.0f;
    const float q_sq = block_sum_f32<512>(qv * qv, s_red);
    const float k_sq = block_sum_f32<512>(kv * kv, s_red);
    if (tid < 128) {
        s_q[tid] = qv * rsqrtf(q_sq + eps) * 0.088388347648f;
        s_k[tid] = kv * rsqrtf(k_sq + eps);
    }
    __syncthreads();

    float a_val = 0.0f, b_val = 0.0f;
    const int ab_stride = 2 * v_heads;
    for (int sp = 0; sp < ab_split_k; ++sp) {
        a_val += ab_part[static_cast<size_t>(sp) * ab_stride + h];
        b_val += ab_part[static_cast<size_t>(sp) * ab_stride + v_heads + h];
    }
    const float ax = a_val + bf16_to_f32(dt_bias_bf16[h]);
    const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
    const float decay = expf(-expf(bf16_to_f32(a_log_bf16[h])) * sp_val);
    const float beta = 1.0f / (1.0f + expf(-b_val));

    uint16_t* S_h = state_u16 + static_cast<size_t>(h) * 128 * 128;
    const int r0 = wave * 8;
    float4 s_reg[8];
    float4 mem_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (IsBf16) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_u16) + (static_cast<size_t>(h) * 16 + wave) * 128 + v_off;
        float cols[4][8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            unpack_bf16x8(load_nt_u32x4(oct_in + c), cols[c]);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float4 sv = make_float4(
                cols[0][r] * decay,
                cols[1][r] * decay,
                cols[2][r] * decay,
                cols[3][r] * decay
            );
            s_reg[r] = sv;
            const float kr = s_k[r0 + r];
            mem_part.x = __builtin_fmaf(sv.x, kr, mem_part.x);
            mem_part.y = __builtin_fmaf(sv.y, kr, mem_part.y);
            mem_part.z = __builtin_fmaf(sv.z, kr, mem_part.z);
            mem_part.w = __builtin_fmaf(sv.w, kr, mem_part.w);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint2 h2 = load_nt_u32x2_q4(S_h + static_cast<size_t>(r0 + r) * 128 + v_off);
            const float4 sv = make_float4(
                f16_bits_to_f32(h2.x & 0xFFFFu) * decay,
                f16_bits_to_f32(h2.x >> 16) * decay,
                f16_bits_to_f32(h2.y & 0xFFFFu) * decay,
                f16_bits_to_f32(h2.y >> 16) * decay
            );
            s_reg[r] = sv;
            const float kr = s_k[r0 + r];
            mem_part.x = __builtin_fmaf(sv.x, kr, mem_part.x);
            mem_part.y = __builtin_fmaf(sv.y, kr, mem_part.y);
            mem_part.z = __builtin_fmaf(sv.z, kr, mem_part.z);
            mem_part.w = __builtin_fmaf(sv.w, kr, mem_part.w);
        }
    }
    *reinterpret_cast<float4*>(s_buf + wave * 128 + v_off) = mem_part;
    __syncthreads();

    if (tid < 128) {
        float mem = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) mem += s_buf[w * 128 + tid];
        s_delta[tid] = beta * (v_raw[tid] - mem);
    }
    __syncthreads();

    const float4 d4 = *reinterpret_cast<const float4*>(s_delta + v_off);
    float4 y_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (IsBf16) {
        float out_cols[4][8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kr = s_k[r0 + r];
            const float qr = s_q[r0 + r];
            const float4 nv = make_float4(
                __builtin_fmaf(kr, d4.x, s_reg[r].x),
                __builtin_fmaf(kr, d4.y, s_reg[r].y),
                __builtin_fmaf(kr, d4.z, s_reg[r].z),
                __builtin_fmaf(kr, d4.w, s_reg[r].w)
            );
            out_cols[0][r] = nv.x;
            out_cols[1][r] = nv.y;
            out_cols[2][r] = nv.z;
            out_cols[3][r] = nv.w;
            y_part.x = __builtin_fmaf(nv.x, qr, y_part.x);
            y_part.y = __builtin_fmaf(nv.y, qr, y_part.y);
            y_part.z = __builtin_fmaf(nv.z, qr, y_part.z);
            y_part.w = __builtin_fmaf(nv.w, qr, y_part.w);
        }
        uint4* oct_out = reinterpret_cast<uint4*>(state_u16) + (static_cast<size_t>(h) * 16 + wave) * 128 + v_off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            store_nt_u32x4(oct_out + c, pack_bf16x8(out_cols[c]));
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kr = s_k[r0 + r];
            const float qr = s_q[r0 + r];
            const float4 nv = make_float4(
                __builtin_fmaf(kr, d4.x, s_reg[r].x),
                __builtin_fmaf(kr, d4.y, s_reg[r].y),
                __builtin_fmaf(kr, d4.z, s_reg[r].z),
                __builtin_fmaf(kr, d4.w, s_reg[r].w)
            );
            const __half2 h01 = __halves2half2(__float2half_rn(nv.x), __float2half_rn(nv.y));
            const __half2 h23 = __halves2half2(__float2half_rn(nv.z), __float2half_rn(nv.w));
            const u32x2 packed = {*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)};
            __builtin_nontemporal_store(packed, reinterpret_cast<u32x2*>(S_h + static_cast<size_t>(r0 + r) * 128 + v_off));
            y_part.x = __builtin_fmaf(nv.x, qr, y_part.x);
            y_part.y = __builtin_fmaf(nv.y, qr, y_part.y);
            y_part.z = __builtin_fmaf(nv.z, qr, y_part.z);
            y_part.w = __builtin_fmaf(nv.w, qr, y_part.w);
        }
    }
    *reinterpret_cast<float4*>(s_buf + wave * 128 + v_off) = y_part;
    __syncthreads();

    float y_col = 0.0f;
    if (tid < 128) {
#pragma unroll
        for (int w = 0; w < 16; ++w) y_col += s_buf[w * 128 + tid];
    }
    const float y_sq = block_sum_f32<512>(y_col * y_col, s_red);
    if (tid < 128) {
        const float inv_y = rsqrtf(y_sq * (1.0f / 128.0f) + eps);
        const float nw = bf16_to_f32(norm_w_bf16[tid]);
        const float zv = z[static_cast<size_t>(h) * 128 + tid];
        out_f32[static_cast<size_t>(h) * 128 + tid] = (y_col * inv_y * nw) / (1.0f + expf(-zv));
    }
}

// Adaptive FP16 GDN state (113 MB instead of 226.5 MB/tok) with FP32 register accumulation.
extern "C" __global__ __launch_bounds__(512)
void gdn_step_full_v2_f16state_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_f16,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    gdn_step_full_v2_u16_core<false>(
        qkv_conv, z, ab_part, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_f16, out_f32, k_heads, v_heads, ab_split_k, eps
    );
}

// Lossless-range BF16 GDN state (113 MB instead of 226.5 MB/tok) with FP32 register accumulation.
extern "C" __global__ __launch_bounds__(512)
void gdn_step_full_v2_bf16state_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ z,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_bf16,
    float* __restrict__ out_f32,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    gdn_step_full_v2_u16_core<true>(
        qkv_conv, z, ab_part, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_bf16, out_f32, k_heads, v_heads, ab_split_k, eps
    );
}

// ======================= Phase 4: Batched M=1..16 Verify & MTP State Kernels =======================

// Embed M tokens into H_m[M, S, D]. Grid: `(D.div_ceil(256), S, M)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void embed_tokens_m_f32(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ tokens_m,
    float* __restrict__ H_m,
    int D,
    int S
) {
    const int d = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int s = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(blockIdx.z);
    if (d >= D || s >= S) return;
    const int tok = tokens_m[m];
    const float v = bf16_to_f32(embed_bf16[static_cast<size_t>(tok) * D + d]);
    H_m[(static_cast<size_t>(m) * S + s) * D + d] = v;
}

// PLE score U/N for M tokens. Grid: `(S, M, 1)`, Block: `(256, 1, 1)`.
template <bool KvIsF16>
__device__ __forceinline__ void ple_score_u_m_core(
    const void* __restrict__ K_m,
    const void* __restrict__ V_m,
    const float* __restrict__ H_m,
    const uint16_t* __restrict__ norm_k,
    const uint16_t* __restrict__ norm_q,
    const uint16_t* __restrict__ norm_conv,
    float* __restrict__ U_m,
    float* __restrict__ N_m,
    int D,
    int S,
    float eps
) {
    __shared__ float s_red[8];
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const size_t W = static_cast<size_t>(S) * D;
    const size_t sd = static_cast<size_t>(s) * D;
    const size_t m_off = static_cast<size_t>(m) * W + sd;
    const size_t v_off = static_cast<size_t>(m) * D;
    auto load_k = [&](size_t idx) -> float {
        if constexpr (KvIsF16) {
            return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(K_m)[idx]);
        } else {
            return reinterpret_cast<const float*>(K_m)[idx];
        }
    };
    auto load_v = [&](size_t idx) -> float {
        if constexpr (KvIsF16) {
            return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(V_m)[idx]);
        } else {
            return reinterpret_cast<const float*>(V_m)[idx];
        }
    };

    if (D <= 2560) {
        float x_reg[10];
        float q_reg[10];
        float k_sq = 0.0f, q_sq = 0.0f;
        int idx = 0;
        for (int d = tid; d < D; d += 256, ++idx) {
            const float kv = load_k(m_off + d);
            const float qv = H_m[m_off + d];
            x_reg[idx] = kv;
            q_reg[idx] = qv;
            k_sq = __builtin_fmaf(kv, kv, k_sq);
            q_sq = __builtin_fmaf(qv, qv, q_sq);
        }
        const float inv_k = rsqrtf(block_sum_f32<256>(k_sq, s_red) / static_cast<float>(D) + eps);
        const float inv_q = rsqrtf(block_sum_f32<256>(q_sq, s_red) / static_cast<float>(D) + eps);

        float dot_kq = 0.0f;
        idx = 0;
        for (int d = tid; d < D; d += 256, ++idx) {
            const float kn = x_reg[idx] * inv_k * (1.0f + f16_bits_to_f32(norm_k[sd + d]));
            const float qn = q_reg[idx] * inv_q * (1.0f + f16_bits_to_f32(norm_q[sd + d]));
            dot_kq = __builtin_fmaf(kn, qn, dot_kq);
        }
        const float score = block_sum_f32<256>(dot_kq, s_red) / sqrtf(static_cast<float>(D));
        float a = 0.0f;
        if (score != 0.0f) {
            const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
            a = (score < 0.0f) ? -mag : mag;
        }
        const float gate = 1.0f / (1.0f + expf(-a));

        float u_sq = 0.0f;
        idx = 0;
        for (int d = tid; d < D; d += 256, ++idx) {
            const float u = gate * load_v(v_off + d);
            x_reg[idx] = u;
            U_m[m_off + d] = u;
            u_sq = __builtin_fmaf(u, u, u_sq);
        }
        const float inv_u = rsqrtf(block_sum_f32<256>(u_sq, s_red) / static_cast<float>(D) + eps);
        idx = 0;
        for (int d = tid; d < D; d += 256, ++idx) {
            N_m[m_off + d] = f16_round_f32(x_reg[idx] * inv_u * (1.0f + f16_bits_to_f32(norm_conv[sd + d])));
        }
    } else {
        float k_sq = 0.0f, q_sq = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const float kv = load_k(m_off + d);
            const float qv = H_m[m_off + d];
            k_sq = __builtin_fmaf(kv, kv, k_sq);
            q_sq = __builtin_fmaf(qv, qv, q_sq);
        }
        const float inv_k = rsqrtf(block_sum_f32<256>(k_sq, s_red) / static_cast<float>(D) + eps);
        const float inv_q = rsqrtf(block_sum_f32<256>(q_sq, s_red) / static_cast<float>(D) + eps);

        float dot_kq = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const float kn = load_k(m_off + d) * inv_k * (1.0f + f16_bits_to_f32(norm_k[sd + d]));
            const float qn = H_m[m_off + d] * inv_q * (1.0f + f16_bits_to_f32(norm_q[sd + d]));
            dot_kq = __builtin_fmaf(kn, qn, dot_kq);
        }
        const float score = block_sum_f32<256>(dot_kq, s_red) / sqrtf(static_cast<float>(D));
        float a = 0.0f;
        if (score != 0.0f) {
            const float mag = sqrtf(fmaxf(fabsf(score), 1e-6f));
            a = (score < 0.0f) ? -mag : mag;
        }
        const float gate = 1.0f / (1.0f + expf(-a));

        float u_sq = 0.0f;
        for (int d = tid; d < D; d += 256) {
            const float u = gate * load_v(v_off + d);
            U_m[m_off + d] = u;
            u_sq = __builtin_fmaf(u, u, u_sq);
        }
        const float inv_u = rsqrtf(block_sum_f32<256>(u_sq, s_red) / static_cast<float>(D) + eps);
        for (int d = tid; d < D; d += 256) {
            N_m[m_off + d] = f16_round_f32(U_m[m_off + d] * inv_u * (1.0f + f16_bits_to_f32(norm_conv[sd + d])));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void ple_score_u_m_f32(
    const float* __restrict__ K_m,
    const float* __restrict__ V_m,
    const float* __restrict__ H_m,
    const uint16_t* __restrict__ norm_k,
    const uint16_t* __restrict__ norm_q,
    const uint16_t* __restrict__ norm_conv,
    float* __restrict__ U_m,
    float* __restrict__ N_m,
    int D,
    int S,
    float eps
) {
    ple_score_u_m_core<false>(K_m, V_m, H_m, norm_k, norm_q, norm_conv, U_m, N_m, D, S, eps);
}

extern "C" __global__ __launch_bounds__(256)
void ple_score_u_m_f16kv_f32(
    const __half* __restrict__ K_m,
    const __half* __restrict__ V_m,
    const float* __restrict__ H_m,
    const uint16_t* __restrict__ norm_k,
    const uint16_t* __restrict__ norm_q,
    const uint16_t* __restrict__ norm_conv,
    float* __restrict__ U_m,
    float* __restrict__ N_m,
    int D,
    int S,
    float eps
) {
    ple_score_u_m_core<true>(K_m, V_m, H_m, norm_k, norm_q, norm_conv, U_m, N_m, D, S, eps);
}

// PLE conv over M steps into `ple_hist_trial` (`[9, W]`, leaving `ple_hist_active` untouched for rollback).
// Grid: `(W.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
__device__ __forceinline__ void ple_conv_apply_m_core(
    float* __restrict__ H_m,
    const float* __restrict__ U_m,
    const float* __restrict__ N_m,
    const float* __restrict__ ple_hist_active,
    float* __restrict__ ple_hist_trial,
    const uint16_t* __restrict__ conv_w_f16,
    int W,
    int pos0,
    int M,
    int branch_b_start = 0
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (c >= W) return;

    float h_post0[9];
    for (int sl = 0; sl < 9; ++sl) {
        const float v = ple_hist_active[static_cast<size_t>(sl) * W + c];
        ple_hist_trial[static_cast<size_t>(sl) * W + c] = v;
        if (branch_b_start > 0) h_post0[sl] = v;
    }
    const uint16_t* cw = conv_w_f16 + static_cast<size_t>(c) * 4;
    const float c0 = f16_bits_to_f32(cw[0]);
    const float c1 = f16_bits_to_f32(cw[1]);
    const float c2 = f16_bits_to_f32(cw[2]);
    const float c3 = f16_bits_to_f32(cw[3]);

    for (int m = 0; m < M; ++m) {
        if (branch_b_start > 0 && m == branch_b_start) {
            for (int sl = 0; sl < 9; ++sl) {
                ple_hist_trial[static_cast<size_t>(sl) * W + c] = h_post0[sl];
            }
        }
        const int ple_step = (branch_b_start > 0 && m >= branch_b_start)
            ? (pos0 + 1 + (m - branch_b_start))
            : (pos0 + m);
        const int slot0 = ple_step % 9;
        const int slot3 = (ple_step + 3) % 9;
        const int slot6 = (ple_step + 6) % 9;
        const float h0 = ple_hist_trial[static_cast<size_t>(slot0) * W + c];
        const float h1 = ple_hist_trial[static_cast<size_t>(slot3) * W + c];
        const float h2 = ple_hist_trial[static_cast<size_t>(slot6) * W + c];
        const size_t mw = static_cast<size_t>(m) * W + c;
        const float h3 = N_m[mw];

        float sum = c0 * h0;
        sum = __builtin_fmaf(c1, h1, sum);
        sum = __builtin_fmaf(c2, h2, sum);
        sum = __builtin_fmaf(c3, h3, sum);
        const float silu_conv = sum / (1.0f + expf(-sum));
        ple_hist_trial[static_cast<size_t>(slot0) * W + c] = h3;
        if (branch_b_start > 0 && m == 0) {
            h_post0[slot0] = h3;
        }
        H_m[mw] += U_m[mw] + silu_conv;
    }
}

extern "C" __global__ __launch_bounds__(256)
void ple_conv_apply_m_f32(
    float* __restrict__ H_m,
    const float* __restrict__ U_m,
    const float* __restrict__ N_m,
    const float* __restrict__ ple_hist_active,
    float* __restrict__ ple_hist_trial,
    const uint16_t* __restrict__ conv_w_f16,
    int W,
    int pos0,
    int M
) {
    ple_conv_apply_m_core(H_m, U_m, N_m, ple_hist_active, ple_hist_trial, conv_w_f16, W, pos0, M, 0);
}

extern "C" __global__ __launch_bounds__(256)
void ple_conv_apply_m_meta_f32(
    float* __restrict__ H_m,
    const float* __restrict__ U_m,
    const float* __restrict__ N_m,
    const float* __restrict__ ple_hist_active,
    float* __restrict__ ple_hist_trial,
    const uint16_t* __restrict__ conv_w_f16,
    int W,
    const int* __restrict__ step_meta,
    int M
) {
    ple_conv_apply_m_core(H_m, U_m, N_m, ple_hist_active, ple_hist_trial, conv_w_f16, W, step_meta[0], M, step_meta[4]);
}

__device__ __forceinline__ void ple_hist_commit_core(
    float* __restrict__ ple_hist_active,
    const float* __restrict__ N_m,
    int W,
    int pos0,
    int n_acc,
    int branch_start
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (c >= W) return;
    const int start = (n_acc > 9) ? (n_acc - 9) : 0;
    for (int k = start; k < n_acc; ++k) {
        const int slot = (pos0 + k) % 9;
        const int src_m = (k == 0 || branch_start == 0) ? k : (branch_start + k - 1);
        ple_hist_active[static_cast<size_t>(slot) * W + c] = N_m[static_cast<size_t>(src_m) * W + c];
    }
}

extern "C" __global__ __launch_bounds__(256)
void ple_hist_commit_k_f32(
    float* __restrict__ ple_hist_active,
    const float* __restrict__ N_m,
    int W,
    int pos0,
    int n_acc
) {
    ple_hist_commit_core(ple_hist_active, N_m, W, pos0, n_acc, 0);
}

extern "C" __global__ __launch_bounds__(256)
void ple_hist_commit_branch_f32(
    float* __restrict__ ple_hist_active,
    const float* __restrict__ N_m,
    int W,
    int pos0,
    int n_acc,
    int branch_start
) {
    ple_hist_commit_core(ple_hist_active, N_m, W, pos0, n_acc, branch_start);
}

// Parallel 2D PLE conv for prefill: token m reads N_m[m-9, m-6, m-3, m] or ple_hist_active without mutation.
// Grid: `(W.div_ceil(256), M.div_ceil(16), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void ple_conv_apply_prefill_f32(
    float* __restrict__ H_m,
    const float* __restrict__ U_m,
    const float* __restrict__ N_m,
    const float* __restrict__ ple_hist_active,
    const uint16_t* __restrict__ conv_w_f16,
    int W,
    int pos0,
    int M
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (c >= W) return;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int m1 = (m0 + 16 < M) ? (m0 + 16) : M;
    const uint16_t* cw = conv_w_f16 + static_cast<size_t>(c) * 4;
    const float c0 = f16_bits_to_f32(cw[0]);
    const float c1 = f16_bits_to_f32(cw[1]);
    const float c2 = f16_bits_to_f32(cw[2]);
    const float c3 = f16_bits_to_f32(cw[3]);
    for (int m = m0; m < m1; ++m) {
        const int ple_step = pos0 + m;
        const float h0 = (m >= 9) ? N_m[static_cast<size_t>(m - 9) * W + c]
                                  : ple_hist_active[static_cast<size_t>(ple_step % 9) * W + c];
        const float h1 = (m >= 6) ? N_m[static_cast<size_t>(m - 6) * W + c]
                                  : ple_hist_active[static_cast<size_t>((ple_step + 3) % 9) * W + c];
        const float h2 = (m >= 3) ? N_m[static_cast<size_t>(m - 3) * W + c]
                                  : ple_hist_active[static_cast<size_t>((ple_step + 6) % 9) * W + c];
        const size_t mw = static_cast<size_t>(m) * W + c;
        const float h3 = N_m[mw];
        float sum = c0 * h0;
        sum = __builtin_fmaf(c1, h1, sum);
        sum = __builtin_fmaf(c2, h2, sum);
        sum = __builtin_fmaf(c3, h3, sum);
        const float silu_conv = sum / (1.0f + expf(-sum));
        H_m[mw] += U_m[mw] + silu_conv;
    }
}

// Batched Q8_64 HC down-inject & ss across M tokens reading weights ONCE per MT-token chunk with shared H_m staging.
// Grid: `((num_rows.div_ceil(8) * S + 1), 1, 1)`, Block: `(256, 1, 1)`.
template <int MT>
__device__ __forceinline__ void hc_down_inject_q8_m_core(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int total_dot_waves = S * num_rows;
    const int dot_blks = (total_dot_waves + 7) >> 3;
    const int total_dots = num_rows * S;
    const int W = S * D;
    const int blk = static_cast<int>(blockIdx.x);

    if (blk >= dot_blks) {
        if (blk == dot_blks && wave < S) {
            const int s = wave;
            for (int m = 0; m < M; ++m) {
                const float* hs = H_m + static_cast<size_t>(m) * W + static_cast<size_t>(s) * D;
                float sq = 0.0f;
                for (int c = lane * 4; c + 3 < D; c += 128) {
                    const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                    sq = __builtin_fmaf(hv.x, hv.x, sq);
                    sq = __builtin_fmaf(hv.y, hv.y, sq);
                    sq = __builtin_fmaf(hv.z, hv.z, sq);
                    sq = __builtin_fmaf(hv.w, hv.w, sq);
                }
                const int tail = (D / 128) * 128;
                for (int c = tail + lane; c < D; c += 32) {
                    const float hv = hs[c];
                    sq = __builtin_fmaf(hv, hv, sq);
                }
                sq = wave_sum_f32(sq);
                if (lane == 0) ss_m[static_cast<size_t>(m) * S + s] = sq;
            }
        }
        return;
    }

    const int wid = blk * 8 + wave;
    if (wid >= total_dot_waves) return;
    const int s = wid / num_rows;
    const int r_row = wid - s * num_rows;
    const uint8_t* row_u8 = fn_u8 + static_cast<size_t>(r_row) * W + static_cast<size_t>(s) * D;
    const uint16_t* row_sc = fn_sc + static_cast<size_t>(r_row) * (W >> 6) + static_cast<size_t>(s) * (D >> 6);
    const size_t sd = static_cast<size_t>(s) * D;

    for (int m_base = 0; m_base < M; m_base += MT) {
        const int rem = (M - m_base < MT) ? (M - m_base) : MT;
        const float* hs_m = H_m + static_cast<size_t>(m_base) * W + sd;
        float acc[MT];
#pragma unroll
        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;
        int c0 = 0;
        if (c0 + 511 < D) {
            uint16_t cur_sc = row_sc[(c0 >> 6) + (lane >> 2)];
            uint4 cur_w4 = load_nt_u32x4_q4(row_u8 + c0 + lane * 16);
            for (; c0 + 511 < D; c0 += 512) {
                uint16_t nxt_sc = 0u;
                uint4 nxt_w4 = make_uint4(0u, 0u, 0u, 0u);
                if (c0 + 1023 < D) {
                    nxt_sc = row_sc[((c0 + 512) >> 6) + (lane >> 2)];
                    nxt_w4 = load_nt_u32x4_q4(row_u8 + c0 + 512 + lane * 16);
                    __builtin_amdgcn_sched_barrier(0);
                }
                const int col = c0 + lane * 16;
                f16x2 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                hc8_dequant4_f16x2(cur_w4.x, cur_sc, w0a, w0b);
                hc8_dequant4_f16x2(cur_w4.y, cur_sc, w1a, w1b);
                hc8_dequant4_f16x2(cur_w4.z, cur_sc, w2a, w2b);
                hc8_dequant4_f16x2(cur_w4.w, cur_sc, w3a, w3b);
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r < rem) {
                        const float* hs = hs_m + static_cast<size_t>(r) * W + col;
                        const float4 x0 = *reinterpret_cast<const float4*>(hs);
                        const float4 x1 = *reinterpret_cast<const float4*>(hs + 4);
                        const float4 x2 = *reinterpret_cast<const float4*>(hs + 8);
                        const float4 x3 = *reinterpret_cast<const float4*>(hs + 12);
                        acc[r] = hc8_fdot2_f32x4(w0a, w0b, x0, acc[r]);
                        acc[r] = hc8_fdot2_f32x4(w1a, w1b, x1, acc[r]);
                        acc[r] = hc8_fdot2_f32x4(w2a, w2b, x2, acc[r]);
                        acc[r] = hc8_fdot2_f32x4(w3a, w3b, x3, acc[r]);
                    }
                }
                cur_sc = nxt_sc;
                cur_w4 = nxt_w4;
            }
        }
        for (; c0 < D; c0 += 64) {
            const int col = c0 + lane * 2;
            const uint16_t sc_u16 = row_sc[c0 >> 6];
            const uint16_t q2 = *reinterpret_cast<const uint16_t*>(row_u8 + col);
            const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
            const _Float16 w0 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 & 0xFFu) - 128) * static_cast<float>(sc_h));
            const _Float16 w1 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 >> 8) - 128) * static_cast<float>(sc_h));
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r < rem) {
                    const float* hs = hs_m + static_cast<size_t>(r) * W + col;
                    acc[r] = __builtin_fmaf(static_cast<float>(w0), hs[0], acc[r]);
                    acc[r] = __builtin_fmaf(static_cast<float>(w1), hs[1], acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (r < rem) {
                const float av = wave_sum_f32(acc[r]);
                if (lane == 0) {
                    dots_m[static_cast<size_t>(m_base + r) * total_dots + static_cast<size_t>(r_row) * S + s] = av;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_m_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_m_core<4>(fn_u8, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_m6_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_m_core<6>(fn_u8, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_m8_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_m_core<8>(fn_u8, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

// LDS-cached cooperative-H_m HC down + ss_m kernel (8x fewer global H_m loads & f32->f16 convs, bit-exact kld=0.0).
// Grid: `(S * div_ceil(num_rows, 8) + 1, 1, 1)`, Block: `(256, 1, 1)`.
template <int MT>
__device__ __forceinline__ void hc_down_inject_q8_lds_m_core(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_blocks = (num_rows + 7) >> 3;
    const int total_row_blocks = row_blocks * S;
    const int total_dots = num_rows * S;
    const int W = S * D;
    const int blk = static_cast<int>(blockIdx.x);

    if (blk >= total_row_blocks) {
        if (blk == total_row_blocks && wave < S) {
            const int s = wave;
            for (int m = 0; m < M; ++m) {
                const float* hs = H_m + static_cast<size_t>(m) * W + static_cast<size_t>(s) * D;
                float sq = 0.0f;
                for (int c = lane * 4; c + 3 < D; c += 128) {
                    const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                    sq = __builtin_fmaf(hv.x, hv.x, sq);
                    sq = __builtin_fmaf(hv.y, hv.y, sq);
                    sq = __builtin_fmaf(hv.z, hv.z, sq);
                    sq = __builtin_fmaf(hv.w, hv.w, sq);
                }
                const int tail = (D / 128) * 128;
                for (int c = tail + lane; c < D; c += 32) {
                    const float hv = hs[c];
                    sq = __builtin_fmaf(hv, hv, sq);
                }
                sq = wave_sum_f32(sq);
                if (lane == 0) ss_m[static_cast<size_t>(m) * S + s] = sq;
            }
        }
        return;
    }

    const int s = blk / row_blocks;
    const int r_row = (blk - s * row_blocks) * 8 + wave;
    const bool row_ok = (r_row < num_rows);
    const uint8_t* row_u8 = row_ok
        ? (fn_u8 + static_cast<size_t>(r_row) * W + static_cast<size_t>(s) * D)
        : nullptr;
    const uint16_t* row_sc = row_ok
        ? (fn_sc + static_cast<size_t>(r_row) * (W >> 6) + static_cast<size_t>(s) * (D >> 6))
        : nullptr;
    const size_t sd = static_cast<size_t>(s) * D;

    __shared__ uint32_t s_h[MT][256];

    for (int m_base = 0; m_base < M; m_base += MT) {
        const int rem = (M - m_base < MT) ? (M - m_base) : MT;
        const float* hs_m = H_m + static_cast<size_t>(m_base) * W + sd;
        float acc[MT];
#pragma unroll
        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

        int c0 = 0;
        if (c0 + 511 < D) {
            uint16_t cur_sc = row_ok ? row_sc[(c0 >> 6) + (lane >> 2)] : 0u;
            uint4 cur_w4 = row_ok ? load_nt_u32x4_q4(row_u8 + c0 + lane * 16) : make_uint4(0u, 0u, 0u, 0u);
            for (; c0 + 511 < D; c0 += 512) {
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r < rem) {
                        const float2 hv = *reinterpret_cast<const float2*>(
                            hs_m + static_cast<size_t>(r) * W + c0 + tid * 2
                        );
                        const f16x2 h01 = {static_cast<_Float16>(hv.x), static_cast<_Float16>(hv.y)};
                        s_h[r][tid] = *reinterpret_cast<const uint32_t*>(&h01);
                    }
                }
                uint16_t nxt_sc = 0u;
                uint4 nxt_w4 = make_uint4(0u, 0u, 0u, 0u);
                if (row_ok && c0 + 1023 < D) {
                    nxt_sc = row_sc[((c0 + 512) >> 6) + (lane >> 2)];
                    nxt_w4 = load_nt_u32x4_q4(row_u8 + c0 + 512 + lane * 16);
                }
                __syncthreads();
                if (row_ok) {
                    f16x2 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                    hc8_dequant4_f16x2(cur_w4.x, cur_sc, w0a, w0b);
                    hc8_dequant4_f16x2(cur_w4.y, cur_sc, w1a, w1b);
                    hc8_dequant4_f16x2(cur_w4.z, cur_sc, w2a, w2b);
                    hc8_dequant4_f16x2(cur_w4.w, cur_sc, w3a, w3b);
#pragma unroll
                    for (int r = 0; r < MT; ++r) {
                        if (r < rem) {
                            const uint4 h0 = *reinterpret_cast<const uint4*>(&s_h[r][lane * 8]);
                            const uint4 h1 = *reinterpret_cast<const uint4*>(&s_h[r][lane * 8 + 4]);
                            acc[r] = hc8_fdot2_h4_f32(w0a, w0b, h0.x, h0.y, acc[r]);
                            acc[r] = hc8_fdot2_h4_f32(w1a, w1b, h0.z, h0.w, acc[r]);
                            acc[r] = hc8_fdot2_h4_f32(w2a, w2b, h1.x, h1.y, acc[r]);
                            acc[r] = hc8_fdot2_h4_f32(w3a, w3b, h1.z, h1.w, acc[r]);
                        }
                    }
                    cur_sc = nxt_sc;
                    cur_w4 = nxt_w4;
                }
                if (c0 + 1023 < D || m_base + MT < M) {
                    __syncthreads();
                }
            }
        }
        if (row_ok) {
            for (; c0 < D; c0 += 64) {
                const int col = c0 + lane * 2;
                const uint16_t sc_u16 = row_sc[c0 >> 6];
                const uint16_t q2 = *reinterpret_cast<const uint16_t*>(row_u8 + col);
                const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
                const _Float16 w0 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 & 0xFFu) - 128) * static_cast<float>(sc_h));
                const _Float16 w1 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q2 >> 8) - 128) * static_cast<float>(sc_h));
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r < rem) {
                        const float* hs = hs_m + static_cast<size_t>(r) * W + col;
                        acc[r] = __builtin_fmaf(static_cast<float>(w0), hs[0], acc[r]);
                        acc[r] = __builtin_fmaf(static_cast<float>(w1), hs[1], acc[r]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (r < rem) {
                    const float av = wave_sum_f32(acc[r]);
                    if (lane == 0) {
                        dots_m[static_cast<size_t>(m_base + r) * total_dots + static_cast<size_t>(r_row) * S + s] = av;
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_lds_m4_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_lds_m_core<4>(fn_u8, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_lds_m6_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_lds_m_core<6>(fn_u8, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_lds_m8_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_lds_m_core<8>(fn_u8, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

// Pack H_m[M, S, D] FP32 -> H_f16_m[M, S, D] FP16 and compute ss_m[M, S] in one pass.
// Grid: `(M, 1, 1)`, Block: `(S * 32, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_pack_h_f16_ss_m_f32(
    const float* __restrict__ H_m,
    __half* __restrict__ H_f16_m,
    float* __restrict__ ss_m,
    int D,
    int S
) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int m = static_cast<int>(blockIdx.x);
    if (wave >= S) return;
    const int s = wave;
    const size_t base = (static_cast<size_t>(m) * S + s) * D;
    const float* src = H_m + base;
    uint16_t* dst = reinterpret_cast<uint16_t*>(H_f16_m) + base;

    float sq = 0.0f;
    for (int c = lane * 4; c + 3 < D; c += 128) {
        const float4 hv = *reinterpret_cast<const float4*>(src + c);
        sq = __builtin_fmaf(hv.x, hv.x, sq);
        sq = __builtin_fmaf(hv.y, hv.y, sq);
        sq = __builtin_fmaf(hv.z, hv.z, sq);
        sq = __builtin_fmaf(hv.w, hv.w, sq);
        const f16x2 h01 = {static_cast<_Float16>(hv.x), static_cast<_Float16>(hv.y)};
        const f16x2 h23 = {static_cast<_Float16>(hv.z), static_cast<_Float16>(hv.w)};
        const uint2 p = {*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)};
        *reinterpret_cast<uint2*>(dst + c) = p;
    }
    const int tail = (D / 128) * 128;
    for (int c = tail + lane; c < D; c += 32) {
        const float hv = src[c];
        sq = __builtin_fmaf(hv, hv, sq);
        dst[c] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(hv)));
    }
    sq = wave_sum_f32(sq);
    if (lane == 0) {
        ss_m[static_cast<size_t>(m) * S + s] = sq;
    }
}

// 2-row-per-wave FP16-activation HC down GEMV (16 rows/WG, reuses 32B H_f16 loads across 2 rows).
// Grid: `(min((S * ((num_rows + 1) / 2) + 7) / 8, 80), 1, 1)`, Block: `(256, 1, 1)`.
template <int MT>
__device__ __forceinline__ void hc_down_inject_q8_f16x_m_core(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const __half* __restrict__ H_f16_m,
    float* __restrict__ dots_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int n_pairs = (num_rows + 1) >> 1;
    const int total_waves = S * n_pairs;
    const int total_blks = (total_waves + 7) >> 3;
    const int W = S * D;
    const int sc_stride = W >> 6;
    const int total_dots = num_rows * S;
    const uint16_t* h_f16_u16 = reinterpret_cast<const uint16_t*>(H_f16_m);

    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int wid = blk * 8 + wave;
        if (wid >= total_waves) continue;
        const int s = wid / n_pairs;
        const int r0 = (wid - s * n_pairs) * 2;
        const int r1 = r0 + 1;
        const bool has_r1 = (r1 < num_rows);
        const size_t sd = static_cast<size_t>(s) * D;
        const uint8_t* row0_u8 = fn_u8 + static_cast<size_t>(r0) * W + sd;
        const uint16_t* row0_sc = fn_sc + static_cast<size_t>(r0) * sc_stride + (sd >> 6);
        const uint8_t* row1_u8 = fn_u8 + static_cast<size_t>(has_r1 ? r1 : r0) * W + sd;
        const uint16_t* row1_sc = fn_sc + static_cast<size_t>(has_r1 ? r1 : r0) * sc_stride + (sd >> 6);

    for (int m_base = 0; m_base < M; m_base += MT) {
        const int rem = (M - m_base < MT) ? (M - m_base) : MT;
        const uint16_t* hs_base = h_f16_u16 + static_cast<size_t>(m_base) * W + sd;
        float acc0[MT], acc1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }
        int c0 = 0;
        if (c0 + 511 < D) {
            uint16_t cur_sc0 = row0_sc[(c0 >> 6) + (lane >> 2)];
            uint4 cur_w0 = load_nt_u32x4_q4(row0_u8 + c0 + lane * 16);
            uint16_t cur_sc1 = has_r1 ? row1_sc[(c0 >> 6) + (lane >> 2)] : 0u;
            uint4 cur_w1 = has_r1 ? load_nt_u32x4_q4(row1_u8 + c0 + lane * 16) : make_uint4(0u, 0u, 0u, 0u);
            for (; c0 + 511 < D; c0 += 512) {
                uint16_t nxt_sc0 = 0u, nxt_sc1 = 0u;
                uint4 nxt_w0 = make_uint4(0u, 0u, 0u, 0u), nxt_w1 = nxt_w0;
                if (c0 + 1023 < D) {
                    const int sc_idx = ((c0 + 512) >> 6) + (lane >> 2);
                    const int u8_off = c0 + 512 + lane * 16;
                    nxt_sc0 = row0_sc[sc_idx];
                    nxt_w0 = load_nt_u32x4_q4(row0_u8 + u8_off);
                    if (has_r1) {
                        nxt_sc1 = row1_sc[sc_idx];
                        nxt_w1 = load_nt_u32x4_q4(row1_u8 + u8_off);
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                const int col = c0 + lane * 16;
                f16x2 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                hc8_dequant4_f16x2(cur_w0.x, cur_sc0, w0a, w0b);
                hc8_dequant4_f16x2(cur_w0.y, cur_sc0, w1a, w1b);
                hc8_dequant4_f16x2(cur_w0.z, cur_sc0, w2a, w2b);
                hc8_dequant4_f16x2(cur_w0.w, cur_sc0, w3a, w3b);
                f16x2 v0a = {}, v0b = {}, v1a = {}, v1b = {}, v2a = {}, v2b = {}, v3a = {}, v3b = {};
                if (has_r1) {
                    hc8_dequant4_f16x2(cur_w1.x, cur_sc1, v0a, v0b);
                    hc8_dequant4_f16x2(cur_w1.y, cur_sc1, v1a, v1b);
                    hc8_dequant4_f16x2(cur_w1.z, cur_sc1, v2a, v2b);
                    hc8_dequant4_f16x2(cur_w1.w, cur_sc1, v3a, v3b);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rem) {
                        const uint16_t* hs = hs_base + static_cast<size_t>(m) * W + col;
                        const uint4 h0 = *reinterpret_cast<const uint4*>(hs);
                        const uint4 h1 = *reinterpret_cast<const uint4*>(hs + 8);
                        acc0[m] = hc8_fdot2_h4_f32(w0a, w0b, h0.x, h0.y, acc0[m]);
                        acc0[m] = hc8_fdot2_h4_f32(w1a, w1b, h0.z, h0.w, acc0[m]);
                        acc0[m] = hc8_fdot2_h4_f32(w2a, w2b, h1.x, h1.y, acc0[m]);
                        acc0[m] = hc8_fdot2_h4_f32(w3a, w3b, h1.z, h1.w, acc0[m]);
                        if (has_r1) {
                            acc1[m] = hc8_fdot2_h4_f32(v0a, v0b, h0.x, h0.y, acc1[m]);
                            acc1[m] = hc8_fdot2_h4_f32(v1a, v1b, h0.z, h0.w, acc1[m]);
                            acc1[m] = hc8_fdot2_h4_f32(v2a, v2b, h1.x, h1.y, acc1[m]);
                            acc1[m] = hc8_fdot2_h4_f32(v3a, v3b, h1.z, h1.w, acc1[m]);
                        }
                    }
                }
                cur_sc0 = nxt_sc0;
                cur_w0 = nxt_w0;
                cur_sc1 = nxt_sc1;
                cur_w1 = nxt_w1;
            }
        }
        for (; c0 < D; c0 += 64) {
            const int col = c0 + lane * 2;
            const _Float16 sc0 = *reinterpret_cast<const _Float16*>(&row0_sc[c0 >> 6]);
            const uint16_t q0 = *reinterpret_cast<const uint16_t*>(row0_u8 + col);
            const _Float16 w00 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q0 & 0xFFu) - 128) * static_cast<float>(sc0));
            const _Float16 w01 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q0 >> 8) - 128) * static_cast<float>(sc0));
            _Float16 w10 = 0, w11 = 0;
            if (has_r1) {
                const _Float16 sc1 = *reinterpret_cast<const _Float16*>(&row1_sc[c0 >> 6]);
                const uint16_t q1 = *reinterpret_cast<const uint16_t*>(row1_u8 + col);
                w10 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q1 & 0xFFu) - 128) * static_cast<float>(sc1));
                w11 = static_cast<_Float16>(static_cast<float>(static_cast<int>(q1 >> 8) - 128) * static_cast<float>(sc1));
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < rem) {
                    const uint32_t h2 = *reinterpret_cast<const uint32_t*>(hs_base + static_cast<size_t>(m) * W + col);
                    const float x0 = f16_bits_to_f32(h2 & 0xFFFFu);
                    const float x1 = f16_bits_to_f32(h2 >> 16);
                    acc0[m] = __builtin_fmaf(static_cast<float>(w00), x0, acc0[m]);
                    acc0[m] = __builtin_fmaf(static_cast<float>(w01), x1, acc0[m]);
                    if (has_r1) {
                        acc1[m] = __builtin_fmaf(static_cast<float>(w10), x0, acc1[m]);
                        acc1[m] = __builtin_fmaf(static_cast<float>(w11), x1, acc1[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < rem) {
                const float av0 = wave_sum_f32(acc0[m]);
                if (lane == 0) {
                    dots_m[static_cast<size_t>(m_base + m) * total_dots + static_cast<size_t>(r0) * S + s] = av0;
                }
                if (has_r1) {
                    const float av1 = wave_sum_f32(acc1[m]);
                    if (lane == 0) {
                        dots_m[static_cast<size_t>(m_base + m) * total_dots + static_cast<size_t>(r1) * S + s] = av1;
                    }
                }
            }
        }
    }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_f16x_m4_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const __half* __restrict__ H_f16_m,
    float* __restrict__ dots_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_f16x_m_core<4>(fn_u8, fn_sc, H_f16_m, dots_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_f16x_m6_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const __half* __restrict__ H_f16_m,
    float* __restrict__ dots_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_f16x_m_core<6>(fn_u8, fn_sc, H_f16_m, dots_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q8_f16x_m8_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const __half* __restrict__ H_f16_m,
    float* __restrict__ dots_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q8_f16x_m_core<8>(fn_u8, fn_sc, H_f16_m, dots_m, num_rows, D, S, M);
}

template <int MT>
__device__ __forceinline__ void hc_down_inject_q4_m_core(
    const uint8_t* __restrict__ fn_u4,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    const int w = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_dots = num_rows * S;
    const int W = S * D;

    if (w >= total_dots) {
        if (w < total_dots + S) {
            const int s = w - total_dots;
            for (int m = 0; m < M; ++m) {
                const float* hs = H_m + static_cast<size_t>(m) * W + static_cast<size_t>(s) * D;
                float sq = 0.0f;
                for (int c = lane * 4; c + 3 < D; c += 128) {
                    const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                    sq = __builtin_fmaf(hv.x, hv.x, sq);
                    sq = __builtin_fmaf(hv.y, hv.y, sq);
                    sq = __builtin_fmaf(hv.z, hv.z, sq);
                    sq = __builtin_fmaf(hv.w, hv.w, sq);
                }
                const int tail = (D / 128) * 128;
                for (int c = tail + lane; c < D; c += 32) {
                    const float hv = hs[c];
                    sq = __builtin_fmaf(hv, hv, sq);
                }
                sq = wave_sum_f32(sq);
                if (lane == 0) ss_m[static_cast<size_t>(m) * S + s] = sq;
            }
        }
        return;
    }

    const int r_row = w / S;
    const int s = w % S;
    const uint8_t* row_u4 = fn_u4 + static_cast<size_t>(r_row) * (W >> 1) + static_cast<size_t>(s) * (D >> 1);
    const uint16_t* row_sc = fn_sc + static_cast<size_t>(r_row) * (W >> 6) + static_cast<size_t>(s) * (D >> 6);
    const size_t sd = static_cast<size_t>(s) * D;

    for (int m_base = 0; m_base < M; m_base += MT) {
        float acc[MT];
#pragma unroll
        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;
        int c0 = 0;
        for (; c0 + 511 < D; c0 += 512) {
            const int col = c0 + lane * 16;
            const float sc = f16_bits_to_f32(row_sc[(c0 >> 6) + (lane >> 2)]);
            const uint2 w2 = load_nt_u32x2_q4(row_u4 + (col >> 1));
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m_base + r < M) {
                    const float* hs = H_m + static_cast<size_t>(m_base + r) * W + sd + col;
                    const float4 x0 = *reinterpret_cast<const float4*>(hs);
                    const float4 x1 = *reinterpret_cast<const float4*>(hs + 4);
                    const float4 x2 = *reinterpret_cast<const float4*>(hs + 8);
                    const float4 x3 = *reinterpret_cast<const float4*>(hs + 12);
                    acc[r] = hc4_dequant8_dot_f32(w2.x, sc, x0, x1, acc[r]);
                    acc[r] = hc4_dequant8_dot_f32(w2.y, sc, x2, x3, acc[r]);
                }
            }
        }
        for (; c0 < D; c0 += 64) {
            const int col = c0 + lane * 2;
            const float sc = f16_bits_to_f32(row_sc[c0 >> 6]);
            const uint8_t b = row_u4[col >> 1];
            const float w0 = static_cast<float>(static_cast<int>(b & 0xFu) - 8) * sc;
            const float w1 = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m_base + r < M) {
                    const float* hs = H_m + static_cast<size_t>(m_base + r) * W + sd + col;
                    acc[r] = __builtin_fmaf(w0, hs[0], acc[r]);
                    acc[r] = __builtin_fmaf(w1, hs[1], acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m_base + r < M) {
                const float av = wave_sum_f32(acc[r]);
                if (lane == 0) {
                    dots_m[static_cast<size_t>(m_base + r) * total_dots + w] = av;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q4_m_f32(
    const uint8_t* __restrict__ fn_u4,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q4_m_core<4>(fn_u4, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q4_m6_f32(
    const uint8_t* __restrict__ fn_u4,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q4_m_core<6>(fn_u4, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_down_inject_q4_m8_f32(
    const uint8_t* __restrict__ fn_u4,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    hc_down_inject_q4_m_core<8>(fn_u4, fn_sc, H_m, dots_m, ss_m, num_rows, D, S, M);
}

// Batched Q8_32 / Q4_32 HC up-mix across M tokens reading HC weights ONCE (M <= MT, L <= 384). Grid: `(D / 32, 1, 1)`, Block: `(S * 64, 1, 1)`.
template <int MT, bool IsQ4>
__device__ __forceinline__ void hc_up_mix_packed_m_core(
    const uint8_t* __restrict__ up_packed,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    __shared__ float s_inv[MT][8];
    __shared__ union {
        float f[MT][384];
        __half h[MT][384];
    } s_t;
    __shared__ float s_mix_m[MT][8 * 32];
    const int tid = static_cast<int>(threadIdx.x);
    const int w_id = tid >> 5;
    const int s = w_id >> 1;
    const int g_half = w_id & 1;
    const int lane = tid & 31;
    const int db = static_cast<int>(blockIdx.x);
    const int d = db * 32 + lane;
    const int Mu = __builtin_amdgcn_readfirstlane(M);
    const size_t dots_stride = static_cast<size_t>(L + (has_inject ? S : 0)) * S;

    for (int idx = tid; idx < Mu * S; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / S;
        const int st = idx - m * S;
        s_inv[m][st] = rsqrtf(ss_m[static_cast<size_t>(m) * S + st] / static_cast<float>(D) + eps);
    }
    __syncthreads();

    for (int idx = tid; idx < Mu * L; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / L;
        const int l = idx - m * L;
        const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[m][st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        if constexpr (IsQ4) {
            s_t.f[m][l] = f16_round_f32(xs / (1.0f + expf(-xs)));
        } else {
            s_t.h[m][l] = __float2half_rn(xs / (1.0f + expf(-xs)));
        }
    }
    if (blockIdx.x == 0 && has_inject) {
        for (int idx = tid; idx < Mu * S; idx += static_cast<int>(blockDim.x)) {
            const int m = idx / S;
            const int st = idx - m * S;
            const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
            float a = 0.0f;
            for (int st2 = 0; st2 < S; ++st2) {
                a = __builtin_fmaf(s_inv[m][st2], dots[static_cast<size_t>(L + st) * S + st2], a);
            }
            inject_out_m[static_cast<size_t>(m) * S + st] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
        }
    }
    __syncthreads();

    float logits[MT] = {};
    const int G = __builtin_amdgcn_readfirstlane(L >> 5);
    const int half_g = G >> 1;
    const int g_begin = g_half ? half_g : 0;
    const int g_end = g_half ? G : half_g;
    const int d_blocks = D >> 5;
    if (s < S && d < D && g_begin < g_end) {
        uint16_t cur_sc = up_sc[(static_cast<size_t>(s) * G + g_begin) * D + d];
        uint4 cur_w0 = make_uint4(0u, 0u, 0u, 0u), cur_w1 = cur_w0;
        if constexpr (IsQ4) {
            const size_t q_base = ((((static_cast<size_t>(s) * G + g_begin) * d_blocks + db) * 32) + lane) * 16;
            cur_w0 = load_nt_u32x4_q4(up_packed + q_base);
        } else {
            const size_t q_base = ((((static_cast<size_t>(s) * G + g_begin) * d_blocks + db) * 2) * 32 + lane) * 16;
            cur_w0 = load_nt_u32x4_q4(up_packed + q_base);
            cur_w1 = load_nt_u32x4_q4(up_packed + q_base + 512);
        }

        for (int g = g_begin; g < g_end; ++g) {
            uint16_t nxt_sc = 0u;
            uint4 nxt_w0 = make_uint4(0u, 0u, 0u, 0u), nxt_w1 = nxt_w0;
            if (g + 1 < g_end) {
                nxt_sc = up_sc[(static_cast<size_t>(s) * G + (g + 1)) * D + d];
                if constexpr (IsQ4) {
                    const size_t q_base = ((((static_cast<size_t>(s) * G + (g + 1)) * d_blocks + db) * 32) + lane) * 16;
                    nxt_w0 = load_nt_u32x4_q4(up_packed + q_base);
                } else {
                    const size_t q_base = ((((static_cast<size_t>(s) * G + (g + 1)) * d_blocks + db) * 2) * 32 + lane) * 16;
                    nxt_w0 = load_nt_u32x4_q4(up_packed + q_base);
                    nxt_w1 = load_nt_u32x4_q4(up_packed + q_base + 512);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            const int t_off = g * 32;
            if constexpr (IsQ4) {
                const float sc = f16_bits_to_f32(cur_sc);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < Mu) {
                        const float* t_grp = &s_t.f[m][t_off];
                        float lg = logits[m];
                        lg = hc4_dequant8_dot_ptr_f32(cur_w0.x, sc, t_grp, lg);
                        lg = hc4_dequant8_dot_ptr_f32(cur_w0.y, sc, t_grp + 8, lg);
                        lg = hc4_dequant8_dot_ptr_f32(cur_w0.z, sc, t_grp + 16, lg);
                        lg = hc4_dequant8_dot_ptr_f32(cur_w0.w, sc, t_grp + 24, lg);
                        logits[m] = lg;
                    }
                }
            } else {
                const uint32_t ws[8] = {cur_w0.x, cur_w0.y, cur_w0.z, cur_w0.w, cur_w1.x, cur_w1.y, cur_w1.z, cur_w1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    f16x2 wa, wb;
                    hc8_dequant4_h2(ws[k], cur_sc, wa, wb);
                    const int k_off = t_off + k * 4;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m < Mu) {
                            const f16x2 t0 = *reinterpret_cast<const f16x2*>(&s_t.h[m][k_off]);
                            const f16x2 t1 = *reinterpret_cast<const f16x2*>(&s_t.h[m][k_off + 2]);
                            float lg = logits[m];
                            lg = __builtin_amdgcn_fdot2(wa, t0, lg, false);
                            lg = __builtin_amdgcn_fdot2(wb, t1, lg, false);
                            logits[m] = lg;
                        }
                    }
                }
            }
            cur_sc = nxt_sc;
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
        }
    }

    if (g_half == 1 && s < S && d < D) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < Mu) {
                s_mix_m[m][s * 32 + lane] = logits[m];
            }
        }
    }
    __syncthreads();

    const size_t hd_off = static_cast<size_t>(s) * D + d;
    const float nrm = (g_half == 0 && s < S && d < D) ? (1.0f + f16_bits_to_f32(norm_f16[hd_off])) : 0.0f;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (g_half == 0 && m < Mu && s < S && d < D) {
            const float lg = logits[m] + s_mix_m[m][s * 32 + lane];
            const float sig = 1.0f / (1.0f + expf(-lg));
            const float* H = H_m + static_cast<size_t>(m) * S * D;
            s_mix_m[m][s * 32 + lane] = sig * H[hd_off] * s_inv[m][s] * nrm;
        }
    }
    __syncthreads();
    if (s == 0 && g_half == 0 && d < D) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < Mu) {
                float mix = 0.0f;
                for (int st = 0; st < S; ++st) {
                    mix += s_mix_m[m][st * 32 + lane];
                }
                x_out_m[static_cast<size_t>(m) * D + d] = f16_round_f32(mix / static_cast<float>(S));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q8_packed_m_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<16, false>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q8_packed_m4_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<4, false>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q8_packed_m6_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<6, false>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q8_packed_m8_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<8, false>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

// 16-col/WG (128 WGs for D=2048, S<=4 waves) Q8 HC up+mix removing G-half barrier via warp shuffle.
template <int MT>
__device__ __forceinline__ void hc_up_mix_q8_packed_d16_m_core(
    const uint8_t* __restrict__ up_packed,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    __shared__ float s_inv[MT][8];
    __shared__ __half s_t_h[MT][384];
    __shared__ float s_mix_m[MT][8 * 16];
    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int sub_g = lane >> 4;
    const int blk = static_cast<int>(blockIdx.x);
    const int db = blk >> 1;
    const int col32 = (blk & 1) * 16 + lane16;
    const int d = db * 32 + col32;
    const int Mu = __builtin_amdgcn_readfirstlane(M);
    const size_t dots_stride = static_cast<size_t>(L + (has_inject ? S : 0)) * S;

    for (int idx = tid; idx < Mu * S; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / S;
        const int st = idx - m * S;
        s_inv[m][st] = rsqrtf(ss_m[static_cast<size_t>(m) * S + st] / static_cast<float>(D) + eps);
    }
    __syncthreads();

    for (int idx = tid; idx < Mu * L; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / L;
        const int l = idx - m * L;
        const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[m][st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        s_t_h[m][l] = __float2half_rn(xs / (1.0f + expf(-xs)));
    }
    if (blk == 0 && has_inject) {
        for (int idx = tid; idx < Mu * S; idx += static_cast<int>(blockDim.x)) {
            const int m = idx / S;
            const int st = idx - m * S;
            const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
            float a = 0.0f;
            for (int st2 = 0; st2 < S; ++st2) {
                a = __builtin_fmaf(s_inv[m][st2], dots[static_cast<size_t>(L + st) * S + st2], a);
            }
            inject_out_m[static_cast<size_t>(m) * S + st] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
        }
    }
    __syncthreads();

    float logits[MT] = {};
    const int G = __builtin_amdgcn_readfirstlane(L >> 5);
    const int half_g = G >> 1;
    const int g_begin = sub_g ? half_g : 0;
    const int g_end = sub_g ? G : half_g;
    const int d_blocks = D >> 5;
    if (s < S && d < D && g_begin < g_end) {
        uint16_t cur_sc = up_sc[(static_cast<size_t>(s) * G + g_begin) * D + d];
        const size_t q_base0 = ((((static_cast<size_t>(s) * G + g_begin) * d_blocks + db) * 2) * 32 + col32) * 16;
        uint4 cur_w0 = load_nt_u32x4_q4(up_packed + q_base0);
        uint4 cur_w1 = load_nt_u32x4_q4(up_packed + q_base0 + 512);

        for (int g = g_begin; g < g_end; ++g) {
            uint16_t nxt_sc = 0u;
            uint4 nxt_w0 = make_uint4(0u, 0u, 0u, 0u), nxt_w1 = nxt_w0;
            if (g + 1 < g_end) {
                nxt_sc = up_sc[(static_cast<size_t>(s) * G + (g + 1)) * D + d];
                const size_t q_base = ((((static_cast<size_t>(s) * G + (g + 1)) * d_blocks + db) * 2) * 32 + col32) * 16;
                nxt_w0 = load_nt_u32x4_q4(up_packed + q_base);
                nxt_w1 = load_nt_u32x4_q4(up_packed + q_base + 512);
                __builtin_amdgcn_sched_barrier(0);
            }
            const int t_off = g * 32;
            const uint32_t ws[8] = {cur_w0.x, cur_w0.y, cur_w0.z, cur_w0.w, cur_w1.x, cur_w1.y, cur_w1.z, cur_w1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                f16x2 wa, wb;
                hc8_dequant4_h2(ws[k], cur_sc, wa, wb);
                const int k_off = t_off + k * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < Mu) {
                        const f16x2 t0 = *reinterpret_cast<const f16x2*>(&s_t_h[m][k_off]);
                        const f16x2 t1 = *reinterpret_cast<const f16x2*>(&s_t_h[m][k_off + 2]);
                        float lg = logits[m];
                        lg = __builtin_amdgcn_fdot2(wa, t0, lg, false);
                        lg = __builtin_amdgcn_fdot2(wb, t1, lg, false);
                        logits[m] = lg;
                    }
                }
            }
            cur_sc = nxt_sc;
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
        }
    }

    const size_t hd_off = static_cast<size_t>(s) * D + d;
    const float nrm = (sub_g == 0 && s < S && d < D) ? (1.0f + f16_bits_to_f32(norm_f16[hd_off])) : 0.0f;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float oth = __shfl_xor(logits[m], 16, 32);
        if (sub_g == 0 && m < Mu && s < S && d < D) {
            const float lg = logits[m] + oth;
            const float sig = 1.0f / (1.0f + expf(-lg));
            const float* H = H_m + static_cast<size_t>(m) * S * D;
            s_mix_m[m][s * 16 + lane16] = sig * H[hd_off] * s_inv[m][s] * nrm;
        }
    }
    __syncthreads();
    if (s == 0 && sub_g == 0 && d < D) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < Mu) {
                float mix = 0.0f;
                for (int st = 0; st < S; ++st) {
                    mix += s_mix_m[m][st * 16 + lane16];
                }
                x_out_m[static_cast<size_t>(m) * D + d] = f16_round_f32(mix / static_cast<float>(S));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hc_up_mix_q8_packed_d16_m4_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_q8_packed_d16_m_core<4>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(128)
void hc_up_mix_q8_packed_d16_m6_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_q8_packed_d16_m_core<6>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(128)
void hc_up_mix_q8_packed_d16_m8_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_q8_packed_d16_m_core<8>(up_packed_u8, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

// WMMA_F16 HC down projection + ss_m for M = 1..8 (1 wave = 16 rows x 16 cols/iter, bit-exact M=1 vs M=8).
// Grid: `(div_ceil(num_rows, 16) * S + S, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ __launch_bounds__(32, 16)
void hc_down_inject_q8_wmma_m8_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int D,
    int S,
    int M
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row_blocks = (num_rows + 15) >> 4;
    const int total_row_blocks = row_blocks * S;
    const int total_dots = num_rows * S;
    const int W = S * D;
    const int blk = static_cast<int>(blockIdx.x);

    if (blk >= total_row_blocks) {
        const int s = blk - total_row_blocks;
        if (s < S) {
            for (int m = 0; m < M; ++m) {
                const float* hs = H_m + static_cast<size_t>(m) * W + static_cast<size_t>(s) * D;
                float sq = 0.0f;
                for (int c = lane * 4; c + 3 < D; c += 128) {
                    const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                    sq = __builtin_fmaf(hv.x, hv.x, sq);
                    sq = __builtin_fmaf(hv.y, hv.y, sq);
                    sq = __builtin_fmaf(hv.z, hv.z, sq);
                    sq = __builtin_fmaf(hv.w, hv.w, sq);
                }
                const int tail = (D / 128) * 128;
                for (int c = tail + lane; c < D; c += 32) {
                    const float hv = hs[c];
                    sq = __builtin_fmaf(hv, hv, sq);
                }
                sq = wave_sum_f32(sq);
                if (lane == 0) ss_m[static_cast<size_t>(m) * S + s] = sq;
            }
        }
        return;
    }

    const int s = blk / row_blocks;
    const int r_row = (blk - s * row_blocks) * 16 + r16;
    const bool row_ok = (r_row < num_rows);
    const uint8_t* row_u8 = row_ok
        ? (fn_u8 + static_cast<size_t>(r_row) * W + static_cast<size_t>(s) * D)
        : nullptr;
    const uint16_t* row_sc = row_ok
        ? (fn_sc + static_cast<size_t>(r_row) * (W >> 6) + static_cast<size_t>(s) * (D >> 6))
        : nullptr;
    const size_t sd = static_cast<size_t>(s) * D;
    const bool tok_ok = (r16 < M);
    const float* hs_row = tok_ok ? (H_m + static_cast<size_t>(r16) * W + sd) : nullptr;

    f32x8 acc = {};
    int c0 = 0;
    if (c0 + 31 < D) {
        uint16_t cur_sc = row_ok ? row_sc[c0 >> 6] : 0u;
        uint4 cur_w4 = row_ok ? load_nt_u32x4_q4(row_u8 + c0 + half * 16) : make_uint4(0u, 0u, 0u, 0u);
        for (; c0 + 31 < D; c0 += 32) {
            uint16_t nxt_sc = 0u;
            uint4 nxt_w4 = make_uint4(0u, 0u, 0u, 0u);
            if (row_ok && c0 + 63 < D) {
                nxt_sc = row_sc[(c0 + 32) >> 6];
                nxt_w4 = load_nt_u32x4_q4(row_u8 + c0 + 32 + half * 16);
            }

            uint32_t aw[8] = {};
            if (tok_ok) {
                const float* hp = hs_row + c0 + half * 16;
                const float4 x0 = *reinterpret_cast<const float4*>(hp);
                const float4 x1 = *reinterpret_cast<const float4*>(hp + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(hp + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(hp + 12);
                const f16x2 h01 = {static_cast<_Float16>(x0.x), static_cast<_Float16>(x0.y)};
                const f16x2 h23 = {static_cast<_Float16>(x0.z), static_cast<_Float16>(x0.w)};
                const f16x2 h45 = {static_cast<_Float16>(x1.x), static_cast<_Float16>(x1.y)};
                const f16x2 h67 = {static_cast<_Float16>(x1.z), static_cast<_Float16>(x1.w)};
                const f16x2 h89 = {static_cast<_Float16>(x2.x), static_cast<_Float16>(x2.y)};
                const f16x2 hAB = {static_cast<_Float16>(x2.z), static_cast<_Float16>(x2.w)};
                const f16x2 hCD = {static_cast<_Float16>(x3.x), static_cast<_Float16>(x3.y)};
                const f16x2 hEF = {static_cast<_Float16>(x3.z), static_cast<_Float16>(x3.w)};
                aw[0] = *reinterpret_cast<const uint32_t*>(&h01);
                aw[1] = *reinterpret_cast<const uint32_t*>(&h23);
                aw[2] = *reinterpret_cast<const uint32_t*>(&h45);
                aw[3] = *reinterpret_cast<const uint32_t*>(&h67);
                aw[4] = *reinterpret_cast<const uint32_t*>(&h89);
                aw[5] = *reinterpret_cast<const uint32_t*>(&hAB);
                aw[6] = *reinterpret_cast<const uint32_t*>(&hCD);
                aw[7] = *reinterpret_cast<const uint32_t*>(&hEF);
            }

            uint32_t bw[8];
            {
                f16x2 wa, wb;
                hc8_dequant4_h2(cur_w4.x, cur_sc, wa, wb);
                bw[0] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[1] = *reinterpret_cast<const uint32_t*>(&wb);
                hc8_dequant4_h2(cur_w4.y, cur_sc, wa, wb);
                bw[2] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[3] = *reinterpret_cast<const uint32_t*>(&wb);
                hc8_dequant4_h2(cur_w4.z, cur_sc, wa, wb);
                bw[4] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[5] = *reinterpret_cast<const uint32_t*>(&wb);
                hc8_dequant4_h2(cur_w4.w, cur_sc, wa, wb);
                bw[6] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[7] = *reinterpret_cast<const uint32_t*>(&wb);
            }

            f16x16 av0, av1, bv0, bv1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t pa = static_cast<uint32_t>(__shfl_xor(aw[i], 16, 32));
                const uint32_t pb = static_cast<uint32_t>(__shfl_xor(bw[i], 16, 32));
                const uint32_t w_a0 = (half == 0) ? aw[i] : pa;
                const uint32_t w_a1 = (half == 0) ? pa : aw[i];
                const uint32_t w_b0 = (half == 0) ? bw[i] : pb;
                const uint32_t w_b1 = (half == 0) ? pb : bw[i];
                const f16x2 fa0 = *reinterpret_cast<const f16x2*>(&w_a0);
                const f16x2 fa1 = *reinterpret_cast<const f16x2*>(&w_a1);
                const f16x2 fb0 = *reinterpret_cast<const f16x2*>(&w_b0);
                const f16x2 fb1 = *reinterpret_cast<const f16x2*>(&w_b1);
                av0[2 * i + 0] = fa0[0]; av0[2 * i + 1] = fa0[1];
                av1[2 * i + 0] = fa1[0]; av1[2 * i + 1] = fa1[1];
                bv0[2 * i + 0] = fb0[0]; bv0[2 * i + 1] = fb0[1];
                bv1[2 * i + 0] = fb1[0]; bv1[2 * i + 1] = fb1[1];
            }
#if defined(__AMDGCN__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av0, bv0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av1, bv1, acc);
#endif
            cur_sc = nxt_sc;
            cur_w4 = nxt_w4;
        }
    }

    if (row_ok) {
        for (; c0 < D; ++c0) {
            const uint16_t sc_u16 = row_sc[c0 >> 6];
            const float sc = f16_bits_to_f32(sc_u16);
            const _Float16 w = static_cast<_Float16>(static_cast<float>(static_cast<int>(row_u8[c0]) - 128) * sc);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = 2 * e + half;
                if (m < M) {
                    const _Float16 x = static_cast<_Float16>(H_m[static_cast<size_t>(m) * W + sd + c0]);
                    acc[e] = __builtin_fmaf(static_cast<float>(w), static_cast<float>(x), acc[e]);
                }
            }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = 2 * e + half;
            if (m < M) {
                dots_m[static_cast<size_t>(m) * total_dots + static_cast<size_t>(r_row) * S + s] = acc[e];
            }
        }
    }
}

// WMMA_F16 HC up mix for M = 1..8 (16 output cols per WG, S waves/WG, bit-exact M=1 vs M=8).
// Grid: `(D / 16, 1, 1)`, Block: `(S * 32, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 4)
void hc_up_mix_q8_packed_wmma_m8_f32(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    __shared__ float s_inv[8][8];
    __shared__ __half s_t_h[8][384];
    __shared__ float s_mix[8][4][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int s = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int db16 = static_cast<int>(blockIdx.x);
    const int db = db16 >> 1;
    const int d_half = db16 & 1;
    const int col_in_db = d_half * 16 + r16;
    const int d = db16 * 16 + r16;
    const int Mu = __builtin_amdgcn_readfirstlane(M);
    const size_t dots_stride = static_cast<size_t>(L + (has_inject ? S : 0)) * S;

    for (int idx = tid; idx < Mu * S; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / S;
        const int st = idx - m * S;
        s_inv[m][st] = rsqrtf(ss_m[static_cast<size_t>(m) * S + st] / static_cast<float>(D) + eps);
    }
    __syncthreads();

    for (int idx = tid; idx < Mu * L; idx += static_cast<int>(blockDim.x)) {
        const int m = idx / L;
        const int l = idx - m * L;
        const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[m][st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        s_t_h[m][l] = __float2half_rn(xs / (1.0f + expf(-xs)));
    }
    if (blockIdx.x == 0 && has_inject) {
        for (int idx = tid; idx < Mu * S; idx += static_cast<int>(blockDim.x)) {
            const int m = idx / S;
            const int st = idx - m * S;
            const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
            float a = 0.0f;
            for (int st2 = 0; st2 < S; ++st2) {
                a = __builtin_fmaf(s_inv[m][st2], dots[static_cast<size_t>(L + st) * S + st2], a);
            }
            inject_out_m[static_cast<size_t>(m) * S + st] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
        }
    }
    __syncthreads();

    f32x8 acc = {};
    const int G = __builtin_amdgcn_readfirstlane(L >> 5);
    const int d_blocks = D >> 5;
    if (s < S && d < D && G > 0) {
        uint16_t cur_sc = up_sc[(static_cast<size_t>(s) * G) * D + d];
        size_t q_base = ((((static_cast<size_t>(s) * G) * d_blocks + db) * 2) * 32 + col_in_db) * 16 + static_cast<size_t>(half) * 512;
        uint4 cur_w = load_nt_u32x4_q4(up_packed_u8 + q_base);

        for (int g = 0; g < G; ++g) {
            uint16_t nxt_sc = 0u;
            uint4 nxt_w = make_uint4(0u, 0u, 0u, 0u);
            if (g + 1 < G) {
                nxt_sc = up_sc[(static_cast<size_t>(s) * G + (g + 1)) * D + d];
                const size_t nq = ((((static_cast<size_t>(s) * G + (g + 1)) * d_blocks + db) * 2) * 32 + col_in_db) * 16 + static_cast<size_t>(half) * 512;
                nxt_w = load_nt_u32x4_q4(up_packed_u8 + nq);
            }

            uint32_t bw[8];
            {
                f16x2 wa, wb;
                hc8_dequant4_h2(cur_w.x, cur_sc, wa, wb);
                bw[0] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[1] = *reinterpret_cast<const uint32_t*>(&wb);
                hc8_dequant4_h2(cur_w.y, cur_sc, wa, wb);
                bw[2] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[3] = *reinterpret_cast<const uint32_t*>(&wb);
                hc8_dequant4_h2(cur_w.z, cur_sc, wa, wb);
                bw[4] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[5] = *reinterpret_cast<const uint32_t*>(&wb);
                hc8_dequant4_h2(cur_w.w, cur_sc, wa, wb);
                bw[6] = *reinterpret_cast<const uint32_t*>(&wa);
                bw[7] = *reinterpret_cast<const uint32_t*>(&wb);
            }

            f16x16 bv0, bv1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t pb = static_cast<uint32_t>(__shfl_xor(bw[i], 16, 32));
                const uint32_t w_b0 = (half == 0) ? bw[i] : pb;
                const uint32_t w_b1 = (half == 0) ? pb : bw[i];
                const f16x2 fb0 = *reinterpret_cast<const f16x2*>(&w_b0);
                const f16x2 fb1 = *reinterpret_cast<const f16x2*>(&w_b1);
                bv0[2 * i + 0] = fb0[0]; bv0[2 * i + 1] = fb0[1];
                bv1[2 * i + 0] = fb1[0]; bv1[2 * i + 1] = fb1[1];
            }

            f16x16 av0 = {}, av1 = {};
            if (r16 < Mu) {
                const uint4 a0 = *reinterpret_cast<const uint4*>(&s_t_h[r16][g * 32]);
                const uint4 a1 = *reinterpret_cast<const uint4*>(&s_t_h[r16][g * 32 + 8]);
                const uint4 a2 = *reinterpret_cast<const uint4*>(&s_t_h[r16][g * 32 + 16]);
                const uint4 a3 = *reinterpret_cast<const uint4*>(&s_t_h[r16][g * 32 + 24]);
                const uint32_t wa0[4] = {a0.x, a0.y, a0.z, a0.w};
                const uint32_t wa1[4] = {a1.x, a1.y, a1.z, a1.w};
                const uint32_t wa2[4] = {a2.x, a2.y, a2.z, a2.w};
                const uint32_t wa3[4] = {a3.x, a3.y, a3.z, a3.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const f16x2 p0 = *reinterpret_cast<const f16x2*>(&wa0[i]);
                    const f16x2 p1 = *reinterpret_cast<const f16x2*>(&wa1[i]);
                    const f16x2 p2 = *reinterpret_cast<const f16x2*>(&wa2[i]);
                    const f16x2 p3 = *reinterpret_cast<const f16x2*>(&wa3[i]);
                    av0[2 * i + 0] = p0[0]; av0[2 * i + 1] = p0[1];
                    av0[8 + 2 * i + 0] = p1[0]; av0[8 + 2 * i + 1] = p1[1];
                    av1[2 * i + 0] = p2[0]; av1[2 * i + 1] = p2[1];
                    av1[8 + 2 * i + 0] = p3[0]; av1[8 + 2 * i + 1] = p3[1];
                }
            }
#if defined(__AMDGCN__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av0, bv0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av1, bv1, acc);
#endif
            cur_sc = nxt_sc;
            cur_w = nxt_w;
        }
    }

    const size_t hd_off = static_cast<size_t>(s) * D + d;
    const float nrm = (s < S && d < D) ? (1.0f + f16_bits_to_f32(norm_f16[hd_off])) : 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int m = 2 * e + half;
        if (m < Mu && s < S && d < D) {
            const float sig = 1.0f / (1.0f + expf(-acc[e]));
            const float* H = H_m + static_cast<size_t>(m) * S * D;
            s_mix[m][s][r16] = sig * H[hd_off] * s_inv[m][s] * nrm;
        }
    }
    __syncthreads();

    if (s == 0 && d < D) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int m = 2 * e + half;
            if (m < Mu) {
                float mix = 0.0f;
                for (int st = 0; st < S; ++st) {
                    mix += s_mix[m][st][r16];
                }
                x_out_m[static_cast<size_t>(m) * D + d] = f16_round_f32(mix / static_cast<float>(S));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q4_packed_m_f32(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<16, true>(up_packed_u4, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q4_packed_m4_f32(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<4, true>(up_packed_u4, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q4_packed_m6_f32(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<6, true>(up_packed_u4, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_q4_packed_m8_f32(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_up_mix_packed_m_core<8, true>(up_packed_u4, up_sc, norm_f16, dots_m, ss_m, H_m, x_out_m, inject_out_m, D, L, S, has_inject, eps, M);
}

// Batched split-K F16 GEMM (`M <= 16`) reading F16 matrix ONCE per 4-token chunk.
// Writes `part_out[m * gridDim.y * rows + split_idx * rows + row]`.
template <int MT>
__device__ __forceinline__ void gemv_f16_m_part_core(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m,
    int rows,
    int cols,
    int M
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave_id) * 2;
    if (row0 >= rows) return;
    const bool has_r1 = (row0 + 1) < rows;

    const int split_idx = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int c_blk_start = ((cols >> 3) * split_idx) / split_k * 8;
    const int c_blk_end = ((cols >> 3) * (split_idx + 1)) / split_k * 8;

    const uint16_t* w0 = w + static_cast<size_t>(row0) * cols;
    const uint16_t* w1 = has_r1 ? (w0 + cols) : w0;
    const size_t part_m_stride = static_cast<size_t>(split_k) * rows;

    for (int m_base = 0; m_base < M; m_base += MT) {
        float acc0[MT];
        float acc1[MT];
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        for (int c = c_blk_start + lane * 8; c + 7 < c_blk_end; c += 256) {
            const uint4 wv0 = load_nt_u32x4_q4(w0 + c);
            const uint4 wv1 = has_r1 ? load_nt_u32x4_q4(w1 + c) : make_uint4(0, 0, 0, 0);
            const float a00 = f16_bits_to_f32(wv0.x & 0xFFFFu), a01 = f16_bits_to_f32(wv0.x >> 16);
            const float a02 = f16_bits_to_f32(wv0.y & 0xFFFFu), a03 = f16_bits_to_f32(wv0.y >> 16);
            const float a04 = f16_bits_to_f32(wv0.z & 0xFFFFu), a05 = f16_bits_to_f32(wv0.z >> 16);
            const float a06 = f16_bits_to_f32(wv0.w & 0xFFFFu), a07 = f16_bits_to_f32(wv0.w >> 16);
            const float b00 = f16_bits_to_f32(wv1.x & 0xFFFFu), b01 = f16_bits_to_f32(wv1.x >> 16);
            const float b02 = f16_bits_to_f32(wv1.y & 0xFFFFu), b03 = f16_bits_to_f32(wv1.y >> 16);
            const float b04 = f16_bits_to_f32(wv1.z & 0xFFFFu), b05 = f16_bits_to_f32(wv1.z >> 16);
            const float b06 = f16_bits_to_f32(wv1.w & 0xFFFFu), b07 = f16_bits_to_f32(wv1.w >> 16);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m_base + r < M) {
                    const float* x = x_m + static_cast<size_t>(m_base + r) * cols + c;
                    const float4 x0 = *reinterpret_cast<const float4*>(x);
                    const float4 x1 = *reinterpret_cast<const float4*>(x + 4);
                    acc0[r] = __builtin_fmaf(a00, x0.x, acc0[r]);
                    acc0[r] = __builtin_fmaf(a01, x0.y, acc0[r]);
                    acc0[r] = __builtin_fmaf(a02, x0.z, acc0[r]);
                    acc0[r] = __builtin_fmaf(a03, x0.w, acc0[r]);
                    acc0[r] = __builtin_fmaf(a04, x1.x, acc0[r]);
                    acc0[r] = __builtin_fmaf(a05, x1.y, acc0[r]);
                    acc0[r] = __builtin_fmaf(a06, x1.z, acc0[r]);
                    acc0[r] = __builtin_fmaf(a07, x1.w, acc0[r]);
                    if (has_r1) {
                        acc1[r] = __builtin_fmaf(b00, x0.x, acc1[r]);
                        acc1[r] = __builtin_fmaf(b01, x0.y, acc1[r]);
                        acc1[r] = __builtin_fmaf(b02, x0.z, acc1[r]);
                        acc1[r] = __builtin_fmaf(b03, x0.w, acc1[r]);
                        acc1[r] = __builtin_fmaf(b04, x1.x, acc1[r]);
                        acc1[r] = __builtin_fmaf(b05, x1.y, acc1[r]);
                        acc1[r] = __builtin_fmaf(b06, x1.z, acc1[r]);
                        acc1[r] = __builtin_fmaf(b07, x1.w, acc1[r]);
                    }
                }
            }
        }
        const int tail_start = c_blk_end;
        if (split_idx + 1 == split_k && tail_start < cols) {
            for (int col = tail_start + lane; col < cols; col += 32) {
                const float va = f16_bits_to_f32(w0[col]);
                const float vb = has_r1 ? f16_bits_to_f32(w1[col]) : 0.0f;
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (m_base + r < M) {
                        const float xv = x_m[static_cast<size_t>(m_base + r) * cols + col];
                        acc0[r] = __builtin_fmaf(va, xv, acc0[r]);
                        if (has_r1) acc1[r] = __builtin_fmaf(vb, xv, acc1[r]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m_base + r < M) {
                const float v0 = wave_sum_f32(acc0[r]);
                const float v1 = has_r1 ? wave_sum_f32(acc1[r]) : 0.0f;
                if (lane == 0) {
                    const size_t base = static_cast<size_t>(m_base + r) * part_m_stride + static_cast<size_t>(split_idx) * rows + row0;
                    part_out_m[base] = v0;
                    if (has_r1) part_out_m[base + 1] = v1;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_f16_m_part_f32(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m,
    int rows,
    int cols,
    int M
) {
    gemv_f16_m_part_core<4>(w, x_m, part_out_m, rows, cols, M);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_f16_m8_part_f32(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m,
    int rows,
    int cols,
    int M
) {
    gemv_f16_m_part_core<8>(w, x_m, part_out_m, rows, cols, M);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_f16_m_part_bank_f32(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m_base,
    int rows,
    int cols,
    int M,
    const int* __restrict__ step_meta,
    int bank_stride_elems
) {
    const int b = step_meta ? (step_meta[3] & 1) : 0;
    gemv_f16_m_part_core<4>(w, x_m, part_out_m_base + static_cast<size_t>(b) * bank_stride_elems, rows, cols, M);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_f16_m8_part_bank_f32(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m_base,
    int rows,
    int cols,
    int M,
    const int* __restrict__ step_meta,
    int bank_stride_elems
) {
    const int b = step_meta ? (step_meta[3] & 1) : 0;
    gemv_f16_m_part_core<8>(w, x_m, part_out_m_base + static_cast<size_t>(b) * bank_stride_elems, rows, cols, M);
}

// Batched Top-K + optional adaptive threshold router over `M` tokens. Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
template <bool LogitsF16>
__device__ __forceinline__ void moe_route_topk_m_core(
    const void* __restrict__ router_partials_m, // [M, rsk, num_experts + 1]
    int* __restrict__ expert_ids_m,              // [M, top_k]
    float* __restrict__ expert_weights_m,        // [M, top_k]
    float* __restrict__ shared_weight_m,         // [M]
    int* __restrict__ active_k_m,                // [M]
    int num_experts,
    int top_k,
    int k_min,
    int router_split_k,
    float tau,
    int logit_stride
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int stride = (logit_stride > 0) ? logit_stride : (num_experts + 1);
    const size_t row_off = static_cast<size_t>(m) * router_split_k * stride;

    __shared__ float s_logits[1024];
    __shared__ float s_max[8];
    __shared__ int s_idx[8];
    __shared__ float s_exp[32];
    __shared__ int s_sel[32];

    for (int e = tid; e < num_experts; e += 256) {
        float sum = 0.0f;
        for (int sp = 0; sp < router_split_k; ++sp) {
            const size_t idx = row_off + static_cast<size_t>(sp) * stride + e;
            if constexpr (LogitsF16) {
                sum += __half2float(reinterpret_cast<const __half*>(router_partials_m)[idx]);
            } else {
                sum += reinterpret_cast<const float*>(router_partials_m)[idx];
            }
        }
        s_logits[e] = sum;
    }
    if (tid == 0) {
        float ssum = 0.0f;
        for (int sp = 0; sp < router_split_k; ++sp) {
            const size_t idx = row_off + static_cast<size_t>(sp) * stride + num_experts;
            if constexpr (LogitsF16) {
                ssum += __half2float(reinterpret_cast<const __half*>(router_partials_m)[idx]);
            } else {
                ssum += reinterpret_cast<const float*>(router_partials_m)[idx];
            }
        }
        shared_weight_m[m] = 1.0f / (1.0f + expf(-ssum));
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_i = num_experts;
        for (int e = tid; e < num_experts; e += 256) {
            const float p = s_logits[e];
            if (p > best_v || (p == best_v && e < best_i)) {
                best_v = p;
                best_i = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_max[wave] = best_v;
            s_idx[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e38f;
            int gi = num_experts;
            for (int w = 0; w < 8; ++w) {
                if (s_max[w] > gv || (s_max[w] == gv && s_idx[w] < gi)) {
                    gv = s_max[w];
                    gi = s_idx[w];
                }
            }
            s_exp[k] = gv;
            s_sel[k] = gi;
            if (gi < num_experts) s_logits[gi] = -1e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float max_v = s_exp[0];
        float full_denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float wk = expf(s_exp[k] - max_v);
            s_logits[k] = wk;
            full_denom += wk;
        }
        if (tau > 0.0f && k_min < top_k) {
            int keep = 0;
            float kept_denom = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float wk = s_logits[k];
                const float w = wk / full_denom;
                if (k < k_min || w >= tau) {
                    keep = k + 1;
                    kept_denom += wk;
                } else {
                    break;
                }
            }
            if (keep < 1) keep = 1;
            active_k_m[m] = keep;
            for (int k = 0; k < top_k; ++k) {
                expert_ids_m[m * top_k + k] = s_sel[k];
                expert_weights_m[m * top_k + k] = (k < keep) ? (s_logits[k] / kept_denom) : 0.0f;
            }
        } else {
            const float inv_denom = (full_denom > 0.0f) ? (1.0f / full_denom) : 0.0f;
            active_k_m[m] = top_k;
            for (int k = 0; k < top_k; ++k) {
                expert_ids_m[m * top_k + k] = s_sel[k];
                expert_weights_m[m * top_k + k] = s_logits[k] * inv_denom;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void moe_route_topk_m_f32(
    const float* __restrict__ router_partials_m,
    int* __restrict__ expert_ids_m,
    float* __restrict__ expert_weights_m,
    float* __restrict__ shared_weight_m,
    int* __restrict__ active_k_m,
    int num_experts,
    int top_k,
    int k_min,
    int router_split_k,
    float tau
) {
    moe_route_topk_m_core<false>(
        router_partials_m, expert_ids_m, expert_weights_m, shared_weight_m, active_k_m,
        num_experts, top_k, k_min, router_split_k, tau, 0
    );
}

extern "C" __global__ __launch_bounds__(256)
void moe_route_topk_m_f16_k(
    const __half* __restrict__ router_logits_f16,
    int* __restrict__ expert_ids_m,
    float* __restrict__ expert_weights_m,
    float* __restrict__ shared_weight_m,
    int* __restrict__ active_k_m,
    int num_experts,
    int top_k,
    int k_min,
    int router_split_k,
    float tau,
    int logit_stride
) {
    moe_route_topk_m_core<true>(
        router_logits_f16, expert_ids_m, expert_weights_m, shared_weight_m, active_k_m,
        num_experts, top_k, k_min, router_split_k, tau, logit_stride
    );
}

// Zero-LDS zero-barrier Wave32 router for num_experts == 512, rsk == 1, top_k <= 16 (8 tokens/block).
// Grid: `(B.div_ceil(8), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_route_topk512_w32_f16_k(
    const __half* __restrict__ router_logits_f16,
    int* __restrict__ expert_ids_m,
    float* __restrict__ expert_weights_m,
    float* __restrict__ shared_weight_m,
    int* __restrict__ active_k_m,
    int B,
    int top_k,
    int k_min,
    int logit_stride,
    float tau
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.x) * 8 + wave;
    if (m >= B) return;

    const int stride = (logit_stride > 0) ? logit_stride : 513;
    const __half* row = router_logits_f16 + static_cast<size_t>(m) * stride;

    float vals[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __half2float(row[lane + i * 32]);
    }
    if (lane == 0) {
        const float s_val = __half2float(row[512]);
        shared_weight_m[m] = 1.0f / (1.0f + __expf(-s_val));
    }

    float sel_v[16];
    int sel_i[16];
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_i = 512;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + i * 32;
            const float p = vals[i];
            if (p > best_v || (p == best_v && e < best_i)) {
                best_v = p;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        sel_v[k] = best_v;
        sel_i[k] = best_i;
        if (best_i < 512 && (best_i & 31) == lane) {
            vals[best_i >> 5] = -1e38f;
        }
    }

    if (lane == 0) {
        const float max_v = sel_v[0];
        float exp_w[16];
        float full_denom = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const float wk = expf(sel_v[k] - max_v);
            exp_w[k] = wk;
            full_denom += wk;
        }
        if (tau > 0.0f && k_min < top_k) {
            int keep = 0;
            float kept_denom = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float wk = exp_w[k];
                const float w = wk / full_denom;
                if (k < k_min || w >= tau) {
                    keep = k + 1;
                    kept_denom += wk;
                } else {
                    break;
                }
            }
            if (keep < 1) keep = 1;
            active_k_m[m] = keep;
            for (int k = 0; k < top_k; ++k) {
                expert_ids_m[m * top_k + k] = sel_i[k];
                expert_weights_m[m * top_k + k] = (k < keep) ? (exp_w[k] / kept_denom) : 0.0f;
            }
        } else {
            const float inv_denom = (full_denom > 0.0f) ? (1.0f / full_denom) : 0.0f;
            active_k_m[m] = top_k;
            for (int k = 0; k < top_k; ++k) {
                expert_ids_m[m * top_k + k] = sel_i[k];
                expert_weights_m[m * top_k + k] = exp_w[k] * inv_denom;
            }
        }
    }
}

// Non-mutating GDN conv+SiLU over M steps in registers (leaves `conv_hist_active` untouched!).
// Grid: `(C.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
__device__ __forceinline__ void gdn_conv_silu_m_core(
    const float* __restrict__ raw_qkv_m,
    float* __restrict__ qkv_conv_m,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    int C,
    int pos0,
    int M,
    int branch_b_start = 0
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (c >= C) return;

    const int s0 = pos0 % 3;
    const int s1 = (pos0 + 1) % 3;
    const int s2 = (pos0 + 2) % 3;
    float h0 = conv_hist_active[static_cast<size_t>(s0) * C + c];
    float h1 = conv_hist_active[static_cast<size_t>(s1) * C + c];
    float h2 = conv_hist_active[static_cast<size_t>(s2) * C + c];
    float h0_0 = 0.0f, h1_0 = 0.0f, h2_0 = 0.0f;

    const uint16_t* cw = conv_w_bf16 + static_cast<size_t>(c) * 4;
    const float w0 = bf16_to_f32(cw[0]);
    const float w1 = bf16_to_f32(cw[1]);
    const float w2 = bf16_to_f32(cw[2]);
    const float w3 = bf16_to_f32(cw[3]);

    for (int m = 0; m < M; ++m) {
        if (branch_b_start > 0 && m == branch_b_start) {
            h0 = h0_0;
            h1 = h1_0;
            h2 = h2_0;
        }
        const size_t off = static_cast<size_t>(m) * C + c;
        const float h3 = raw_qkv_m[off];
        float sum = w0 * h0;
        sum = __builtin_fmaf(w1, h1, sum);
        sum = __builtin_fmaf(w2, h2, sum);
        sum = __builtin_fmaf(w3, h3, sum);
        qkv_conv_m[off] = sum / (1.0f + expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = h3;
        if (branch_b_start > 0 && m == 0) {
            h0_0 = h0;
            h1_0 = h1;
            h2_0 = h2;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_silu_m_f32(
    const float* __restrict__ raw_qkv_m,
    float* __restrict__ qkv_conv_m,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    int C,
    int pos0,
    int M
) {
    gdn_conv_silu_m_core(raw_qkv_m, qkv_conv_m, conv_hist_active, conv_w_bf16, C, pos0, M, 0);
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_silu_m_meta_f32(
    const float* __restrict__ raw_qkv_m,
    float* __restrict__ qkv_conv_m,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    int C,
    const int* __restrict__ step_meta,
    int M
) {
    gdn_conv_silu_m_core(raw_qkv_m, qkv_conv_m, conv_hist_active, conv_w_bf16, C, step_meta[0], M, 0);
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_silu_m_meta_bank_f32(
    const float* __restrict__ raw_qkv_m,
    float* __restrict__ qkv_conv_m_base,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    int C,
    const int* __restrict__ step_meta,
    int bank_stride_elems,
    int M
) {
    const int b = step_meta[3] & 1;
    gdn_conv_silu_m_core(
        raw_qkv_m,
        qkv_conv_m_base + static_cast<size_t>(b) * bank_stride_elems,
        conv_hist_active,
        conv_w_bf16,
        C,
        step_meta[0],
        M,
        step_meta[4]
    );
}

__device__ __forceinline__ void gdn_conv_commit_core(
    float* __restrict__ conv_hist_active,
    const float* __restrict__ raw_qkv_m,
    int C,
    int pos0,
    int n_acc,
    int branch_start
) {
    const int c = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (c >= C) return;
    const int start = (n_acc > 3) ? (n_acc - 3) : 0;
    for (int k = start; k < n_acc; ++k) {
        const int slot = (pos0 + k) % 3;
        const int src_m = (k == 0 || branch_start == 0) ? k : (branch_start + k - 1);
        conv_hist_active[static_cast<size_t>(slot) * C + c] = raw_qkv_m[static_cast<size_t>(src_m) * C + c];
    }
}

struct GdnConvCommitDesc {
    uint64_t conv_hist_active;
    uint64_t raw_qkv_m;
    int32_t c_dim;
    int32_t pad;
};

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_commit_all_f32(
    const GdnConvCommitDesc* __restrict__ descs,
    int n_layers,
    int pos0,
    int n_acc,
    int branch_start
) {
    const int l = static_cast<int>(blockIdx.y);
    if (l >= n_layers) return;
    const GdnConvCommitDesc d = descs[l];
    const int C = d.c_dim;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C) return;
    float* __restrict__ conv_hist_active = reinterpret_cast<float*>(d.conv_hist_active);
    const float* __restrict__ raw_qkv_m = reinterpret_cast<const float*>(d.raw_qkv_m);
    const int start = (n_acc > 3) ? (n_acc - 3) : 0;
    for (int k = start; k < n_acc; ++k) {
        const int slot = (pos0 + k) % 3;
        const int src_m = (k == 0 || branch_start == 0) ? k : (branch_start + k - 1);
        conv_hist_active[static_cast<size_t>(slot) * C + c] = raw_qkv_m[static_cast<size_t>(src_m) * C + c];
    }
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_commit_k_f32(
    float* __restrict__ conv_hist_active,
    const float* __restrict__ raw_qkv_m,
    int C,
    int pos0,
    int n_acc
) {
    gdn_conv_commit_core(conv_hist_active, raw_qkv_m, C, pos0, n_acc, 0);
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_commit_branch_f32(
    float* __restrict__ conv_hist_active,
    const float* __restrict__ raw_qkv_m,
    int C,
    int pos0,
    int n_acc,
    int branch_start
) {
    gdn_conv_commit_core(conv_hist_active, raw_qkv_m, C, pos0, n_acc, branch_start);
}

extern "C" __global__ __launch_bounds__(256)
void gdn_conv_commit_meta_f32(
    float* __restrict__ conv_hist_active,
    const float* __restrict__ raw_qkv_m,
    int C,
    const int* __restrict__ step_meta,
    int meta_pos_idx
) {
    gdn_conv_commit_core(conv_hist_active, raw_qkv_m, C, step_meta[meta_pos_idx], 1, 0);
}

template <int StateFmt, bool Nontemporal>
__device__ __forceinline__ void gdn_load_state_regs_mode(
    const void* __restrict__ state_ptr,
    float4 (&s_reg)[8],
    int h,
    int r0,
    int v_off
) {
    if constexpr (StateFmt == 2) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_ptr)
            + (static_cast<size_t>(h) * 16 + (r0 >> 3)) * 128 + v_off;
        float cols[4][8];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 raw = Nontemporal ? load_nt_u32x4(oct_in + c) : oct_in[c];
            unpack_bf16x8(raw, cols[c]);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = make_float4(cols[0][r], cols[1][r], cols[2][r], cols[3][r]);
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const size_t s_off = (static_cast<size_t>(h) * 128 + (r0 + r)) * 128 + v_off;
            if constexpr (StateFmt == 1) {
                const u32x2* p = reinterpret_cast<const u32x2*>(reinterpret_cast<const __half*>(state_ptr) + s_off);
                const u32x2 raw = Nontemporal ? __builtin_nontemporal_load(p) : *p;
                s_reg[r] = make_float4(
                    f16_bits_to_f32(raw.x & 0xFFFFu), f16_bits_to_f32(raw.x >> 16),
                    f16_bits_to_f32(raw.y & 0xFFFFu), f16_bits_to_f32(raw.y >> 16)
                );
            } else {
                const float* p = reinterpret_cast<const float*>(state_ptr) + s_off;
                s_reg[r] = Nontemporal ? load_nt_f32x4(p) : *reinterpret_cast<const float4*>(p);
            }
        }
    }
}

template <int StateFmt, bool Nontemporal>
__device__ __forceinline__ void gdn_store_state_regs_mode(
    void* __restrict__ state_ptr,
    const float4 (&s_reg)[8],
    int h,
    int r0,
    int v_off
) {
    if constexpr (StateFmt == 2) {
        float cols[4][8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            cols[0][r] = s_reg[r].x;
            cols[1][r] = s_reg[r].y;
            cols[2][r] = s_reg[r].z;
            cols[3][r] = s_reg[r].w;
        }
        uint4* oct_out = reinterpret_cast<uint4*>(state_ptr)
            + (static_cast<size_t>(h) * 16 + (r0 >> 3)) * 128 + v_off;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint4 packed = pack_bf16x8(cols[c]);
            if constexpr (Nontemporal) {
                store_nt_u32x4(oct_out + c, packed);
            } else {
                oct_out[c] = packed;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const size_t s_off = (static_cast<size_t>(h) * 128 + (r0 + r)) * 128 + v_off;
            if constexpr (StateFmt == 1) {
                const __half2 h01 = __halves2half2(__float2half_rn(s_reg[r].x), __float2half_rn(s_reg[r].y));
                const __half2 h23 = __halves2half2(__float2half_rn(s_reg[r].z), __float2half_rn(s_reg[r].w));
                const u32x2 packed = {*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)};
                u32x2* p = reinterpret_cast<u32x2*>(reinterpret_cast<__half*>(state_ptr) + s_off);
                if constexpr (Nontemporal) {
                    __builtin_nontemporal_store(packed, p);
                } else {
                    *p = packed;
                }
            } else {
                float* p = reinterpret_cast<float*>(state_ptr) + s_off;
                if constexpr (Nontemporal) {
                    store_nt_f32x4(p, s_reg[r]);
                } else {
                    *reinterpret_cast<float4*>(p) = s_reg[r];
                }
            }
        }
    }
}

template <int StateFmt>
__device__ __forceinline__ void gdn_load_state_regs(
    const void* __restrict__ state_ptr,
    float4 (&s_reg)[8],
    int h,
    int r0,
    int v_off
) {
    gdn_load_state_regs_mode<StateFmt, true>(state_ptr, s_reg, h, r0, v_off);
}

template <int StateFmt>
__device__ __forceinline__ void gdn_store_state_regs(
    void* __restrict__ state_ptr,
    const float4 (&s_reg)[8],
    int h,
    int r0,
    int v_off
) {
    gdn_store_state_regs_mode<StateFmt, true>(state_ptr, s_reg, h, r0, v_off);
}

__device__ __forceinline__ float bf16_round_f32_fast(float v) {
    uint32_t u = __float_as_uint(v);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(u);
}

// Single-read/single-write speculative GDN recurrence across M tokens:
// Reads untouched `state_active` ONCE into registers, advances `M` tokens writing `out_m`, writes ONCE to `state_trial`.
// Grid: `(v_heads, 1, 1)`, Block: `(512, 1, 1)`.
template <bool ApplyGate, int StateFmt>
__device__ __forceinline__ void gdn_step_run_loop(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ z_m,
    const float* __restrict__ ab_part_m,
    float* __restrict__ out_m,
    float4 (&s_reg)[8],
    float* s_red,
    float* s_q,
    float* s_k,
    float* s_delta,
    float* s_buf,
    int h,
    int kh,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int M,
    float a_exp,
    float dt_b,
    float nw_tid,
    float eps,
    int branch_start = 0,
    void* state_fork = nullptr
) {
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_off = lane * 4;
    const int r0 = wave * 8;
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const int ab_stride = 2 * v_heads;
    const int z_stride = v_heads * 128;

    for (int k = 0; k < M; ++k) {
        if constexpr (ApplyGate) {
            if (branch_start > 0 && state_fork && k == branch_start) {
                gdn_load_state_regs_mode<StateFmt, false>(state_fork, s_reg, h, r0, v_off);
            }
        }
        const int m = (!ApplyGate && branch_start > 0 && k > 0) ? (branch_start + k - 1) : k;
        const float* qkv = qkv_conv_m + static_cast<size_t>(m) * qkv_stride;
        const float* q_raw = qkv + static_cast<size_t>(kh) * 128;
        const float* k_raw = qkv + qk_dim + static_cast<size_t>(kh) * 128;
        const float* v_raw = qkv + 2 * qk_dim + static_cast<size_t>(h) * 128;

        if constexpr (ApplyGate) {
            const float qv = (tid < 128) ? q_raw[tid] : 0.0f;
            const float kv = (tid < 128) ? k_raw[tid] : 0.0f;
            const float q_sq = block_sum_f32<512>(qv * qv, s_red);
            const float k_sq = block_sum_f32<512>(kv * kv, s_red);
            if (tid < 128) {
                s_q[tid] = qv * rsqrtf(q_sq + eps) * 0.088388347648f;
                s_k[tid] = kv * rsqrtf(k_sq + eps);
            }
        } else {
            const float kv = (tid < 128) ? k_raw[tid] : 0.0f;
            const float k_sq = block_sum_f32<512>(kv * kv, s_red);
            if (tid < 128) {
                s_k[tid] = kv * rsqrtf(k_sq + eps);
            }
        }
        __syncthreads();

        float a_val = 0.0f, b_val = 0.0f;
        const float* ab_m = ab_part_m + static_cast<size_t>(m) * ab_split_k * ab_stride;
        for (int sp = 0; sp < ab_split_k; ++sp) {
            a_val += ab_m[static_cast<size_t>(sp) * ab_stride + h];
            b_val += ab_m[static_cast<size_t>(sp) * ab_stride + v_heads + h];
        }
        const float ax = a_val + dt_b;
        const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
        const float decay = expf(-a_exp * sp_val);
        const float beta = 1.0f / (1.0f + expf(-b_val));

        float4 mem_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r].x *= decay;
            s_reg[r].y *= decay;
            s_reg[r].z *= decay;
            s_reg[r].w *= decay;
            const float kr = s_k[r0 + r];
            mem_part.x = __builtin_fmaf(s_reg[r].x, kr, mem_part.x);
            mem_part.y = __builtin_fmaf(s_reg[r].y, kr, mem_part.y);
            mem_part.z = __builtin_fmaf(s_reg[r].z, kr, mem_part.z);
            mem_part.w = __builtin_fmaf(s_reg[r].w, kr, mem_part.w);
        }
        *reinterpret_cast<float4*>(s_buf + wave * 128 + v_off) = mem_part;
        __syncthreads();

        if (tid < 128) {
            float mem = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) mem += s_buf[w * 128 + tid];
            s_delta[tid] = beta * (v_raw[tid] - mem);
        }
        __syncthreads();

        const float4 d4 = *reinterpret_cast<const float4*>(s_delta + v_off);
        float4 y_part = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float kr = s_k[r0 + r];
            s_reg[r].x = __builtin_fmaf(kr, d4.x, s_reg[r].x);
            s_reg[r].y = __builtin_fmaf(kr, d4.y, s_reg[r].y);
            s_reg[r].z = __builtin_fmaf(kr, d4.z, s_reg[r].z);
            s_reg[r].w = __builtin_fmaf(kr, d4.w, s_reg[r].w);
            if constexpr (ApplyGate) {
                const float qr = s_q[r0 + r];
                y_part.x = __builtin_fmaf(s_reg[r].x, qr, y_part.x);
                y_part.y = __builtin_fmaf(s_reg[r].y, qr, y_part.y);
                y_part.z = __builtin_fmaf(s_reg[r].z, qr, y_part.z);
                y_part.w = __builtin_fmaf(s_reg[r].w, qr, y_part.w);
            }
            if constexpr (StateFmt == 1) {
                const __half2 h01 = __halves2half2(__float2half_rn(s_reg[r].x), __float2half_rn(s_reg[r].y));
                const __half2 h23 = __halves2half2(__float2half_rn(s_reg[r].z), __float2half_rn(s_reg[r].w));
                uint32_t u01 = *reinterpret_cast<const uint32_t*>(&h01);
                uint32_t u23 = *reinterpret_cast<const uint32_t*>(&h23);
#if defined(__AMDGCN__)
                __asm__ volatile("" : "+v"(u01), "+v"(u23));
#endif
                s_reg[r].x = f16_bits_to_f32(u01 & 0xFFFFu);
                s_reg[r].y = f16_bits_to_f32(u01 >> 16);
                s_reg[r].z = f16_bits_to_f32(u23 & 0xFFFFu);
                s_reg[r].w = f16_bits_to_f32(u23 >> 16);
            } else if constexpr (StateFmt == 2) {
                s_reg[r].x = bf16_round_f32_fast(s_reg[r].x);
                s_reg[r].y = bf16_round_f32_fast(s_reg[r].y);
                s_reg[r].z = bf16_round_f32_fast(s_reg[r].z);
                s_reg[r].w = bf16_round_f32_fast(s_reg[r].w);
            }
        }
        if constexpr (ApplyGate) {
            if (branch_start > 0 && state_fork && k == 0) {
                gdn_store_state_regs_mode<StateFmt, false>(state_fork, s_reg, h, r0, v_off);
            }
            *reinterpret_cast<float4*>(s_buf + wave * 128 + v_off) = y_part;
            __syncthreads();

            float y_col = 0.0f;
            if (tid < 128) {
#pragma unroll
                for (int w = 0; w < 16; ++w) y_col += s_buf[w * 128 + tid];
            }
            const float y_sq = block_sum_f32<512>(y_col * y_col, s_red);
            if (tid < 128) {
                const float inv_y = rsqrtf(y_sq * (1.0f / 128.0f) + eps);
                float out_v = y_col * inv_y * nw_tid;
                if (z_m) {
                    const float zv = z_m[static_cast<size_t>(m) * z_stride + static_cast<size_t>(h) * 128 + tid];
                    out_v /= (1.0f + expf(-zv));
                }
                out_m[static_cast<size_t>(m) * z_stride + static_cast<size_t>(h) * 128 + tid] = out_v;
            }
        }
        __syncthreads();
    }
}

// Single-read/single-write speculative GDN recurrence across M tokens:
// Reads untouched `state_active` ONCE into registers, advances `M` tokens writing `out_m`, writes ONCE to `state_trial`.
// Grid: `(v_heads, 1, 1)`, Block: `(512, 1, 1)`.
template <bool ApplyGate, int StateFmt>
__device__ __forceinline__ void gdn_step_verify_m_core(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ z_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    const void* __restrict__ state_active,
    void* __restrict__ state_trial,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int M,
    float eps
) {
    __shared__ float s_red[16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_buf[16 * 128];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_off = lane * 4;
    if (h >= v_heads) return;

    const int kh = h / (v_heads / k_heads);
    const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
    const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
    const float nw_tid = (tid < 128) ? bf16_to_f32(norm_w_bf16[tid]) : 0.0f;
    const int r0 = wave * 8;

    float4 s_reg[8];
    gdn_load_state_regs<StateFmt>(state_active, s_reg, h, r0, v_off);
    gdn_step_run_loop<ApplyGate, StateFmt>(
        qkv_conv_m, z_m, ab_part_m, out_m, s_reg,
        s_red, s_q, s_k, s_delta, s_buf,
        h, kh, k_heads, v_heads, ab_split_k, M,
        a_exp, dt_b, nw_tid, eps
    );
    gdn_store_state_regs<StateFmt>(state_trial, s_reg, h, r0, v_off);
}

template <int StateFmt>
__device__ __forceinline__ void gdn_step_verify_deferred_m_core(
    const float* __restrict__ qkv_conv_m_base,
    const float* __restrict__ ab_part_m_base,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    void* __restrict__ state_active,
    void* __restrict__ state_fork,
    float* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int qkv_bank_stride,
    int ab_bank_stride,
    int pending_n_arg,
    int cur_bank_arg,
    int M,
    float eps
) {
    __shared__ float s_red[16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_delta[128];
    __shared__ float s_buf[16 * 128];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_off = lane * 4;
    if (h >= v_heads) return;

    const int kh = h / (v_heads / k_heads);
    const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
    const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
    const float nw_tid = (tid < 128) ? bf16_to_f32(norm_w_bf16[tid]) : 0.0f;
    const int r0 = wave * 8;

    float4 s_reg[8];
    gdn_load_state_regs<StateFmt>(state_active, s_reg, h, r0, v_off);

    const int cur_b = step_meta_opt ? (step_meta_opt[3] & 1) : (cur_bank_arg & 1);
    const int prev_b = cur_b ^ 1;
    const float* prev_qkv_conv_m = qkv_conv_m_base + static_cast<size_t>(prev_b) * qkv_bank_stride;
    const float* cur_qkv_conv_m = qkv_conv_m_base + static_cast<size_t>(cur_b) * qkv_bank_stride;
    const float* prev_ab_part_m = ab_part_m_base + static_cast<size_t>(prev_b) * ab_bank_stride;
    const float* cur_ab_part_m = ab_part_m_base + static_cast<size_t>(cur_b) * ab_bank_stride;

    const int pn = step_meta_opt ? step_meta_opt[2] : pending_n_arg;
    const int pn_start = step_meta_opt ? step_meta_opt[5] : 0;
    const int branch_b_start = step_meta_opt ? step_meta_opt[4] : 0;
    if (pn > 0) {
        gdn_step_run_loop<false, StateFmt>(
            prev_qkv_conv_m, nullptr, prev_ab_part_m, nullptr, s_reg,
            s_red, s_q, s_k, s_delta, s_buf,
            h, kh, k_heads, v_heads, ab_split_k, pn,
            a_exp, dt_b, nw_tid, eps, pn_start, nullptr
        );
        gdn_store_state_regs<StateFmt>(state_active, s_reg, h, r0, v_off);
    }

    gdn_step_run_loop<true, StateFmt>(
        cur_qkv_conv_m, cur_z_m, cur_ab_part_m, out_m, s_reg,
        s_red, s_q, s_k, s_delta, s_buf,
        h, kh, k_heads, v_heads, ab_split_k, M,
        a_exp, dt_b, nw_tid, eps, branch_b_start, state_fork
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_verify_deferred_m_f32(
    const float* __restrict__ qkv_conv_m_base,
    const float* __restrict__ ab_part_m_base,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_active,
    float* __restrict__ state_fork,
    float* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int qkv_bank_stride,
    int ab_bank_stride,
    int pending_n_arg,
    int cur_bank_arg,
    int M,
    float eps
) {
    gdn_step_verify_deferred_m_core<0>(
        qkv_conv_m_base, ab_part_m_base, cur_z_m,
        a_log_bf16, dt_bias_bf16, norm_w_bf16, state_active, state_fork, out_m,
        step_meta_opt, k_heads, v_heads, ab_split_k, qkv_bank_stride, ab_bank_stride,
        pending_n_arg, cur_bank_arg, M, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_verify_deferred_m_f16state_f32(
    const float* __restrict__ qkv_conv_m_base,
    const float* __restrict__ ab_part_m_base,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_fork,
    float* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int qkv_bank_stride,
    int ab_bank_stride,
    int pending_n_arg,
    int cur_bank_arg,
    int M,
    float eps
) {
    gdn_step_verify_deferred_m_core<1>(
        qkv_conv_m_base, ab_part_m_base, cur_z_m,
        a_log_bf16, dt_bias_bf16, norm_w_bf16, state_active, state_fork, out_m,
        step_meta_opt, k_heads, v_heads, ab_split_k, qkv_bank_stride, ab_bank_stride,
        pending_n_arg, cur_bank_arg, M, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_verify_deferred_m_bf16state_f32(
    const float* __restrict__ qkv_conv_m_base,
    const float* __restrict__ ab_part_m_base,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_fork,
    float* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int qkv_bank_stride,
    int ab_bank_stride,
    int pending_n_arg,
    int cur_bank_arg,
    int M,
    float eps
) {
    gdn_step_verify_deferred_m_core<2>(
        qkv_conv_m_base, ab_part_m_base, cur_z_m,
        a_log_bf16, dt_bias_bf16, norm_w_bf16, state_active, state_fork, out_m,
        step_meta_opt, k_heads, v_heads, ab_split_k, qkv_bank_stride, ab_bank_stride,
        pending_n_arg, cur_bank_arg, M, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_verify_m_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ z_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    const float* __restrict__ state_active,
    float* __restrict__ state_trial,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int M,
    float eps
) {
    gdn_step_verify_m_core<true, 0>(
        qkv_conv_m, z_m, ab_part_m, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_active, state_trial, out_m, k_heads, v_heads, ab_split_k, M, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_verify_m_f16state_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ z_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    const uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_trial,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int M,
    float eps
) {
    gdn_step_verify_m_core<true, 1>(
        qkv_conv_m, z_m, ab_part_m, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_active, state_trial, out_m, k_heads, v_heads, ab_split_k, M, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_verify_m_bf16state_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ z_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    const uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_trial,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int M,
    float eps
) {
    gdn_step_verify_m_core<true, 2>(
        qkv_conv_m, z_m, ab_part_m, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_active, state_trial, out_m, k_heads, v_heads, ab_split_k, M, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_commit_k_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_active,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int n_acc,
    float eps
) {
    gdn_step_verify_m_core<false, 0>(
        qkv_conv_m, nullptr, ab_part_m, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_active, state_active, nullptr, k_heads, v_heads, ab_split_k, n_acc, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_commit_k_f16state_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int n_acc,
    float eps
) {
    gdn_step_verify_m_core<false, 1>(
        qkv_conv_m, nullptr, ab_part_m, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_active, state_active, nullptr, k_heads, v_heads, ab_split_k, n_acc, eps
    );
}

extern "C" __global__ __launch_bounds__(512)
void gdn_step_commit_k_bf16state_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_part_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int n_acc,
    float eps
) {
    gdn_step_verify_m_core<false, 2>(
        qkv_conv_m, nullptr, ab_part_m, a_log_bf16, dt_bias_bf16, norm_w_bf16,
        state_active, state_active, nullptr, k_heads, v_heads, ab_split_k, n_acc, eps
    );
}

// Batched QSA prep + KV write for M tokens at `[pos0 .. pos0 + M - 1]`.
// Grid: `(n_q + n_kv + idx_h + 1, M, 1)`, Block: `(256, 1, 1)`.
template <typename KvT>
__device__ __forceinline__ void qsa_prep_cache_m_core(
    const float* __restrict__ q_proj_m,
    const float* __restrict__ k_raw_m,
    const float* __restrict__ v_raw_m,
    const float* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out_m,
    float* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    KvT* __restrict__ k_cache,
    KvT* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int pos0,
    int compress_ratio,
    float eps,
    int branch_b_start = 0,
    int rope_delta = 0
) {
    __shared__ float s_red[8];
    __shared__ float s_vec[256];
    const int blk = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int d = threadIdx.x;
    const int half_rot = rotary_dim >> 1;
    const int pos = pos0 + m;
    const int rope_pos = ((branch_b_start > 0 && m >= branch_b_start)
        ? (pos0 + 1 + (m - branch_b_start))
        : pos) + rope_delta;

    if (blk < num_q_heads) {
        if (d >= hd) return;
        const size_t q_stride = static_cast<size_t>(num_q_heads) * (2 * hd);
        const size_t in_base = static_cast<size_t>(m) * q_stride + static_cast<size_t>(blk) * (2 * hd);
        const size_t out_off = (static_cast<size_t>(m) * num_q_heads + blk) * hd + d;
        const float qv = q_proj_m[in_base + d];
        gate_out_m[out_off] = q_proj_m[in_base + hd + d];
        const float sq = block_sum_f32<256>(qv * qv, s_red);
        const float qn = qv * rsqrtf(sq / static_cast<float>(hd) + eps) * (1.0f + bf16_to_f32(q_norm_bf16[d]));
        s_vec[d] = qn;
        __syncthreads();
        float res = qn;
        if (d < rotary_dim) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
            const float ang = static_cast<float>(static_cast<double>(rope_pos) * freq);
            const float c = cosf(ang), s = sinf(ang);
            res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                 : (s_vec[j + half_rot] * c + s_vec[j] * s);
        }
        q_out_m[out_off] = res;
        return;
    }

    const int kv_blk = blk - num_q_heads;
    if (kv_blk < num_kv_heads) {
        if (d >= hd) return;
        const size_t in_off = (static_cast<size_t>(m) * num_kv_heads + kv_blk) * hd + d;
        const float kv = k_raw_m[in_off];
        const float sq = block_sum_f32<256>(kv * kv, s_red);
        const float kn = kv * rsqrtf(sq / static_cast<float>(hd) + eps) * (1.0f + bf16_to_f32(k_norm_bf16[d]));
        s_vec[d] = kn;
        __syncthreads();
        float res = kn;
        if (d < rotary_dim) {
            const int j = (d < half_rot) ? d : (d - half_rot);
            const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
            const float ang = static_cast<float>(static_cast<double>(rope_pos) * freq);
            const float c = cosf(ang), s = sinf(ang);
            res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                 : (s_vec[j + half_rot] * c + s_vec[j] * s);
        }
        const size_t dst = (static_cast<size_t>(pos) * num_kv_heads + kv_blk) * hd + d;
        qsa_kv_store(k_cache, dst, res);
        qsa_kv_store(v_cache, dst, v_raw_m[in_off]);
        return;
    }

    const int iq_blk = kv_blk - num_kv_heads;
    const size_t iq_stride = static_cast<size_t>(idx_heads + 1) * idx_hd;
    if (iq_blk < idx_heads) {
        const float qv = (d < idx_hd) ? idx_qk_m[static_cast<size_t>(m) * iq_stride + static_cast<size_t>(iq_blk) * idx_hd + d] : 0.0f;
        const float sq = block_sum_f32<256>(qv * qv, s_red);
        if (d < idx_hd) {
            const float qn = qv * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * (1.0f + bf16_to_f32(idx_q_norm_bf16[d]));
            s_vec[d] = qn;
        }
        __syncthreads();
        if (d < idx_hd) {
            float res = s_vec[d];
            if (d < rotary_dim) {
                const int j = (d < half_rot) ? d : (d - half_rot);
                const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
                const float ang = static_cast<float>(static_cast<double>(rope_pos) * freq);
                const float c = cosf(ang), s = sinf(ang);
                res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                     : (s_vec[j + half_rot] * c + s_vec[j] * s);
            }
            idx_q_out_m[(static_cast<size_t>(m) * idx_heads + iq_blk) * idx_hd + d] = res;
        }
        return;
    }

    if (d < idx_hd) {
        idx_k_raw_cache[static_cast<size_t>(pos) * idx_hd + d] =
            idx_qk_m[static_cast<size_t>(m) * iq_stride + static_cast<size_t>(idx_heads) * idx_hd + d];
    }
    if (((pos + 1) % compress_ratio) == 0) {
        // Pool completes strictly in sequential block order after idx_k_raw_cache writes within m <= pos
        const int b_id = pos / compress_ratio;
        const int p0 = b_id * compress_ratio;
        float pooled = 0.0f;
        if (d < idx_hd) {
            for (int r = 0; r < compress_ratio; ++r) {
                if (p0 + r <= pos) {
                    const int src_m = (p0 + r) - pos0;
                    pooled += (src_m >= 0)
                        ? idx_qk_m[static_cast<size_t>(src_m) * iq_stride + static_cast<size_t>(idx_heads) * idx_hd + d]
                        : idx_k_raw_cache[static_cast<size_t>(p0 + r) * idx_hd + d];
                }
            }
            pooled /= static_cast<float>(compress_ratio);
        }
        const float sq = block_sum_f32<256>(pooled * pooled, s_red);
        if (d < idx_hd) {
            s_vec[d] = pooled * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * (1.0f + bf16_to_f32(idx_k_norm_bf16[d]));
        }
        __syncthreads();
        if (d < idx_hd) {
            float res = s_vec[d];
            if (d < rotary_dim) {
                const int j = (d < half_rot) ? d : (d - half_rot);
                const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(rotary_dim));
                const float ang = static_cast<float>(static_cast<double>(p0 + rope_delta) * freq);
                const float c = cosf(ang), s = sinf(ang);
                res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                     : (s_vec[j + half_rot] * c + s_vec[j] * s);
            }
            idx_k_pool_cache[static_cast<size_t>(b_id) * idx_hd + d] = res;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_m_f32(
    const float* __restrict__ q_proj_m,
    const float* __restrict__ k_raw_m,
    const float* __restrict__ v_raw_m,
    const float* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out_m,
    float* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int pos0,
    int compress_ratio,
    float eps,
    int rope_delta
) {
    qsa_prep_cache_m_core(
        q_proj_m, k_raw_m, v_raw_m, idx_qk_m,
        q_norm_bf16, k_norm_bf16, idx_q_norm_bf16, idx_k_norm_bf16,
        q_out_m, gate_out_m, idx_q_out_m, k_cache, v_cache, idx_k_raw_cache, idx_k_pool_cache,
        num_q_heads, num_kv_heads, hd, idx_heads, idx_hd, rotary_dim, rope_theta, pos0, compress_ratio, eps, 0, rope_delta
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_m_meta_f32(
    const float* __restrict__ q_proj_m,
    const float* __restrict__ k_raw_m,
    const float* __restrict__ v_raw_m,
    const float* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out_m,
    float* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    const int* __restrict__ step_meta,
    int compress_ratio,
    float eps
) {
    qsa_prep_cache_m_core(
        q_proj_m, k_raw_m, v_raw_m, idx_qk_m,
        q_norm_bf16, k_norm_bf16, idx_q_norm_bf16, idx_k_norm_bf16,
        q_out_m, gate_out_m, idx_q_out_m, k_cache, v_cache, idx_k_raw_cache, idx_k_pool_cache,
        num_q_heads, num_kv_heads, hd, idx_heads, idx_hd, rotary_dim, rope_theta, step_meta[0], compress_ratio, eps, step_meta[4], step_meta[6]
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_m_f16kv_f32(
    const float* __restrict__ q_proj_m,
    const float* __restrict__ k_raw_m,
    const float* __restrict__ v_raw_m,
    const float* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out_m,
    float* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int pos0,
    int compress_ratio,
    float eps,
    int rope_delta
) {
    qsa_prep_cache_m_core(
        q_proj_m, k_raw_m, v_raw_m, idx_qk_m,
        q_norm_bf16, k_norm_bf16, idx_q_norm_bf16, idx_k_norm_bf16,
        q_out_m, gate_out_m, idx_q_out_m, k_cache, v_cache, idx_k_raw_cache, idx_k_pool_cache,
        num_q_heads, num_kv_heads, hd, idx_heads, idx_hd, rotary_dim, rope_theta, pos0, compress_ratio, eps, 0, rope_delta
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_m_meta_f16kv_f32(
    const float* __restrict__ q_proj_m,
    const float* __restrict__ k_raw_m,
    const float* __restrict__ v_raw_m,
    const float* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ q_out_m,
    float* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    float* __restrict__ idx_k_pool_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    const int* __restrict__ step_meta,
    int compress_ratio,
    float eps
) {
    qsa_prep_cache_m_core(
        q_proj_m, k_raw_m, v_raw_m, idx_qk_m,
        q_norm_bf16, k_norm_bf16, idx_q_norm_bf16, idx_k_norm_bf16,
        q_out_m, gate_out_m, idx_q_out_m, k_cache, v_cache, idx_k_raw_cache, idx_k_pool_cache,
        num_q_heads, num_kv_heads, hd, idx_heads, idx_hd, rotary_dim, rope_theta, step_meta[0], compress_ratio, eps, step_meta[4], step_meta[6]
    );
}

// GPU-only per-token QSA top-K sparse block selector (graph-safe across dense & sparse regimes).
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
__device__ __forceinline__ void qsa_select_positions_m_core(
    const float* __restrict__ idx_q_m,
    const float* __restrict__ idx_k_pool,
    float* __restrict__ g_scores_tmp,
    int* __restrict__ sel_positions,
    int* __restrict__ sel_lens,
    int pos0,
    int idx_heads,
    int idx_hd,
    int compress_ratio,
    int max_blocks_budget,
    int max_blocks_stride,
    int sel_stride
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int nb = (pos0 + 1) / compress_ratio;
    if (nb <= max_blocks_budget) {
        if (tid == 0) sel_lens[m] = 0;
        return;
    }

    __shared__ float s_q[4][128];
    __shared__ float s_scores[8192];
    __shared__ float s_wmin[8];
    __shared__ float s_wmax[8];
    __shared__ int s_wsum[8];
    __shared__ int s_wbase[8];
    __shared__ float s_min;
    __shared__ float s_max;
    __shared__ int s_cnt;

    const int k_sel = (max_blocks_budget > 0) ? max_blocks_budget : 1;
    for (int idx = tid; idx < idx_heads * idx_hd; idx += 256) {
        const int h = idx / idx_hd;
        const int d = idx - h * idx_hd;
        s_q[h][d] = idx_q_m[(static_cast<size_t>(m) * idx_heads + h) * idx_hd + d];
    }
    __syncthreads();

    float* scores = (nb <= 4096 || !g_scores_tmp)
        ? s_scores
        : (g_scores_tmp + static_cast<size_t>(m) * max_blocks_stride);
    const float inv_sqrt_hd = rsqrtf(static_cast<float>(idx_hd));
    float loc_min = 1e30f;
    float loc_max = -1e30f;

    for (int b = wave; b < nb; b += 8) {
        const int c4 = lane * 4;
        const float4 kv = (c4 < idx_hd)
            ? *reinterpret_cast<const float4*>(idx_k_pool + static_cast<size_t>(b) * idx_hd + c4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float4 qv = (c4 < idx_hd)
                ? *reinterpret_cast<const float4*>(&s_q[h][c4])
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float p = __builtin_fmaf(qv.x, kv.x, 0.0f);
            p = __builtin_fmaf(qv.y, kv.y, p);
            p = __builtin_fmaf(qv.z, kv.z, p);
            p = __builtin_fmaf(qv.w, kv.w, p);
            const float dot = wave_sum_f32(p);
            if (dot > 0.0f) total += dot;
        }
        const float sc = total * inv_sqrt_hd;
        if (lane == 0) {
            scores[b] = sc;
            loc_min = fminf(loc_min, sc);
            loc_max = fmaxf(loc_max, sc);
        }
    }

    if (lane == 0) {
        s_wmin[wave] = loc_min;
        s_wmax[wave] = loc_max;
    }
    __syncthreads();
    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_wmin[w]);
            mx = fmaxf(mx, s_wmax[w]);
        }
        s_min = mn;
        s_max = mx;
    }
    __syncthreads();

    float lo = s_min;
    float hi = s_max;
    for (int it = 0; it < 32; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (tid == 0) s_cnt = 0;
        __syncthreads();
        int c = 0;
        for (int b = tid; b < nb; b += 256) {
            if (scores[b] >= mid) c++;
        }
        int w_sum = c;
        for (int off = 16; off > 0; off >>= 1) w_sum += __shfl_xor(w_sum, off, 32);
        if (lane == 0 && w_sum > 0) atomicAdd(&s_cnt, w_sum);
        __syncthreads();
        if (s_cnt >= k_sel) lo = mid;
        else hi = mid;
    }

    const float thresh = lo;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const int n_words = (nb + 31) >> 5;
    uint32_t* keep_bits = (nb <= 4096)
        ? reinterpret_cast<uint32_t*>(&s_q[0][0])
        : reinterpret_cast<uint32_t*>(s_scores);
    for (int w = tid; w < n_words; w += 256) {
        uint32_t mask = 0u;
        const int b0 = w << 5;
        for (int r = 0; r < 32; ++r) {
            if (b0 + r < nb && scores[b0 + r] > thresh) mask |= (1u << r);
        }
        keep_bits[w] = mask;
        const int pc = __popc(mask);
        if (pc > 0) atomicAdd(&s_cnt, pc);
    }
    __syncthreads();
    for (int w = tid; w < n_words; w += 256) {
        uint32_t mask = keep_bits[w];
        const int b0 = w << 5;
        for (int r = 0; r < 32; ++r) {
            if (b0 + r < nb && !(mask & (1u << r)) && scores[b0 + r] == thresh) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < k_sel) mask |= (1u << r);
            }
        }
        keep_bits[w] = mask;
    }
    __syncthreads();

    const int w_per = (n_words + 255) >> 8;
    const int w0 = tid * w_per;
    const int w1 = (w0 + w_per < n_words) ? (w0 + w_per) : n_words;
    int my_cnt = 0;
    for (int w = w0; w < w1; ++w) {
        my_cnt += __popc(keep_bits[w]);
    }
    int w_incl = my_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int prev = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += prev;
    }
    if (lane == 31) s_wsum[wave] = w_incl;
    __syncthreads();
    if (tid < 8) {
        int acc = 0;
        for (int i = 0; i < tid; ++i) acc += s_wsum[i];
        s_wbase[tid] = acc;
    }
    __syncthreads();

    int* dst = sel_positions + static_cast<size_t>(m) * sel_stride;
    int out_b = s_wbase[wave] + (w_incl - my_cnt);
    for (int w = w0; w < w1; ++w) {
        uint32_t m_bits = keep_bits[w];
        while (m_bits && out_b < k_sel) {
            const int bit = __ffs(m_bits) - 1;
            const int bid = (w << 5) + bit;
            const int base_p = bid * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                dst[out_b * compress_ratio + r] = base_p + r;
            }
            out_b++;
            m_bits &= m_bits - 1u;
        }
    }
    const int tail_cnt = (pos0 + 1) - nb * compress_ratio;
    for (int t = tid; t < tail_cnt; t += 256) {
        dst[k_sel * compress_ratio + t] = nb * compress_ratio + t;
    }
    if (tid == 0) {
        sel_lens[m] = k_sel * compress_ratio + tail_cnt;
    }
}

extern "C" __global__ __launch_bounds__(256)
void qsa_select_positions_m_f32(
    const float* __restrict__ idx_q_m,
    const float* __restrict__ idx_k_pool,
    float* __restrict__ g_scores_tmp,
    int* __restrict__ sel_positions,
    int* __restrict__ sel_lens,
    int pos0,
    int idx_heads,
    int idx_hd,
    int compress_ratio,
    int max_blocks_budget,
    int max_blocks_stride,
    int sel_stride
) {
    qsa_select_positions_m_core(
        idx_q_m, idx_k_pool, g_scores_tmp, sel_positions, sel_lens,
        pos0, idx_heads, idx_hd, compress_ratio, max_blocks_budget, max_blocks_stride, sel_stride
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_select_positions_m_meta_f32(
    const float* __restrict__ idx_q_m,
    const float* __restrict__ idx_k_pool,
    float* __restrict__ g_scores_tmp,
    int* __restrict__ sel_positions,
    int* __restrict__ sel_lens,
    const int* __restrict__ step_meta,
    int meta_pos_idx,
    int idx_heads,
    int idx_hd,
    int compress_ratio,
    int max_blocks_budget,
    int max_blocks_stride,
    int sel_stride
) {
    qsa_select_positions_m_core(
        idx_q_m, idx_k_pool, g_scores_tmp, sel_positions, sel_lens,
        step_meta[meta_pos_idx], idx_heads, idx_hd, compress_ratio, max_blocks_budget, max_blocks_stride, sel_stride
    );
}

// Batched causal gated attention for M tokens. Grid: `(num_q_heads, M, 1)`, Block: `(256, 1, 1)`.
template <typename KvT>
__device__ __forceinline__ void qsa_attend_verify_m_core(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const KvT* __restrict__ k_cache,
    const KvT* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    int branch_b_start = 0,
    const int* __restrict__ sel_lens = nullptr,
    int sel_stride = 0
) {
    __shared__ float s_red[8];
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int d = threadIdx.x;
    if (h >= num_q_heads) return;

    const int kvh = h / (num_q_heads / num_kv_heads);
    const size_t q_off = (static_cast<size_t>(m) * num_q_heads + h) * hd;
    const float qv = (d < hd) ? q_m[q_off + d] : 0.0f;
    const float scale = rsqrtf(static_cast<float>(hd));

    float running_max = -1e30f;
    float running_denom = 0.0f;
    float running_val = 0.0f;

    const int dyn_sel_len = sel_lens ? sel_lens[m] : explicit_sel_len;
    const int eff_full = sel_lens ? (dyn_sel_len == 0 ? 1 : 0) : full_attend;
    const int* my_sel = sel_lens ? (sel_positions + static_cast<size_t>(m) * sel_stride) : sel_positions;

    const bool in_b = (branch_b_start > 0 && m >= branch_b_start);
    const int base_sel = eff_full ? (in_b ? (pos0 + 1) : (pos0 + 1 + m)) : dyn_sel_len;
    const int extra = in_b ? (m - branch_b_start + (eff_full ? 1 : 2)) : (eff_full ? 0 : m);
    for (int idx = 0; idx < base_sel + extra; ++idx) {
        int p = 0;
        if (in_b) {
            if (idx < base_sel) {
                p = eff_full ? idx : my_sel[idx];
            } else if (!eff_full && idx == base_sel) {
                p = pos0;
            } else {
                const int bi = idx - base_sel - (eff_full ? 0 : 1);
                p = pos0 + branch_b_start + bi;
            }
        } else {
            p = eff_full ? idx : ((idx < base_sel) ? my_sel[idx] : (pos0 + 1 + (idx - base_sel)));
        }
        const size_t kv_off = (static_cast<size_t>(p) * num_kv_heads + kvh) * hd + d;
        const float k_val = (d < hd) ? qsa_kv_load(k_cache, kv_off) : 0.0f;
        const float v_val = (d < hd) ? qsa_kv_load(v_cache, kv_off) : 0.0f;
        const float logit = block_sum_f32<256>(qv * k_val, s_red) * scale;

        if (logit > running_max) {
            const float corr = __expf(running_max - logit);
            running_val = running_val * corr + v_val;
            running_denom = running_denom * corr + 1.0f;
            running_max = logit;
        } else {
            const float w = __expf(logit - running_max);
            running_val = __builtin_fmaf(w, v_val, running_val);
            running_denom += w;
        }
    }

    if (d < hd) {
        const float ctx = (running_denom > 0.0f) ? (running_val / running_denom) : 0.0f;
        const float g = __builtin_amdgcn_rcpf(1.0f + __expf(-gate_m[q_off + d]));
        out_m[q_off + d] = ctx * g;
    }
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_verify_m_f32(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    qsa_attend_verify_m_core(
        q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
        num_q_heads, num_kv_heads, hd, pos0, explicit_sel_len, full_attend, 0, sel_lens, sel_stride
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_verify_m_meta_f32(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    qsa_attend_verify_m_core(
        q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
        num_q_heads, num_kv_heads, hd, step_meta[0], explicit_sel_len, full_attend, step_meta[4], sel_lens, sel_stride
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_verify_m_legacy_f16kv_f32(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    qsa_attend_verify_m_core(
        q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
        num_q_heads, num_kv_heads, hd, pos0, explicit_sel_len, full_attend, 0, sel_lens, sel_stride
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_verify_m_meta_legacy_f16kv_f32(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    qsa_attend_verify_m_core(
        q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
        num_q_heads, num_kv_heads, hd, step_meta[0], explicit_sel_len, full_attend, step_meta[4], sel_lens, sel_stride
    );
}

__device__ __forceinline__ void qsa_attend_verify_w32_split8_hd256_f16kv(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    int branch_b_start,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    __shared__ float s_wval[8][256];
    __shared__ float s_wmax[8];
    __shared__ float s_wden[8];

    const int h = static_cast<int>(blockIdx.x);
    if (h >= num_q_heads) return;
    const int m = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 8;
    const int kvh = h / (num_q_heads / num_kv_heads);
    const size_t q_off = (static_cast<size_t>(m) * num_q_heads + h) * 256u;

    const float4 q0 = *reinterpret_cast<const float4*>(q_m + q_off + d0);
    const float4 q1 = *reinterpret_cast<const float4*>(q_m + q_off + d0 + 4);
    const float scale = rsqrtf(256.0f);

    float r_max = -1e30f;
    float r_denom = 0.0f;
    float rv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int dyn_sel_len = sel_lens ? sel_lens[m] : explicit_sel_len;
    const int eff_full = sel_lens ? (dyn_sel_len == 0 ? 1 : 0) : full_attend;
    const int* my_sel = sel_lens ? (sel_positions + static_cast<size_t>(m) * sel_stride) : sel_positions;

    const bool in_b = (branch_b_start > 0 && m >= branch_b_start);
    const int base_sel = eff_full ? (in_b ? (pos0 + 1) : (pos0 + 1 + m)) : dyn_sel_len;
    const int extra = in_b ? (m - branch_b_start + (eff_full ? 1 : 2)) : (eff_full ? 0 : m);
    const int total_toks = base_sel + extra;

    for (int idx = wave; idx < total_toks; idx += 8) {
        int p = 0;
        if (in_b) {
            if (idx < base_sel) {
                p = eff_full ? idx : my_sel[idx];
            } else if (!eff_full && idx == base_sel) {
                p = pos0;
            } else {
                const int bi = idx - base_sel - (eff_full ? 0 : 1);
                p = pos0 + branch_b_start + bi;
            }
        } else {
            p = eff_full ? idx : ((idx < base_sel) ? my_sel[idx] : (pos0 + 1 + (idx - base_sel)));
        }
        const size_t kv_off = (static_cast<size_t>(p) * num_kv_heads + kvh) * 256u + d0;
        const uint4 ku = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        const float2 kp0 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
        const float2 kp1 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
        const float2 kp2 = __half22float2(*reinterpret_cast<const __half2*>(&ku.z));
        const float2 kp3 = __half22float2(*reinterpret_cast<const __half2*>(&ku.w));
        float dot = q1.w * kp3.y;
        dot = __builtin_fmaf(q1.z, kp3.x, dot);
        dot = __builtin_fmaf(q1.y, kp2.y, dot);
        dot = __builtin_fmaf(q1.x, kp2.x, dot);
        dot = __builtin_fmaf(q0.w, kp1.y, dot);
        dot = __builtin_fmaf(q0.z, kp1.x, dot);
        dot = __builtin_fmaf(q0.y, kp0.y, dot);
        dot = __builtin_fmaf(q0.x, kp0.x, dot);
        const float logit = wave_sum_f32(dot) * scale;

        const uint4 vu = *reinterpret_cast<const uint4*>(v_cache + kv_off);
        const float2 vp0 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
        const float2 vp1 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
        const float2 vp2 = __half22float2(*reinterpret_cast<const __half2*>(&vu.z));
        const float2 vp3 = __half22float2(*reinterpret_cast<const __half2*>(&vu.w));
        if (logit > r_max) {
            const float corr = __expf(r_max - logit);
            rv[0] = __builtin_fmaf(rv[0], corr, vp0.x);
            rv[1] = __builtin_fmaf(rv[1], corr, vp0.y);
            rv[2] = __builtin_fmaf(rv[2], corr, vp1.x);
            rv[3] = __builtin_fmaf(rv[3], corr, vp1.y);
            rv[4] = __builtin_fmaf(rv[4], corr, vp2.x);
            rv[5] = __builtin_fmaf(rv[5], corr, vp2.y);
            rv[6] = __builtin_fmaf(rv[6], corr, vp3.x);
            rv[7] = __builtin_fmaf(rv[7], corr, vp3.y);
            r_denom = r_denom * corr + 1.0f;
            r_max = logit;
        } else {
            const float w = __expf(logit - r_max);
            rv[0] = __builtin_fmaf(w, vp0.x, rv[0]);
            rv[1] = __builtin_fmaf(w, vp0.y, rv[1]);
            rv[2] = __builtin_fmaf(w, vp1.x, rv[2]);
            rv[3] = __builtin_fmaf(w, vp1.y, rv[3]);
            rv[4] = __builtin_fmaf(w, vp2.x, rv[4]);
            rv[5] = __builtin_fmaf(w, vp2.y, rv[5]);
            rv[6] = __builtin_fmaf(w, vp3.x, rv[6]);
            rv[7] = __builtin_fmaf(w, vp3.y, rv[7]);
            r_denom += w;
        }
    }

    *reinterpret_cast<float4*>(&s_wval[wave][d0]) = make_float4(rv[0], rv[1], rv[2], rv[3]);
    *reinterpret_cast<float4*>(&s_wval[wave][d0 + 4]) = make_float4(rv[4], rv[5], rv[6], rv[7]);
    if (lane == 0) {
        s_wmax[wave] = r_max;
        s_wden[wave] = r_denom;
    }
    __syncthreads();

    float gmax = -1e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wden[w] > 0.0f && s_wmax[w] > gmax) gmax = s_wmax[w];
    }
    float gden = 0.0f;
    float gval = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wden[w] > 0.0f) {
            const float sc = __expf(s_wmax[w] - gmax);
            gden += s_wden[w] * sc;
            gval = __builtin_fmaf(s_wval[w][tid], sc, gval);
        }
    }
    const float ctx = (gden > 0.0f) ? (gval / gden) : 0.0f;
    const float g = __builtin_amdgcn_rcpf(1.0f + __expf(-gate_m[q_off + tid]));
    out_m[q_off + tid] = ctx * g;
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_verify_m_f16kv_f32(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    if (hd == 256) {
        qsa_attend_verify_w32_split8_hd256_f16kv(
            q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
            num_q_heads, num_kv_heads, pos0, explicit_sel_len, full_attend, 0, sel_lens, sel_stride
        );
        return;
    }
    qsa_attend_verify_m_core(
        q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
        num_q_heads, num_kv_heads, hd, pos0, explicit_sel_len, full_attend, 0, sel_lens, sel_stride
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_verify_m_meta_f16kv_f32(
    const float* __restrict__ q_m,
    const float* __restrict__ gate_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ out_m,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride
) {
    if (hd == 256) {
        qsa_attend_verify_w32_split8_hd256_f16kv(
            q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
            num_q_heads, num_kv_heads, step_meta[0], explicit_sel_len, full_attend, step_meta[4], sel_lens, sel_stride
        );
        return;
    }
    qsa_attend_verify_m_core(
        q_m, gate_m, k_cache, v_cache, sel_positions, out_m,
        num_q_heads, num_kv_heads, hd, step_meta[0], explicit_sel_len, full_attend, step_meta[4], sel_lens, sel_stride
    );
}

__device__ __forceinline__ void qsa_attend_split_f16kv_m_core(
    const float* __restrict__ q_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ partial_out,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    int branch_b_start,
    const int* __restrict__ sel_lens,
    int sel_stride,
    int num_splits
) {
    constexpr int MAX_GQA = 16;
    __shared__ float s_dots[2][8][MAX_GQA];
    const int kv_sp = static_cast<int>(blockIdx.x);
    const int kvh = kv_sp / num_splits;
    const int sp = kv_sp % num_splits;
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (kvh >= num_kv_heads) return;

    const int gqa = num_q_heads / num_kv_heads;
    if (gqa > MAX_GQA) __builtin_trap();

    const int qh_base = kvh * gqa;
    float q_reg[MAX_GQA];
    float r_max[MAX_GQA];
    float r_denom[MAX_GQA];
    float r_val[MAX_GQA];
#pragma unroll
    for (int g = 0; g < MAX_GQA; ++g) {
        q_reg[g] = (g < gqa && d < hd)
            ? q_m[(static_cast<size_t>(m) * num_q_heads + qh_base + g) * hd + d]
            : 0.0f;
        r_max[g] = -1e30f;
        r_denom[g] = 0.0f;
        r_val[g] = 0.0f;
    }

    const int dyn_sel_len = sel_lens ? sel_lens[m] : explicit_sel_len;
    const int eff_full = sel_lens ? (dyn_sel_len == 0 ? 1 : 0) : full_attend;
    const int* my_sel = sel_lens ? (sel_positions + static_cast<size_t>(m) * sel_stride) : sel_positions;

    const bool in_b = (branch_b_start > 0 && m >= branch_b_start);
    const int base_sel = eff_full ? (in_b ? (pos0 + 1) : (pos0 + 1 + m)) : dyn_sel_len;
    const int extra = in_b ? (m - branch_b_start + (eff_full ? 1 : 2)) : (eff_full ? 0 : m);
    const int total_toks = base_sel + extra;
    const int chunk = (total_toks + num_splits - 1) / num_splits;
    const int idx_start = sp * chunk;
    const int idx_end = (idx_start + chunk < total_toks) ? (idx_start + chunk) : total_toks;
    const float scale = rsqrtf(static_cast<float>(hd));
    const int wave = d >> 5;
    const int lane = d & 31;

    for (int iter = 0, idx = idx_start; idx < idx_end; ++idx, ++iter) {
        int p = 0;
        if (in_b) {
            if (idx < base_sel) {
                p = eff_full ? idx : my_sel[idx];
            } else if (!eff_full && idx == base_sel) {
                p = pos0;
            } else {
                const int bi = idx - base_sel - (eff_full ? 0 : 1);
                p = pos0 + branch_b_start + bi;
            }
        } else {
            p = eff_full ? idx : ((idx < base_sel) ? my_sel[idx] : (pos0 + 1 + (idx - base_sel)));
        }
        const size_t kv_off = (static_cast<size_t>(p) * num_kv_heads + kvh) * hd + d;
        const float k_val = (d < hd) ? __half2float(k_cache[kv_off]) : 0.0f;
        const float v_val = (d < hd) ? __half2float(v_cache[kv_off]) : 0.0f;
        const int buf = iter & 1;

        for (int g = 0; g < gqa; ++g) {
            float prod = q_reg[g] * k_val;
            prod += __shfl_xor(prod, 16, 32);
            prod += __shfl_xor(prod, 8, 32);
            prod += __shfl_xor(prod, 4, 32);
            prod += __shfl_xor(prod, 2, 32);
            prod += __shfl_xor(prod, 1, 32);
            if (lane == 0) s_dots[buf][wave][g] = prod;
        }
        __syncthreads();

        for (int g = 0; g < gqa; ++g) {
            const float logit = (s_dots[buf][0][g] + s_dots[buf][1][g] + s_dots[buf][2][g] + s_dots[buf][3][g]
                               + s_dots[buf][4][g] + s_dots[buf][5][g] + s_dots[buf][6][g] + s_dots[buf][7][g]) * scale;
            if (logit > r_max[g]) {
                const float corr = __expf(r_max[g] - logit);
                r_val[g] = r_val[g] * corr + v_val;
                r_denom[g] = r_denom[g] * corr + 1.0f;
                r_max[g] = logit;
            } else {
                const float w = __expf(logit - r_max[g]);
                r_val[g] = __builtin_fmaf(w, v_val, r_val[g]);
                r_denom[g] += w;
            }
        }
    }

    for (int g = 0; g < gqa; ++g) {
        const size_t out_base = ((static_cast<size_t>(m) * num_q_heads + qh_base + g) * num_splits + sp) * (hd + 2);
        if (d < hd) partial_out[out_base + d] = r_val[g];
        if (d == 0) {
            partial_out[out_base + hd] = r_max[g];
            partial_out[out_base + hd + 1] = r_denom[g];
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_split_f16kv_m_f32(
    const float* __restrict__ q_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ partial_out,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int pos0,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride,
    int num_splits
) {
    qsa_attend_split_f16kv_m_core(
        q_m, k_cache, v_cache, sel_positions, partial_out,
        num_q_heads, num_kv_heads, hd, pos0, explicit_sel_len, full_attend, 0, sel_lens, sel_stride, num_splits
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_split_f16kv_m_meta_f32(
    const float* __restrict__ q_m,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ sel_positions,
    float* __restrict__ partial_out,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    const int* __restrict__ step_meta,
    int explicit_sel_len,
    int full_attend,
    const int* __restrict__ sel_lens,
    int sel_stride,
    int num_splits
) {
    qsa_attend_split_f16kv_m_core(
        q_m, k_cache, v_cache, sel_positions, partial_out,
        num_q_heads, num_kv_heads, hd, step_meta[0], explicit_sel_len, full_attend, step_meta[4], sel_lens, sel_stride, num_splits
    );
}

extern "C" __global__ __launch_bounds__(256)
void qsa_attend_split_reduce_m_f32(
    const float* __restrict__ partial_in,
    const float* __restrict__ gate_m,
    float* __restrict__ out_m,
    int num_q_heads,
    int hd,
    int num_splits
) {
    const int h = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (h >= num_q_heads || d >= hd) return;

    const size_t base = (static_cast<size_t>(m) * num_q_heads + h) * num_splits * (hd + 2);
    float m_max = -1e30f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const size_t sp_off = base + static_cast<size_t>(sp) * (hd + 2);
        if (partial_in[sp_off + hd + 1] > 0.0f) {
            const float m_sp = partial_in[sp_off + hd];
            if (m_sp > m_max) m_max = m_sp;
        }
    }
    float denom_sum = 0.0f;
    float val_sum = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        const size_t sp_off = base + static_cast<size_t>(sp) * (hd + 2);
        const float denom_sp = partial_in[sp_off + hd + 1];
        if (denom_sp > 0.0f) {
            const float w = __expf(partial_in[sp_off + hd] - m_max);
            denom_sum += denom_sp * w;
            val_sum = __builtin_fmaf(w, partial_in[sp_off + d], val_sum);
        }
    }
    const size_t q_off = (static_cast<size_t>(m) * num_q_heads + h) * hd + d;
    const float ctx = (denom_sum > 0.0f) ? (val_sum / denom_sum) : 0.0f;
    const float g = __builtin_amdgcn_rcpf(1.0f + __expf(-gate_m[q_off]));
    out_m[q_off] = ctx * g;
}

// MTP pre-FC centered RMSNorm (`1 + w`) for `embed[tok]` (`[D]`) and `H` (`[S*D]`).
// Grid: `(2, 1, 1)`, Block: `(256, 1, 1)`.
__device__ __forceinline__ void mtp_fuse_norm_core(
    const uint16_t* __restrict__ embed_bf16,
    int tok_id,
    const uint16_t* __restrict__ ne_bf16,
    const float* __restrict__ H_in,
    const uint16_t* __restrict__ nh_f16,
    float* __restrict__ e_norm_out,
    float* __restrict__ h_norm_out,
    int D,
    int W,
    float eps
) {
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        const uint16_t* er = embed_bf16 + static_cast<size_t>(tok_id) * D;
        float sq = 0.0f;
        for (int c = tid; c < D; c += 256) {
            const float v = bf16_to_f32(er[c]);
            sq = __builtin_fmaf(v, v, sq);
        }
        const float inv = rsqrtf(block_sum_f32<256>(sq, s_red) / static_cast<float>(D) + eps);
        for (int c = tid; c < D; c += 256) {
            e_norm_out[c] = bf16_to_f32(er[c]) * inv * (1.0f + bf16_to_f32(ne_bf16[c]));
        }
    } else {
        float sq = 0.0f;
        for (int c = tid; c < W; c += 256) {
            const float v = H_in[c];
            sq = __builtin_fmaf(v, v, sq);
        }
        const float inv = rsqrtf(block_sum_f32<256>(sq, s_red) / static_cast<float>(W) + eps);
        for (int c = tid; c < W; c += 256) {
            h_norm_out[c] = H_in[c] * inv * (1.0f + f16_bits_to_f32(nh_f16[c]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void mtp_fuse_norm_f32(
    const uint16_t* __restrict__ embed_bf16,
    int tok_id,
    const uint16_t* __restrict__ ne_bf16,
    const float* __restrict__ H_in,
    const uint16_t* __restrict__ nh_f16,
    float* __restrict__ e_norm_out,
    float* __restrict__ h_norm_out,
    int D,
    int W,
    float eps
) {
    mtp_fuse_norm_core(embed_bf16, tok_id, ne_bf16, H_in, nh_f16, e_norm_out, h_norm_out, D, W, eps);
}

extern "C" __global__ __launch_bounds__(256)
void mtp_fuse_norm_meta_f32(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ mtp_meta,
    const uint16_t* __restrict__ ne_bf16,
    const float* __restrict__ H_in,
    const uint16_t* __restrict__ nh_f16,
    float* __restrict__ e_norm_out,
    float* __restrict__ h_norm_out,
    int D,
    int W,
    float eps
) {
    mtp_fuse_norm_core(embed_bf16, mtp_meta[1], ne_bf16, H_in, nh_f16, e_norm_out, h_norm_out, D, W, eps);
}

// Broadcast-add projected E_p `[D]` to each stream `s` of H_p `[S, D]`. Grid: `((S*D).div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void mtp_add_stream_embed_f32(
    float* __restrict__ H_out,
    const float* __restrict__ H_proj,
    const float* __restrict__ E_proj,
    int D,
    int W
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= W) return;
    H_out[idx] = H_proj[idx] + E_proj[idx % D];
}

// Batched variant for M accepted tokens (`W = S * D`, total = `M * W`).
extern "C" __global__ __launch_bounds__(256)
void mtp_add_stream_embed_m_f32(
    float* __restrict__ H_out,
    const float* __restrict__ H_proj,
    const float* __restrict__ E_proj,
    int D,
    int W,
    int M
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    const int total = M * W;
    if (idx >= total) return;
    const int m = idx / W;
    const int rem = idx - m * W;
    H_out[idx] = H_proj[idx] + E_proj[static_cast<size_t>(m) * D + (rem % D)];
}

// Parallel multi-row argmax partial across all CUs. Grid: `(128, M, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void argmax_partial_m_f32(
    const float* __restrict__ logits_m,
    float* __restrict__ part_vals_m,
    uint32_t* __restrict__ part_ids_m,
    int vocab_size
) {
    __shared__ float w_val[8];
    __shared__ uint32_t w_id[8];
    const int tid = threadIdx.x;
    const int m = static_cast<int>(blockIdx.y);
    const float* logits = logits_m + static_cast<size_t>(m) * vocab_size;
    const int stride = gridDim.x * 256;

    float best_v = -1e38f;
    uint32_t best_i = 0u;
    for (int idx = static_cast<int>(blockIdx.x) * 256 + tid; idx < vocab_size; idx += stride) {
        const float v = logits[idx];
        const uint32_t ui = static_cast<uint32_t>(idx);
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const uint32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        w_val[tid >> 5] = best_v;
        w_id[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = w_val[0];
        uint32_t bi = w_id[0];
        for (int w = 1; w < 8; ++w) {
            if (w_val[w] > bv || (w_val[w] == bv && w_id[w] < bi)) {
                bv = w_val[w];
                bi = w_id[w];
            }
        }
        const int dst = m * 128 + static_cast<int>(blockIdx.x);
        part_vals_m[dst] = bv;
        part_ids_m[dst] = bi;
    }
}

__device__ __forceinline__ uint32_t argmax_reduce_part_row(
    const float* __restrict__ pv,
    const uint32_t* __restrict__ pi,
    float* __restrict__ w_val,
    uint32_t* __restrict__ w_id,
    int tid
) {
    float bv = pv[tid];
    uint32_t bi = pi[tid];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32);
        const uint32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((tid & 31) == 0) {
        w_val[tid >> 5] = bv;
        w_id[tid >> 5] = bi;
    }
    __syncthreads();
    uint32_t gi = w_id[0];
    if (tid == 0) {
        float gv = w_val[0];
        for (int w = 1; w < 4; ++w) {
            if (w_val[w] > gv || (w_val[w] == gv && w_id[w] < gi)) {
                gv = w_val[w];
                gi = w_id[w];
            }
        }
    }
    return gi;
}

// Fast 128-thread greedy speculative verify from `argmax_partial_m_f32` outputs (`< 0.05 ms`).
// Grid: `(1, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void verify_greedy_from_argmax_m(
    const float* __restrict__ part_vals_m,
    const uint32_t* __restrict__ part_ids_m,
    const int* __restrict__ draft_tokens,
    uint32_t* __restrict__ out_accepted_tokens,
    int* __restrict__ out_accept_len,
    int k_len
) {
    __shared__ float w_val[4];
    __shared__ uint32_t w_id[4];
    __shared__ int s_done;
    const int tid = threadIdx.x;
    if (tid == 0) s_done = 0;
    __syncthreads();

    int accepted = 0;
    for (int m = 0; m <= k_len; ++m) {
        const uint32_t gi = argmax_reduce_part_row(
            part_vals_m + static_cast<size_t>(m) * 128,
            part_ids_m + static_cast<size_t>(m) * 128,
            w_val,
            w_id,
            tid
        );
        if (tid == 0) {
            if (m < k_len && static_cast<int>(gi) == draft_tokens[m]) {
                out_accepted_tokens[accepted] = gi;
                accepted++;
            } else {
                out_accepted_tokens[accepted] = gi;
                *out_accept_len = accepted + 1;
                s_done = 1;
            }
        }
        __syncthreads();
        if (s_done != 0) return;
    }
}

// Parallel M-row greedy argmax from `argmax_partial_m_f32` for tree verification (`out[0..M-1]`).
// Grid: `(M, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void argmax_m_from_partial_f32(
    const float* __restrict__ part_vals_m,
    const uint32_t* __restrict__ part_ids_m,
    uint32_t* __restrict__ out_tokens,
    int M
) {
    __shared__ float w_val[4];
    __shared__ uint32_t w_id[4];
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const uint32_t gi = argmax_reduce_part_row(
        part_vals_m + static_cast<size_t>(m) * 128,
        part_ids_m + static_cast<size_t>(m) * 128,
        w_val,
        w_id,
        tid
    );
    if (tid == 0) {
        out_tokens[m] = gi;
    }
}

// Batched split-K Q8_64 GEMV (`M <= 16`) reading Q8 matrix ONCE per MT-token chunk.
// Grid: `(rows.div_ceil(8), split_k, 1)`, Block: `(256, 1, 1)`.
template <int MT>
__device__ __forceinline__ void gemv_q8_64_m_part_core(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m,
    int rows,
    int cols,
    int M
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave_id;
    if (row >= rows) return;

    const int n_groups = cols >> 6;
    const int split_idx = static_cast<int>(blockIdx.y);
    const int split_k = static_cast<int>(gridDim.y);
    const int g_start = (n_groups * split_idx) / split_k;
    const int g_end = (n_groups * (split_idx + 1)) / split_k;
    const int8_t* row_q = w_i8 + static_cast<size_t>(row) * cols;
    const uint16_t* row_sc = w_sc + static_cast<size_t>(row) * n_groups;
    const size_t part_m_stride = static_cast<size_t>(split_k) * rows;

    const int g_in_4 = lane >> 3;
    const int off_in_4 = (lane & 7) * 8;
    const int g_in_2 = lane >> 4;
    const int off_in_g = (lane & 15) * 4;

    for (int m_base = 0; m_base < M; m_base += MT) {
        float acc[MT];
#pragma unroll
        for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

        int g = g_start;
        for (; g + 3 < g_end; g += 4) {
            const int col = (g + g_in_4) * 64 + off_in_4;
            const float sc = f16_bits_to_f32(row_sc[g + g_in_4]);
            const uint2 qw2 = load_nt_u32x2_q4(row_q + col);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m_base + r < M) {
                    const float* x = x_m + static_cast<size_t>(m_base + r) * cols + col;
                    const float4 x0 = *reinterpret_cast<const float4*>(x);
                    const float4 x1 = *reinterpret_cast<const float4*>(x + 4);
                    float p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.x & 0xFFu)), x0.x, 0.0f);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.x >> 8) & 0xFFu)), x0.y, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.x >> 16) & 0xFFu)), x0.z, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.x >> 24)), x0.w, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.y & 0xFFu)), x1.x, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.y >> 8) & 0xFFu)), x1.y, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw2.y >> 16) & 0xFFu)), x1.z, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw2.y >> 24)), x1.w, p);
                    acc[r] = __builtin_fmaf(sc, p, acc[r]);
                }
            }
        }
        for (; g + 1 < g_end; g += 2) {
            const int col = (g + g_in_2) * 64 + off_in_g;
            const float sc = f16_bits_to_f32(row_sc[g + g_in_2]);
            const uint32_t qw = load_nt_u32_q4(row_q + col);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m_base + r < M) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_m + static_cast<size_t>(m_base + r) * cols + col);
                    float p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw & 0xFFu)), xv.x, 0.0f);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw >> 8) & 0xFFu)), xv.y, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((qw >> 16) & 0xFFu)), xv.z, p);
                    p = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(qw >> 24)), xv.w, p);
                    acc[r] = __builtin_fmaf(sc, p, acc[r]);
                }
            }
        }
        if (g < g_end) {
            const int col = g * 64 + lane * 2;
            const float sc = f16_bits_to_f32(row_sc[g]);
            const uint16_t q2 = *reinterpret_cast<const uint16_t*>(row_q + col);
#pragma unroll
            for (int r = 0; r < MT; ++r) {
                if (m_base + r < M) {
                    const float* x = x_m + static_cast<size_t>(m_base + r) * cols + col;
                    float p = static_cast<float>(static_cast<int8_t>(q2 & 0xFFu)) * x[0]
                            + static_cast<float>(static_cast<int8_t>(q2 >> 8)) * x[1];
                    acc[r] = __builtin_fmaf(sc, p, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MT; ++r) {
            if (m_base + r < M) {
                const float v = wave_sum_f32(acc[r]);
                if (lane == 0) {
                    part_out_m[static_cast<size_t>(m_base + r) * part_m_stride + static_cast<size_t>(split_idx) * rows + row] = v;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q8_64_m_part_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m,
    int rows,
    int cols,
    int M
) {
    gemv_q8_64_m_part_core<4>(w_i8, w_sc, x_m, part_out_m, rows, cols, M);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q8_64_m8_part_f32(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ w_sc,
    const float* __restrict__ x_m,
    float* __restrict__ part_out_m,
    int rows,
    int cols,
    int M
) {
    gemv_q8_64_m_part_core<8>(w_i8, w_sc, x_m, part_out_m, rows, cols, M);
}

// Batched MTP pre-FC centered RMSNorm (`1 + w`) for `M` accepted tokens.
// Grid: `(2, M, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void mtp_fuse_norm_m_f32(
    const uint16_t* __restrict__ embed_bf16,
    const int* __restrict__ tok_ids,
    const uint16_t* __restrict__ ne_bf16,
    const float* __restrict__ H_in_m,
    const uint16_t* __restrict__ nh_f16,
    float* __restrict__ e_norm_m,
    float* __restrict__ h_norm_m,
    int D,
    int W,
    float eps
) {
    const int m = static_cast<int>(blockIdx.y);
    mtp_fuse_norm_core(
        embed_bf16,
        tok_ids[m],
        ne_bf16,
        H_in_m + static_cast<size_t>(m) * W,
        nh_f16,
        e_norm_m + static_cast<size_t>(m) * D,
        h_norm_m + static_cast<size_t>(m) * W,
        D,
        W,
        eps
    );
}

// Advance MTP step on device without host sync: saves argmax token to `draft_out[step]` and updates `mtp_meta[0..1]`.
extern "C" __global__ __launch_bounds__(32)
void mtp_advance_meta_f32(
    int* __restrict__ mtp_meta,
    const uint32_t* __restrict__ argmax_pair,
    uint32_t* __restrict__ draft_out,
    int step,
    int next_pos
) {
    if (threadIdx.x == 0) {
        const uint32_t tok = argmax_pair[0];
        draft_out[step] = tok;
        mtp_meta[0] = next_pos;
        mtp_meta[1] = static_cast<int>(tok);
    }
}

// Fast full-vocab Lloyd-Max Q2_128 GEMV for MTP drafting (`xh_f16` in H128_in space).
// Grid: `(rows.div_ceil(8), 1, 1)`, Block: `(256, 1, 1)` (1 wave = 1 vocab row).
extern "C" __global__ __launch_bounds__(256)
void gemv_q2_128_lmhead_f32(
    const uint32_t* __restrict__ w_q2,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ xh_f16,
    float* __restrict__ y_out,
    int rows,
    int cols
) {
    __shared__ uint32_t s_lut[16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        constexpr float kCode[4] = {-1.510f, -0.453f, 0.453f, 1.510f};
        const __half2 h2 = __halves2half2(__float2half_rn(kCode[tid & 3]), __float2half_rn(kCode[tid >> 2]));
        s_lut[tid] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    __syncthreads();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= rows) return;

    const int n_words = cols >> 4;
    const int n_groups = cols >> 7;
    const uint32_t* row_q = w_q2 + static_cast<size_t>(row) * n_words;
    const uint16_t* row_sc = w_sc + static_cast<size_t>(row) * n_groups;
    const __half2* xh2 = reinterpret_cast<const __half2*>(xh_f16);
    typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

    auto lut_h2 = [&](uint32_t idx) -> h2_t {
        const uint32_t u = s_lut[idx & 15u];
        return *reinterpret_cast<const h2_t*>(&u);
    };

    float acc = 0.0f;
    int g0 = 0;
    for (; g0 + 3 < n_groups; g0 += 4) {
        const uint32_t w = load_nt_u32_q4(row_q + (g0 << 3) + lane);
        const int grp = g0 + (lane >> 3);
        const float sc = f16_bits_to_f32(row_sc[grp]);
        const h2_t* x = reinterpret_cast<const h2_t*>(xh2 + (g0 << 6) + (lane << 3));
        float p = __builtin_amdgcn_fdot2(lut_h2(w), x[0], 0.0f, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 4), x[1], p, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 8), x[2], p, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 12), x[3], p, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 16), x[4], p, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 20), x[5], p, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 24), x[6], p, false);
        p = __builtin_amdgcn_fdot2(lut_h2(w >> 28), x[7], p, false);
        acc = __builtin_fmaf(sc, p, acc);
    }
    for (; g0 < n_groups; ++g0) {
        const int l8 = lane & 7;
        float p = 0.0f;
        if (lane < 8) {
            const uint32_t w = row_q[(g0 << 3) + l8];
            const h2_t* x = reinterpret_cast<const h2_t*>(xh2 + (g0 << 6) + (l8 << 3));
            p = __builtin_amdgcn_fdot2(lut_h2(w), x[0], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 4), x[1], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 8), x[2], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 12), x[3], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 16), x[4], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 20), x[5], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 24), x[6], p, false);
            p = __builtin_amdgcn_fdot2(lut_h2(w >> 28), x[7], p, false);
        }
        const float sc = f16_bits_to_f32(row_sc[g0]);
        acc = __builtin_fmaf(sc, p, acc);
    }
    const float sum = wave_sum_f32(acc);
    if (lane == 0) {
        y_out[row] = sum;
    }
}

template <int kM>
__device__ __forceinline__ void gemv_q2_128_lmhead_m_impl(
    const uint32_t* __restrict__ w_q2,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ xh_f16,
    float* __restrict__ y_out,
    int rows,
    int cols
) {
    __shared__ uint32_t s_lut[16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
        constexpr float kCode[4] = {-1.510f, -0.453f, 0.453f, 1.510f};
        const __half2 h2 = __halves2half2(__float2half_rn(kCode[tid & 3]), __float2half_rn(kCode[tid >> 2]));
        s_lut[tid] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    __syncthreads();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= rows) return;

    const int n_words = cols >> 4;
    const int n_groups = cols >> 7;
    const size_t x_stride_h2 = static_cast<size_t>(cols >> 1);
    const uint32_t* row_q = w_q2 + static_cast<size_t>(row) * n_words;
    const uint16_t* row_sc = w_sc + static_cast<size_t>(row) * n_groups;
    const __half2* xh2 = reinterpret_cast<const __half2*>(xh_f16);
    typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

    auto lut_h2 = [&](uint32_t idx) -> h2_t {
        const uint32_t u = s_lut[idx & 15u];
        return *reinterpret_cast<const h2_t*>(&u);
    };

    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        acc[m] = 0.0f;
    }

    int g0 = 0;
    for (; g0 + 3 < n_groups; g0 += 4) {
        const uint32_t w = load_nt_u32_q4(row_q + (g0 << 3) + lane);
        const int grp = g0 + (lane >> 3);
        const float sc = f16_bits_to_f32(row_sc[grp]);
        const h2_t d0 = lut_h2(w);
        const h2_t d1 = lut_h2(w >> 4);
        const h2_t d2 = lut_h2(w >> 8);
        const h2_t d3 = lut_h2(w >> 12);
        const h2_t d4 = lut_h2(w >> 16);
        const h2_t d5 = lut_h2(w >> 20);
        const h2_t d6 = lut_h2(w >> 24);
        const h2_t d7 = lut_h2(w >> 28);
        const size_t x_off = (static_cast<size_t>(g0) << 6) + (static_cast<size_t>(lane) << 3);
#pragma unroll
        for (int m = 0; m < kM; ++m) {
            const h2_t* x = reinterpret_cast<const h2_t*>(xh2 + static_cast<size_t>(m) * x_stride_h2 + x_off);
            float p = __builtin_amdgcn_fdot2(d0, x[0], 0.0f, false);
            p = __builtin_amdgcn_fdot2(d1, x[1], p, false);
            p = __builtin_amdgcn_fdot2(d2, x[2], p, false);
            p = __builtin_amdgcn_fdot2(d3, x[3], p, false);
            p = __builtin_amdgcn_fdot2(d4, x[4], p, false);
            p = __builtin_amdgcn_fdot2(d5, x[5], p, false);
            p = __builtin_amdgcn_fdot2(d6, x[6], p, false);
            p = __builtin_amdgcn_fdot2(d7, x[7], p, false);
            acc[m] = __builtin_fmaf(sc, p, acc[m]);
        }
    }
    for (; g0 < n_groups; ++g0) {
        const int l8 = lane & 7;
        float p_m[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
            p_m[m] = 0.0f;
        }
        if (lane < 8) {
            const uint32_t w = row_q[(g0 << 3) + l8];
            const h2_t d0 = lut_h2(w);
            const h2_t d1 = lut_h2(w >> 4);
            const h2_t d2 = lut_h2(w >> 8);
            const h2_t d3 = lut_h2(w >> 12);
            const h2_t d4 = lut_h2(w >> 16);
            const h2_t d5 = lut_h2(w >> 20);
            const h2_t d6 = lut_h2(w >> 24);
            const h2_t d7 = lut_h2(w >> 28);
            const size_t x_off = (static_cast<size_t>(g0) << 6) + (static_cast<size_t>(l8) << 3);
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                const h2_t* x = reinterpret_cast<const h2_t*>(xh2 + static_cast<size_t>(m) * x_stride_h2 + x_off);
                float p = __builtin_amdgcn_fdot2(d0, x[0], 0.0f, false);
                p = __builtin_amdgcn_fdot2(d1, x[1], p, false);
                p = __builtin_amdgcn_fdot2(d2, x[2], p, false);
                p = __builtin_amdgcn_fdot2(d3, x[3], p, false);
                p = __builtin_amdgcn_fdot2(d4, x[4], p, false);
                p = __builtin_amdgcn_fdot2(d5, x[5], p, false);
                p = __builtin_amdgcn_fdot2(d6, x[6], p, false);
                p = __builtin_amdgcn_fdot2(d7, x[7], p, false);
                p_m[m] = p;
            }
        }
        const float sc = f16_bits_to_f32(row_sc[g0]);
#pragma unroll
        for (int m = 0; m < kM; ++m) {
            acc[m] = __builtin_fmaf(sc, p_m[m], acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const float sum = wave_sum_f32(acc[m]);
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * rows + row] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q2_128_lmhead_m_f32(
    const uint32_t* __restrict__ w_q2,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ xh_f16,
    float* __restrict__ y_out,
    int rows,
    int cols,
    int m_toks
) {
    switch (m_toks) {
        case 1: gemv_q2_128_lmhead_m_impl<1>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 2: gemv_q2_128_lmhead_m_impl<2>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 3: gemv_q2_128_lmhead_m_impl<3>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 4: gemv_q2_128_lmhead_m_impl<4>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 5: gemv_q2_128_lmhead_m_impl<5>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 6: gemv_q2_128_lmhead_m_impl<6>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 7: gemv_q2_128_lmhead_m_impl<7>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        case 8: gemv_q2_128_lmhead_m_impl<8>(w_q2, w_sc, xh_f16, y_out, rows, cols); break;
        default: break;
    }
}

template <int kM>
__device__ __forceinline__ void gemv_f16_f16in_m_impl(
    const __half* __restrict__ w_f16,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= out_dim) return;

    typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
    const __half* w_row = w_f16 + static_cast<size_t>(row) * in_dim;
    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        acc[m] = 0.0f;
    }

    for (int k = lane * 8; k + 7 < in_dim; k += 256) {
        const uint4 wv = load_nt_u32x4(w_row + k);
        const h2_t* w = reinterpret_cast<const h2_t*>(&wv);
#pragma unroll
        for (int m = 0; m < kM; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(
                x_f16 + static_cast<size_t>(m) * in_dim + k
            );
            const h2_t* x = reinterpret_cast<const h2_t*>(&xv);
            acc[m] = __builtin_amdgcn_fdot2(w[0], x[0], acc[m], false);
            acc[m] = __builtin_amdgcn_fdot2(w[1], x[1], acc[m], false);
            acc[m] = __builtin_amdgcn_fdot2(w[2], x[2], acc[m], false);
            acc[m] = __builtin_amdgcn_fdot2(w[3], x[3], acc[m], false);
        }
    }

#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const float sum = wave_sum_f32(acc[m]);
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * out_dim + row] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_f16_f16in_m8_f32(
    const __half* __restrict__ w_f16,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim,
    int m_toks
) {
    switch (m_toks) {
        case 1: gemv_f16_f16in_m_impl<1>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 2: gemv_f16_f16in_m_impl<2>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 3: gemv_f16_f16in_m_impl<3>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 4: gemv_f16_f16in_m_impl<4>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 5: gemv_f16_f16in_m_impl<5>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 6: gemv_f16_f16in_m_impl<6>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 7: gemv_f16_f16in_m_impl<7>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        case 8: gemv_f16_f16in_m_impl<8>(w_f16, x_f16, y_out, out_dim, in_dim); break;
        default: break;
    }
}

template <int kM>
__device__ __forceinline__ void gemv_q8_64_f16in_m_impl(
    const uint8_t* __restrict__ w_u8,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= out_dim) return;

    const uint8_t* w_row = w_u8 + static_cast<size_t>(row) * in_dim;
    const uint16_t* sc_row = w_sc + static_cast<size_t>(row) * (in_dim >> 6);
    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        acc[m] = 0.0f;
    }

    if (in_dim >= 512) {
        const int col0 = lane * 16;
        uint16_t sc_cur = sc_row[lane >> 2];
        uint4 w4_cur = load_nt_u32x4_q4(w_row + col0);
        for (int c0 = 0; c0 + 511 < in_dim; c0 += 512) {
            const int col = c0 + col0;
            f16x2 a0, b0, a1, b1, a2, b2, a3, b3;
            hc8_dequant4_f16x2(w4_cur.x, sc_cur, a0, b0);
            hc8_dequant4_f16x2(w4_cur.y, sc_cur, a1, b1);
            hc8_dequant4_f16x2(w4_cur.z, sc_cur, a2, b2);
            hc8_dequant4_f16x2(w4_cur.w, sc_cur, a3, b3);
            uint16_t sc_next = 0;
            uint4 w4_next = make_uint4(0, 0, 0, 0);
            const int c1 = c0 + 512;
            if (c1 + 511 < in_dim) {
                sc_next = sc_row[(c1 >> 6) + (lane >> 2)];
                w4_next = load_nt_u32x4_q4(w_row + c1 + col0);
            }
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                const uint4 xv0 = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(m) * in_dim + col
                );
                const uint4 xv1 = *reinterpret_cast<const uint4*>(
                    x_f16 + static_cast<size_t>(m) * in_dim + col + 8
                );
#if defined(__AMDGCN__)
                acc[m] = __builtin_amdgcn_fdot2(a0, *reinterpret_cast<const f16x2*>(&xv0.x), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b0, *reinterpret_cast<const f16x2*>(&xv0.y), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(a1, *reinterpret_cast<const f16x2*>(&xv0.z), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b1, *reinterpret_cast<const f16x2*>(&xv0.w), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(a2, *reinterpret_cast<const f16x2*>(&xv1.x), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b2, *reinterpret_cast<const f16x2*>(&xv1.y), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(a3, *reinterpret_cast<const f16x2*>(&xv1.z), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b3, *reinterpret_cast<const f16x2*>(&xv1.w), acc[m], false);
                if constexpr (kM <= 8) {
                    if ((m & 1) == 1) {
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
#else
                const f16x2* x0 = reinterpret_cast<const f16x2*>(&xv0);
                const f16x2* x1 = reinterpret_cast<const f16x2*>(&xv1);
                acc[m] += static_cast<float>(a0[0]) * static_cast<float>(x0[0][0]) + static_cast<float>(a0[1]) * static_cast<float>(x0[0][1]);
                acc[m] += static_cast<float>(b0[0]) * static_cast<float>(x0[1][0]) + static_cast<float>(b0[1]) * static_cast<float>(x0[1][1]);
                acc[m] += static_cast<float>(a1[0]) * static_cast<float>(x0[2][0]) + static_cast<float>(a1[1]) * static_cast<float>(x0[2][1]);
                acc[m] += static_cast<float>(b1[0]) * static_cast<float>(x0[3][0]) + static_cast<float>(b1[1]) * static_cast<float>(x0[3][1]);
                acc[m] += static_cast<float>(a2[0]) * static_cast<float>(x1[0][0]) + static_cast<float>(a2[1]) * static_cast<float>(x1[0][1]);
                acc[m] += static_cast<float>(b2[0]) * static_cast<float>(x1[1][0]) + static_cast<float>(b2[1]) * static_cast<float>(x1[1][1]);
                acc[m] += static_cast<float>(a3[0]) * static_cast<float>(x1[2][0]) + static_cast<float>(a3[1]) * static_cast<float>(x1[2][1]);
                acc[m] += static_cast<float>(b3[0]) * static_cast<float>(x1[3][0]) + static_cast<float>(b3[1]) * static_cast<float>(x1[3][1]);
#endif
            }
            sc_cur = sc_next;
            w4_cur = w4_next;
        }
    }

#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const float sum = wave_sum_f32(acc[m]);
        if (lane == 0) {
            y_out[static_cast<size_t>(m) * out_dim + row] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q8_64_f16in_m8_f32(
    const uint8_t* __restrict__ w_u8,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim,
    int m_toks
) {
    switch (m_toks) {
        case 1: gemv_q8_64_f16in_m_impl<1>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 2: gemv_q8_64_f16in_m_impl<2>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 3: gemv_q8_64_f16in_m_impl<3>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 4: gemv_q8_64_f16in_m_impl<4>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 5: gemv_q8_64_f16in_m_impl<5>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 6: gemv_q8_64_f16in_m_impl<6>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 7: gemv_q8_64_f16in_m_impl<7>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
        default: gemv_q8_64_f16in_m_impl<8>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim); break;
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q8_64_f16in_m16_f32(
    const uint8_t* __restrict__ w_u8,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q8_64_f16in_m_impl<16>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q8_64_f16in_b8_f32(
    const uint8_t* __restrict__ w_u8,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q8_64_f16in_m_impl<8>(w_u8, w_sc, x_f16, y_out, out_dim, in_dim);
}

template <int kM>
__device__ __forceinline__ void gemv_q4_64_f16in_m_impl(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    constexpr int kLdsM = (kM <= 8) ? kM : 1;
    __shared__ __half s_x[kLdsM][512];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + wave;
    const bool row_live = (row < out_dim);

    const uint8_t* w_row = w_u4 + static_cast<size_t>(row_live ? row : 0) * (in_dim >> 1);
    const uint16_t* sc_row = w_sc + static_cast<size_t>(row_live ? row : 0) * (in_dim >> 6);
    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        acc[m] = 0.0f;
    }

    if (in_dim >= 512) {
        const int col0 = lane * 16;
        uint16_t sc_cur = row_live ? sc_row[lane >> 2] : 0u;
        uint2 w2_cur = row_live ? load_nt_u32x2_q4(w_row + (col0 >> 1)) : make_uint2(0, 0);
        for (int c0 = 0; c0 + 511 < in_dim; c0 += 512) {
            if constexpr (kM <= 8) {
                if (c0 > 0) __syncthreads();
                for (int idx = tid; idx < kM * 64; idx += 256) {
                    const int xm = idx >> 6;
                    const int xk8 = idx & 63;
                    *reinterpret_cast<uint4*>(&s_x[xm][xk8 * 8]) = *reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(xm) * in_dim + c0 + xk8 * 8
                    );
                }
                __syncthreads();
            }
            const int col = c0 + col0;
            f16x2 a0, b0, a1, b1, a2, b2, a3, b3;
            hc4_dequant4_f16x2(w2_cur.x, sc_cur, a0, b0, a1, b1);
            hc4_dequant4_f16x2(w2_cur.y, sc_cur, a2, b2, a3, b3);
            uint16_t sc_next = 0;
            uint2 w2_next = make_uint2(0, 0);
            const int c1 = c0 + 512;
            if (row_live && c1 + 511 < in_dim) {
                sc_next = sc_row[(c1 >> 6) + (lane >> 2)];
                w2_next = load_nt_u32x2_q4(w_row + ((c1 + col0) >> 1));
            }
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                const __half* xp = (kM <= 8) ? &s_x[m][col0] : (x_f16 + static_cast<size_t>(m) * in_dim + col);
                const uint4 xv0 = *reinterpret_cast<const uint4*>(xp);
                const uint4 xv1 = *reinterpret_cast<const uint4*>(xp + 8);
#if defined(__AMDGCN__)
                acc[m] = __builtin_amdgcn_fdot2(a0, *reinterpret_cast<const f16x2*>(&xv0.x), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b0, *reinterpret_cast<const f16x2*>(&xv0.y), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(a1, *reinterpret_cast<const f16x2*>(&xv0.z), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b1, *reinterpret_cast<const f16x2*>(&xv0.w), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(a2, *reinterpret_cast<const f16x2*>(&xv1.x), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b2, *reinterpret_cast<const f16x2*>(&xv1.y), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(a3, *reinterpret_cast<const f16x2*>(&xv1.z), acc[m], false);
                acc[m] = __builtin_amdgcn_fdot2(b3, *reinterpret_cast<const f16x2*>(&xv1.w), acc[m], false);
                if constexpr (kM <= 12) {
                    if ((m & 1) == 1) {
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
#else
                const f16x2* x0 = reinterpret_cast<const f16x2*>(&xv0);
                const f16x2* x1 = reinterpret_cast<const f16x2*>(&xv1);
                acc[m] += static_cast<float>(a0[0]) * static_cast<float>(x0[0][0]) + static_cast<float>(a0[1]) * static_cast<float>(x0[0][1]);
                acc[m] += static_cast<float>(b0[0]) * static_cast<float>(x0[1][0]) + static_cast<float>(b0[1]) * static_cast<float>(x0[1][1]);
                acc[m] += static_cast<float>(a1[0]) * static_cast<float>(x0[2][0]) + static_cast<float>(a1[1]) * static_cast<float>(x0[2][1]);
                acc[m] += static_cast<float>(b1[0]) * static_cast<float>(x0[3][0]) + static_cast<float>(b1[1]) * static_cast<float>(x0[3][1]);
                acc[m] += static_cast<float>(a2[0]) * static_cast<float>(x1[0][0]) + static_cast<float>(a2[1]) * static_cast<float>(x1[0][1]);
                acc[m] += static_cast<float>(b2[0]) * static_cast<float>(x1[1][0]) + static_cast<float>(b2[1]) * static_cast<float>(x1[1][1]);
                acc[m] += static_cast<float>(a3[0]) * static_cast<float>(x1[2][0]) + static_cast<float>(a3[1]) * static_cast<float>(x1[2][1]);
                acc[m] += static_cast<float>(b3[0]) * static_cast<float>(x1[3][0]) + static_cast<float>(b3[1]) * static_cast<float>(x1[3][1]);
#endif
            }
            sc_cur = sc_next;
            w2_cur = w2_next;
        }
    }

#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const float sum = wave_sum_f32(acc[m]);
        if (row_live && lane == 0) {
            y_out[static_cast<size_t>(m) * out_dim + row] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m1_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<1>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m2_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<2>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m3_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<3>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m4_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<4>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m5_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<5>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m6_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<6>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m7_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<7>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m8_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim,
    int m_toks
) {
    switch (m_toks) {
        case 1: gemv_q4_64_f16in_m_impl<1>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 2: gemv_q4_64_f16in_m_impl<2>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 3: gemv_q4_64_f16in_m_impl<3>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 4: gemv_q4_64_f16in_m_impl<4>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 5: gemv_q4_64_f16in_m_impl<5>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 6: gemv_q4_64_f16in_m_impl<6>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 7: gemv_q4_64_f16in_m_impl<7>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        case 8: gemv_q4_64_f16in_m_impl<8>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim); break;
        default: break;
    }
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m16_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<16>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_b8_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<8>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m10_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<10>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void gemv_q4_64_f16in_m12_f32(
    const uint8_t* __restrict__ w_u4,
    const uint16_t* __restrict__ w_sc,
    const __half* __restrict__ x_f16,
    float* __restrict__ y_out,
    int out_dim,
    int in_dim
) {
    gemv_q4_64_f16in_m_impl<12>(w_u4, w_sc, x_f16, y_out, out_dim, in_dim);
}

// Select top-8 128-token blocks from coarse Q2 logits (up to 2048 blocks = 262144 vocab rows).
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void q2_block_top8_f32(
    const float* __restrict__ logits,
    int n_blocks,
    int* __restrict__ top8_blocks
) {
    __shared__ float s_bmax[2048];
    __shared__ uint8_t s_taken[2048];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nb = (n_blocks < 2048) ? n_blocks : 2048;

    for (int b = wave; b < nb; b += 8) {
        const float4 v = *reinterpret_cast<const float4*>(logits + static_cast<size_t>(b) * 128 + lane * 4);
        float mx = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor(mx, off, 32));
        }
        if (lane == 0) {
            s_bmax[b] = mx;
            s_taken[b] = 0u;
        }
    }
    __syncthreads();

    if (wave == 0) {
        for (int slot = 0; slot < 8; ++slot) {
            float bv = -1e38f;
            int bi = -1;
            for (int b = lane; b < nb; b += 32) {
                if (!s_taken[b]) {
                    const float val = s_bmax[b];
                    if (bi < 0 || val > bv || (val == bv && b < bi)) {
                        bv = val;
                        bi = b;
                    }
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off, 32);
                const int oi = __shfl_xor(bi, off, 32);
                if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                top8_blocks[slot] = bi;
                if (bi >= 0) s_taken[bi] = 1u;
            }
            __syncwarp();
        }
    }
}

__device__ __forceinline__ void lds_barrier_only() {
#if defined(__AMDGCN__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float wave_sum_block128_order_f32(
    float e0,
    float e1,
    float e2,
    float e3
) {
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        e0 += __shfl_xor(e0, off, 32);
        e1 += __shfl_xor(e1, off, 32);
        e2 += __shfl_xor(e2, off, 32);
        e3 += __shfl_xor(e3, off, 32);
    }
    const float c = (e0 + e2) + (e1 + e3);
    const float c0 = __shfl(c, 0, 32);
    const float c1 = __shfl(c, 8, 32);
    const float c2 = __shfl(c, 16, 32);
    const float c3 = __shfl(c, 24, 32);
    float total = c0 + c1;
    total += c2;
    total += c3;
    return total;
}

template <int StateFmt>
__device__ __forceinline__ void gdn_verify_fused_load_col(
    const void* __restrict__ state_ptr,
    float (&S)[128],
    int h,
    int j,
    bool nontemporal
) {
    if constexpr (StateFmt == 2) {
        const uint4* p = reinterpret_cast<const uint4*>(state_ptr) + static_cast<size_t>(h) * 16 * 128 + j;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const uint4* addr = p + static_cast<size_t>(g) * 128;
            const uint4 v = nontemporal ? load_nt_u32x4(addr) : *addr;
            unpack_bf16x8(v, &S[g * 8]);
            if ((g & 3) == 3) {
                __asm__ volatile("" ::: "memory");
            }
        }
    } else if constexpr (StateFmt == 1) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(state_ptr) + static_cast<size_t>(h) * 128 * 128 + j;
#pragma unroll
        for (int r = 0; r < 128; ++r) {
            const uint16_t* addr = p + static_cast<size_t>(r) * 128;
#if defined(__AMDGCN__)
            const uint16_t bits = nontemporal ? __builtin_nontemporal_load(addr) : *addr;
#else
            (void)nontemporal;
            const uint16_t bits = *addr;
#endif
            S[r] = f16_bits_to_f32(bits);
            if ((r & 3) == 3) {
                __asm__ volatile("" ::: "memory");
            }
        }
    } else {
        const float* p = reinterpret_cast<const float*>(state_ptr) + static_cast<size_t>(h) * 128 * 128 + j;
#pragma unroll
        for (int r = 0; r < 128; ++r) {
            const float* addr = p + static_cast<size_t>(r) * 128;
#if defined(__AMDGCN__)
            S[r] = nontemporal ? __builtin_nontemporal_load(addr) : *addr;
#else
            (void)nontemporal;
            S[r] = *addr;
#endif
            if ((r & 15) == 15) {
                __asm__ volatile("" ::: "memory");
            }
        }
    }
}

template <int StateFmt>
__device__ __forceinline__ void gdn_verify_fused_store_col(
    void* __restrict__ state_ptr,
    const float (&S)[128],
    int h,
    int j,
    bool nontemporal
) {
    if constexpr (StateFmt == 2) {
        uint4* p = reinterpret_cast<uint4*>(state_ptr) + static_cast<size_t>(h) * 16 * 128 + j;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            uint4* addr = p + static_cast<size_t>(g) * 128;
            const uint4 v = pack_bf16x8(&S[g * 8]);
            if (nontemporal) {
                store_nt_u32x4(addr, v);
            } else {
                *addr = v;
            }
            if ((g & 3) == 3) {
                __asm__ volatile("" ::: "memory");
            }
        }
    } else if constexpr (StateFmt == 1) {
        uint16_t* p = reinterpret_cast<uint16_t*>(state_ptr) + static_cast<size_t>(h) * 128 * 128 + j;
#pragma unroll
        for (int r = 0; r < 128; ++r) {
            const __half hv = __float2half_rn(S[r]);
            const uint16_t bits = *reinterpret_cast<const uint16_t*>(&hv);
            uint16_t* addr = p + static_cast<size_t>(r) * 128;
#if defined(__AMDGCN__)
            if (nontemporal) {
                __builtin_nontemporal_store(bits, addr);
            } else {
                *addr = bits;
            }
#else
            (void)nontemporal;
            *addr = bits;
#endif
            if ((r & 3) == 3) {
                __asm__ volatile("" ::: "memory");
            }
        }
    } else {
        float* p = reinterpret_cast<float*>(state_ptr) + static_cast<size_t>(h) * 128 * 128 + j;
#pragma unroll
        for (int r = 0; r < 128; ++r) {
            float* addr = p + static_cast<size_t>(r) * 128;
#if defined(__AMDGCN__)
            if (nontemporal) {
                __builtin_nontemporal_store(S[r], addr);
            } else {
                *addr = S[r];
            }
#else
            (void)nontemporal;
            *addr = S[r];
#endif
            if ((r & 15) == 15) {
                __asm__ volatile("" ::: "memory");
            }
        }
    }
}

template <int StateFmt, int WavesTotal = 4>
__device__ __forceinline__ void gdn_verify_phase_a_128t(
    const float* __restrict__ raw_qkv_m,
    const float* __restrict__ x_m,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    float* __restrict__ pending_bank_base,
    int h,
    int tid,
    int wave,
    int lane,
    int hidden,
    int k_heads,
    int v_heads,
    int pos0,
    int pn,
    int pn_start,
    int prev_b,
    int branch_start,
    int M,
    float eps,
    float (&s_k)[16][128],
    float (&s_v)[16][128],
    float (&s_q)[8][128],
    float (&s_dec)[16][2],
    float (&s_ab)[8][2][8]
) {
    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const size_t bank_stride = static_cast<size_t>(8) * v_heads * 260;

    for (int k = 0; k < pn; ++k) {
        const int src_m = (pn_start > 0 && k > 0) ? (pn_start + k - 1) : k;
        const float* pslot = pending_bank_base + static_cast<size_t>(prev_b) * bank_stride
            + (static_cast<size_t>(src_m) * v_heads + h) * 260;
        s_k[k][tid] = pslot[tid];
        s_v[k][tid] = pslot[128 + tid];
        if (tid < 2) s_dec[k][tid] = pslot[256 + tid];
    }
    if (M > 0) {
        if (wave < 3) {
            const int ch0 = (wave == 0)
                ? (kh * 128 + lane * 4)
                : (wave == 1)
                    ? (qk_dim + kh * 128 + lane * 4)
                    : (2 * qk_dim + h * 128 + lane * 4);
            const int s0 = pos0 % 3;
            const int s1 = (pos0 + 1) % 3;
            const int s2 = (pos0 + 2) % 3;
            float h0[4], h1[4], h2[4];
            float h0_0[4] = {}, h1_0[4] = {}, h2_0[4] = {};
            float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = ch0 + i;
                h0[i] = conv_hist_active[static_cast<size_t>(s0) * qkv_stride + c];
                h1[i] = conv_hist_active[static_cast<size_t>(s1) * qkv_stride + c];
                h2[i] = conv_hist_active[static_cast<size_t>(s2) * qkv_stride + c];
                const uint16_t* cw = conv_w_bf16 + static_cast<size_t>(c) * 4;
                w0[i] = bf16_to_f32(cw[0]);
                w1[i] = bf16_to_f32(cw[1]);
                w2[i] = bf16_to_f32(cw[2]);
                w3[i] = bf16_to_f32(cw[3]);
            }
            for (int m = 0; m < M; ++m) {
                if (branch_start > 0 && m == branch_start) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h0[i] = h0_0[i];
                        h1[i] = h1_0[i];
                        h2[i] = h2_0[i];
                    }
                }
                const float4 h3 = *reinterpret_cast<const float4*>(raw_qkv_m + static_cast<size_t>(m) * qkv_stride + ch0);
                const float r3[4] = {h3.x, h3.y, h3.z, h3.w};
                float val[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float sum = w0[i] * h0[i];
                    sum = __builtin_fmaf(w1[i], h1[i], sum);
                    sum = __builtin_fmaf(w2[i], h2[i], sum);
                    sum = __builtin_fmaf(w3[i], r3[i], sum);
                    val[i] = sum * __builtin_amdgcn_rcpf(1.0f + __expf(-sum));
                    h0[i] = h1[i];
                    h1[i] = h2[i];
                    h2[i] = r3[i];
                }
                if (branch_start > 0 && m == 0) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        h0_0[i] = h0[i];
                        h1_0[i] = h1[i];
                        h2_0[i] = h2[i];
                    }
                }
                if (wave == 0) {
                    const float q_sq = wave_sum_block128_order_f32(
                        val[0] * val[0], val[1] * val[1], val[2] * val[2], val[3] * val[3]
                    );
                    const float inv_q = rsqrtf(q_sq + eps) * 0.088388347648f;
                    *reinterpret_cast<float4*>(s_q[m] + lane * 4) = make_float4(
                        val[0] * inv_q, val[1] * inv_q, val[2] * inv_q, val[3] * inv_q
                    );
                } else if (wave == 1) {
                    const float k_sq = wave_sum_block128_order_f32(
                        val[0] * val[0], val[1] * val[1], val[2] * val[2], val[3] * val[3]
                    );
                    const float inv_k = rsqrtf(k_sq + eps);
                    *reinterpret_cast<float4*>(s_k[pn + m] + lane * 4) = make_float4(
                        val[0] * inv_k, val[1] * inv_k, val[2] * inv_k, val[3] * inv_k
                    );
                } else {
                    *reinterpret_cast<float4*>(s_v[pn + m] + lane * 4) = make_float4(
                        val[0], val[1], val[2], val[3]
                    );
                }
            }
        }
        const uint16_t* w_a = in_proj_ab_f16 + static_cast<size_t>(h) * hidden;
        const uint16_t* w_b = in_proj_ab_f16 + static_cast<size_t>(v_heads + h) * hidden;
        const int n_blk = hidden >> 3;
        for (int pass = 0; pass < 2; ++pass) {
            const int sp = wave + pass * 4;
            const int c_blk_start = ((n_blk * sp) / 8) * 8;
            const int c_blk_end = ((n_blk * (sp + 1)) / 8) * 8;
            float acc_a[8] = {};
            float acc_b[8] = {};
            for (int c = c_blk_start + lane * 8; c + 7 < c_blk_end; c += 256) {
                const uint4 wa = *reinterpret_cast<const uint4*>(w_a + c);
                const uint4 wb = *reinterpret_cast<const uint4*>(w_b + c);
                for (int m = 0; m < M; ++m) {
                    const float* xm = x_m + static_cast<size_t>(m) * hidden + c;
                    const float4 x0 = *reinterpret_cast<const float4*>(xm);
                    const float4 x1 = *reinterpret_cast<const float4*>(xm + 4);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.x & 0xFFFFu), x0.x, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.x >> 16), x0.y, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.y & 0xFFFFu), x0.z, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.y >> 16), x0.w, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.z & 0xFFFFu), x1.x, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.z >> 16), x1.y, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.w & 0xFFFFu), x1.z, acc_a[m]);
                    acc_a[m] = __builtin_fmaf(f16_bits_to_f32(wa.w >> 16), x1.w, acc_a[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.x & 0xFFFFu), x0.x, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.x >> 16), x0.y, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.y & 0xFFFFu), x0.z, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.y >> 16), x0.w, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.z & 0xFFFFu), x1.x, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.z >> 16), x1.y, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.w & 0xFFFFu), x1.z, acc_b[m]);
                    acc_b[m] = __builtin_fmaf(f16_bits_to_f32(wb.w >> 16), x1.w, acc_b[m]);
                }
            }
            for (int m = 0; m < M; ++m) {
                const float a_part = wave_sum_f32(acc_a[m]);
                const float b_part = wave_sum_f32(acc_b[m]);
                if (lane == 0) {
                    s_ab[sp][0][m] = a_part;
                    s_ab[sp][1][m] = b_part;
                }
            }
        }
    }
}

template <int StateFmt>
__device__ __forceinline__ void gdn_verify_phase_b_col(
    void* __restrict__ state_active,
    void* __restrict__ state_fork,
    float (&S)[128],
    int h,
    int j,
    int pn,
    int branch_start,
    int M,
    const float (&s_k)[16][128],
    const float (&s_v)[16][128],
    const float (&s_q)[8][128],
    const float (&s_dec)[16][2],
    float (&s_y)[8][128]
) {
    const int tot = pn + M;
    for (int step = 0; step < tot; ++step) {
        if (pn > 0 && step == pn) {
            gdn_verify_fused_store_col<StateFmt>(state_active, S, h, j, true);
        }
        const int m = step - pn;
        if (m > 0 && branch_start > 0 && state_fork && m == branch_start) {
            gdn_verify_fused_load_col<StateFmt>(state_fork, S, h, j, false);
        }
        const float decay = s_dec[step][0];
        const float beta = s_dec[step][1];
        const float vj = s_v[step][j];
        const float4* k4 = reinterpret_cast<const float4*>(s_k[step]);
        float mem = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            float mem_w = 0.0f;
            const float4 kv0 = k4[2 * w + 0];
            const float4 kv1 = k4[2 * w + 1];
            const int r = w * 8;
            S[r + 0] *= decay;
            S[r + 1] *= decay;
            S[r + 2] *= decay;
            S[r + 3] *= decay;
            S[r + 4] *= decay;
            S[r + 5] *= decay;
            S[r + 6] *= decay;
            S[r + 7] *= decay;
            mem_w = __builtin_fmaf(S[r + 0], kv0.x, mem_w);
            mem_w = __builtin_fmaf(S[r + 1], kv0.y, mem_w);
            mem_w = __builtin_fmaf(S[r + 2], kv0.z, mem_w);
            mem_w = __builtin_fmaf(S[r + 3], kv0.w, mem_w);
            mem_w = __builtin_fmaf(S[r + 4], kv1.x, mem_w);
            mem_w = __builtin_fmaf(S[r + 5], kv1.y, mem_w);
            mem_w = __builtin_fmaf(S[r + 6], kv1.z, mem_w);
            mem_w = __builtin_fmaf(S[r + 7], kv1.w, mem_w);
            mem += mem_w;
            if ((w & 3) == 3) __asm__ volatile("" ::: "memory");
        }
        const float delta = beta * (vj - mem);
        const float4* q4 = (m >= 0) ? reinterpret_cast<const float4*>(s_q[m]) : nullptr;
        float y_acc = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            float y_w = 0.0f;
            const float4 kv0 = k4[2 * w + 0];
            const float4 kv1 = k4[2 * w + 1];
            const int r = w * 8;
            S[r + 0] = __builtin_fmaf(kv0.x, delta, S[r + 0]);
            S[r + 1] = __builtin_fmaf(kv0.y, delta, S[r + 1]);
            S[r + 2] = __builtin_fmaf(kv0.z, delta, S[r + 2]);
            S[r + 3] = __builtin_fmaf(kv0.w, delta, S[r + 3]);
            S[r + 4] = __builtin_fmaf(kv1.x, delta, S[r + 4]);
            S[r + 5] = __builtin_fmaf(kv1.y, delta, S[r + 5]);
            S[r + 6] = __builtin_fmaf(kv1.z, delta, S[r + 6]);
            S[r + 7] = __builtin_fmaf(kv1.w, delta, S[r + 7]);
            if (q4) {
                const float4 qv0 = q4[2 * w + 0];
                const float4 qv1 = q4[2 * w + 1];
                y_w = __builtin_fmaf(S[r + 0], qv0.x, y_w);
                y_w = __builtin_fmaf(S[r + 1], qv0.y, y_w);
                y_w = __builtin_fmaf(S[r + 2], qv0.z, y_w);
                y_w = __builtin_fmaf(S[r + 3], qv0.w, y_w);
                y_w = __builtin_fmaf(S[r + 4], qv1.x, y_w);
                y_w = __builtin_fmaf(S[r + 5], qv1.y, y_w);
                y_w = __builtin_fmaf(S[r + 6], qv1.z, y_w);
                y_w = __builtin_fmaf(S[r + 7], qv1.w, y_w);
                y_acc += y_w;
            }
            if constexpr (StateFmt == 1) {
                S[r + 0] = f16_round_f32(S[r + 0]);
                S[r + 1] = f16_round_f32(S[r + 1]);
                S[r + 2] = f16_round_f32(S[r + 2]);
                S[r + 3] = f16_round_f32(S[r + 3]);
                S[r + 4] = f16_round_f32(S[r + 4]);
                S[r + 5] = f16_round_f32(S[r + 5]);
                S[r + 6] = f16_round_f32(S[r + 6]);
                S[r + 7] = f16_round_f32(S[r + 7]);
            } else if constexpr (StateFmt == 2) {
                S[r + 0] = bf16_round_f32_fast(S[r + 0]);
                S[r + 1] = bf16_round_f32_fast(S[r + 1]);
                S[r + 2] = bf16_round_f32_fast(S[r + 2]);
                S[r + 3] = bf16_round_f32_fast(S[r + 3]);
                S[r + 4] = bf16_round_f32_fast(S[r + 4]);
                S[r + 5] = bf16_round_f32_fast(S[r + 5]);
                S[r + 6] = bf16_round_f32_fast(S[r + 6]);
                S[r + 7] = bf16_round_f32_fast(S[r + 7]);
            }
            if ((w & 3) == 3) __asm__ volatile("" ::: "memory");
        }
        if (m >= 0) {
            s_y[m][j] = y_acc;
        }
        void* post_store_ptr = (m == 0 && branch_start > 0 && state_fork)
            ? state_fork
            : (pn == 0 && M == 1 && state_fork == state_active && m == 0)
                ? state_active
                : nullptr;
        if (post_store_ptr) {
            gdn_verify_fused_store_col<StateFmt>(post_store_ptr, S, h, j, false);
        }
    }
    if (M == 0 && pn > 0) {
        gdn_verify_fused_store_col<StateFmt>(state_active, S, h, j, true);
    }
}

template <int WavesStride>
__device__ __forceinline__ void gdn_verify_phase_c_rows(
    const uint16_t* __restrict__ norm_w_bf16,
    const uint16_t* __restrict__ out_suh_f16,
    const float* __restrict__ cur_z_m,
    void* __restrict__ out_m,
    int h,
    int wave,
    int lane,
    int v_heads,
    int M,
    float eps,
    const float (&s_y)[8][128]
) {
    if (M <= 0) return;
    const int c4 = lane * 4;
    float nw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) nw[i] = bf16_to_f32(norm_w_bf16[c4 + i]);
    uint2 sv = make_uint2(0u, 0u);
    if (out_suh_f16) sv = *reinterpret_cast<const uint2*>(out_suh_f16 + static_cast<size_t>(h) * 128 + c4);
    const float su0 = out_suh_f16 ? f16_bits_to_f32(sv.x & 0xFFFFu) : 1.0f;
    const float su1 = out_suh_f16 ? f16_bits_to_f32(sv.x >> 16) : 1.0f;
    const float su2 = out_suh_f16 ? f16_bits_to_f32(sv.y & 0xFFFFu) : 1.0f;
    const float su3 = out_suh_f16 ? f16_bits_to_f32(sv.y >> 16) : 1.0f;
    constexpr float kNorm = 0.088388347648f;
    for (int m = wave; m < M; m += WavesStride) {
        const float4 y4 = *reinterpret_cast<const float4*>(s_y[m] + c4);
        const float y_sq = wave_sum_block128_order_f32(
            y4.x * y4.x, y4.y * y4.y, y4.z * y4.z, y4.w * y4.w
        );
        const float inv_y = rsqrtf(y_sq * (1.0f / 128.0f) + eps);
        const size_t x_off = (static_cast<size_t>(m) * v_heads + h) * 128 + c4;
        float v[4] = {
            y4.x * inv_y * nw[0],
            y4.y * inv_y * nw[1],
            y4.z * inv_y * nw[2],
            y4.w * inv_y * nw[3]
        };
        if (!cur_z_m) {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out_m) + x_off) = make_float4(v[0], v[1], v[2], v[3]);
            continue;
        }
        const float4 zv = *reinterpret_cast<const float4*>(cur_z_m + x_off);
        v[0] *= __builtin_amdgcn_rcpf(1.0f + __expf(-zv.x));
        v[1] *= __builtin_amdgcn_rcpf(1.0f + __expf(-zv.y));
        v[2] *= __builtin_amdgcn_rcpf(1.0f + __expf(-zv.z));
        v[3] *= __builtin_amdgcn_rcpf(1.0f + __expf(-zv.w));
        v[0] = f16_round_f32(v[0]);
        v[1] = f16_round_f32(v[1]);
        v[2] = f16_round_f32(v[2]);
        v[3] = f16_round_f32(v[3]);
        if (out_suh_f16) {
            v[0] = f16_round_f32(v[0] * su0);
            v[1] = f16_round_f32(v[1] * su1);
            v[2] = f16_round_f32(v[2] * su2);
            v[3] = f16_round_f32(v[3] * su3);
        }
        wht128_wave32(v);
        __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
        __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
        out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(out_m) + x_off) = out_u2;
    }
}

template <int StateFmt>
__device__ __forceinline__ void gdn_verify_fused_m_core(
    const float* __restrict__ raw_qkv_m,
    const float* __restrict__ x_m,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ out_suh_f16,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    void* __restrict__ state_active,
    void* __restrict__ state_fork,
    float* __restrict__ pending_bank_base,
    void* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int hidden,
    int k_heads,
    int v_heads,
    int pos0_arg,
    int pending_n_arg,
    int pn_start_arg,
    int cur_bank_arg,
    int branch_start_arg,
    int M,
    float eps
) {
    __shared__ float s_k[16][128];
    __shared__ float s_v[16][128];
    __shared__ float s_q[8][128];
    __shared__ float s_dec[16][2];
    __shared__ float s_y[8][128];
    __shared__ float s_ab[8][2][8];

    const int h = static_cast<int>(blockIdx.x);
    if (h >= v_heads) return;
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__AMDGCN__)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int pos0 = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[0] : pos0_arg);
    const int pn = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[2] : pending_n_arg);
    const int cur_b = __builtin_amdgcn_readfirstlane(step_meta_opt ? (step_meta_opt[3] & 1) : (cur_bank_arg & 1));
    const int branch_start = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[4] : branch_start_arg);
    const int pn_start = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[5] : pn_start_arg);
#else
    const int wave = tid >> 5;
    const int pos0 = step_meta_opt ? step_meta_opt[0] : pos0_arg;
    const int pn = step_meta_opt ? step_meta_opt[2] : pending_n_arg;
    const int cur_b = step_meta_opt ? (step_meta_opt[3] & 1) : (cur_bank_arg & 1);
    const int branch_start = step_meta_opt ? step_meta_opt[4] : branch_start_arg;
    const int pn_start = step_meta_opt ? step_meta_opt[5] : pn_start_arg;
#endif
    const int lane = tid & 31;
    if ((pn == 0 && M == 0) || pn < 0 || M < 0 || pn > 8 || M > 8 || (pn + M) > 16) return;

    const int prev_b = cur_b ^ 1;
    const size_t bank_stride = static_cast<size_t>(8) * v_heads * 260;

    gdn_verify_phase_a_128t<StateFmt, 4>(
        raw_qkv_m, x_m, in_proj_ab_f16, conv_hist_active, conv_w_bf16, pending_bank_base,
        h, tid, wave, lane, hidden, k_heads, v_heads,
        pos0, pn, pn_start, prev_b, branch_start, M, eps,
        s_k, s_v, s_q, s_dec, s_ab
    );

    __syncthreads();
    if (M > 0 && tid < M) {
        const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
        const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
        float a_val = 0.0f;
        float b_val = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) {
            a_val += s_ab[sp][0][tid];
            b_val += s_ab[sp][1][tid];
        }
        const float ax = a_val + dt_b;
        const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
        s_dec[pn + tid][0] = expf(-a_exp * sp_val);
        s_dec[pn + tid][1] = 1.0f / (1.0f + expf(-b_val));
    }

    float S[128];
    gdn_verify_fused_load_col<StateFmt>(state_active, S, h, tid, true);
    __syncthreads();

    if (pending_bank_base && M > 0) {
        for (int m = 0; m < M; ++m) {
            float* cslot = pending_bank_base + static_cast<size_t>(cur_b) * bank_stride
                + (static_cast<size_t>(m) * v_heads + h) * 260;
            cslot[tid] = s_k[pn + m][tid];
            cslot[128 + tid] = s_v[pn + m][tid];
            if (tid < 2) cslot[256 + tid] = s_dec[pn + m][tid];
        }
    }
    gdn_verify_phase_b_col<StateFmt>(
        state_active, state_fork, S, h, tid, pn, branch_start, M,
        s_k, s_v, s_q, s_dec, s_y
    );

    __syncthreads();
    gdn_verify_phase_c_rows<4>(
        norm_w_bf16, out_suh_f16, cur_z_m, out_m, h, wave, lane, v_heads, M, eps, s_y
    );
}

extern "C" __global__ __launch_bounds__(128, 2)
void gdn_verify_fused_m_f32(
    const float* __restrict__ raw_qkv_m,
    const float* __restrict__ x_m,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ out_suh_f16,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    float* __restrict__ state_active,
    float* __restrict__ state_fork,
    float* __restrict__ pending_bank_base,
    void* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int hidden,
    int k_heads,
    int v_heads,
    int pos0_arg,
    int pending_n_arg,
    int pn_start_arg,
    int cur_bank_arg,
    int branch_start_arg,
    int M,
    float eps
) {
    gdn_verify_fused_m_core<0>(
        raw_qkv_m, x_m, in_proj_ab_f16, conv_hist_active, conv_w_bf16, cur_z_m, out_suh_f16,
        a_log_bf16, dt_bias_bf16, norm_w_bf16, state_active, state_fork, pending_bank_base, out_m,
        step_meta_opt, hidden, k_heads, v_heads, pos0_arg, pending_n_arg, pn_start_arg, cur_bank_arg,
        branch_start_arg, M, eps
    );
}

extern "C" __global__ __launch_bounds__(128, 2)
void gdn_verify_fused_m_f16state_f32(
    const float* __restrict__ raw_qkv_m,
    const float* __restrict__ x_m,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ out_suh_f16,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_fork,
    float* __restrict__ pending_bank_base,
    void* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int hidden,
    int k_heads,
    int v_heads,
    int pos0_arg,
    int pending_n_arg,
    int pn_start_arg,
    int cur_bank_arg,
    int branch_start_arg,
    int M,
    float eps
) {
    gdn_verify_fused_m_core<1>(
        raw_qkv_m, x_m, in_proj_ab_f16, conv_hist_active, conv_w_bf16, cur_z_m, out_suh_f16,
        a_log_bf16, dt_bias_bf16, norm_w_bf16, state_active, state_fork, pending_bank_base, out_m,
        step_meta_opt, hidden, k_heads, v_heads, pos0_arg, pending_n_arg, pn_start_arg, cur_bank_arg,
        branch_start_arg, M, eps
    );
}

extern "C" __global__ __launch_bounds__(128, 2)
void gdn_verify_fused_m_bf16state_f32(
    const float* __restrict__ raw_qkv_m,
    const float* __restrict__ x_m,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ out_suh_f16,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_fork,
    float* __restrict__ pending_bank_base,
    void* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int hidden,
    int k_heads,
    int v_heads,
    int pos0_arg,
    int pending_n_arg,
    int pn_start_arg,
    int cur_bank_arg,
    int branch_start_arg,
    int M,
    float eps
) {
    gdn_verify_fused_m_core<2>(
        raw_qkv_m, x_m, in_proj_ab_f16, conv_hist_active, conv_w_bf16, cur_z_m, out_suh_f16,
        a_log_bf16, dt_bias_bf16, norm_w_bf16, state_active, state_fork, pending_bank_base, out_m,
        step_meta_opt, hidden, k_heads, v_heads, pos0_arg, pending_n_arg, pn_start_arg, cur_bank_arg,
        branch_start_arg, M, eps
    );
}

// Role-split 8-wave BF16 GDN verify (Waves 4..7 stream BF16 state concurrently with Waves 0..3 Phase A;
// Waves 0..3 flush pending bank concurrently with Waves 4..7 Phase B; all 8 waves run Phase C).
// Grid: `(v_heads, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_verify_rolesplit_bf16_f32(
    const float* __restrict__ raw_qkv_m,
    const float* __restrict__ x_m,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const float* __restrict__ conv_hist_active,
    const uint16_t* __restrict__ conv_w_bf16,
    const float* __restrict__ cur_z_m,
    const uint16_t* __restrict__ out_suh_f16,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    uint16_t* __restrict__ state_active,
    uint16_t* __restrict__ state_fork,
    float* __restrict__ pending_bank_base,
    void* __restrict__ out_m,
    const int* __restrict__ step_meta_opt,
    int hidden,
    int k_heads,
    int v_heads,
    int pos0_arg,
    int pending_n_arg,
    int pn_start_arg,
    int cur_bank_arg,
    int branch_start_arg,
    int M,
    float eps
) {
    __shared__ float s_k[16][128];
    __shared__ float s_v[16][128];
    __shared__ float s_q[8][128];
    __shared__ float s_dec[16][2];
    __shared__ float s_y[8][128];
    __shared__ float s_ab[8][2][8];

    const int h = static_cast<int>(blockIdx.x);
    if (h >= v_heads) return;
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__AMDGCN__)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int pos0 = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[0] : pos0_arg);
    const int pn = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[2] : pending_n_arg);
    const int cur_b = __builtin_amdgcn_readfirstlane(step_meta_opt ? (step_meta_opt[3] & 1) : (cur_bank_arg & 1));
    const int branch_start = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[4] : branch_start_arg);
    const int pn_start = __builtin_amdgcn_readfirstlane(step_meta_opt ? step_meta_opt[5] : pn_start_arg);
#else
    const int wave = tid >> 5;
    const int pos0 = step_meta_opt ? step_meta_opt[0] : pos0_arg;
    const int pn = step_meta_opt ? step_meta_opt[2] : pending_n_arg;
    const int cur_b = step_meta_opt ? (step_meta_opt[3] & 1) : (cur_bank_arg & 1);
    const int branch_start = step_meta_opt ? step_meta_opt[4] : branch_start_arg;
    const int pn_start = step_meta_opt ? step_meta_opt[5] : pn_start_arg;
#endif
    const int lane = tid & 31;
    if ((pn == 0 && M == 0) || pn < 0 || M < 0 || pn > 8 || M > 8 || (pn + M) > 16) return;

    const int prev_b = cur_b ^ 1;
    const size_t bank_stride = static_cast<size_t>(8) * v_heads * 260;

    float S[128];
    if (wave >= 4) {
        gdn_verify_fused_load_col<2>(state_active, S, h, tid - 128, true);
    } else {
        gdn_verify_phase_a_128t<2, 8>(
            raw_qkv_m, x_m, in_proj_ab_f16, conv_hist_active, conv_w_bf16, pending_bank_base,
            h, tid, wave, lane, hidden, k_heads, v_heads,
            pos0, pn, pn_start, prev_b, branch_start, M, eps,
            s_k, s_v, s_q, s_dec, s_ab
        );
    }
    lds_barrier_only();

    if (M > 0 && tid < M) {
        const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
        const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
        float a_val = 0.0f;
        float b_val = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) {
            a_val += s_ab[sp][0][tid];
            b_val += s_ab[sp][1][tid];
        }
        const float ax = a_val + dt_b;
        const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
        s_dec[pn + tid][0] = expf(-a_exp * sp_val);
        s_dec[pn + tid][1] = 1.0f / (1.0f + expf(-b_val));
    }
    lds_barrier_only();

    if (wave >= 4) {
        gdn_verify_phase_b_col<2>(
            state_active, state_fork, S, h, tid - 128, pn, branch_start, M,
            s_k, s_v, s_q, s_dec, s_y
        );
    } else if (pending_bank_base && M > 0) {
        for (int m = 0; m < M; ++m) {
            float* cslot = pending_bank_base + static_cast<size_t>(cur_b) * bank_stride
                + (static_cast<size_t>(m) * v_heads + h) * 260;
            cslot[tid] = s_k[pn + m][tid];
            cslot[128 + tid] = s_v[pn + m][tid];
            if (tid < 2) cslot[256 + tid] = s_dec[pn + m][tid];
        }
    }

    __syncthreads();
    gdn_verify_phase_c_rows<8>(
        norm_w_bf16, out_suh_f16, cur_z_m, out_m, h, wave, lane, v_heads, M, eps, s_y
    );
}

struct GdnCohortSlotDesc {
    const float* raw_qkv_m;
    const float* x_m;
    const float* conv_hist_active;
    const float* cur_z_m;
    uint16_t* state_active;
    uint16_t* state_fork;
    float* pending_bank_base;
    void* out_m;
    const int* step_meta_opt;
    int pos0_arg;
    int M;
    int _pad[2];
};

// Batched multi-slot role-split 8-wave BF16 GDN verify across `blockIdx.y = 0..n_slots-1`.
// Grid: `(v_heads, n_slots, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_verify_rolesplit_cohort_bf16_f32(
    const GdnCohortSlotDesc* __restrict__ descs,
    const uint16_t* __restrict__ in_proj_ab_f16,
    const uint16_t* __restrict__ conv_w_bf16,
    const uint16_t* __restrict__ out_suh_f16,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    const uint16_t* __restrict__ norm_w_bf16,
    int hidden,
    int k_heads,
    int v_heads,
    int n_slots,
    float eps
) {
    __shared__ float s_k[16][128];
    __shared__ float s_v[16][128];
    __shared__ float s_q[8][128];
    __shared__ float s_dec[16][2];
    __shared__ float s_y[8][128];
    __shared__ float s_ab[8][2][8];

    const int h = static_cast<int>(blockIdx.x);
    const int slot = static_cast<int>(blockIdx.y);
    if (h >= v_heads || slot >= n_slots) return;
    const GdnCohortSlotDesc d = descs[slot];
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__AMDGCN__)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int pos0 = __builtin_amdgcn_readfirstlane(d.step_meta_opt ? d.step_meta_opt[0] : d.pos0_arg);
    const int pn = __builtin_amdgcn_readfirstlane(d.step_meta_opt ? d.step_meta_opt[2] : 0);
    const int cur_b = __builtin_amdgcn_readfirstlane(d.step_meta_opt ? (d.step_meta_opt[3] & 1) : 0);
    const int branch_start = __builtin_amdgcn_readfirstlane(d.step_meta_opt ? d.step_meta_opt[4] : 0);
    const int pn_start = __builtin_amdgcn_readfirstlane(d.step_meta_opt ? d.step_meta_opt[5] : 0);
    const int M = __builtin_amdgcn_readfirstlane(d.M);
#else
    const int wave = tid >> 5;
    const int pos0 = d.step_meta_opt ? d.step_meta_opt[0] : d.pos0_arg;
    const int pn = d.step_meta_opt ? d.step_meta_opt[2] : 0;
    const int cur_b = d.step_meta_opt ? (d.step_meta_opt[3] & 1) : 0;
    const int branch_start = d.step_meta_opt ? d.step_meta_opt[4] : 0;
    const int pn_start = d.step_meta_opt ? d.step_meta_opt[5] : 0;
    const int M = d.M;
#endif
    const int lane = tid & 31;
    if ((pn == 0 && M == 0) || pn < 0 || M < 0 || pn > 8 || M > 8 || (pn + M) > 16) return;

    const int prev_b = cur_b ^ 1;
    const size_t bank_stride = static_cast<size_t>(8) * v_heads * 260;

    float S[128];
    if (wave >= 4) {
        gdn_verify_fused_load_col<2>(d.state_active, S, h, tid - 128, true);
    } else {
        gdn_verify_phase_a_128t<2, 8>(
            d.raw_qkv_m, d.x_m, in_proj_ab_f16, d.conv_hist_active, conv_w_bf16, d.pending_bank_base,
            h, tid, wave, lane, hidden, k_heads, v_heads,
            pos0, pn, pn_start, prev_b, branch_start, M, eps,
            s_k, s_v, s_q, s_dec, s_ab
        );
    }
    lds_barrier_only();

    if (M > 0 && tid < M) {
        const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
        const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
        float a_val = 0.0f;
        float b_val = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 8; ++sp) {
            a_val += s_ab[sp][0][tid];
            b_val += s_ab[sp][1][tid];
        }
        const float ax = a_val + dt_b;
        const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
        s_dec[pn + tid][0] = expf(-a_exp * sp_val);
        s_dec[pn + tid][1] = 1.0f / (1.0f + expf(-b_val));
    }
    lds_barrier_only();

    if (wave >= 4) {
        gdn_verify_phase_b_col<2>(
            d.state_active, d.state_fork, S, h, tid - 128, pn, branch_start, M,
            s_k, s_v, s_q, s_dec, s_y
        );
    } else if (d.pending_bank_base && M > 0) {
        for (int m = 0; m < M; ++m) {
            float* cslot = d.pending_bank_base + static_cast<size_t>(cur_b) * bank_stride
                + (static_cast<size_t>(m) * v_heads + h) * 260;
            cslot[tid] = s_k[pn + m][tid];
            cslot[128 + tid] = s_v[pn + m][tid];
            if (tid < 2) cslot[256 + tid] = s_dec[pn + m][tid];
        }
    }

    __syncthreads();
    gdn_verify_phase_c_rows<8>(
        norm_w_bf16, out_suh_f16, d.cur_z_m, d.out_m, h, wave, lane, v_heads, M, eps, s_y
    );
}

// Strided 4 KiB page-touch kernel to pre-fault and stabilize GTT/page allocations before prefill timing.
// Grid: `(80, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void warm_device_pages_k(
    const uint8_t* __restrict__ input,
    size_t bytes,
    uint32_t* __restrict__ sink
) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x * 4096ull;
    uint32_t v = 0u;
    for (size_t i = t * 4096ull; i < bytes; i += stride) {
        v ^= static_cast<uint32_t>(input[i]);
    }
    sink[t] = v;
}

// Single-launch fused Q8_32 HC mixer across M tokens (`D % 512 == 0`, `L <= 384`, `S <= 4`, `M <= MT`).
// Phase 1 work-steals `ss` + `down` via LDS FP16 H staging; last unit computes `hc_inv_m` & `hc_t_f16_m`
// & `inject_out_m` and publishes `ctl[2]`; Phase 2 executes `up + mix` on `db = blockIdx.x` and resets `ctl`.
// Grid: `(D / 32, 1, 1)`, Block: `(256, 1, 1)`.
template <int MT>
__device__ __forceinline__ void hc_fused_q8_m_core(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    float* __restrict__ hc_inv_m,
    __half* __restrict__ hc_t_f16_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint32_t* __restrict__ ctl,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    __shared__ uint32_t s_u;
    __shared__ uint32_t s_last_p1;
    __shared__ union {
        uint16_t h_f16[MT][512];
        struct {
            float inv[MT][8];
            __half t_h[MT][384];
            float mix[MT][128];
        } p2;
    } smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int Mu = __builtin_amdgcn_readfirstlane(M);
    const int W = S * D;
    const int total_dots = num_rows * S;
    const size_t dots_stride = static_cast<size_t>(L + (has_inject ? S : 0)) * S;
    const int row_blks = (num_rows + 7) >> 3;
    const uint32_t total_p1 = 1u + static_cast<uint32_t>(S * row_blks);

    while (true) {
        if (tid == 0) {
            s_u = atomicAdd(&ctl[0], 1u);
        }
        __syncthreads();
        const uint32_t u = s_u;
        if (u >= total_p1) break;

        if (u == 0u) {
            if (wave < S) {
                const int s = wave;
                for (int m = 0; m < Mu; ++m) {
                    const float* hs = H_m + static_cast<size_t>(m) * W + static_cast<size_t>(s) * D;
                    float sq = 0.0f;
                    for (int c = lane * 4; c + 3 < D; c += 128) {
                        const float4 hv = *reinterpret_cast<const float4*>(hs + c);
                        sq = __builtin_fmaf(hv.x, hv.x, sq);
                        sq = __builtin_fmaf(hv.y, hv.y, sq);
                        sq = __builtin_fmaf(hv.z, hv.z, sq);
                        sq = __builtin_fmaf(hv.w, hv.w, sq);
                    }
                    const int tail = (D / 128) * 128;
                    for (int c = tail + lane; c < D; c += 32) {
                        const float hv = hs[c];
                        sq = __builtin_fmaf(hv, hv, sq);
                    }
                    sq = wave_sum_f32(sq);
                    if (lane == 0) {
                        ss_m[static_cast<size_t>(m) * S + s] = sq;
                    }
                }
            }
        } else {
            const int idx = static_cast<int>(u - 1u);
            const int s = idx / row_blks;
            const int r_row = (idx - s * row_blks) * 8 + wave;
            const bool row_ok = (r_row < num_rows);
            const uint8_t* row_u8 = row_ok
                ? (fn_u8 + static_cast<size_t>(r_row) * W + static_cast<size_t>(s) * D)
                : nullptr;
            const uint16_t* row_sc = row_ok
                ? (fn_sc + static_cast<size_t>(r_row) * (W >> 6) + static_cast<size_t>(s) * (D >> 6))
                : nullptr;

            float acc[MT];
#pragma unroll
            for (int r = 0; r < MT; ++r) acc[r] = 0.0f;

            if (D >= 512) {
                uint16_t cur_sc = row_ok ? row_sc[lane >> 2] : 0u;
                uint4 cur_w4 = row_ok ? load_nt_u32x4_q4(row_u8 + lane * 16) : make_uint4(0u, 0u, 0u, 0u);
                for (int c0 = 0; c0 + 511 < D; c0 += 512) {
                    if (tid < 128) {
                        for (int m = 0; m < Mu; ++m) {
                            const float4 hv = *reinterpret_cast<const float4*>(
                                H_m + (static_cast<size_t>(m) * S + s) * D + c0 + tid * 4
                            );
                            const f16x2 h01 = {static_cast<_Float16>(hv.x), static_cast<_Float16>(hv.y)};
                            const f16x2 h23 = {static_cast<_Float16>(hv.z), static_cast<_Float16>(hv.w)};
                            *reinterpret_cast<uint2*>(&smem.h_f16[m][tid * 4]) = make_uint2(
                                *reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23)
                            );
                        }
                    }
                    uint16_t nxt_sc = 0u;
                    uint4 nxt_w4 = make_uint4(0u, 0u, 0u, 0u);
                    if (row_ok && c0 + 1023 < D) {
                        nxt_sc = row_sc[((c0 + 512) >> 6) + (lane >> 2)];
                        nxt_w4 = load_nt_u32x4_q4(row_u8 + c0 + 512 + lane * 16);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    __syncthreads();
                    if (row_ok) {
                        f16x2 w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                        hc8_dequant4_f16x2(cur_w4.x, cur_sc, w0a, w0b);
                        hc8_dequant4_f16x2(cur_w4.y, cur_sc, w1a, w1b);
                        hc8_dequant4_f16x2(cur_w4.z, cur_sc, w2a, w2b);
                        hc8_dequant4_f16x2(cur_w4.w, cur_sc, w3a, w3b);
#pragma unroll
                        for (int r = 0; r < MT; ++r) {
                            if (r < Mu) {
                                const uint4 h0 = *reinterpret_cast<const uint4*>(&smem.h_f16[r][lane * 16 + 0]);
                                const uint4 h1 = *reinterpret_cast<const uint4*>(&smem.h_f16[r][lane * 16 + 8]);
                                acc[r] = hc8_fdot2_h4_f32(w0a, w0b, h0.x, h0.y, acc[r]);
                                acc[r] = hc8_fdot2_h4_f32(w1a, w1b, h0.z, h0.w, acc[r]);
                                acc[r] = hc8_fdot2_h4_f32(w2a, w2b, h1.x, h1.y, acc[r]);
                                acc[r] = hc8_fdot2_h4_f32(w3a, w3b, h1.z, h1.w, acc[r]);
                            }
                        }
                    }
                    __syncthreads();
                    cur_sc = nxt_sc;
                    cur_w4 = nxt_w4;
                }
            }
            if (row_ok) {
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (r < Mu) {
                        const float av = wave_sum_f32(acc[r]);
                        if (lane == 0) {
                            dots_m[static_cast<size_t>(r) * total_dots + static_cast<size_t>(r_row) * S + s] = av;
                        }
                    }
                }
            }
        }

        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        if (tid == 0) {
            const uint32_t old = __hip_atomic_fetch_add(&ctl[1], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last_p1 = (old == (total_p1 - 1u)) ? 1u : 0u;
        }
        __syncthreads();

        if (s_last_p1 != 0u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            for (int idx = tid; idx < Mu * S; idx += 256) {
                const int m = idx / S;
                const int st = idx - m * S;
                const float inv_v = rsqrtf(ss_m[idx] / static_cast<float>(D) + eps);
                smem.p2.inv[m][st] = inv_v;
                hc_inv_m[idx] = inv_v;
            }
            __syncthreads();

            for (int idx = tid; idx < Mu * L; idx += 256) {
                const int m = idx / L;
                const int l = idx - m * L;
                const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
                float a = 0.0f;
                for (int st = 0; st < S; ++st) {
                    a = __builtin_fmaf(smem.p2.inv[m][st], dots[static_cast<size_t>(l) * S + st], a);
                }
                const float xs = a / static_cast<float>(S);
                hc_t_f16_m[idx] = __float2half_rn(xs / (1.0f + expf(-xs)));
            }
            if (has_inject) {
                for (int idx = tid; idx < Mu * S; idx += 256) {
                    const int m = idx / S;
                    const int st = idx - m * S;
                    const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
                    float a = 0.0f;
                    for (int st2 = 0; st2 < S; ++st2) {
                        a = __builtin_fmaf(smem.p2.inv[m][st2], dots[static_cast<size_t>(L + st) * S + st2], a);
                    }
                    inject_out_m[idx] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
                }
            }
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (tid == 0) {
                __hip_atomic_store(&ctl[2], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    if (tid == 0) {
        while (__hip_atomic_load(&ctl[2], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    for (int idx = tid; idx < Mu * S; idx += 256) {
        const int m = idx / S;
        const int st = idx - m * S;
        smem.p2.inv[m][st] = hc_inv_m[idx];
    }
    for (int idx = tid; idx < Mu * L; idx += 256) {
        const int m = idx / L;
        const int l = idx - m * L;
        smem.p2.t_h[m][l] = hc_t_f16_m[idx];
    }
    __syncthreads();

    const int w_id = wave;
    const int s = w_id >> 1;
    const int g_half = w_id & 1;
    const int db = static_cast<int>(blockIdx.x);
    const int d = db * 32 + lane;
    float logits[MT] = {};
    const int G = __builtin_amdgcn_readfirstlane(L >> 5);
    const int half_g = G >> 1;
    const int g_begin = g_half ? half_g : 0;
    const int g_end = g_half ? G : half_g;
    const int d_blocks = D >> 5;
    if (s < S && d < D && g_begin < g_end) {
        uint16_t cur_sc = up_sc[(static_cast<size_t>(s) * G + g_begin) * D + d];
        const size_t q_base0 = ((((static_cast<size_t>(s) * G + g_begin) * d_blocks + db) * 2) * 32 + lane) * 16;
        uint4 cur_w0 = load_nt_u32x4_q4(up_packed_u8 + q_base0);
        uint4 cur_w1 = load_nt_u32x4_q4(up_packed_u8 + q_base0 + 512);

        for (int g = g_begin; g < g_end; ++g) {
            uint16_t nxt_sc = 0u;
            uint4 nxt_w0 = make_uint4(0u, 0u, 0u, 0u), nxt_w1 = nxt_w0;
            if (g + 1 < g_end) {
                nxt_sc = up_sc[(static_cast<size_t>(s) * G + (g + 1)) * D + d];
                const size_t q_base = ((((static_cast<size_t>(s) * G + (g + 1)) * d_blocks + db) * 2) * 32 + lane) * 16;
                nxt_w0 = load_nt_u32x4_q4(up_packed_u8 + q_base);
                nxt_w1 = load_nt_u32x4_q4(up_packed_u8 + q_base + 512);
                __builtin_amdgcn_sched_barrier(0);
            }
            const int t_off = g * 32;
            const uint32_t ws[8] = {cur_w0.x, cur_w0.y, cur_w0.z, cur_w0.w, cur_w1.x, cur_w1.y, cur_w1.z, cur_w1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                f16x2 wa, wb;
                hc8_dequant4_h2(ws[k], cur_sc, wa, wb);
                const int k_off = t_off + k * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < Mu) {
                        const f16x2 t0 = *reinterpret_cast<const f16x2*>(&smem.p2.t_h[m][k_off]);
                        const f16x2 t1 = *reinterpret_cast<const f16x2*>(&smem.p2.t_h[m][k_off + 2]);
                        float lg = logits[m];
                        lg = __builtin_amdgcn_fdot2(wa, t0, lg, false);
                        lg = __builtin_amdgcn_fdot2(wb, t1, lg, false);
                        logits[m] = lg;
                    }
                }
            }
            cur_sc = nxt_sc;
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
        }
    }

    if (g_half == 1 && s < S && d < D) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < Mu) {
                smem.p2.mix[m][s * 32 + lane] = logits[m];
            }
        }
    }
    __syncthreads();

    const size_t hd_off = static_cast<size_t>(s) * D + d;
    const float nrm = (g_half == 0 && s < S && d < D) ? (1.0f + f16_bits_to_f32(norm_f16[hd_off])) : 0.0f;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (g_half == 0 && m < Mu && s < S && d < D) {
            const float lg = logits[m] + smem.p2.mix[m][s * 32 + lane];
            const float sig = 1.0f / (1.0f + expf(-lg));
            const float* H = H_m + static_cast<size_t>(m) * S * D;
            smem.p2.mix[m][s * 32 + lane] = sig * H[hd_off] * smem.p2.inv[m][s] * nrm;
        }
    }
    __syncthreads();

    if (s == 0 && g_half == 0 && d < D) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < Mu) {
                float mix = 0.0f;
                for (int st = 0; st < S; ++st) {
                    mix += smem.p2.mix[m][st * 32 + lane];
                }
                x_out_m[static_cast<size_t>(m) * D + d] = f16_round_f32(mix / static_cast<float>(S));
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t done = __hip_atomic_fetch_add(&ctl[3], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (done == static_cast<uint32_t>(gridDim.x) - 1u) {
            ctl[0] = 0u;
            ctl[1] = 0u;
            ctl[2] = 0u;
            ctl[3] = 0u;
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_fused_q8_m4_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    float* __restrict__ hc_inv_m,
    __half* __restrict__ hc_t_f16_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint32_t* __restrict__ ctl,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_fused_q8_m_core<4>(
        fn_u8, fn_sc, up_packed_u8, up_sc, norm_f16, H_m, dots_m, ss_m,
        hc_inv_m, hc_t_f16_m, x_out_m, inject_out_m, ctl,
        num_rows, D, L, S, has_inject, eps, M
    );
}

extern "C" __global__ __launch_bounds__(256)
void hc_fused_q8_m6_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    float* __restrict__ hc_inv_m,
    __half* __restrict__ hc_t_f16_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint32_t* __restrict__ ctl,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_fused_q8_m_core<6>(
        fn_u8, fn_sc, up_packed_u8, up_sc, norm_f16, H_m, dots_m, ss_m,
        hc_inv_m, hc_t_f16_m, x_out_m, inject_out_m, ctl,
        num_rows, D, L, S, has_inject, eps, M
    );
}

extern "C" __global__ __launch_bounds__(256)
void hc_fused_q8_m8_f32(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    float* __restrict__ hc_inv_m,
    __half* __restrict__ hc_t_f16_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint32_t* __restrict__ ctl,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_fused_q8_m_core<8>(
        fn_u8, fn_sc, up_packed_u8, up_sc, norm_f16, H_m, dots_m, ss_m,
        hc_inv_m, hc_t_f16_m, x_out_m, inject_out_m, ctl,
        num_rows, D, L, S, has_inject, eps, M
    );
}

extern "C" __global__ __launch_bounds__(256)
void hc_pack_fn_q8_frag_k(
    const uint8_t* __restrict__ src_u8,
    uint8_t* __restrict__ dst_frag,
    int row_offset,
    int rows,
    int total_rows,
    int cols
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = (row_offset / 16) + static_cast<int>(blockIdx.y);
    const int kt = static_cast<int>(blockIdx.x);
    const int r16 = tid >> 4;
    const int c16 = tid & 15;
    const int global_r = nt * 16 + r16;
    const size_t dst_idx = ((static_cast<size_t>(nt) * (cols >> 4) + kt) * 16 + r16) * 16 + c16;
    if (global_r >= row_offset && global_r < row_offset + rows) {
        dst_frag[dst_idx] = src_u8[static_cast<size_t>(global_r - row_offset) * cols + kt * 16 + c16];
    } else if (global_r >= total_rows) {
        dst_frag[dst_idx] = 128u;
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_pack_up_q8_frag_k(
    const uint8_t* __restrict__ src_packed,
    uint8_t* __restrict__ dst_frag,
    int s_cnt,
    int d_dim,
    int l_dim
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int urow_tile = static_cast<int>(blockIdx.x);
    const int d_tiles = d_dim >> 4;
    const int s = urow_tile / d_tiles;
    const int b = urow_tile - s * d_tiles;
    const int db = b >> 1;
    const int g_cnt = l_dim >> 5;
    const int d_groups = d_dim >> 5;
    const int k_steps = l_dim >> 4;
    const int col_in_db_base = (b & 1) * 16;
    const uint4* const src_u4 = reinterpret_cast<const uint4*>(src_packed);
    uint4* const dst_u4 = reinterpret_cast<uint4*>(dst_frag);

    for (int i = tid; i < k_steps * 16; i += 256) {
        const int k_step = i >> 4;
        const int r16 = i & 15;
        const int g = k_step >> 1;
        const int half = k_step & 1;
        const int col_in_db = col_in_db_base + r16;
        const size_t src_idx =
            ((((static_cast<size_t>(s) * g_cnt + g) * d_groups + db) * 2 + half) * 32) + col_in_db;
        const size_t dst_idx =
            (static_cast<size_t>(urow_tile) * k_steps + k_step) * 16 + r16;
        dst_u4[dst_idx] = src_u4[src_idx];
    }
}

__device__ __forceinline__ f16x16 hc8_dequant_u4_h16(uint4 v, uint16_t sc_u16) {
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
    f16x16 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f16x2 a, b;
        hc8_dequant4_h2(w[i], sc_u16, a, b);
        out[4 * i + 0] = a[0];
        out[4 * i + 1] = a[1];
        out[4 * i + 2] = b[0];
        out[4 * i + 3] = b[1];
    }
    return out;
}

// Single-launch fragment-order Q8 WMMA HC mixer (`S=4, M<=8, num_rows<=336`) templated on `(kD, kL)`.
// Grid: `(48 + kD/16, 1, 1)` (48 Dots + kNU Mix), Block: `(256, 1, 1)`, Dynamic LDS (`2 * M * kLD * 2 B`), HIP-Graph safe self-reset.
template <int kD, int kL>
__device__ __forceinline__ void hc_w2_q8_m8_impl(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    constexpr int kS = 4;
    constexpr int kW = kS * kD;
    constexpr int kKS = 4;
    constexpr int kKC = kD / kKS;
    constexpr int kSteps = kKC / 16;
    constexpr int kPF = 8;
    constexpr int kLD = kKC + 16;
    constexpr int kGT = 7;
    constexpr int kNGR = 3;
    constexpr int kND = 48;
    constexpr int kPadRows = 336;
    constexpr int kScW = kW >> 6;
    constexpr int kScD = kD >> 6;
    constexpr int kScKC = kKC >> 6;
    constexpr int kSqIter = kKC / 64;
    constexpr int kNU = kD / 16;
    constexpr int kUSteps = kL / 16;
    constexpr int kUHalf = kUSteps / 2;
    constexpr int kUScTotal = kL / 32;
    constexpr int kUScHalf = kUHalf / 2;
    constexpr float kResScale = 2048.0f;
    constexpr float kInvResScale = 1.0f / 2048.0f;

    (void)D;
    (void)L;
    (void)S;

    extern __shared__ unsigned char smem[];
    __shared__ uint32_t s_last;

    float* const sc_part = reinterpret_cast<float*>(scratch_buf);
    float* const sc_pss = reinterpret_cast<float*>(scratch_buf + 172032);
    float* const sc_inv = reinterpret_cast<float*>(scratch_buf + 173568);
    _Float16* const sc_thi = reinterpret_cast<_Float16*>(scratch_buf + 173696);
    _Float16* const sc_tlo = reinterpret_cast<_Float16*>(scratch_buf + 178816);
    uint32_t* const ctl = reinterpret_cast<uint32_t*>(scratch_buf + 183936);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    if (blk < kND) {
        _Float16* const ahi = reinterpret_cast<_Float16*>(smem);
        _Float16* const alo = ahi + static_cast<size_t>(Mu) * kLD;

        const int ntg = blk % kNGR;
        const int s = (blk / kNGR) % kS;
        const int kc = blk / (kNGR * kS);
        const int nt = ntg * kGT + wave;
        const bool work = (wave < kGT) && (nt * 16 < num_rows);

        const uint4* const qp = reinterpret_cast<const uint4*>(fn_frag)
            + (static_cast<size_t>(nt) * (kW >> 4) + static_cast<size_t>(s) * (kD >> 4) + static_cast<size_t>(kc) * kSteps) * 16
            + r16;
        uint4 ring[kPF];
        uint16_t sv[kScKC];
        if (work) {
            const int sc_row = (nt * 16 + r16 < num_rows) ? (nt * 16 + r16) : (num_rows - 1);
            const uint16_t* const sp = fn_sc
                + static_cast<size_t>(sc_row) * kScW
                + static_cast<size_t>(s) * kScD
                + static_cast<size_t>(kc) * kScKC;
#pragma unroll
            for (int f = 0; f < kPF; ++f) {
                ring[f] = qp[static_cast<size_t>(f) * 16];
            }
#pragma unroll
            for (int g = 0; g < kScKC; ++g) {
                sv[g] = sp[g];
            }
        }

        const float* const hs = H_m + static_cast<size_t>(s) * kD + static_cast<size_t>(kc) * kKC;
        {
            constexpr int V = kKC / 4;
            constexpr int NV = (8 * V) / 256;
            float4 v[NV];
#pragma unroll
            for (int j = 0; j < NV; ++j) {
                const int idx = tid + 256 * j;
                const int r = idx / V;
                const int k4 = idx - r * V;
                if (r < Mu) {
                    v[j] = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + k4 * 4);
                }
            }
#pragma unroll
            for (int j = 0; j < NV; ++j) {
                const int idx = tid + 256 * j;
                const int r = idx / V;
                const int k4 = idx - r * V;
                if (r < Mu) {
                    typedef _Float16 h4_t __attribute__((ext_vector_type(4)));
                    const _Float16 h0 = static_cast<_Float16>(v[j].x);
                    const _Float16 h1 = static_cast<_Float16>(v[j].y);
                    const _Float16 h2 = static_cast<_Float16>(v[j].z);
                    const _Float16 h3 = static_cast<_Float16>(v[j].w);
                    const h4_t hi4 = {h0, h1, h2, h3};
                    const h4_t lo4 = {
                        static_cast<_Float16>((v[j].x - static_cast<float>(h0)) * kResScale),
                        static_cast<_Float16>((v[j].y - static_cast<float>(h1)) * kResScale),
                        static_cast<_Float16>((v[j].z - static_cast<float>(h2)) * kResScale),
                        static_cast<_Float16>((v[j].w - static_cast<float>(h3)) * kResScale)
                    };
                    *reinterpret_cast<h4_t*>(&ahi[static_cast<size_t>(r) * kLD + k4 * 4]) = hi4;
                    *reinterpret_cast<h4_t*>(&alo[static_cast<size_t>(r) * kLD + k4 * 4]) = lo4;
                }
            }
        }
        {
            const int r = tid >> 4;
            const int l = tid & 15;
            float sq = 0.0f;
            if (r < Mu) {
                float4 v[kSqIter];
#pragma unroll
                for (int j = 0; j < kSqIter; ++j) {
                    v[j] = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + (l + 16 * j) * 4);
                }
#pragma unroll
                for (int j = 0; j < kSqIter; ++j) {
                    sq = __builtin_fmaf(v[j].x, v[j].x, sq);
                    sq = __builtin_fmaf(v[j].y, v[j].y, sq);
                    sq = __builtin_fmaf(v[j].z, v[j].z, sq);
                    sq = __builtin_fmaf(v[j].w, v[j].w, sq);
                }
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                sq += __shfl_xor(sq, o);
            }
            if (l == 0 && r < Mu) {
                sc_pss[((ntg * kKS + kc) * kS + s) * 8 + r] = sq;
            }
        }
        __syncthreads();

        if (work) {
            const int i7 = r16 & 7;
            const bool live = (i7 < Mu);
            const _Float16* const ar = ((r16 < 8) ? ahi : alo) + static_cast<size_t>(i7) * kLD;
            f32x8 acc = {};
#pragma unroll
            for (int st0 = 0; st0 < kSteps; st0 += kPF) {
#pragma unroll
                for (int f = 0; f < kPF; ++f) {
                    const int st = st0 + f;
                    const f16x16 b_frag = hc8_dequant_u4_h16(ring[f], sv[st >> 2]);
                    f16x16 a_frag = {};
                    if (live) {
                        a_frag = *reinterpret_cast<const f16x16*>(ar + st * 16);
                    }
#if defined(__AMDGCN__)
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#endif
                    if (st + kPF < kSteps) {
                        ring[f] = qp[static_cast<size_t>(st + kPF) * 16];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            const int out_col = nt * 16 + r16;
            if (out_col < num_rows) {
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    const int r = 2 * z + half;
                    if (r < Mu) {
                        sc_part[(static_cast<size_t>(kc * kS + s) * 8 + r) * kPadRows + out_col] =
                            acc[z] + acc[z + 4] * kInvResScale;
                    }
                }
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __hip_atomic_fetch_add(&ctl[ntg], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_last = (prev == 15u) ? 1u : 0u;
        }
        __syncthreads();
        if (s_last == 0u) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

        // Mid phase for column group `ntg` (columns [m0, m1))
        float* const inv_s = reinterpret_cast<float*>(smem);
        if (tid < Mu * kS) {
            const int r = tid / kS;
            const int s_i = tid - r * kS;
            float sq = 0.0f;
#pragma unroll
            for (int kci = 0; kci < kKS; ++kci) {
                sq += sc_pss[((ntg * kKS + kci) * kS + s_i) * 8 + r];
            }
            const float inv = rsqrtf(sq / static_cast<float>(kD) + eps);
            inv_s[r * kS + s_i] = inv;
            if (ntg == 0) {
                sc_inv[r * kS + s_i] = inv;
            }
        }
        __syncthreads();

        const int m0 = ntg * (kGT * 16);
        const int m_end = (m0 + kGT * 16 < num_rows) ? (m0 + kGT * 16) : num_rows;
        const int MG = m_end - m0;
        if (MG > 0) {
            for (int i = tid; i < Mu * MG; i += 256) {
                const int r = i / MG;
                const int m = m0 + (i - r * MG);
                float a = 0.0f;
#pragma unroll
                for (int s_i = 0; s_i < kS; ++s_i) {
                    float ksum = 0.0f;
#pragma unroll
                    for (int kci = 0; kci < kKS; ++kci) {
                        ksum += sc_part[(static_cast<size_t>(kci * kS + s_i) * 8 + r) * kPadRows + m];
                    }
                    a = __builtin_fmaf(inv_s[r * kS + s_i], ksum, a);
                }
                const float xs = a * 0.25f;
                if (m < kL) {
                    const float v = xs / (1.0f + expf(-xs));
                    const _Float16 h = static_cast<_Float16>(v);
                    sc_thi[r * kL + m] = h;
                    sc_tlo[r * kL + m] = static_cast<_Float16>((v - static_cast<float>(h)) * kResScale);
                } else if (has_inject) {
                    inject_out_m[r * kS + (m - kL)] = 2.0f / (1.0f + expf(-xs));
                }
            }
        }

        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (tid == 0) {
            ctl[ntg] = 0u;
            if (__hip_atomic_fetch_add(&ctl[3], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 2u) {
                ctl[3] = 0u;
                __hip_atomic_store(&ctl[4], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        return;
    }

    // Mix phase: blk in [48, 48 + kNU - 1], b in [0, kNU - 1]
    const int b = blk - kND;
    const int d0 = b * 16;
    const int s = wave & 3;
    const int kh = wave >> 2;
    const size_t urow_tile = (static_cast<size_t>(s) * kD + d0) >> 4;
    const int d_w = d0 + r16;

    const uint4* const uqp = reinterpret_cast<const uint4*>(up_frag) + (urow_tile * kUSteps + kh * kUHalf) * 16 + r16;
    uint4 q_ring[4];
    uint16_t sc_reg[kUScHalf];
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        q_ring[f] = uqp[static_cast<size_t>(f) * 16];
    }
#pragma unroll
    for (int gg = 0; gg < kUScHalf; ++gg) {
        sc_reg[gg] = up_sc[(static_cast<size_t>(s) * kUScTotal + kh * kUScHalf + gg) * kD + d_w];
    }

    if (tid == 0) {
        while (__hip_atomic_load(&ctl[4], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    f16x16* const ts = reinterpret_cast<f16x16*>(smem);
    float* const g_lds = reinterpret_cast<float*>(ts + static_cast<size_t>(2) * Mu * kUSteps);

    const int total_ts = 2 * Mu * kUSteps;
    for (int i = tid; i < total_ts; i += 256) {
        const int hl = i / (Mu * kUSteps);
        const int rem = i - hl * (Mu * kUSteps);
        ts[i] = *reinterpret_cast<const f16x16*>((hl ? sc_tlo : sc_thi) + static_cast<size_t>(rem) * 16);
    }
    __syncthreads();

    const int i7 = r16 & 7;
    const bool live = (i7 < Mu);
    const f16x16* const ar = ts + static_cast<size_t>((r16 < 8 ? 0 : Mu) + i7) * kUSteps + kh * kUHalf;
    f32x8 acc = {};
#pragma unroll
    for (int st = 0; st < kUHalf; ++st) {
        const f16x16 bw = hc8_dequant_u4_h16(q_ring[st & 3], sc_reg[st >> 1]);
        f16x16 a_frag = {};
        if (live) {
            a_frag = ar[st];
        }
#if defined(__AMDGCN__)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bw, acc);
#endif
        if (st + 4 < kUHalf) {
            q_ring[st & 3] = uqp[static_cast<size_t>(st + 4) * 16];
        }
        __builtin_amdgcn_sched_barrier(0);
    }

#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int r = 2 * z + half;
        if (r < Mu) {
            g_lds[((kh * 4 + s) * Mu + r) * 17 + r16] = acc[z] + acc[z + 4] * kInvResScale;
        }
    }
    __syncthreads();

    const int er = tid >> 4;
    if (er < Mu) {
        const int ec = tid & 15;
        const int d_e = d0 + ec;
        float mix = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float gs = g_lds[(st * Mu + er) * 17 + ec] + g_lds[((4 + st) * Mu + er) * 17 + ec];
            const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d_e]);
            const float hv = H_m[(static_cast<size_t>(er) * kS + st) * kD + d_e];
            const float iv = sc_inv[er * kS + st];
            mix += (1.0f / (1.0f + expf(-gs))) * hv * iv * nrm;
        }
        x_out_m[static_cast<size_t>(er) * kD + d_e] = f16_round_f32(mix * 0.25f);
    }

    __syncthreads();
    if (tid == 0) {
        if (__hip_atomic_fetch_add(&ctl[5], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == static_cast<uint32_t>(kNU - 1)) {
            ctl[5] = 0u;
            __hip_atomic_store(&ctl[4], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_w2_q8_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_w2_q8_m8_impl<2560, 320>(
        fn_frag, fn_sc, up_frag, up_sc, norm_f16, H_m, x_out_m, inject_out_m,
        scratch_buf, num_rows, D, L, S, has_inject, eps, M
    );
}

extern "C" __global__ __launch_bounds__(256)
void hc_w2_q8_m8_d2048_l256_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    hc_w2_q8_m8_impl<2048, 256>(
        fn_frag, fn_sc, up_frag, up_sc, norm_f16, H_m, x_out_m, inject_out_m,
        scratch_buf, num_rows, D, L, S, has_inject, eps, M
    );
}

template <int kD, int kL>
__device__ __forceinline__ void hc_w2_down_mid_q8_m8_impl(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int has_inject,
    float eps,
    int M
) {
    constexpr int kS = 4;
    constexpr int kW = kS * kD;
    constexpr int kKS = 4;
    constexpr int kKC = kD / kKS;
    constexpr int kSteps = kKC / 16;
    constexpr int kPF = 8;
    constexpr int kLD = kKC + 16;
    constexpr int kGT = 7;
    constexpr int kNGR = 3;
    constexpr int kND = 48;
    constexpr int kPadRows = 336;
    constexpr int kScW = kW >> 6;
    constexpr int kScD = kD >> 6;
    constexpr int kScKC = kKC >> 6;
    constexpr int kSqIter = kKC / 64;
    constexpr float kResScale = 2048.0f;
    constexpr float kInvResScale = 1.0f / 2048.0f;

    extern __shared__ unsigned char smem[];
    __shared__ uint32_t s_last;

    float* const sc_part = reinterpret_cast<float*>(scratch_buf);
    float* const sc_pss = reinterpret_cast<float*>(scratch_buf + 172032);
    float* const sc_inv = reinterpret_cast<float*>(scratch_buf + 173568);
    _Float16* const sc_thi = reinterpret_cast<_Float16*>(scratch_buf + 173696);
    _Float16* const sc_tlo = reinterpret_cast<_Float16*>(scratch_buf + 178816);
    uint32_t* const ctl = reinterpret_cast<uint32_t*>(scratch_buf + 183936);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk = static_cast<int>(blockIdx.x);
    if (blk >= kND) return;
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    _Float16* const ahi = reinterpret_cast<_Float16*>(smem);
    _Float16* const alo = ahi + static_cast<size_t>(Mu) * kLD;

    const int ntg = blk % kNGR;
    const int s = (blk / kNGR) % kS;
    const int kc = blk / (kNGR * kS);
    const int nt = ntg * kGT + wave;
    const bool work = (wave < kGT) && (nt * 16 < num_rows);

    const uint4* const qp = reinterpret_cast<const uint4*>(fn_frag)
        + (static_cast<size_t>(nt) * (kW >> 4) + static_cast<size_t>(s) * (kD >> 4) + static_cast<size_t>(kc) * kSteps) * 16
        + r16;
    uint4 ring[kPF];
    uint16_t sv[kScKC];
    if (work) {
        const int sc_row = (nt * 16 + r16 < num_rows) ? (nt * 16 + r16) : (num_rows - 1);
        const uint16_t* const sp = fn_sc
            + static_cast<size_t>(sc_row) * kScW
            + static_cast<size_t>(s) * kScD
            + static_cast<size_t>(kc) * kScKC;
#pragma unroll
        for (int f = 0; f < kPF; ++f) {
            ring[f] = qp[static_cast<size_t>(f) * 16];
        }
#pragma unroll
        for (int g = 0; g < kScKC; ++g) {
            sv[g] = sp[g];
        }
    }

    const float* const hs = H_m + static_cast<size_t>(s) * kD + static_cast<size_t>(kc) * kKC;
    {
        constexpr int V = kKC / 4;
        constexpr int NV = (8 * V) / 256;
        float4 v[NV];
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int idx = tid + 256 * j;
            const int r = idx / V;
            const int k4 = idx - r * V;
            if (r < Mu) {
                v[j] = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + k4 * 4);
            }
        }
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int idx = tid + 256 * j;
            const int r = idx / V;
            const int k4 = idx - r * V;
            if (r < Mu) {
                typedef _Float16 h4_t __attribute__((ext_vector_type(4)));
                const _Float16 h0 = static_cast<_Float16>(v[j].x);
                const _Float16 h1 = static_cast<_Float16>(v[j].y);
                const _Float16 h2 = static_cast<_Float16>(v[j].z);
                const _Float16 h3 = static_cast<_Float16>(v[j].w);
                const h4_t hi4 = {h0, h1, h2, h3};
                const h4_t lo4 = {
                    static_cast<_Float16>((v[j].x - static_cast<float>(h0)) * kResScale),
                    static_cast<_Float16>((v[j].y - static_cast<float>(h1)) * kResScale),
                    static_cast<_Float16>((v[j].z - static_cast<float>(h2)) * kResScale),
                    static_cast<_Float16>((v[j].w - static_cast<float>(h3)) * kResScale)
                };
                *reinterpret_cast<h4_t*>(&ahi[static_cast<size_t>(r) * kLD + k4 * 4]) = hi4;
                *reinterpret_cast<h4_t*>(&alo[static_cast<size_t>(r) * kLD + k4 * 4]) = lo4;
            }
        }
    }
    {
        const int r = tid >> 4;
        const int l = tid & 15;
        float sq = 0.0f;
        if (r < Mu) {
            float4 v[kSqIter];
#pragma unroll
            for (int j = 0; j < kSqIter; ++j) {
                v[j] = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + (l + 16 * j) * 4);
            }
#pragma unroll
            for (int j = 0; j < kSqIter; ++j) {
                sq = __builtin_fmaf(v[j].x, v[j].x, sq);
                sq = __builtin_fmaf(v[j].y, v[j].y, sq);
                sq = __builtin_fmaf(v[j].z, v[j].z, sq);
                sq = __builtin_fmaf(v[j].w, v[j].w, sq);
            }
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            sq += __shfl_xor(sq, o);
        }
        if (l == 0 && r < Mu) {
            sc_pss[((ntg * kKS + kc) * kS + s) * 8 + r] = sq;
        }
    }
    __syncthreads();

    if (work) {
        const int i7 = r16 & 7;
        const bool live = (i7 < Mu);
        const _Float16* const ar = ((r16 < 8) ? ahi : alo) + static_cast<size_t>(i7) * kLD;
        f32x8 acc = {};
#pragma unroll
        for (int st0 = 0; st0 < kSteps; st0 += kPF) {
#pragma unroll
            for (int f = 0; f < kPF; ++f) {
                const int st = st0 + f;
                const f16x16 b_frag = hc8_dequant_u4_h16(ring[f], sv[st >> 2]);
                f16x16 a_frag = {};
                if (live) {
                    a_frag = *reinterpret_cast<const f16x16*>(ar + st * 16);
                }
#if defined(__AMDGCN__)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#endif
                if (st + kPF < kSteps) {
                    ring[f] = qp[static_cast<size_t>(st + kPF) * 16];
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        const int out_col = nt * 16 + r16;
        if (out_col < num_rows) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int r = 2 * z + half;
                if (r < Mu) {
                    sc_part[(static_cast<size_t>(kc * kS + s) * 8 + r) * kPadRows + out_col] =
                        acc[z] + acc[z + 4] * kInvResScale;
                }
            }
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(&ctl[ntg], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (prev == 15u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last == 0u) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    float* const inv_s = reinterpret_cast<float*>(smem);
    if (tid < Mu * kS) {
        const int r = tid / kS;
        const int s_i = tid - r * kS;
        float sq = 0.0f;
#pragma unroll
        for (int kci = 0; kci < kKS; ++kci) {
            sq += sc_pss[((ntg * kKS + kci) * kS + s_i) * 8 + r];
        }
        const float inv = rsqrtf(sq / static_cast<float>(kD) + eps);
        inv_s[r * kS + s_i] = inv;
        if (ntg == 0) {
            sc_inv[r * kS + s_i] = inv;
        }
    }
    __syncthreads();

    const int m0 = ntg * (kGT * 16);
    const int m_end = (m0 + kGT * 16 < num_rows) ? (m0 + kGT * 16) : num_rows;
    const int MG = m_end - m0;
    if (MG > 0) {
        for (int i = tid; i < Mu * MG; i += 256) {
            const int r = i / MG;
            const int m = m0 + (i - r * MG);
            float a = 0.0f;
#pragma unroll
            for (int s_i = 0; s_i < kS; ++s_i) {
                float ksum = 0.0f;
#pragma unroll
                for (int kci = 0; kci < kKS; ++kci) {
                    ksum += sc_part[(static_cast<size_t>(kci * kS + s_i) * 8 + r) * kPadRows + m];
                }
                a = __builtin_fmaf(inv_s[r * kS + s_i], ksum, a);
            }
            const float xs = a * 0.25f;
            if (m < kL) {
                const float v = xs / (1.0f + expf(-xs));
                const _Float16 h = static_cast<_Float16>(v);
                sc_thi[r * kL + m] = h;
                sc_tlo[r * kL + m] = static_cast<_Float16>((v - static_cast<float>(h)) * kResScale);
            } else if (has_inject) {
                inject_out_m[r * kS + (m - kL)] = 2.0f / (1.0f + expf(-xs));
            }
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0) {
        ctl[ntg] = 0u;
    }
}

template <int kD, int kL>
__device__ __forceinline__ void hc_w2_up_q8_m8_impl(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    uint8_t* __restrict__ scratch_buf,
    int M
) {
    constexpr int kS = 4;
    constexpr int kNU = kD / 16;
    constexpr int kUSteps = kL / 16;
    constexpr int kUHalf = kUSteps / 2;
    constexpr int kUScTotal = kL / 32;
    constexpr int kUScHalf = kUHalf / 2;
    constexpr float kInvResScale = 1.0f / 2048.0f;

    extern __shared__ unsigned char smem[];
    const float* const sc_inv = reinterpret_cast<const float*>(scratch_buf + 173568);
    const _Float16* const sc_thi = reinterpret_cast<const _Float16*>(scratch_buf + 173696);
    const _Float16* const sc_tlo = reinterpret_cast<const _Float16*>(scratch_buf + 178816);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    if (b >= kNU) return;
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    const int d0 = b * 16;
    const int s = wave & 3;
    const int kh = wave >> 2;
    const size_t urow_tile = (static_cast<size_t>(s) * kD + d0) >> 4;
    const int d_w = d0 + r16;

    const uint4* const uqp = reinterpret_cast<const uint4*>(up_frag) + (urow_tile * kUSteps + kh * kUHalf) * 16 + r16;
    uint4 q_ring[4];
    uint16_t sc_reg[kUScHalf];
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        q_ring[f] = uqp[static_cast<size_t>(f) * 16];
    }
#pragma unroll
    for (int gg = 0; gg < kUScHalf; ++gg) {
        sc_reg[gg] = up_sc[(static_cast<size_t>(s) * kUScTotal + kh * kUScHalf + gg) * kD + d_w];
    }

    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    f16x16* const ts = reinterpret_cast<f16x16*>(smem);
    float* const g_lds = reinterpret_cast<float*>(ts + static_cast<size_t>(2) * Mu * kUSteps);

    const int total_ts = 2 * Mu * kUSteps;
    for (int i = tid; i < total_ts; i += 256) {
        const int hl = i / (Mu * kUSteps);
        const int rem = i - hl * (Mu * kUSteps);
        ts[i] = *reinterpret_cast<const f16x16*>((hl ? sc_tlo : sc_thi) + static_cast<size_t>(rem) * 16);
    }
    __syncthreads();

    const int i7 = r16 & 7;
    const bool live = (i7 < Mu);
    const f16x16* const ar = ts + static_cast<size_t>((r16 < 8 ? 0 : Mu) + i7) * kUSteps + kh * kUHalf;
    f32x8 acc = {};
#pragma unroll
    for (int st = 0; st < kUHalf; ++st) {
        const f16x16 bw = hc8_dequant_u4_h16(q_ring[st & 3], sc_reg[st >> 1]);
        f16x16 a_frag = {};
        if (live) {
            a_frag = ar[st];
        }
#if defined(__AMDGCN__)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bw, acc);
#endif
        if (st + 4 < kUHalf) {
            q_ring[st & 3] = uqp[static_cast<size_t>(st + 4) * 16];
        }
        __builtin_amdgcn_sched_barrier(0);
    }

#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int r = 2 * z + half;
        if (r < Mu) {
            g_lds[((kh * 4 + s) * Mu + r) * 17 + r16] = acc[z] + acc[z + 4] * kInvResScale;
        }
    }
    __syncthreads();

    const int er = tid >> 4;
    if (er < Mu) {
        const int ec = tid & 15;
        const int d_e = d0 + ec;
        float mix = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float gs = g_lds[(st * Mu + er) * 17 + ec] + g_lds[((4 + st) * Mu + er) * 17 + ec];
            const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d_e]);
            const float hv = H_m[(static_cast<size_t>(er) * kS + st) * kD + d_e];
            const float iv = sc_inv[er * kS + st];
            mix += (1.0f / (1.0f + expf(-gs))) * hv * iv * nrm;
        }
        x_out_m[static_cast<size_t>(er) * kD + d_e] = f16_round_f32(mix * 0.25f);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_w2_down_mid_q8_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    (void)up_frag; (void)up_sc; (void)norm_f16; (void)x_out_m; (void)D; (void)L; (void)S;
    hc_w2_down_mid_q8_m8_impl<2560, 320>(
        fn_frag, fn_sc, H_m, inject_out_m, scratch_buf, num_rows, has_inject, eps, M
    );
}

extern "C" __global__ __launch_bounds__(256)
void hc_w2_up_q8_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    (void)fn_frag; (void)fn_sc; (void)inject_out_m; (void)num_rows; (void)D; (void)L; (void)S; (void)has_inject; (void)eps;
    hc_w2_up_q8_m8_impl<2560, 320>(up_frag, up_sc, norm_f16, H_m, x_out_m, scratch_buf, M);
}

extern "C" __global__ __launch_bounds__(256)
void hc_w2_down_mid_q8_m8_d2048_l256_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    (void)up_frag; (void)up_sc; (void)norm_f16; (void)x_out_m; (void)D; (void)L; (void)S;
    hc_w2_down_mid_q8_m8_impl<2048, 256>(
        fn_frag, fn_sc, H_m, inject_out_m, scratch_buf, num_rows, has_inject, eps, M
    );
}

extern "C" __global__ __launch_bounds__(256)
void hc_w2_up_q8_m8_d2048_l256_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int D,
    int L,
    int S,
    int has_inject,
    float eps,
    int M
) {
    (void)fn_frag; (void)fn_sc; (void)inject_out_m; (void)num_rows; (void)D; (void)L; (void)S; (void)has_inject; (void)eps;
    hc_w2_up_q8_m8_impl<2048, 256>(up_frag, up_sc, norm_f16, H_m, x_out_m, scratch_buf, M);
}

// Streaming INT8 VALU Hyper-Connections for Qwen4 (`D=2048, L=256, S=4, R<=8`, `num_rows<=272`), zero spin-wait.
// Grid Dots: `(ceil(num_rows/16), 16, 1)`, Block `(128, 1, 1)`.
// Grid Mix:  `(128, 1, 1)`, Block `(256, 1, 1)`.
template <int kRMax>
__device__ __forceinline__ void hc_q8_dots_d2048_l256_impl(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    uint8_t* __restrict__ scratch_buf,
    int num_rows,
    int R
) {
    constexpr int kD = 2048;
    constexpr int kS = 4;
    constexpr int kW = kS * kD;
    constexpr int kScW = kW >> 6;
    constexpr int kPadRows = 272;

    float* const sc_part = reinterpret_cast<float*>(scratch_buf);
    float* const sc_pss = reinterpret_cast<float*>(scratch_buf + 172032);

    const int tile = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y) & 3;
    const int kc = static_cast<int>(blockIdx.y) >> 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int row = lane & 15;
    const int m = tile * 16 + row;
    const int k0 = kc * 512;
    const int Ru = __builtin_amdgcn_readfirstlane(R);

    __shared__ union {
        float hs[kRMax][512];
        float partial[4][16][kRMax];
    } smem;
    __shared__ float w_sq[4][kRMax];

    const int j_base = s * 128 + kc * 32 + w * 8;
    const int sc_row = (m < num_rows) ? m : (num_rows - 1);
    const uint4* const qp = reinterpret_cast<const uint4*>(fn_frag)
        + (static_cast<size_t>(tile) * (kW >> 4) + static_cast<size_t>(j_base)) * 16;
    const uint16_t* const sp = fn_sc + static_cast<size_t>(sc_row) * kScW + (j_base >> 2);
    const uint16_t s0 = sp[0];
    const uint16_t s1 = sp[1];

    constexpr bool kUpfront = (kRMax <= 4);
    const uint4 q0 = (m < num_rows) ? load_nt_u32x4_q4(qp + 0 * 16 + lane) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 q1 = (m < num_rows) ? load_nt_u32x4_q4(qp + 2 * 16 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 q2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 q3 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (kUpfront) {
        if (m < num_rows) {
            q2 = load_nt_u32x4_q4(qp + 4 * 16 + lane);
            q3 = load_nt_u32x4_q4(qp + 6 * 16 + lane);
        }
    }

    for (int r = 0; r < Ru; ++r) {
        const float4 fv = *reinterpret_cast<const float4*>(
            H_m + ((static_cast<size_t>(r) * kS + s) * kD + k0 + tid * 4)
        );
        *reinterpret_cast<float4*>(&smem.hs[r][tid * 4]) = fv;
        if (tile == 0) {
            float sq = fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w;
            sq = wave_sum_f32(sq);
            if (lane == 0) w_sq[w][r] = sq;
        }
    }
    __syncthreads();

    if (tile == 0 && tid < Ru) {
        sc_pss[(kc * kS + s) * 16 + tid] = (w_sq[0][tid] + w_sq[1][tid]) + (w_sq[2][tid] + w_sq[3][tid]);
    }

    float acc[kRMax];
#pragma unroll
    for (int r = 0; r < kRMax; ++r) acc[r] = 0.0f;

    auto accum_step = [&](const uint4 qv, uint16_t sc, int step_local) {
        const f16x16 wf = hc8_dequant_u4_h16(qv, sc);
        const int base = w * 128 + (step_local * 2 + half) * 16;
#pragma unroll
        for (int r = 0; r < kRMax; ++r) {
            if constexpr (!kUpfront) {
                if (r >= Ru) break;
            }
            const float* hr = smem.hs[r] + base;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc[r] = __builtin_fmaf(static_cast<float>(wf[i]), hr[i], acc[r]);
            }
        }
    };

    if constexpr (kUpfront) {
        accum_step(q0, s0, 0);
        accum_step(q1, s0, 1);
        accum_step(q2, s1, 2);
        accum_step(q3, s1, 3);
    } else {
        uint4 cur = q0;
        uint4 nxt = q1;
#pragma nounroll
        for (int p = 0; p < 4; ++p) {
            uint4 pf = make_uint4(0u, 0u, 0u, 0u);
            if (p + 2 < 4 && (m < num_rows)) {
                pf = load_nt_u32x4_q4(qp + (2 * (p + 2)) * 16 + lane);
            }
            accum_step(cur, (p < 2) ? s0 : s1, p);
            cur = nxt;
            nxt = pf;
        }
    }

#pragma unroll
    for (int r = 0; r < kRMax; ++r) {
        if constexpr (!kUpfront) {
            if (r >= Ru) break;
        }
        acc[r] += __shfl_xor(acc[r], 16, 32);
    }
    __syncthreads();
    if (half == 0) {
#pragma unroll
        for (int r = 0; r < kRMax; ++r) {
            if constexpr (!kUpfront) {
                if (r >= Ru) break;
            }
            smem.partial[w][row][r] = acc[r];
        }
    }
    __syncthreads();
    if (w == 0 && half == 0 && m < num_rows) {
#pragma unroll
        for (int r = 0; r < kRMax; ++r) {
            if constexpr (!kUpfront) {
                if (r >= Ru) break;
            }
            const float v = (smem.partial[0][row][r] + smem.partial[1][row][r])
                + (smem.partial[2][row][r] + smem.partial[3][row][r]);
            sc_part[((static_cast<size_t>(kc) * kS + s) * 8 + r) * kPadRows + m] = v;
        }
    }
}

template <int kRMax>
__device__ __forceinline__ void hc_q8_mix_d2048_l256_impl(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    float* __restrict__ inject_out_m,
    const uint8_t* __restrict__ scratch_buf,
    int has_inject,
    float eps,
    int R
) {
    constexpr int kD = 2048;
    constexpr int kL = 256;
    constexpr int kS = 4;
    constexpr int kUScTotal = kL / 32;
    constexpr int kUScHalf = kUScTotal / 2;
    constexpr int kPadRows = 272;

    const float* const sc_part = reinterpret_cast<const float*>(scratch_buf);
    const float* const sc_pss = reinterpret_cast<const float*>(scratch_buf + 172032);

    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int s = wave & 3;
    const int kh = wave >> 2;
    const int half = lane >> 4;
    const int row = lane & 15;
    const int ut = s * (kD / 16) + b;
    const int d_w = b * 16 + row;
    const int Ru = __builtin_amdgcn_readfirstlane(R);

    __shared__ float inv[kRMax][kS];
    __shared__ float ts[kRMax][kL];
    __shared__ float g_part[2][kS][16][kRMax];

    const uint4* const qp = reinterpret_cast<const uint4*>(up_frag)
        + (static_cast<size_t>(ut) * (kL / 16) + kh * 8) * 16;
    const uint4 q0 = load_nt_u32x4_q4(qp + 0 * 16 + lane);
    const uint4 q1 = load_nt_u32x4_q4(qp + 2 * 16 + lane);
    const uint4 q2 = load_nt_u32x4_q4(qp + 4 * 16 + lane);
    const uint4 q3 = load_nt_u32x4_q4(qp + 6 * 16 + lane);
    const uint16_t s0 = up_sc[(static_cast<size_t>(s) * kUScTotal + kh * kUScHalf + 0) * kD + d_w];
    const uint16_t s1 = up_sc[(static_cast<size_t>(s) * kUScTotal + kh * kUScHalf + 1) * kD + d_w];
    const uint16_t s2 = up_sc[(static_cast<size_t>(s) * kUScTotal + kh * kUScHalf + 2) * kD + d_w];
    const uint16_t s3 = up_sc[(static_cast<size_t>(s) * kUScTotal + kh * kUScHalf + 3) * kD + d_w];

    if (tid < Ru * kS) {
        const int r = tid / kS;
        const int st = tid - r * kS;
        float a = 0.0f;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            a += sc_pss[(kc * kS + st) * 16 + r];
        }
        inv[r][st] = rsqrtf(a / static_cast<float>(kD) + eps);
    }
    __syncthreads();

    for (int r = 0; r < Ru; ++r) {
        float a = 0.0f;
#pragma unroll
        for (int st = 0; st < kS; ++st) {
            float sum = 0.0f;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                sum += sc_part[(static_cast<size_t>(kc * kS + st) * 8 + r) * kPadRows + tid];
            }
            a = __builtin_fmaf(inv[r][st], sum, a);
        }
        const float xs = a * 0.25f;
        ts[r][tid] = f16_round_f32(xs / (1.0f + expf(-xs)));
    }
    if (b == 0 && has_inject != 0 && inject_out_m != nullptr && tid < Ru * kS) {
        const int r = tid / kS;
        const int st = tid - r * kS;
        const int m_inj = kL + st;
        float a = 0.0f;
#pragma unroll
        for (int s2_i = 0; s2_i < kS; ++s2_i) {
            float sum = 0.0f;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                sum += sc_part[(static_cast<size_t>(kc * kS + s2_i) * 8 + r) * kPadRows + m_inj];
            }
            a = __builtin_fmaf(inv[r][s2_i], sum, a);
        }
        inject_out_m[r * kS + st] = 2.0f / (1.0f + expf(-(a * 0.25f)));
    }
    __syncthreads();

    float acc[kRMax];
#pragma unroll
    for (int r = 0; r < kRMax; ++r) acc[r] = 0.0f;

    auto accum_up = [&](const uint4 qv, uint16_t sc, int p) {
        const f16x16 wf = hc8_dequant_u4_h16(qv, sc);
        const int base = kh * 128 + (p * 2 + half) * 16;
#pragma unroll
        for (int r = 0; r < kRMax; ++r) {
            if (r >= Ru) break;
            const float* tr = ts[r] + base;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc[r] = __builtin_fmaf(static_cast<float>(wf[i]), tr[i], acc[r]);
            }
        }
    };

    accum_up(q0, s0, 0);
    __builtin_amdgcn_sched_barrier(0);
    accum_up(q1, s1, 1);
    __builtin_amdgcn_sched_barrier(0);
    accum_up(q2, s2, 2);
    __builtin_amdgcn_sched_barrier(0);
    accum_up(q3, s3, 3);
    __builtin_amdgcn_sched_barrier(0);

#pragma unroll
    for (int r = 0; r < kRMax; ++r) {
        if constexpr (kRMax > 4) {
            if (r >= Ru) break;
        }
        acc[r] += __shfl_xor(acc[r], 16, 32);
        if (half == 0) g_part[kh][s][row][r] = acc[r];
    }
    __syncthreads();

    if (wave == 0 && half == 0) {
        const int d = b * 16 + row;
#pragma unroll
        for (int r = 0; r < kRMax; ++r) {
            if constexpr (kRMax > 4) {
                if (r >= Ru) break;
            }
            float sum = 0.0f;
#pragma unroll
            for (int st = 0; st < kS; ++st) {
                const float g = g_part[0][st][row][r] + g_part[1][st][row][r];
                const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d]);
                const float hv = H_m[(static_cast<size_t>(r) * kS + st) * kD + d];
                sum += (1.0f / (1.0f + expf(-g))) * hv * inv[r][st] * nrm;
            }
            x_out_m[static_cast<size_t>(r) * kD + d] = f16_round_f32(sum * 0.25f);
        }
    }
}

#define DEFINE_HC_Q8_VALU_R(R_VAL) \
extern "C" __global__ __launch_bounds__(128) \
void hc_q8_dots_d2048_l256_r##R_VAL##_f32( \
    const uint8_t* __restrict__ fn_frag, \
    const uint16_t* __restrict__ fn_sc, \
    const float* __restrict__ H_m, \
    uint8_t* __restrict__ scratch_buf, \
    int num_rows, \
    int M \
) { \
    hc_q8_dots_d2048_l256_impl<R_VAL>(fn_frag, fn_sc, H_m, scratch_buf, num_rows, M); \
} \
extern "C" __global__ __launch_bounds__(256) \
void hc_q8_mix_d2048_l256_r##R_VAL##_f32( \
    const uint8_t* __restrict__ up_frag, \
    const uint16_t* __restrict__ up_sc, \
    const uint16_t* __restrict__ norm_f16, \
    const float* __restrict__ H_m, \
    float* __restrict__ x_out_m, \
    float* __restrict__ inject_out_m, \
    const uint8_t* __restrict__ scratch_buf, \
    int has_inject, \
    float eps, \
    int M \
) { \
    hc_q8_mix_d2048_l256_impl<R_VAL>( \
        up_frag, up_sc, norm_f16, H_m, x_out_m, inject_out_m, scratch_buf, has_inject, eps, M \
    ); \
}

DEFINE_HC_Q8_VALU_R(1)
DEFINE_HC_Q8_VALU_R(2)
DEFINE_HC_Q8_VALU_R(3)
DEFINE_HC_Q8_VALU_R(4)
DEFINE_HC_Q8_VALU_R(8)
#undef DEFINE_HC_Q8_VALU_R

// S2d Step 1 (templated + generic D/L): Split low-VGPR fragment-order Q8 WMMA HC down + stream sum-of-squares.
template <bool HI, int kDConst>
__device__ __forceinline__ void hc_down_frag_wmma_impl(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M,
    int D_rt
) {
    constexpr int kS = 4;
    constexpr int kGT = 3;
    constexpr float kResScale = 2048.0f;
    constexpr float kInvResScale = 1.0f / 2048.0f;
    constexpr int kPF = (kDConst > 0) ? 8 : 4;
    constexpr int kMaxSc = (kDConst > 0) ? (kDConst >> 8) : 16;

    const int kD = (kDConst > 0) ? kDConst : D_rt;
    const int kW = kD << 2;
    const int kKC = kD >> 2;
    const int kSteps = kKC >> 4;
    const int kScPerChunk = kKC >> 6;
    const int kLD = kKC + 16;
    const int kNGR = ((num_rows + 15) / 16 + 2) / 3;
    const int kPadRows = kNGR * 48;

    extern __shared__ unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    _Float16* const ahi = reinterpret_cast<_Float16*>(smem);
    _Float16* const alo = HI ? nullptr : (ahi + static_cast<size_t>(Mu) * kLD);

    const int ntg = blk % kNGR;
    const int s = (blk / kNGR) % kS;
    const int kc = blk / (kNGR * kS);
    const int nt = ntg * kGT + wave;
    const bool work = (wave < kGT) && (nt * 16 < num_rows);

    const uint4* const qp = reinterpret_cast<const uint4*>(fn_frag)
        + (static_cast<size_t>(nt) * (kW >> 4) + static_cast<size_t>(s) * (kD >> 4) + static_cast<size_t>(kc) * kSteps) * 16
        + r16;
    uint4 ring[kPF];
    uint16_t sv[kMaxSc];
    if (work) {
        const int sc_row = (nt * 16 + r16 < num_rows) ? (nt * 16 + r16) : (num_rows - 1);
        const uint16_t* const sp = fn_sc
            + static_cast<size_t>(sc_row) * (kW >> 6)
            + static_cast<size_t>(s) * (kD >> 6)
            + static_cast<size_t>(kc) * kScPerChunk;
#pragma unroll
        for (int f = 0; f < kPF; ++f) {
            ring[f] = qp[static_cast<size_t>(f) * 16];
        }
        if constexpr (kDConst > 0) {
#pragma unroll
            for (int g = 0; g < kScPerChunk; ++g) {
                sv[g] = sp[g];
            }
        } else {
#pragma nounroll
            for (int g = 0; g < kScPerChunk; ++g) {
                sv[g] = sp[g];
            }
        }
    }

    const float* const hs = H_m + static_cast<size_t>(s) * kD + static_cast<size_t>(kc) * kKC;
    {
        const int V = kKC >> 2;
        const int total_h = Mu * V;
        for (int idx = tid; idx < total_h; idx += 128) {
            const int r = idx / V;
            const int k4 = idx - r * V;
            const float4 v = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + k4 * 4);
            typedef _Float16 h4_t __attribute__((ext_vector_type(4)));
            if constexpr (HI) {
                const h4_t hi4 = {
                    static_cast<_Float16>(v.x),
                    static_cast<_Float16>(v.y),
                    static_cast<_Float16>(v.z),
                    static_cast<_Float16>(v.w)
                };
                *reinterpret_cast<h4_t*>(&ahi[static_cast<size_t>(r) * kLD + k4 * 4]) = hi4;
            } else {
                const _Float16 h0 = static_cast<_Float16>(v.x);
                const _Float16 h1 = static_cast<_Float16>(v.y);
                const _Float16 h2 = static_cast<_Float16>(v.z);
                const _Float16 h3 = static_cast<_Float16>(v.w);
                const h4_t hi4 = {h0, h1, h2, h3};
                const h4_t lo4 = {
                    static_cast<_Float16>((v.x - static_cast<float>(h0)) * kResScale),
                    static_cast<_Float16>((v.y - static_cast<float>(h1)) * kResScale),
                    static_cast<_Float16>((v.z - static_cast<float>(h2)) * kResScale),
                    static_cast<_Float16>((v.w - static_cast<float>(h3)) * kResScale)
                };
                *reinterpret_cast<h4_t*>(&ahi[static_cast<size_t>(r) * kLD + k4 * 4]) = hi4;
                *reinterpret_cast<h4_t*>(&alo[static_cast<size_t>(r) * kLD + k4 * 4]) = lo4;
            }
        }
    }
    if (ntg == 0 && wave == 3) {
        const int l = lane & 15;
        const int half_w = lane >> 4;
        for (int r = half_w; r < Mu; r += 2) {
            float sq = 0.0f;
            if constexpr (kDConst > 0) {
                float4 v[kMaxSc];
#pragma unroll
                for (int j = 0; j < kScPerChunk; ++j) {
                    v[j] = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + (l + 16 * j) * 4);
                }
#pragma unroll
                for (int j = 0; j < kScPerChunk; ++j) {
                    sq = __builtin_fmaf(v[j].x, v[j].x, sq);
                    sq = __builtin_fmaf(v[j].y, v[j].y, sq);
                    sq = __builtin_fmaf(v[j].z, v[j].z, sq);
                    sq = __builtin_fmaf(v[j].w, v[j].w, sq);
                }
            } else {
#pragma nounroll
                for (int j = 0; j < kScPerChunk; ++j) {
                    const float4 vj = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + (l + 16 * j) * 4);
                    sq = __builtin_fmaf(vj.x, vj.x, sq);
                    sq = __builtin_fmaf(vj.y, vj.y, sq);
                    sq = __builtin_fmaf(vj.z, vj.z, sq);
                    sq = __builtin_fmaf(vj.w, vj.w, sq);
                }
            }
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                sq += __shfl_xor(sq, o);
            }
            if (l == 0) {
                sc_pss[(static_cast<size_t>(kc) * kS + s) * 8 + r] = sq;
            }
        }
    }
    __syncthreads();

    if (work) {
        f32x8 acc = {};
        if constexpr (HI) {
            const bool live = (r16 < Mu);
            const _Float16* const ar = ahi + static_cast<size_t>(live ? r16 : 0) * kLD;
            for (int st0 = 0; st0 < kSteps; st0 += kPF) {
#pragma unroll
                for (int f = 0; f < kPF; ++f) {
                    const int st = st0 + f;
                    const f16x16 b_frag = hc8_dequant_u4_h16(ring[f], sv[st >> 2]);
                    f16x16 a_frag = {};
                    if (live) {
                        a_frag = *reinterpret_cast<const f16x16*>(ar + st * 16);
                    }
#if defined(__AMDGCN__)
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#endif
                    if (st + kPF < kSteps) {
                        ring[f] = qp[static_cast<size_t>(st + kPF) * 16];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        } else {
            const int i7 = r16 & 7;
            const bool live = (i7 < Mu);
            const _Float16* const ar = ((r16 < 8) ? ahi : alo) + static_cast<size_t>(i7) * kLD;
            for (int st0 = 0; st0 < kSteps; st0 += kPF) {
#pragma unroll
                for (int f = 0; f < kPF; ++f) {
                    const int st = st0 + f;
                    const f16x16 b_frag = hc8_dequant_u4_h16(ring[f], sv[st >> 2]);
                    f16x16 a_frag = {};
                    if (live) {
                        a_frag = *reinterpret_cast<const f16x16*>(ar + st * 16);
                    }
#if defined(__AMDGCN__)
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#endif
                    if (st + kPF < kSteps) {
                        ring[f] = qp[static_cast<size_t>(st + kPF) * 16];
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        const int out_col = nt * 16 + r16;
        if (out_col < num_rows) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int r = 2 * z + half;
                if (r < Mu) {
                    const float val = HI ? acc[z] : (acc[z] + acc[z + 4] * kInvResScale);
                    sc_part[(static_cast<size_t>(kc * kS + s) * 8 + r) * kPadRows + out_col] = val;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hc_down_frag_wmma_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M
) {
    hc_down_frag_wmma_impl<false, 2560>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, 2560);
}

// High-half-only variant of `hc_down_frag_wmma_m8_f32` (halves H LDS + stores, skips residual low half).
// Grid: `(112, 1, 1)`, Block: `(128, 1, 1)`, Dynamic LDS: `M * 656 * 2 B`.
extern "C" __global__ __launch_bounds__(128)
void hc_down_frag_wmma_hi_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M
) {
    hc_down_frag_wmma_impl<true, 2560>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, 2560);
}

extern "C" __global__ __launch_bounds__(128)
void hc_down_frag_wmma_gen_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M,
    int D,
    int L
) {
    (void)L;
    if (D == 2560) {
        hc_down_frag_wmma_impl<false, 2560>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, D);
    } else if (D == 2048) {
        hc_down_frag_wmma_impl<false, 2048>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, D);
    } else {
        hc_down_frag_wmma_impl<false, 0>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, D);
    }
}

extern "C" __global__ __launch_bounds__(128)
void hc_down_frag_wmma_hi_gen_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M,
    int D,
    int L
) {
    (void)L;
    if (D == 2560) {
        hc_down_frag_wmma_impl<true, 2560>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, D);
    } else if (D == 2048) {
        hc_down_frag_wmma_impl<true, 2048>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, D);
    } else {
        hc_down_frag_wmma_impl<true, 0>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M, D);
    }
}

// S2d Step 2 (templated + generic D/L): Reduce K-chunks & streams, compute SiLU(t) hi/lo + block_inject gates.
template <int kDConst, int kLConst>
__device__ __forceinline__ void hc_mid_frag_impl(
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ sc_inv,
    _Float16* __restrict__ sc_thi,
    _Float16* __restrict__ sc_tlo,
    float* __restrict__ inject_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M,
    int D_rt,
    int L_rt
) {
    constexpr int kS = 4;
    constexpr int kKS = 4;
    constexpr float kResScale = 2048.0f;
    const int kD = (kDConst > 0) ? kDConst : D_rt;
    const int kL = (kLConst > 0) ? kLConst : L_rt;
    const int kNGR = ((num_rows + 15) / 16 + 2) / 3;
    const int kPadRows = kNGR * 48;

    __shared__ float inv_s[8][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    if (tid < Mu * kS) {
        const int r = tid / kS;
        const int s_i = tid - r * kS;
        float sq = 0.0f;
#pragma unroll
        for (int kci = 0; kci < kKS; ++kci) {
            sq += sc_pss[(static_cast<size_t>(kci) * kS + s_i) * 8 + r];
        }
        const float inv = rsqrtf(sq / static_cast<float>(kD) + eps);
        inv_s[r][s_i] = inv;
        if (blk == 0) {
            sc_inv[r * kS + s_i] = inv;
        }
    }
    __syncthreads();

    const int m_chunk = (num_rows + 3) >> 2;
    const int m0 = blk * m_chunk;
    const int m_end = (m0 + m_chunk < num_rows) ? (m0 + m_chunk) : num_rows;
    const int MG = m_end - m0;
    if (MG > 0) {
        for (int i = tid; i < Mu * MG; i += 256) {
            const int r = i / MG;
            const int m = m0 + (i - r * MG);
            float a = 0.0f;
#pragma unroll
            for (int s_i = 0; s_i < kS; ++s_i) {
                float ksum = 0.0f;
#pragma unroll
                for (int kci = 0; kci < kKS; ++kci) {
                    ksum += sc_part[(static_cast<size_t>(kci * kS + s_i) * 8 + r) * kPadRows + m];
                }
                a = __builtin_fmaf(inv_s[r][s_i], ksum, a);
            }
            const float xs = a * 0.25f;
            if (m < kL) {
                const float v = xs / (1.0f + expf(-xs));
                const _Float16 h = static_cast<_Float16>(v);
                sc_thi[r * kL + m] = h;
                sc_tlo[r * kL + m] = static_cast<_Float16>((v - static_cast<float>(h)) * kResScale);
            } else if (has_inject) {
                inject_out_m[r * kS + (m - kL)] = 2.0f / (1.0f + expf(-xs));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_mid_frag_m8_f32(
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ sc_inv,
    _Float16* __restrict__ sc_thi,
    _Float16* __restrict__ sc_tlo,
    float* __restrict__ inject_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M
) {
    hc_mid_frag_impl<2560, 320>(sc_part, sc_pss, sc_inv, sc_thi, sc_tlo, inject_out_m, num_rows, has_inject, eps, M, 2560, 320);
}

extern "C" __global__ __launch_bounds__(256)
void hc_mid_frag_gen_m8_f32(
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ sc_inv,
    _Float16* __restrict__ sc_thi,
    _Float16* __restrict__ sc_tlo,
    float* __restrict__ inject_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M,
    int D,
    int L
) {
    if (D == 2560 && L == 320) {
        hc_mid_frag_impl<2560, 320>(sc_part, sc_pss, sc_inv, sc_thi, sc_tlo, inject_out_m, num_rows, has_inject, eps, M, D, L);
    } else if (D == 2048 && L == 256) {
        hc_mid_frag_impl<2048, 256>(sc_part, sc_pss, sc_inv, sc_thi, sc_tlo, inject_out_m, num_rows, has_inject, eps, M, D, L);
    } else {
        hc_mid_frag_impl<0, 0>(sc_part, sc_pss, sc_inv, sc_thi, sc_tlo, inject_out_m, num_rows, has_inject, eps, M, D, L);
    }
}

// S2d Step 3 (templated + generic D/L): Low-VGPR fragment-order Q8 WMMA HC up + gated mix epilogue.
template <bool HI, int kDConst, int kLConst>
__device__ __forceinline__ void hc_up_frag_wmma_impl(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M,
    int D_rt,
    int L_rt
) {
    constexpr int kS = 4;
    constexpr float kInvResScale = 1.0f / 2048.0f;
    const int kD = (kDConst > 0) ? kDConst : D_rt;
    const int kL = (kLConst > 0) ? kLConst : L_rt;
    const int l_tiles = kL >> 4;
    const int half_tiles = l_tiles >> 1;
    const int half_sc = half_tiles >> 1;
    constexpr int kMaxHalfSc = (kLConst > 0) ? (kLConst >> 6) : 8;

    extern __shared__ unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    const int d0 = b * 16;
    const int s = wave & 3;
    const int kh = wave >> 2;
    const size_t urow_tile = (static_cast<size_t>(s) * kD + d0) >> 4;
    const int d_w = d0 + r16;

    const uint4* const uqp = reinterpret_cast<const uint4*>(up_frag) + (urow_tile * l_tiles + kh * half_tiles) * 16 + r16;
    f16x16* const ts = reinterpret_cast<f16x16*>(smem);
    float* const g_lds = reinterpret_cast<float*>(ts + static_cast<size_t>(HI ? 1 : 2) * Mu * l_tiles);

    auto load_ts_and_sync = [&]() {
        if constexpr (HI) {
            (void)sc_tlo;
            const int total_ts = Mu * l_tiles;
            for (int i = tid; i < total_ts; i += 256) {
                ts[i] = *reinterpret_cast<const f16x16*>(sc_thi + static_cast<size_t>(i) * 16);
            }
        } else {
            const int total_ts = 2 * Mu * l_tiles;
            for (int i = tid; i < total_ts; i += 256) {
                const int hl = i / (Mu * l_tiles);
                const int rem = i - hl * (Mu * l_tiles);
                ts[i] = *reinterpret_cast<const f16x16*>((hl ? sc_tlo : sc_thi) + static_cast<size_t>(rem) * 16);
            }
        }
        __syncthreads();
    };

    const int i7 = r16 & 7;
    const bool live = HI ? (r16 < Mu) : (i7 < Mu);
    const f16x16* const ar = HI
        ? (ts + static_cast<size_t>(live ? r16 : 0) * l_tiles + kh * half_tiles)
        : (ts + static_cast<size_t>((r16 < 8 ? 0 : Mu) + i7) * l_tiles + kh * half_tiles);
    f32x8 acc = {};

    if constexpr (kLConst > 0) {
        uint4 q_ring[4];
        uint16_t sc_reg[kMaxHalfSc];
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            if (f < half_tiles) {
                q_ring[f] = uqp[static_cast<size_t>(f) * 16];
            }
        }
#pragma unroll
        for (int gg = 0; gg < half_sc; ++gg) {
            sc_reg[gg] = up_sc[(static_cast<size_t>(s) * (half_sc * 2) + kh * half_sc + gg) * kD + d_w];
        }
        load_ts_and_sync();
#pragma unroll
        for (int st = 0; st < half_tiles; ++st) {
            const f16x16 bw = hc8_dequant_u4_h16(q_ring[st & 3], sc_reg[st >> 1]);
            f16x16 a_frag = {};
            if (live) a_frag = ar[st];
#if defined(__AMDGCN__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bw, acc);
#endif
            if (st + 4 < half_tiles) q_ring[st & 3] = uqp[static_cast<size_t>(st + 4) * 16];
            __builtin_amdgcn_sched_barrier(0);
        }
    } else {
        load_ts_and_sync();
#pragma nounroll
        for (int g = 0; g < half_sc; ++g) {
            const uint16_t sc = up_sc[(static_cast<size_t>(s) * (half_sc * 2) + kh * half_sc + g) * kD + d_w];
            const uint4 q0 = uqp[static_cast<size_t>(2 * g) * 16];
            const uint4 q1 = uqp[static_cast<size_t>(2 * g + 1) * 16];
            const f16x16 bw0 = hc8_dequant_u4_h16(q0, sc);
            const f16x16 bw1 = hc8_dequant_u4_h16(q1, sc);
            f16x16 a0 = {}, a1 = {};
            if (live) {
                a0 = ar[2 * g];
                a1 = ar[2 * g + 1];
            }
#if defined(__AMDGCN__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bw0, acc);
            __builtin_amdgcn_sched_barrier(0);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bw1, acc);
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
    }

#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int r = 2 * z + half;
        if (r < Mu) {
            const float val = HI ? acc[z] : (acc[z] + acc[z + 4] * kInvResScale);
            g_lds[((kh * 4 + s) * Mu + r) * 17 + r16] = val;
        }
    }
    __syncthreads();

    const int er = tid >> 4;
    if (er < Mu) {
        const int ec = tid & 15;
        const int d_e = d0 + ec;
        float mix = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float gs = g_lds[(st * Mu + er) * 17 + ec] + g_lds[((4 + st) * Mu + er) * 17 + ec];
            const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d_e]);
            const float hv = H_m[(static_cast<size_t>(er) * kS + st) * kD + d_e];
            const float iv = sc_inv[er * kS + st];
            mix += (1.0f / (1.0f + expf(-gs))) * hv * iv * nrm;
        }
        x_out_m[static_cast<size_t>(er) * kD + d_e] = f16_round_f32(mix * 0.25f);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_frag_wmma_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M
) {
    hc_up_frag_wmma_impl<false, 2560, 320>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, 2560, 320);
}

// High-half-only variant of `hc_up_frag_wmma_m8_f32` (halves `t` LDS, ignores `sc_tlo`).
// Grid: `(160, 1, 1)`, Block: `(256, 1, 1)`, Dynamic LDS: `M * (20 * 32 + 8 * 17 * 4) B`.
extern "C" __global__ __launch_bounds__(256)
void hc_up_frag_wmma_hi_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M
) {
    hc_up_frag_wmma_impl<true, 2560, 320>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, 2560, 320);
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_frag_wmma_gen_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M,
    int D,
    int L
) {
    if (D == 2560 && L == 320) {
        hc_up_frag_wmma_impl<false, 2560, 320>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, D, L);
    } else if (D == 2048 && L == 256) {
        hc_up_frag_wmma_impl<false, 2048, 256>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, D, L);
    } else {
        hc_up_frag_wmma_impl<false, 0, 0>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, D, L);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_frag_wmma_hi_gen_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M,
    int D,
    int L
) {
    if (D == 2560 && L == 320) {
        hc_up_frag_wmma_impl<true, 2560, 320>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, D, L);
    } else if (D == 2048 && L == 256) {
        hc_up_frag_wmma_impl<true, 2048, 256>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, D, L);
    } else {
        hc_up_frag_wmma_impl<true, 0, 0>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M, D, L);
    }
}

// Fused S2d Step 2+3: overlap `hc_up` Q8 weight prefetch with LDS `hc_mid` reduction + WMMA gated mix.
// Grid: `(160, 1, 1)`, Block: `(256, 1, 1)`, Dynamic LDS: `M * (2 * 20 * 32 + 8 * 17 * 4) B`.
extern "C" __global__ __launch_bounds__(256)
void hc_mid_up_frag_wmma_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ inject_out_m,
    float* __restrict__ x_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M
) {
    constexpr int kD = 2560;
    constexpr int kS = 4;
    constexpr int kL = 320;
    constexpr int kKS = 4;
    constexpr int kPadRows = 336;
    constexpr float kResScale = 2048.0f;
    constexpr float kInvResScale = 1.0f / 2048.0f;

    extern __shared__ unsigned char smem[];
    __shared__ float inv_s[8][4];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    const int d0 = b * 16;
    const int s = wave & 3;
    const int kh = wave >> 2;
    const size_t urow_tile = (static_cast<size_t>(s) * kD + d0) >> 4;
    const int d_w = d0 + r16;

    const uint4* const uqp = reinterpret_cast<const uint4*>(up_frag) + (urow_tile * 20 + kh * 10) * 16 + r16;
    uint4 q_ring[4];
    uint16_t sc_reg[5];
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        q_ring[f] = uqp[static_cast<size_t>(f) * 16];
    }
#pragma unroll
    for (int gg = 0; gg < 5; ++gg) {
        sc_reg[gg] = up_sc[(static_cast<size_t>(s) * 10 + kh * 5 + gg) * kD + d_w];
    }

    if (tid < Mu * kS) {
        const int r = tid / kS;
        const int s_i = tid - r * kS;
        float sq = 0.0f;
#pragma unroll
        for (int kci = 0; kci < kKS; ++kci) {
            sq += sc_pss[(static_cast<size_t>(kci) * kS + s_i) * 8 + r];
        }
        inv_s[r][s_i] = rsqrtf(sq / static_cast<float>(kD) + eps);
    }
    __syncthreads();

    f16x16* const ts = reinterpret_cast<f16x16*>(smem);
    _Float16* const thi_lds = reinterpret_cast<_Float16*>(ts);
    _Float16* const tlo_lds = thi_lds + static_cast<size_t>(Mu) * kL;
    float* const g_lds = reinterpret_cast<float*>(ts + static_cast<size_t>(2) * Mu * 20);

    const int total_ts_h = Mu * kL;
    for (int i = tid; i < total_ts_h; i += 256) {
        const int r = i / kL;
        const int m = i - r * kL;
        float a = 0.0f;
#pragma unroll
        for (int s_i = 0; s_i < kS; ++s_i) {
            float ksum = 0.0f;
#pragma unroll
            for (int kci = 0; kci < kKS; ++kci) {
                ksum += sc_part[(static_cast<size_t>(kci * kS + s_i) * 8 + r) * kPadRows + m];
            }
            a = __builtin_fmaf(inv_s[r][s_i], ksum, a);
        }
        const float xs = a * 0.25f;
        const float v = xs / (1.0f + expf(-xs));
        const _Float16 h = static_cast<_Float16>(v);
        thi_lds[i] = h;
        tlo_lds[i] = static_cast<_Float16>((v - static_cast<float>(h)) * kResScale);
    }
    if (b == 0 && has_inject && tid < Mu * kS) {
        const int r = tid / kS;
        const int j = tid - r * kS;
        const int m = kL + j;
        if (m < num_rows) {
            float a = 0.0f;
#pragma unroll
            for (int s_i = 0; s_i < kS; ++s_i) {
                float ksum = 0.0f;
#pragma unroll
                for (int kci = 0; kci < kKS; ++kci) {
                    ksum += sc_part[(static_cast<size_t>(kci * kS + s_i) * 8 + r) * kPadRows + m];
                }
                a = __builtin_fmaf(inv_s[r][s_i], ksum, a);
            }
            const float xs = a * 0.25f;
            inject_out_m[r * kS + j] = 2.0f / (1.0f + expf(-xs));
        }
    }
    __syncthreads();

    const int i7 = r16 & 7;
    const bool live = (i7 < Mu);
    const f16x16* const ar = ts + static_cast<size_t>((r16 < 8 ? 0 : Mu) + i7) * 20 + kh * 10;
    f32x8 acc = {};
#pragma unroll
    for (int st = 0; st < 10; ++st) {
        const f16x16 bw = hc8_dequant_u4_h16(q_ring[st & 3], sc_reg[st >> 1]);
        f16x16 a_frag = {};
        if (live) {
            a_frag = ar[st];
        }
#if defined(__AMDGCN__)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bw, acc);
#endif
        if (st + 4 < 10) {
            q_ring[st & 3] = uqp[static_cast<size_t>(st + 4) * 16];
        }
        __builtin_amdgcn_sched_barrier(0);
    }

#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int r = 2 * z + half;
        if (r < Mu) {
            g_lds[((kh * 4 + s) * Mu + r) * 17 + r16] = acc[z] + acc[z + 4] * kInvResScale;
        }
    }
    __syncthreads();

    const int er = tid >> 4;
    if (er < Mu) {
        const int ec = tid & 15;
        const int d_e = d0 + ec;
        float mix = 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const float gs = g_lds[(st * Mu + er) * 17 + ec] + g_lds[((4 + st) * Mu + er) * 17 + ec];
            const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d_e]);
            const float hv = H_m[(static_cast<size_t>(er) * kS + st) * kD + d_e];
            const float iv = inv_s[er][st];
            mix += (1.0f / (1.0f + expf(-gs))) * hv * iv * nrm;
        }
        x_out_m[static_cast<size_t>(er) * kD + d_e] = f16_round_f32(mix * 0.25f);
    }
}

// High-BW S2d Step 1: templated K-chunked fragment WMMA + single-pass `H_m` load.
// Grid: `(kNGR * 16, 1, 1)`, Block: `(128, 1, 1)`, Dynamic LDS: `(kHiOnly ? 1 : 2) * M * (kKC + 16) * 2 B`.
template <int kD, int kKC, int kNGR, int kGT = 3, int kPadRows = (kNGR * kGT * 16), int kPF = 8, bool kHiOnly = false>
__device__ __forceinline__ void hc_down_bw_m8_impl(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M
) {
    constexpr int kS = 4;
    constexpr int kW = kS * kD;
    constexpr int kSteps = kKC >> 4;
    constexpr int kLD = kKC + 16;
    constexpr int kV = kKC >> 2;
    constexpr int kRedJ = kV >> 4;
    constexpr float kResScale = 2048.0f;
    constexpr float kInvResScale = 1.0f / 2048.0f;

    extern __shared__ unsigned char smem[];
    __shared__ float s_sq[8][kV];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int blk = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    _Float16* const ahi = reinterpret_cast<_Float16*>(smem);
    _Float16* const alo = kHiOnly ? nullptr : (ahi + static_cast<size_t>(Mu) * kLD);

    const int ntg = blk % kNGR;
    const int s = (blk / kNGR) % kS;
    const int kc = blk / (kNGR * kS);
    const int nt = ntg * kGT + wave;
    const bool work = (wave < kGT) && (nt * 16 < num_rows);

    const uint4* const qp = reinterpret_cast<const uint4*>(fn_frag)
        + (static_cast<size_t>(nt) * (kW >> 4) + static_cast<size_t>(s) * (kD >> 4) + static_cast<size_t>(kc) * kSteps) * 16
        + r16;
    uint4 ring[kPF];
    uint16_t sv[kSteps >> 2];
    if (work) {
        const int sc_row = (nt * 16 + r16 < num_rows) ? (nt * 16 + r16) : (num_rows - 1);
        const uint16_t* const sp = fn_sc
            + static_cast<size_t>(sc_row) * (kW >> 6)
            + static_cast<size_t>(s) * (kD >> 6)
            + static_cast<size_t>(kc) * (kKC >> 6);
#pragma unroll
        for (int f = 0; f < kPF; ++f) {
            ring[f] = qp[static_cast<size_t>(f) * 16];
        }
#pragma unroll
        for (int g = 0; g < (kSteps >> 2); ++g) {
            sv[g] = sp[g];
        }
    }

    const float* const hs = H_m + static_cast<size_t>(s) * kD + static_cast<size_t>(kc) * kKC;
    {
        const int total_h = Mu * kV;
        for (int idx = tid; idx < total_h; idx += 128) {
            const int r = idx / kV;
            const int k4 = idx - r * kV;
            const float4 v = *reinterpret_cast<const float4*>(hs + static_cast<size_t>(r) * kW + k4 * 4);
            typedef _Float16 h4_t __attribute__((ext_vector_type(4)));
            const _Float16 h0 = static_cast<_Float16>(v.x);
            const _Float16 h1 = static_cast<_Float16>(v.y);
            const _Float16 h2 = static_cast<_Float16>(v.z);
            const _Float16 h3 = static_cast<_Float16>(v.w);
            const h4_t hi4 = {h0, h1, h2, h3};
            *reinterpret_cast<h4_t*>(&ahi[static_cast<size_t>(r) * kLD + k4 * 4]) = hi4;
            if (!kHiOnly) {
                const h4_t lo4 = {
                    static_cast<_Float16>((v.x - static_cast<float>(h0)) * kResScale),
                    static_cast<_Float16>((v.y - static_cast<float>(h1)) * kResScale),
                    static_cast<_Float16>((v.z - static_cast<float>(h2)) * kResScale),
                    static_cast<_Float16>((v.w - static_cast<float>(h3)) * kResScale)
                };
                *reinterpret_cast<h4_t*>(&alo[static_cast<size_t>(r) * kLD + k4 * 4]) = lo4;
            }
            if (ntg == 0) {
                float s4 = __builtin_fmaf(v.x, v.x, 0.0f);
                s4 = __builtin_fmaf(v.y, v.y, s4);
                s4 = __builtin_fmaf(v.z, v.z, s4);
                s4 = __builtin_fmaf(v.w, v.w, s4);
                s_sq[r][k4] = s4;
            }
        }
    }
    __syncthreads();

    if (ntg == 0 && wave == 3) {
        for (int r = half; r < Mu; r += 2) {
            float sq = 0.0f;
#pragma unroll
            for (int j = 0; j < kRedJ; ++j) {
                sq += s_sq[r][j * 16 + r16];
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                sq += __shfl_xor(sq, o);
            }
            if (r16 == 0) {
                sc_pss[(static_cast<size_t>(kc) * kS + s) * 8 + r] = sq;
            }
        }
    }

    if (work) {
        const int i7 = r16 & 7;
        const bool live = kHiOnly ? (r16 < Mu) : (i7 < Mu);
        const _Float16* const ar = kHiOnly
            ? (ahi + static_cast<size_t>(r16) * kLD)
            : (((r16 < 8) ? ahi : alo) + static_cast<size_t>(i7) * kLD);
        f32x8 acc = {};
#pragma unroll
        for (int st0 = 0; st0 < kSteps; st0 += kPF) {
#pragma unroll
            for (int f = 0; f < kPF; ++f) {
                const int st = st0 + f;
                const f16x16 b_frag = hc8_dequant_u4_h16(ring[f], sv[st >> 2]);
                f16x16 a_frag = {};
                if (live) {
                    a_frag = *reinterpret_cast<const f16x16*>(ar + st * 16);
                }
#if defined(__AMDGCN__)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
#endif
                if (st + kPF < kSteps) {
                    ring[f] = qp[static_cast<size_t>(st + kPF) * 16];
                }
            }
        }
        const int out_col = nt * 16 + r16;
        if (out_col < num_rows) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int r = 2 * z + half;
                if (r < Mu) {
                    sc_part[(static_cast<size_t>(kc * kS + s) * 8 + r) * kPadRows + out_col] =
                        kHiOnly ? acc[z] : (acc[z] + acc[z + 4] * kInvResScale);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void hc_down_bw_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M
) {
    hc_down_bw_m8_impl<2560, 640, 7>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M);
}

extern "C" __global__ __launch_bounds__(128)
void hc_down_bw_d2048_m8_f32(
    const uint8_t* __restrict__ fn_frag,
    const uint16_t* __restrict__ fn_sc,
    const float* __restrict__ H_m,
    float* __restrict__ sc_part,
    float* __restrict__ sc_pss,
    int num_rows,
    int M
) {
    hc_down_bw_m8_impl<2048, 512, 5, 4, 288, 4, true>(fn_frag, fn_sc, H_m, sc_part, sc_pss, num_rows, M);
}

// High-BW S2d Step 2: All 40 CUs active (`(40, 1, 1)`, 64 threads/CU) reducing 4 K-chunks.
template <int kD, int kL, int kNGR, int kPadRows = (kNGR * 48)>
__device__ __forceinline__ void hc_mid_bw_m8_impl(
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ sc_inv,
    _Float16* __restrict__ sc_thi,
    _Float16* __restrict__ sc_tlo,
    float* __restrict__ inject_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M
) {
    constexpr int kS = 4;
    constexpr int kKS = 4;
    constexpr float kResScale = 2048.0f;

    __shared__ float inv_s[8][4];
    const int tid = static_cast<int>(threadIdx.x);
    const int blk = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    if (tid < Mu * kS) {
        const int r = tid / kS;
        const int s_i = tid - r * kS;
        float sq = 0.0f;
#pragma unroll
        for (int kci = 0; kci < kKS; ++kci) {
            sq += sc_pss[(static_cast<size_t>(kci) * kS + s_i) * 8 + r];
        }
        const float inv = rsqrtf(sq / static_cast<float>(kD) + eps);
        inv_s[r][s_i] = inv;
        if (blk == 0) {
            sc_inv[r * kS + s_i] = inv;
        }
    }
    __syncthreads();

    const int m0 = blk * 9;
    const int m_end = (m0 + 9 < num_rows) ? (m0 + 9) : num_rows;
    const int MG = m_end - m0;
    if (MG > 0) {
        for (int i = tid; i < Mu * MG; i += 64) {
            const int r = i / MG;
            const int m = m0 + (i - r * MG);
            float a = 0.0f;
#pragma unroll
            for (int s_i = 0; s_i < kS; ++s_i) {
                float ksum = 0.0f;
#pragma unroll
                for (int kci = 0; kci < kKS; ++kci) {
                    ksum += sc_part[(static_cast<size_t>(kci * kS + s_i) * 8 + r) * kPadRows + m];
                }
                a = __builtin_fmaf(inv_s[r][s_i], ksum, a);
            }
            const float xs = a * 0.25f;
            if (m < kL) {
                const float v = xs / (1.0f + expf(-xs));
                const _Float16 h = static_cast<_Float16>(v);
                sc_thi[r * kL + m] = h;
                if (sc_tlo != nullptr) {
                    sc_tlo[r * kL + m] = static_cast<_Float16>((v - static_cast<float>(h)) * kResScale);
                }
            } else if (has_inject) {
                inject_out_m[r * kS + (m - kL)] = 2.0f / (1.0f + expf(-xs));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(64)
void hc_mid_bw_m8_f32(
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ sc_inv,
    _Float16* __restrict__ sc_thi,
    _Float16* __restrict__ sc_tlo,
    float* __restrict__ inject_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M
) {
    hc_mid_bw_m8_impl<2560, 320, 7>(sc_part, sc_pss, sc_inv, sc_thi, sc_tlo, inject_out_m, num_rows, has_inject, eps, M);
}

extern "C" __global__ __launch_bounds__(64)
void hc_mid_bw_d2048_m8_f32(
    const float* __restrict__ sc_part,
    const float* __restrict__ sc_pss,
    float* __restrict__ sc_inv,
    _Float16* __restrict__ sc_thi,
    _Float16* __restrict__ sc_tlo,
    float* __restrict__ inject_out_m,
    int num_rows,
    int has_inject,
    float eps,
    int M
) {
    hc_mid_bw_m8_impl<2048, 256, 6, 288>(sc_part, sc_pss, sc_inv, sc_thi, sc_tlo, inject_out_m, num_rows, has_inject, eps, M);
}

// High-BW S2d Step 3 (32 cols/blk for D=2560, 16 cols/blk for D=2048).
template <int kD, int kL, int kColsPerBlk = 32, bool kHiOnly = false>
__device__ __forceinline__ void hc_up_bw_m8_impl(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M
) {
    constexpr int kS = 4;
    constexpr int kLSteps = kL >> 4;
    constexpr int kScGroups = kL >> 5;
    constexpr float kInvResScale = 1.0f / 2048.0f;
    constexpr int kBlkThreads = (kColsPerBlk == 16) ? 128 : 256;
    constexpr int kGStride = kColsPerBlk + 1;

    extern __shared__ unsigned char smem[];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int b = static_cast<int>(blockIdx.x);
    const int Mu = __builtin_amdgcn_readfirstlane(M);

    const int d0 = b * kColsPerBlk;
    const int s = wave & 3;
    const int dt = (kColsPerBlk == 16) ? 0 : (wave >> 2);
    const size_t urow_tile = (static_cast<size_t>(s) * kD + d0 + dt * 16) >> 4;
    const int d_w = d0 + dt * 16 + r16;

    const uint4* const uqp = reinterpret_cast<const uint4*>(up_frag) + urow_tile * kLSteps * 16 + r16;
    uint4 q_ring[4];
    uint16_t sc_reg[kScGroups];
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        q_ring[f] = uqp[static_cast<size_t>(f) * 16];
    }
#pragma unroll
    for (int gg = 0; gg < kScGroups; ++gg) {
        sc_reg[gg] = up_sc[(static_cast<size_t>(s) * kScGroups + gg) * kD + d_w];
    }

    f16x16* const ts = reinterpret_cast<f16x16*>(smem);
    float* const g_lds = reinterpret_cast<float*>(ts + static_cast<size_t>(kHiOnly ? 1 : 2) * Mu * kLSteps);

    const int total_ts = (kHiOnly ? 1 : 2) * Mu * kLSteps;
    for (int i = tid; i < total_ts; i += kBlkThreads) {
        if (kHiOnly) {
            ts[i] = *reinterpret_cast<const f16x16*>(sc_thi + static_cast<size_t>(i) * 16);
        } else {
            const int hl = i / (Mu * kLSteps);
            const int rem = i - hl * (Mu * kLSteps);
            ts[i] = *reinterpret_cast<const f16x16*>((hl ? sc_tlo : sc_thi) + static_cast<size_t>(rem) * 16);
        }
    }
    __syncthreads();

    const int i7 = r16 & 7;
    const bool live = kHiOnly ? (r16 < Mu) : (i7 < Mu);
    const f16x16* const ar = kHiOnly
        ? (ts + static_cast<size_t>(r16) * kLSteps)
        : (ts + static_cast<size_t>((r16 < 8 ? 0 : Mu) + i7) * kLSteps);
    f32x8 acc = {};
#pragma unroll
    for (int st = 0; st < kLSteps; ++st) {
        const f16x16 bw = hc8_dequant_u4_h16(q_ring[st & 3], sc_reg[st >> 1]);
        f16x16 a_frag = {};
        if (live) {
            a_frag = ar[st];
        }
#if defined(__AMDGCN__)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bw, acc);
#endif
        if (st + 4 < kLSteps) {
            q_ring[st & 3] = uqp[static_cast<size_t>(st + 4) * 16];
        }
    }

#pragma unroll
    for (int z = 0; z < 4; ++z) {
        const int r = 2 * z + half;
        if (r < Mu) {
            g_lds[(static_cast<size_t>(s) * Mu + r) * kGStride + dt * 16 + r16] =
                kHiOnly ? acc[z] : (acc[z] + acc[z + 4] * kInvResScale);
        }
    }
    __syncthreads();

    if (kColsPerBlk == 16) {
        for (int idx = tid; idx < Mu * 16; idx += 128) {
            const int er = idx >> 4;
            const int ec = idx & 15;
            const int d_e = d0 + ec;
            float mix = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float gs = g_lds[(static_cast<size_t>(st) * Mu + er) * kGStride + ec];
                const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d_e]);
                const float hv = H_m[(static_cast<size_t>(er) * kS + st) * kD + d_e];
                const float iv = sc_inv[er * kS + st];
                mix += (1.0f / (1.0f + expf(-gs))) * hv * iv * nrm;
            }
            x_out_m[static_cast<size_t>(er) * kD + d_e] = f16_round_f32(mix * 0.25f);
        }
    } else {
        const int er = tid >> 5;
        if (er < Mu) {
            const int ec = tid & 31;
            const int d_e = d0 + ec;
            float mix = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const float gs = g_lds[(static_cast<size_t>(st) * Mu + er) * kGStride + ec];
                const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * kD + d_e]);
                const float hv = H_m[(static_cast<size_t>(er) * kS + st) * kD + d_e];
                const float iv = sc_inv[er * kS + st];
                mix += (1.0f / (1.0f + expf(-gs))) * hv * iv * nrm;
            }
            x_out_m[static_cast<size_t>(er) * kD + d_e] = f16_round_f32(mix * 0.25f);
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_up_bw_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M
) {
    hc_up_bw_m8_impl<2560, 320>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M);
}

extern "C" __global__ __launch_bounds__(128)
void hc_up_bw_d2048_m8_f32(
    const uint8_t* __restrict__ up_frag,
    const uint16_t* __restrict__ up_sc,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ H_m,
    const float* __restrict__ sc_inv,
    const _Float16* __restrict__ sc_thi,
    const _Float16* __restrict__ sc_tlo,
    float* __restrict__ x_out_m,
    int M
) {
    hc_up_bw_m8_impl<2048, 256, 16, true>(up_frag, up_sc, norm_f16, H_m, sc_inv, sc_thi, sc_tlo, x_out_m, M);
}



// ---------- M4: Plug-and-Play Steering & LoRA Addon Kernels ----------

__device__ __forceinline__ void steering_hc_block_core(
    float* __restrict__ fp32_ptr,
    uint16_t* __restrict__ f16_ptr,
    size_t row_off,
    const float* __restrict__ basis,
    float eff_scale,
    int mode,
    int rank,
    int D
) {
    if (eff_scale == 0.0f) return;
    const int tid = static_cast<int>(threadIdx.x);

    if (mode == 0) {
        // Vector addition: h += eff_scale * basis[0..D]
        if (fp32_ptr) {
            float* x = fp32_ptr + row_off;
            for (int d = tid; d < D; d += 256) {
                x[d] = __builtin_fmaf(eff_scale, basis[d], x[d]);
            }
        } else {
            uint16_t* x = f16_ptr + row_off;
            for (int d = tid; d < D; d += 256) {
                const float v = __builtin_fmaf(eff_scale, basis[d], f16_bits_to_f32(x[d]));
                x[d] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v)));
            }
        }
        return;
    }

    // Orthogonal subspace removal (WARMIND rank-2 or Cudecnik rank-1 projection):
    // x' = x - eff_scale * sum_{r=0..rank-1} dot(x, b_r) * b_r
    __shared__ float s_dots[8][4];
    __shared__ float s_coeff[4];
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int k_rank = (rank > 4) ? 4 : ((rank < 1) ? 1 : rank);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (fp32_ptr) {
        const float* x = fp32_ptr + row_off;
        for (int d = tid; d < D; d += 256) {
            const float xv = x[d];
            for (int r = 0; r < k_rank; ++r) {
                acc[r] = __builtin_fmaf(xv, basis[static_cast<size_t>(r) * D + d], acc[r]);
            }
        }
    } else {
        const uint16_t* x = f16_ptr + row_off;
        for (int d = tid; d < D; d += 256) {
            const float xv = f16_bits_to_f32(x[d]);
            for (int r = 0; r < k_rank; ++r) {
                acc[r] = __builtin_fmaf(xv, basis[static_cast<size_t>(r) * D + d], acc[r]);
            }
        }
    }

    for (int r = 0; r < k_rank; ++r) {
        float w = acc[r];
        for (int off = 16; off > 0; off >>= 1) {
            w += __shfl_xor(w, off, 32);
        }
        if (lane == 0) {
            s_dots[wave][r] = w;
        }
    }
    __syncthreads();

    if (tid < k_rank) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot += s_dots[w][tid];
        }
        s_coeff[tid] = eff_scale * tot;
    }
    __syncthreads();

    if (fp32_ptr) {
        float* x = fp32_ptr + row_off;
        for (int d = tid; d < D; d += 256) {
            float xv = x[d];
            for (int r = 0; r < k_rank; ++r) {
                xv = __builtin_fmaf(-s_coeff[r], basis[static_cast<size_t>(r) * D + d], xv);
            }
            x[d] = xv;
        }
    } else {
        uint16_t* x = f16_ptr + row_off;
        for (int d = tid; d < D; d += 256) {
            float xv = f16_bits_to_f32(x[d]);
            for (int r = 0; r < k_rank; ++r) {
                xv = __builtin_fmaf(-s_coeff[r], basis[static_cast<size_t>(r) * D + d], xv);
            }
            x[d] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(xv)));
        }
    }
}

// Grid: (M, S, 1), Block: (256, 1, 1). hc_msd has shape [M, S, D] in FP32.
extern "C" __global__ __launch_bounds__(256)
void steering_apply_hc_f32(
    float* __restrict__ hc_msd,
    const float* __restrict__ basis,
    float eff_scale,
    int mode,
    int rank,
    int M,
    int S,
    int D
) {
    const int m = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (m >= M || s >= S) return;
    const size_t row_off = (static_cast<size_t>(m) * S + s) * D;
    steering_hc_block_core(hc_msd, nullptr, row_off, basis, eff_scale, mode, rank, D);
}

// Grid: (M, S, 1), Block: (256, 1, 1). hc_smd_f16 has shape [S, m_pitch, D] in FP16.
extern "C" __global__ __launch_bounds__(256)
void steering_apply_hc_f16(
    uint16_t* __restrict__ hc_smd_f16,
    const float* __restrict__ basis,
    float eff_scale,
    int mode,
    int rank,
    int M,
    int S,
    int D,
    int m_pitch
) {
    const int m = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (m >= M || s >= S) return;
    const size_t row_off = (static_cast<size_t>(s) * m_pitch + m) * D;
    steering_hc_block_core(nullptr, hc_smd_f16, row_off, basis, eff_scale, mode, rank, D);
}

// tmp_f32[m, r] = dot(x[m, 0..K], A_f16[r, 0..K]). Grid: (R, M, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void lora_a_f16_f32(
    const uint16_t* __restrict__ x_f16_opt,
    const float* __restrict__ x_f32_opt,
    const uint16_t* __restrict__ a_f16,
    float* __restrict__ tmp_f32,
    int M,
    int K,
    int R
) {
    __shared__ float s_sum[8];
    const int r = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (r >= R || m >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const size_t a_row = static_cast<size_t>(r) * K;
    const size_t x_row = static_cast<size_t>(m) * K;

    float acc = 0.0f;
    if (x_f16_opt) {
        for (int k = tid; k < K; k += 256) {
            const float xv = f16_bits_to_f32(x_f16_opt[x_row + k]);
            const float av = f16_bits_to_f32(a_f16[a_row + k]);
            acc = __builtin_fmaf(xv, av, acc);
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            const float xv = x_f32_opt[x_row + k];
            const float av = f16_bits_to_f32(a_f16[a_row + k]);
            acc = __builtin_fmaf(xv, av, acc);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    if (lane == 0) {
        s_sum[wave] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) {
            tot += s_sum[w];
        }
        tmp_f32[static_cast<size_t>(m) * R + r] = tot;
    }
}

// out[m * y_stride + y_col_off + n] += eff_scale * dot(tmp_f32[m, 0..R], B_f16[n, 0..R]). Grid: (ceil(N/256), M, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void lora_b_add_f16_f32(
    const float* __restrict__ tmp_f32,
    const uint16_t* __restrict__ b_f16,
    float* __restrict__ y_f32_opt,
    uint16_t* __restrict__ y_f16_opt,
    float eff_scale,
    int M,
    int N,
    int R,
    int y_row_stride,
    int y_col_off
) {
    __shared__ float s_tmp[256];
    const int tid = static_cast<int>(threadIdx.x);
    const int n = static_cast<int>(blockIdx.x) * 256 + tid;
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M) return;

    const float* tmp_row = tmp_f32 + static_cast<size_t>(m) * R;
    const size_t b_row = static_cast<size_t>(n) * R;
    float acc = 0.0f;

    for (int r0 = 0; r0 < R; r0 += 256) {
        const int r_tile = (R - r0 < 256) ? (R - r0) : 256;
        if (tid < r_tile) {
            s_tmp[tid] = tmp_row[r0 + tid];
        }
        __syncthreads();
        if (n < N) {
            for (int r = 0; r < r_tile; ++r) {
                const float bv = f16_bits_to_f32(b_f16[b_row + r0 + r]);
                acc = __builtin_fmaf(s_tmp[r], bv, acc);
            }
        }
        __syncthreads();
    }

    if (n < N) {
        const size_t stride = (y_row_stride > 0) ? static_cast<size_t>(y_row_stride) : static_cast<size_t>(N);
        const size_t out_idx = static_cast<size_t>(m) * stride + static_cast<size_t>(y_col_off) + n;
        if (y_f32_opt) {
            y_f32_opt[out_idx] = __builtin_fmaf(eff_scale, acc, y_f32_opt[out_idx]);
        } else if (y_f16_opt) {
            const float cur = f16_bits_to_f32(y_f16_opt[out_idx]);
            y_f16_opt[out_idx] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(__builtin_fmaf(eff_scale, acc, cur))));
        }
    }
}


// ---------- M5: Looping-Adapter & Native GPU DFlash2 Kernels ----------

__device__ __forceinline__ float block_rms_256(const float* x, int D, __shared__ float* s_red) {
    const int tid = static_cast<int>(threadIdx.x);
    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = x[d];
        ss = __builtin_fmaf(v, v, ss);
    }
    const float tot = block_sum_f32<256>(ss, s_red);
    return sqrtf(tot / static_cast<float>(D) + 1e-6f);
}

// Project (src / src_rms) through down[S, R, D] and up[S, R, D], accumulating into s_proj[64].
// Reads are coalesced along d for zero register spills. R <= 64.
__device__ __forceinline__ void stream_mixer_project(
    const float* __restrict__ src_row,
    float inv_src_rms,
    const float* __restrict__ down_srd,
    int D,
    int R,
    __shared__ float* s_red_base,
    __shared__ float* s_proj
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    for (int r0 = 0; r0 < R; r0 += 4) {
        const int r_cnt = (R - r0 < 4) ? (R - r0) : 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int d = tid; d < D; d += 256) {
            const float xv = src_row[d] * inv_src_rms;
            for (int ri = 0; ri < r_cnt; ++ri) {
                acc[ri] = __builtin_fmaf(xv, down_srd[static_cast<size_t>(r0 + ri) * D + d], acc[ri]);
            }
        }
        for (int ri = 0; ri < r_cnt; ++ri) {
            float w = acc[ri];
            for (int off = 16; off > 0; off >>= 1) {
                w += __shfl_xor(w, off, 32);
            }
            if (lane == 0) {
                s_red_base[wave * 4 + ri] = w;
            }
        }
        __syncthreads();
        if (tid < r_cnt) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) {
                tot += s_red_base[w * 4 + tid];
            }
            s_proj[r0 + tid] = tot;
        }
        __syncthreads();
    }
}

// Grid: (M, S, 1), Block: (256, 1, 1). down & up are transposed to [S, R, D] for coalesced access.
extern "C" __global__ __launch_bounds__(256)
void loop_enter_f32(
    const float* __restrict__ anchor,
    const float* __restrict__ prev,
    const float* __restrict__ carry_tanh,
    const float* __restrict__ entry_down_srd,
    const float* __restrict__ entry_up_srd,
    float* __restrict__ out,
    int M,
    int S,
    int D,
    int R
) {
    __shared__ float s_red[32];
    __shared__ float s_proj[64];
    const int m = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (m >= M || s >= S) return;

    const int tid = static_cast<int>(threadIdx.x);
    const size_t row_off = (static_cast<size_t>(m) * S + s) * D;
    const float rms_a = block_rms_256(anchor + row_off, D, s_red);
    const float rms_p = block_rms_256(prev + row_off, D, s_red);
    const float inv_rms_p = 1.0f / rms_p;
    const size_t sr_base = static_cast<size_t>(s) * R * D;

    stream_mixer_project(prev + row_off, inv_rms_p, entry_down_srd + sr_base, D, R, s_red, s_proj);

    const float carry = carry_tanh[s];
    const float align_sc = rms_a * inv_rms_p;
    const float* a_row = anchor + row_off;
    const float* p_row = prev + row_off;
    float* o_row = out + row_off;
    const float* up_sr = entry_up_srd + sr_base;

    for (int d = tid; d < D; d += 256) {
        float mix = 0.0f;
        for (int r = 0; r < R; ++r) {
            mix = __builtin_fmaf(s_proj[r], up_sr[static_cast<size_t>(r) * D + d], mix);
        }
        const float av = a_row[d];
        const float aligned = p_row[d] * align_sc;
        o_row[d] = __builtin_fmaf(carry, aligned - av, __builtin_fmaf(mix, rms_a, av));
    }
}

// Grid: (M, S, 1), Block: (256, 1, 1). state[m,s] += rms(state) * (up(down(prev / rms(prev)))).
extern "C" __global__ __launch_bounds__(256)
void loop_mix_f32(
    float* __restrict__ state,
    const float* __restrict__ prev_tap,
    const float* __restrict__ mix_down_srd,
    const float* __restrict__ mix_up_srd,
    int M,
    int S,
    int D,
    int R
) {
    __shared__ float s_red[32];
    __shared__ float s_proj[64];
    const int m = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (m >= M || s >= S) return;

    const int tid = static_cast<int>(threadIdx.x);
    const size_t row_off = (static_cast<size_t>(m) * S + s) * D;
    const float rms_s = block_rms_256(state + row_off, D, s_red);
    const float rms_p = block_rms_256(prev_tap + row_off, D, s_red);
    const size_t sr_base = static_cast<size_t>(s) * R * D;

    stream_mixer_project(prev_tap + row_off, 1.0f / rms_p, mix_down_srd + sr_base, D, R, s_red, s_proj);

    float* st_row = state + row_off;
    const float* up_sr = mix_up_srd + sr_base;
    for (int d = tid; d < D; d += 256) {
        float mix = 0.0f;
        for (int r = 0; r < R; ++r) {
            mix = __builtin_fmaf(s_proj[r], up_sr[static_cast<size_t>(r) * D + d], mix);
        }
        st_row[d] = __builtin_fmaf(mix, rms_s, st_row[d]);
    }
}

// Grid: (ceil(N/256), 1, 1), Block: (256, 1, 1). state = lerp(stock_exit, state, weight).
extern "C" __global__ __launch_bounds__(256)
void loop_blend_exit_f32(
    const float* __restrict__ stock_exit,
    float* __restrict__ state,
    float weight,
    int total_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total_elems) return;
    const float st = stock_exit[i];
    state[i] = __builtin_fmaf(weight, state[i] - st, st);
}

// Grid: (M, 1, 1), Block: (256, 1, 1). Contracts [M, S, D] FP32 or [S, m_pitch, D] FP16 -> aux[M, k_taps, D].
extern "C" __global__ __launch_bounds__(256)
void dflash_tap_hc_mean_f32(
    const float* __restrict__ hc_f32_msd,
    const uint16_t* __restrict__ hc_f16_smd,
    float* __restrict__ aux_out,
    int M,
    int S,
    int D,
    int m_pitch,
    int k_taps,
    int tap_idx
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float inv_s = 1.0f / static_cast<float>(S);
    float* dst = aux_out + (static_cast<size_t>(m) * k_taps + tap_idx) * D;

    if (hc_f32_msd) {
        const float* src = hc_f32_msd + static_cast<size_t>(m) * S * D;
        for (int d = tid; d < D; d += 256) {
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                sum += src[static_cast<size_t>(s) * D + d];
            }
            dst[d] = sum * inv_s;
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            float sum = 0.0f;
            for (int s = 0; s < S; ++s) {
                const size_t idx = (static_cast<size_t>(s) * m_pitch + m) * D + d;
                sum += f16_bits_to_f32(hc_f16_smd[idx]);
            }
            dst[d] = sum * inv_s;
        }
    }
}

// Grid: (M, 1, 1), Block: (256, 1, 1). Copies x[m, d] -> aux[m, tap_idx, d].
extern "C" __global__ __launch_bounds__(256)
void dflash_tap_copy_f32(
    const float* __restrict__ x_md,
    float* __restrict__ aux_out,
    int M,
    int D,
    int k_taps,
    int tap_idx
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const float* src = x_md + static_cast<size_t>(m) * D;
    float* dst = aux_out + (static_cast<size_t>(m) * k_taps + tap_idx) * D;
    for (int d = static_cast<int>(threadIdx.x); d < D; d += 256) {
        dst[d] = src[d];
    }
}

// Grid: (M, 1, 1), Block: (256, 1, 1). Standard Qwen3 RMSNorm (w, NOT 1+w).
extern "C" __global__ __launch_bounds__(256)
void dflash_rmsnorm_f32_f16(
    const float* __restrict__ x_in,
    const float* __restrict__ w_f32,
    float* __restrict__ y_f32_opt,
    uint16_t* __restrict__ y_f16_opt,
    int M,
    int D,
    float eps
) {
    __shared__ float s_red[8];
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* src = x_in + static_cast<size_t>(m) * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = src[d];
        ss = __builtin_fmaf(v, v, ss);
    }
    const float tot = block_sum_f32<256>(ss, s_red);
    const float rstd = rsqrtf(tot / static_cast<float>(D) + eps);
    float* dst_f32 = y_f32_opt ? (y_f32_opt + static_cast<size_t>(m) * D) : nullptr;
    uint16_t* dst_f16 = y_f16_opt ? (y_f16_opt + static_cast<size_t>(m) * D) : nullptr;

    for (int d = tid; d < D; d += 256) {
        const float v = src[d] * rstd * w_f32[d];
        if (dst_f32) dst_f32[d] = v;
        if (dst_f16) dst_f16[d] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v)));
    }
}

extern "C" __global__ __launch_bounds__(256)
void dflash_f32_to_f16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    int total_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total_elems) return;
    dst[i] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(src[i])));
}

extern "C" __global__ __launch_bounds__(256)
void dflash_residual_add_f32(
    float* __restrict__ residual_and_out,
    const float* __restrict__ delta,
    int total_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total_elems) return;
    residual_and_out[i] += delta[i];
}

// Grid: (M, 1, 1), Block: (256, 1, 1). Grouped dynamic causal conv for DFlash2.
// coeffs: [M, 2, taps, num_groups], base_kernel: [2, taps, D].
extern "C" __global__ __launch_bounds__(256)
void dflash_grouped_conv_f32(
    const float* __restrict__ x_in,
    const float* __restrict__ coeffs,
    const float* __restrict__ base_kernel,
    float* __restrict__ y_f32_opt,
    uint16_t* __restrict__ y_f16_opt,
    int M,
    int block_size,
    int D,
    int taps,
    int group_size,
    int side
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int pos = (block_size > 0) ? (t % block_size) : t;
    const int num_groups = D / group_size;
    const int max_j = (pos + 1 < taps) ? (pos + 1) : taps;
    float* dst_f32 = y_f32_opt ? (y_f32_opt + static_cast<size_t>(t) * D) : nullptr;
    uint16_t* dst_f16 = y_f16_opt ? (y_f16_opt + static_cast<size_t>(t) * D) : nullptr;

    for (int d = tid; d < D; d += 256) {
        const int g = d / group_size;
        const size_t c_base = (static_cast<size_t>(t) * 2 + side) * taps * num_groups + g;
        const size_t b_base = static_cast<size_t>(side) * taps * D + d;
        float acc = 0.0f;
        for (int j = 0; j < max_j; ++j) {
            const float coef = base_kernel[b_base + static_cast<size_t>(j) * D]
                + coeffs[c_base + static_cast<size_t>(j) * num_groups];
            acc = __builtin_fmaf(coef, x_in[static_cast<size_t>(t - j) * D + d], acc);
        }
        if (dst_f32) dst_f32[d] = acc;
        if (dst_f16) dst_f16[d] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(acc)));
    }
}

// Grid: (M, n_q_heads_if_q + n_kv_heads, 1), Block: (128, 1, 1).
// Qwen3-style RMSNorm (weight w) + NeoX RoPE on Q (optional) and K, then optionally stores (K, V) to FP16 ring.
__device__ __forceinline__ void dflash_qk_norm_rope_store_impl(
    float* __restrict__ q_opt,
    float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_ring_opt,
    uint16_t* __restrict__ v_ring_opt,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos0,
    int swa_cap,
    double rope_theta,
    float eps
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[128];
    const int m = static_cast<int>(blockIdx.x);
    const int hb = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (m >= M || d >= head_dim) return;

    const int q_heads_active = q_opt ? n_q_heads : 0;
    const int half = head_dim >> 1;
    const int pos = pos0 + m;

    if (hb < q_heads_active) {
        const size_t off = (static_cast<size_t>(m) * n_q_heads + hb) * head_dim + d;
        const float x = q_opt[off];
        const float sq = block_sum_f32<128>(x * x, s_red);
        s_vec[d] = x * rsqrtf(sq / static_cast<float>(head_dim) + eps) * q_norm_w[d];
        __syncthreads();
        const int j = (d < half) ? d : (d - half);
        const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(head_dim));
        const float ang = static_cast<float>(static_cast<double>(pos) * freq);
        const float c = cosf(ang), s = sinf(ang);
        q_opt[off] = (d < half) ? (s_vec[j] * c - s_vec[j + half] * s)
                                : (s_vec[j + half] * c + s_vec[j] * s);
        return;
    }

    const int kh = hb - q_heads_active;
    if (kh >= n_kv_heads) return;
    const size_t koff = (static_cast<size_t>(m) * n_kv_heads + kh) * head_dim + d;
    const float kv = k_in[koff];
    const float sq = block_sum_f32<128>(kv * kv, s_red);
    s_vec[d] = kv * rsqrtf(sq / static_cast<float>(head_dim) + eps) * k_norm_w[d];
    __syncthreads();
    const int j = (d < half) ? d : (d - half);
    const double freq = pow(rope_theta, -2.0 * static_cast<double>(j) / static_cast<double>(head_dim));
    const float ang = static_cast<float>(static_cast<double>(pos) * freq);
    const float c = cosf(ang), s = sinf(ang);
    const float kr = (d < half) ? (s_vec[j] * c - s_vec[j + half] * s)
                                : (s_vec[j + half] * c + s_vec[j] * s);
    k_in[koff] = kr;
    if (k_ring_opt && v_ring_opt) {
        const size_t slot = static_cast<size_t>(pos % swa_cap);
        const size_t roff = (slot * n_kv_heads + kh) * head_dim + d;
        k_ring_opt[roff] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(kr)));
        v_ring_opt[roff] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v_in[koff])));
    }
}

extern "C" __global__ __launch_bounds__(128)
void dflash_qk_norm_rope_store_f32(
    float* __restrict__ q_opt,
    float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_ring_opt,
    uint16_t* __restrict__ v_ring_opt,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos0,
    int swa_cap,
    double rope_theta,
    float eps
) {
    dflash_qk_norm_rope_store_impl(
        q_opt, k_in, v_in, q_norm_w, k_norm_w, k_ring_opt, v_ring_opt,
        M, n_q_heads, n_kv_heads, head_dim, pos0, swa_cap, rope_theta, eps
    );
}

extern "C" __global__ __launch_bounds__(128)
void dflash_qk_norm_rope_store_meta_f32(
    float* __restrict__ q_opt,
    float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_ring_opt,
    uint16_t* __restrict__ v_ring_opt,
    int M,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    const int* __restrict__ ctx_meta,
    int swa_cap,
    double rope_theta,
    float eps
) {
    const int pos0 = __builtin_amdgcn_readfirstlane(ctx_meta[0]);
    dflash_qk_norm_rope_store_impl(
        q_opt, k_in, v_in, q_norm_w, k_norm_w, k_ring_opt, v_ring_opt,
        M, n_q_heads, n_kv_heads, head_dim, pos0, swa_cap, rope_theta, eps
    );
}

// Grid: (B, n_q_heads, 1), Block: (128, 1, 1). head_dim <= 128 (exact 128 for DFlash2).
__device__ __forceinline__ void dflash_swa_gqa_impl(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ k_ring_f16,
    const uint16_t* __restrict__ v_ring_f16,
    const float* __restrict__ k_blk_f32,
    const float* __restrict__ v_blk_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16_opt,
    int B,
    int ctx_len,
    int swa_cap,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    __shared__ float s_red[4];
    const int t = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (t >= B || qh >= n_q_heads || d >= head_dim) return;

    const int kv_group = n_q_heads / n_kv_heads;
    const int kvh = qh / kv_group;
    const size_t q_off = (static_cast<size_t>(t) * n_q_heads + qh) * head_dim + d;
    const float qv = q_f32[q_off];

    const int q_pos = ctx_len + t;
    const int k_start = (q_pos - swa_cap + 1 > 0) ? (q_pos - swa_cap + 1) : 0;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_acc = 0.0f;

    for (int kp = k_start; kp <= q_pos; ++kp) {
        float kd, vd;
        if (kp < ctx_len) {
            const size_t roff = (static_cast<size_t>(kp % swa_cap) * n_kv_heads + kvh) * head_dim + d;
            kd = f16_bits_to_f32(k_ring_f16[roff]);
            vd = f16_bits_to_f32(v_ring_f16[roff]);
        } else {
            const size_t boff = (static_cast<size_t>(kp - ctx_len) * n_kv_heads + kvh) * head_dim + d;
            kd = k_blk_f32[boff];
            vd = v_blk_f32[boff];
        }
        const float score = block_sum_f32<128>(qv * kd, s_red) * scale;
        const float m_new = (score > m_i) ? score : m_i;
        const float alpha = expf(m_i - m_new);
        const float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        o_acc = __builtin_fmaf(p, vd, o_acc * alpha);
        m_i = m_new;
    }

    const float res = (l_i > 0.0f) ? (o_acc / l_i) : 0.0f;
    out_f32[q_off] = res;
    if (out_f16_opt) {
        out_f16_opt[q_off] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(res)));
    }
}

extern "C" __global__ __launch_bounds__(128)
void dflash_swa_gqa_f32(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ k_ring_f16,
    const uint16_t* __restrict__ v_ring_f16,
    const float* __restrict__ k_blk_f32,
    const float* __restrict__ v_blk_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16_opt,
    int B,
    int ctx_len,
    int swa_cap,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    dflash_swa_gqa_impl(
        q_f32, k_ring_f16, v_ring_f16, k_blk_f32, v_blk_f32, out_f32, out_f16_opt,
        B, ctx_len, swa_cap, n_q_heads, n_kv_heads, head_dim, scale
    );
}

extern "C" __global__ __launch_bounds__(128)
void dflash_swa_gqa_meta_f32(
    const float* __restrict__ q_f32,
    const uint16_t* __restrict__ k_ring_f16,
    const uint16_t* __restrict__ v_ring_f16,
    const float* __restrict__ k_blk_f32,
    const float* __restrict__ v_blk_f32,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16_opt,
    int B,
    const int* __restrict__ ctx_meta,
    int swa_cap,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float scale
) {
    const int ctx_len = __builtin_amdgcn_readfirstlane(ctx_meta[0]);
    dflash_swa_gqa_impl(
        q_f32, k_ring_f16, v_ring_f16, k_blk_f32, v_blk_f32, out_f32, out_f16_opt,
        B, ctx_len, swa_cap, n_q_heads, n_kv_heads, head_dim, scale
    );
}

extern "C" __global__ __launch_bounds__(256)
void dflash_swiglu_f32_f16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint16_t* __restrict__ out_f16,
    int total_elems
) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total_elems) return;
    const float g = gate[i];
    const float v = (g / (1.0f + expf(-g))) * up[i];
    out_f16[i] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(v)));
}

// Stage 1 top-k=16 over chunks of vocab_size using Wave32 max+argmax.
// Grid: (n_chunks, B_prop, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void dflash_topk16_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids,
    int vocab_size,
    int n_chunks,
    int top_k
) {
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float* row_ptr = logits + static_cast<size_t>(row) * vocab_size;
    const int chunk_cols = (vocab_size + n_chunks - 1) / n_chunks;
    const int c_start = chunk * chunk_cols;
    const int c_end = (c_start + chunk_cols < vocab_size) ? (c_start + chunk_cols) : vocab_size;

    float lv[8];
    int li[8];
    int cnt = 0;
    for (int col = c_start + tid; col < c_end && cnt < 8; col += 256) {
        lv[cnt] = row_ptr[col];
        li[cnt] = col;
        ++cnt;
    }

    const size_t out_base = (static_cast<size_t>(row) * n_chunks + chunk) * top_k;
    for (int k = 0; k < top_k; ++k) {
        float bval = -1e38f;
        int bslot = -1;
        for (int j = 0; j < cnt; ++j) {
            if (lv[j] > bval) {
                bval = lv[j];
                bslot = j;
            }
        }
        int bid = (bslot >= 0) ? li[bslot] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bval, off, 32);
            const int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            s_v[wave] = bval;
            s_i[wave] = bid;
        }
        __syncthreads();
        if (tid == 0) {
            float gval = -1e38f;
            int gid = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_v[w] > gval || (s_v[w] == gval && s_i[w] < gid)) {
                    gval = s_v[w];
                    gid = s_i[w];
                }
            }
            s_v[0] = gval;
            s_i[0] = gid;
            part_vals[out_base + k] = gval;
            part_ids[out_base + k] = gid;
        }
        __syncthreads();
        const int win_id = s_i[0];
        if (bslot >= 0 && li[bslot] == win_id) {
            lv[bslot] = -1e38f;
        }
    }
}

// Stage 2 top-k=16 merge across n_chunks (n_chunks * top_k <= 2048).
// Grid: (B_prop, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void dflash_topk16_stage2_f32(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    float* __restrict__ cand_vals,
    int* __restrict__ cand_ids,
    int n_chunks,
    int top_k,
    float output_multiplier,
    float softcap
) {
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int total = n_chunks * top_k;
    const size_t in_base = static_cast<size_t>(row) * total;
    const size_t out_base = static_cast<size_t>(row) * top_k;

    float lv[8];
    int li[8];
    int cnt = 0;
    for (int idx = tid; idx < total && cnt < 8; idx += 256) {
        lv[cnt] = part_vals[in_base + idx];
        li[cnt] = part_ids[in_base + idx];
        ++cnt;
    }

    for (int k = 0; k < top_k; ++k) {
        float bval = -1e38f;
        int bslot = -1;
        for (int j = 0; j < cnt; ++j) {
            if (lv[j] > bval) {
                bval = lv[j];
                bslot = j;
            }
        }
        int bid = (bslot >= 0) ? li[bslot] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bval, off, 32);
            const int oi = __shfl_xor(bid, off, 32);
            if (ov > bval || (ov == bval && oi < bid)) {
                bval = ov;
                bid = oi;
            }
        }
        if (lane == 0) {
            s_v[wave] = bval;
            s_i[wave] = bid;
        }
        __syncthreads();
        if (tid == 0) {
            float gval = -1e38f;
            int gid = 0;
            for (int w = 0; w < 8; ++w) {
                if (s_v[w] > gval || (s_v[w] == gval && s_i[w] < gid)) {
                    gval = s_v[w];
                    gid = s_i[w];
                }
            }
            s_i[0] = gid;
            float xv = gval * output_multiplier;
            if (softcap > 0.0f) {
                xv = tanhf(xv / softcap) * softcap;
            }
            cand_vals[out_base + k] = xv;
            cand_ids[out_base + k] = gid;
        }
        __syncthreads();
        const int win_id = s_i[0];
        if (bslot >= 0 && li[bslot] == win_id) {
            lv[bslot] = -1e38f;
        }
    }
}

// Bilinear Markov CandidateSelector across B_prop positions. Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256)
void dflash_candidate_select_f32(
    const float* __restrict__ unary_vals,
    const int* __restrict__ cand_ids,
    const float* __restrict__ h_proj,
    const uint16_t* __restrict__ pred_cb_f16,
    const uint16_t* __restrict__ succ_cb_f16,
    const float* __restrict__ rng_u_opt,
    int anchor_tok,
    int B_prop,
    int top_k,
    int rank,
    float temperature,
    float* __restrict__ out_probs_f32,
    int* __restrict__ out_ids
) {
    __shared__ float s_red[8];
    __shared__ float s_scores[32];
    __shared__ int s_pred;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) s_pred = anchor_tok;
    __syncthreads();

    for (int p = 0; p < B_prop; ++p) {
        const int pred = s_pred;
        const float ph = (tid < rank)
            ? (f16_bits_to_f32(pred_cb_f16[static_cast<size_t>(pred) * rank + tid])
                * h_proj[static_cast<size_t>(p) * rank + tid])
            : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int cid = cand_ids[static_cast<size_t>(p) * top_k + k];
            const float sv = (tid < rank) ? f16_bits_to_f32(succ_cb_f16[static_cast<size_t>(cid) * rank + tid]) : 0.0f;
            const float dot = block_sum_f32<256>(ph * sv, s_red);
            if (tid == 0) {
                s_scores[k] = unary_vals[static_cast<size_t>(p) * top_k + k] + dot;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int chosen = 0;
            if (temperature > 0.0f && out_probs_f32 && rng_u_opt) {
                float mx = s_scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (s_scores[k] > mx) mx = s_scores[k];
                }
                float sum_e = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const float e = expf((s_scores[k] - mx) / temperature);
                    s_scores[k] = e;
                    sum_e += e;
                }
                const float inv_s = 1.0f / sum_e;
                for (int k = 0; k < top_k; ++k) {
                    const float q = s_scores[k] * inv_s;
                    out_probs_f32[static_cast<size_t>(p) * top_k + k] = q;
                }
                float cdf = 0.0f;
                const float u = rng_u_opt[p];
                chosen = top_k - 1;
                for (int k = 0; k < top_k; ++k) {
                    cdf += out_probs_f32[static_cast<size_t>(p) * top_k + k];
                    if (u <= cdf) {
                        chosen = k;
                        break;
                    }
                }
            } else {
                float best = s_scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (s_scores[k] > best) {
                        best = s_scores[k];
                        chosen = k;
                    }
                }
            }
            const int next_id = cand_ids[static_cast<size_t>(p) * top_k + chosen];
            out_ids[p] = next_id;
            s_pred = next_id;
        }
        __syncthreads();
    }
}

// ---------- M6: Native Qwen4 ViT (qwen4_moe_vision) + Multimodal Scatter ----------

// Exact FP32 LayerNorm over `D` elements, writing FP16 `[N, D]` (no 1+w shift: ViT norm weight is direct `w`).
// Grid: `(N, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void vit_layernorm_f32_to_f16(
    const float* __restrict__ x_f32,
    const __half* __restrict__ w_f16,
    const __half* __restrict__ b_f16,
    __half* __restrict__ out_f16,
    int N,
    int D,
    float eps
) {
    __shared__ float s_red[8];
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* row_x = x_f32 + static_cast<size_t>(row) * D;
    __half* row_out = out_f16 + static_cast<size_t>(row) * D;

    float sx = 0.0f;
    for (int i = tid; i < D; i += 256) {
        sx += row_x[i];
    }
    const float mean = block_sum_f32<256>(sx, s_red) / static_cast<float>(D);

    float sv = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float d = row_x[i] - mean;
        sv = __builtin_fmaf(d, d, sv);
    }
    const float inv_std = rsqrtf(block_sum_f32<256>(sv, s_red) / static_cast<float>(D) + eps);

    for (int i = tid; i < D; i += 256) {
        const float xn = (row_x[i] - mean) * inv_std;
        const float y = __builtin_fmaf(xn, __half2float(w_f16[i]), __half2float(b_f16[i]));
        row_out[i] = __float2half_rn(y);
    }
}

// Convert patch_embed GEMM output (`[N, D]` f16) + bias + interpolated pos_embed (`[N, D]` f32) -> FP32 stream.
// Grid: `((N * D + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void vit_add_bias_pos_f32(
    const __half* __restrict__ proj_f16,
    const __half* __restrict__ bias_f16,
    const float* __restrict__ pos_f32,
    float* __restrict__ out_f32,
    int N,
    int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(D));
    out_f32[idx] = __half2float(proj_f16[idx]) + __half2float(bias_f16[col]) + pos_f32[idx];
}

// Add linear F16 GEMM + F16 bias into FP32 ViT residual stream in-place.
// Grid: `((N * D + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void vit_add_bias_residual_f32(
    float* __restrict__ res_f32,
    const __half* __restrict__ gemm_f16,
    const __half* __restrict__ bias_f16,
    int N,
    int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(D));
    res_f32[idx] += __half2float(gemm_f16[idx]) + __half2float(bias_f16[col]);
}

// Add F16 bias and apply gelu_pytorch_tanh; zeroes padding columns `col >= D_active`.
// Grid: `((N * D_stride + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void vit_bias_gelu_tanh_f16(
    const __half* __restrict__ in_f16,
    const __half* __restrict__ bias_f16,
    __half* __restrict__ out_f16,
    int N,
    int D_stride,
    int D_active
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(D_stride);
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(D_stride));
    if (col >= D_active) {
        out_f16[idx] = __float2half_rn(0.0f);
        return;
    }
    const float x = __half2float(in_f16[idx]) + __half2float(bias_f16[col]);
    // sqrt(2 / pi) = 0.7978845608028654
    const float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float y = 0.5f * x * (1.0f + tanhf(u));
    out_f16[idx] = __float2half_rn(y);
}

// Add F16 bias and apply exact erf GeLU (`merger.linear_fc1`).
// Grid: `((N * D + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void vit_bias_gelu_erf_f16(
    const __half* __restrict__ in_f16,
    const __half* __restrict__ bias_f16,
    __half* __restrict__ out_f16,
    int N,
    int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(D));
    const float x = __half2float(in_f16[idx]) + __half2float(bias_f16[col]);
    const float y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    out_f16[idx] = __float2half_rn(y);
}

// Final merger projection (`linear_fc2`) F16 + F16 bias -> FP32 output.
// Grid: `((N * D + 255) / 256, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void vit_bias_f16_to_f32(
    const __half* __restrict__ in_f16,
    const __half* __restrict__ bias_f16,
    float* __restrict__ out_f32,
    int N,
    int D
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256ull + static_cast<size_t>(threadIdx.x);
    const size_t tot = static_cast<size_t>(N) * static_cast<size_t>(D);
    if (idx >= tot) return;
    const int col = static_cast<int>(idx % static_cast<size_t>(D));
    out_f32[idx] = __half2float(in_f16[idx]) + __half2float(bias_f16[col]);
}

// Add Q/K/V biases and apply 2D NeoX rotate-half RoPE using precomputed `cos_f32`/`sin_f32 [N, head_dim]`.
// Grid: `(N, 1, 1)`, Block: `(256, 1, 1)` where each thread handles `(h, d)` across all `n_heads * head_dim`.
extern "C" __global__ __launch_bounds__(256)
void vit_qk_bias_rope_2d_f32(
    const __half* __restrict__ q_f16,
    const __half* __restrict__ k_f16,
    const __half* __restrict__ v_f16,
    const __half* __restrict__ bq_f16,
    const __half* __restrict__ bk_f16,
    const __half* __restrict__ bv_f16,
    const float* __restrict__ cos_f32,
    const float* __restrict__ sin_f32,
    float* __restrict__ q_out_f32,
    float* __restrict__ k_out_f32,
    float* __restrict__ v_out_f32,
    int N,
    int n_heads,
    int head_dim
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= N) return;
    const int total = n_heads * head_dim;
    const int half = head_dim >> 1;
    const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(total);
    const size_t cs_off = static_cast<size_t>(row) * static_cast<size_t>(head_dim);

    for (int col = static_cast<int>(threadIdx.x); col < total; col += 256) {
        const int d = col % head_dim;
        const int h_base = col - d;
        const int peer_col = h_base + ((d < half) ? (d + half) : (d - half));
        const float c = cos_f32[cs_off + d];
        const float s = sin_f32[cs_off + d];

        const float q0 = __half2float(q_f16[row_off + col]) + __half2float(bq_f16[col]);
        const float qp = __half2float(q_f16[row_off + peer_col]) + __half2float(bq_f16[peer_col]);
        q_out_f32[row_off + col] = (d < half) ? (q0 * c - qp * s) : (q0 * c + qp * s);

        const float k0 = __half2float(k_f16[row_off + col]) + __half2float(bk_f16[col]);
        const float kp = __half2float(k_f16[row_off + peer_col]) + __half2float(bk_f16[peer_col]);
        k_out_f32[row_off + col] = (d < half) ? (k0 * c - kp * s) : (k0 * c + kp * s);

        v_out_f32[row_off + col] = __half2float(v_f16[row_off + col]) + __half2float(bv_f16[col]);
    }
}

// Bidirectional ViT full self-attention per temporal slice (`frame_patches = gh * gw`), online softmax in FP32 -> FP16.
// Grid: `(n_heads, (frame_patches + 3) / 4, t_grid)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void vit_attn_bidirectional_f32(
    const float* __restrict__ q_f32,
    const float* __restrict__ k_f32,
    const float* __restrict__ v_f32,
    __half* __restrict__ out_f16,
    int frame_patches,
    int n_heads,
    int head_dim
) {
    const int h = static_cast<int>(blockIdx.x);
    const int tg = static_cast<int>(blockIdx.z);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (h >= n_heads) return;
    const int slice_base = tg * frame_patches;
    const int q_local = static_cast<int>(blockIdx.y) * 4 + wave;
    const bool valid_q = q_local < frame_patches;
    const int q_row = slice_base + q_local;
    const int total_d = n_heads * head_dim;
    const int hd_chunks = (head_dim + 31) >> 5;
    if (hd_chunks > 8) return;

    float qr[8];
    float orow[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int d = c * 32 + lane;
        qr[c] = (valid_q && d < head_dim)
            ? q_f32[static_cast<size_t>(q_row) * total_d + h * head_dim + d]
            : 0.0f;
        orow[c] = 0.0f;
    }

    const float scale = rsqrtf(static_cast<float>(head_dim));
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ float s_k[8][256];
    __shared__ float s_v[8][256];

    const int slice_end = slice_base + frame_patches;
    for (int k0 = slice_base; k0 < slice_end; k0 += 8) {
        const int tk_lim = ((slice_end - k0) < 8) ? (slice_end - k0) : 8;
        for (int idx = static_cast<int>(threadIdx.x); idx < tk_lim * head_dim; idx += 128) {
            const int tk = idx / head_dim;
            const int d = idx - tk * head_dim;
            const size_t kv_off = static_cast<size_t>(k0 + tk) * total_d + h * head_dim + d;
            s_k[tk][d] = k_f32[kv_off];
            s_v[tk][d] = v_f32[kv_off];
        }
        __syncthreads();

        if (valid_q) {
            for (int tk = 0; tk < tk_lim; ++tk) {
                float psum = 0.0f;
                for (int c = 0; c < hd_chunks; ++c) {
                    const int d = c * 32 + lane;
                    if (d < head_dim) {
                        psum = __builtin_fmaf(qr[c], s_k[tk][d], psum);
                    }
                }
                for (int off = 16; off > 0; off >>= 1) {
                    psum += __shfl_xor(psum, off, 32);
                }
                const float score = psum * scale;
                const float m_new = fmaxf(m_i, score);
                const float alpha = expf(m_i - m_new);
                const float p = expf(score - m_new);
                l_i = l_i * alpha + p;
                for (int c = 0; c < hd_chunks; ++c) {
                    const int d = c * 32 + lane;
                    if (d < head_dim) {
                        orow[c] = __builtin_fmaf(p, s_v[tk][d], orow[c] * alpha);
                    }
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const size_t out_base = static_cast<size_t>(q_row) * total_d + h * head_dim;
        for (int c = 0; c < hd_chunks; ++c) {
            const int d = c * 32 + lane;
            if (d < head_dim) {
                out_f16[out_base + d] = __float2half_rn(orow[c] * inv_l);
            }
        }
    }
}

// Scatter encoded vision token embeddings `[N_vis, hidden]` into `H_m [B, S, hidden]` across all `S` streams.
// Grid: `(count, S, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void scatter_vision_embeds_f32(
    float* __restrict__ h_chunk_f32,
    const float* __restrict__ vis_embeds_f32,
    const int* __restrict__ dst_rows,
    const int* __restrict__ src_rows,
    int count,
    int S,
    int hidden_size
) {
    const int b = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (b >= count || s >= S) return;
    const int dst_r = dst_rows[b];
    const int src_r = src_rows[b];
    float* dst = h_chunk_f32 + (static_cast<size_t>(dst_r) * static_cast<size_t>(S) + static_cast<size_t>(s)) * static_cast<size_t>(hidden_size);
    const float* src = vis_embeds_f32 + static_cast<size_t>(src_r) * static_cast<size_t>(hidden_size);
    for (int col = static_cast<int>(threadIdx.x); col < hidden_size; col += 256) {
        dst[col] = src[col];
    }
}
