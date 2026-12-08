#include "dequant_tile.hiph"

__device__ __forceinline__ uint32_t load_nt_u32(const void* ptr) {
#if defined(__AMDGCN__)
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

constexpr size_t kLookaheadSlab = 256u << 10;

struct LookaheadState {
    const uint8_t* base;
    unsigned long long total;
    unsigned long long window;
    unsigned long long progress;
    unsigned long long fetched;
    unsigned next;
    unsigned active;
    unsigned hold;
    unsigned pad;
};

__device__ LookaheadState* g_lookahead = nullptr;
__device__ uint32_t g_lookahead_sink = 0u;

__device__ __forceinline__ void publish_weights(const void* weights) {
    if (blockIdx.x != 0 || blockIdx.y != 0 || threadIdx.x != 0) return;
    LookaheadState* s = g_lookahead;
    if (!s || !__hip_atomic_load(&s->active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) return;
    const uintptr_t p = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t b = reinterpret_cast<uintptr_t>(s->base);
    if (p >= b && (p - b) < s->total) {
        __hip_atomic_store(
            &s->progress,
            static_cast<unsigned long long>(p - b),
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT
        );
    }
}

__device__ __forceinline__ void lookahead_hold(unsigned v) {
    if (LookaheadState* s = g_lookahead) {
        __hip_atomic_store(&s->hold, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_exl3_rsrc(const uint32_t* base, uint32_t bytes) {
    const uint64_t raw = reinterpret_cast<uint64_t>(base);
    const uint32_t u_lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(raw & 0xFFFFFFFFull))));
    const uint32_t u_hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(raw >> 32))));
    const uint64_t u_raw = static_cast<uint64_t>(u_lo) | (static_cast<uint64_t>(u_hi) << 32);
    const uint32_t u_bytes = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bytes)));
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<uint32_t*>(reinterpret_cast<const uint32_t*>(u_raw)),
        0,
        static_cast<int>(u_bytes),
        0x31004000
    );
}

__device__ __forceinline__ uint32_t buf_load_u32(__amdgpu_buffer_rsrc_t rsrc, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b32(rsrc, voff, soff, 0);
}

__device__ __forceinline__ float f16_round_f32(float v) {
    __half h = __float2half_rn(v);
    return __half2float(h);
}

__device__ __forceinline__ float exl3_dot2(__half2 a, __half2 b, float c) {
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(*reinterpret_cast<h2*>(&a), *reinterpret_cast<h2*>(&b), c, false);
}

__device__ __forceinline__ uint32_t mul1_prod_true16(uint32_t x) {
#if defined(__AMDGCN__)
    uint32_t hi, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1.l, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
    return p;
#else
    return (x & 0xFFFFu) * 0x83DCD12Du;
#endif
}

__device__ __forceinline__ uint32_t mul1_prod_high_true16(uint32_t x) {
#if defined(__AMDGCN__)
    uint32_t hi, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[1,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1.h, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
    return p;
#else
    return (x >> 16) * 0x83DCD12Du;
#endif
}

__device__ __forceinline__ uint32_t mul24_prod(uint32_t x) {
    return __umul24(x & 0xFFFFu, 0x00DCD12Du);
}

__device__ __forceinline__ __half2 mul1_pair_hfma(uint32_t p0, uint32_t p1) {
#if defined(__AMDGCN__)
    uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0u, 0x64006400u);
    uint32_t packed = __builtin_amdgcn_sad_hi_u8(p1, 0u, s0);
#else
    uint32_t b0 = (p0 & 0xFFu) + ((p0 >> 8) & 0xFFu) + ((p0 >> 16) & 0xFFu) + ((p0 >> 24) & 0xFFu);
    uint32_t b1 = (p1 & 0xFFu) + ((p1 >> 8) & 0xFFu) + ((p1 >> 16) & 0xFFu) + ((p1 >> 24) & 0xFFu);
    uint32_t packed = ((0x6400u + b0) & 0xFFFFu) | ((0x6400u + b1) << 16);
#endif
    __half2 h = *reinterpret_cast<__half2*>(&packed);
    const __half2 inv = __halves2half2(__ushort_as_half(0x1EEEu), __ushort_as_half(0x1EEEu));
    const __half2 bias = __halves2half2(__ushort_as_half(0xC931u), __ushort_as_half(0xC931u));
    return __hfma2(h, inv, bias);
}

__device__ __forceinline__ __half2 mcg_pair_h2(uint32_t s0, uint32_t s1, int is_mcg) {
    auto eval1 = [&](uint32_t st) -> float {
        st &= 0xFFFFu;
        uint32_t p = is_mcg ? (st * 0xCBAC1FEDu) : (st * 89226354u + 64248484u);
        uint32_t u = (p & 0x8FFF8FFFu) ^ 0x3B603B60u;
        return f16_round_f32(f16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu)) +
                             f16_bits_to_f32(static_cast<uint16_t>(u >> 16)));
    };
    return __halves2half2(__float2half_rn(eval1(s0)), __float2half_rn(eval1(s1)));
}

// Batch input Hadamard transform across 1..4 distinct (suh, dst) pairs sharing src[n] (`grid = (n/128, batch)`, `block = (32, 1)`).
extern "C" __global__ __launch_bounds__(32)
void hadamard128_in_batch_f16(
    const float* __restrict__ src,
    const uint16_t* __restrict__ suh0, __half* __restrict__ dst0,
    const uint16_t* __restrict__ suh1, __half* __restrict__ dst1,
    const uint16_t* __restrict__ suh2, __half* __restrict__ dst2,
    const uint16_t* __restrict__ suh3, __half* __restrict__ dst3,
    int n
) {
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int base = blk * 128;
    if (base >= n) return;

    const uint16_t* suh_p = (b == 0) ? suh0 : (b == 1) ? suh1 : (b == 2) ? suh2 : suh3;
    __half* dst_p = (b == 0) ? dst0 : (b == 1) ? dst1 : (b == 2) ? dst2 : dst3;
    if (!dst_p) return;

    const int off = base + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(src + off);
    float v[4] = {
        f16_round_f32(xv.x),
        f16_round_f32(xv.y),
        f16_round_f32(xv.z),
        f16_round_f32(xv.w)
    };
    if (suh_p) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh_p + off);
        v[0] = f16_round_f32(v[0] * f16_bits_to_f32(sv.x & 0xFFFFu));
        v[1] = f16_round_f32(v[1] * f16_bits_to_f32(sv.x >> 16));
        v[2] = f16_round_f32(v[2] * f16_bits_to_f32(sv.y & 0xFFFFu));
        v[3] = f16_round_f32(v[3] * f16_bits_to_f32(sv.y >> 16));
    }
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(dst_p + off) = out_u2;
}

// Fast input Hadamard transform: f16 round -> suh scale (f16 round) -> WHT-128 -> packed __half output
extern "C" __global__ __launch_bounds__(256)
void hadamard128_in_f16(
    const float* __restrict__ src,
    const uint16_t* __restrict__ suh_f16,
    __half* __restrict__ dst_f16,
    int n,
    int has_suh
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + wave_id;
    const int base = blk * 128;
    if (base >= n) return;

    const int off = base + lane * 4;
    float4 xv = *reinterpret_cast<const float4*>(src + off);
    float v[4] = {
        f16_round_f32(xv.x),
        f16_round_f32(xv.y),
        f16_round_f32(xv.z),
        f16_round_f32(xv.w)
    };
    if (has_suh) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh_f16 + off);
        v[0] = f16_round_f32(v[0] * f16_bits_to_f32(sv.x & 0xFFFFu));
        v[1] = f16_round_f32(v[1] * f16_bits_to_f32(sv.x >> 16));
        v[2] = f16_round_f32(v[2] * f16_bits_to_f32(sv.y & 0xFFFFu));
        v[3] = f16_round_f32(v[3] * f16_bits_to_f32(sv.y >> 16));
    }

    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(dst_f16 + off) = out_u2;
}

// Output Hadamard + fused Split-K partial reduction + svh post-scale.
extern "C" __global__ __launch_bounds__(256)
void hadamard128_scale_f32(
    const float* __restrict__ src,
    const uint16_t* __restrict__ scale_f16,
    float* __restrict__ dst,
    int n,
    int split_k,
    int has_scale
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + wave_id;
    const int base = blk * 128;
    if (base >= n) return;

    const int off = base + lane * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
        const float4 sv = *reinterpret_cast<const float4*>(src + static_cast<size_t>(s) * n + off);
        v[0] += sv.x;
        v[1] += sv.y;
        v[2] += sv.z;
        v[3] += sv.w;
    }

    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    v[0] *= kNorm;
    v[1] *= kNorm;
    v[2] *= kNorm;
    v[3] *= kNorm;

    if (has_scale) {
        const uint2 sv = *reinterpret_cast<const uint2*>(scale_f16 + off);
        v[0] *= f16_bits_to_f32(sv.x & 0xFFFFu);
        v[1] *= f16_bits_to_f32(sv.x >> 16);
        v[2] *= f16_bits_to_f32(sv.y & 0xFFFFu);
        v[3] *= f16_bits_to_f32(sv.y >> 16);
    }

    *reinterpret_cast<float4*>(dst + off) = make_float4(v[0], v[1], v[2], v[3]);
}

template <int K2, int CB_ID>
__device__ __forceinline__ void decode_lane_h2(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t sh, __half2 P[4]
) {
    constexpr int K_FLOOR = K2 >> 1;
    constexpr int K_ODD = K2 & 1;
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, sh);
    const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, sh);
    uint32_t a2 = 0u;
    if constexpr (!K_ODD && K_FLOOR >= 7) {
        a2 = __builtin_amdgcn_alignbit(w2, 0u, sh);
    }

    uint32_t st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        constexpr int kW = 32;
        const int end = j * K_FLOOR + (K_ODD ? ((j + 1) >> 1) : 0) + 16;
        if constexpr (CB_ID == 0) {
            if (j == 0) {
                st[0] = a0; // Mul1ProductHigh reads high half directly without shift!
            } else if (end <= kW) {
                st[j] = a0 >> (kW - end);
            } else if (end <= 2 * kW) {
                st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
            } else {
                st[j] = __builtin_amdgcn_alignbit(a1, a2, 96 - end);
            }
        } else {
            if (end <= kW) {
                st[j] = a0 >> (kW - end);
            } else if (end <= 2 * kW) {
                st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
            } else {
                st[j] = __builtin_amdgcn_alignbit(a1, a2, 96 - end);
            }
        }
    }

    if constexpr (CB_ID == 0) {
        uint32_t p[8];
        p[0] = mul1_prod_high_true16(st[0]);
#pragma unroll
        for (int j = 1; j < 8; ++j) p[j] = mul1_prod_true16(st[j]);
        P[0] = mul1_pair_hfma(p[0], p[1]);
        P[1] = mul1_pair_hfma(p[2], p[3]);
        P[2] = mul1_pair_hfma(p[4], p[5]);
        P[3] = mul1_pair_hfma(p[6], p[7]);
    } else if constexpr (CB_ID == 1) {
        uint32_t p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = mul24_prod(st[j]);
#pragma unroll
        for (int i = 0; i < 4; ++i) P[i] = mul1_pair_hfma(p[2 * i], p[2 * i + 1]);
    }
}

template <int K2, int CB_ID, bool FRONT>
__device__ __forceinline__ void exl3_gemv_impl(
    const uint32_t* __restrict__ trellis_packed,
    const __half* __restrict__ xh_f16,
    float* __restrict__ partial,
    int in_dim,
    int out_dim
) {
    const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + wave_id;
    const int out_tiles = out_dim >> 4;
    if (b >= out_tiles) return;

    const int in_tiles = in_dim >> 4;
    const int split_idx = blockIdx.y;
    const int split_k = gridDim.y;
    const int a_start = (in_tiles * split_idx) / split_k;
    const int a_end = (in_tiles * (split_idx + 1)) / split_k;
    if (a_start >= a_end) return;

    constexpr int N_WORDS = 4 * K2;
    constexpr int K_FLOOR = K2 >> 1;
    constexpr int K_ODD = K2 & 1;

    const int e0 = (8 * lane + 1) * K_FLOOR + (K_ODD ? (4 * lane) : 0);
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % N_WORDS) + N_WORDS) % N_WORDS;
    const int d1 = (d0 + 1 < N_WORDS) ? (d0 + 1) : (d0 + 1 - N_WORDS);
    const int d2 = (d0 + 2 < N_WORDS) ? (d0 + 2) : (d0 + 2 - N_WORDS);
    const uint32_t shift = static_cast<uint32_t>(s - (dw << 5));
    const uint32_t sh = 32u - shift;

    const size_t stride_u32 = FRONT ? static_cast<size_t>(8 * N_WORDS) : static_cast<size_t>(N_WORDS);
    const uint32_t* col_base = FRONT
        ? (trellis_packed + static_cast<size_t>(blockIdx.x) * in_tiles * 8 * N_WORDS + static_cast<size_t>(wave_id) * N_WORDS)
        : (trellis_packed + static_cast<size_t>(b) * in_tiles * N_WORDS);
    const uint32_t span_bytes = static_cast<uint32_t>(static_cast<size_t>(in_tiles - 1) * stride_u32 * 4 + static_cast<size_t>(N_WORDS) * 4);
    const __amdgpu_buffer_rsrc_t rsrc = make_exl3_rsrc(col_base, span_bytes);
    const __half2* xh_h2 = reinterpret_cast<const __half2*>(xh_f16);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const uint32_t step_b = static_cast<uint32_t>(stride_u32 * 4);
    const uint32_t o0 = static_cast<uint32_t>(d0 * 4);
    const uint32_t o1 = static_cast<uint32_t>(d1 * 4);
    const uint32_t o2 = static_cast<uint32_t>(d2 * 4);
    uint32_t soff = static_cast<uint32_t>(a_start) * step_b;
    uint32_t w0 = buf_load_u32(rsrc, o0, soff);
    uint32_t w1 = buf_load_u32(rsrc, o1, soff);
    uint32_t w2 = 0u;
    if constexpr (K2 > 8) w2 = buf_load_u32(rsrc, o2, soff);

    const int pair_m1 = lane & 3;
    const int pair_m24 = (lane >> 4) << 2;

    for (int a = a_start; a < a_end; ++a) {
        const __half2* xa_h2 = xh_h2 + (a << 3);
        const uint32_t next_soff = soff + step_b;
        const uint32_t nw0 = buf_load_u32(rsrc, o0, next_soff);
        const uint32_t nw1 = buf_load_u32(rsrc, o1, next_soff);
        uint32_t nw2 = 0u;
        if constexpr (K2 > 8) nw2 = buf_load_u32(rsrc, o2, next_soff);

        __half2 P[4];
        decode_lane_h2<K2, CB_ID>(w0, w1, w2, sh, P);

        if constexpr (CB_ID == 0) {
            const __half2 x_lo = xa_h2[pair_m1];
            const __half2 x_hi = xa_h2[pair_m1 + 4];
            acc0 = exl3_dot2(P[0], x_lo, acc0);
            acc0 = exl3_dot2(P[1], x_hi, acc0);
            acc1 = exl3_dot2(P[2], x_lo, acc1);
            acc1 = exl3_dot2(P[3], x_hi, acc1);
        } else {
            acc0 = exl3_dot2(P[0], xa_h2[pair_m24], acc0);
            acc0 = exl3_dot2(P[1], xa_h2[pair_m24 + 1], acc0);
            acc0 = exl3_dot2(P[2], xa_h2[pair_m24 + 2], acc0);
            acc0 = exl3_dot2(P[3], xa_h2[pair_m24 + 3], acc0);
        }

        soff = next_soff;
        w0 = nw0;
        w1 = nw1;
        w2 = nw2;
    }

    float* dst = partial + static_cast<size_t>(split_idx) * out_dim + (b << 4);
    if constexpr (CB_ID == 0) {
        acc0 += __shfl_xor(acc0, 1, 32);
        acc0 += __shfl_xor(acc0, 2, 32);
        acc1 += __shfl_xor(acc1, 1, 32);
        acc1 += __shfl_xor(acc1, 2, 32);
        if ((lane & 3) == 0) {
            const int c0 = lane >> 2;
            dst[c0] = acc0;
            dst[c0 + 8] = acc1;
        }
    } else {
        acc0 += __shfl_xor(acc0, 16, 32);
        if (lane < 16) {
            dst[lane] = acc0;
        }
    }
}

#define DEFINE_EXL3_SPEC(NAME, NAME_F, K2, CB) \
extern "C" __global__ __launch_bounds__(256) \
void NAME(const uint32_t* __restrict__ trellis_col_major, const __half* __restrict__ xh_f16, float* __restrict__ partial, int in_dim, int out_dim) { \
    exl3_gemv_impl<K2, CB, false>(trellis_col_major, xh_f16, partial, in_dim, out_dim); \
} \
extern "C" __global__ __launch_bounds__(256) \
void NAME_F(const uint32_t* __restrict__ trellis_front8, const __half* __restrict__ xh_f16, float* __restrict__ partial, int in_dim, int out_dim) { \
    exl3_gemv_impl<K2, CB, true>(trellis_front8, xh_f16, partial, in_dim, out_dim); \
}

DEFINE_EXL3_SPEC(exl3_gemv_k3_mul1, exl3_gemv_f_k3_mul1, 6, 0)
DEFINE_EXL3_SPEC(exl3_gemv_k4_mul1, exl3_gemv_f_k4_mul1, 8, 0)
DEFINE_EXL3_SPEC(exl3_gemv_k5_mul1, exl3_gemv_f_k5_mul1, 10, 0)
DEFINE_EXL3_SPEC(exl3_gemv_k6_mul1, exl3_gemv_f_k6_mul1, 12, 0)
DEFINE_EXL3_SPEC(exl3_gemv_k8_mul1, exl3_gemv_f_k8_mul1, 16, 0)
DEFINE_EXL3_SPEC(exl3_gemv_k4_mul24, exl3_gemv_f_k4_mul24, 8, 1)
DEFINE_EXL3_SPEC(exl3_gemv_k6_mul24, exl3_gemv_f_k6_mul24, 12, 1)

// Adaptive generic fallback supporting both col-major & front8 packed trellises.
template <bool FRONT>
__device__ __forceinline__ void exl3_gemv_generic_impl(
    const uint32_t* __restrict__ trellis_packed,
    const __half* __restrict__ xh_f16,
    float* __restrict__ partial,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id
) {
    const int wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + wave_id;
    const int out_tiles = out_dim >> 4;
    if (b >= out_tiles) return;

    const int in_tiles = in_dim >> 4;
    const int split_idx = blockIdx.y;
    const int split_k = gridDim.y;
    const int a_start = (in_tiles * split_idx) / split_k;
    const int a_end = (in_tiles * (split_idx + 1)) / split_k;
    if (a_start >= a_end) return;

    const int n_words = 4 * k2;
    const int k_floor = k2 >> 1;
    const int k_odd = k2 & 1;
    const int e0 = (8 * lane + 1) * k_floor + (k_odd ? (4 * lane) : 0);
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % n_words) + n_words) % n_words;
    const int d1 = (d0 + 1 < n_words) ? (d0 + 1) : (d0 + 1 - n_words);
    const int d2 = (d0 + 2 < n_words) ? (d0 + 2) : (d0 + 2 - n_words);
    const uint32_t shift = static_cast<uint32_t>(s - (dw << 5));
    const uint32_t sh = 32u - shift;

    const size_t stride_u32 = FRONT ? static_cast<size_t>(8 * n_words) : static_cast<size_t>(n_words);
    const uint32_t* col_base = FRONT
        ? (trellis_packed + static_cast<size_t>(blockIdx.x) * in_tiles * 8 * n_words + static_cast<size_t>(wave_id) * n_words)
        : (trellis_packed + static_cast<size_t>(b) * in_tiles * n_words);
    const uint32_t span_bytes = static_cast<uint32_t>(static_cast<size_t>(in_tiles - 1) * stride_u32 * 4 + static_cast<size_t>(n_words) * 4);
    const __amdgpu_buffer_rsrc_t rsrc = make_exl3_rsrc(col_base, span_bytes);
    const __half2* xh_h2 = reinterpret_cast<const __half2*>(xh_f16);
    const bool is_mul24 = (cb_id == 1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int pair_m1 = lane & 3;
    const int pair_m24 = (lane >> 4) << 2;
    const uint32_t step_b = static_cast<uint32_t>(stride_u32 * 4);
    const uint32_t o0 = static_cast<uint32_t>(d0 * 4);
    const uint32_t o1 = static_cast<uint32_t>(d1 * 4);
    const uint32_t o2 = static_cast<uint32_t>(d2 * 4);

    for (int a = a_start; a < a_end; ++a) {
        const uint32_t soff = static_cast<uint32_t>(a) * step_b;
        const uint32_t w0 = buf_load_u32(rsrc, o0, soff);
        const uint32_t w1 = buf_load_u32(rsrc, o1, soff);
        const uint32_t w2 = buf_load_u32(rsrc, o2, soff);
        const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, sh);
        const uint32_t a2 = (!k_odd && k_floor >= 7) ? __builtin_amdgcn_alignbit(w2, 0u, sh) : 0u;

        uint32_t st[8];
        for (int j = 0; j < 8; ++j) {
            const int end = j * k_floor + (k_odd ? ((j + 1) >> 1) : 0) + 16;
            if (end <= 32) {
                st[j] = a0 >> (32 - end);
            } else if (end <= 64) {
                st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
            } else {
                st[j] = __builtin_amdgcn_alignbit(a1, a2, 96 - end);
            }
        }

        __half2 P[4];
        if (cb_id == 0) {
            uint32_t p[8];
            for (int j = 0; j < 8; ++j) p[j] = mul1_prod_true16(st[j]);
            for (int i = 0; i < 4; ++i) P[i] = mul1_pair_hfma(p[2 * i], p[2 * i + 1]);
        } else if (cb_id == 1) {
            uint32_t p[8];
            for (int j = 0; j < 8; ++j) p[j] = mul24_prod(st[j]);
            for (int i = 0; i < 4; ++i) P[i] = mul1_pair_hfma(p[2 * i], p[2 * i + 1]);
        } else {
            const int is_mcg = (cb_id == 2);
            for (int i = 0; i < 4; ++i) P[i] = mcg_pair_h2(st[2 * i], st[2 * i + 1], is_mcg);
        }

        const __half2* xa_h2 = xh_h2 + (a << 3);
        if (!is_mul24) {
            const __half2 x_lo = xa_h2[pair_m1];
            const __half2 x_hi = xa_h2[pair_m1 + 4];
            acc0 = exl3_dot2(P[0], x_lo, acc0);
            acc0 = exl3_dot2(P[1], x_hi, acc0);
            acc1 = exl3_dot2(P[2], x_lo, acc1);
            acc1 = exl3_dot2(P[3], x_hi, acc1);
        } else {
            acc0 = exl3_dot2(P[0], xa_h2[pair_m24], acc0);
            acc0 = exl3_dot2(P[1], xa_h2[pair_m24 + 1], acc0);
            acc0 = exl3_dot2(P[2], xa_h2[pair_m24 + 2], acc0);
            acc0 = exl3_dot2(P[3], xa_h2[pair_m24 + 3], acc0);
        }
    }

    float* dst = partial + static_cast<size_t>(split_idx) * out_dim + (b << 4);
    if (!is_mul24) {
        acc0 += __shfl_xor(acc0, 1, 32);
        acc0 += __shfl_xor(acc0, 2, 32);
        acc1 += __shfl_xor(acc1, 1, 32);
        acc1 += __shfl_xor(acc1, 2, 32);
        if ((lane & 3) == 0) {
            const int c0 = lane >> 2;
            dst[c0] = acc0;
            dst[c0 + 8] = acc1;
        }
    } else {
        acc0 += __shfl_xor(acc0, 16, 32);
        if (lane < 16) dst[lane] = acc0;
    }
}

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_m1_generic(const uint32_t* trellis, const __half* xh_f16, float* partial, int in_dim, int out_dim, int k2, int cb_id) {
    exl3_gemv_generic_impl<false>(trellis, xh_f16, partial, in_dim, out_dim, k2, cb_id);
}

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_f_m1_generic(const uint32_t* trellis, const __half* xh_f16, float* partial, int in_dim, int out_dim, int k2, int cb_id) {
    exl3_gemv_generic_impl<true>(trellis, xh_f16, partial, in_dim, out_dim, k2, cb_id);
}

// ---------- Batched single-dispatch MoE EXL3 kernels (top_k active experts in grid.y/z) ----------

extern "C" __global__ __launch_bounds__(256)
void moe_hadamard128_in_f16(
    const float* __restrict__ src_x,
    const int* __restrict__ expert_ids,
    const uint16_t* __restrict__ gate_suh_all,
    const uint16_t* __restrict__ up_suh_all,
    __half* __restrict__ gate_xh_out,
    __half* __restrict__ up_xh_out,
    int in_dim,
    size_t gate_suh_stride_u16,
    size_t up_suh_stride_u16
) {
    const int is_up = blockIdx.z;
    const int slot = blockIdx.y;
    const int ex = expert_ids[slot];
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + wave_id;
    const int base = blk * 128;
    if (base >= in_dim) return;

    const int off = base + lane * 4;
    const float4 xv = *reinterpret_cast<const float4*>(src_x + off);
    const uint16_t* suh_all = is_up ? up_suh_all : gate_suh_all;
    const size_t suh_stride = is_up ? up_suh_stride_u16 : gate_suh_stride_u16;
    __half* dst_xh = is_up ? up_xh_out : gate_xh_out;
    const uint2 sv = *reinterpret_cast<const uint2*>(suh_all + static_cast<size_t>(ex) * suh_stride + off);
    float v[4] = {
        f16_round_f32(f16_round_f32(xv.x) * f16_bits_to_f32(sv.x & 0xFFFFu)),
        f16_round_f32(f16_round_f32(xv.y) * f16_bits_to_f32(sv.x >> 16)),
        f16_round_f32(f16_round_f32(xv.z) * f16_bits_to_f32(sv.y & 0xFFFFu)),
        f16_round_f32(f16_round_f32(xv.w) * f16_bits_to_f32(sv.y >> 16)),
    };
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(dst_xh + static_cast<size_t>(slot) * in_dim + off) = out_u2;
}

template <int K2, bool FRONT>
__device__ __forceinline__ void moe_exl3_gemv_k_mul1_impl(
    const uint32_t* __restrict__ trellis_all,
    const int* __restrict__ expert_ids,
    const __half* __restrict__ xh_slots,
    float* __restrict__ partials,
    int in_dim,
    int out_dim,
    size_t tr_stride_u32
) {
    const int slot = blockIdx.z;
    const int ex = expert_ids[slot];
    const uint32_t* tr_ex = trellis_all + static_cast<size_t>(ex) * tr_stride_u32;
    const __half* xh_slot = xh_slots + static_cast<size_t>(slot) * in_dim;
    float* part_slot = partials + static_cast<size_t>(slot) * gridDim.y * out_dim;
    exl3_gemv_impl<K2, 0, FRONT>(tr_ex, xh_slot, part_slot, in_dim, out_dim);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_gemv_k4_mul1(const uint32_t* trellis_all, const int* expert_ids, const __half* xh_slots, float* partials, int in_dim, int out_dim, size_t tr_stride_u32) {
    moe_exl3_gemv_k_mul1_impl<8, false>(trellis_all, expert_ids, xh_slots, partials, in_dim, out_dim, tr_stride_u32);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_f_gemv_k4_mul1(const uint32_t* trellis_all, const int* expert_ids, const __half* xh_slots, float* partials, int in_dim, int out_dim, size_t tr_stride_u32) {
    moe_exl3_gemv_k_mul1_impl<8, true>(trellis_all, expert_ids, xh_slots, partials, in_dim, out_dim, tr_stride_u32);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_gemv_k6_mul1(const uint32_t* trellis_all, const int* expert_ids, const __half* xh_slots, float* partials, int in_dim, int out_dim, size_t tr_stride_u32) {
    moe_exl3_gemv_k_mul1_impl<12, false>(trellis_all, expert_ids, xh_slots, partials, in_dim, out_dim, tr_stride_u32);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_f_gemv_k6_mul1(const uint32_t* trellis_all, const int* expert_ids, const __half* xh_slots, float* partials, int in_dim, int out_dim, size_t tr_stride_u32) {
    moe_exl3_gemv_k_mul1_impl<12, true>(trellis_all, expert_ids, xh_slots, partials, in_dim, out_dim, tr_stride_u32);
}

// Fused Gate+Up batched MoE kernel: z in 0..top_k runs gate_proj -> gate_partials; z in top_k..2*top_k runs up_proj -> up_partials.
extern "C" __global__ __launch_bounds__(256)
void moe_exl3_gate_up_k4_mul1(
    const uint32_t* __restrict__ gate_trellis_all,
    const uint32_t* __restrict__ up_trellis_all,
    const int* __restrict__ expert_ids,
    const __half* __restrict__ gate_xh_slots,
    const __half* __restrict__ up_xh_slots,
    float* __restrict__ gate_partials,
    float* __restrict__ up_partials,
    int in_dim,
    int out_dim,
    int top_k,
    size_t tr_stride_u32
) {
    const int z = blockIdx.z;
    const int is_up = (z >= top_k);
    const int slot = is_up ? (z - top_k) : z;
    const int ex = expert_ids[slot];
    const uint32_t* tr_ex = (is_up ? up_trellis_all : gate_trellis_all) + static_cast<size_t>(ex) * tr_stride_u32;
    const __half* xh_slot = (is_up ? up_xh_slots : gate_xh_slots) + static_cast<size_t>(slot) * in_dim;
    float* part_slot = (is_up ? up_partials : gate_partials) + static_cast<size_t>(slot) * gridDim.y * out_dim;
    exl3_gemv_impl<8, 0, false>(tr_ex, xh_slot, part_slot, in_dim, out_dim);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_f_gate_up_k4_mul1(
    const uint32_t* __restrict__ gate_trellis_all,
    const uint32_t* __restrict__ up_trellis_all,
    const int* __restrict__ expert_ids,
    const __half* __restrict__ gate_xh_slots,
    const __half* __restrict__ up_xh_slots,
    float* __restrict__ gate_partials,
    float* __restrict__ up_partials,
    int in_dim,
    int out_dim,
    int top_k,
    size_t tr_stride_u32
) {
    const int z = blockIdx.z;
    const int is_up = (z >= top_k);
    const int slot = is_up ? (z - top_k) : z;
    const int ex = expert_ids[slot];
    const uint32_t* tr_ex = (is_up ? up_trellis_all : gate_trellis_all) + static_cast<size_t>(ex) * tr_stride_u32;
    const __half* xh_slot = (is_up ? up_xh_slots : gate_xh_slots) + static_cast<size_t>(slot) * in_dim;
    float* part_slot = (is_up ? up_partials : gate_partials) + static_cast<size_t>(slot) * gridDim.y * out_dim;
    exl3_gemv_impl<8, 0, true>(tr_ex, xh_slot, part_slot, in_dim, out_dim);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_gemv_generic(
    const uint32_t* __restrict__ trellis_all,
    const int* __restrict__ expert_ids,
    const __half* __restrict__ xh_slots,
    float* __restrict__ partials,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    size_t tr_stride_u32
) {
    const int slot = blockIdx.z;
    const int ex = expert_ids[slot];
    const uint32_t* tr_ex = trellis_all + static_cast<size_t>(ex) * tr_stride_u32;
    const __half* xh_slot = xh_slots + static_cast<size_t>(slot) * in_dim;
    float* part_slot = partials + static_cast<size_t>(slot) * gridDim.y * out_dim;
    exl3_gemv_generic_impl<false>(tr_ex, xh_slot, part_slot, in_dim, out_dim, k2, cb_id);
}

extern "C" __global__ __launch_bounds__(256)
void moe_exl3_f_gemv_generic(
    const uint32_t* __restrict__ trellis_all,
    const int* __restrict__ expert_ids,
    const __half* __restrict__ xh_slots,
    float* __restrict__ partials,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    size_t tr_stride_u32
) {
    const int slot = blockIdx.z;
    const int ex = expert_ids[slot];
    const uint32_t* tr_ex = trellis_all + static_cast<size_t>(ex) * tr_stride_u32;
    const __half* xh_slot = xh_slots + static_cast<size_t>(slot) * in_dim;
    float* part_slot = partials + static_cast<size_t>(slot) * gridDim.y * out_dim;
    exl3_gemv_generic_impl<true>(tr_ex, xh_slot, part_slot, in_dim, out_dim, k2, cb_id);
}

// Fuses output WHT(gate)+svh, output WHT(up)+svh, SwiGLU, down suh scale, and down input WHT-128 -> mid_xh_f16
extern "C" __global__ __launch_bounds__(256)
void moe_swiglu_wht_f16(
    const float* __restrict__ gate_partials,
    const float* __restrict__ up_partials,
    const int* __restrict__ expert_ids,
    const uint16_t* __restrict__ gate_svh_all,
    const uint16_t* __restrict__ up_svh_all,
    const uint16_t* __restrict__ down_suh_all,
    __half* __restrict__ mid_xh_out,
    int inter_dim,
    int split_k,
    size_t svh_stride_u16,
    size_t down_suh_stride_u16
) {
    const int slot = blockIdx.y;
    const int ex = expert_ids[slot];
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + wave_id;
    const int base = blk * 128;
    if (base >= inter_dim) return;

    const int off = base + lane * 4;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const size_t slot_off = static_cast<size_t>(slot) * split_k * inter_dim + off;
    for (int s = 0; s < split_k; ++s) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_partials + slot_off + static_cast<size_t>(s) * inter_dim);
        const float4 uv = *reinterpret_cast<const float4*>(up_partials + slot_off + static_cast<size_t>(s) * inter_dim);
        g[0] += gv.x; g[1] += gv.y; g[2] += gv.z; g[3] += gv.w;
        u[0] += uv.x; u[1] += uv.y; u[2] += uv.z; u[3] += uv.w;
    }

    wht128_wave32(g);
    wht128_wave32(u);
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = *reinterpret_cast<const uint2*>(gate_svh_all + static_cast<size_t>(ex) * svh_stride_u16 + off);
    const uint2 usv = *reinterpret_cast<const uint2*>(up_svh_all + static_cast<size_t>(ex) * svh_stride_u16 + off);
    const uint2 dsv = *reinterpret_cast<const uint2*>(down_suh_all + static_cast<size_t>(ex) * down_suh_stride_u16 + off);

    const float gs[4] = {f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16), f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)};
    const float us[4] = {f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16), f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)};
    const float ds[4] = {f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16), f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)};

    float m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gv_f = g[i] * kNorm * gs[i];
        const float uv_f = u[i] * kNorm * us[i];
        const float act = (gv_f / (1.0f + expf(-gv_f))) * uv_f;
        m[i] = f16_round_f32(f16_round_f32(act) * ds[i]);
    }
    wht128_wave32(m);
    __half2 h01 = __halves2half2(__float2half_rn(m[0] * kNorm), __float2half_rn(m[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(m[2] * kNorm), __float2half_rn(m[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(mid_xh_out + static_cast<size_t>(slot) * inter_dim + off) = out_u2;
}

// Fuses output WHT + svh across all top_k routed slots + weighted sum + shared expert -> moe_out[D]
extern "C" __global__ __launch_bounds__(256)
void moe_down_wht_combine_f32(
    const float* __restrict__ down_partials,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint16_t* __restrict__ down_svh_all,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_weight,
    float* __restrict__ moe_out,
    int D,
    int top_k,
    int split_k,
    size_t svh_stride_u16
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * (blockDim.x >> 5) + wave_id;
    const int base = blk * 128;
    if (base >= D) return;

    const int off = base + lane * 4;
    const float4 shv = *reinterpret_cast<const float4*>(shared_out + off);
    const float sw = shared_weight[0];
    float acc[4] = {sw * shv.x, sw * shv.y, sw * shv.z, sw * shv.w};

    constexpr float kNorm = 0.088388347648f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int ex = expert_ids[slot];
        const float wt = expert_weights[slot];
        const size_t slot_off = static_cast<size_t>(slot) * split_k * D + off;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < split_k; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(down_partials + slot_off + static_cast<size_t>(s) * D);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        wht128_wave32(v);
        const uint2 sv = *reinterpret_cast<const uint2*>(down_svh_all + static_cast<size_t>(ex) * svh_stride_u16 + off);
        acc[0] = __builtin_fmaf(wt, v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu), acc[0]);
        acc[1] = __builtin_fmaf(wt, v[1] * kNorm * f16_bits_to_f32(sv.x >> 16), acc[1]);
        acc[2] = __builtin_fmaf(wt, v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu), acc[2]);
        acc[3] = __builtin_fmaf(wt, v[3] * kNorm * f16_bits_to_f32(sv.y >> 16), acc[3]);
    }
    *reinterpret_cast<float4*>(moe_out + off) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// Fused pair dense front8 EXL3 GEMV (`z=0`: matrix A, `z=1`: matrix B; same dimensions & K2).
template <int K2>
__device__ __forceinline__ void exl3_gemv_pair_f_impl(
    const uint32_t* __restrict__ tr_a, const __half* __restrict__ xh_a, float* __restrict__ part_a,
    const uint32_t* __restrict__ tr_b, const __half* __restrict__ xh_b, float* __restrict__ part_b,
    int in_dim, int out_dim
) {
    if (blockIdx.z == 0) {
        exl3_gemv_impl<K2, 0, true>(tr_a, xh_a, part_a, in_dim, out_dim);
    } else {
        exl3_gemv_impl<K2, 0, true>(tr_b, xh_b, part_b, in_dim, out_dim);
    }
}

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_pair_f_k6_mul1(
    const uint32_t* tr_a, const __half* xh_a, float* part_a,
    const uint32_t* tr_b, const __half* xh_b, float* part_b,
    int in_dim, int out_dim
) {
    exl3_gemv_pair_f_impl<12>(tr_a, xh_a, part_a, tr_b, xh_b, part_b, in_dim, out_dim);
}

extern "C" __global__ __launch_bounds__(256)
void exl3_gemv_pair_f_k4_mul1(
    const uint32_t* tr_a, const __half* xh_a, float* part_a,
    const uint32_t* tr_b, const __half* xh_b, float* part_b,
    int in_dim, int out_dim
) {
    exl3_gemv_pair_f_impl<8>(tr_a, xh_a, part_a, tr_b, xh_b, part_b, in_dim, out_dim);
}

// Fused shared expert SwiGLU + WHT: gate_part + up_part -> shared_mid_xh_f16 (`grid = (inter/128, 1)`, `block = (32, 1)`).
extern "C" __global__ __launch_bounds__(32)
void moe_shared_swiglu_wht_f16(
    const float* __restrict__ gate_partials,
    const float* __restrict__ up_partials,
    const uint16_t* __restrict__ gate_svh,
    const uint16_t* __restrict__ up_svh,
    const uint16_t* __restrict__ down_suh,
    __half* __restrict__ mid_xh_out,
    int inter_dim,
    int split_k
) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int base = blk * 128;
    if (base >= inter_dim) return;
    const int off = base + lane * 4;

    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_partials + static_cast<size_t>(s) * inter_dim + off);
        const float4 uv = *reinterpret_cast<const float4*>(up_partials + static_cast<size_t>(s) * inter_dim + off);
        g[0] += gv.x; g[1] += gv.y; g[2] += gv.z; g[3] += gv.w;
        u[0] += uv.x; u[1] += uv.y; u[2] += uv.z; u[3] += uv.w;
    }
    wht128_wave32(g);
    wht128_wave32(u);
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = *reinterpret_cast<const uint2*>(gate_svh + off);
    const uint2 usv = *reinterpret_cast<const uint2*>(up_svh + off);
    const uint2 dsv = *reinterpret_cast<const uint2*>(down_suh + off);
    float m[4];
    const float gs[4] = {f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16), f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)};
    const float us[4] = {f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16), f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)};
    const float ds[4] = {f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16), f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gv_f = g[i] * kNorm * gs[i];
        const float uv_f = u[i] * kNorm * us[i];
        const float act = (gv_f / (1.0f + expf(-gv_f))) * uv_f;
        m[i] = f16_round_f32(f16_round_f32(act) * ds[i]);
    }
    wht128_wave32(m);
    __half2 h01 = __halves2half2(__float2half_rn(m[0] * kNorm), __float2half_rn(m[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(m[2] * kNorm), __float2half_rn(m[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(mid_xh_out + off) = out_u2;
}

// Shared multi-wave MoE + shared_down WHT+svh+combine core returning `true` when lane (`w == 0`) holds valid `acc` float4.
__device__ __forceinline__ bool moe_down_combine_core(
    const float* __restrict__ down_partials,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint16_t* __restrict__ down_svh_all,
    const float* __restrict__ shared_partials,
    const uint16_t* __restrict__ shared_svh,
    const float* __restrict__ shared_weight,
    int D,
    int top_k,
    int exp_split_k,
    int shared_split_k,
    size_t svh_stride_u16,
    int off,
    float4& out_acc
) {
    __shared__ float s_acc[12][128];
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr float kNorm = 0.088388347648f;

    if (w < top_k) {
        const int ex = expert_ids[w];
        const float wt = expert_weights[w];
        const size_t slot_off = static_cast<size_t>(w) * exp_split_k * D + off;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < exp_split_k; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(down_partials + slot_off + static_cast<size_t>(s) * D);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        wht128_wave32(v);
        const uint2 sv = *reinterpret_cast<const uint2*>(down_svh_all + static_cast<size_t>(ex) * svh_stride_u16 + off);
        s_acc[w][lane * 4 + 0] = wt * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu));
        s_acc[w][lane * 4 + 1] = wt * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16));
        s_acc[w][lane * 4 + 2] = wt * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu));
        s_acc[w][lane * 4 + 3] = wt * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16));
    } else if (w == top_k) {
        const float sw = shared_weight[0];
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < shared_split_k; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(shared_partials + static_cast<size_t>(s) * D + off);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        wht128_wave32(v);
        const uint2 sv = shared_svh
            ? *reinterpret_cast<const uint2*>(shared_svh + off)
            : make_uint2(0x3C003C00u, 0x3C003C00u);
        s_acc[w][lane * 4 + 0] = sw * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu));
        s_acc[w][lane * 4 + 1] = sw * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16));
        s_acc[w][lane * 4 + 2] = sw * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu));
        s_acc[w][lane * 4 + 3] = sw * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16));
    }
    __syncthreads();

    if (w == 0) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int s = 0; s <= top_k; ++s) {
            acc0 += s_acc[s][lane * 4 + 0];
            acc1 += s_acc[s][lane * 4 + 1];
            acc2 += s_acc[s][lane * 4 + 2];
            acc3 += s_acc[s][lane * 4 + 3];
        }
        out_acc = make_float4(acc0, acc1, acc2, acc3);
        return true;
    }
    return false;
}

extern "C" __global__ __launch_bounds__(384)
void moe_down_wht_combine_v2_f32(
    const float* __restrict__ down_partials,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint16_t* __restrict__ down_svh_all,
    const float* __restrict__ shared_partials,
    const uint16_t* __restrict__ shared_svh,
    const float* __restrict__ shared_weight,
    float* __restrict__ moe_out,
    int D,
    int top_k,
    int exp_split_k,
    int shared_split_k,
    size_t svh_stride_u16
) {
    const int base = blockIdx.x * 128;
    if (base >= D) return;
    const int off = base + (threadIdx.x & 31) * 4;
    float4 acc;
    if (moe_down_combine_core(
            down_partials, expert_ids, expert_weights, down_svh_all,
            shared_partials, shared_svh, shared_weight,
            D, top_k, exp_split_k, shared_split_k, svh_stride_u16, off, acc)) {
        *reinterpret_cast<float4*>(moe_out + off) = acc;
    }
}

// Fuses moe_down_wht_combine_v2_f32 directly into multi-stream HC write: skips moe_out DRAM roundtrip and hc_write_f32 launch.
extern "C" __global__ __launch_bounds__(384)
void moe_down_combine_hc_write_f32(
    const float* __restrict__ down_partials,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint16_t* __restrict__ down_svh_all,
    const float* __restrict__ shared_partials,
    const uint16_t* __restrict__ shared_svh,
    const float* __restrict__ shared_weight,
    float* __restrict__ H,
    const float* __restrict__ hc_inject,
    int D,
    int S,
    int top_k,
    int exp_split_k,
    int shared_split_k,
    size_t svh_stride_u16
) {
    const int base = blockIdx.x * 128;
    if (base >= D) return;
    const int off = base + (threadIdx.x & 31) * 4;
    float4 acc;
    if (moe_down_combine_core(
            down_partials, expert_ids, expert_weights, down_svh_all,
            shared_partials, shared_svh, shared_weight,
            D, top_k, exp_split_k, shared_split_k, svh_stride_u16, off, acc)) {
        for (int s = 0; s < S; ++s) {
            const float inj = hc_inject[s];
            float* dst = H + static_cast<size_t>(s) * D + off;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, acc.x, cur.x);
            cur.y = __builtin_fmaf(inj, acc.y, cur.y);
            cur.z = __builtin_fmaf(inj, acc.z, cur.z);
            cur.w = __builtin_fmaf(inj, acc.w, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
        }
    }
}

// ---------- Dense Grouped LdsStreamRing<3, 2, 8> over front4x8 (128-bit b128 loads) ----------

struct Exl3LinJob {
    const uint32_t* tiles;
    const float* x;
    const uint16_t* suh;
    const uint16_t* svh;
    float* y;
    float* part;
    uint32_t* done;
    float* hc_h;
    const float* hc_inj;
    const float* z_gate;
    int in_dim;
    int out_dim;
    int k2;
    int cb_id;
    int split_k;
    int hc_streams;
};

__device__ __forceinline__ void ring_store_or_hc(const Exl3LinJob& job, int out_off, float4 yv) {
    if (job.hc_h != nullptr) {
        for (int s = 0; s < job.hc_streams; ++s) {
            const float inj = job.hc_inj[s];
            float* dst = job.hc_h + static_cast<size_t>(s) * job.out_dim + out_off;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, yv.x, cur.x);
            cur.y = __builtin_fmaf(inj, yv.y, cur.y);
            cur.z = __builtin_fmaf(inj, yv.z, cur.z);
            cur.w = __builtin_fmaf(inj, yv.w, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
        }
    } else {
        *reinterpret_cast<float4*>(job.y + out_off) = yv;
    }
}

struct Exl3GemvItem {
    uint32_t job;
    uint32_t s;
    uint32_t b0;
    uint32_t nb;
};

template <int Slots, int Loaders, int Consumers>
struct LdsStreamRing {
    uint32_t filled[Slots];
    uint32_t consumed[Slots];

    __device__ __forceinline__ void initialize(int tid) {
        if (tid < Slots) {
            filled[tid] = 0u;
            consumed[tid] = 0u;
        }
    }
    __device__ __forceinline__ void wait_writable(uint32_t seq) {
        const uint32_t need = static_cast<uint32_t>(Consumers) * (seq / static_cast<uint32_t>(Slots));
        while (__hip_atomic_load(&consumed[seq % Slots], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) < need) {
            __builtin_amdgcn_s_sleep(1);
        }
        asm volatile("" ::: "memory");
    }
    __device__ __forceinline__ void publish(uint32_t seq, int lane) {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        if (lane == 0) {
            __hip_atomic_fetch_add(&filled[seq % Slots], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
    }
    __device__ __forceinline__ void wait_ready(uint32_t seq) {
        const uint32_t need = static_cast<uint32_t>(Loaders) * (seq / static_cast<uint32_t>(Slots) + 1u);
        while (__hip_atomic_load(&filled[seq % Slots], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) < need) {
            __builtin_amdgcn_s_sleep(1);
        }
        asm volatile("" ::: "memory");
    }
    __device__ __forceinline__ void release(uint32_t seq, int lane) {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        if (lane == 0) {
            __hip_atomic_fetch_add(&consumed[seq % Slots], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
    }
};

template <class T>
__device__ __forceinline__ T stream_const(const T* p) {
    using CT = const __attribute__((address_space(4))) uint32_t;
    const CT* src = (const CT*)p;
    uint32_t raw[sizeof(T) / 4];
#pragma unroll
    for (int i = 0; i < static_cast<int>(sizeof(T) / 4); ++i) raw[i] = src[i];
    T v;
    __builtin_memcpy(&v, raw, sizeof(T));
    return v;
}

__device__ __forceinline__ void ring_consumer_barrier(uint32_t* arrived, uint32_t round, int lane) {
    if (lane == 0) {
        __hip_atomic_fetch_add(arrived, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    const uint32_t target = round * 8u;
    while (__hip_atomic_load(arrived, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) < target) {
        __builtin_amdgcn_s_sleep(1);
    }
}

template <int K>
__device__ __forceinline__ void ring_load_k(
    const Exl3LinJob& job,
    const Exl3GemvItem& item,
    uint32_t* payload,
    LdsStreamRing<3, 2, 8>& control,
    uint32_t base_seq
) {
    constexpr int T = 8 * K;
    constexpr int COL_VECS = 4 * T / 4; // 8 * K vectors per column block
    constexpr int CHUNK_BYTES = 8 * 4 * T * 4;
    constexpr int SLOT_WORDS = 8 * 4 * 8 * 8;
    const int a_tiles = job.in_dim >> 4;
    const int b_tiles = job.out_dim >> 4;
    const int span = a_tiles / job.split_k;
    const int count = span >> 2; // span is a multiple of 8 (hence 4)
    const int lane = threadIdx.x & 31;
    const int loader = threadIdx.x >> 5;
    const uint32_t total_bytes = static_cast<uint32_t>(static_cast<size_t>(a_tiles) * b_tiles * T * 4);
    const __amdgpu_buffer_rsrc_t rsrc = make_exl3_rsrc(job.tiles, total_bytes);
    const int items_per_chunk = job.split_k * (b_tiles >> 3);
    const int idx = static_cast<int>(item.s) * (b_tiles >> 3) + static_cast<int>(item.b0 >> 3);

    auto ld = [&](int seq, int v) -> uint4 {
        const int vi = v * 64 + loader * 32 + lane;
        const uint32_t vo = (vi < static_cast<int>(item.nb) * COL_VECS)
            ? static_cast<uint32_t>(idx * CHUNK_BYTES + (static_cast<int>(item.b0 & 7u) * COL_VECS + vi) * 16)
            : total_bytes;
        const uint32_t so = static_cast<uint32_t>(seq) * static_cast<uint32_t>(items_per_chunk) * static_cast<uint32_t>(CHUNK_BYTES);
#if defined(__AMDGCN__)
        const u32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo, so, kNtBufPolicy);
        return *reinterpret_cast<const uint4*>(&raw);
#else
        return make_uint4(0, 0, 0, 0);
#endif
    };

#define RL_LD(R, S) \
    R##0 = ld(S, 0); R##1 = ld(S, 1); \
    if constexpr (K > 2) R##2 = ld(S, 2); \
    if constexpr (K > 3) R##3 = ld(S, 3); \
    if constexpr (K > 4) R##4 = ld(S, 4); \
    if constexpr (K > 5) R##5 = ld(S, 5); \
    if constexpr (K > 6) R##6 = ld(S, 6); \
    if constexpr (K > 7) R##7 = ld(S, 7)
#define RL_PUT(R, S) \
    if ((S) < count) { \
        const uint32_t gseq = base_seq + static_cast<uint32_t>(S); \
        control.wait_writable(gseq); \
        uint4* dst = reinterpret_cast<uint4*>(payload + (gseq % 3u) * SLOT_WORDS) + loader * 32 + lane; \
        dst[0] = R##0; dst[64] = R##1; \
        if constexpr (K > 2) dst[128] = R##2; \
        if constexpr (K > 3) dst[192] = R##3; \
        if constexpr (K > 4) dst[256] = R##4; \
        if constexpr (K > 5) dst[320] = R##5; \
        if constexpr (K > 6) dst[384] = R##6; \
        if constexpr (K > 7) dst[448] = R##7; \
        control.publish(gseq, lane); \
    }

    uint4 A0, A1, A2, A3, A4, A5, A6, A7, B0, B1, B2, B3, B4, B5, B6, B7;
    RL_LD(A, 0);
    int seq = 0;
    for (; seq + 2 < count; seq += 2) {
        RL_LD(B, seq + 1);
        RL_PUT(A, seq);
        RL_LD(A, seq + 2);
        RL_PUT(B, seq + 1);
    }
    if (seq + 1 < count) { RL_LD(B, seq + 1); }
    RL_PUT(A, seq);
    RL_PUT(B, seq + 1);
#undef RL_LD
#undef RL_PUT
}

template <int K>
__device__ __forceinline__ void ring_compute_k(
    const Exl3LinJob& job,
    const Exl3GemvItem& item,
    const uint32_t* payload,
    LdsStreamRing<3, 2, 8>& control,
    const uint32_t* x_lds,
    uint32_t base_seq,
    float& acc0,
    float& acc1
) {
    constexpr int K2 = K * 2;
    constexpr int T = 8 * K;
    constexpr int SLOT_WORDS = 8 * 4 * 8 * 8;
    const int lane = threadIdx.x & 31;
    const int cw = __builtin_amdgcn_readfirstlane((threadIdx.x >> 5) - 2);
    const int span = (job.in_dim >> 4) / job.split_k;

    const int e0 = (8 * lane + 1) * K;
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s - (dw << 5));
    const int pair_m1 = lane & 3;
    const __half2* xh_base = reinterpret_cast<const __half2*>(x_lds);

    acc0 = 0.0f;
    acc1 = 0.0f;
    const int count = span >> 2;
    for (int seq = 0; seq < count; ++seq) {
        const uint32_t gseq = base_seq + static_cast<uint32_t>(seq);
        control.wait_ready(gseq);
        if (cw < static_cast<int>(item.nb)) {
            const uint32_t* col_tiles = payload + (gseq % 3u) * SLOT_WORDS + cw * 4 * T;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t* tile = col_tiles + q * T;
                const uint32_t w0 = tile[d0];
                const uint32_t w1 = tile[d1];
                const uint32_t w2 = (K > 4) ? tile[d2] : 0u;
                __half2 P[4];
                decode_lane_h2<K2, 0>(w0, w1, w2, sh, P);
                const __half2* xa_h2 = xh_base + ((seq * 4 + q) << 3);
                const __half2 x_lo = xa_h2[pair_m1];
                const __half2 x_hi = xa_h2[pair_m1 + 4];
                acc0 = exl3_dot2(P[0], x_lo, acc0);
                acc0 = exl3_dot2(P[1], x_hi, acc0);
                acc1 = exl3_dot2(P[2], x_lo, acc1);
                acc1 = exl3_dot2(P[3], x_hi, acc1);
            }
        }
        control.release(gseq, lane);
    }
}

// Persistent ring-buffered grouped dense EXL3 GEMV (`front4x8` layout, fused input & output WHT-128).
// Launch: grid = (min(n_items, cu_grid), 1, 1), block = (320, 1, 1), shared_bytes = 2 * max_xs_words * 4.
extern "C" __global__ __launch_bounds__(320)
void exl3_ring_flow_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int xs_words
) {
    __shared__ LdsStreamRing<3, 2, 8> control;
    __shared__ uint32_t payload[3 * 8 * 4 * 8 * 8];
    __shared__ float y_stage[128];
    __shared__ uint32_t arrived;
    extern __shared__ uint32_t xs[];

    const int lane = threadIdx.x & 31;
    control.initialize(threadIdx.x);
    if (threadIdx.x == 0) arrived = 0u;
    __syncthreads();

    uint32_t seq = 0u;
    if (threadIdx.x < 64) {
        for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
            const Exl3GemvItem item = stream_const(&items[it]);
            const Exl3LinJob job = stream_const(&jobs[item.job]);
            const int K = __builtin_amdgcn_readfirstlane(job.k2 >> 1);
            if (K == 2) ring_load_k<2>(job, item, payload, control, seq);
            else if (K == 3) ring_load_k<3>(job, item, payload, control, seq);
            else if (K == 4) ring_load_k<4>(job, item, payload, control, seq);
            else if (K == 5) ring_load_k<5>(job, item, payload, control, seq);
            else if (K == 6) ring_load_k<6>(job, item, payload, control, seq);
            else if (K == 7) ring_load_k<7>(job, item, payload, control, seq);
            else ring_load_k<8>(job, item, payload, control, seq);
            seq += static_cast<uint32_t>((job.in_dim >> 4) / job.split_k) >> 2;
        }
        return;
    }

    const int cw = __builtin_amdgcn_readfirstlane((threadIdx.x >> 5) - 2);
    uint32_t round = 0u;
    constexpr float kNorm = 0.088388347648f;

    for (int it = blockIdx.x, k = 0; it < n_items; it += gridDim.x, ++k) {
        const Exl3GemvItem item = stream_const(&items[it]);
        const Exl3LinJob job = stream_const(&jobs[item.job]);
        const int K = __builtin_amdgcn_readfirstlane(job.k2 >> 1);
        const int span = (job.in_dim >> 4) / job.split_k;
        const int a0 = static_cast<int>(item.s) * span;
        uint32_t* x_buf = xs + (k & 1) * xs_words;

        // Fill activations (suh + WHT-128 -> fp16) into x_buf in parallel across 8 compute waves.
        const int n_wht = span >> 3;
        for (int wb = cw; wb < n_wht; wb += 8) {
            const int off = (a0 << 4) + (wb << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(job.x + off);
            if (job.z_gate != nullptr) {
                const float4 zv = *reinterpret_cast<const float4*>(job.z_gate + off);
                xv.x /= (1.0f + expf(-zv.x));
                xv.y /= (1.0f + expf(-zv.y));
                xv.z /= (1.0f + expf(-zv.z));
                xv.w /= (1.0f + expf(-zv.w));
            }
            float v[4] = {
                f16_round_f32(xv.x),
                f16_round_f32(xv.y),
                f16_round_f32(xv.z),
                f16_round_f32(xv.w)
            };
            if (job.suh) {
                const uint2 sv = *reinterpret_cast<const uint2*>(job.suh + off);
                v[0] = f16_round_f32(v[0] * f16_bits_to_f32(sv.x & 0xFFFFu));
                v[1] = f16_round_f32(v[1] * f16_bits_to_f32(sv.x >> 16));
                v[2] = f16_round_f32(v[2] * f16_bits_to_f32(sv.y & 0xFFFFu));
                v[3] = f16_round_f32(v[3] * f16_bits_to_f32(sv.y >> 16));
            }
            wht128_wave32(v);
            __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
            __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
            uint2 out_u2;
            out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
            out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
            *reinterpret_cast<uint2*>(x_buf + (wb << 6) + (lane << 1)) = out_u2;
        }
        ring_consumer_barrier(&arrived, ++round, lane);

        float acc0 = 0.0f, acc1 = 0.0f;
        if (K == 2) ring_compute_k<2>(job, item, payload, control, x_buf, seq, acc0, acc1);
        else if (K == 3) ring_compute_k<3>(job, item, payload, control, x_buf, seq, acc0, acc1);
        else if (K == 4) ring_compute_k<4>(job, item, payload, control, x_buf, seq, acc0, acc1);
        else if (K == 5) ring_compute_k<5>(job, item, payload, control, x_buf, seq, acc0, acc1);
        else if (K == 6) ring_compute_k<6>(job, item, payload, control, x_buf, seq, acc0, acc1);
        else if (K == 7) ring_compute_k<7>(job, item, payload, control, x_buf, seq, acc0, acc1);
        else ring_compute_k<8>(job, item, payload, control, x_buf, seq, acc0, acc1);
        seq += static_cast<uint32_t>(span >> 2);

        acc0 += __shfl_xor(acc0, 1, 32);
        acc0 += __shfl_xor(acc0, 2, 32);
        acc1 += __shfl_xor(acc1, 1, 32);
        acc1 += __shfl_xor(acc1, 2, 32);
        const int c0 = lane >> 2;

        if (job.split_k == 1) {
            if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                y_stage[cw * 16 + c0] = acc0;
                y_stage[cw * 16 + 8 + c0] = acc1;
            }
            ring_consumer_barrier(&arrived, ++round, lane);
            if (cw == 0) {
                const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                if (out_off < job.out_dim) {
                    float v[4] = {
                        y_stage[lane * 4 + 0],
                        y_stage[lane * 4 + 1],
                        y_stage[lane * 4 + 2],
                        y_stage[lane * 4 + 3]
                    };
                    wht128_wave32(v);
                    const uint2 sv = job.svh
                        ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                        : make_uint2(0x3C003C00u, 0x3C003C00u);
                    const float4 yv = make_float4(
                        v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                        v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                        v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                        v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                    );
                    ring_store_or_hc(job, out_off, yv);
                }
            }
        } else {
            if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                const size_t p_off = static_cast<size_t>(item.s) * job.out_dim + (item.b0 + cw) * 16 + c0;
                job.part[p_off] = acc0;
                job.part[p_off + 8] = acc1;
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            ring_consumer_barrier(&arrived, ++round, lane);
            if (cw == 0) {
                const int blk8 = static_cast<int>(item.b0 >> 3);
                bool last = false;
                if (lane == 0) {
                    const uint32_t prev = __hip_atomic_fetch_add(&job.done[blk8], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    last = (prev == static_cast<uint32_t>(job.split_k - 1));
                    if (last) __hip_atomic_store(&job.done[blk8], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                if (__shfl(last, 0)) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int sp = 0; sp < job.split_k; ++sp) {
                            const float4 pv = *reinterpret_cast<const float4*>(job.part + static_cast<size_t>(sp) * job.out_dim + out_off);
                            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
                        }
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        ring_store_or_hc(job, out_off, yv);
                    }
                }
            }
        }
    }
}

struct SgLinJob {
    uint64_t tiles;
    uint64_t xh;
    uint64_t suh;
    uint64_t svh;
    uint64_t partial;
    int32_t in_dim;
    int32_t out_dim;
    int32_t k2;
    int32_t rows;
};

struct SgExpertBases {
    uint64_t g_tr;
    uint64_t g_suh;
    uint64_t g_svh;
    uint64_t g_tr_stride;
    uint64_t g_suh_stride;
    uint64_t g_svh_stride;
    uint64_t u_tr;
    uint64_t u_suh;
    uint64_t u_svh;
    uint64_t u_tr_stride;
    uint64_t u_suh_stride;
    uint64_t u_svh_stride;
    uint64_t d_tr;
    uint64_t d_suh;
    uint64_t d_svh;
    uint64_t d_tr_stride;
    uint64_t d_suh_stride;
    uint64_t d_svh_stride;
    int32_t top_k;
    int32_t pad;
};

typedef uint32_t sg_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ __half2 sg_as_h2(uint32_t v) {
    union {
        uint32_t u;
        __half2 h;
    } cvt;
    cvt.u = v;
    return cvt.h;
}

__device__ __forceinline__ uint32_t sg_xor8(uint32_t v) {
    return __builtin_amdgcn_permlane16(v, v, 0xFEDCBA98u, 0x76543210u, false, false);
}

__device__ __forceinline__ uint32_t sg_xor16(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
}

__device__ __forceinline__ float sg_xor8f(float v) {
    return __uint_as_float(sg_xor8(__float_as_uint(v)));
}

__device__ __forceinline__ float sg_xor16f(float v) {
    return __uint_as_float(sg_xor16(__float_as_uint(v)));
}

__device__ __forceinline__ void sg_transpose(uint32_t (&v)[4], int lane) {
    const bool b3 = (lane & 8) != 0;
    const bool b4 = (lane & 16) != 0;
#pragma unroll
    for (int k = 0; k < 4; k += 2) {
        const uint32_t r = sg_xor8(b3 ? v[k] : v[k + 1]);
        v[k] = b3 ? r : v[k];
        v[k + 1] = b3 ? v[k + 1] : r;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t r = sg_xor16(b4 ? v[k] : v[k + 2]);
        v[k] = b4 ? r : v[k];
        v[k + 2] = b4 ? v[k + 2] : r;
    }
}

template <int N>
struct SgX {
    static constexpr int NX = (N + 3) / 4;
    __amdgpu_buffer_rsrc_t rs;
    int vo[NX];
    int so0;

    __device__ __forceinline__ SgX(const SgLinJob& j, int a_tiles, int lane, int rows = N) {
        const uint32_t* xg = reinterpret_cast<const uint32_t*>(j.xh);
        const uint32_t bytes = static_cast<uint32_t>(rows * a_tiles * 32);
        rs = make_exl3_rsrc(xg, bytes);
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int row = 4 * i + (lane >> 3);
            vo[i] = row < rows ? (row * a_tiles * 8 + 4 * (lane & 7)) * 4 : static_cast<int>(bytes);
        }
        so0 = (lane >> 3) * 32 + ((lane & 7) >> 1) * 2 + (lane & 1);
    }

    __device__ __forceinline__ void load(int s, sg_u32x4 (&d)[NX]) const {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            d[i] = __builtin_amdgcn_raw_buffer_load_b128(rs, vo[i], s * 128, 0);
        }
    }

    __device__ __forceinline__ void store(uint32_t* slot, uint32_t* dummy, const sg_u32x4 (&d)[NX], int lane) const {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            uint32_t* p = (4 * i + (lane >> 3) < N) ? (slot + 128 * i + so0) : (dummy + (lane & 7));
            p[0] = d[i][0];
            p[8] = d[i][1];
            p[16] = d[i][2];
            p[24] = d[i][3];
        }
    }
};

template <int N, int D>
__device__ __forceinline__ void sg_unit_k4(
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows = N,
    uint32_t* pjc = nullptr,
    uint32_t* pold = nullptr
) {
    const int lane = threadIdx.x & 31;
    const int e = lane >> 3;
    const int A = __builtin_amdgcn_readfirstlane(j.in_dim >> 4);
    const int steps = A >> 2;
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(j.tiles) + static_cast<size_t>(cb) * A * 32;
    const __amdgpu_buffer_rsrc_t rs = make_exl3_rsrc(tiles, static_cast<uint32_t>(A) * 128u);
    constexpr unsigned kDpp8Prev = 7u | (0u << 3) | (1u << 6) | (2u << 9) | (3u << 12) | (4u << 15) | (5u << 18) | (6u << 21);

    const SgX<N> xs(j, A, lane, rows);
    constexpr int NX = SgX<N>::NX;
    sg_u32x4 wr[D];
    sg_u32x4 xr[D][NX];
    sg_u32x4 x0[NX];
    xs.load(0, x0);
#pragma unroll
    for (int f = 0; f < D; ++f) {
        xs.load(f + 1, xr[(f + 1) % D]);
        wr[f] = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, f * 512, kNtBufPolicy);
        __builtin_amdgcn_sched_barrier(0);
    }
    xs.store(xw, xw + 2 * N * 32, x0, lane);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

    float acc[N][2];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    auto do_step = [&](int s, int f) {
        xs.store(xw + ((s + 1) & 1) * N * 32, xw + 2 * N * 32, xr[(f + 1) % D], lane);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

        const sg_u32x4 w = wr[f];
        uint32_t v[4] = {w[0], w[1], w[2], w[3]};
        uint32_t p[4] = {
            static_cast<uint32_t>(__builtin_amdgcn_mov_dpp8(static_cast<int>(w[3]), kDpp8Prev)),
            w[0],
            w[1],
            w[2]
        };
        sg_transpose(v, lane);
        sg_transpose(p, lane);

        __half2 P[4][4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            decode_lane_h2<8, 0>(p[g], v[g], 0u, 12u, P[g]);
        }

        xs.load(s + 1 + D, xr[(f + 1) % D]);
        wr[f] = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, (s + D) * 512, kNtBufPolicy);
        __builtin_amdgcn_sched_barrier(0);

        const uint32_t* xsl = xw + (s & 1) * N * 32 + e * 8;
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const uint32_t* xr_ptr = xsl + r * 32;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const __half2 ha = sg_as_h2(xr_ptr[2 * g]);
                const __half2 hb = sg_as_h2(xr_ptr[2 * g + 1]);
                acc[r][0] = exl3_dot2(P[g][0], ha, acc[r][0]);
                acc[r][0] = exl3_dot2(P[g][1], hb, acc[r][0]);
                acc[r][1] = exl3_dot2(P[g][2], ha, acc[r][1]);
                acc[r][1] = exl3_dot2(P[g][3], hb, acc[r][1]);
            }
        }
    };

    if (steps % D != 0) __builtin_trap();
    for (int s0 = 0; s0 < steps; s0 += D) {
        if (pjc != nullptr && s0 == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            uint32_t o = 0;
            if (lane == 0) {
                o = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            *pold = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(o), 0)));
        }
#pragma unroll
        for (int f = 0; f < D; ++f) {
            do_step(s0 + f, f);
        }
    }

    float* out = reinterpret_cast<float*>(j.partial);
    const int col = 16 * cb + (lane & 7);
#pragma unroll
    for (int r = 0; r < N; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float val = acc[r][h];
            val += sg_xor8f(val);
            val += sg_xor16f(val);
            if (lane < 8 && r < rows) {
                out[static_cast<size_t>(r) * j.out_dim + col + 8 * h] = val;
            }
        }
    }
}

template <int K2, int N, int DS>
__device__ __forceinline__ void sg_unit_kt(
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows = N,
    uint32_t* pjc = nullptr,
    uint32_t* pold = nullptr
) {
    constexpr int T = 4 * K2;
    constexpr int K_FLOOR = K2 >> 1;
    constexpr int K_ODD = K2 & 1;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;
    const int A = __builtin_amdgcn_readfirstlane(j.in_dim >> 4);
    const int steps = A >> 2;

    const int e0 = (8 * lane + 1) * K_FLOOR + (K_ODD ? (4 * lane) : 0);
    const int s_bit = e0 - 16;
    const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));
    const uint32_t o0 = static_cast<uint32_t>(d0 * 4);
    const uint32_t o1 = static_cast<uint32_t>(d1 * 4);
    const uint32_t o2 = static_cast<uint32_t>(d2 * 4);

    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(j.tiles) + static_cast<size_t>(cb) * A * T;
    const __amdgpu_buffer_rsrc_t rs = make_exl3_rsrc(tiles, static_cast<uint32_t>(A) * T * 4u);

    const SgX<N> xs(j, A, lane, rows);
    constexpr int NX = SgX<N>::NX;
    uint32_t wr[DS][4][3];
    sg_u32x4 xr[DS][NX];

    auto load_step = [&](int s, uint32_t (&dst)[4][3]) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t so = static_cast<uint32_t>((4 * s + g) * T * 4);
            dst[g][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kNtBufPolicy);
            dst[g][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kNtBufPolicy);
            dst[g][2] = (K2 > 8) ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kNtBufPolicy) : 0u;
        }
    };

    sg_u32x4 x0[NX];
    xs.load(0, x0);
#pragma unroll
    for (int f = 0; f < DS; ++f) {
        xs.load(f + 1, xr[(f + 1) % DS]);
        load_step(f, wr[f]);
        __builtin_amdgcn_sched_barrier(0);
    }
    xs.store(xw, xw + 2 * N * 32, x0, lane);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

    float acc[N][2];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    auto do_step = [&](int s, int f) {
        xs.store(xw + ((s + 1) & 1) * N * 32, xw + 2 * N * 32, xr[(f + 1) % DS], lane);
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

        __half2 P[4][4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            decode_lane_h2<K2, 0>(wr[f][g][0], wr[f][g][1], wr[f][g][2], sh, P[g]);
        }

        xs.load(s + 1 + DS, xr[(f + 1) % DS]);
        load_step(s + DS, wr[f]);
        __builtin_amdgcn_sched_barrier(0);

        const uint32_t* xsl = xw + (s & 1) * N * 32 + q * 8;
#pragma unroll
        for (int r = 0; r < N; ++r) {
            const uint32_t* xr_ptr = xsl + r * 32;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const __half2 ha = sg_as_h2(xr_ptr[2 * g]);
                const __half2 hb = sg_as_h2(xr_ptr[2 * g + 1]);
                acc[r][0] = exl3_dot2(P[g][0], ha, acc[r][0]);
                acc[r][0] = exl3_dot2(P[g][1], hb, acc[r][0]);
                acc[r][1] = exl3_dot2(P[g][2], ha, acc[r][1]);
                acc[r][1] = exl3_dot2(P[g][3], hb, acc[r][1]);
            }
        }
    };

    if (steps % DS != 0) __builtin_trap();
    for (int s0 = 0; s0 < steps; s0 += DS) {
        if (pjc != nullptr && s0 == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            uint32_t o = 0;
            if (lane == 0) {
                o = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            *pold = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(o), 0)));
        }
#pragma unroll
        for (int f = 0; f < DS; ++f) {
            do_step(s0 + f, f);
        }
    }

    float* out = reinterpret_cast<float*>(j.partial);
    const int col = 16 * cb + (lane >> 2);
#pragma unroll
    for (int r = 0; r < N; ++r) {
        float v0 = acc[r][0];
        v0 += __shfl_xor(v0, 1, 32);
        v0 += __shfl_xor(v0, 2, 32);
        float v1 = acc[r][1];
        v1 += __shfl_xor(v1, 1, 32);
        v1 += __shfl_xor(v1, 2, 32);
        if (q == 0 && r < rows) {
            out[static_cast<size_t>(r) * j.out_dim + col] = v0;
            out[static_cast<size_t>(r) * j.out_dim + col + 8] = v1;
        }
    }
}

template <int N, int DS>
__device__ __forceinline__ void sg_unit_k6(
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows = N,
    uint32_t* pjc = nullptr,
    uint32_t* pold = nullptr
) {
    sg_unit_kt<12, N, DS>(j, cb, xw, rows, pjc, pold);
}

// Coalesced 640B (1x b128 + 1x b32) LDS-staged, 1-step-ahead pipelined K5 (k2=10) unit.
// Replaces 12x uncoalesced b32 loads in sg_unit_kt<10, N, 1> while preserving bitwise dot order.
template <int N>
__device__ __forceinline__ void sg_unit_k5_lds(
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    uint32_t* wl,
    int rows = N,
    uint32_t* pjc = nullptr,
    uint32_t* pold = nullptr
) {
    constexpr int K2 = 10;
    constexpr int T = 40;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;
    const int A = __builtin_amdgcn_readfirstlane(j.in_dim >> 4);
    const int steps = A >> 2;

    const int e0 = (8 * lane + 1) * 5;
    const int s_bit = e0 - 16;
    const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));

    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(j.tiles) + static_cast<size_t>(cb) * A * T;
    const __amdgpu_buffer_rsrc_t rs = make_exl3_rsrc(tiles, static_cast<uint32_t>(A) * 160u);

    auto load_k5_step = [&](int s, sg_u32x4& w4, uint32_t& w1) {
        const uint32_t base_so = static_cast<uint32_t>(s * 640);
        w4 = __builtin_amdgcn_raw_buffer_load_b128(rs, static_cast<uint32_t>(lane * 16), base_so, kNtBufPolicy);
        w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, static_cast<uint32_t>(512 + lane * 4), base_so, kNtBufPolicy);
    };

    const SgX<N> xs(j, A, lane, rows);
    constexpr int NX = SgX<N>::NX;
    sg_u32x4 x0[NX];
    sg_u32x4 xr[NX];
    xs.load(0, x0);
    sg_u32x4 cur4 = {};
    uint32_t cur1 = 0u;
    load_k5_step(0, cur4, cur1);
    if (steps > 1) xs.load(1, xr);
    xs.store(xw, xw + 2 * N * 32, x0, lane);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

    float acc[N][2];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    for (int s = 0; s < steps; ++s) {
        if (pjc != nullptr && s == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            uint32_t o = 0;
            if (lane == 0) {
                o = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            *pold = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(o), 0)));
        }

        *reinterpret_cast<sg_u32x4*>(&wl[lane * 4]) = cur4;
        wl[128 + lane] = cur1;
        if (s + 1 < steps) {
            xs.store(xw + ((s + 1) & 1) * N * 32, xw + 2 * N * 32, xr, lane);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

        sg_u32x4 nxt4 = {};
        uint32_t nxt1 = 0u;
        if (s + 1 < steps) {
            load_k5_step(s + 1, nxt4, nxt1);
        }
        if (s + 2 < steps) {
            xs.load(s + 2, xr);
        }
        __builtin_amdgcn_sched_barrier(0);

        const uint32_t* xsl = xw + (s & 1) * N * 32 + q * 8;
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t* tg = wl + g * T;
            __half2 pg[4];
            decode_lane_h2<K2, 0>(tg[d0], tg[d1], tg[d2], sh, pg);
#pragma unroll
            for (int r = 0; r < N; ++r) {
                const uint32_t* xr_ptr = xsl + r * 32 + 2 * g;
                const __half2 ha = sg_as_h2(xr_ptr[0]);
                const __half2 hb = sg_as_h2(xr_ptr[1]);
                acc[r][0] = exl3_dot2(pg[0], ha, acc[r][0]);
                acc[r][0] = exl3_dot2(pg[1], hb, acc[r][0]);
                acc[r][1] = exl3_dot2(pg[2], ha, acc[r][1]);
                acc[r][1] = exl3_dot2(pg[3], hb, acc[r][1]);
            }
        }
        cur4 = nxt4;
        cur1 = nxt1;
    }

    float* out = reinterpret_cast<float*>(j.partial);
    const int col = 16 * cb + (lane >> 2);
#pragma unroll
    for (int r = 0; r < N; ++r) {
        float v0 = acc[r][0];
        v0 += __shfl_xor(v0, 1, 32);
        v0 += __shfl_xor(v0, 2, 32);
        float v1 = acc[r][1];
        v1 += __shfl_xor(v1, 1, 32);
        v1 += __shfl_xor(v1, 2, 32);
        if (q == 0 && r < rows) {
            out[static_cast<size_t>(r) * j.out_dim + col] = v0;
            out[static_cast<size_t>(r) * j.out_dim + col + 8] = v1;
        }
    }
}

template <int N, int DK4, int DK6>
__device__ __forceinline__ void sg_unit_dispatch(
    int k2,
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows,
    uint32_t* pjc,
    uint32_t* pold
) {
    if (k2 == 8) sg_unit_k4<N, DK4>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 10) sg_unit_kt<10, N, 1>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 12) sg_unit_kt<12, N, DK6>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 16) sg_unit_kt<16, N, 1>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 6) sg_unit_kt<6, N, 1>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 14) sg_unit_kt<14, N, 1>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 4) sg_unit_kt<4, N, 1>(j, cb, xw, rows, pjc, pold);
    else __builtin_trap();
}

// Up to 8-row K=4 MoE unit reusing the 288-dword/wave LDS (`xw[0..127]` = rows 0..3, `xw[128..255]` = rows 4..7, `xw[256..263]` = dummy)
// so M=5..8 routed experts read K=4 weights ONCE without increasing block LDS footprint.
__device__ __forceinline__ void sg_unit_k4_m8(
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows,
    uint32_t* pjc,
    uint32_t* pold
) {
    const int lane = threadIdx.x & 31;
    const int e = lane >> 3;
    const int A = __builtin_amdgcn_readfirstlane(j.in_dim >> 4);
    const int steps = A >> 2;
    const int r_lo = (rows < 4) ? rows : 4;
    const int r_hi = (rows > 4) ? (rows - 4) : 0;
    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(j.tiles) + static_cast<size_t>(cb) * A * 32;
    const __amdgpu_buffer_rsrc_t rs = make_exl3_rsrc(tiles, static_cast<uint32_t>(A) * 128u);
    constexpr unsigned kDpp8Prev = 7u | (0u << 3) | (1u << 6) | (2u << 9) | (3u << 12) | (4u << 15) | (5u << 18) | (6u << 21);

    const SgX<4> xs0(j, A, lane, r_lo);
    SgLinJob j_hi = j;
    j_hi.xh = j.xh + static_cast<uint64_t>(4) * static_cast<uint64_t>(A) * 32ull;
    const SgX<4> xs1(j_hi, A, lane, r_hi);

    sg_u32x4 wr = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, 0, kNtBufPolicy);
    sg_u32x4 xr0[1], xr1[1];
    xs0.load(0, xr0);
    xs1.load(0, xr1);
    xs0.store(xw, xw + 256, xr0, lane);
    xs1.store(xw + 128, xw + 256, xr1, lane);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

    float acc[8][2];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    for (int s = 0; s < steps; ++s) {
        if (pjc != nullptr && s == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            uint32_t o = 0;
            if (lane == 0) {
                o = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            *pold = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(o), 0)));
        }

        uint32_t v[4] = {wr[0], wr[1], wr[2], wr[3]};
        uint32_t p[4] = {
            static_cast<uint32_t>(__builtin_amdgcn_mov_dpp8(static_cast<int>(wr[3]), kDpp8Prev)),
            wr[0],
            wr[1],
            wr[2]
        };
        sg_transpose(v, lane);
        sg_transpose(p, lane);

        const uint32_t* xsl0 = xw + e * 8;
        const uint32_t* xsl1 = xw + 128 + e * 8;
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            __half2 pg[4];
            decode_lane_h2<8, 0>(p[g], v[g], 0u, 12u, pg);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t* xr_ptr = xsl0 + r * 32;
                const __half2 ha = sg_as_h2(xr_ptr[2 * g]);
                const __half2 hb = sg_as_h2(xr_ptr[2 * g + 1]);
                acc[r][0] = exl3_dot2(pg[0], ha, acc[r][0]);
                acc[r][0] = exl3_dot2(pg[1], hb, acc[r][0]);
                acc[r][1] = exl3_dot2(pg[2], ha, acc[r][1]);
                acc[r][1] = exl3_dot2(pg[3], hb, acc[r][1]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t* xr_ptr = xsl1 + r * 32;
                const __half2 ha = sg_as_h2(xr_ptr[2 * g]);
                const __half2 hb = sg_as_h2(xr_ptr[2 * g + 1]);
                acc[4 + r][0] = exl3_dot2(pg[0], ha, acc[4 + r][0]);
                acc[4 + r][0] = exl3_dot2(pg[1], hb, acc[4 + r][0]);
                acc[4 + r][1] = exl3_dot2(pg[2], ha, acc[4 + r][1]);
                acc[4 + r][1] = exl3_dot2(pg[3], hb, acc[4 + r][1]);
            }
        }

        if (s + 1 < steps) {
            xs0.load(s + 1, xr0);
            xs1.load(s + 1, xr1);
            wr = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16, (s + 1) * 512, kNtBufPolicy);
            xs0.store(xw, xw + 256, xr0, lane);
            xs1.store(xw + 128, xw + 256, xr1, lane);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        }
    }

    float* out = reinterpret_cast<float*>(j.partial);
    const int col = 16 * cb + (lane & 7);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float val = acc[r][h];
            val += sg_xor8f(val);
            val += sg_xor16f(val);
            if (lane < 8 && r < rows) {
                out[static_cast<size_t>(r) * j.out_dim + col + 8 * h] = val;
            }
        }
    }
}

// Up to 8-row MoE unit reusing the 288-dword/wave LDS (`xw[0..127]` = rows 0..3, `xw[128..255]` = rows 4..7, `xw[256..263]` = dummy)
// so M=5..8 shared expert reads weights ONCE across any supported bit-width without increasing block LDS footprint.
template <int K2>
__device__ __forceinline__ void sg_unit_kt_m8(
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows,
    uint32_t* pjc,
    uint32_t* pold
) {
    constexpr int T = 4 * K2;
    constexpr int K_FLOOR = K2 >> 1;
    constexpr int K_ODD = K2 & 1;
    const int lane = threadIdx.x & 31;
    const int q = lane & 3;
    const int A = __builtin_amdgcn_readfirstlane(j.in_dim >> 4);
    const int steps = A >> 2;
    const int r_lo = (rows < 4) ? rows : 4;
    const int r_hi = (rows > 4) ? (rows - 4) : 0;

    const int e0 = (8 * lane + 1) * K_FLOOR + (K_ODD ? (4 * lane) : 0);
    const int s_bit = e0 - 16;
    const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));
    const uint32_t o0 = static_cast<uint32_t>(d0 * 4);
    const uint32_t o1 = static_cast<uint32_t>(d1 * 4);
    const uint32_t o2 = static_cast<uint32_t>(d2 * 4);

    const uint32_t* tiles = reinterpret_cast<const uint32_t*>(j.tiles) + static_cast<size_t>(cb) * A * T;
    const __amdgpu_buffer_rsrc_t rs = make_exl3_rsrc(tiles, static_cast<uint32_t>(A) * T * 4u);

    const SgX<4> xs0(j, A, lane, r_lo);
    SgLinJob j_hi = j;
    j_hi.xh = j.xh + static_cast<uint64_t>(4) * static_cast<uint64_t>(A) * 32ull;
    const SgX<4> xs1(j_hi, A, lane, r_hi);

    sg_u32x4 xr0[1], xr1[1];
    xs0.load(0, xr0);
    xs1.load(0, xr1);
    xs0.store(xw, xw + 256, xr0, lane);
    xs1.store(xw + 128, xw + 256, xr1, lane);
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

    float acc[8][2];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r][0] = 0.0f;
        acc[r][1] = 0.0f;
    }

    for (int s = 0; s < steps; ++s) {
        if (pjc != nullptr && s == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            uint32_t o = 0;
            if (lane == 0) {
                o = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            *pold = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(o), 0)));
        }

        const uint32_t* xsl0 = xw + q * 8;
        const uint32_t* xsl1 = xw + 128 + q * 8;
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t so = static_cast<uint32_t>((4 * s + g) * T * 4);
            const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kNtBufPolicy);
            const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kNtBufPolicy);
            const uint32_t w2 = (K2 > 8) ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kNtBufPolicy) : 0u;
            __half2 pg[4];
            decode_lane_h2<K2, 0>(w0, w1, w2, sh, pg);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t* xr_ptr = xsl0 + r * 32;
                const __half2 ha = sg_as_h2(xr_ptr[2 * g]);
                const __half2 hb = sg_as_h2(xr_ptr[2 * g + 1]);
                acc[r][0] = exl3_dot2(pg[0], ha, acc[r][0]);
                acc[r][0] = exl3_dot2(pg[1], hb, acc[r][0]);
                acc[r][1] = exl3_dot2(pg[2], ha, acc[r][1]);
                acc[r][1] = exl3_dot2(pg[3], hb, acc[r][1]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t* xr_ptr = xsl1 + r * 32;
                const __half2 ha = sg_as_h2(xr_ptr[2 * g]);
                const __half2 hb = sg_as_h2(xr_ptr[2 * g + 1]);
                acc[4 + r][0] = exl3_dot2(pg[0], ha, acc[4 + r][0]);
                acc[4 + r][0] = exl3_dot2(pg[1], hb, acc[4 + r][0]);
                acc[4 + r][1] = exl3_dot2(pg[2], ha, acc[4 + r][1]);
                acc[4 + r][1] = exl3_dot2(pg[3], hb, acc[4 + r][1]);
            }
        }

        if (s + 1 < steps) {
            xs0.load(s + 1, xr0);
            xs1.load(s + 1, xr1);
            xs0.store(xw, xw + 256, xr0, lane);
            xs1.store(xw + 128, xw + 256, xr1, lane);
            __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
        }
    }

    float* out = reinterpret_cast<float*>(j.partial);
    const int col = 16 * cb + (lane >> 2);
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float v0 = acc[r][0];
        v0 += __shfl_xor(v0, 1, 32);
        v0 += __shfl_xor(v0, 2, 32);
        float v1 = acc[r][1];
        v1 += __shfl_xor(v1, 1, 32);
        v1 += __shfl_xor(v1, 2, 32);
        if (q == 0 && r < rows) {
            out[static_cast<size_t>(r) * j.out_dim + col] = v0;
            out[static_cast<size_t>(r) * j.out_dim + col + 8] = v1;
        }
    }
}

__device__ __forceinline__ void sg_unit_m8_dispatch(
    int k2,
    const SgLinJob& j,
    int cb,
    uint32_t* xw,
    int rows,
    uint32_t* pjc,
    uint32_t* pold
) {
    if (k2 == 8) sg_unit_k4_m8(j, cb, xw, rows, pjc, pold);
    else if (k2 == 10) sg_unit_kt_m8<10>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 12) sg_unit_kt_m8<12>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 16) sg_unit_kt_m8<16>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 6) sg_unit_kt_m8<6>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 14) sg_unit_kt_m8<14>(j, cb, xw, rows, pjc, pold);
    else if (k2 == 4) sg_unit_kt_m8<4>(j, cb, xw, rows, pjc, pold);
    else __builtin_trap();
}

__device__ __forceinline__ void sg_mid_block_r1(
    const SgLinJob& jg,
    const SgLinJob& ju,
    const SgLinJob& jd,
    int blk
) {
    const int lane = threadIdx.x & 31;
    const int c0 = blk * 128 + lane * 4;
    constexpr float kNorm = 0.088388347648f;

    const float4 gp = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(jg.partial) + c0);
    const float4 up = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ju.partial) + c0);
    float gv[4] = {gp.x, gp.y, gp.z, gp.w};
    float uv[4] = {up.x, up.y, up.z, up.w};
    wht128_wave32(gv);
    wht128_wave32(uv);

    const uint2 gsv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(jg.svh) + c0);
    const uint2 usv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ju.svh) + c0);
    const uint2 dsv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(jd.suh) + c0);

    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

    float m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gval = gv[i] * kNorm * gs[i];
        const float uval = uv[i] * kNorm * us[i];
        const float act = (gval / (1.0f + expf(-gval))) * uval;
        m[i] = f16_round_f32(f16_round_f32(act) * ds[i]);
    }
    wht128_wave32(m);

    __half2 h01 = __halves2half2(__float2half_rn(m[0] * kNorm), __float2half_rn(m[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(m[2] * kNorm), __float2half_rn(m[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(jd.xh) + c0) = out_u2;
}

extern "C" __global__ __launch_bounds__(32)
void moe_sg_prep_r1_f32(
    SgLinJob* __restrict__ gu,
    SgLinJob* __restrict__ dn,
    const int* __restrict__ expert_ids,
    const SgExpertBases* __restrict__ b
) {
    const int u = threadIdx.x;
    if (u >= b->top_k) return;
    const uint64_t ex = static_cast<uint64_t>(expert_ids[u]);
    gu[2 * u].tiles = b->g_tr + ex * b->g_tr_stride;
    gu[2 * u].suh = b->g_suh + ex * b->g_suh_stride;
    gu[2 * u].svh = b->g_svh + ex * b->g_svh_stride;
    gu[2 * u + 1].tiles = b->u_tr + ex * b->u_tr_stride;
    gu[2 * u + 1].suh = b->u_suh + ex * b->u_suh_stride;
    gu[2 * u + 1].svh = b->u_svh + ex * b->u_svh_stride;
    dn[u].tiles = b->d_tr + ex * b->d_tr_stride;
    dn[u].suh = b->d_suh + ex * b->d_suh_stride;
    dn[u].svh = b->d_svh + ex * b->d_svh_stride;
}

// Fuses routed + shared WHT-128 input quantization AND SgLinJob pointer patching in one launch.
// Grid: (hidden / 128, top_k + 1, 2), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32)
void moe_sg_xh_and_prep_r1_f16(
    const float* __restrict__ x,
    const int* __restrict__ expert_ids,
    SgLinJob* __restrict__ gu,
    SgLinJob* __restrict__ dn,
    const SgExpertBases* __restrict__ b,
    __half* __restrict__ moe_xh,
    __half* __restrict__ moe_up_xh,
    const uint16_t* __restrict__ sh_g_suh,
    const uint16_t* __restrict__ sh_u_suh,
    __half* __restrict__ sh_g_xh,
    __half* __restrict__ sh_u_xh,
    int hidden
) {
    const int lane = threadIdx.x & 31;
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && lane < b->top_k) {
        const uint64_t ex = static_cast<uint64_t>(expert_ids[lane]);
        gu[2 * lane].tiles = b->g_tr + ex * b->g_tr_stride;
        gu[2 * lane].suh = b->g_suh + ex * b->g_suh_stride;
        gu[2 * lane].svh = b->g_svh + ex * b->g_svh_stride;
        gu[2 * lane + 1].tiles = b->u_tr + ex * b->u_tr_stride;
        gu[2 * lane + 1].suh = b->u_suh + ex * b->u_suh_stride;
        gu[2 * lane + 1].svh = b->u_svh + ex * b->u_svh_stride;
        dn[lane].tiles = b->d_tr + ex * b->d_tr_stride;
        dn[lane].suh = b->d_suh + ex * b->d_suh_stride;
        dn[lane].svh = b->d_svh + ex * b->d_svh_stride;
    }

    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int is_up = blockIdx.z;
    const int off = blk * 128 + lane * 4;
    if (off >= hidden) return;

    const float4 xv = *reinterpret_cast<const float4*>(x + off);
    const uint16_t* suh_p = nullptr;
    __half* dst_p = nullptr;
    if (slot < b->top_k) {
        const uint64_t ex = static_cast<uint64_t>(expert_ids[slot]);
        suh_p = is_up
            ? reinterpret_cast<const uint16_t*>(b->u_suh + ex * b->u_suh_stride)
            : reinterpret_cast<const uint16_t*>(b->g_suh + ex * b->g_suh_stride);
        dst_p = (is_up ? moe_up_xh : moe_xh) + static_cast<size_t>(slot) * hidden;
    } else {
        suh_p = is_up ? sh_u_suh : sh_g_suh;
        dst_p = is_up ? sh_u_xh : sh_g_xh;
    }

    const uint2 sv = *reinterpret_cast<const uint2*>(suh_p + off);
    float v[4] = {
        f16_round_f32(f16_round_f32(xv.x) * f16_bits_to_f32(sv.x & 0xFFFFu)),
        f16_round_f32(f16_round_f32(xv.y) * f16_bits_to_f32(sv.x >> 16)),
        f16_round_f32(f16_round_f32(xv.z) * f16_bits_to_f32(sv.y & 0xFFFFu)),
        f16_round_f32(f16_round_f32(xv.w) * f16_bits_to_f32(sv.y >> 16)),
    };
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(dst_p + off) = out_u2;
}

constexpr int kSgJobWords = 16;

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_r1_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    int n_routed,
    int n_shared
) {
    __shared__ uint32_t xl[8][2 * 32 + 32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    uint32_t* xw = xl[wave];

    const int nj = n_routed + n_shared;
    const int inter = __builtin_amdgcn_readfirstlane(dn[0].in_dim);
    const int hidden = __builtin_amdgcn_readfirstlane(dn[0].out_dim);
    const int n_mid = inter >> 7;
    const int gu_units = 2 * (inter >> 4);
    const int dn_units = hidden >> 4;
    const uint32_t n_gu = static_cast<uint32_t>(nj) * static_cast<uint32_t>(gu_units);
    const uint32_t total = n_gu + static_cast<uint32_t>(nj) * static_cast<uint32_t>(dn_units);

    auto claim = [&]() -> uint32_t {
        uint32_t v = 0;
        if (lane == 0) v = atomicAdd(ctl, 1u);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(v), 0)));
    };

    uint32_t* pjc = nullptr;
    int pu = 0;
    int pblk = 0;
    uint32_t pold = 0;
    auto pmid = [&](uint32_t old) {
        if (old == 15u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sg_mid_block_r1(gu[2 * pu], gu[2 * pu + 1], dn[pu], pblk);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (lane == 0) {
                __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * pu + 15, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };
    auto pflush = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        uint32_t old = 0;
        if (lane == 0) {
            old = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(old), 0)));
        pmid(old);
        pjc = nullptr;
    };

    uint32_t c = claim();
    while (c < total) {
        const bool is_gu = c < n_gu;
        const uint32_t cc = is_gu ? c : (c - n_gu);
        const int unit_span = is_gu ? gu_units : dn_units;
        const int li = static_cast<int>(cc / static_cast<uint32_t>(unit_span));
        const int k = static_cast<int>(cc - static_cast<uint32_t>(li * unit_span));
        // Gate/up: shared first (starts slow K6 earliest). Down: routed first, shared last.
        const int u = is_gu
            ? (li < n_shared ? (n_routed + li) : (li - n_shared))
            : li;
        const int blk = k >> 4;
        const int is_up = (k >> 3) & 1;
        const SgLinJob& j = is_gu ? gu[2 * u + is_up] : dn[u];
        const int cb = is_gu ? (8 * blk + (k & 7)) : k;
        uint32_t* jc = ctl + 2 + kSgJobWords * u;

        if (!is_gu) {
            if (pjc != nullptr) pflush();
            if (lane == 0) {
                while (__hip_atomic_load(jc + 15, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_mid)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }

        const int k2 = __builtin_amdgcn_readfirstlane(j.k2);
        sg_unit_dispatch<1, 5, 1>(k2, j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);

        if (is_gu) {
            if (pjc != nullptr) {
                pmid(pold);
            }
            pjc = jc + blk;
            pu = u;
            pblk = blk;
        }
        c = claim();
    }
    if (pjc != nullptr) pflush();

    uint32_t last = 0;
    if (lane == 0) {
        last = (atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1) ? 1u : 0u;
    }
    if (__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(last), 0)) != 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int n_words = 2 + kSgJobWords * nj;
        for (int i = lane; i < n_words; i += 32) {
            ctl[i] = 0u;
        }
    }
}

// Persistent MoE Stream-Grid r2: fuses sg_unit_k6<1, 2> + per-block down_combine + hc_write
// directly inside each finishing `blk` wave, eliminating 48 separate combine launches & L2 drains.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_r2_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shared_weight,
    float* __restrict__ h_out,
    const float* __restrict__ hc_inj,
    int hc_streams,
    int n_routed,
    int n_shared
) {
    __shared__ uint32_t xl[8][2 * 32 + 32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    uint32_t* xw = xl[wave];

    const int nj = n_routed + n_shared;
    const int inter = __builtin_amdgcn_readfirstlane(dn[0].in_dim);
    const int hidden = __builtin_amdgcn_readfirstlane(dn[0].out_dim);
    const int n_mid = inter >> 7;
    const int gu_units = 2 * (inter >> 4);
    const int dn_units = hidden >> 4;
    const int n_dn_blks = hidden >> 7;
    const uint32_t n_gu = static_cast<uint32_t>(nj) * static_cast<uint32_t>(gu_units);
    const uint32_t total = n_gu + static_cast<uint32_t>(nj) * static_cast<uint32_t>(dn_units);

    auto claim = [&]() -> uint32_t {
        uint32_t v = 0;
        if (lane == 0) v = atomicAdd(ctl, 1u);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(v), 0)));
    };

    uint32_t* pjc = nullptr;
    int pu = 0;
    int pblk = 0;
    uint32_t pold = 0;
    auto pmid = [&](uint32_t old) {
        if (old == 15u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sg_mid_block_r1(gu[2 * pu], gu[2 * pu + 1], dn[pu], pblk);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (lane == 0) {
                __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * pu + 15, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };
    auto pflush = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        uint32_t old = 0;
        if (lane == 0) {
            old = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(old), 0)));
        pmid(old);
        pjc = nullptr;
    };

    uint32_t c = claim();
    while (c < total) {
        const bool is_gu = c < n_gu;
        const uint32_t cc = is_gu ? c : (c - n_gu);
        const int unit_span = is_gu ? gu_units : dn_units;
        const int li = static_cast<int>(cc / static_cast<uint32_t>(unit_span));
        const int k = static_cast<int>(cc - static_cast<uint32_t>(li * unit_span));
        const int u = is_gu
            ? (li < n_shared ? (n_routed + li) : (li - n_shared))
            : li;
        const int blk = is_gu ? (k >> 4) : (k >> 3);
        const int is_up = (k >> 3) & 1;
        const SgLinJob& j = is_gu ? gu[2 * u + is_up] : dn[u];
        const int cb = is_gu ? (8 * blk + (k & 7)) : k;
        uint32_t* jc = ctl + 2 + kSgJobWords * u;

        if (!is_gu) {
            if (pjc != nullptr) pflush();
            if (lane == 0) {
                while (__hip_atomic_load(jc + 15, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_mid)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }

        const int k2 = __builtin_amdgcn_readfirstlane(j.k2);
        sg_unit_dispatch<1, 5, 2>(k2, j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);

        if (is_gu) {
            if (pjc != nullptr) {
                pmid(pold);
            }
            pjc = jc + blk;
            pu = u;
            pblk = blk;
        } else {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            uint32_t dn_old = 0;
            if (lane == 0) {
                dn_old = __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * nj + blk, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            }
            dn_old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(dn_old), 0)));
            if (dn_old == static_cast<uint32_t>(8 * nj - 1)) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                const int off = blk * 128 + lane * 4;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (int e = 0; e < n_routed; ++e) {
                    const float wt = expert_weights[e];
                    const float4 pv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dn[e].partial) + off);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    const uint2 sv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(dn[e].svh) + off);
                    acc0 += wt * (v[0] * 0.088388347648f * f16_bits_to_f32(sv.x & 0xFFFFu));
                    acc1 += wt * (v[1] * 0.088388347648f * f16_bits_to_f32(sv.x >> 16));
                    acc2 += wt * (v[2] * 0.088388347648f * f16_bits_to_f32(sv.y & 0xFFFFu));
                    acc3 += wt * (v[3] * 0.088388347648f * f16_bits_to_f32(sv.y >> 16));
                }
                if (n_shared > 0) {
                    const float sw = shared_weight[0];
                    const float4 pv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(dn[n_routed].partial) + off);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    const uint16_t* sh_svh = reinterpret_cast<const uint16_t*>(dn[n_routed].svh);
                    const uint2 sv = sh_svh ? *reinterpret_cast<const uint2*>(sh_svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
                    acc0 += sw * (v[0] * 0.088388347648f * f16_bits_to_f32(sv.x & 0xFFFFu));
                    acc1 += sw * (v[1] * 0.088388347648f * f16_bits_to_f32(sv.x >> 16));
                    acc2 += sw * (v[2] * 0.088388347648f * f16_bits_to_f32(sv.y & 0xFFFFu));
                    acc3 += sw * (v[3] * 0.088388347648f * f16_bits_to_f32(sv.y >> 16));
                }
                for (int s = 0; s < hc_streams; ++s) {
                    const float inj = hc_inj[s];
                    float* dst = h_out + static_cast<size_t>(s) * hidden + off;
                    float4 cur = *reinterpret_cast<const float4*>(dst);
                    cur.x = __builtin_fmaf(inj, acc0, cur.x);
                    cur.y = __builtin_fmaf(inj, acc1, cur.y);
                    cur.z = __builtin_fmaf(inj, acc2, cur.z);
                    cur.w = __builtin_fmaf(inj, acc3, cur.w);
                    *reinterpret_cast<float4*>(dst) = cur;
                }
            }
        }
        c = claim();
    }
    if (pjc != nullptr) pflush();

    uint32_t last = 0;
    if (lane == 0) {
        last = (atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1) ? 1u : 0u;
    }
    if (__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(last), 0)) != 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int n_words = 2 + kSgJobWords * nj + n_dn_blks;
        for (int i = lane; i < n_words; i += 32) {
            ctl[i] = 0u;
        }
    }
}

// Lower-VGPR variant of moe_sg_decode_r1_f32 (DS=2 for K4 + DS=1 for K6) targeting higher wave occupancy on gfx1151.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_r3_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    int n_routed,
    int n_shared
) {
    __shared__ uint32_t xl[8][2 * 32 + 32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    uint32_t* xw = xl[wave];

    const int nj = n_routed + n_shared;
    const int inter = __builtin_amdgcn_readfirstlane(dn[0].in_dim);
    const int hidden = __builtin_amdgcn_readfirstlane(dn[0].out_dim);
    const int n_mid = inter >> 7;
    const int gu_units = 2 * (inter >> 4);
    const int dn_units = hidden >> 4;
    const uint32_t n_gu = static_cast<uint32_t>(nj) * static_cast<uint32_t>(gu_units);
    const uint32_t total = n_gu + static_cast<uint32_t>(nj) * static_cast<uint32_t>(dn_units);

    auto claim = [&]() -> uint32_t {
        uint32_t v = 0;
        if (lane == 0) v = atomicAdd(ctl, 1u);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(v), 0)));
    };

    uint32_t* pjc = nullptr;
    int pu = 0;
    int pblk = 0;
    uint32_t pold = 0;
    auto pmid = [&](uint32_t old) {
        if (old == 15u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sg_mid_block_r1(gu[2 * pu], gu[2 * pu + 1], dn[pu], pblk);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (lane == 0) {
                __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * pu + 15, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };
    auto pflush = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        uint32_t old = 0;
        if (lane == 0) {
            old = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(old), 0)));
        pmid(old);
        pjc = nullptr;
    };

    uint32_t c = claim();
    while (c < total) {
        const bool is_gu = c < n_gu;
        const uint32_t cc = is_gu ? c : (c - n_gu);
        const int unit_span = is_gu ? gu_units : dn_units;
        const int li = static_cast<int>(cc / static_cast<uint32_t>(unit_span));
        const int k = static_cast<int>(cc - static_cast<uint32_t>(li * unit_span));
        const int u = is_gu
            ? (li < n_shared ? (n_routed + li) : (li - n_shared))
            : li;
        const int blk = k >> 4;
        const int is_up = (k >> 3) & 1;
        const SgLinJob& j = is_gu ? gu[2 * u + is_up] : dn[u];
        const int cb = is_gu ? (8 * blk + (k & 7)) : k;
        uint32_t* jc = ctl + 2 + kSgJobWords * u;

        if (!is_gu) {
            if (pjc != nullptr) pflush();
            if (lane == 0) {
                while (__hip_atomic_load(jc + 15, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_mid)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }

        const int k2 = __builtin_amdgcn_readfirstlane(j.k2);
        sg_unit_dispatch<1, 2, 1>(k2, j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);

        if (is_gu) {
            if (pjc != nullptr) {
                pmid(pold);
            }
            pjc = jc + blk;
            pu = u;
            pblk = blk;
        }
        c = claim();
    }
    if (pjc != nullptr) pflush();

    uint32_t last = 0;
    if (lane == 0) {
        last = (atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1) ? 1u : 0u;
    }
    if (__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(last), 0)) != 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int n_words = 2 + kSgJobWords * nj;
        for (int i = lane; i < n_words; i += 32) {
            ctl[i] = 0u;
        }
    }
}

// Dynamic whole-expert skipping variant of `moe_sg_decode_r3_f32` reading `active_k` from device memory.
// Routed slots sit at `0..active_k-1`; shared slot remains fixed at `max_routed` inside `gu`/`dn`/`ctl`.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_r3_dyn_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ active_k_ptr,
    int max_routed,
    int n_shared
) {
    __shared__ uint32_t xl[8][2 * 32 + 32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    uint32_t* xw = xl[wave];

    const int n_routed = __builtin_amdgcn_readfirstlane(*active_k_ptr);
    const int nj = n_routed + n_shared;
    const int inter = __builtin_amdgcn_readfirstlane(dn[0].in_dim);
    const int hidden = __builtin_amdgcn_readfirstlane(dn[0].out_dim);
    const int n_mid = inter >> 7;
    const int gu_units = 2 * (inter >> 4);
    const int dn_units = hidden >> 4;
    const uint32_t n_gu = static_cast<uint32_t>(nj) * static_cast<uint32_t>(gu_units);
    const uint32_t total = n_gu + static_cast<uint32_t>(nj) * static_cast<uint32_t>(dn_units);

    auto claim = [&]() -> uint32_t {
        uint32_t v = 0;
        if (lane == 0) v = atomicAdd(ctl, 1u);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(v), 0)));
    };

    uint32_t* pjc = nullptr;
    int pu = 0;
    int pblk = 0;
    uint32_t pold = 0;
    auto pmid = [&](uint32_t old) {
        if (old == 15u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sg_mid_block_r1(gu[2 * pu], gu[2 * pu + 1], dn[pu], pblk);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (lane == 0) {
                __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * pu + 15, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };
    auto pflush = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        uint32_t old = 0;
        if (lane == 0) {
            old = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(old), 0)));
        pmid(old);
        pjc = nullptr;
    };

    uint32_t c = claim();
    while (c < total) {
        const bool is_gu = c < n_gu;
        const uint32_t cc = is_gu ? c : (c - n_gu);
        const int unit_span = is_gu ? gu_units : dn_units;
        const int li = __builtin_amdgcn_readfirstlane(static_cast<int>(cc / static_cast<uint32_t>(unit_span)));
        const int k = __builtin_amdgcn_readfirstlane(static_cast<int>(cc - static_cast<uint32_t>(li * unit_span)));
        const int u = __builtin_amdgcn_readfirstlane(
            is_gu
                ? (li < n_shared ? (max_routed + li) : (li - n_shared))
                : (li < n_routed ? li : (max_routed + (li - n_routed)))
        );
        const int blk = __builtin_amdgcn_readfirstlane(k >> 4);
        const int is_up = __builtin_amdgcn_readfirstlane((k >> 3) & 1);
        const SgLinJob& j = is_gu ? gu[2 * u + is_up] : dn[u];
        const int cb = __builtin_amdgcn_readfirstlane(is_gu ? (8 * blk + (k & 7)) : k);
        uint32_t* jc = ctl + 2 + kSgJobWords * u;

        if (!is_gu) {
            if (pjc != nullptr) pflush();
            if (lane == 0) {
                while (__hip_atomic_load(jc + 15, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_mid)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }

        const int k2 = __builtin_amdgcn_readfirstlane(j.k2);
        sg_unit_dispatch<1, 2, 1>(k2, j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);

        if (is_gu) {
            if (pjc != nullptr) {
                pmid(pold);
            }
            pjc = jc + blk;
            pu = u;
            pblk = blk;
        }
        c = claim();
    }
    if (pjc != nullptr) pflush();

    uint32_t last = 0;
    if (lane == 0) {
        last = (atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1) ? 1u : 0u;
    }
    if (__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(last), 0)) != 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int n_words = 2 + kSgJobWords * (max_routed + n_shared);
        for (int i = lane; i < n_words; i += 32) {
            ctl[i] = 0u;
        }
    }
}

extern "C" __global__ __launch_bounds__(384)
void moe_down_combine_hc_write_dyn_f32(
    const float* __restrict__ down_partials,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const uint16_t* __restrict__ down_svh_all,
    const float* __restrict__ shared_partials,
    const uint16_t* __restrict__ shared_svh,
    const float* __restrict__ shared_weight,
    float* __restrict__ H,
    const float* __restrict__ hc_inject,
    const int* __restrict__ active_k_ptr,
    int D,
    int S,
    int max_routed,
    int exp_split_k,
    int shared_split_k,
    size_t svh_stride_u16
) {
    const int base = blockIdx.x * 128;
    if (base >= D) return;
    const int off = base + (threadIdx.x & 31) * 4;
    const int active_k = *active_k_ptr;

    __shared__ float s_acc[12][128];
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr float kNorm = 0.088388347648f;

    if (w < active_k) {
        const int ex = expert_ids[w];
        const float wt = expert_weights[w];
        const size_t slot_off = static_cast<size_t>(w) * exp_split_k * D + off;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < exp_split_k; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(down_partials + slot_off + static_cast<size_t>(s) * D);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        wht128_wave32(v);
        const uint2 sv = *reinterpret_cast<const uint2*>(down_svh_all + static_cast<size_t>(ex) * svh_stride_u16 + off);
        s_acc[w][lane * 4 + 0] = wt * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu));
        s_acc[w][lane * 4 + 1] = wt * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16));
        s_acc[w][lane * 4 + 2] = wt * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu));
        s_acc[w][lane * 4 + 3] = wt * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16));
    } else if (w == max_routed) {
        const float sw = shared_weight[0];
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < shared_split_k; ++s) {
            const float4 pv = *reinterpret_cast<const float4*>(shared_partials + static_cast<size_t>(s) * D + off);
            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
        }
        wht128_wave32(v);
        const uint2 sv = shared_svh
            ? *reinterpret_cast<const uint2*>(shared_svh + off)
            : make_uint2(0x3C003C00u, 0x3C003C00u);
        s_acc[active_k][lane * 4 + 0] = sw * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu));
        s_acc[active_k][lane * 4 + 1] = sw * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16));
        s_acc[active_k][lane * 4 + 2] = sw * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu));
        s_acc[active_k][lane * 4 + 3] = sw * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16));
    }
    __syncthreads();

    if (w == 0) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int s = 0; s <= active_k; ++s) {
            acc0 += s_acc[s][lane * 4 + 0];
            acc1 += s_acc[s][lane * 4 + 1];
            acc2 += s_acc[s][lane * 4 + 2];
            acc3 += s_acc[s][lane * 4 + 3];
        }
        for (int s = 0; s < S; ++s) {
            const float inj = hc_inject[s];
            float* dst = H + static_cast<size_t>(s) * D + off;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, acc0, cur.x);
            cur.y = __builtin_fmaf(inj, acc1, cur.y);
            cur.z = __builtin_fmaf(inj, acc2, cur.z);
            cur.w = __builtin_fmaf(inj, acc3, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
        }
    }
}

// ======================= Phase 4: Batched M=1..16 Verify & MTP Kernels =======================

// Batched Hadamard-128 input prepare across `M` tokens and up to 4 matrices (`(suh, dst)` pairs).
// Grid: `(in_dim / 128, M, count)`, Block: `(32, 1, 1)`.
extern "C" __global__ __launch_bounds__(32)
void hadamard128_in_m_f16(
    const float* __restrict__ src,
    const float* __restrict__ z_gate_opt,
    const uint16_t* __restrict__ suh0, __half* __restrict__ dst0,
    const uint16_t* __restrict__ suh1, __half* __restrict__ dst1,
    const uint16_t* __restrict__ suh2, __half* __restrict__ dst2,
    const uint16_t* __restrict__ suh3, __half* __restrict__ dst3,
    int in_dim
) {
    const int blk = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int slot = static_cast<int>(blockIdx.z);
    const int lane = threadIdx.x & 31;
    const int c0 = blk * 128 + lane * 4;
    if (c0 >= in_dim) return;

    const uint16_t* suh = (slot == 0) ? suh0 : (slot == 1) ? suh1 : (slot == 2) ? suh2 : suh3;
    __half* dst = (slot == 0) ? dst0 : (slot == 1) ? dst1 : (slot == 2) ? dst2 : dst3;
    if (!dst) return;

    const size_t x_off = static_cast<size_t>(m) * in_dim + c0;
    float4 xv = *reinterpret_cast<const float4*>(src + x_off);
    if (z_gate_opt) {
        const float4 zv = *reinterpret_cast<const float4*>(z_gate_opt + x_off);
        xv.x /= (1.0f + expf(-zv.x));
        xv.y /= (1.0f + expf(-zv.y));
        xv.z /= (1.0f + expf(-zv.z));
        xv.w /= (1.0f + expf(-zv.w));
    }
    float v[4] = {
        f16_round_f32(xv.x), f16_round_f32(xv.y),
        f16_round_f32(xv.z), f16_round_f32(xv.w)
    };
    if (suh) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh + c0);
        v[0] = f16_round_f32(v[0] * f16_bits_to_f32(sv.x & 0xFFFFu));
        v[1] = f16_round_f32(v[1] * f16_bits_to_f32(sv.x >> 16));
        v[2] = f16_round_f32(v[2] * f16_bits_to_f32(sv.y & 0xFFFFu));
        v[3] = f16_round_f32(v[3] * f16_bits_to_f32(sv.y >> 16));
    }
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(dst + x_off) = out_u2;
}

template <int K, int MT>
__device__ __forceinline__ void coop_compute_m_k(
    const Exl3LinJob& job,
    const Exl3GemvItem& item,
    uint32_t (&payload)[2][8 * 4 * 8 * 8],
    uint32_t (&s_x)[2][MT][32],
    int M,
    int m_base,
    float (&acc0)[MT],
    float (&acc1)[MT]
) {
    constexpr int K2 = K * 2;
    constexpr int T = 8 * K;
    constexpr int COL_VECS = 8 * K; // 4 * T / 4
    constexpr int CHUNK_BYTES = 8 * 4 * T * 4;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int cw = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int a_tiles = job.in_dim >> 4;
    const int b_tiles = job.out_dim >> 4;
    const int span = a_tiles / job.split_k;
    const int a0 = static_cast<int>(item.s) * span;
    const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;

    const uint32_t total_bytes = static_cast<uint32_t>(static_cast<size_t>(a_tiles) * b_tiles * T * 4);
    const __amdgpu_buffer_rsrc_t rsrc = make_exl3_rsrc(job.tiles, total_bytes);
    const int items_per_chunk = job.split_k * (b_tiles >> 3);
    const int idx = static_cast<int>(item.s) * (b_tiles >> 3) + static_cast<int>(item.b0 >> 3);
    const int nb_vecs = static_cast<int>(item.nb) * COL_VECS;
    const uint32_t col_base_u4 = static_cast<uint32_t>(item.b0 & 7u) * COL_VECS;
    const uint32_t chunk_base_b = static_cast<uint32_t>(idx) * static_cast<uint32_t>(CHUNK_BYTES);
    const uint32_t vo0 = (tid < nb_vecs)
        ? (chunk_base_b + (col_base_u4 + static_cast<uint32_t>(tid)) * 16u)
        : total_bytes;
    const uint32_t vo1 = ((K > 4) && (tid + 256 < nb_vecs))
        ? (chunk_base_b + (col_base_u4 + static_cast<uint32_t>(tid + 256)) * 16u)
        : total_bytes;

    auto ld_w = [&](int s_idx, uint32_t& r0_out, uint4& w0, uint4& w1) {
        const uint32_t so = static_cast<uint32_t>(s_idx) * static_cast<uint32_t>(items_per_chunk) * static_cast<uint32_t>(CHUNK_BYTES);
#if defined(__AMDGCN__)
        const u32x4 raw0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo0, so, kNtBufPolicy);
        w0 = *reinterpret_cast<const uint4*>(&raw0);
        if constexpr (K > 4) {
            const u32x4 raw1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo1, so, kNtBufPolicy);
            w1 = *reinterpret_cast<const uint4*>(&raw1);
        }
#else
        w0 = make_uint4(0u, 0u, 0u, 0u);
        w1 = make_uint4(0u, 0u, 0u, 0u);
#endif
        (void)r0_out;
    };

    const uint32_t* __restrict__ xh_u32 = (job.z_gate != nullptr)
        ? reinterpret_cast<const uint32_t*>(job.z_gate)
        : reinterpret_cast<const uint32_t*>(job.part);
    const size_t x_stride_u32 = static_cast<size_t>(job.in_dim) >> 1;
    const int xm = cw;
    const int xc = lane;
    const bool x_ok = (xm < rem_m);
    const uint32_t* xm_base_ptr = xh_u32 + static_cast<size_t>(m_base + (x_ok ? xm : 0)) * x_stride_u32 + static_cast<size_t>(a0 << 3) + xc;

    const int e0 = (8 * lane + 1) * K;
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s - (dw << 5));
    const int pair_m1 = lane & 3;

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int count = span >> 2;
    if (count <= 0) return;

    {
        uint4 w0, w1;
        uint32_t dummy = 0u;
        ld_w(0, dummy, w0, w1);
        const uint32_t x0 = x_ok ? xm_base_ptr[0] : 0u;
        if constexpr (K != 4) {
            reinterpret_cast<uint4*>(payload[0])[tid] = w0;
            if constexpr (K > 4) {
                if (tid < (COL_VECS * 8 - 256)) {
                    reinterpret_cast<uint4*>(payload[0])[tid + 256] = w1;
                }
            }
        }
        if (x_ok) s_x[0][xm][xc] = x0;
        __syncthreads();

        for (int seq = 0; seq < count; ++seq) {
            const int buf = seq & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (seq + 1) < count;
            uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t nx = 0u;
            if (has_nxt) {
                uint32_t dummy2 = 0u;
                ld_w(seq + 1, dummy2, nw0, nw1);
                if (x_ok) nx = xm_base_ptr[static_cast<size_t>((seq + 1) * 4) << 3];
                __builtin_amdgcn_sched_barrier(0);
            }

            if (cw < static_cast<int>(item.nb)) {
                if constexpr (K == 4) {
                    constexpr unsigned kDpp8Prev = 7u | (0u << 3) | (1u << 6) | (2u << 9) | (3u << 12) | (4u << 15) | (5u << 18) | (6u << 21);
                    const int e = lane >> 3;
                    uint32_t v[4] = {w0.x, w0.y, w0.z, w0.w};
                    uint32_t p[4] = {
                        static_cast<uint32_t>(__builtin_amdgcn_mov_dpp8(static_cast<int>(w0.w), kDpp8Prev)),
                        w0.x,
                        w0.y,
                        w0.z
                    };
                    sg_transpose(v, lane);
                    sg_transpose(p, lane);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        __half2 P[4];
                        decode_lane_h2<8, 0>(p[q], v[q], 0u, 12u, P);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < rem_m) {
                                const uint32_t rlo = s_x[buf][m][q * 8 + e];
                                const uint32_t rhi = s_x[buf][m][q * 8 + e + 4];
                                const __half2 x_lo = *reinterpret_cast<const __half2*>(&rlo);
                                const __half2 x_hi = *reinterpret_cast<const __half2*>(&rhi);
                                acc0[m] = exl3_dot2(P[0], x_lo, acc0[m]);
                                acc0[m] = exl3_dot2(P[1], x_hi, acc0[m]);
                                acc1[m] = exl3_dot2(P[2], x_lo, acc1[m]);
                                acc1[m] = exl3_dot2(P[3], x_hi, acc1[m]);
                            }
                        }
                    }
                } else {
                    const uint32_t* col_tiles = payload[buf] + cw * 4 * T;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t* tile = col_tiles + q * T;
                        const uint32_t t0 = tile[d0];
                        const uint32_t t1 = tile[d1];
                        const uint32_t t2 = (K > 4) ? tile[d2] : 0u;
                        __half2 P[4];
                        decode_lane_h2<K2, 0>(t0, t1, t2, sh, P);
#pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            if (m < rem_m) {
                                const uint32_t rlo = s_x[buf][m][q * 8 + pair_m1];
                                const uint32_t rhi = s_x[buf][m][q * 8 + pair_m1 + 4];
                                const __half2 x_lo = *reinterpret_cast<const __half2*>(&rlo);
                                const __half2 x_hi = *reinterpret_cast<const __half2*>(&rhi);
                                acc0[m] = exl3_dot2(P[0], x_lo, acc0[m]);
                                acc0[m] = exl3_dot2(P[1], x_hi, acc0[m]);
                                acc1[m] = exl3_dot2(P[2], x_lo, acc1[m]);
                                acc1[m] = exl3_dot2(P[3], x_hi, acc1[m]);
                            }
                        }
                    }
                }
            }

            if (has_nxt) {
                if constexpr (K == 4) {
                    w0 = nw0;
                } else {
                    reinterpret_cast<uint4*>(payload[nxt])[tid] = nw0;
                    if constexpr (K > 4) {
                        if (tid < (COL_VECS * 8 - 256)) {
                            reinterpret_cast<uint4*>(payload[nxt])[tid + 256] = nw1;
                        }
                    }
                }
                if (x_ok) s_x[nxt][xm][xc] = nx;
                __syncthreads();
            }
        }
        if constexpr (K == 4) {
            const int src_lane = ((lane & 3) << 3) | (lane >> 2);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < rem_m) {
                    acc0[m] = __shfl(acc0[m], src_lane, 32);
                    acc1[m] = __shfl(acc1[m], src_lane, 32);
                }
            }
        }
    }
}

template <int MT>
__device__ __forceinline__ void exl3_ring_flow_m_impl(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    __shared__ uint32_t payload[2][8 * 4 * 8 * 8];
    __shared__ uint32_t s_x[2][MT][32];
    __shared__ float y_stage[MT][128];
    __shared__ uint32_t s_last;

    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        s_last = 0u;
    }
    __syncthreads();

    const int n_passes = (M + MT - 1) / MT;
    const int cw = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    constexpr float kNorm = 0.088388347648f;

    for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
        const Exl3GemvItem item = stream_const(&items[it]);
        const Exl3LinJob job = stream_const(&jobs[item.job]);
        publish_weights(job.tiles);
        const int K = __builtin_amdgcn_readfirstlane(job.k2 >> 1);

        for (int p = 0, m_base = 0; p < n_passes; ++p, m_base += MT) {
            if (p > 0) __syncthreads();
            float acc0[MT], acc1[MT];
            if (K == 2) coop_compute_m_k<2, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);
            else if (K == 3) coop_compute_m_k<3, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);
            else if (K == 4) coop_compute_m_k<4, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);
            else if (K == 5) coop_compute_m_k<5, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);
            else if (K == 6) coop_compute_m_k<6, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);
            else if (K == 7) coop_compute_m_k<7, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);
            else coop_compute_m_k<8, MT>(job, item, payload, s_x, M, m_base, acc0, acc1);

            const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;
            if (job.split_k == 1) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rem_m) {
                        float a0 = acc0[m];
                        float a1 = acc1[m];
                        a0 += __shfl_xor(a0, 1, 32);
                        a0 += __shfl_xor(a0, 2, 32);
                        a1 += __shfl_xor(a1, 1, 32);
                        a1 += __shfl_xor(a1, 2, 32);
                        if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                            const int c0 = lane >> 2;
                            y_stage[m][cw * 16 + c0] = a0;
                            y_stage[m][cw * 16 + 8 + c0] = a1;
                        }
                    }
                }
                __syncthreads();
                if (cw < rem_m) {
                    const int m_abs = m_base + cw;
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {
                            y_stage[cw][lane * 4 + 0],
                            y_stage[cw][lane * 4 + 1],
                            y_stage[cw][lane * 4 + 2],
                            y_stage[cw][lane * 4 + 3]
                        };
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        if (job.hc_h != nullptr) {
                            float* h_tok = job.hc_h + static_cast<size_t>(m_abs) * job.hc_streams * job.out_dim;
                            const float* inj_tok = job.hc_inj + static_cast<size_t>(m_abs) * job.hc_streams;
                            for (int s = 0; s < job.hc_streams; ++s) {
                                const float inj = inj_tok[s];
                                float* dst = h_tok + static_cast<size_t>(s) * job.out_dim + out_off;
                                float4 cur = *reinterpret_cast<const float4*>(dst);
                                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                                *reinterpret_cast<float4*>(dst) = cur;
                            }
                        } else {
                            *reinterpret_cast<float4*>(job.y + static_cast<size_t>(m_abs) * job.out_dim + out_off) = yv;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int m_abs = m_base + m;
                    if (m < rem_m) {
                        float a0 = acc0[m];
                        float a1 = acc1[m];
                        a0 += __shfl_xor(a0, 1, 32);
                        a0 += __shfl_xor(a0, 2, 32);
                        a1 += __shfl_xor(a1, 1, 32);
                        a1 += __shfl_xor(a1, 2, 32);
                        const int c0 = lane >> 2;
                        const size_t part_m_base = static_cast<size_t>(m_abs) * job.split_k * job.out_dim;
                        if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                            const size_t p_off = part_m_base + static_cast<size_t>(item.s) * job.out_dim + (item.b0 + cw) * 16 + c0;
                            job.part[p_off] = a0;
                            job.part[p_off + 8] = a1;
                        }
                    }
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __syncthreads();
                if (cw == 0 && lane == 0) {
                    const int n_blk8 = job.out_dim >> 7;
                    const int done_idx = m_base * n_blk8 + static_cast<int>(item.b0 >> 3);
                    const uint32_t prev = __hip_atomic_fetch_add(&job.done[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    const bool last = (prev == static_cast<uint32_t>(job.split_k - 1));
                    if (last) __hip_atomic_store(&job.done[done_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    s_last = last ? 1u : 0u;
                }
                __syncthreads();
                if (s_last != 0u && cw < rem_m) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    const int m_abs = m_base + cw;
                    const size_t part_m_base = static_cast<size_t>(m_abs) * job.split_k * job.out_dim;
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int sp = 0; sp < job.split_k; ++sp) {
                            const float4 pv = *reinterpret_cast<const float4*>(job.part + part_m_base + static_cast<size_t>(sp) * job.out_dim + out_off);
                            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
                        }
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        if (job.hc_h != nullptr) {
                            float* h_tok = job.hc_h + static_cast<size_t>(m_abs) * job.hc_streams * job.out_dim;
                            const float* inj_tok = job.hc_inj + static_cast<size_t>(m_abs) * job.hc_streams;
                            for (int s = 0; s < job.hc_streams; ++s) {
                                const float inj = inj_tok[s];
                                float* dst = h_tok + static_cast<size_t>(s) * job.out_dim + out_off;
                                float4 cur = *reinterpret_cast<const float4*>(dst);
                                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                                *reinterpret_cast<float4*>(dst) = cur;
                            }
                        } else {
                            *reinterpret_cast<float4*>(job.y + static_cast<size_t>(m_abs) * job.out_dim + out_off) = yv;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_ring_coop_m4_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_ring_flow_m_impl<4>(jobs, items, n_items, M);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_ring_coop_m6_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_ring_flow_m_impl<6>(jobs, items, n_items, M);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_ring_coop_m8_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_ring_flow_m_impl<8>(jobs, items, n_items, M);
}

template <int K, int MT>
__device__ __forceinline__ void sg_dense_m_k(
    const Exl3LinJob& job,
    const Exl3GemvItem& item,
    uint32_t (&w_lds)[8][192],
    uint32_t (&x_lds)[8][MT][32],
    int M,
    int m_base,
    float (&acc0)[MT],
    float (&acc1)[MT]
) {
    constexpr int K2 = K * 2;
    constexpr int T = 8 * K;
    constexpr int COL_VECS = 8 * K;
    constexpr int CHUNK_BYTES = 8 * 4 * T * 4;
    constexpr int NX = (MT + 3) / 4;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int cw = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int a_tiles = job.in_dim >> 4;
    const int b_tiles = job.out_dim >> 4;
    const int span = a_tiles / job.split_k;
    const int a0 = static_cast<int>(item.s) * span;
    const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;
    const int count = span >> 2;

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }
    if (count <= 0) return;

    const uint32_t total_bytes = static_cast<uint32_t>(static_cast<size_t>(a_tiles) * b_tiles * T * 4);
    const __amdgpu_buffer_rsrc_t rsrc = make_exl3_rsrc(job.tiles, total_bytes);
    const int items_per_chunk = job.split_k * (b_tiles >> 3);
    const int idx = static_cast<int>(item.s) * (b_tiles >> 3) + static_cast<int>(item.b0 >> 3);
    const uint32_t col_base_u4 = static_cast<uint32_t>(item.b0 & 7u) * COL_VECS;
    const uint32_t chunk_base_b = static_cast<uint32_t>(idx) * static_cast<uint32_t>(CHUNK_BYTES);
    const bool cw_ok = (cw < static_cast<int>(item.nb));
    const uint32_t cw_base_b = chunk_base_b + (col_base_u4 + static_cast<uint32_t>(cw) * COL_VECS) * 16u;
    const uint32_t vo0 = (cw_ok && lane < COL_VECS)
        ? (cw_base_b + static_cast<uint32_t>(lane) * 16u)
        : total_bytes;
    const uint32_t vo1 = (cw_ok && (K > 4) && (lane + 32 < COL_VECS))
        ? (cw_base_b + static_cast<uint32_t>(lane + 32) * 16u)
        : total_bytes;

    auto ld_w = [&](int s_idx, uint4& w0, uint4& w1) {
        const uint32_t so = static_cast<uint32_t>(s_idx) * static_cast<uint32_t>(items_per_chunk) * static_cast<uint32_t>(CHUNK_BYTES);
#if defined(__AMDGCN__)
        const u32x4 raw0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo0, so, kNtBufPolicy);
        w0 = *reinterpret_cast<const uint4*>(&raw0);
        if constexpr (K > 4) {
            const u32x4 raw1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo1, so, kNtBufPolicy);
            w1 = *reinterpret_cast<const uint4*>(&raw1);
        }
#else
        w0 = make_uint4(0u, 0u, 0u, 0u);
        w1 = make_uint4(0u, 0u, 0u, 0u);
#endif
    };

    const uint32_t* __restrict__ xh_u32 = (job.z_gate != nullptr)
        ? reinterpret_cast<const uint32_t*>(job.z_gate)
        : reinterpret_cast<const uint32_t*>(job.part);
    const size_t x_stride_u32 = static_cast<size_t>(job.in_dim) >> 1;
    const uint32_t x_total_bytes = static_cast<uint32_t>(static_cast<size_t>(M) * x_stride_u32 * 4u);
    const __amdgpu_buffer_rsrc_t x_rsrc = make_exl3_rsrc(xh_u32, x_total_bytes);
    const int u4_col = lane & 7;
    uint32_t x_vo[NX];
#pragma unroll
    for (int i = 0; i < NX; ++i) {
        const int row_local = 4 * i + (lane >> 3);
        x_vo[i] = (row_local < rem_m)
            ? static_cast<uint32_t>(
                (static_cast<size_t>(m_base + row_local) * x_stride_u32
                    + static_cast<size_t>(a0 << 3)
                    + static_cast<size_t>(u4_col) * 4u) * 4u)
            : x_total_bytes;
    }

    auto ld_x = [&](int s_idx, uint4 (&xd)[NX]) {
        const uint32_t x_so = static_cast<uint32_t>(s_idx) * 128u;
#pragma unroll
        for (int i = 0; i < NX; ++i) {
#if defined(__AMDGCN__)
            const u32x4 rx = __builtin_amdgcn_raw_buffer_load_b128(x_rsrc, x_vo[i], x_so, 0);
            xd[i] = *reinterpret_cast<const uint4*>(&rx);
#else
            xd[i] = make_uint4(0u, 0u, 0u, 0u);
#endif
        }
    };

    const int e0 = (8 * lane + 1) * K;
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s - (dw << 5));
    const int pair_m1 = lane & 3;

    uint4 w0_a = make_uint4(0u, 0u, 0u, 0u), w1_a = make_uint4(0u, 0u, 0u, 0u);
    uint4 w0_b = make_uint4(0u, 0u, 0u, 0u), w1_b = make_uint4(0u, 0u, 0u, 0u);
    uint4 x_a[NX], x_b[NX];
    ld_w(0, w0_a, w1_a);
    ld_x(0, x_a);
    if (count > 1) {
        ld_w(1, w0_b, w1_b);
        ld_x(1, x_b);
    }

    auto do_step = [&](int seq, uint4& cur_w0, uint4& cur_w1, uint4 (&cur_x)[NX]) {
        if (lane < COL_VECS) {
            reinterpret_cast<uint4*>(w_lds[cw])[lane] = cur_w0;
        }
        if constexpr (K > 4) {
            if (lane + 32 < COL_VECS) {
                reinterpret_cast<uint4*>(w_lds[cw])[lane + 32] = cur_w1;
            }
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int row_local = 4 * i + (lane >> 3);
            if (row_local < MT) {
                reinterpret_cast<uint4*>(x_lds[cw][row_local])[u4_col] = cur_x[i];
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");

        if (seq + 2 < count) {
            ld_w(seq + 2, cur_w0, cur_w1);
            ld_x(seq + 2, cur_x);
            __builtin_amdgcn_sched_barrier(0);
        }

        if (cw_ok) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t* tile = w_lds[cw] + q * T;
                const uint32_t w0 = tile[d0];
                const uint32_t w1 = tile[d1];
                const uint32_t w2 = (K > 4) ? tile[d2] : 0u;
                __half2 P[4];
                decode_lane_h2<K2, 0>(w0, w1, w2, sh, P);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rem_m) {
                        const uint32_t rlo = x_lds[cw][m][q * 8 + pair_m1];
                        const uint32_t rhi = x_lds[cw][m][q * 8 + pair_m1 + 4];
                        const __half2 x_lo = *reinterpret_cast<const __half2*>(&rlo);
                        const __half2 x_hi = *reinterpret_cast<const __half2*>(&rhi);
                        acc0[m] = exl3_dot2(P[0], x_lo, acc0[m]);
                        acc0[m] = exl3_dot2(P[1], x_hi, acc0[m]);
                        acc1[m] = exl3_dot2(P[2], x_lo, acc1[m]);
                        acc1[m] = exl3_dot2(P[3], x_hi, acc1[m]);
                    }
                }
            }
        }
    };

    for (int seq = 0; seq < count; seq += 2) {
        do_step(seq, w0_a, w1_a, x_a);
        if (seq + 1 < count) {
            do_step(seq + 1, w0_b, w1_b, x_b);
        }
    }
}

template <int MT>
__device__ __forceinline__ void exl3_sg_dense_m_impl(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    __shared__ union {
        struct {
            alignas(16) uint32_t w_lds[8][192];
            alignas(16) uint32_t x_lds[8][MT][32];
        } work;
        float y_stage[MT][128];
    } u;
    __shared__ uint32_t s_last;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (threadIdx.x == 0) {
        s_last = 0u;
    }
    __syncthreads();

    const int n_passes = (M + MT - 1) / MT;
    const int cw = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    constexpr float kNorm = 0.088388347648f;

    for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
        const Exl3GemvItem item = stream_const(&items[it]);
        const Exl3LinJob job = stream_const(&jobs[item.job]);
        publish_weights(job.tiles);
        const int K = __builtin_amdgcn_readfirstlane(job.k2 >> 1);

        for (int p = 0, m_base = 0; p < n_passes; ++p, m_base += MT) {
            if (p > 0) __syncthreads();
            float acc0[MT], acc1[MT];
            if (K == 3) sg_dense_m_k<3, MT>(job, item, u.work.w_lds, u.work.x_lds, M, m_base, acc0, acc1);
            else if (K == 4) sg_dense_m_k<4, MT>(job, item, u.work.w_lds, u.work.x_lds, M, m_base, acc0, acc1);
            else if (K == 5) sg_dense_m_k<5, MT>(job, item, u.work.w_lds, u.work.x_lds, M, m_base, acc0, acc1);
            else sg_dense_m_k<6, MT>(job, item, u.work.w_lds, u.work.x_lds, M, m_base, acc0, acc1);
            __syncthreads();

            const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;
            if (job.split_k == 1) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rem_m) {
                        float a0 = acc0[m];
                        float a1 = acc1[m];
                        a0 += __shfl_xor(a0, 1, 32);
                        a0 += __shfl_xor(a0, 2, 32);
                        a1 += __shfl_xor(a1, 1, 32);
                        a1 += __shfl_xor(a1, 2, 32);
                        if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                            const int c0 = lane >> 2;
                            u.y_stage[m][cw * 16 + c0] = a0;
                            u.y_stage[m][cw * 16 + 8 + c0] = a1;
                        }
                    }
                }
                __syncthreads();
                if (cw < rem_m) {
                    const int m_abs = m_base + cw;
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {
                            u.y_stage[cw][lane * 4 + 0],
                            u.y_stage[cw][lane * 4 + 1],
                            u.y_stage[cw][lane * 4 + 2],
                            u.y_stage[cw][lane * 4 + 3]
                        };
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        if (job.hc_h != nullptr) {
                            float* h_tok = job.hc_h + static_cast<size_t>(m_abs) * job.hc_streams * job.out_dim;
                            const float* inj_tok = job.hc_inj + static_cast<size_t>(m_abs) * job.hc_streams;
                            for (int s = 0; s < job.hc_streams; ++s) {
                                const float inj = inj_tok[s];
                                float* dst = h_tok + static_cast<size_t>(s) * job.out_dim + out_off;
                                float4 cur = *reinterpret_cast<const float4*>(dst);
                                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                                *reinterpret_cast<float4*>(dst) = cur;
                            }
                        } else {
                            *reinterpret_cast<float4*>(job.y + static_cast<size_t>(m_abs) * job.out_dim + out_off) = yv;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int m_abs = m_base + m;
                    if (m < rem_m) {
                        float a0 = acc0[m];
                        float a1 = acc1[m];
                        a0 += __shfl_xor(a0, 1, 32);
                        a0 += __shfl_xor(a0, 2, 32);
                        a1 += __shfl_xor(a1, 1, 32);
                        a1 += __shfl_xor(a1, 2, 32);
                        const int c0 = lane >> 2;
                        const size_t part_m_base = static_cast<size_t>(m_abs) * job.split_k * job.out_dim;
                        if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                            const size_t p_off = part_m_base + static_cast<size_t>(item.s) * job.out_dim + (item.b0 + cw) * 16 + c0;
                            job.part[p_off] = a0;
                            job.part[p_off + 8] = a1;
                        }
                    }
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __syncthreads();
                if (cw == 0 && lane == 0) {
                    const int n_blk8 = job.out_dim >> 7;
                    const int done_idx = m_base * n_blk8 + static_cast<int>(item.b0 >> 3);
                    const uint32_t prev = __hip_atomic_fetch_add(&job.done[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    const bool last = (prev == static_cast<uint32_t>(job.split_k - 1));
                    if (last) __hip_atomic_store(&job.done[done_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    s_last = last ? 1u : 0u;
                }
                __syncthreads();
                if (s_last != 0u && cw < rem_m) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    const int m_abs = m_base + cw;
                    const size_t part_m_base = static_cast<size_t>(m_abs) * job.split_k * job.out_dim;
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int sp = 0; sp < job.split_k; ++sp) {
                            const float4 pv = *reinterpret_cast<const float4*>(job.part + part_m_base + static_cast<size_t>(sp) * job.out_dim + out_off);
                            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
                        }
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        if (job.hc_h != nullptr) {
                            float* h_tok = job.hc_h + static_cast<size_t>(m_abs) * job.hc_streams * job.out_dim;
                            const float* inj_tok = job.hc_inj + static_cast<size_t>(m_abs) * job.hc_streams;
                            for (int s = 0; s < job.hc_streams; ++s) {
                                const float inj = inj_tok[s];
                                float* dst = h_tok + static_cast<size_t>(s) * job.out_dim + out_off;
                                float4 cur = *reinterpret_cast<const float4*>(dst);
                                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                                *reinterpret_cast<float4*>(dst) = cur;
                            }
                        } else {
                            *reinterpret_cast<float4*>(job.y + static_cast<size_t>(m_abs) * job.out_dim + out_off) = yv;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_sg_dense_m4_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_sg_dense_m_impl<4>(jobs, items, n_items, M);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_sg_dense_m6_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_sg_dense_m_impl<6>(jobs, items, n_items, M);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_sg_dense_m8_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_sg_dense_m_impl<8>(jobs, items, n_items, M);
}

template <int K, int MT, int SLOT_WORDS>
__device__ __forceinline__ void ring_load_m_k(
    const Exl3LinJob& job,
    const Exl3GemvItem& item,
    uint32_t* payload,
    LdsStreamRing<3, 2, 8>& control,
    uint32_t base_seq,
    int M,
    int m_base
) {
    constexpr int T = 8 * K;
    constexpr int COL_VECS = 4 * T / 4; // 8 * K vectors per column block
    constexpr int CHUNK_BYTES = 8 * 4 * T * 4;
    constexpr int SLOT_W_WORDS = 8 * 4 * 8 * 6;
    constexpr int X_ROWS = (MT <= 4) ? 4 : 8;
    const int a_tiles = job.in_dim >> 4;
    const int b_tiles = job.out_dim >> 4;
    const int span = a_tiles / job.split_k;
    const int a0 = static_cast<int>(item.s) * span;
    const int count = span >> 2;
    if (count <= 0) return;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int loader = static_cast<int>(threadIdx.x) >> 5;
    const uint32_t total_bytes = static_cast<uint32_t>(static_cast<size_t>(a_tiles) * b_tiles * T * 4);
    const __amdgpu_buffer_rsrc_t rsrc = make_exl3_rsrc(job.tiles, total_bytes);
    const int items_per_chunk = job.split_k * (b_tiles >> 3);
    const int idx = static_cast<int>(item.s) * (b_tiles >> 3) + static_cast<int>(item.b0 >> 3);

    const uint32_t* __restrict__ xh_u32 = (job.z_gate != nullptr)
        ? reinterpret_cast<const uint32_t*>(job.z_gate)
        : reinterpret_cast<const uint32_t*>(job.part);
    const size_t x_stride_u32 = static_cast<size_t>(job.in_dim) >> 1;
    const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * x_stride_u32 * 4u);
    const __amdgpu_buffer_rsrc_t xrs = make_exl3_rsrc(xh_u32, xbytes);
    const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;
    const int xv = loader * 32 + lane;
    const int xr = xv >> 3;
    const int xo = (xv & 7) * 4;
    const bool x_ok = (xr < rem_m);
    const uint32_t x_vo = x_ok
        ? static_cast<uint32_t>((static_cast<size_t>(m_base + xr) * x_stride_u32 + static_cast<size_t>(a0 << 3) + xo) * 4u)
        : xbytes;

    auto ld = [&](int seq, int v) -> uint4 {
        const int vi = v * 64 + loader * 32 + lane;
        const uint32_t vo = (vi < static_cast<int>(item.nb) * COL_VECS)
            ? static_cast<uint32_t>(idx * CHUNK_BYTES + (static_cast<int>(item.b0 & 7u) * COL_VECS + vi) * 16)
            : total_bytes;
        const uint32_t so = static_cast<uint32_t>(seq) * static_cast<uint32_t>(items_per_chunk) * static_cast<uint32_t>(CHUNK_BYTES);
#if defined(__AMDGCN__)
        const u32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, vo, so, kNtBufPolicy);
        return *reinterpret_cast<const uint4*>(&raw);
#else
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    };
    auto ldx = [&](int seq) -> uint4 {
        const uint32_t x_so = x_ok ? static_cast<uint32_t>(seq) * 128u : 0u;
#if defined(__AMDGCN__)
        const u32x4 raw = __builtin_amdgcn_raw_buffer_load_b128(xrs, x_vo, x_so, 0);
        return *reinterpret_cast<const uint4*>(&raw);
#else
        return make_uint4(0u, 0u, 0u, 0u);
#endif
    };

#define RLM_LD(R, S) \
    R##0 = ld(S, 0); R##1 = ld(S, 1); \
    if constexpr (K > 2) R##2 = ld(S, 2); \
    if constexpr (K > 3) R##3 = ld(S, 3); \
    if constexpr (K > 4) R##4 = ld(S, 4); \
    if constexpr (K > 5) R##5 = ld(S, 5); \
    R##X = ldx(S)
#define RLM_PUT(R, S) \
    if ((S) < count) { \
        const uint32_t gseq = base_seq + static_cast<uint32_t>(S); \
        control.wait_writable(gseq); \
        uint32_t* slot = payload + (gseq % 3u) * SLOT_WORDS; \
        uint4* dst = reinterpret_cast<uint4*>(slot) + loader * 32 + lane; \
        dst[0] = R##0; dst[64] = R##1; \
        if constexpr (K > 2) dst[128] = R##2; \
        if constexpr (K > 3) dst[192] = R##3; \
        if constexpr (K > 4) dst[256] = R##4; \
        if constexpr (K > 5) dst[320] = R##5; \
        if (xr < X_ROWS) { \
            reinterpret_cast<uint4*>(slot + SLOT_W_WORDS)[xv] = R##X; \
        } \
        control.publish(gseq, lane); \
    }

    uint4 A0, A1, A2, A3, A4, A5, AX;
    uint4 B0, B1, B2, B3, B4, B5, BX;
    RLM_LD(A, 0);
    int seq = 0;
    for (; seq + 2 < count; seq += 2) {
        RLM_LD(B, seq + 1);
        RLM_PUT(A, seq);
        RLM_LD(A, seq + 2);
        RLM_PUT(B, seq + 1);
    }
    if (seq + 1 < count) { RLM_LD(B, seq + 1); }
    RLM_PUT(A, seq);
    RLM_PUT(B, seq + 1);
#undef RLM_LD
#undef RLM_PUT
}

template <int K, int MT, int SLOT_WORDS>
__device__ __forceinline__ void ring_compute_m_k(
    const Exl3LinJob& job,
    const Exl3GemvItem& item,
    const uint32_t* payload,
    LdsStreamRing<3, 2, 8>& control,
    uint32_t base_seq,
    int M,
    int m_base,
    float (&acc0)[MT],
    float (&acc1)[MT]
) {
    constexpr int K2 = K * 2;
    constexpr int T = 8 * K;
    constexpr int SLOT_W_WORDS = 8 * 4 * 8 * 6;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int cw = __builtin_amdgcn_readfirstlane((static_cast<int>(threadIdx.x) >> 5) - 2);
    const int span = (job.in_dim >> 4) / job.split_k;
    const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;

    const int e0 = (8 * lane + 1) * K;
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s - (dw << 5));
    const int pair_m1 = lane & 3;

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int count = span >> 2;
    for (int seq = 0; seq < count; ++seq) {
        const uint32_t gseq = base_seq + static_cast<uint32_t>(seq);
        control.wait_ready(gseq);
        if (cw < static_cast<int>(item.nb)) {
            const uint32_t* slot = payload + (gseq % 3u) * SLOT_WORDS;
            const uint32_t* col_tiles = slot + cw * 4 * T;
            const __half2* x_h2 = reinterpret_cast<const __half2*>(slot + SLOT_W_WORDS);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t* tile = col_tiles + q * T;
                const uint32_t w0 = tile[d0];
                const uint32_t w1 = tile[d1];
                const uint32_t w2 = (K > 4) ? tile[d2] : 0u;
                __half2 P[4];
                decode_lane_h2<K2, 0>(w0, w1, w2, sh, P);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rem_m) {
                        const __half2 x_lo = x_h2[m * 32 + q * 8 + pair_m1];
                        const __half2 x_hi = x_h2[m * 32 + q * 8 + pair_m1 + 4];
                        acc0[m] = exl3_dot2(P[0], x_lo, acc0[m]);
                        acc0[m] = exl3_dot2(P[1], x_hi, acc0[m]);
                        acc1[m] = exl3_dot2(P[2], x_lo, acc1[m]);
                        acc1[m] = exl3_dot2(P[3], x_hi, acc1[m]);
                    }
                }
            }
        }
        control.release(gseq, lane);
    }
}

template <int MT>
__device__ __forceinline__ void exl3_ring_stream_m_impl(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    constexpr int SLOT_W_WORDS = 8 * 4 * 8 * 6;
    constexpr int X_ROWS = (MT <= 4) ? 4 : 8;
    constexpr int SLOT_WORDS = SLOT_W_WORDS + X_ROWS * 32;
    __shared__ LdsStreamRing<3, 2, 8> control;
    __shared__ uint32_t payload[3 * SLOT_WORDS];
    __shared__ float y_stage[MT][128];
    __shared__ uint32_t arrived;
    __shared__ uint32_t s_last;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    control.initialize(static_cast<int>(threadIdx.x));
    if (threadIdx.x == 0) {
        arrived = 0u;
        s_last = 0u;
    }
    __syncthreads();

    const int n_passes = (M + MT - 1) / MT;
    uint32_t seq = 0u;
    if (threadIdx.x < 64) {
        for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
            const Exl3GemvItem item = stream_const(&items[it]);
            const Exl3LinJob job = stream_const(&jobs[item.job]);
            publish_weights(job.tiles);
            const int K = __builtin_amdgcn_readfirstlane(job.k2 >> 1);
            const int span = (job.in_dim >> 4) / job.split_k;
            const int count = span >> 2;
            for (int p = 0, m_base = 0; p < n_passes; ++p, m_base += MT) {
                if (K == 2) ring_load_m_k<2, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base);
                else if (K == 3) ring_load_m_k<3, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base);
                else if (K == 4) ring_load_m_k<4, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base);
                else if (K == 5) ring_load_m_k<5, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base);
                else ring_load_m_k<6, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base);
                seq += static_cast<uint32_t>(count);
            }
        }
        return;
    }

    const int cw = __builtin_amdgcn_readfirstlane((static_cast<int>(threadIdx.x) >> 5) - 2);
    uint32_t round = 0u;
    constexpr float kNorm = 0.088388347648f;

    for (int it = blockIdx.x; it < n_items; it += gridDim.x) {
        const Exl3GemvItem item = stream_const(&items[it]);
        const Exl3LinJob job = stream_const(&jobs[item.job]);
        const int K = __builtin_amdgcn_readfirstlane(job.k2 >> 1);
        const int span = (job.in_dim >> 4) / job.split_k;
        const int count = span >> 2;

        for (int p = 0, m_base = 0; p < n_passes; ++p, m_base += MT) {
            float acc0[MT], acc1[MT];
            if (K == 2) ring_compute_m_k<2, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base, acc0, acc1);
            else if (K == 3) ring_compute_m_k<3, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base, acc0, acc1);
            else if (K == 4) ring_compute_m_k<4, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base, acc0, acc1);
            else if (K == 5) ring_compute_m_k<5, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base, acc0, acc1);
            else ring_compute_m_k<6, MT, SLOT_WORDS>(job, item, payload, control, seq, M, m_base, acc0, acc1);
            seq += static_cast<uint32_t>(count);

            const int rem_m = (M - m_base < MT) ? (M - m_base) : MT;
            if (job.split_k == 1) {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rem_m) {
                        float a0 = acc0[m];
                        float a1 = acc1[m];
                        a0 += __shfl_xor(a0, 1, 32);
                        a0 += __shfl_xor(a0, 2, 32);
                        a1 += __shfl_xor(a1, 1, 32);
                        a1 += __shfl_xor(a1, 2, 32);
                        if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                            const int c0 = lane >> 2;
                            y_stage[m][cw * 16 + c0] = a0;
                            y_stage[m][cw * 16 + 8 + c0] = a1;
                        }
                    }
                }
                ring_consumer_barrier(&arrived, ++round, lane);
                if (cw < rem_m) {
                    const int m_abs = m_base + cw;
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {
                            y_stage[cw][lane * 4 + 0],
                            y_stage[cw][lane * 4 + 1],
                            y_stage[cw][lane * 4 + 2],
                            y_stage[cw][lane * 4 + 3]
                        };
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        if (job.hc_h != nullptr) {
                            float* h_tok = job.hc_h + static_cast<size_t>(m_abs) * job.hc_streams * job.out_dim;
                            const float* inj_tok = job.hc_inj + static_cast<size_t>(m_abs) * job.hc_streams;
                            for (int s = 0; s < job.hc_streams; ++s) {
                                const float inj = inj_tok[s];
                                float* dst = h_tok + static_cast<size_t>(s) * job.out_dim + out_off;
                                float4 cur = *reinterpret_cast<const float4*>(dst);
                                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                                *reinterpret_cast<float4*>(dst) = cur;
                            }
                        } else {
                            *reinterpret_cast<float4*>(job.y + static_cast<size_t>(m_abs) * job.out_dim + out_off) = yv;
                        }
                    }
                }
                ring_consumer_barrier(&arrived, ++round, lane);
            } else {
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int m_abs = m_base + m;
                    if (m < rem_m) {
                        float a0 = acc0[m];
                        float a1 = acc1[m];
                        a0 += __shfl_xor(a0, 1, 32);
                        a0 += __shfl_xor(a0, 2, 32);
                        a1 += __shfl_xor(a1, 1, 32);
                        a1 += __shfl_xor(a1, 2, 32);
                        const int c0 = lane >> 2;
                        const size_t part_m_base = static_cast<size_t>(m_abs) * job.split_k * job.out_dim;
                        if (cw < static_cast<int>(item.nb) && (lane & 3) == 0) {
                            const size_t p_off = part_m_base + static_cast<size_t>(item.s) * job.out_dim + (item.b0 + cw) * 16 + c0;
                            job.part[p_off] = a0;
                            job.part[p_off + 8] = a1;
                        }
                    }
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                ring_consumer_barrier(&arrived, ++round, lane);
                if (cw == 0 && lane == 0) {
                    const int n_blk8 = job.out_dim >> 7;
                    const int done_idx = m_base * n_blk8 + static_cast<int>(item.b0 >> 3);
                    const uint32_t prev = __hip_atomic_fetch_add(&job.done[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    const bool last = (prev == static_cast<uint32_t>(job.split_k - 1));
                    if (last) __hip_atomic_store(&job.done[done_idx], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    s_last = last ? 1u : 0u;
                }
                ring_consumer_barrier(&arrived, ++round, lane);
                if (s_last != 0u && cw < rem_m) {
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                    const int m_abs = m_base + cw;
                    const size_t part_m_base = static_cast<size_t>(m_abs) * job.split_k * job.out_dim;
                    const int out_off = static_cast<int>(item.b0) * 16 + lane * 4;
                    if (out_off < job.out_dim) {
                        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        for (int sp = 0; sp < job.split_k; ++sp) {
                            const float4 pv = *reinterpret_cast<const float4*>(job.part + part_m_base + static_cast<size_t>(sp) * job.out_dim + out_off);
                            v[0] += pv.x; v[1] += pv.y; v[2] += pv.z; v[3] += pv.w;
                        }
                        wht128_wave32(v);
                        const uint2 sv = job.svh
                            ? *reinterpret_cast<const uint2*>(job.svh + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        if (job.hc_h != nullptr) {
                            float* h_tok = job.hc_h + static_cast<size_t>(m_abs) * job.hc_streams * job.out_dim;
                            const float* inj_tok = job.hc_inj + static_cast<size_t>(m_abs) * job.hc_streams;
                            for (int s = 0; s < job.hc_streams; ++s) {
                                const float inj = inj_tok[s];
                                float* dst = h_tok + static_cast<size_t>(s) * job.out_dim + out_off;
                                float4 cur = *reinterpret_cast<const float4*>(dst);
                                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                                *reinterpret_cast<float4*>(dst) = cur;
                            }
                        } else {
                            *reinterpret_cast<float4*>(job.y + static_cast<size_t>(m_abs) * job.out_dim + out_off) = yv;
                        }
                    }
                }
                ring_consumer_barrier(&arrived, ++round, lane);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(320, 2)
void exl3_ring_flow_m4_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_ring_stream_m_impl<4>(jobs, items, n_items, M);
}

extern "C" __global__ __launch_bounds__(320, 2)
void exl3_ring_flow_m6_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_ring_stream_m_impl<6>(jobs, items, n_items, M);
}

extern "C" __global__ __launch_bounds__(320, 2)
void exl3_ring_flow_m8_f(
    const Exl3LinJob* __restrict__ jobs,
    const Exl3GemvItem* __restrict__ items,
    int n_items,
    int M
) {
    exl3_ring_stream_m_impl<8>(jobs, items, n_items, M);
}

__device__ __forceinline__ void exl3_gemm_front8_core(
    const uint32_t* __restrict__ trellis_f8,
    const __half* __restrict__ xh_f16,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_out,
    int in_dim,
    int out_dim,
    int k2,
    int M,
    int a_beg,
    int a_end
) {
    __shared__ uint32_t s_w[512];
    __shared__ float y_stage[128];
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int b_tiles = out_dim >> 4;
    const int blk_b0 = static_cast<int>(blockIdx.x) * 8;
    const int nb = ((b_tiles - blk_b0) < 8) ? (b_tiles - blk_b0) : 8;
    if (nb <= 0) return;

    const int K = k2 >> 1;
    const int T = 8 * K;
    const int a_tiles = in_dim >> 4;
    const int pair_idx = lane & 3;
    const int e0 = (8 * lane + 1) * K;
    const int s_bit = e0 - 16;
    const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
    const int d0 = ((dw % T) + T) % T;
    const int d1 = (d0 + 1 < T) ? (d0 + 1) : (d0 + 1 - T);
    const int d2 = (d0 + 2 < T) ? (d0 + 2) : (d0 + 2 - T);
    const uint32_t sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));
    const size_t step_u32 = static_cast<size_t>(8) * T;
    const uint32_t* blk_tiles = trellis_f8 + static_cast<size_t>(blockIdx.x) * a_tiles * step_u32;
    const int n_u4 = (nb * T) >> 2;
    const __half2* xh_h2 = reinterpret_cast<const __half2*>(xh_f16);
    const size_t x_stride_h2 = static_cast<size_t>(in_dim) >> 1;
    constexpr float kNorm = 0.088388347648f;

    for (int m_base = 0; m_base < M; m_base += 4) {
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int a = a_beg; a < a_end; ++a) {
            if (tid < n_u4) {
                *reinterpret_cast<uint4*>(&s_w[tid * 4]) =
                    load_nt_u32x4(blk_tiles + static_cast<size_t>(a) * step_u32 + tid * 4);
            }
            __syncthreads();
            if (wave < nb) {
                const uint32_t* tile = &s_w[wave * T];
                const uint32_t w0 = tile[d0];
                const uint32_t w1 = tile[d1];
                const uint32_t w2 = (K > 4) ? tile[d2] : 0u;
                __half2 P[4];
                if (k2 == 8) decode_lane_h2<8, 0>(w0, w1, w2, sh, P);
                else if (k2 == 10) decode_lane_h2<10, 0>(w0, w1, w2, sh, P);
                else if (k2 == 12) decode_lane_h2<12, 0>(w0, w1, w2, sh, P);
                else if (k2 == 16) decode_lane_h2<16, 0>(w0, w1, w2, sh, P);
                else if (k2 == 14) decode_lane_h2<14, 0>(w0, w1, w2, sh, P);
                else if (k2 == 6) decode_lane_h2<6, 0>(w0, w1, w2, sh, P);
                else if (k2 == 4) decode_lane_h2<4, 0>(w0, w1, w2, sh, P);
                else __builtin_trap();
                const size_t tile_off = (static_cast<size_t>(a) << 3) + pair_idx;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if (m_base + r < M) {
                        const __half2* xm = xh_h2 + static_cast<size_t>(m_base + r) * x_stride_h2 + tile_off;
                        acc0[r] = exl3_dot2(P[0], xm[0], acc0[r]);
                        acc0[r] = exl3_dot2(P[1], xm[4], acc0[r]);
                        acc1[r] = exl3_dot2(P[2], xm[0], acc1[r]);
                        acc1[r] = exl3_dot2(P[3], xm[4], acc1[r]);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int m_abs = m_base + r;
            if (m_abs < M) {
                float a0 = acc0[r], a1 = acc1[r];
                a0 += __shfl_xor(a0, 1, 32);
                a0 += __shfl_xor(a0, 2, 32);
                a1 += __shfl_xor(a1, 1, 32);
                a1 += __shfl_xor(a1, 2, 32);
                const int c0 = lane >> 2;
                if (wave < nb && (lane & 3) == 0) {
                    y_stage[wave * 16 + c0] = a0;
                    y_stage[wave * 16 + 8 + c0] = a1;
                }
                __syncthreads();
                if (wave == 0) {
                    const int out_off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
                    if (out_off < out_dim) {
                        float v[4] = {
                            y_stage[lane * 4 + 0], y_stage[lane * 4 + 1],
                            y_stage[lane * 4 + 2], y_stage[lane * 4 + 3]
                        };
                        wht128_wave32(v);
                        const uint2 sv = svh_f16
                            ? *reinterpret_cast<const uint2*>(svh_f16 + out_off)
                            : make_uint2(0x3C003C00u, 0x3C003C00u);
                        const float4 yv = make_float4(
                            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                        );
                        *reinterpret_cast<float4*>(y_out + static_cast<size_t>(m_abs) * out_dim + out_off) = yv;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Batched front8 dense EXL3 GEMM with fused WHT128 output + svh (used for MTP fc_hidden [S=4] / fc_embedding).
// Grid: `(out_dim / 128, 1, 1)`, Block: `(256, 1, 1)` (8 waves x 16 out cols = 128 cols per block).
extern "C" __global__ __launch_bounds__(256)
void exl3_gemm_front8_m_f32(
    const uint32_t* __restrict__ trellis_f8,
    const __half* __restrict__ xh_f16,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_out,
    int in_dim,
    int out_dim,
    int k2,
    int M
) {
    exl3_gemm_front8_core(trellis_f8, xh_f16, svh_f16, y_out, in_dim, out_dim, k2, M, 0, in_dim >> 4);
}

// Split-K front8 dense EXL3 GEMM. Grid: `(out_dim / 128, split_k, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_gemm_front8_splitk_f32(
    const uint32_t* __restrict__ trellis_f8,
    const __half* __restrict__ xh_f16,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_part,
    int in_dim,
    int out_dim,
    int k2,
    int M,
    int split_k
) {
    const int sk = static_cast<int>(blockIdx.y);
    const int a_tiles = in_dim >> 4;
    const int a_beg = (sk * a_tiles) / split_k;
    const int a_end = ((sk + 1) * a_tiles) / split_k;
    float* y_sk = y_part + static_cast<size_t>(sk) * M * out_dim;
    exl3_gemm_front8_core(trellis_f8, xh_f16, svh_f16, y_sk, in_dim, out_dim, k2, M, a_beg, a_end);
}

// Deterministic split-K reduction. Grid: `(total_elems.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void reduce_splitk_f32(
    const float* __restrict__ y_part,
    float* __restrict__ y_out,
    int total_elems,
    int split_k
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_elems) return;
    float acc = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        acc += y_part[static_cast<size_t>(sk) * total_elems + idx];
    }
    y_out[idx] = acc;
}

struct MoeBatchJobMeta {
    int32_t expert_id;   // 0..num_experts-1, or -1 for shared expert
    int32_t rows;        // 1..4
    uint32_t tok_packed; // 4 x uint8 token indices [m0, m1, m2, m3]
    uint32_t pad;
};

// Group active (tok, slot) experts across `M` tokens into `4`-row coalesced SgLinJob chunks (256-thread parallel counting sort).
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_group_experts_m_k(
    const int* __restrict__ expert_ids_m, // [M, top_k]
    const int* __restrict__ active_k_opt, // [M] or nullptr
    int M,
    int top_k,
    int num_experts,
    MoeBatchJobMeta* __restrict__ metas_out,
    int* __restrict__ tok_slot_map,       // [M, top_k + 1] -> (job_u << 8) | r
    int* __restrict__ counts_out          // [4]: [total_jobs, n_routed_jobs, n_shared_jobs, 0]
) {
    __shared__ uint32_t s_keys[160];
    __shared__ int s_cnt[512];
    __shared__ int s_job_off[512];
    __shared__ int s_ak[16];
    __shared__ int s_moff[17];
    __shared__ int s_n_routed;

    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < 512; e += 256) {
        s_cnt[e] = 0;
    }
    if (tid == 0) {
        int acc = 0;
        s_moff[0] = 0;
        for (int m = 0; m < M; ++m) {
            const int ak = active_k_opt ? active_k_opt[m] : top_k;
            s_ak[m] = ak;
            acc += ak;
            s_moff[m + 1] = acc;
        }
    }
    __syncthreads();

    const int n_pairs = s_moff[M];
    const int total_slots = M * top_k;
    if (tid < total_slots) {
        const int m = tid / top_k;
        const int w = tid - m * top_k;
        if (w < s_ak[m]) {
            const int ex = expert_ids_m[tid];
            s_keys[s_moff[m] + w] = (static_cast<uint32_t>(ex) << 12) | (static_cast<uint32_t>(m) << 4) | static_cast<uint32_t>(w);
            if (ex >= 0 && ex < 512) {
                atomicAdd(&s_cnt[ex], 1);
            }
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        int running = 0;
        for (int base = 0; base < num_experts; base += 32) {
            const int e = base + lane;
            const int v = (e < num_experts) ? ((s_cnt[e] + 7) >> 3) : 0;
            int incl = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int prev = __shfl_up(incl, off, 32);
                if (lane >= off) incl += prev;
            }
            if (e < num_experts) {
                s_job_off[e] = running + (incl - v);
            }
            running += __shfl(incl, 31, 32);
        }
        if (lane == 0) {
            s_n_routed = running;
        }
    }
    __syncthreads();

    const int slot_stride = top_k + 1;
    const int n_routed = s_n_routed;
    for (int e = tid; e < num_experts; e += 256) {
        if (s_cnt[e] <= 0) continue;
        const int base_job = s_job_off[e];
        int chunk = 0;
        int r = 0;
        uint32_t packed = 0u;
        uint32_t packed_hi = 0u;
        for (int i = 0; i < n_pairs; ++i) {
            const uint32_t k = s_keys[i];
            if (static_cast<int>(k >> 12) == e) {
                const int m = static_cast<int>((k >> 4) & 0xFFu);
                const int w = static_cast<int>(k & 0xFu);
                if (r < 4) {
                    packed |= static_cast<uint32_t>(m) << (8 * r);
                } else {
                    packed_hi |= static_cast<uint32_t>(m) << (8 * (r - 4));
                }
                tok_slot_map[m * slot_stride + w] = ((base_job + chunk) << 8) | r;
                ++r;
                if (r == 8) {
                    MoeBatchJobMeta meta;
                    meta.expert_id = e;
                    meta.rows = 8;
                    meta.tok_packed = packed;
                    meta.pad = packed_hi;
                    metas_out[base_job + chunk] = meta;
                    ++chunk;
                    r = 0;
                    packed = 0u;
                    packed_hi = 0u;
                }
            }
        }
        if (r > 0) {
            MoeBatchJobMeta meta;
            meta.expert_id = e;
            meta.rows = r;
            meta.tok_packed = packed;
            meta.pad = packed_hi;
            metas_out[base_job + chunk] = meta;
        }
    }

    if (tid == 0) {
        int n_shared = 0;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int cnt = (M - m0 < 8) ? (M - m0) : 8;
            uint32_t packed = 0u;
            uint32_t packed_hi = 0u;
            const int u = n_routed + n_shared;
            for (int r = 0; r < cnt; ++r) {
                const int m = m0 + r;
                if (r < 4) {
                    packed |= static_cast<uint32_t>(m) << (8 * r);
                } else {
                    packed_hi |= static_cast<uint32_t>(m) << (8 * (r - 4));
                }
                tok_slot_map[m * slot_stride + top_k] = (u << 8) | r;
            }
            MoeBatchJobMeta meta;
            meta.expert_id = -1;
            meta.rows = cnt;
            meta.tok_packed = packed;
            meta.pad = packed_hi;
            metas_out[u] = meta;
            ++n_shared;
        }
        counts_out[0] = n_routed + n_shared;
        counts_out[1] = n_routed;
        counts_out[2] = n_shared;
        counts_out[3] = 0;
    }
}

// Group `(token, slot)` pairs into 8-row per-expert work chunks for `M <= 64`, `top_k <= 8`, `num_experts <= 512`.
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_group_experts_m64_k(
    const int* __restrict__ expert_ids_m, // [M, top_k]
    const int* __restrict__ active_k_opt, // [M] or nullptr
    int M,
    int top_k,
    int num_experts,
    MoeBatchJobMeta* __restrict__ metas_out,
    int* __restrict__ tok_slot_map,       // [M, top_k + 1] -> (job_u << 8) | r
    int* __restrict__ counts_out          // [4]: [total_jobs, n_routed_jobs, n_shared_jobs, 0]
) {
    __shared__ uint32_t s_keys[512];
    __shared__ int s_cnt[512];
    __shared__ int s_job_off[512];
    __shared__ int s_ak[64];
    __shared__ int s_moff[65];
    __shared__ int s_n_routed;

    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < 512; e += 256) {
        s_cnt[e] = 0;
    }
    if (tid == 0) {
        int acc = 0;
        s_moff[0] = 0;
        for (int m = 0; m < M; ++m) {
            const int ak = active_k_opt ? active_k_opt[m] : top_k;
            s_ak[m] = ak;
            acc += ak;
            s_moff[m + 1] = acc;
        }
    }
    __syncthreads();

    const int n_pairs = s_moff[M];
    const int total_slots = M * top_k;
    for (int idx = tid; idx < total_slots; idx += 256) {
        const int m = idx / top_k;
        const int w = idx - m * top_k;
        if (w < s_ak[m]) {
            const int ex = expert_ids_m[idx];
            s_keys[s_moff[m] + w] = (static_cast<uint32_t>(ex) << 12) | (static_cast<uint32_t>(m) << 4) | static_cast<uint32_t>(w);
            if (ex >= 0 && ex < 512) {
                atomicAdd(&s_cnt[ex], 1);
            }
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        int running = 0;
        for (int base = 0; base < num_experts; base += 32) {
            const int e = base + lane;
            const int v = (e < num_experts) ? ((s_cnt[e] + 7) >> 3) : 0;
            int incl = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int prev = __shfl_up(incl, off, 32);
                if (lane >= off) incl += prev;
            }
            if (e < num_experts) {
                s_job_off[e] = running + (incl - v);
            }
            running += __shfl(incl, 31, 32);
        }
        if (lane == 0) {
            s_n_routed = running;
        }
    }
    __syncthreads();

    const int slot_stride = top_k + 1;
    const int n_routed = s_n_routed;
    for (int e = tid; e < num_experts; e += 256) {
        if (s_cnt[e] <= 0) continue;
        const int base_job = s_job_off[e];
        int chunk = 0;
        int r = 0;
        uint32_t packed = 0u;
        uint32_t packed_hi = 0u;
        for (int i = 0; i < n_pairs; ++i) {
            const uint32_t k = s_keys[i];
            if (static_cast<int>(k >> 12) == e) {
                const int m = static_cast<int>((k >> 4) & 0xFFu);
                const int w = static_cast<int>(k & 0xFu);
                if (r < 4) {
                    packed |= static_cast<uint32_t>(m) << (8 * r);
                } else {
                    packed_hi |= static_cast<uint32_t>(m) << (8 * (r - 4));
                }
                tok_slot_map[m * slot_stride + w] = ((base_job + chunk) << 8) | r;
                ++r;
                if (r == 8) {
                    MoeBatchJobMeta meta;
                    meta.expert_id = e;
                    meta.rows = 8;
                    meta.tok_packed = packed;
                    meta.pad = packed_hi;
                    metas_out[base_job + chunk] = meta;
                    ++chunk;
                    r = 0;
                    packed = 0u;
                    packed_hi = 0u;
                }
            }
        }
        if (r > 0) {
            MoeBatchJobMeta meta;
            meta.expert_id = e;
            meta.rows = r;
            meta.tok_packed = packed;
            meta.pad = packed_hi;
            metas_out[base_job + chunk] = meta;
        }
    }

    const int n_shared = (M + 7) >> 3;
    for (int j = tid; j < n_shared; j += 256) {
        const int m0 = j << 3;
        const int cnt = (M - m0 < 8) ? (M - m0) : 8;
        uint32_t packed = 0u;
        uint32_t packed_hi = 0u;
        const int u = n_routed + j;
        for (int r = 0; r < cnt; ++r) {
            const int m = m0 + r;
            if (r < 4) {
                packed |= static_cast<uint32_t>(m) << (8 * r);
            } else {
                packed_hi |= static_cast<uint32_t>(m) << (8 * (r - 4));
            }
            tok_slot_map[m * slot_stride + top_k] = (u << 8) | r;
        }
        MoeBatchJobMeta meta;
        meta.expert_id = -1;
        meta.rows = cnt;
        meta.tok_packed = packed;
        meta.pad = packed_hi;
        metas_out[u] = meta;
    }
    if (tid == 0) {
        counts_out[0] = n_routed + n_shared;
        counts_out[1] = n_routed;
        counts_out[2] = n_shared;
        counts_out[3] = 0;
    }
}

// Fused Top-K routing + optional adaptive pruning + 8-row expert grouping (`M <= 8`, `num_experts <= 512`, `top_k <= 16`).
// Grid: `(1, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_route_and_group_m_f32(
    const float* __restrict__ router_partials_m,
    int* __restrict__ expert_ids_m,
    float* __restrict__ expert_weights_m,
    float* __restrict__ shared_weight_m,
    int* __restrict__ active_k_m,
    MoeBatchJobMeta* __restrict__ metas_out,
    int* __restrict__ tok_slot_map,
    int* __restrict__ counts_out,
    int M,
    int num_experts,
    int top_k,
    int k_min,
    int router_split_k,
    float tau,
    int use_active_k
) {
    __shared__ float s_logits[8][512];
    __shared__ float s_exp[8][16];
    __shared__ int s_sel[8][16];
    __shared__ uint32_t s_keys[160];
    __shared__ int s_cnt[512];
    __shared__ int s_job_off[512];
    __shared__ int s_ak[16];
    __shared__ int s_moff[17];
    __shared__ int s_n_routed;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int stride = num_experts + 1;

    for (int e = tid; e < 512; e += 256) {
        s_cnt[e] = 0;
    }

    if (wave < M && M <= 8 && num_experts <= 512 && top_k <= 16) {
        const int m = wave;
        const size_t row_off = static_cast<size_t>(m) * router_split_k * stride;
        for (int e = lane; e < num_experts; e += 32) {
            float sum = 0.0f;
            for (int sp = 0; sp < router_split_k; ++sp) {
                sum += router_partials_m[row_off + static_cast<size_t>(sp) * stride + e];
            }
            s_logits[m][e] = sum;
        }
        if (lane == 0) {
            float ssum = 0.0f;
            for (int sp = 0; sp < router_split_k; ++sp) {
                ssum += router_partials_m[row_off + static_cast<size_t>(sp) * stride + num_experts];
            }
            shared_weight_m[m] = 1.0f / (1.0f + expf(-ssum));
        }

        for (int k = 0; k < top_k; ++k) {
            float best_v = -1e38f;
            int best_i = num_experts;
            for (int e = lane; e < num_experts; e += 32) {
                const float p = s_logits[m][e];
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
                s_exp[m][k] = best_v;
                s_sel[m][k] = best_i;
                if (best_i < num_experts) s_logits[m][best_i] = -1e38f;
            }
        }

        if (lane == 0) {
            const float max_v = s_exp[m][0];
            float full_denom = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float wk = expf(s_exp[m][k] - max_v);
                s_logits[m][k] = wk;
                full_denom += wk;
            }
            int keep = top_k;
            if (tau > 0.0f && k_min < top_k) {
                keep = 0;
                float kept_denom = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    const float wk = s_logits[m][k];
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
                    expert_ids_m[m * top_k + k] = s_sel[m][k];
                    expert_weights_m[m * top_k + k] = (k < keep) ? (s_logits[m][k] / kept_denom) : 0.0f;
                }
            } else {
                const float inv_denom = (full_denom > 0.0f) ? (1.0f / full_denom) : 0.0f;
                active_k_m[m] = top_k;
                for (int k = 0; k < top_k; ++k) {
                    expert_ids_m[m * top_k + k] = s_sel[m][k];
                    expert_weights_m[m * top_k + k] = s_logits[m][k] * inv_denom;
                }
            }
            s_ak[m] = use_active_k ? keep : top_k;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        s_moff[0] = 0;
        for (int m = 0; m < M; ++m) {
            s_moff[m + 1] = acc + s_ak[m];
            acc += s_ak[m];
        }
    }
    __syncthreads();

    const int n_pairs = s_moff[M];
    const int total_slots = M * top_k;
    if (tid < total_slots) {
        const int m = tid / top_k;
        const int w = tid - m * top_k;
        if (w < s_ak[m]) {
            const int ex = expert_ids_m[tid];
            s_keys[s_moff[m] + w] = (static_cast<uint32_t>(ex) << 12) | (static_cast<uint32_t>(m) << 4) | static_cast<uint32_t>(w);
            if (ex >= 0 && ex < 512) {
                atomicAdd(&s_cnt[ex], 1);
            }
        }
    }
    __syncthreads();

    if (tid < 32) {
        int running = 0;
        for (int base = 0; base < num_experts; base += 32) {
            const int e = base + lane;
            const int v = (e < num_experts) ? ((s_cnt[e] + 7) >> 3) : 0;
            int incl = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int prev = __shfl_up(incl, off, 32);
                if (lane >= off) incl += prev;
            }
            if (e < num_experts) {
                s_job_off[e] = running + (incl - v);
            }
            running += __shfl(incl, 31, 32);
        }
        if (lane == 0) {
            s_n_routed = running;
        }
    }
    __syncthreads();

    const int slot_stride = top_k + 1;
    const int n_routed = s_n_routed;
    for (int e = tid; e < num_experts; e += 256) {
        if (s_cnt[e] <= 0) continue;
        const int base_job = s_job_off[e];
        int chunk = 0;
        int r = 0;
        uint32_t packed = 0u;
        uint32_t packed_hi = 0u;
        for (int i = 0; i < n_pairs; ++i) {
            const uint32_t k = s_keys[i];
            if (static_cast<int>(k >> 12) == e) {
                const int m = static_cast<int>((k >> 4) & 0xFFu);
                const int w = static_cast<int>(k & 0xFu);
                if (r < 4) {
                    packed |= static_cast<uint32_t>(m) << (8 * r);
                } else {
                    packed_hi |= static_cast<uint32_t>(m) << (8 * (r - 4));
                }
                tok_slot_map[m * slot_stride + w] = ((base_job + chunk) << 8) | r;
                ++r;
                if (r == 8) {
                    MoeBatchJobMeta meta;
                    meta.expert_id = e;
                    meta.rows = 8;
                    meta.tok_packed = packed;
                    meta.pad = packed_hi;
                    metas_out[base_job + chunk] = meta;
                    ++chunk;
                    r = 0;
                    packed = 0u;
                    packed_hi = 0u;
                }
            }
        }
        if (r > 0) {
            MoeBatchJobMeta meta;
            meta.expert_id = e;
            meta.rows = r;
            meta.tok_packed = packed;
            meta.pad = packed_hi;
            metas_out[base_job + chunk] = meta;
        }
    }

    if (tid == 0) {
        int n_shared = 0;
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int cnt = (M - m0 < 8) ? (M - m0) : 8;
            uint32_t packed = 0u;
            uint32_t packed_hi = 0u;
            const int u = n_routed + n_shared;
            for (int r = 0; r < cnt; ++r) {
                const int m = m0 + r;
                if (r < 4) {
                    packed |= static_cast<uint32_t>(m) << (8 * r);
                } else {
                    packed_hi |= static_cast<uint32_t>(m) << (8 * (r - 4));
                }
                tok_slot_map[m * slot_stride + top_k] = (u << 8) | r;
            }
            MoeBatchJobMeta meta;
            meta.expert_id = -1;
            meta.rows = cnt;
            meta.tok_packed = packed;
            meta.pad = packed_hi;
            metas_out[u] = meta;
            ++n_shared;
        }
        counts_out[0] = n_routed + n_shared;
        counts_out[1] = n_routed;
        counts_out[2] = n_shared;
        counts_out[3] = 0;
    }
}

// Prepare XH buffers and SgLinJob structs for each grouped MoE chunk (up to 4 rows/job).
// Grid: `(hidden / 128, max_jobs, 2)`, Block: `(32, 1, 1)`.
extern "C" __global__ __launch_bounds__(32)
void moe_sg_xh_and_prep_m_f16(
    const float* __restrict__ x_m,
    const MoeBatchJobMeta* __restrict__ metas,
    const int* __restrict__ counts,
    SgLinJob* __restrict__ gu,
    SgLinJob* __restrict__ dn,
    const SgExpertBases* __restrict__ b,
    uint64_t sh_g_tiles,
    uint64_t sh_g_suh,
    uint64_t sh_g_svh,
    uint64_t sh_u_tiles,
    uint64_t sh_u_suh,
    uint64_t sh_u_svh,
    uint64_t sh_d_tiles,
    uint64_t sh_d_suh,
    uint64_t sh_d_svh,
    __half* __restrict__ moe_xh,
    __half* __restrict__ moe_up_xh,
    __half* __restrict__ moe_mid_xh,
    float* __restrict__ gate_part,
    float* __restrict__ up_part,
    float* __restrict__ down_part,
    int hidden,
    int inter,
    int exp_k2,
    int sh_k2
) {
    const int u = static_cast<int>(blockIdx.y);
    const int n_jobs = counts[0];
    if (u >= n_jobs) return;

    const MoeBatchJobMeta meta = metas[u];
    const int ex = meta.expert_id;
    const int rows = meta.rows;
    const int lane = threadIdx.x & 31;

    if (blockIdx.x == 0 && blockIdx.z == 0 && lane == 0) {
        const size_t row8_off = static_cast<size_t>(u) * 8;
        const bool is_sh = (ex < 0);
        const uint64_t e64 = is_sh ? 0ull : static_cast<uint64_t>(ex);
        const int k2 = is_sh ? sh_k2 : exp_k2;

        gu[2 * u].tiles = is_sh ? sh_g_tiles : (b->g_tr + e64 * b->g_tr_stride);
        gu[2 * u].suh = is_sh ? sh_g_suh : (b->g_suh + e64 * b->g_suh_stride);
        gu[2 * u].svh = is_sh ? sh_g_svh : (b->g_svh + e64 * b->g_svh_stride);
        gu[2 * u].xh = reinterpret_cast<uint64_t>(moe_xh + row8_off * hidden);
        gu[2 * u].partial = reinterpret_cast<uint64_t>(gate_part + row8_off * inter);
        gu[2 * u].in_dim = hidden;
        gu[2 * u].out_dim = inter;
        gu[2 * u].k2 = k2;
        gu[2 * u].rows = rows;

        gu[2 * u + 1].tiles = is_sh ? sh_u_tiles : (b->u_tr + e64 * b->u_tr_stride);
        gu[2 * u + 1].suh = is_sh ? sh_u_suh : (b->u_suh + e64 * b->u_suh_stride);
        gu[2 * u + 1].svh = is_sh ? sh_u_svh : (b->u_svh + e64 * b->u_svh_stride);
        gu[2 * u + 1].xh = reinterpret_cast<uint64_t>(moe_up_xh + row8_off * hidden);
        gu[2 * u + 1].partial = reinterpret_cast<uint64_t>(up_part + row8_off * inter);
        gu[2 * u + 1].in_dim = hidden;
        gu[2 * u + 1].out_dim = inter;
        gu[2 * u + 1].k2 = k2;
        gu[2 * u + 1].rows = rows;

        dn[u].tiles = is_sh ? sh_d_tiles : (b->d_tr + e64 * b->d_tr_stride);
        dn[u].suh = is_sh ? sh_d_suh : (b->d_suh + e64 * b->d_suh_stride);
        dn[u].svh = is_sh ? sh_d_svh : (b->d_svh + e64 * b->d_svh_stride);
        dn[u].xh = reinterpret_cast<uint64_t>(moe_mid_xh + row8_off * inter);
        dn[u].partial = reinterpret_cast<uint64_t>(down_part + row8_off * hidden);
        dn[u].in_dim = inter;
        dn[u].out_dim = hidden;
        dn[u].k2 = k2;
        dn[u].rows = rows;
    }

    const int blk = static_cast<int>(blockIdx.x);
    const int is_up = static_cast<int>(blockIdx.z);
    const int off = blk * 128 + lane * 4;
    if (off >= hidden) return;

    const bool is_sh = (ex < 0);
    const uint64_t e64 = is_sh ? 0ull : static_cast<uint64_t>(ex);
    const uint16_t* suh_p = is_up
        ? reinterpret_cast<const uint16_t*>(is_sh ? sh_u_suh : (b->u_suh + e64 * b->u_suh_stride))
        : reinterpret_cast<const uint16_t*>(is_sh ? sh_g_suh : (b->g_suh + e64 * b->g_suh_stride));
    const uint2 sv = suh_p
        ? *reinterpret_cast<const uint2*>(suh_p + off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    __half* dst_base = (is_up ? moe_up_xh : moe_xh) + static_cast<size_t>(u) * 8 * hidden;
    constexpr float kNorm = 0.088388347648f;

    for (int r = 0; r < rows; ++r) {
        const int m = (r < 4)
            ? static_cast<int>((meta.tok_packed >> (8 * r)) & 0xFFu)
            : static_cast<int>((meta.pad >> (8 * (r - 4))) & 0xFFu);
        const float4 xv = *reinterpret_cast<const float4*>(x_m + static_cast<size_t>(m) * hidden + off);
        float v[4] = {
            f16_round_f32(f16_round_f32(xv.x) * f16_bits_to_f32(sv.x & 0xFFFFu)),
            f16_round_f32(f16_round_f32(xv.y) * f16_bits_to_f32(sv.x >> 16)),
            f16_round_f32(f16_round_f32(xv.z) * f16_bits_to_f32(sv.y & 0xFFFFu)),
            f16_round_f32(f16_round_f32(xv.w) * f16_bits_to_f32(sv.y >> 16)),
        };
        wht128_wave32(v);
        __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
        __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
        out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
        *reinterpret_cast<uint2*>(dst_base + static_cast<size_t>(r) * hidden + off) = out_u2;
    }
}

__device__ __forceinline__ void sg_mid_block_m(
    const SgLinJob& jg,
    const SgLinJob& ju,
    const SgLinJob& jd,
    int blk
) {
    const int lane = threadIdx.x & 31;
    const int c0 = blk * 128 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(jg.svh) + c0);
    const uint2 usv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(ju.svh) + c0);
    const uint2 dsv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(jd.suh) + c0);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

    const int rows = jd.rows;
    const int inter = jd.in_dim;
    for (int r0 = 0; r0 < rows; r0 += 2) {
        float4 gp_arr[2];
        float4 up_arr[2];
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int r = r0 + dr;
            if (r < rows) {
                const size_t r_off = static_cast<size_t>(r) * inter + c0;
                gp_arr[dr] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(jg.partial) + r_off);
                up_arr[dr] = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(ju.partial) + r_off);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int r = r0 + dr;
            if (r < rows) {
                const size_t r_off = static_cast<size_t>(r) * inter + c0;
                const float4 gp = gp_arr[dr];
                const float4 up = up_arr[dr];
                float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                float uv[4] = {up.x, up.y, up.z, up.w};
                wht128_wave32(gv);
                wht128_wave32(uv);

                float m[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gval = gv[i] * kNorm * gs[i];
                    const float uval = uv[i] * kNorm * us[i];
                    const float act = (gval / (1.0f + expf(-gval))) * uval;
                    m[i] = f16_round_f32(f16_round_f32(act) * ds[i]);
                }
                wht128_wave32(m);
                __half2 h01 = __halves2half2(__float2half_rn(m[0] * kNorm), __float2half_rn(m[1] * kNorm));
                __half2 h23 = __halves2half2(__float2half_rn(m[2] * kNorm), __float2half_rn(m[3] * kNorm));
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
                out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(jd.xh) + r_off) = out_u2;
            }
        }
    }
}

// Persistent multi-row grouped MoE decode kernel implementation reading dynamic `counts[0..3]`.
template <bool AllowM8>
__device__ __forceinline__ void moe_sg_decode_m_impl(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    __shared__ uint32_t xl[8][2 * 4 * 32 + 32];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    uint32_t* xw = xl[wave];

    const int nj = __builtin_amdgcn_readfirstlane(counts[0]);
    const int n_routed = __builtin_amdgcn_readfirstlane(counts[1]);
    const int n_shared = __builtin_amdgcn_readfirstlane(counts[2]);
    if (nj <= 0) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) lookahead_hold(4u);

    const int inter = __builtin_amdgcn_readfirstlane(dn[0].in_dim);
    const int hidden = __builtin_amdgcn_readfirstlane(dn[0].out_dim);
    const int n_mid = inter >> 7;
    const int gu_units = 2 * (inter >> 4);
    const int dn_units = hidden >> 4;
    const uint32_t n_gu = static_cast<uint32_t>(nj) * static_cast<uint32_t>(gu_units);
    const uint32_t total = n_gu + static_cast<uint32_t>(nj) * static_cast<uint32_t>(dn_units);

    auto claim = [&]() -> uint32_t {
        uint32_t v = 0;
        if (lane == 0) v = atomicAdd(ctl, 1u);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(v), 0)));
    };

    uint32_t* pjc = nullptr;
    int pu = 0;
    int pblk = 0;
    uint32_t pold = 0;
    auto pmid = [&](uint32_t old) {
        if (old == 15u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sg_mid_block_m(gu[2 * pu], gu[2 * pu + 1], dn[pu], pblk);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (lane == 0) {
                __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * pu + 15, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };
    auto pflush = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        uint32_t old = 0;
        if (lane == 0) {
            old = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(old), 0)));
        pmid(old);
        pjc = nullptr;
    };

    uint32_t c = claim();
    while (c < total) {
        const bool is_gu = c < n_gu;
        const uint32_t cc = is_gu ? c : (c - n_gu);
        const int unit_span = is_gu ? gu_units : dn_units;
        const int li = __builtin_amdgcn_readfirstlane(static_cast<int>(cc / static_cast<uint32_t>(unit_span)));
        const int k = __builtin_amdgcn_readfirstlane(static_cast<int>(cc - static_cast<uint32_t>(li * unit_span)));
        const int u = __builtin_amdgcn_readfirstlane(
            is_gu
                ? (li < n_shared ? (n_routed + li) : (li - n_shared))
                : li
        );
        const int blk = __builtin_amdgcn_readfirstlane(k >> 4);
        const int is_up = __builtin_amdgcn_readfirstlane((k >> 3) & 1);
        const SgLinJob& j = is_gu ? gu[2 * u + is_up] : dn[u];
        const int cb = __builtin_amdgcn_readfirstlane(is_gu ? (8 * blk + (k & 7)) : k);
        uint32_t* jc = ctl + 2 + kSgJobWords * u;

        if (!is_gu) {
            if (pjc != nullptr) pflush();
            if (lane == 0) {
                while (__hip_atomic_load(jc + 15, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_mid)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }

        const int k2 = __builtin_amdgcn_readfirstlane(j.k2);
        const int jrows = __builtin_amdgcn_readfirstlane(j.rows);
        if constexpr (!AllowM8) {
            if (jrows <= 1) {
                sg_unit_dispatch<1, 2, 1>(k2, j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);
            } else {
                sg_unit_dispatch<4, 2, 1>(k2, j, cb, xw, jrows, is_gu ? pjc : nullptr, &pold);
            }
        } else {
            if (jrows <= 1) {
                sg_unit_dispatch<1, 2, 1>(k2, j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);
            } else if (jrows <= 4) {
                sg_unit_dispatch<4, 2, 1>(k2, j, cb, xw, jrows, is_gu ? pjc : nullptr, &pold);
            } else {
                sg_unit_m8_dispatch(k2, j, cb, xw, jrows, is_gu ? pjc : nullptr, &pold);
            }
        }

        if (is_gu) {
            if (pjc != nullptr) {
                pmid(pold);
            }
            pjc = jc + blk;
            pu = u;
            pblk = blk;
        }
        c = claim();
    }
    if (pjc != nullptr) pflush();

    uint32_t last = 0;
    if (lane == 0) {
        last = (atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1) ? 1u : 0u;
    }
    if (__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(last), 0)) != 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int n_words = 2 + kSgJobWords * nj;
        for (int i = lane; i < n_words; i += 32) {
            ctl[i] = 0u;
        }
        if (lane == 0) lookahead_hold(0u);
    }
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_m4_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    moe_sg_decode_m_impl<false>(gu, dn, ctl, counts);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_m8_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    moe_sg_decode_m_impl<true>(gu, dn, ctl, counts);
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void moe_sg_decode_m_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    moe_sg_decode_m_impl<true>(gu, dn, ctl, counts);
}

template <bool AllowM8>
__device__ __forceinline__ void moe_sg_decode_k5_k8_m_impl(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    __shared__ uint32_t xl[8][2 * (AllowM8 ? 8 : 4) * 32 + 32];
    __shared__ uint32_t wl_blk[8][160];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    uint32_t* xw = xl[wave];
    uint32_t* wl = wl_blk[wave];

    const int nj = __builtin_amdgcn_readfirstlane(counts[0]);
    const int n_routed = __builtin_amdgcn_readfirstlane(counts[1]);
    const int n_shared = __builtin_amdgcn_readfirstlane(counts[2]);
    if (nj <= 0) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) lookahead_hold(4u);

    const int inter = __builtin_amdgcn_readfirstlane(dn[0].in_dim);
    const int hidden = __builtin_amdgcn_readfirstlane(dn[0].out_dim);
    const int n_mid = inter >> 7;
    const int gu_units = 2 * (inter >> 4);
    const int dn_units = hidden >> 4;
    const uint32_t n_gu = static_cast<uint32_t>(nj) * static_cast<uint32_t>(gu_units);
    const uint32_t total = n_gu + static_cast<uint32_t>(nj) * static_cast<uint32_t>(dn_units);

    auto claim = [&]() -> uint32_t {
        uint32_t v = 0;
        if (lane == 0) v = atomicAdd(ctl, 1u);
        return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(v), 0)));
    };

    uint32_t* pjc = nullptr;
    int pu = 0;
    int pblk = 0;
    uint32_t pold = 0;
    auto pmid = [&](uint32_t old) {
        if (old == 15u) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            sg_mid_block_m(gu[2 * pu], gu[2 * pu + 1], dn[pu], pblk);
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
            __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
            if (lane == 0) {
                __hip_atomic_fetch_add(ctl + 2 + kSgJobWords * pu + 15, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    };
    auto pflush = [&]() {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__AMDGCN__)
        __asm__ volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
        uint32_t old = 0;
        if (lane == 0) {
            old = __hip_atomic_fetch_add(pjc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        old = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(old), 0)));
        pmid(old);
        pjc = nullptr;
    };

    uint32_t c = claim();
    while (c < total) {
        const bool is_gu = c < n_gu;
        const uint32_t cc = is_gu ? c : (c - n_gu);
        const int unit_span = is_gu ? gu_units : dn_units;
        const int li = __builtin_amdgcn_readfirstlane(static_cast<int>(cc / static_cast<uint32_t>(unit_span)));
        const int k = __builtin_amdgcn_readfirstlane(static_cast<int>(cc - static_cast<uint32_t>(li * unit_span)));
        const int u = __builtin_amdgcn_readfirstlane(
            is_gu
                ? (li < n_shared ? (n_routed + li) : (li - n_shared))
                : li
        );
        const int blk = __builtin_amdgcn_readfirstlane(k >> 4);
        const int is_up = __builtin_amdgcn_readfirstlane((k >> 3) & 1);
        const SgLinJob& j = is_gu ? gu[2 * u + is_up] : dn[u];
        const int cb = __builtin_amdgcn_readfirstlane(is_gu ? (8 * blk + (k & 7)) : k);
        uint32_t* jc = ctl + 2 + kSgJobWords * u;

        if (!is_gu) {
            if (pjc != nullptr) pflush();
            if (lane == 0) {
                while (__hip_atomic_load(jc + 15, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < static_cast<uint32_t>(n_mid)) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }

        const int k2 = __builtin_amdgcn_readfirstlane(j.k2);
        const int jrows = __builtin_amdgcn_readfirstlane(j.rows);
        if (k2 == 10) {
            if (jrows <= 1) {
                sg_unit_k5_lds<1>(j, cb, xw, wl, 1, is_gu ? pjc : nullptr, &pold);
            } else if constexpr (!AllowM8) {
                sg_unit_k5_lds<4>(j, cb, xw, wl, jrows, is_gu ? pjc : nullptr, &pold);
            } else if (jrows <= 4) {
                sg_unit_k5_lds<4>(j, cb, xw, wl, jrows, is_gu ? pjc : nullptr, &pold);
            } else {
                sg_unit_k5_lds<8>(j, cb, xw, wl, jrows, is_gu ? pjc : nullptr, &pold);
            }
        } else if (k2 == 16) {
            if (jrows <= 1) {
                sg_unit_kt<16, 1, 1>(j, cb, xw, 1, is_gu ? pjc : nullptr, &pold);
            } else if constexpr (!AllowM8) {
                sg_unit_kt<16, 4, 1>(j, cb, xw, jrows, is_gu ? pjc : nullptr, &pold);
            } else if (jrows <= 4) {
                sg_unit_kt<16, 4, 1>(j, cb, xw, jrows, is_gu ? pjc : nullptr, &pold);
            } else {
                sg_unit_kt<16, 8, 1>(j, cb, xw, jrows, is_gu ? pjc : nullptr, &pold);
            }
        } else {
            __builtin_trap();
        }

        if (is_gu) {
            if (pjc != nullptr) {
                pmid(pold);
            }
            pjc = jc + blk;
            pu = u;
            pblk = blk;
        }
        c = claim();
    }
    if (pjc != nullptr) pflush();

    uint32_t last = 0;
    if (lane == 0) {
        last = (atomicAdd(ctl + 1, 1u) == gridDim.x * 8 - 1) ? 1u : 0u;
    }
    if (__builtin_amdgcn_readfirstlane(__shfl(static_cast<int>(last), 0)) != 0) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const int n_words = 2 + kSgJobWords * nj;
        for (int i = lane; i < n_words; i += 32) {
            ctl[i] = 0u;
        }
        if (lane == 0) lookahead_hold(0u);
    }
}

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
void moe_sg_decode_k5_k8_m4_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    moe_sg_decode_k5_k8_m_impl<false>(gu, dn, ctl, counts);
}

extern "C" __global__ __launch_bounds__(256)
void moe_sg_decode_k5_k8_m8_f32(
    const SgLinJob* __restrict__ gu,
    const SgLinJob* __restrict__ dn,
    uint32_t* __restrict__ ctl,
    const int* __restrict__ counts
) {
    moe_sg_decode_k5_k8_m_impl<true>(gu, dn, ctl, counts);
}

// Batched MoE down WHT128 + svh combine + HC inject across M tokens using `tok_slot_map`.
// Grid: `(D / 128, M, 1)`, Block: `((top_k + 1) * 32, 1, 1)`.
extern "C" __global__ __launch_bounds__(384)
void moe_down_combine_hc_write_m_f32(
    const float* __restrict__ down_part,
    const int* __restrict__ expert_ids_m,
    const float* __restrict__ expert_weights_m,
    const uint16_t* __restrict__ down_svh_all,
    const uint16_t* __restrict__ shared_svh,
    const float* __restrict__ shared_weight_m,
    float* __restrict__ H_m,
    const float* __restrict__ hc_inject_m,
    const int* __restrict__ active_k_opt,
    const int* __restrict__ tok_slot_map,
    int D,
    int S,
    int top_k,
    size_t svh_stride_u16
) {
    const int base = static_cast<int>(blockIdx.x) * 128;
    const int m = static_cast<int>(blockIdx.y);
    if (base >= D) return;

    const int off = base + (threadIdx.x & 31) * 4;
    const int active_k = active_k_opt ? active_k_opt[m] : top_k;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int slot_stride = top_k + 1;
    constexpr float kNorm = 0.088388347648f;

    __shared__ float s_acc[12][128];

    if (w < active_k || w == top_k) {
        const int map_v = tok_slot_map[m * slot_stride + w];
        const int u = map_v >> 8;
        const int r = map_v & 0xFF;
        const size_t p_off = (static_cast<size_t>(u) * 8 + r) * D + off;
        const float4 pv = *reinterpret_cast<const float4*>(down_part + p_off);
        float v[4] = {pv.x, pv.y, pv.z, pv.w};
        wht128_wave32(v);

        float wt;
        const uint16_t* sv_p;
        int dst_slot;
        if (w < active_k) {
            const int ex = expert_ids_m[m * top_k + w];
            wt = expert_weights_m[m * top_k + w];
            sv_p = down_svh_all + static_cast<size_t>(ex) * svh_stride_u16;
            dst_slot = w;
        } else {
            wt = shared_weight_m[m];
            sv_p = shared_svh;
            dst_slot = active_k;
        }
        const uint2 sv = sv_p
            ? *reinterpret_cast<const uint2*>(sv_p + off)
            : make_uint2(0x3C003C00u, 0x3C003C00u);
        s_acc[dst_slot][lane * 4 + 0] = wt * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu));
        s_acc[dst_slot][lane * 4 + 1] = wt * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16));
        s_acc[dst_slot][lane * 4 + 2] = wt * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu));
        s_acc[dst_slot][lane * 4 + 3] = wt * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16));
    }
    __syncthreads();

    if (w == 0) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int s = 0; s <= active_k; ++s) {
            acc0 += s_acc[s][lane * 4 + 0];
            acc1 += s_acc[s][lane * 4 + 1];
            acc2 += s_acc[s][lane * 4 + 2];
            acc3 += s_acc[s][lane * 4 + 3];
        }
        float* h_tok = H_m + static_cast<size_t>(m) * S * D;
        const float* inj_tok = hc_inject_m + static_cast<size_t>(m) * S;
        for (int s = 0; s < S; ++s) {
            const float inj = inj_tok[s];
            float* dst = h_tok + static_cast<size_t>(s) * D + off;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, acc0, cur.x);
            cur.y = __builtin_fmaf(inj, acc1, cur.y);
            cur.z = __builtin_fmaf(inj, acc2, cur.z);
            cur.w = __builtin_fmaf(inj, acc3, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
        }
    }
}

extern "C" __global__ __launch_bounds__(1)
void lookahead_init_k(LookaheadState* s) {
    g_lookahead = s;
}

extern "C" __global__ __launch_bounds__(1)
void lookahead_reset_k(LookaheadState* s, unsigned long long window, unsigned epoch) {
    s->window = window;
    s->progress = 0ull;
    s->next = 0u;
    s->fetched = 0ull;
    __hip_atomic_store(&s->hold, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(&s->active, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ __launch_bounds__(1)
void lookahead_stop_k(LookaheadState* s) {
    __hip_atomic_store(&s->active, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

extern "C" __global__ __launch_bounds__(256)
void lookahead_hold_k(LookaheadState* s, unsigned epoch) {
    __shared__ unsigned slab;
    __shared__ bool stop, skip;
    uint32_t acc = 0u;
    unsigned long long fetched = 0ull;
    unsigned spins = 0u;
    for (;;) {
        if (threadIdx.x == 0) {
            auto p = __hip_atomic_load(&s->progress, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            atomicMax(&s->next, static_cast<unsigned>(p / kLookaheadSlab));
            slab = atomicAdd(&s->next, 1u);
            const auto off = static_cast<unsigned long long>(slab) * kLookaheadSlab;
            do {
                stop = (__hip_atomic_load(&s->active, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != epoch)
                    || off >= s->total;
                p = __hip_atomic_load(&s->progress, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                const bool held = blockIdx.x < __hip_atomic_load(&s->hold, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (stop || (off < p + s->window && !held)) break;
                if (++spins > 2000000u) {
                    stop = true;
                    break;
                }
                __builtin_amdgcn_s_sleep(8);
            } while (true);
            skip = (off + kLookaheadSlab) <= p;
        }
        __syncthreads();
        if (stop) break;
        if (!skip) {
            const auto off = static_cast<unsigned long long>(slab) * kLookaheadSlab;
            const auto left = s->total - off;
            const size_t count = (left < kLookaheadSlab ? left : kLookaheadSlab) / 16u;
            const uint4* ptr = reinterpret_cast<const uint4*>(s->base + off);
#pragma unroll 16
            for (size_t i = threadIdx.x; i < count; i += 256u) {
                const uint4 v = ptr[i];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
            fetched += static_cast<unsigned long long>(count) * 16ull;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&s->fetched, fetched);
    }
    if (acc == 0x9e3779b9u) {
        atomicExch(&g_lookahead_sink, acc);
    }
}



