#include "dequant_tile.hiph"

// Prefill & Grouped-MoE FP16 WMMA Kernels for gfx1151 (Wave32, 0 B scratch).
// Supports ColMajor (0), Front8 (1), Front4x8 (2) EXL3 layouts with fused WHT128 + svh epilogue.

__device__ __forceinline__ uint32_t prefill_load_nt_u32(const uint32_t* p) {
    return *p;
}

__device__ __forceinline__ void store_nt_u32x2_pf(void* ptr, uint2 v) {
#if defined(__AMDGCN__)
    using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
    u32x2_t tmp = {v.x, v.y};
    __builtin_nontemporal_store(tmp, reinterpret_cast<u32x2_t*>(ptr));
#else
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint2 load_nt_u32x2_pf(const void* ptr) {
#if defined(__AMDGCN__)
    using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
    const u32x2_t tmp = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(ptr));
    return make_uint2(tmp[0], tmp[1]);
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint4 load_nt_u32x4_pf(const void* ptr) {
#if defined(__AMDGCN__)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_t tmp = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(ptr));
    return make_uint4(tmp[0], tmp[1], tmp[2], tmp[3]);
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void store_nt_u32x4_pf(void* ptr, uint4 v) {
#if defined(__AMDGCN__)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    u32x4_t tmp = {v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(tmp, reinterpret_cast<u32x4_t*>(ptr));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint32_t prefill_mul1_lo(uint32_t x) {
#if defined(__AMDGCN__)
    uint32_t hi, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1.l, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
    return p;
#else
    return (x & 0xFFFFu) * 0x83DCD12Du;
#endif
}

__device__ __forceinline__ uint32_t prefill_mul1_hi(uint32_t x) {
#if defined(__AMDGCN__)
    uint32_t hi, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[1,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1.h, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
    return p;
#else
    return (x >> 16) * 0x83DCD12Du;
#endif
}

__device__ __forceinline__ __half2 prefill_mul1_hfma(uint32_t p0, uint32_t p1) {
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

__device__ __forceinline__ __half2 prefill_mcg_h2(uint32_t s0, uint32_t s1, int is_mcg) {
    auto eval1 = [&](uint32_t st) -> float {
        st &= 0xFFFFu;
        uint32_t p = is_mcg ? (st * 0xCBAC1FEDu) : (st * 89226354u + 64248484u);
        uint32_t u = (p & 0x8FFF8FFFu) ^ 0x3B603B60u;
        __half h = __float2half_rn(f16_bits_to_f32(static_cast<uint16_t>(u & 0xFFFFu)) +
                                   f16_bits_to_f32(static_cast<uint16_t>(u >> 16)));
        return __half2float(h);
    };
    return __halves2half2(__float2half_rn(eval1(s0)), __float2half_rn(eval1(s1)));
}

__device__ __forceinline__ uint32_t prefill_map_tile(
    uint32_t a,
    uint32_t b,
    uint32_t a_tiles,
    uint32_t b_tiles,
    uint32_t mode,
    uint32_t split_k
) {
    if (mode == 0u) {
        return b * a_tiles + a;
    }
    if (mode == 1u) {
        return ((b >> 3) * a_tiles + a) * 8u + (b & 7u);
    }
    const uint32_t span = a_tiles / split_k;
    const uint32_t s = a / span;
    const uint32_t a2 = a - s * span;
    const uint32_t b_groups = b_tiles >> 3;
    const uint32_t items = split_k * b_groups;
    return ((a2 >> 2) * items + s * b_groups + (b >> 3)) * 32u + ((b & 7u) << 2) + (a2 & 3u);
}

// Decode prefetched K4 mul1 weight pair (w0, w1) into LDS uint16_t[16][LdsStride] at column offset col_off (zero global loads).
template <int LdsStride>
__device__ __forceinline__ void decode_exl3_k4_mul1_regs_to_lds(
    uint32_t w0,
    uint32_t w1,
    int lane,
    uint16_t (*lds_dst)[LdsStride],
    int col_off = 0
) {
    const uint32_t q[4] = {
        __builtin_amdgcn_alignbit(w0, w1, 12),
        __builtin_amdgcn_alignbit(w0, w1, 8),
        __builtin_amdgcn_alignbit(w0, w1, 4),
        w1
    };
    uint32_t p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = prefill_mul1_hi(q[i]);
        p[i + 4] = prefill_mul1_lo(q[i]);
    }
    __half2 P[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
    const int n_lo = lane >> 2;
    const int k_lo = col_off + 2 * (lane & 3);
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][k_lo]) = *reinterpret_cast<const uint32_t*>(&P[0]);
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][8 + k_lo]) = *reinterpret_cast<const uint32_t*>(&P[1]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][k_lo]) = *reinterpret_cast<const uint32_t*>(&P[2]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][8 + k_lo]) = *reinterpret_cast<const uint32_t*>(&P[3]);
}

// Decode prefetched K4 mul1 weight pair (w0, w1) into XOR-swizzled LDS uint16_t[16][64] (zero bank conflicts).
__device__ __forceinline__ void decode_exl3_k4_mul1_regs_to_lds_swiz64(
    uint32_t w0,
    uint32_t w1,
    int lane,
    uint16_t (*lds_dst)[64],
    int sub
) {
    const uint32_t q[4] = {
        __builtin_amdgcn_alignbit(w0, w1, 12),
        __builtin_amdgcn_alignbit(w0, w1, 8),
        __builtin_amdgcn_alignbit(w0, w1, 4),
        w1
    };
    uint32_t p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = prefill_mul1_hi(q[i]);
        p[i + 4] = prefill_mul1_lo(q[i]);
    }
    __half2 P[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
    const int n_lo = lane >> 2;
    const int sw_off = (sub ^ (n_lo & 3)) * 16 + 2 * (lane & 3);
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][sw_off]) = *reinterpret_cast<const uint32_t*>(&P[0]);
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][sw_off + 8]) = *reinterpret_cast<const uint32_t*>(&P[1]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][sw_off]) = *reinterpret_cast<const uint32_t*>(&P[2]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][sw_off + 8]) = *reinterpret_cast<const uint32_t*>(&P[3]);
}

// Decode prefetched K4 mul1 weight pair (w0, w1) into XOR-swizzled LDS uint16_t[16][32] at col_off (zero bank conflicts).
__device__ __forceinline__ void decode_exl3_k4_mul1_regs_to_lds_swiz32(
    uint32_t w0,
    uint32_t w1,
    int lane,
    uint16_t (*lds_dst)[32],
    int col_off
) {
    const uint32_t q[4] = {
        __builtin_amdgcn_alignbit(w0, w1, 12),
        __builtin_amdgcn_alignbit(w0, w1, 8),
        __builtin_amdgcn_alignbit(w0, w1, 4),
        w1
    };
    uint32_t p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = prefill_mul1_hi(q[i]);
        p[i + 4] = prefill_mul1_lo(q[i]);
    }
    __half2 P[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
    const int n_lo = lane >> 2;
    const int x_sh = ((n_lo >> 1) & 3) << 3;
    const int k2 = 2 * (lane & 3);
    const int c0 = (col_off ^ x_sh) + k2;
    const int c8 = ((col_off + 8) ^ x_sh) + k2;
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][c0]) = *reinterpret_cast<const uint32_t*>(&P[0]);
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][c8]) = *reinterpret_cast<const uint32_t*>(&P[1]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][c0]) = *reinterpret_cast<const uint32_t*>(&P[2]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][c8]) = *reinterpret_cast<const uint32_t*>(&P[3]);
}

__device__ __forceinline__ void decode_exl3_k4_mul1_raw_to_lds_swiz32(
    uint32_t w1,
    int lane,
    uint16_t (*lds_dst)[32],
    int col_off
) {
    const uint32_t w0 = __shfl(w1, static_cast<int>((lane + 31u) & 31u), 32);
    decode_exl3_k4_mul1_regs_to_lds_swiz32(w0, w1, lane, lds_dst, col_off);
}

__device__ __forceinline__ void decode_exl3_k4_mul1_raw_to_lds_24(
    uint32_t w1,
    int lane,
    uint16_t (*lds_dst)[24]
) {
    const uint32_t w0 = __shfl(w1, static_cast<int>((lane + 31u) & 31u), 32);
    decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, lds_dst, 0);
}

__device__ __forceinline__ f16x16 load_b16_lds_24(const uint16_t (*mat)[24], int row) {
    const uint4 lo = *reinterpret_cast<const uint4*>(&mat[row][0]);
    const uint4 hi = *reinterpret_cast<const uint4*>(&mat[row][8]);
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    f16x16 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t l16 = static_cast<uint16_t>(w[i] & 0xFFFFu);
        const uint16_t h16 = static_cast<uint16_t>(w[i] >> 16);
        out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&l16);
        out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&h16);
    }
    return out;
}

__device__ __forceinline__ f16x16 load_swiz32_lds(const uint16_t (*mat)[32], int row, int col_off) {
    const int x_sh = ((row >> 1) & 3) << 3;
    const uint4 lo = *reinterpret_cast<const uint4*>(&mat[row][col_off ^ x_sh]);
    const uint4 hi = *reinterpret_cast<const uint4*>(&mat[row][(col_off + 8) ^ x_sh]);
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    f16x16 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t l16 = static_cast<uint16_t>(w[i] & 0xFFFFu);
        const uint16_t h16 = static_cast<uint16_t>(w[i] >> 16);
        out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&l16);
        out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&h16);
    }
    return out;
}

// Decode one 16x16 EXL3 tile (1 wave = 32 lanes) directly into LDS row-major uint16_t[16][LdsStride] (fp16 bits) at col_off.
template <int LdsStride>
__device__ __forceinline__ void decode_exl3_tile_to_lds(
    const uint32_t* __restrict__ trellis_packed,
    uint32_t tile_idx,
    int k2,
    int cb_id,
    int lane,
    uint16_t (*lds_dst)[LdsStride],
    int col_off = 0
) {
    if (k2 == 8 && cb_id == 0) {
        const uint32_t* tile = trellis_packed + static_cast<size_t>(tile_idx) * 32u;
        const uint32_t w0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        const uint32_t w1 = prefill_load_nt_u32(tile + lane);
        decode_exl3_k4_mul1_regs_to_lds<LdsStride>(w0, w1, lane, lds_dst, col_off);
        return;
    }
    __half2 P[4];
        const int n_words = 4 * k2;
        const int k_floor = k2 >> 1;
        const int k_odd = k2 & 1;
        const int e0 = (8 * lane + 1) * k_floor + (k_odd ? (4 * lane) : 0);
        const int s = e0 - 16;
        const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
        const int d0 = ((dw % n_words) + n_words) % n_words;
        const int d1 = (d0 + 1 < n_words) ? (d0 + 1) : (d0 + 1 - n_words);
        const int d2 = (d0 + 2 < n_words) ? (d0 + 2) : (d0 + 2 - n_words);
        const uint32_t sh = 32u - static_cast<uint32_t>(s - (dw << 5));

        const uint32_t* tile = trellis_packed + static_cast<size_t>(tile_idx) * n_words;
        const uint32_t w0 = prefill_load_nt_u32(tile + d0);
        const uint32_t w1 = prefill_load_nt_u32(tile + d1);
        const uint32_t w2 = (k2 > 8) ? prefill_load_nt_u32(tile + d2) : 0u;

        const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, sh);
        const uint32_t a2 = (!k_odd && k_floor >= 7) ? __builtin_amdgcn_alignbit(w2, 0u, sh) : 0u;

        uint32_t st[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int end = j * k_floor + (k_odd ? ((j + 1) >> 1) : 0) + 16;
            if (cb_id == 0 && j == 0) {
                st[0] = a0;
            } else if (end <= 32) {
                st[j] = a0 >> (32 - end);
            } else if (end <= 64) {
                st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
            } else {
                st[j] = __builtin_amdgcn_alignbit(a1, a2, 96 - end);
            }
        }

        if (cb_id == 0) {
            uint32_t p[8];
            p[0] = prefill_mul1_hi(st[0]);
#pragma unroll
            for (int j = 1; j < 8; ++j) p[j] = prefill_mul1_lo(st[j]);
#pragma unroll
            for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
        } else if (cb_id == 1) {
            uint32_t p[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) p[j] = __umul24(st[j] & 0xFFFFu, 0x00DCD12Du);
#pragma unroll
            for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
        } else {
            const int is_mcg = (cb_id == 2);
#pragma unroll
            for (int i = 0; i < 4; ++i) P[i] = prefill_mcg_h2(st[2 * i], st[2 * i + 1], is_mcg);
        }

    if (cb_id != 1) {
        const int n_lo = lane >> 2;
        const int k_lo = col_off + 2 * (lane & 3);
        *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][k_lo]) = *reinterpret_cast<const uint32_t*>(&P[0]);
        *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][8 + k_lo]) = *reinterpret_cast<const uint32_t*>(&P[1]);
        *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][k_lo]) = *reinterpret_cast<const uint32_t*>(&P[2]);
        *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][8 + k_lo]) = *reinterpret_cast<const uint32_t*>(&P[3]);
    } else {
        const int n_loc = lane & 15;
        const int k0 = col_off + (lane >> 4) * 8;
        *reinterpret_cast<uint32_t*>(&lds_dst[n_loc][k0 + 0]) = *reinterpret_cast<const uint32_t*>(&P[0]);
        *reinterpret_cast<uint32_t*>(&lds_dst[n_loc][k0 + 2]) = *reinterpret_cast<const uint32_t*>(&P[1]);
        *reinterpret_cast<uint32_t*>(&lds_dst[n_loc][k0 + 4]) = *reinterpret_cast<const uint32_t*>(&P[2]);
        *reinterpret_cast<uint32_t*>(&lds_dst[n_loc][k0 + 6]) = *reinterpret_cast<const uint32_t*>(&P[3]);
    }
}

template <int K2>
__device__ __forceinline__ void decode_exl3_mul1_kt_regs_to_lds_swiz32(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t sh,
    int lane,
    uint16_t (*lds_dst)[32],
    int col_off
) {
    constexpr int k_floor = K2 >> 1;
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, sh);
    const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, sh);
    const uint32_t a2 = (k_floor >= 7) ? __builtin_amdgcn_alignbit(w2, 0u, sh) : 0u;

    uint32_t st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int end = j * k_floor + 16;
        if (j == 0) {
            st[0] = a0;
        } else if (end <= 32) {
            st[j] = a0 >> (32 - end);
        } else if (end <= 64) {
            st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
        } else {
            st[j] = __builtin_amdgcn_alignbit(a1, a2, 96 - end);
        }
    }

    uint32_t p[8];
    p[0] = prefill_mul1_hi(st[0]);
#pragma unroll
    for (int j = 1; j < 8; ++j) {
        p[j] = prefill_mul1_lo(st[j]);
    }
    __half2 P[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
    }
    const int n_lo = lane >> 2;
    const int x_sh = ((n_lo >> 1) & 3) << 3;
    const int k2_off = 2 * (lane & 3);
    const int c0 = (col_off ^ x_sh) + k2_off;
    const int c8 = ((col_off + 8) ^ x_sh) + k2_off;
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][c0]) = *reinterpret_cast<const uint32_t*>(&P[0]);
    *reinterpret_cast<uint32_t*>(&lds_dst[n_lo][c8]) = *reinterpret_cast<const uint32_t*>(&P[1]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][c0]) = *reinterpret_cast<const uint32_t*>(&P[2]);
    *reinterpret_cast<uint32_t*>(&lds_dst[8 + n_lo][c8]) = *reinterpret_cast<const uint32_t*>(&P[3]);
}

__device__ __forceinline__ void decode_exl3_mul1_regs_to_lds_swiz32(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    int k2,
    uint32_t sh,
    int lane,
    uint16_t (*lds_dst)[32],
    int col_off
) {
    if (k2 == 10) {
        decode_exl3_mul1_kt_regs_to_lds_swiz32<10>(w0, w1, w2, sh, lane, lds_dst, col_off);
    } else if (k2 == 12) {
        decode_exl3_mul1_kt_regs_to_lds_swiz32<12>(w0, w1, w2, sh, lane, lds_dst, col_off);
    } else if (k2 == 16) {
        decode_exl3_mul1_kt_regs_to_lds_swiz32<16>(w0, w1, w2, sh, lane, lds_dst, col_off);
    } else if (k2 == 8) {
        decode_exl3_k4_mul1_regs_to_lds_swiz32(w0, w1, lane, lds_dst, col_off);
    } else if (k2 == 6) {
        decode_exl3_mul1_kt_regs_to_lds_swiz32<6>(w0, w1, w2, sh, lane, lds_dst, col_off);
    } else if (k2 == 14) {
        decode_exl3_mul1_kt_regs_to_lds_swiz32<14>(w0, w1, w2, sh, lane, lds_dst, col_off);
    } else if (k2 == 4) {
        decode_exl3_mul1_kt_regs_to_lds_swiz32<4>(w0, w1, w2, sh, lane, lds_dst, col_off);
    } else {
        __builtin_trap();
    }
}

// Decode prefetched K4 mul1 weight pair (w0, w1) directly into wave32 WMMA B fragment (0 LDS, 16x __shfl).
__device__ __forceinline__ f16x16 decode_exl3_k4_mul1_to_bf(
    uint32_t w0,
    uint32_t w1,
    int lane
) {
    const uint32_t q[4] = {
        __builtin_amdgcn_alignbit(w0, w1, 12),
        __builtin_amdgcn_alignbit(w0, w1, 8),
        __builtin_amdgcn_alignbit(w0, w1, 4),
        w1
    };
    uint32_t p[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = prefill_mul1_hi(q[i]);
        p[i + 4] = prefill_mul1_lo(q[i]);
    }
    __half2 P[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);

    f16x16 bf;
    uint32_t* bp = reinterpret_cast<uint32_t*>(&bf);
    const uint32_t v0 = *reinterpret_cast<const uint32_t*>(&P[0]);
    const uint32_t v1 = *reinterpret_cast<const uint32_t*>(&P[1]);
    const uint32_t v2 = *reinterpret_cast<const uint32_t*>(&P[2]);
    const uint32_t v3 = *reinterpret_cast<const uint32_t*>(&P[3]);
#pragma unroll
    for (int q_i = 0; q_i < 4; ++q_i) {
        const int src = 4 * (lane & 7) + q_i;
        const uint32_t lo0 = __shfl(v0, src, 32), hi0 = __shfl(v2, src, 32);
        const uint32_t lo1 = __shfl(v1, src, 32), hi1 = __shfl(v3, src, 32);
        bp[q_i]     = (lane & 8) ? hi0 : lo0;
        bp[q_i + 4] = (lane & 8) ? hi1 : lo1;
    }
    return bf;
}

// Decode one 16x16 EXL3 tile (1 wave = 32 lanes) directly into wave32 WMMA B fragment (0 LDS).
__device__ __forceinline__ f16x16 decode_exl3_tile_to_bf(
    const uint32_t* __restrict__ trellis_packed,
    uint32_t tile_idx,
    int k2,
    int cb_id,
    int lane
) {
    if (k2 == 8 && cb_id == 0) {
        const uint32_t* tile = trellis_packed + static_cast<size_t>(tile_idx) * 32u;
        const uint32_t w0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        const uint32_t w1 = prefill_load_nt_u32(tile + lane);
        return decode_exl3_k4_mul1_to_bf(w0, w1, lane);
    }

    __half2 P[4];
    const int n_words = 4 * k2;
    const int k_floor = k2 >> 1;
    const int k_odd = k2 & 1;
    const int e0 = (8 * lane + 1) * k_floor + (k_odd ? (4 * lane) : 0);
    const int s = e0 - 16;
    const int dw = (s - 1 >= 0) ? ((s - 1) >> 5) : -((32 - s) >> 5);
    const int d0 = ((dw % n_words) + n_words) % n_words;
    const int d1 = (d0 + 1 < n_words) ? (d0 + 1) : (d0 + 1 - n_words);
    const int d2 = (d0 + 2 < n_words) ? (d0 + 2) : (d0 + 2 - n_words);
    const uint32_t sh = 32u - static_cast<uint32_t>(s - (dw << 5));

    const uint32_t* tile = trellis_packed + static_cast<size_t>(tile_idx) * n_words;
    const uint32_t w0 = prefill_load_nt_u32(tile + d0);
    const uint32_t w1 = prefill_load_nt_u32(tile + d1);
    const uint32_t w2 = (k2 > 8) ? prefill_load_nt_u32(tile + d2) : 0u;

    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, sh);
    const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, sh);
    const uint32_t a2 = (!k_odd && k_floor >= 7) ? __builtin_amdgcn_alignbit(w2, 0u, sh) : 0u;

    uint32_t st[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int end = j * k_floor + (k_odd ? ((j + 1) >> 1) : 0) + 16;
        if (cb_id == 0 && j == 0) {
            st[0] = a0;
        } else if (end <= 32) {
            st[j] = a0 >> (32 - end);
        } else if (end <= 64) {
            st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
        } else {
            st[j] = __builtin_amdgcn_alignbit(a1, a2, 96 - end);
        }
    }

    if (cb_id == 0) {
        uint32_t p[8];
        p[0] = prefill_mul1_hi(st[0]);
#pragma unroll
        for (int j = 1; j < 8; ++j) p[j] = prefill_mul1_lo(st[j]);
#pragma unroll
        for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
    } else if (cb_id == 1) {
        uint32_t p[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) p[j] = __umul24(st[j] & 0xFFFFu, 0x00DCD12Du);
#pragma unroll
        for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
    } else {
        const int is_mcg = (cb_id == 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) P[i] = prefill_mcg_h2(st[2 * i], st[2 * i + 1], is_mcg);
    }

    f16x16 bf;
    uint32_t* bp = reinterpret_cast<uint32_t*>(&bf);
    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&P[0]);
    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&P[1]);
    const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&P[2]);
    const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&P[3]);
    if (cb_id != 1) {
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int src = 4 * (lane & 7) + q_i;
            const uint32_t lo0 = __shfl(p0, src, 32), hi0 = __shfl(p2, src, 32);
            const uint32_t lo1 = __shfl(p1, src, 32), hi1 = __shfl(p3, src, 32);
            bp[q_i]     = (lane & 8) ? hi0 : lo0;
            bp[q_i + 4] = (lane & 8) ? hi1 : lo1;
        }
    } else {
        const bool hi = (lane >= 16);
        const uint32_t x0 = __shfl_xor(p0, 16, 32);
        const uint32_t x1 = __shfl_xor(p1, 16, 32);
        const uint32_t x2 = __shfl_xor(p2, 16, 32);
        const uint32_t x3 = __shfl_xor(p3, 16, 32);
        bp[0] = hi ? x0 : p0;
        bp[1] = hi ? x1 : p1;
        bp[2] = hi ? x2 : p2;
        bp[3] = hi ? x3 : p3;
        bp[4] = hi ? p0 : x0;
        bp[5] = hi ? p1 : x1;
        bp[6] = hi ? p2 : x2;
        bp[7] = hi ? p3 : x3;
    }
    return bf;
}

__device__ __forceinline__ void hc_inject_pack_f16_ss(
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    float4 yv,
    int gm,
    int M,
    int hidden,
    int off,
    int hc_streams,
    int lane
) {
    float* h_tok = hc_h + static_cast<size_t>(gm) * hc_streams * hidden;
    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    for (int s = 0; s < hc_streams; ++s) {
        const float inj = inj_tok[s];
        float* dst = h_tok + static_cast<size_t>(s) * hidden + off;
        float4 cur = *reinterpret_cast<const float4*>(dst);
        cur.x = __builtin_fmaf(inj, yv.x, cur.x);
        cur.y = __builtin_fmaf(inj, yv.y, cur.y);
        cur.z = __builtin_fmaf(inj, yv.z, cur.z);
        cur.w = __builtin_fmaf(inj, yv.w, cur.w);
        *reinterpret_cast<float4*>(dst) = cur;
        if (hc_hi_f16_opt && hc_ss_opt) {
            const __half hi0 = __float2half_rn(cur.x);
            const __half hi1 = __float2half_rn(cur.y);
            const __half hi2 = __float2half_rn(cur.z);
            const __half hi3 = __float2half_rn(cur.w);
            const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + off;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(hc_hi_f16_opt) + hi_off) = make_uint2(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
            );
            float sq = __builtin_fmaf(cur.x, cur.x, 0.0f);
            sq = __builtin_fmaf(cur.y, cur.y, sq);
            sq = __builtin_fmaf(cur.z, cur.z, sq);
            sq = __builtin_fmaf(cur.w, cur.w, sq);
            sq = wave_sum_f32(sq);
            if (lane == 0) {
                atomicAdd(&hc_ss_opt[static_cast<size_t>(gm) * hc_streams + s], sq);
            }
        }
    }
}

__device__ __forceinline__ void hc_inject_hf16_ss(
    __half* __restrict__ hc_hi_f16,
    const float* __restrict__ hc_inj,
    float* __restrict__ hc_ss_opt,
    float4 yv,
    int gm,
    int M,
    int hidden,
    int off,
    int hc_streams,
    int lane
) {
    uint16_t* hi_u16 = reinterpret_cast<uint16_t*>(hc_hi_f16);
    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    for (int s = 0; s < hc_streams; ++s) {
        const float inj = inj_tok[s];
        const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + off;
        const uint2 cu = *reinterpret_cast<const uint2*>(hi_u16 + hi_off);
        float4 cur;
        cur.x = __builtin_fmaf(inj, yv.x, f16_bits_to_f32(cu.x & 0xFFFFu));
        cur.y = __builtin_fmaf(inj, yv.y, f16_bits_to_f32(cu.x >> 16));
        cur.z = __builtin_fmaf(inj, yv.z, f16_bits_to_f32(cu.y & 0xFFFFu));
        cur.w = __builtin_fmaf(inj, yv.w, f16_bits_to_f32(cu.y >> 16));
        const __half hi0 = __float2half_rn(cur.x);
        const __half hi1 = __float2half_rn(cur.y);
        const __half hi2 = __float2half_rn(cur.z);
        const __half hi3 = __float2half_rn(cur.w);
        *reinterpret_cast<uint2*>(hi_u16 + hi_off) = make_uint2(
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
        );
        if (hc_ss_opt) {
            float sq = __builtin_fmaf(cur.x, cur.x, 0.0f);
            sq = __builtin_fmaf(cur.y, cur.y, sq);
            sq = __builtin_fmaf(cur.z, cur.z, sq);
            sq = __builtin_fmaf(cur.w, cur.w, sq);
            sq = wave_sum_f32(sq);
            if (lane == 0) {
                atomicAdd(&hc_ss_opt[static_cast<size_t>(gm) * hc_streams + s], sq);
            }
        }
    }
}

__device__ __forceinline__ void hc_inject_hf16_part_ss(
    __half* __restrict__ hc_hi_f16,
    const float* __restrict__ hc_inj,
    float* __restrict__ hc_ss_part_opt,
    float4 yv,
    int gm,
    int M,
    int hidden,
    int off,
    int n_blk,
    int n_nblks,
    int hc_streams,
    int lane
) {
    uint16_t* hi_u16 = reinterpret_cast<uint16_t*>(hc_hi_f16);
    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    for (int s = 0; s < hc_streams; ++s) {
        const float inj = inj_tok[s];
        const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + off;
        const uint2 cu = *reinterpret_cast<const uint2*>(hi_u16 + hi_off);
        float4 cur;
        cur.x = __builtin_fmaf(inj, yv.x, f16_bits_to_f32(cu.x & 0xFFFFu));
        cur.y = __builtin_fmaf(inj, yv.y, f16_bits_to_f32(cu.x >> 16));
        cur.z = __builtin_fmaf(inj, yv.z, f16_bits_to_f32(cu.y & 0xFFFFu));
        cur.w = __builtin_fmaf(inj, yv.w, f16_bits_to_f32(cu.y >> 16));
        const __half hi0 = __float2half_rn(cur.x);
        const __half hi1 = __float2half_rn(cur.y);
        const __half hi2 = __float2half_rn(cur.z);
        const __half hi3 = __float2half_rn(cur.w);
        *reinterpret_cast<uint2*>(hi_u16 + hi_off) = make_uint2(
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
        );
        if (hc_ss_part_opt) {
            float sq = __builtin_fmaf(cur.x, cur.x, 0.0f);
            sq = __builtin_fmaf(cur.y, cur.y, sq);
            sq = __builtin_fmaf(cur.z, cur.z, sq);
            sq = __builtin_fmaf(cur.w, cur.w, sq);
            sq = wave_sum_f32(sq);
            if (lane == 0) {
                hc_ss_part_opt[(static_cast<size_t>(gm) * hc_streams + s) * n_nblks + n_blk] = sq;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_ss_reduce_nblks_k(
    const float* __restrict__ part,
    float* __restrict__ hc_ss,
    int M,
    int S,
    int n_nblks
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= M * S) return;
    float tot = 0.0f;
    for (int b = 0; b < n_nblks; ++b) {
        tot += part[static_cast<size_t>(idx) * n_nblks + b];
    }
    hc_ss[idx] = tot;
}

__device__ __forceinline__ void wmma_epilogue_wht128_store(
    float* __restrict__ lds_ep_row, // [128]
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int gm,
    int out_dim,
    int n_col0,
    int hc_streams,
    int lane,
    int M = 0,
    __half* __restrict__ hc_hi_f16_opt = nullptr,
    float* __restrict__ hc_ss_opt = nullptr
) {
    const int off = n_col0 + lane * 4;
    if (off >= out_dim) return;
    const float4 pv = *reinterpret_cast<const float4*>(lds_ep_row + lane * 4);
    float v[4] = {pv.x, pv.y, pv.z, pv.w};
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = svh
        ? *reinterpret_cast<const uint2*>(svh + off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float4 yv = make_float4(
        v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
        v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
        v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
        v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
    );
    if (hc_h != nullptr) {
        hc_inject_pack_f16_ss(hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, yv, gm, M, out_dim, off, hc_streams, lane);
    } else {
        *reinterpret_cast<float4*>(y_out + static_cast<size_t>(gm) * out_dim + off) = yv;
    }
}

// Fast Hadamard-128 input prepare across `M` tokens (4 waves x 1 token/wave = 4 tokens/block).
// Grid: `(in_dim / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void hadamard128_in_prefill_f16(
    const float* __restrict__ src,
    const float* __restrict__ z_gate_opt,
    const uint16_t* __restrict__ suh,
    __half* __restrict__ dst,
    int in_dim,
    int M
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int c0 = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (m >= M || c0 >= in_dim) return;

    const size_t x_off = static_cast<size_t>(m) * in_dim + c0;
    float4 xv = *reinterpret_cast<const float4*>(src + x_off);
    if (z_gate_opt) {
        const float4 zv = *reinterpret_cast<const float4*>(z_gate_opt + x_off);
        xv.x /= (1.0f + expf(-zv.x));
        xv.y /= (1.0f + expf(-zv.y));
        xv.z /= (1.0f + expf(-zv.z));
        xv.w /= (1.0f + expf(-zv.w));
    }
    const __half2 x01 = __halves2half2(__float2half_rn(xv.x), __float2half_rn(xv.y));
    const __half2 x23 = __halves2half2(__float2half_rn(xv.z), __float2half_rn(xv.w));
    float v[4] = {
        __half2float(__low2half(x01)), __half2float(__high2half(x01)),
        __half2float(__low2half(x23)), __half2float(__high2half(x23))
    };
    if (suh) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh + c0);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
        const __half2 p01 = __hmul2(x01, s01);
        const __half2 p23 = __hmul2(x23, s23);
        v[0] = __half2float(__low2half(p01));
        v[1] = __half2float(__high2half(p01));
        v[2] = __half2float(__low2half(p23));
        v[3] = __half2float(__high2half(p23));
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

__device__ __forceinline__ uint2 hadamard128_suh_eval_u2(
    const __half2 x01,
    const __half2 x23,
    const uint16_t* __restrict__ suh,
    int c0
) {
    float v[4];
    if (suh) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh + c0);
        const __half2 p01 = __hmul2(x01, *reinterpret_cast<const __half2*>(&sv.x));
        const __half2 p23 = __hmul2(x23, *reinterpret_cast<const __half2*>(&sv.y));
        v[0] = __half2float(__low2half(p01));
        v[1] = __half2float(__high2half(p01));
        v[2] = __half2float(__low2half(p23));
        v[3] = __half2float(__high2half(p23));
    } else {
        v[0] = __half2float(__low2half(x01));
        v[1] = __half2float(__high2half(x01));
        v[2] = __half2float(__low2half(x23));
        v[3] = __half2float(__high2half(x23));
    }
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
    const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
    return make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23)
    );
}

__device__ __forceinline__ void hadamard128_flush_packed8(
    uint16_t (*s_pk)[136],
    __half* __restrict__ dst_packed,
    int bx,
    int m0,
    int stride_rows,
    int wave,
    int lane
) {
    lds_sync();
    const int rr = lane >> 2;
    const int c4 = (lane & 3) * 4;
    if (m0 + rr < stride_rows) {
        const size_t pk_off = (static_cast<size_t>(bx * 8 + wave) * stride_rows + m0 + rr) * 16u + c4;
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dst_packed) + pk_off) =
            *reinterpret_cast<const uint2*>(&s_pk[rr][wave * 16 + c4]);
    }
    lds_sync();
}

// Fast Hadamard-128 input prepare into coalesced PACKED_X `[in_dim/16, M, 16]` FP16.
// Grid: `(in_dim / 128, M.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hadamard128_in_packed_f16_k(
    const float* __restrict__ src,
    const float* __restrict__ z_gate_opt,
    const uint16_t* __restrict__ suh,
    __half* __restrict__ dst_packed,
    int in_dim,
    int M
) {
    __shared__ uint16_t s_pk[8][136];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    const int m = m0 + wave;
    const int c0 = bx * 128 + lane * 4;
    if (bx * 128 >= in_dim || m0 >= M) return;

    if (m < M) {
        const size_t x_off = static_cast<size_t>(m) * in_dim + c0;
        float4 xv = *reinterpret_cast<const float4*>(src + x_off);
        if (z_gate_opt) {
            const float4 zv = *reinterpret_cast<const float4*>(z_gate_opt + x_off);
            xv.x /= (1.0f + expf(-zv.x));
            xv.y /= (1.0f + expf(-zv.y));
            xv.z /= (1.0f + expf(-zv.z));
            xv.w /= (1.0f + expf(-zv.w));
        }
        const __half2 x01 = __halves2half2(__float2half_rn(xv.x), __float2half_rn(xv.y));
        const __half2 x23 = __halves2half2(__float2half_rn(xv.z), __float2half_rn(xv.w));
        *reinterpret_cast<uint2*>(&s_pk[wave][lane * 4]) = hadamard128_suh_eval_u2(x01, x23, suh, c0);
    }
    hadamard128_flush_packed8(s_pk, dst_packed, bx, m0, M, wave, lane);
}

// 2-output Hadamard-128 input prepare reading `__half` source once (`pack_mask` bits 0/1 write coalesced PACKED_X).
// Grid: `(in_dim / 128, M.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hadamard128_in2_f16_k(
    const __half* __restrict__ src_f16,
    const uint16_t* __restrict__ suh0,
    const uint16_t* __restrict__ suh1,
    __half* __restrict__ dst0,
    __half* __restrict__ dst1,
    int in_dim,
    int M,
    int pack_mask
) {
    __shared__ uint16_t s_pk[8][136];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    const int m = m0 + wave;
    const int c0 = bx * 128 + lane * 4;
    if (bx * 128 >= in_dim || m0 >= M) return;

    const bool valid = (m < M);
    const size_t x_off = valid ? (static_cast<size_t>(m) * in_dim + c0) : 0u;
    const uint2 xv = valid
        ? *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(src_f16) + x_off)
        : make_uint2(0u, 0u);
    const __half2 x01 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 x23 = *reinterpret_cast<const __half2*>(&xv.y);

    const uint16_t* suhs[2] = {suh0, suh1};
    __half* dsts[2] = {dst0, dst1};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint2 out_u2 = valid ? hadamard128_suh_eval_u2(x01, x23, suhs[i], c0) : make_uint2(0u, 0u);
        if (pack_mask & (1 << i)) {
            if (valid) *reinterpret_cast<uint2*>(&s_pk[wave][lane * 4]) = out_u2;
            hadamard128_flush_packed8(s_pk, dsts[i], bx, m0, M, wave, lane);
        } else if (valid) {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dsts[i]) + x_off) = out_u2;
        }
    }
}

// 4-output Hadamard-128 input prepare reading `__half` source once (`pack_mask` bits 0..3 write coalesced PACKED_X).
// Grid: `(in_dim / 128, M.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hadamard128_in4_f16_k(
    const __half* __restrict__ src_f16,
    const uint16_t* __restrict__ suh0,
    const uint16_t* __restrict__ suh1,
    const uint16_t* __restrict__ suh2,
    const uint16_t* __restrict__ suh3,
    __half* __restrict__ dst0,
    __half* __restrict__ dst1,
    __half* __restrict__ dst2,
    __half* __restrict__ dst3,
    int in_dim,
    int M,
    int pack_mask
) {
    __shared__ uint16_t s_pk[8][136];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    const int m = m0 + wave;
    const int c0 = bx * 128 + lane * 4;
    if (bx * 128 >= in_dim || m0 >= M) return;

    const bool valid = (m < M);
    const size_t x_off = valid ? (static_cast<size_t>(m) * in_dim + c0) : 0u;
    const uint2 xv = valid
        ? *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(src_f16) + x_off)
        : make_uint2(0u, 0u);
    const __half2 x01 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 x23 = *reinterpret_cast<const __half2*>(&xv.y);

    const uint16_t* suhs[4] = {suh0, suh1, suh2, suh3};
    __half* dsts[4] = {dst0, dst1, dst2, dst3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint2 out_u2 = valid ? hadamard128_suh_eval_u2(x01, x23, suhs[i], c0) : make_uint2(0u, 0u);
        if (pack_mask & (1 << i)) {
            if (valid) *reinterpret_cast<uint2*>(&s_pk[wave][lane * 4]) = out_u2;
            hadamard128_flush_packed8(s_pk, dsts[i], bx, m0, M, wave, lane);
        } else if (valid) {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dsts[i]) + x_off) = out_u2;
        }
    }
}

// 64x128x16 EXL3 FP16 WMMA Prefill GEMM with fused WHT128 + svh + optional HC inject.
// Grid: `(M.div_ceil(64), out_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_dense_f32(
    const uint32_t* __restrict__ trellis,
    const __half* __restrict__ xh_f16,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k,
    int hc_streams
) {
    __shared__ union {
        struct {
            uint16_t a[64][72];
            uint16_t b[2][128][24];
        } tile;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2;  // 0..1 (32 rows/wave)
    const int w_n = wave & 3;   // 0..3 (32 cols/wave)

    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int n_blk0 = static_cast<int>(blockIdx.y) * 8;
    const int n_col0 = n_blk0 * 16;
    if (m_base >= M || n_col0 >= out_dim) return;

    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);

    f32x8 acc[2][2] = {};
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(xh_f16);

    for (uint32_t a0 = 0; a0 < a_tiles; a0 += 4) {
        if (a0 > 0) __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            const int gm = m_base + r;
            const uint32_t col = a0 * 16u + static_cast<uint32_t>(c8);
            const uint4 val = (gm < M && col < static_cast<uint32_t>(in_dim))
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(gm) * in_dim + col)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s.tile.a[r][c8]) = val;
        }
        for (uint32_t kk = 0; kk < 4 && (a0 + kk) < a_tiles; ++kk) {
            const uint32_t a = a0 + kk;
            const int buf = static_cast<int>(kk & 1u);
            // Wave `wave` decodes EXL3 tile (a, n_blk0 + wave).
            const uint32_t t_idx = prefill_map_tile(
                a,
                static_cast<uint32_t>(n_blk0 + wave),
                a_tiles,
                b_tiles,
                static_cast<uint32_t>(mode),
                static_cast<uint32_t>(split_k)
            );
            decode_exl3_tile_to_lds<24>(trellis, t_idx, k2, cb_id, lane, &s.tile.b[buf][wave * 16]);
            __syncthreads();

            const int r16 = lane & 15;
            const f16x16 af0 = load_f16x16_lds(&s.tile.a[w_m * 32 + r16][kk * 16u]);
            const f16x16 af1 = load_f16x16_lds(&s.tile.a[w_m * 32 + 16 + r16][kk * 16u]);
            const f16x16 bf0 = load_f16x16_lds(&s.tile.b[buf][w_n * 32 + r16][0]);
            const f16x16 bf1 = load_f16x16_lds(&s.tile.b[buf][w_n * 32 + 16 + r16][0]);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
#endif
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    for (int slice = 0; slice < 4; ++slice) {
        const int row0 = slice * 16;
        if (m_base + row0 >= M) break;
        __syncthreads();
        if (w_m == (slice >> 1)) {
            const int mt = slice & 1;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + half_lane;
                if (mt == 0) {
                    s.ep[r][w_n * 32 + n_in16] = acc[0][0][e];
                    s.ep[r][w_n * 32 + 16 + n_in16] = acc[0][1][e];
                } else {
                    s.ep[r][w_n * 32 + n_in16] = acc[1][0][e];
                    s.ep[r][w_n * 32 + 16 + n_in16] = acc[1][1][e];
                }
            }
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + wave;
            const int gm = m_base + row0 + r;
            if (gm < M) {
                wmma_epilogue_wht128_store(
                    s.ep[r], svh, y_out, hc_h, hc_inj, gm, out_dim, n_col0, hc_streams, lane
                );
            }
        }
    }
}

// Fast 16x128x16 EXL3 FP16 WMMA kernel for M <= 16 (verify M=5..16 dense projections).
// Grid: `(out_dim / 128, 1, 1)`, Block: `(256, 1, 1)` (8 waves x 1 16x16 tile -> 8 acc VGPRs).
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_m16_f32(
    const uint32_t* __restrict__ trellis,
    const __half* __restrict__ xh_f16,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k,
    int hc_streams
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t a[16][136];    // 4,352 B (K=128 = 8 K16 tiles, 4-bank skew)
            alignas(16) uint16_t b[8][16][24];  // 6,144 B (per-wave private 16x16 B tile)
        } tile;                                 // 10,496 B total
        float ep[16][132];                      // 8,448 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (n_col0 >= out_dim || m0 >= M) return;

    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const bool is_front8 = (mode == 1 && split_k == 1);
    const uint32_t* const w_front8_base =
        trellis + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w1 = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(mode), static_cast<uint32_t>(split_k)
        );
        return prefill_load_nt_u32(trellis + static_cast<size_t>(t_idx) * 32u + lane);
    };

    f32x8 acc = {};
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(xh_f16);
    const bool fast_k4 = (k2 == 8 && cb_id == 0);
    const int a_r = tid >> 4;
    const int a_c8 = (tid & 15) << 3;

    for (uint32_t a0 = 0; a0 < a_tiles; a0 += 8) {
        if (a0 > 0) __syncthreads();
        const int n_k = ((a_tiles - a0) < 8u) ? static_cast<int>(a_tiles - a0) : 8;
        const int col = static_cast<int>(a0 * 16u) + a_c8;
        const int row = m0 + a_r;
        const uint4 xv = (row < M && col < in_dim)
            ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(row) * in_dim + col)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s.tile.a[a_r][a_c8]) = xv;
        __syncthreads();

        if (fast_k4) {
            uint32_t w_cur = load_w1(a0);
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                if (kk >= n_k) break;
                const uint32_t w_nxt = (kk + 1 < n_k) ? load_w1(a0 + static_cast<uint32_t>(kk + 1)) : 0u;
                const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w_cur), (lane + 31) & 31, 32));
                decode_exl3_k4_mul1_regs_to_lds<24>(w0, w_cur, lane, s.tile.b[wave], 0);
#if defined(__AMDGCN__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                const f16x16 af = load_f16x16_lds(&s.tile.a[r16][kk * 16]);
                const f16x16 bf = load_f16x16_lds(&s.tile.b[wave][r16][0]);
#if defined(__AMDGCN__)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
                w_cur = w_nxt;
            }
        } else {
            for (int kk = 0; kk < n_k; ++kk) {
                const uint32_t t_idx = prefill_map_tile(
                    a0 + static_cast<uint32_t>(kk),
                    w_b,
                    a_tiles,
                    b_tiles,
                    static_cast<uint32_t>(mode),
                    static_cast<uint32_t>(split_k)
                );
                decode_exl3_tile_to_lds<24>(trellis, t_idx, k2, cb_id, lane, s.tile.b[wave]);
#if defined(__AMDGCN__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                const f16x16 af = load_f16x16_lds(&s.tile.a[r16][kk * 16]);
                const f16x16 bf = load_f16x16_lds(&s.tile.b[wave][r16][0]);
#if defined(__AMDGCN__)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
            }
        }
    }

    __syncthreads();
    const int half_lane = lane >> 4;
    const int n_col_loc = wave * 16 + (lane & 15);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s.ep[2 * e + half_lane][n_col_loc] = acc[e];
    }
    __syncthreads();
    for (int pass = 0; pass < 2; ++pass) {
        const int r = pass * 8 + wave;
        const int row = m0 + r;
        if (row < M) {
            wmma_epilogue_wht128_store(
                s.ep[r], svh, y_out, hc_h, hc_inj, row, out_dim, n_col0, hc_streams, lane
            );
        }
    }
}

struct MoeWorkTile {
    int expert_id; // 0..num_experts-1 routed, num_experts shared
    int start;     // offset in sorted_toks / sorted_wts / mid_xh_sorted
    int count;     // 1..32
};

// Sort (token, slot) pairs into expert buckets and emit `m_tile`-sized MoeWorkTiles (single WG of 512 threads).
// Grid: `(1, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512)
void moe_bucket_sort_k(
    const int* __restrict__ expert_ids_m,      // [B, top_k]
    const float* __restrict__ expert_wts_m,    // [B, top_k]
    const float* __restrict__ shared_wt_m,     // [B]
    const int* __restrict__ active_k_opt,      // [B] or nullptr
    int* __restrict__ sorted_toks,             // [B * (top_k + 1)]
    float* __restrict__ sorted_wts,            // [B * (top_k + 1)]
    int* __restrict__ sorted_slots,            // [B * (top_k + 1)]
    MoeWorkTile* __restrict__ work_tiles,      // [num_experts + B*(top_k+1)/16 + 4]
    int* __restrict__ num_work_tiles,          // [2]: [0]=tiles, [1]=routed_count
    int B,
    int top_k,
    int num_experts, // must be <= 512
    int m_tile,      // 16, 32, 64, or 128
    int include_shared,
    int* __restrict__ sorted_exps_opt
) {
    __shared__ int s_cnt[513];
    __shared__ int s_off[513];
    __shared__ int s_cur[513];
    __shared__ int s_tile_base[513];
    __shared__ int s_cnt_sz[256];
    __shared__ int s_off_sz[256];
    __shared__ int s_tot_tiles;

    const int tid = threadIdx.x;
    for (int e = tid; e <= num_experts; e += 512) {
        s_cnt[e] = (e == num_experts && include_shared != 0) ? B : 0;
    }
    if (m_tile <= 192) {
        for (int b = tid; b < 256; b += 512) {
            s_cnt_sz[b] = 0;
        }
    }
    __syncthreads();

    const int total_routed = B * top_k;
    for (int idx = tid; idx < total_routed; idx += 512) {
        const int tok = idx / top_k;
        const int sl = idx - tok * top_k;
        const int ak = active_k_opt ? active_k_opt[tok] : top_k;
        if (sl < ak) {
            const int ex = expert_ids_m[idx];
            if (ex >= 0 && ex < num_experts) {
                atomicAdd(&s_cnt[ex], 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int t_acc = 0;
        for (int e = 0; e <= num_experts; ++e) {
            const int c = s_cnt[e];
            s_off[e] = acc;
            s_cur[e] = acc;
            s_tile_base[e] = t_acc;
            acc += c;
            t_acc += (c + m_tile - 1) / m_tile;
        }
        s_tot_tiles = t_acc;
        num_work_tiles[0] = t_acc;
        num_work_tiles[1] = s_off[num_experts];
    }
    __syncthreads();

    for (int idx = tid; idx < total_routed; idx += 512) {
        const int tok = idx / top_k;
        const int sl = idx - tok * top_k;
        const int ak = active_k_opt ? active_k_opt[tok] : top_k;
        if (sl < ak) {
            const int ex = expert_ids_m[idx];
            if (ex >= 0 && ex < num_experts) {
                const int p = atomicAdd(&s_cur[ex], 1);
                sorted_toks[p] = tok;
                sorted_wts[p] = expert_wts_m[idx];
                sorted_slots[p] = sl;
                if (sorted_exps_opt) {
                    sorted_exps_opt[p] = ex;
                }
            }
        }
    }
    if (include_shared != 0) {
        const int sh_off = s_off[num_experts];
        for (int tok = tid; tok < B; tok += 512) {
            sorted_toks[sh_off + tok] = tok;
            sorted_wts[sh_off + tok] = shared_wt_m[tok];
            sorted_slots[sh_off + tok] = top_k;
            if (sorted_exps_opt) {
                sorted_exps_opt[sh_off + tok] = num_experts;
            }
        }
    }

    if (m_tile <= 192) {
        auto exp_bucket = [](int c) -> int {
            if (c <= 0) return 0;
            if (c <= 192) return c;
            const int b = 192 + ((c - 193) >> 4) + 1;
            return (b < 255) ? b : 255;
        };
        for (int e = tid; e <= num_experts; e += 512) {
            const int c = s_cnt[e];
            const int nt = (c + m_tile - 1) / m_tile;
            if (nt > 0) atomicAdd(&s_cnt_sz[exp_bucket(c)], nt);
        }
        __syncthreads();
        if (tid == 0) {
            int off = 0;
            for (int b = 255; b >= 1; --b) {
                s_off_sz[b] = off;
                off += s_cnt_sz[b];
            }
        }
        __syncthreads();
        for (int e = tid; e <= num_experts; e += 512) {
            const int c = s_cnt[e];
            if (c > 0) {
                const int base_off = s_off[e];
                const int nt = (c + m_tile - 1) / m_tile;
                const int tb = atomicAdd(&s_off_sz[exp_bucket(c)], nt);
                for (int k = 0; k < nt; ++k) {
                    const int rem = c - k * m_tile;
                    work_tiles[tb + k] = MoeWorkTile{e, base_off + k * m_tile, (rem > m_tile) ? m_tile : rem};
                }
            }
        }
    } else {
        for (int e = tid; e <= num_experts; e += 512) {
            const int c = s_cnt[e];
            const int base_off = s_off[e];
            const int tb = s_tile_base[e];
            const int nt = (c + m_tile - 1) / m_tile;
            for (int k = 0; k < nt; ++k) {
                const int rem = c - k * m_tile;
                work_tiles[tb + k] = MoeWorkTile{e, base_off + k * m_tile, (rem > m_tile) ? m_tile : rem};
            }
        }
    }
}

// Grouped MoE Gate WMMA + WHT128 + svh -> `moe_gate_out[total_slots, inter]` (`f32`, <= 98 VGPRs).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_gate_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ sh_g_tr,
    const uint16_t* __restrict__ sh_g_suh,
    const uint16_t* __restrict__ sh_g_svh,
    const float* __restrict__ x_chunk,         // [B, hidden]
    const int* __restrict__ sorted_toks,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    float* __restrict__ moe_gate_out,          // [total_slots, inter]
    int hidden,
    int inter,
    int num_experts,
    int exp_k2,
    int sh_k2,
    int cb_id,
    int exp_mode,
    int sh_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_work_tiles) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ int s_tok[64];
    __shared__ union {
        struct {
            uint16_t a[64][136]; // 8 x 16 K-cols for one 128-col WHT chunk
            uint16_t b[128][24]; // 8 waves x 16x16 EXL3 weight tile
        } main;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2; // 0..1 (32 rows/wave)
    const int w_n = wave & 3;  // 0..3 (32 cols/wave)
    const bool wm_active = (w_m * 32) < wt.count;
    const bool mt1_active = (w_m * 32 + 16) < wt.count;

    if (threadIdx.x < wt.count) {
        s_tok[threadIdx.x] = sorted_toks[wt.start + threadIdx.x];
    }
    __syncthreads();

    const bool is_shared = (wt.expert_id == num_experts);
    const int k2 = is_shared ? sh_k2 : exp_k2;
    const int mode = is_shared ? sh_mode : exp_mode;
    const uint32_t* g_tr = is_shared ? sh_g_tr : (exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32);
    const uint16_t* g_suh = is_shared ? sh_g_suh : (exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16);
    const uint16_t* g_svh = is_shared ? sh_g_svh : (exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16);

    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const int n_chunks128 = hidden >> 7;
    constexpr float kNorm = 0.088388347648f;

    f32x8 acc[2][2] = {};

    for (int k128 = 0; k128 < n_chunks128; ++k128) {
        const int c_off = k128 * 128 + lane * 4;
        const uint2 sv = g_suh
            ? *reinterpret_cast<const uint2*>(g_suh + c_off)
            : make_uint2(0x3C003C00u, 0x3C003C00u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
        __syncthreads();
        for (int r_pass = 0; r_pass < 8; ++r_pass) {
            const int r = r_pass * 8 + wave;
            if (r < wt.count) {
                const int tok = s_tok[r];
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_chunk + static_cast<size_t>(tok) * hidden + c_off
                );
                const __half2 x01 = __hmul2(__halves2half2(__float2half_rn(xv.x), __float2half_rn(xv.y)), s01);
                const __half2 x23 = __hmul2(__halves2half2(__float2half_rn(xv.z), __float2half_rn(xv.w)), s23);
                float v[4] = {
                    __half2float(__low2half(x01)), __half2float(__high2half(x01)),
                    __half2float(__low2half(x23)), __half2float(__high2half(x23))
                };
                wht128_wave32(v);
                __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 0]) = *reinterpret_cast<uint32_t*>(&h01);
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 2]) = *reinterpret_cast<uint32_t*>(&h23);
            } else {
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 0]) = 0u;
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 2]) = 0u;
            }
        }
        for (int ka = 0; ka < 8; ++ka) {
            const uint32_t a = static_cast<uint32_t>(k128 * 8 + ka);
            __syncthreads();
            const uint32_t t_idx = prefill_map_tile(
                a,
                static_cast<uint32_t>(n_blk0 + wave),
                a_tiles,
                b_tiles,
                static_cast<uint32_t>(mode),
                1u
            );
            decode_exl3_tile_to_lds<24>(g_tr, t_idx, k2, cb_id, lane, &s.main.b[wave * 16]);
            __syncthreads();

            if (wm_active) {
                const int r16 = lane & 15;
                const f16x16 bf0 = load_f16x16_lds(&s.main.b[w_n * 32 + r16][0]);
                const f16x16 bf1 = load_f16x16_lds(&s.main.b[w_n * 32 + 16 + r16][0]);
                const f16x16 af0 = load_f16x16_lds(&s.main.a[w_m * 32 + r16][ka * 16]);
#if defined(__AMDGCN__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                if (mt1_active) {
                    const f16x16 af1 = load_f16x16_lds(&s.main.a[w_m * 32 + 16 + r16][ka * 16]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
                }
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

    for (int slice = 0; slice < 4; ++slice) {
        const int row0 = slice * 16;
        if (row0 >= wt.count) break;
        __syncthreads();
        if (w_m == (slice >> 1)) {
            const int mt = slice & 1;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + half_lane;
                s.ep[r][w_n * 32 + n_in16] = acc[mt][0][e];
                s.ep[r][w_n * 32 + 16 + n_in16] = acc[mt][1][e];
            }
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + wave;
            if (row0 + r < wt.count) {
                const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                wht128_wave32(gv);
                const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                *reinterpret_cast<float4*>(moe_gate_out + dst_off) = make_float4(
                    gv[0] * kNorm * gs[0],
                    gv[1] * kNorm * gs[1],
                    gv[2] * kNorm * gs[2],
                    gv[3] * kNorm * gs[3]
                );
            }
        }
    }
}

// Grouped MoE Up WMMA + WHT128 + SwiGLU(moe_gate_in, up) + WHT128(mid) -> mid_xh_sorted (`[total_slots, inter]` f16).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_up_swiglu_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ sh_u_tr,
    const uint16_t* __restrict__ sh_u_suh,
    const uint16_t* __restrict__ sh_u_svh,
    const uint16_t* __restrict__ sh_d_suh,
    const float* __restrict__ x_chunk,         // [B, hidden]
    const int* __restrict__ sorted_toks,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    const float* __restrict__ moe_gate_in,     // [total_slots, inter]
    __half* __restrict__ mid_xh_sorted,        // [total_slots, inter]
    int hidden,
    int inter,
    int num_experts,
    int exp_k2,
    int sh_k2,
    int cb_id,
    int exp_mode,
    int sh_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_work_tiles) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ int s_tok[64];
    __shared__ union {
        struct {
            uint16_t a[64][136];
            uint16_t b[128][24];
        } main;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const bool wm_active = (w_m * 32) < wt.count;
    const bool mt1_active = (w_m * 32 + 16) < wt.count;

    if (threadIdx.x < wt.count) {
        s_tok[threadIdx.x] = sorted_toks[wt.start + threadIdx.x];
    }
    __syncthreads();

    const bool is_shared = (wt.expert_id == num_experts);
    const int k2 = is_shared ? sh_k2 : exp_k2;
    const int mode = is_shared ? sh_mode : exp_mode;
    const uint32_t* u_tr = is_shared ? sh_u_tr : (exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32);
    const uint16_t* u_suh = is_shared ? sh_u_suh : (exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16);
    const uint16_t* u_svh = is_shared ? sh_u_svh : (exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16);
    const uint16_t* d_suh = is_shared ? sh_d_suh : (exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16);

    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const int n_chunks128 = hidden >> 7;
    constexpr float kNorm = 0.088388347648f;

    f32x8 acc[2][2] = {};

    for (int k128 = 0; k128 < n_chunks128; ++k128) {
        const int c_off = k128 * 128 + lane * 4;
        const uint2 sv = u_suh
            ? *reinterpret_cast<const uint2*>(u_suh + c_off)
            : make_uint2(0x3C003C00u, 0x3C003C00u);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
        __syncthreads();
        for (int r_pass = 0; r_pass < 8; ++r_pass) {
            const int r = r_pass * 8 + wave;
            if (r < wt.count) {
                const int tok = s_tok[r];
                const float4 xv = *reinterpret_cast<const float4*>(
                    x_chunk + static_cast<size_t>(tok) * hidden + c_off
                );
                const __half2 x01 = __hmul2(__halves2half2(__float2half_rn(xv.x), __float2half_rn(xv.y)), s01);
                const __half2 x23 = __hmul2(__halves2half2(__float2half_rn(xv.z), __float2half_rn(xv.w)), s23);
                float v[4] = {
                    __half2float(__low2half(x01)), __half2float(__high2half(x01)),
                    __half2float(__low2half(x23)), __half2float(__high2half(x23))
                };
                wht128_wave32(v);
                __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 0]) = *reinterpret_cast<uint32_t*>(&h01);
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 2]) = *reinterpret_cast<uint32_t*>(&h23);
            } else {
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 0]) = 0u;
                *reinterpret_cast<uint32_t*>(&s.main.a[r][lane * 4 + 2]) = 0u;
            }
        }
        for (int ka = 0; ka < 8; ++ka) {
            const uint32_t a = static_cast<uint32_t>(k128 * 8 + ka);
            __syncthreads();
            const uint32_t t_idx = prefill_map_tile(
                a,
                static_cast<uint32_t>(n_blk0 + wave),
                a_tiles,
                b_tiles,
                static_cast<uint32_t>(mode),
                1u
            );
            decode_exl3_tile_to_lds<24>(u_tr, t_idx, k2, cb_id, lane, &s.main.b[wave * 16]);
            __syncthreads();

            if (wm_active) {
                const int r16 = lane & 15;
                const f16x16 bf0 = load_f16x16_lds(&s.main.b[w_n * 32 + r16][0]);
                const f16x16 bf1 = load_f16x16_lds(&s.main.b[w_n * 32 + 16 + r16][0]);
                const f16x16 af0 = load_f16x16_lds(&s.main.a[w_m * 32 + r16][ka * 16]);
#if defined(__AMDGCN__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                if (mt1_active) {
                    const f16x16 af1 = load_f16x16_lds(&s.main.a[w_m * 32 + 16 + r16][ka * 16]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
                }
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

    for (int slice = 0; slice < 4; ++slice) {
        const int row0 = slice * 16;
        if (row0 >= wt.count) break;
        __syncthreads();
        if (w_m == (slice >> 1)) {
            const int mt = slice & 1;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + half_lane;
                s.ep[r][w_n * 32 + n_in16] = acc[mt][0][e];
                s.ep[r][w_n * 32 + 16 + n_in16] = acc[mt][1][e];
            }
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + wave;
            if (row0 + r < wt.count) {
                const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                const float4 gp = *reinterpret_cast<const float4*>(moe_gate_in + dst_off);
                const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float uv[4] = {up.x, up.y, up.z, up.w};
                wht128_wave32(uv);
                const float gvals[4] = {gp.x, gp.y, gp.z, gp.w};
                float mid[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gval = gvals[i];
                    const float uval = uv[i] * kNorm * us[i];
                    const float act = (gval / (1.0f + expf(-gval))) * uval;
                    const float a16 = __half2float(__float2half_rn(act));
                    mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                }
                wht128_wave32(mid);
                __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
                out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + dst_off) = out_u2;
            }
        }
    }
}

// Grouped MoE Down WMMA + WHT128 + svh + deterministic slot store into `y_moe_slots[B, top_k+1, hidden]`.
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)` (M_TILE <= 64).
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_down_scatter_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const uint32_t* __restrict__ sh_d_tr,
    const uint16_t* __restrict__ sh_d_svh,
    const __half* __restrict__ mid_xh_sorted,
    const int* __restrict__ sorted_toks,
    const float* __restrict__ sorted_wts,
    const int* __restrict__ sorted_slots,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    float* __restrict__ y_moe_slots,
    int hidden,
    int inter,
    int num_experts,
    int top_k_plus1,
    int exp_k2,
    int sh_k2,
    int cb_id,
    int exp_mode,
    int sh_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *num_work_tiles) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            uint16_t a[64][24];
            uint16_t b[128][24];
        } tile;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2; // 0..1 (32 rows/wave)
    const int w_n = wave & 3;  // 0..3 (32 cols/wave)
    const bool wm_active = (w_m * 32) < wt.count;
    const bool mt1_active = (w_m * 32 + 16) < wt.count;

    const bool is_shared = (wt.expert_id == num_experts);
    const int k2 = is_shared ? sh_k2 : exp_k2;
    const int mode = is_shared ? sh_mode : exp_mode;
    const uint32_t* d_tr = is_shared ? sh_d_tr : (exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32);
    const uint16_t* d_svh = is_shared ? sh_d_svh : (exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16);

    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_sorted);
    f32x8 acc[2][2] = {};

    for (uint32_t a = 0; a < a_tiles; ++a) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 3;
            const int c2 = (idx & 7) << 1;
            const uint32_t val = (r < wt.count)
                ? *reinterpret_cast<const uint32_t*>(mid_u16 + static_cast<size_t>(wt.start + r) * inter + a * 16u + c2)
                : 0u;
            *reinterpret_cast<uint32_t*>(&s.tile.a[r][c2]) = val;
        }

        const uint32_t t_idx = prefill_map_tile(
            a,
            static_cast<uint32_t>(n_blk0 + wave),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            1u
        );
        decode_exl3_tile_to_lds<24>(d_tr, t_idx, k2, cb_id, lane, &s.tile.b[wave * 16]);
        __syncthreads();

        if (wm_active) {
            const int r16 = lane & 15;
            const f16x16 bf0 = load_f16x16_lds(&s.tile.b[w_n * 32 + r16][0]);
            const f16x16 bf1 = load_f16x16_lds(&s.tile.b[w_n * 32 + 16 + r16][0]);
            const f16x16 af0 = load_f16x16_lds(&s.tile.a[w_m * 32 + r16][0]);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            if (mt1_active) {
                const f16x16 af1 = load_f16x16_lds(&s.tile.a[w_m * 32 + 16 + r16][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
            }
#endif
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh
        ? *reinterpret_cast<const uint2*>(d_svh + out_off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv0 = f16_bits_to_f32(sv.x & 0xFFFFu);
    const float sv1 = f16_bits_to_f32(sv.x >> 16);
    const float sv2 = f16_bits_to_f32(sv.y & 0xFFFFu);
    const float sv3 = f16_bits_to_f32(sv.y >> 16);

    for (int slice = 0; slice < 4; ++slice) {
        const int row0 = slice * 16;
        if (row0 >= wt.count) break;
        __syncthreads();
        if (w_m == (slice >> 1)) {
            const int mt = slice & 1;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + half_lane;
                if (mt == 0) {
                    s.ep[r][w_n * 32 + n_in16] = acc[0][0][e];
                    s.ep[r][w_n * 32 + 16 + n_in16] = acc[0][1][e];
                } else {
                    s.ep[r][w_n * 32 + n_in16] = acc[1][0][e];
                    s.ep[r][w_n * 32 + 16 + n_in16] = acc[1][1][e];
                }
            }
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + wave;
            if (row0 + r < wt.count) {
                const int pos_sorted = wt.start + row0 + r;
                const int tok = sorted_toks[pos_sorted];
                const int slot = sorted_slots[pos_sorted];
                const float w_tok = sorted_wts[pos_sorted];
                const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {pv.x, pv.y, pv.z, pv.w};
                wht128_wave32(v);
                float* dst = y_moe_slots + (static_cast<size_t>(tok) * top_k_plus1 + slot) * hidden + out_off;
                *reinterpret_cast<float4*>(dst) = make_float4(
                    w_tok * (v[0] * kNorm * sv0),
                    w_tok * (v[1] * kNorm * sv1),
                    w_tok * (v[2] * kNorm * sv2),
                    w_tok * (v[3] * kNorm * sv3)
                );
            }
        }
    }
}

// Deterministic fixed-order slot reduction + HC residual inject of `y_moe_slots[B, top_k+1, D]` into `H_chunk[B, S, D]`.
// Grid: `(D / 128, B.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_hc_inject_prefill_f32(
    float* __restrict__ H_chunk,
    const float* __restrict__ y_moe_slots,
    const float* __restrict__ hc_inj,
    const int* __restrict__ active_k_opt,
    int B,
    int D,
    int S,
    int top_k
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (m >= B || off >= D) return;

    const int ak = active_k_opt ? active_k_opt[m] : top_k;
    const float* slots = y_moe_slots + static_cast<size_t>(m) * (top_k + 1) * D + off;
    float4 yv = *reinterpret_cast<const float4*>(slots + static_cast<size_t>(top_k) * D);
    for (int sl = 0; sl < ak; ++sl) {
        const float4 sv = *reinterpret_cast<const float4*>(slots + static_cast<size_t>(sl) * D);
        yv.x += sv.x;
        yv.y += sv.y;
        yv.z += sv.z;
        yv.w += sv.w;
    }

    float* h_tok = H_chunk + static_cast<size_t>(m) * S * D;
    const float* inj_tok = hc_inj + static_cast<size_t>(m) * S;
    for (int s = 0; s < S; ++s) {
        const float inj = inj_tok[s];
        float* dst = h_tok + static_cast<size_t>(s) * D + off;
        float4 cur = *reinterpret_cast<const float4*>(dst);
        cur.x = __builtin_fmaf(inj, yv.x, cur.x);
        cur.y = __builtin_fmaf(inj, yv.y, cur.y);
        cur.z = __builtin_fmaf(inj, yv.z, cur.z);
        cur.w = __builtin_fmaf(inj, yv.w, cur.w);
        *reinterpret_cast<float4*>(dst) = cur;
    }
}

// 64x128 F16-weight x F32-input WMMA GEMM (`out[M, out_dim] = x[M, in_dim] @ w_f16[out_dim, in_dim]^T`).
// When `use_21bit != 0`, splits `x_f32` into 21-bit (hi + lo/2048); when 0, uses k=32 pure FP16 path + load_f16x16_lds.
// Grid: `(M.div_ceil(64), out_dim.div_ceil(128), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void f16_wmma_dense_f32(
    const uint16_t* __restrict__ w_f16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    int M,
    int out_dim,
    int in_dim,
    int use_21bit
) {
    __shared__ union {
        struct {
            uint32_t s_a[64][24];
            uint16_t s_b[128][24];
        } p21;
        struct {
            uint16_t s_a[64][40];
            uint16_t s_b[128][40];
        } p16;
    } u;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int n_col0 = static_cast<int>(blockIdx.y) * 128;
    if (m_base >= M || n_col0 >= out_dim) return;

    f32x8 acc[2][2] = {};

    if (use_21bit == 0 || use_21bit == 2) {
        const uint16_t* const x_u16_opt = (use_21bit == 2) ? reinterpret_cast<const uint16_t*>(x_f32) : nullptr;
        for (int k0 = 0; k0 < in_dim; k0 += 32) {
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = threadIdx.x + p * 256;
                const int r_a = idx >> 3;
                const int k4 = (idx & 7) << 2;
                const int gm = m_base + r_a;
                const int gk_a = k0 + k4;
                if (x_u16_opt) {
                    if (gm < M && gk_a + 3 < in_dim) {
                        *reinterpret_cast<uint2*>(&u.p16.s_a[r_a][k4]) =
                            *reinterpret_cast<const uint2*>(x_u16_opt + static_cast<size_t>(gm) * in_dim + gk_a);
                    } else {
                        const uint16_t* xp = (gm < M) ? (x_u16_opt + static_cast<size_t>(gm) * in_dim) : nullptr;
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            u.p16.s_a[r_a][k4 + t] = (xp && gk_a + t < in_dim) ? xp[gk_a + t] : 0u;
                        }
                    }
                } else if (gm < M && gk_a + 3 < in_dim) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(gm) * in_dim + gk_a);
                    const __half2 h01 = __float22half2_rn(make_float2(xv.x, xv.y));
                    const __half2 h23 = __float22half2_rn(make_float2(xv.z, xv.w));
                    *reinterpret_cast<uint2*>(&u.p16.s_a[r_a][k4]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                } else {
                    const float* xp = (gm < M) ? (x_f32 + static_cast<size_t>(gm) * in_dim) : nullptr;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const __half h = (xp && gk_a + t < in_dim) ? __float2half_rn(xp[gk_a + t]) : __float2half_rn(0.0f);
                        u.p16.s_a[r_a][k4 + t] = *reinterpret_cast<const uint16_t*>(&h);
                    }
                }

                const int r_b = idx >> 2;
                const int k8 = (idx & 3) << 3;
                const int gn = n_col0 + r_b;
                const int gk_b = k0 + k8;
                if (gn < out_dim && gk_b + 7 < in_dim && ((static_cast<size_t>(gn) * in_dim + gk_b) & 7) == 0) {
                    *reinterpret_cast<uint4*>(&u.p16.s_b[r_b][k8]) =
                        *reinterpret_cast<const uint4*>(w_f16 + static_cast<size_t>(gn) * in_dim + gk_b);
                } else {
                    const uint16_t* wp = (gn < out_dim) ? (w_f16 + static_cast<size_t>(gn) * in_dim) : nullptr;
#pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        u.p16.s_b[r_b][k8 + t] = (wp && gk_b + t < in_dim) ? wp[gk_b + t] : 0u;
                    }
                }
            }
            __syncthreads();

            const int r16 = lane & 15;
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kh * 16;
                const f16x16 bf0 = load_f16x16_lds(&u.p16.s_b[w_n * 32 + r16][ks]);
                const f16x16 bf1 = load_f16x16_lds(&u.p16.s_b[w_n * 32 + 16 + r16][ks]);
                const f16x16 af0 = load_f16x16_lds(&u.p16.s_a[w_m * 32 + r16][ks]);
                const f16x16 af1 = load_f16x16_lds(&u.p16.s_a[w_m * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
#endif
            }
        }
    } else {
        auto pack21 = [](float x) -> uint32_t {
            const __half hi = __float2half_rn(x);
            const __half lo = __float2half_rn((x - __half2float(hi)) * 2048.0f);
            const uint16_t hi_b = *reinterpret_cast<const uint16_t*>(&hi);
            const uint16_t lo_b = *reinterpret_cast<const uint16_t*>(&lo);
            return static_cast<uint32_t>(hi_b) | (static_cast<uint32_t>(lo_b) << 16);
        };

        for (int k0 = 0; k0 < in_dim; k0 += 16) {
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = threadIdx.x + p * 256;
                const int r = idx >> 3;
                const int c2 = (idx & 7) << 1;
                const int gm = m_base + r;
                const int gk = k0 + c2;
                uint32_t p0 = 0u, p1 = 0u;
                if (gm < M && gk < in_dim) {
                    const float* xp = x_f32 + static_cast<size_t>(gm) * in_dim + gk;
                    p0 = pack21(xp[0]);
                    if (gk + 1 < in_dim) {
                        p1 = pack21(xp[1]);
                    }
                }
                u.p21.s_a[r][c2 + 0] = p0;
                u.p21.s_a[r][c2 + 1] = p1;
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = threadIdx.x + p * 256;
                const int r = idx >> 3;
                const int c2 = (idx & 7) << 1;
                const int gn = n_col0 + r;
                const int gk = k0 + c2;
                uint32_t v2 = 0u;
                if (gn < out_dim && gk + 1 < in_dim) {
                    v2 = *reinterpret_cast<const uint32_t*>(w_f16 + static_cast<size_t>(gn) * in_dim + gk);
                } else if (gn < out_dim && gk < in_dim) {
                    v2 = static_cast<uint32_t>(w_f16[static_cast<size_t>(gn) * in_dim + gk]);
                }
                *reinterpret_cast<uint32_t*>(&u.p21.s_b[r][c2]) = v2;
            }
            __syncthreads();

            const int r16 = lane & 15;
            f16x16 af0 = {}, af1 = {};
            const f16x16 bf0 = load_f16x16_lds(&u.p21.s_b[w_n * 32 + r16][0]);
            const f16x16 bf1 = load_f16x16_lds(&u.p21.s_b[w_n * 32 + 16 + r16][0]);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint16_t a0_hi = static_cast<uint16_t>(u.p21.s_a[w_m * 32 + r16][i] & 0xFFFFu);
                const uint16_t a1_hi = static_cast<uint16_t>(u.p21.s_a[w_m * 32 + 16 + r16][i] & 0xFFFFu);
                af0[i] = *reinterpret_cast<const _Float16*>(&a0_hi);
                af1[i] = *reinterpret_cast<const _Float16*>(&a1_hi);
            }
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint16_t a0_lo = static_cast<uint16_t>(u.p21.s_a[w_m * 32 + r16][i] >> 16);
                const uint16_t a1_lo = static_cast<uint16_t>(u.p21.s_a[w_m * 32 + 16 + r16][i] >> 16);
                af0[i] = *reinterpret_cast<const _Float16*>(&a0_lo);
                af1[i] = *reinterpret_cast<const _Float16*>(&a1_lo);
            }
            const f32x8 zero_acc = {};
            acc[0][0] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, zero_acc) * (1.0f / 2048.0f);
            acc[0][1] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, zero_acc) * (1.0f / 2048.0f);
            acc[1][0] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, zero_acc) * (1.0f / 2048.0f);
            acc[1][1] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, zero_acc) * (1.0f / 2048.0f);
#endif
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int gn = n_col0 + w_n * 32 + nt * 16 + n_in16;
            if (gn < out_dim) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m_base + w_m * 32 + mt * 16 + 2 * e + half_lane;
                    if (gm < M) {
                        y_out[static_cast<size_t>(gm) * out_dim + gn] = acc[mt][nt][e];
                    }
                }
            }
        }
    }
}

// 1-shot Q8_64 -> FP16 [S, num_rows_pad, D] dequant for HC down-projection (exact _Float16 mul matching serial).
// Grid: `(num_rows_pad, S, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_dequant_fn_f16_k(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    __half* __restrict__ fn_f16_out,
    int num_rows,
    int D,
    int S
) {
    const int gr = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    if (s >= S) return;

    const int sc_groups = D >> 6;
    const size_t W = static_cast<size_t>(S) * D;
    uint16_t* dst_row = reinterpret_cast<uint16_t*>(fn_f16_out)
        + (static_cast<size_t>(s) * gridDim.x + gr) * D;

    if (gr >= num_rows) {
        for (int c4 = tid * 4; c4 + 3 < D; c4 += 256 * 4) {
            *reinterpret_cast<uint2*>(dst_row + c4) = make_uint2(0u, 0u);
        }
        return;
    }

    const uint8_t* src_u8 = fn_u8 + static_cast<size_t>(gr) * W + static_cast<size_t>(s) * D;
    const uint16_t* src_sc = fn_sc + (static_cast<size_t>(gr) * S + s) * sc_groups;
    for (int c4 = tid * 4; c4 + 3 < D; c4 += 256 * 4) {
        const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&src_sc[c4 >> 6]);
        const uint32_t wu = *reinterpret_cast<const uint32_t*>(src_u8 + c4);
        uint16_t out16[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bv = static_cast<int>((wu >> (i * 8)) & 0xFFu) - 128;
            const _Float16 h = static_cast<_Float16>(static_cast<float>(bv)) * sc_h;
            out16[i] = *reinterpret_cast<const uint16_t*>(&h);
        }
        *reinterpret_cast<uint2*>(dst_row + c4) = *reinterpret_cast<const uint2*>(out16);
    }
}

extern "C" __global__ __launch_bounds__(256)
void hc_dequant_fn_q4_f16_k(
    const uint8_t* __restrict__ fn_u4,
    const uint16_t* __restrict__ fn_sc,
    __half* __restrict__ fn_f16_out,
    int num_rows,
    int D,
    int S
) {
    const int gr = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    if (s >= S) return;

    const int sc_groups = D >> 6;
    uint16_t* dst_row = reinterpret_cast<uint16_t*>(fn_f16_out)
        + (static_cast<size_t>(s) * gridDim.x + gr) * D;

    if (gr >= num_rows) {
        for (int c4 = tid * 4; c4 + 3 < D; c4 += 256 * 4) {
            *reinterpret_cast<uint2*>(dst_row + c4) = make_uint2(0u, 0u);
        }
        return;
    }

    const uint8_t* src_u4 = fn_u4 + (static_cast<size_t>(gr) * S + s) * (D >> 1);
    const uint16_t* src_sc = fn_sc + (static_cast<size_t>(gr) * S + s) * sc_groups;
    for (int c4 = tid * 4; c4 + 3 < D; c4 += 256 * 4) {
        const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&src_sc[c4 >> 6]);
        const uint16_t wu = *reinterpret_cast<const uint16_t*>(src_u4 + (c4 >> 1));
        uint16_t out16[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bv = static_cast<int>((wu >> (i * 4)) & 0xFu) - 8;
            const _Float16 h = static_cast<_Float16>(static_cast<float>(bv)) * sc_h;
            out16[i] = *reinterpret_cast<const uint16_t*>(&h);
        }
        *reinterpret_cast<uint2*>(dst_row + c4) = *reinterpret_cast<const uint2*>(out16);
    }
}

// Single-pass MALL-cached 64x192 WMMA HC ss + down-projection reading H_m ONCE (`0 B` scratch).
// Grid: `(M.div_ceil(64), num_rows.div_ceil(192), S)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_ss_down_prefill_f16_wmma_f32(
    const __half* __restrict__ fn_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int num_rows_pad,
    int D,
    int S,
    int M
) {
    __shared__ uint16_t s_a_hi[64][40];
    __shared__ uint16_t s_a_lo[64][40];
    __shared__ uint16_t s_b[64][40];

    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int r_blk0 = static_cast<int>(blockIdx.y) * 192;
    const int s = static_cast<int>(blockIdx.z);
    if (m_base >= M || r_blk0 >= num_rows || s >= S) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;  // 0..1 (32 rows/wave)
    const int w_n = wave & 3;   // 0..3 (16 rows of fn per nt)
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int total_dots = num_rows * S;
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* fn_s = reinterpret_cast<const uint16_t*>(fn_f16)
        + static_cast<size_t>(s) * num_rows_pad * D;

    auto pack21 = [](float x, uint16_t& hi_b, uint16_t& lo_b) {
        const __half hi = __float2half_rn(x);
        const __half lo = __float2half_rn((x - __half2float(hi)) * 2048.0f);
        hi_b = *reinterpret_cast<const uint16_t*>(&hi);
        lo_b = *reinterpret_cast<const uint16_t*>(&lo);
    };

    float sq_p[2] = {0.0f, 0.0f};
    f32x8 acc[2][3] = {};

    for (int k0 = 0; k0 < D; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 3;        // p=0: 0..31, p=1: 32..63
            const int k4 = (idx & 7) << 2; // 0,4,...,28
            const int gm = m_base + r;
            const int gk = k0 + k4;
            if (gm < M && gk + 3 < D) {
                const float4 hv = *reinterpret_cast<const float4*>(
                    H_m + static_cast<size_t>(gm) * W + static_cast<size_t>(s) * D + gk
                );
                sq_p[p] = __builtin_fmaf(hv.x, hv.x, sq_p[p]);
                sq_p[p] = __builtin_fmaf(hv.y, hv.y, sq_p[p]);
                sq_p[p] = __builtin_fmaf(hv.z, hv.z, sq_p[p]);
                sq_p[p] = __builtin_fmaf(hv.w, hv.w, sq_p[p]);
                uint16_t hi0, lo0, hi1, lo1, hi2, lo2, hi3, lo3;
                pack21(hv.x, hi0, lo0);
                pack21(hv.y, hi1, lo1);
                pack21(hv.z, hi2, lo2);
                pack21(hv.w, hi3, lo3);
                *reinterpret_cast<uint2*>(&s_a_hi[r][k4]) = make_uint2(
                    static_cast<uint32_t>(hi0) | (static_cast<uint32_t>(hi1) << 16),
                    static_cast<uint32_t>(hi2) | (static_cast<uint32_t>(hi3) << 16)
                );
                *reinterpret_cast<uint2*>(&s_a_lo[r][k4]) = make_uint2(
                    static_cast<uint32_t>(lo0) | (static_cast<uint32_t>(lo1) << 16),
                    static_cast<uint32_t>(lo2) | (static_cast<uint32_t>(lo3) << 16)
                );
            } else {
                const float* hp = (gm < M) ? (H_m + static_cast<size_t>(gm) * W + static_cast<size_t>(s) * D) : nullptr;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    uint16_t hi_b = 0u, lo_b = 0u;
                    if (hp && gk + t < D) {
                        const float hv = hp[gk + t];
                        sq_p[p] = __builtin_fmaf(hv, hv, sq_p[p]);
                        pack21(hv, hi_b, lo_b);
                    }
                    s_a_hi[r][k4 + t] = hi_b;
                    s_a_lo[r][k4 + t] = lo_b;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
            const int r_base = r_blk0 + nt * 64;
            if (r_base < num_rows) {
                __syncthreads();
                {
                    const int r = tid >> 2;
                    const int k8 = (tid & 3) << 3;
                    const int gr = r_base + r;
                    const int gk = k0 + k8;
                    if (gr < num_rows && gk + 7 < D) {
                        *reinterpret_cast<uint4*>(&s_b[r][k8]) =
                            *reinterpret_cast<const uint4*>(fn_s + static_cast<size_t>(gr) * D + gk);
                    } else {
                        const uint16_t* fp = (gr < num_rows) ? (fn_s + static_cast<size_t>(gr) * D) : nullptr;
#pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            s_b[r][k8 + t] = (fp && gk + t < D) ? fp[gk + t] : 0u;
                        }
                    }
                }
                __syncthreads();

#pragma nounroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kh * 16;
                    const f16x16 bf = load_f16x16_lds(&s_b[w_n * 16 + r16][ks]);
                    const f16x16 af0 = load_f16x16_lds(&s_a_hi[w_m * 32 + r16][ks]);
                    const f16x16 af1 = load_f16x16_lds(&s_a_hi[w_m * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
                    acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][nt]);
                    acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][nt]);
                    const f16x16 al0 = load_f16x16_lds(&s_a_lo[w_m * 32 + r16][ks]);
                    const f16x16 al1 = load_f16x16_lds(&s_a_lo[w_m * 32 + 16 + r16][ks]);
                    const f32x8 zero_acc = {};
                    acc[0][nt] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al0, bf, zero_acc) * (1.0f / 2048.0f);
                    acc[1][nt] += __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al1, bf, zero_acc) * (1.0f / 2048.0f);
#endif
                }
            }
        }
    }

    if (blockIdx.y == 0) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            float v = sq_p[p];
            v += __shfl_xor(v, 1, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 4, 32);
            const int gm = m_base + (tid >> 3) + p * 32;
            if ((tid & 7) == 0 && gm < M) {
                ss_m[static_cast<size_t>(gm) * S + s] = v;
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
        const int gr = r_blk0 + nt * 64 + w_n * 16 + r16;
        if (gr < num_rows) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m_base + w_m * 32 + mt * 16 + 2 * e + half_lane;
                    if (gm < M) {
                        dots_m[static_cast<size_t>(gm) * total_dots + static_cast<size_t>(gr) * S + s] = acc[mt][nt][e];
                    }
                }
            }
        }
    }
}

// Compute per-token HC inverse RMS `hc_inv[M, S]`, lowrank activation `t_f16[M, L]`, and `hc_inj[M, S]`.
// Grid: `(B, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_prep_t_inj_prefill_f32(
    const float* __restrict__ dots_m,
    const float* __restrict__ ss_m,
    float* __restrict__ hc_inv_m,
    __half* __restrict__ t_f16_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int has_inject,
    float eps
) {
    __shared__ float s_inv[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;

    if (tid < S) {
        const float inv = rsqrtf(ss_m[static_cast<size_t>(m) * S + tid] / static_cast<float>(D) + eps);
        s_inv[tid] = inv;
        hc_inv_m[static_cast<size_t>(m) * S + tid] = inv;
    }
    __syncthreads();

    const size_t dots_stride = static_cast<size_t>(L + (has_inject ? S : 0)) * S;
    const float* dots = dots_m + static_cast<size_t>(m) * dots_stride;
    for (int l = tid; l < L; l += 256) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(l) * S + st], a);
        }
        const float xs = a / static_cast<float>(S);
        t_f16_m[static_cast<size_t>(m) * L + l] = __float2half_rn(xs / (1.0f + expf(-xs)));
    }
    if (has_inject && tid < S) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            a = __builtin_fmaf(s_inv[st], dots[static_cast<size_t>(L + tid) * S + st], a);
        }
        inject_out_m[static_cast<size_t>(m) * S + tid] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
    }
}

// 1-shot Q8_32 packed -> FP16 [S, D, L] dequant for HC up-projection (exact _Float16 mul matching serial).
// Grid: `(L / 32, D / 32, S)`, Block: `(64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64)
void hc_dequant_up_f16_k(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    __half* __restrict__ up_f16_out,
    int D,
    int L,
    int S
) {
    const int g = static_cast<int>(blockIdx.x);
    const int db = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    const int G = L >> 5;
    const int d_blocks = D >> 5;
    if (g >= G || db >= d_blocks || s >= S) return;

    const int ld_d = threadIdx.x & 31;
    const int ld_kh = threadIdx.x >> 5;
    const int d = db * 32 + ld_d;
    const uint16_t sc_u16 = up_sc[(static_cast<size_t>(s) * G + g) * D + d];
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const size_t q_base = ((((static_cast<size_t>(s) * G + g) * d_blocks + db) * 2 + ld_kh) * 32 + ld_d) * 16;
    const uint4 w4 = *reinterpret_cast<const uint4*>(up_packed_u8 + q_base);
    const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
    uint16_t out16[16];
#pragma unroll
    for (int w_i = 0; w_i < 4; ++w_i) {
        const uint32_t wu = ww[w_i];
#pragma unroll
        for (int b_i = 0; b_i < 4; ++b_i) {
            const int byte_v = static_cast<int>((wu >> (b_i * 8)) & 0xFFu) - 128;
            const _Float16 hval = static_cast<_Float16>(static_cast<float>(byte_v)) * sc_h;
            out16[w_i * 4 + b_i] = *reinterpret_cast<const uint16_t*>(&hval);
        }
    }
    uint16_t* dst = reinterpret_cast<uint16_t*>(up_f16_out)
        + (static_cast<size_t>(s) * D + d) * L + g * 32 + ld_kh * 16;
    *reinterpret_cast<uint4*>(dst + 0) = *reinterpret_cast<const uint4*>(&out16[0]);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&out16[8]);
}

__device__ __forceinline__ void hc_dequant_up_q4_half16(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    int g,
    int db,
    int s,
    int ld_d,
    int ld_kh,
    int D,
    int L,
    uint16_t (&out16)[16]
) {
    const int G = L >> 5;
    const int d_blocks = D >> 5;
    const int d = db * 32 + ld_d;
    const uint16_t sc_u16 = up_sc[(static_cast<size_t>(s) * G + g) * D + d];
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const size_t q_base = ((((static_cast<size_t>(s) * G + g) * d_blocks + db) * 32) + ld_d) * 16 + ld_kh * 8;
    const uint2 w2 = *reinterpret_cast<const uint2*>(up_packed_u4 + q_base);
    const uint32_t ww[2] = {w2.x, w2.y};
#pragma unroll
    for (int w_i = 0; w_i < 2; ++w_i) {
        const uint32_t wu = ww[w_i];
#pragma unroll
        for (int n_i = 0; n_i < 8; ++n_i) {
            const int nib_v = static_cast<int>((wu >> (n_i * 4)) & 0xFu) - 8;
            const _Float16 hval = static_cast<_Float16>(static_cast<float>(nib_v)) * sc_h;
            out16[w_i * 8 + n_i] = *reinterpret_cast<const uint16_t*>(&hval);
        }
    }
}

extern "C" __global__ __launch_bounds__(64)
void hc_dequant_up_q4_f16_k(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    __half* __restrict__ up_f16_out,
    int D,
    int L,
    int S
) {
    const int g = static_cast<int>(blockIdx.x);
    const int db = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    if (g >= (L >> 5) || db >= (D >> 5) || s >= S) return;

    const int ld_d = threadIdx.x & 31;
    const int ld_kh = threadIdx.x >> 5;
    const int d = db * 32 + ld_d;
    uint16_t out16[16];
    hc_dequant_up_q4_half16(up_packed_u4, up_sc, g, db, s, ld_d, ld_kh, D, L, out16);
    uint16_t* dst = reinterpret_cast<uint16_t*>(up_f16_out)
        + (static_cast<size_t>(s) * D + d) * L + g * 32 + ld_kh * 16;
    *reinterpret_cast<uint4*>(dst + 0) = *reinterpret_cast<const uint4*>(&out16[0]);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&out16[8]);
}

// MALL-cached 64x128x32 WMMA HC up-projection + register stream mix (`0 B` scratch).
// Grid: `(M.div_ceil(64), D / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_up_wmma_mix_prefill_f16_f32(
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M
) {
    __shared__ uint16_t s_a[64][40];
    __shared__ uint16_t s_b[128][40];

    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int d_col0 = static_cast<int>(blockIdx.y) * 128;
    if (m_base >= M || d_col0 >= D) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_f16);

    f32x8 mix_acc[2][2] = {};
    for (int st = 0; st < S; ++st) {
        const uint16_t* up_s = up_u16 + static_cast<size_t>(st) * D * L;
        f32x8 acc[2][2] = {};
        for (int k0 = 0; k0 < L; k0 += 32) {
            __syncthreads();
            {
                const int r = tid >> 2;
                const int k8 = (tid & 3) << 3;
                const int gm = m_base + r;
                const int gk = k0 + k8;
                uint4 a_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (gm < M && gk + 7 < L) {
                    a_u4 = *reinterpret_cast<const uint4*>(t_u16 + static_cast<size_t>(gm) * L + gk);
                }
                *reinterpret_cast<uint4*>(&s_a[r][k8]) = a_u4;
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 2;
                const int k8 = (idx & 3) << 3;
                const int gd = d_col0 + r;
                const int gk = k0 + k8;
                uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
                if (gd < D && gk + 7 < L) {
                    b_u4 = *reinterpret_cast<const uint4*>(up_s + static_cast<size_t>(gd) * L + gk);
                }
                *reinterpret_cast<uint4*>(&s_b[r][k8]) = b_u4;
            }
            __syncthreads();

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kh * 16;
                const f16x16 bf0 = load_f16x16_lds(&s_b[w_n * 32 + r16][ks]);
                const f16x16 bf1 = load_f16x16_lds(&s_b[w_n * 32 + 16 + r16][ks]);
                const f16x16 af0 = load_f16x16_lds(&s_a[w_m * 32 + r16][ks]);
                const f16x16 af1 = load_f16x16_lds(&s_a[w_m * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
#endif
            }
        }

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int gd = d_col0 + w_n * 32 + nt * 16 + r16;
            const float nrm = (gd < D)
                ? (1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * D + gd]))
                : 0.0f;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m_base + w_m * 32 + mt * 16 + 2 * e + half_lane;
                    if (gm < M && gd < D) {
                        const float sig = 1.0f / (1.0f + expf(-acc[mt][nt][e]));
                        const float hval = H_m[(static_cast<size_t>(gm) * S + st) * D + gd];
                        const float inv = hc_inv[static_cast<size_t>(gm) * S + st];
                        mix_acc[mt][nt][e] = __builtin_fmaf(sig * hval * inv * nrm, 1.0f, mix_acc[mt][nt][e]);
                    }
                }
            }
        }
    }

    const float inv_s = 1.0f / static_cast<float>(S);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int gd = d_col0 + w_n * 32 + nt * 16 + r16;
            if (gd < D) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m_base + w_m * 32 + mt * 16 + 2 * e + half_lane;
                    if (gm < M) {
                        const __half hh = __float2half_rn(mix_acc[mt][nt][e] * inv_s);
                        const size_t out_idx = static_cast<size_t>(gm) * D + gd;
                        x_out_m[out_idx] = __half2float(hh);
                        if (x_out_f16_opt) {
                            reinterpret_cast<uint16_t*>(x_out_f16_opt)[out_idx] = *reinterpret_cast<const uint16_t*>(&hh);
                        }
                    }
                }
            }
        }
    }
}

// 1-shot EXL3 trellis dequantize to row-major `__half[out_dim, in_dim]` with 4x K-tile coalesced 128B stores.
// Grid: `(out_dim / 128, in_dim.div_ceil(64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_dequant_f16_k(
    const uint32_t* __restrict__ trellis,
    __half* __restrict__ w_f16_out,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    __shared__ uint16_t s_b[128][72];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int a0 = static_cast<int>(blockIdx.y) * 4;
    const int a_tiles = in_dim >> 4;
    const int b_tiles = out_dim >> 4;
    if (a0 >= a_tiles || n_blk0 * 16 >= out_dim) return;

#pragma unroll
    for (int ai = 0; ai < 4; ++ai) {
        const int a = a0 + ai;
        if (a < a_tiles) {
            const uint32_t t_idx = prefill_map_tile(
                static_cast<uint32_t>(a),
                static_cast<uint32_t>(n_blk0 + wave),
                static_cast<uint32_t>(a_tiles),
                static_cast<uint32_t>(b_tiles),
                static_cast<uint32_t>(mode),
                static_cast<uint32_t>(split_k)
            );
            uint16_t (*dst_slice)[72] = reinterpret_cast<uint16_t (*)[72]>(&s_b[wave * 16][ai * 16]);
            decode_exl3_tile_to_lds<72>(trellis, t_idx, k2, cb_id, lane, dst_slice);
        }
    }
    lds_sync();

    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(w_f16_out);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = threadIdx.x + p * 256;
        const int gn_loc = idx >> 3;
        const int k8 = (idx & 7) << 3;
        const int gk = a0 * 16 + k8;
        if (gk + 7 < in_dim) {
            const int gn = n_blk0 * 16 + gn_loc;
            *reinterpret_cast<uint4*>(dst_u16 + static_cast<size_t>(gn) * in_dim + gk) =
                *reinterpret_cast<const uint4*>(&s_b[gn_loc][k8]);
        }
    }
}

// Pure FP16 128x128x32 WMMA Prefill GEMM with VGPR prefetch on pre-dequantized `w_f16[out_dim, in_dim]`.
// Grid: `(M.div_ceil(128), out_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_f16_wmma_dense_f32(
    const __half* __restrict__ w_f16,
    const __half* __restrict__ xh_f16,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int in_dim,
    int out_dim,
    int hc_streams
) {
    __shared__ union {
        struct {
            uint16_t a[128][40];
            uint16_t b[128][40];
        } tile;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int m_base = static_cast<int>(blockIdx.x) * 128;
    const int n_col0 = static_cast<int>(blockIdx.y) * 128;
    if (m_base >= M || n_col0 >= out_dim) return;

    const uint16_t* w_u16 = reinterpret_cast<const uint16_t*>(w_f16);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(xh_f16);
    f32x8 acc[4][2] = {};

    auto prefetch_tile = [&](int k_off, uint4 (&ap)[2], uint4 (&bp)[2]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 2;
            const int k8 = (idx & 3) << 3;
            const int gm = m_base + r;
            ap[p] = (gm < M && k_off + k8 < in_dim)
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(gm) * in_dim + k_off + k8)
                : make_uint4(0u, 0u, 0u, 0u);
            bp[p] = (k_off + k8 < in_dim)
                ? *reinterpret_cast<const uint4*>(w_u16 + static_cast<size_t>(n_col0 + r) * in_dim + k_off + k8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint4 a_pf[2], b_pf[2];
    prefetch_tile(0, a_pf, b_pf);

    const int r16 = lane & 15;
    for (int k0 = 0; k0 < in_dim; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 2;
            const int k8 = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(&s.tile.a[r][k8]) = a_pf[p];
            *reinterpret_cast<uint4*>(&s.tile.b[r][k8]) = b_pf[p];
        }
        __syncthreads();
        if (k0 + 32 < in_dim) {
            prefetch_tile(k0 + 32, a_pf, b_pf);
        }
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ks = kh * 16;
            const f16x16 bf0 = load_f16x16_lds(&s.tile.b[w_n * 32 + r16][ks]);
            const f16x16 bf1 = load_f16x16_lds(&s.tile.b[w_n * 32 + 16 + r16][ks]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const f16x16 af = load_f16x16_lds(&s.tile.a[w_m * 64 + mt * 16 + r16][ks]);
#if defined(__AMDGCN__)
                acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[mt][0]);
                acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[mt][1]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    for (int slice = 0; slice < 8; ++slice) {
        const int row0 = slice * 16;
        if (m_base + row0 >= M) break;
        __syncthreads();
        if (w_m == (slice >> 2)) {
            const int mt = slice & 3;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + half_lane;
                s.ep[r][w_n * 32 + n_in16] = acc[mt][0][e];
                s.ep[r][w_n * 32 + 16 + n_in16] = acc[mt][1][e];
            }
        }
        __syncthreads();
        for (int pass = 0; pass < 2; ++pass) {
            const int r = pass * 8 + wave;
            const int gm = m_base + row0 + r;
            if (gm < M) {
                wmma_epilogue_wht128_store(
                    s.ep[r], svh, y_out, hc_h, hc_inj, gm, out_dim, n_col0, hc_streams, lane
                );
            }
        }
    }
}

// Standalone WHT128 output epilogue (+ svh + optional HC inject & pre-pack) for hipBLASLt dense prefill GEMMs.
// Grid: `(out_dim / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void wht128_out_prefill_f32(
    const void* __restrict__ y_in,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int out_dim,
    int hc_streams,
    int in_is_f16,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int out_is_f16
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gm = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (gm >= M || off >= out_dim) return;

    const size_t in_idx = static_cast<size_t>(gm) * out_dim + off;
    float v[4];
    if (in_is_f16 != 0) {
        const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_in) + in_idx);
        v[0] = f16_bits_to_f32(hu.x & 0xFFFFu);
        v[1] = f16_bits_to_f32(hu.x >> 16);
        v[2] = f16_bits_to_f32(hu.y & 0xFFFFu);
        v[3] = f16_bits_to_f32(hu.y >> 16);
    } else {
        const float4 pv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_in) + in_idx);
        v[0] = pv.x;
        v[1] = pv.y;
        v[2] = pv.z;
        v[3] = pv.w;
    }
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = svh
        ? *reinterpret_cast<const uint2*>(svh + off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float4 yv = make_float4(
        v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
        v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
        v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
        v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
    );
    if (hc_h != nullptr) {
        hc_inject_pack_f16_ss(hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, yv, gm, M, out_dim, off, hc_streams, lane);
    } else if (out_is_f16 != 0) {
        const __half2 h01 = __halves2half2(__float2half_rn(yv.x), __float2half_rn(yv.y));
        const __half2 h23 = __halves2half2(__float2half_rn(yv.z), __float2half_rn(yv.w));
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_out) + in_idx) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + in_idx) = yv;
    }
}

// 1-block-per-token WHT128 + svh + zero-atomic HC inject + optional pre-pack (`hc_hi_f16_opt`, `hc_ss_opt`).
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void wht128_out_hc_tok_f32(
    const void* __restrict__ y_in,
    const uint16_t* __restrict__ svh,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int out_dim,
    int hc_streams,
    int in_is_f16,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt
) {
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = out_dim / 128;
    constexpr float kNorm = 0.088388347648f;

    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    float* h_tok = hc_h + static_cast<size_t>(gm) * hc_streams * out_dim;
    const size_t row_base = static_cast<size_t>(gm) * out_dim;
    float sq[8] = {};

    for (int blk = wave; blk < n_blks; blk += 8) {
        const int off = blk * 128 + lane * 4;
        const size_t in_idx = row_base + off;
        float v[4];
        if (in_is_f16 != 0) {
            const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_in) + in_idx);
            v[0] = f16_bits_to_f32(hu.x & 0xFFFFu);
            v[1] = f16_bits_to_f32(hu.x >> 16);
            v[2] = f16_bits_to_f32(hu.y & 0xFFFFu);
            v[3] = f16_bits_to_f32(hu.y >> 16);
        } else {
            const float4 pv = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(y_in) + in_idx);
            v[0] = pv.x;
            v[1] = pv.y;
            v[2] = pv.z;
            v[3] = pv.w;
        }
        wht128_wave32(v);
        const uint2 sv = svh ? *reinterpret_cast<const uint2*>(svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float4 yv = make_float4(
            v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
            v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
            v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
            v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
        );
        for (int s = 0; s < hc_streams; ++s) {
            const float inj = inj_tok[s];
            float* dst = h_tok + static_cast<size_t>(s) * out_dim + off;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, yv.x, cur.x);
            cur.y = __builtin_fmaf(inj, yv.y, cur.y);
            cur.z = __builtin_fmaf(inj, yv.z, cur.z);
            cur.w = __builtin_fmaf(inj, yv.w, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
            if (hc_hi_f16_opt && hc_ss_opt) {
                const __half hi0 = __float2half_rn(cur.x);
                const __half hi1 = __float2half_rn(cur.y);
                const __half hi2 = __float2half_rn(cur.z);
                const __half hi3 = __float2half_rn(cur.w);
                const size_t hi_off = (static_cast<size_t>(s) * M + gm) * out_dim + off;
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(hc_hi_f16_opt) + hi_off) = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
                );
                sq[s] = __builtin_fmaf(cur.x, cur.x, sq[s]);
                sq[s] = __builtin_fmaf(cur.y, cur.y, sq[s]);
                sq[s] = __builtin_fmaf(cur.z, cur.z, sq[s]);
                sq[s] = __builtin_fmaf(cur.w, cur.w, sq[s]);
            }
        }
    }
    if (hc_hi_f16_opt && hc_ss_opt) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss_opt[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// 1-block-per-token zero-WHT HC inject from WHT-absorbed FP16 y_in (updates hc_hi_f16 in-place when h_is_f16 != 0).
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_inject_f16_tok_k(
    const __half* __restrict__ y_in,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int out_dim,
    int hc_streams,
    __half* __restrict__ hc_hi_f16,
    float* __restrict__ hc_ss,
    int h_is_f16
) {
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blks = out_dim / 128;

    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    float* h_tok = hc_h + static_cast<size_t>(gm) * hc_streams * out_dim;
    const uint16_t* y_u16 = reinterpret_cast<const uint16_t*>(y_in);
    uint16_t* hi_u16 = reinterpret_cast<uint16_t*>(hc_hi_f16);
    const size_t row_base = static_cast<size_t>(gm) * out_dim;
    float sq[8] = {};

    for (int blk = wave; blk < n_blks; blk += 8) {
        const int off = blk * 128 + lane * 4;
        const uint2 hu = *reinterpret_cast<const uint2*>(y_u16 + row_base + off);
        const float4 yv = make_float4(
            f16_bits_to_f32(hu.x & 0xFFFFu),
            f16_bits_to_f32(hu.x >> 16),
            f16_bits_to_f32(hu.y & 0xFFFFu),
            f16_bits_to_f32(hu.y >> 16)
        );
        for (int s = 0; s < hc_streams; ++s) {
            const float inj = inj_tok[s];
            const size_t hi_off = (static_cast<size_t>(s) * M + gm) * out_dim + off;
            float4 cur;
            if (h_is_f16 != 0) {
                const uint2 cu = *reinterpret_cast<const uint2*>(hi_u16 + hi_off);
                cur.x = __builtin_fmaf(inj, yv.x, f16_bits_to_f32(cu.x & 0xFFFFu));
                cur.y = __builtin_fmaf(inj, yv.y, f16_bits_to_f32(cu.x >> 16));
                cur.z = __builtin_fmaf(inj, yv.z, f16_bits_to_f32(cu.y & 0xFFFFu));
                cur.w = __builtin_fmaf(inj, yv.w, f16_bits_to_f32(cu.y >> 16));
            } else {
                float* dst = h_tok + static_cast<size_t>(s) * out_dim + off;
                cur = *reinterpret_cast<const float4*>(dst);
                cur.x = __builtin_fmaf(inj, yv.x, cur.x);
                cur.y = __builtin_fmaf(inj, yv.y, cur.y);
                cur.z = __builtin_fmaf(inj, yv.z, cur.z);
                cur.w = __builtin_fmaf(inj, yv.w, cur.w);
                *reinterpret_cast<float4*>(dst) = cur;
            }
            if (h_is_f16 != 0 || (hc_hi_f16 && hc_ss)) {
                const __half hi0 = __float2half_rn(cur.x);
                const __half hi1 = __float2half_rn(cur.y);
                const __half hi2 = __float2half_rn(cur.z);
                const __half hi3 = __float2half_rn(cur.w);
                *reinterpret_cast<uint2*>(hi_u16 + hi_off) = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
                );
                if (hc_ss) {
                    sq[s] = __builtin_fmaf(cur.x, cur.x, sq[s]);
                    sq[s] = __builtin_fmaf(cur.y, cur.y, sq[s]);
                    sq[s] = __builtin_fmaf(cur.z, cur.z, sq[s]);
                    sq[s] = __builtin_fmaf(cur.w, cur.w, sq[s]);
                }
            }
        }
    }
    if (hc_ss && (h_is_f16 != 0 || hc_hi_f16)) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// Single-pass HC sum-of-squares `ss_m[M, S]` + 21-bit pack `H_hi_sm, H_lo_sm[S, M, D]`.
// Grid: `(S, M, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_ss_pack21_prefill_f32(
    const float* __restrict__ H_m,
    float* __restrict__ ss_m,
    __half* __restrict__ H_hi_sm,
    __half* __restrict__ H_lo_sm,
    int D,
    int S,
    int M
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    if (s >= S || m >= M) return;
    __shared__ float s_red[8];

    const float* src = H_m + (static_cast<size_t>(m) * S + s) * D;
    uint16_t* dst_hi = reinterpret_cast<uint16_t*>(H_hi_sm) + (static_cast<size_t>(s) * M + m) * D;
    uint16_t* dst_lo = H_lo_sm
        ? (reinterpret_cast<uint16_t*>(H_lo_sm) + (static_cast<size_t>(s) * M + m) * D)
        : nullptr;

    float sq = 0.0f;
    for (int c4 = tid * 4; c4 < D; c4 += 256 * 4) {
        if (c4 + 3 < D) {
            const float4 hv = *reinterpret_cast<const float4*>(src + c4);
            sq = __builtin_fmaf(hv.x, hv.x, sq);
            sq = __builtin_fmaf(hv.y, hv.y, sq);
            sq = __builtin_fmaf(hv.z, hv.z, sq);
            sq = __builtin_fmaf(hv.w, hv.w, sq);
            const __half hi0 = __float2half_rn(hv.x);
            const __half hi1 = __float2half_rn(hv.y);
            const __half hi2 = __float2half_rn(hv.z);
            const __half hi3 = __float2half_rn(hv.w);
            *reinterpret_cast<uint2*>(dst_hi + c4) = make_uint2(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
            );
            if (dst_lo) {
                const __half lo0 = __float2half_rn((hv.x - __half2float(hi0)) * 2048.0f);
                const __half lo1 = __float2half_rn((hv.y - __half2float(hi1)) * 2048.0f);
                const __half lo2 = __float2half_rn((hv.z - __half2float(hi2)) * 2048.0f);
                const __half lo3 = __float2half_rn((hv.w - __half2float(hi3)) * 2048.0f);
                *reinterpret_cast<uint2*>(dst_lo + c4) = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&lo3)) << 16)
                );
            }
        } else {
            for (int t = 0; t < 4 && c4 + t < D; ++t) {
                const float hv = src[c4 + t];
                sq = __builtin_fmaf(hv, hv, sq);
                const __half hi = __float2half_rn(hv);
                dst_hi[c4 + t] = *reinterpret_cast<const uint16_t*>(&hi);
                if (dst_lo) {
                    const __half lo = __float2half_rn((hv - __half2float(hi)) * 2048.0f);
                    dst_lo[c4 + t] = *reinterpret_cast<const uint16_t*>(&lo);
                }
            }
        }
    }
    sq = block_sum_f32<256>(sq, s_red);
    if (tid == 0) {
        ss_m[static_cast<size_t>(m) * S + s] = sq;
    }
}

// Compute per-token HC inverse RMS `hc_inv[M, S]`, `t_f16[M, L]`, `hc_inj[M, S]` from `[S, M, num_rows_pad]` dots.
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_prep_t_inj_s_m_f32(
    const void* __restrict__ dots_sm,
    const float* __restrict__ ss_m,
    float* __restrict__ hc_inv_m,
    __half* __restrict__ t_f16_m,
    float* __restrict__ inject_out_m,
    int D,
    int L,
    int S,
    int M,
    int num_rows_pad,
    int has_inject,
    float eps,
    int dots_is_f16
) {
    __shared__ float s_inv[8];
    const int m = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    if (m >= M) return;

    if (tid < S) {
        const float inv = rsqrtf(ss_m[static_cast<size_t>(m) * S + tid] / static_cast<float>(D) + eps);
        s_inv[tid] = inv;
        hc_inv_m[static_cast<size_t>(m) * S + tid] = inv;
    }
    __syncthreads();

    const size_t stream_stride = static_cast<size_t>(M) * num_rows_pad;
    const size_t tok_base = static_cast<size_t>(m) * num_rows_pad;
    const uint16_t* dots_u16 = reinterpret_cast<const uint16_t*>(dots_sm);
    const float* dots_f32 = reinterpret_cast<const float*>(dots_sm);
    for (int l = tid; l < L; l += 256) {
        float a = 0.0f;
        for (int st = 0; st < S; ++st) {
            const size_t idx = tok_base + static_cast<size_t>(st) * stream_stride + l;
            const float dv = (dots_is_f16 != 0) ? (f16_bits_to_f32(dots_u16[idx]) * 16.0f) : dots_f32[idx];
            a = __builtin_fmaf(s_inv[st], dv, a);
        }
        const float xs = a / static_cast<float>(S);
        t_f16_m[static_cast<size_t>(m) * L + l] = __float2half_rn(xs / (1.0f + expf(-xs)));
    }
    if (has_inject && tid < S) {
        float a = 0.0f;
        const int col = L + tid;
        for (int st = 0; st < S; ++st) {
            const size_t idx = tok_base + static_cast<size_t>(st) * stream_stride + col;
            const float dv = (dots_is_f16 != 0) ? (f16_bits_to_f32(dots_u16[idx]) * 16.0f) : dots_f32[idx];
            a = __builtin_fmaf(s_inv[st], dv, a);
        }
        inject_out_m[static_cast<size_t>(m) * S + tid] = 2.0f / (1.0f + expf(-(a / static_cast<float>(S))));
    }
}

// Mix `S` stream logits (`[M, S, D]` FP16) into BOTH `x_out_f32[M, D]` and `x_out_f16[M, D]`.
// Grid: `(D.div_ceil(1024), M, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_mix_from_logits_prefill_f32(
    const __half* __restrict__ up_logits_f16,
    const uint16_t* __restrict__ norm_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_f32,
    __half* __restrict__ x_out_f16,
    int D,
    int S,
    int M
) {
    const int m = static_cast<int>(blockIdx.y);
    const int off = static_cast<int>(blockIdx.x) * 1024 + threadIdx.x * 4;
    if (m >= M || off >= D) return;

    const uint16_t* up_tok = reinterpret_cast<const uint16_t*>(up_logits_f16) + static_cast<size_t>(m) * S * D;
    const float* inv_tok = hc_inv + static_cast<size_t>(m) * S;
    const float* h_tok = H_m + static_cast<size_t>(m) * S * D;
    const float inv_s = 1.0f / static_cast<float>(S);

    if (off + 3 < D) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int st = 0; st < S; ++st) {
            const float inv = inv_tok[st];
            const uint2 lg = *reinterpret_cast<const uint2*>(up_tok + static_cast<size_t>(st) * D + off);
            const uint2 nm = *reinterpret_cast<const uint2*>(norm_f16 + static_cast<size_t>(st) * D + off);
            const float4 hv = *reinterpret_cast<const float4*>(h_tok + static_cast<size_t>(st) * D + off);
            const float s0 = 1.0f / (1.0f + expf(-f16_bits_to_f32(lg.x & 0xFFFFu)));
            const float s1 = 1.0f / (1.0f + expf(-f16_bits_to_f32(lg.x >> 16)));
            const float s2 = 1.0f / (1.0f + expf(-f16_bits_to_f32(lg.y & 0xFFFFu)));
            const float s3 = 1.0f / (1.0f + expf(-f16_bits_to_f32(lg.y >> 16)));
            const float n0 = 1.0f + f16_bits_to_f32(nm.x & 0xFFFFu);
            const float n1 = 1.0f + f16_bits_to_f32(nm.x >> 16);
            const float n2 = 1.0f + f16_bits_to_f32(nm.y & 0xFFFFu);
            const float n3 = 1.0f + f16_bits_to_f32(nm.y >> 16);
            acc0 = __builtin_fmaf(s0 * hv.x * inv * n0, 1.0f, acc0);
            acc1 = __builtin_fmaf(s1 * hv.y * inv * n1, 1.0f, acc1);
            acc2 = __builtin_fmaf(s2 * hv.z * inv * n2, 1.0f, acc2);
            acc3 = __builtin_fmaf(s3 * hv.w * inv * n3, 1.0f, acc3);
        }
        const __half h0 = __float2half_rn(acc0 * inv_s);
        const __half h1 = __float2half_rn(acc1 * inv_s);
        const __half h2 = __float2half_rn(acc2 * inv_s);
        const __half h3 = __float2half_rn(acc3 * inv_s);
        const size_t out_off = static_cast<size_t>(m) * D + off;
        *reinterpret_cast<float4*>(x_out_f32 + out_off) = make_float4(
            __half2float(h0), __half2float(h1), __half2float(h2), __half2float(h3)
        );
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(x_out_f16) + out_off) = make_uint2(
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h0))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h1)) << 16),
            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h2))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h3)) << 16)
        );
    } else {
        for (int t = 0; t < 4 && off + t < D; ++t) {
            const int d = off + t;
            float acc = 0.0f;
            for (int st = 0; st < S; ++st) {
                const float lg = f16_bits_to_f32(up_tok[static_cast<size_t>(st) * D + d]);
                const float sig = 1.0f / (1.0f + expf(-lg));
                const float nrm = 1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * D + d]);
                const float hv = h_tok[static_cast<size_t>(st) * D + d];
                acc = __builtin_fmaf(sig * hv * inv_tok[st] * nrm, 1.0f, acc);
            }
            const __half hh = __float2half_rn(acc * inv_s);
            const size_t out_off = static_cast<size_t>(m) * D + d;
            x_out_f32[out_off] = __half2float(hh);
            reinterpret_cast<uint16_t*>(x_out_f16)[out_off] = *reinterpret_cast<const uint16_t*>(&hh);
        }
    }
}

// Shared-expert fused WHT128(gate)*svh + WHT128(up)*svh + SwiGLU + d_suh + WHT128 -> mid_xh_f16[M, inter].
// Grid: `(inter / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_shared_swiglu_wht_prefill_k(
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ g_svh,
    const uint16_t* __restrict__ u_svh,
    const uint16_t* __restrict__ d_suh,
    __half* __restrict__ mid_xh_f16,
    int M,
    int inter
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (m >= M || off >= inter) return;

    const size_t idx = static_cast<size_t>(m) * inter + off;
    const uint2 gu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(gate_f16) + idx);
    const uint2 uu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(up_f16) + idx);
    float gv[4] = {
        f16_bits_to_f32(gu.x & 0xFFFFu), f16_bits_to_f32(gu.x >> 16),
        f16_bits_to_f32(gu.y & 0xFFFFu), f16_bits_to_f32(gu.y >> 16)
    };
    float uv[4] = {
        f16_bits_to_f32(uu.x & 0xFFFFu), f16_bits_to_f32(uu.x >> 16),
        f16_bits_to_f32(uu.y & 0xFFFFu), f16_bits_to_f32(uu.y >> 16)
    };
    wht128_wave32(gv);
    wht128_wave32(uv);

    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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
    float mid[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gval = gv[i] * kNorm * gs[i];
        const float uval = uv[i] * kNorm * us[i];
        const float act = (gval / (1.0f + expf(-gval))) * uval;
        const float a16 = __half2float(__float2half_rn(act));
        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
    }
    wht128_wave32(mid);
    __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_f16) + idx) = out_u2;
}

// Shared-expert WHT128 + svh + weight * shared_wt -> y_moe_slots[B, top_k+1, hidden] at slot_idx.
// Grid: `(hidden / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_shared_inject_prefill_k(
    const __half* __restrict__ y_raw_f16,
    const uint16_t* __restrict__ svh,
    const float* __restrict__ shared_wt_m,
    float* __restrict__ y_moe_slots,
    int M,
    int hidden,
    int top_k_plus1,
    int slot_idx
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (m >= M || off >= hidden) return;

    const uint2 hu = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(y_raw_f16) + static_cast<size_t>(m) * hidden + off
    );
    float v[4] = {
        f16_bits_to_f32(hu.x & 0xFFFFu), f16_bits_to_f32(hu.x >> 16),
        f16_bits_to_f32(hu.y & 0xFFFFu), f16_bits_to_f32(hu.y >> 16)
    };
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const float w_tok = shared_wt_m[m];
    const uint2 sv = svh ? *reinterpret_cast<const uint2*>(svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    float* dst = y_moe_slots + (static_cast<size_t>(m) * top_k_plus1 + slot_idx) * hidden + off;
    *reinterpret_cast<float4*>(dst) = make_float4(
        w_tok * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu)),
        w_tok * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16)),
        w_tok * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu)),
        w_tok * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16))
    );
}

// Sort routed experts descending by token count and pack tokens/wts/slots in rank order (`num_experts <= 512`).
// Grid: `(1, 1, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512)
void moe_sort_by_count_k(
    const int* __restrict__ expert_ids_m,
    const float* __restrict__ expert_wts_m,
    const int* __restrict__ active_k_opt,
    int* __restrict__ rank_expert,
    int* __restrict__ rank_count,
    int* __restrict__ rank_start,
    int* __restrict__ sorted_toks,
    float* __restrict__ sorted_wts,
    int* __restrict__ sorted_slots,
    int B,
    int top_k,
    int num_experts
) {
    __shared__ int s_cnt[512];
    __shared__ uint32_t s_key[512];
    __shared__ int s_cur[512];
    const int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    const int total_routed = B * top_k;
    for (int idx = tid; idx < total_routed; idx += 512) {
        const int tok = idx / top_k;
        const int sl = idx - tok * top_k;
        const int ak = active_k_opt ? active_k_opt[tok] : top_k;
        if (sl < ak) {
            const int ex = expert_ids_m[idx];
            if (ex >= 0 && ex < num_experts) {
                atomicAdd(&s_cnt[ex], 1);
            }
        }
    }
    __syncthreads();

    s_key[tid] = (tid < num_experts)
        ? ((static_cast<uint32_t>(s_cnt[tid]) << 10) | static_cast<uint32_t>(511 - tid))
        : 0u;
    __syncthreads();

    // 512-element bitonic sort descending on s_key (tie-broken by ascending eid).
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool up = ((tid & k) == 0);
                const uint32_t a = s_key[tid];
                const uint32_t b = s_key[ixj];
                if (up ? (a < b) : (a > b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int acc = 0;
        for (int rk = 0; rk < num_experts; ++rk) {
            const uint32_t kv = s_key[rk];
            const int eid = 511 - static_cast<int>(kv & 0x3FFu);
            const int cnt = static_cast<int>(kv >> 10);
            rank_expert[rk] = eid;
            rank_count[rk] = cnt;
            rank_start[rk] = acc;
            s_cur[eid] = acc;
            acc += cnt;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total_routed; idx += 512) {
        const int tok = idx / top_k;
        const int sl = idx - tok * top_k;
        const int ak = active_k_opt ? active_k_opt[tok] : top_k;
        if (sl < ak) {
            const int ex = expert_ids_m[idx];
            if (ex >= 0 && ex < num_experts) {
                const int p = atomicAdd(&s_cur[ex], 1);
                sorted_toks[p] = tok;
                sorted_wts[p] = expert_wts_m[idx];
                sorted_slots[p] = sl;
            }
        }
    }
}

// Batched 1-shot EXL3 trellis dequantize for a 32-expert rank bucket `[out_dim/128, in_dim/16, batch_experts]`.
// Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_dequant_experts_batch_f16_k(
    const uint32_t* __restrict__ exp_tr,
    const int* __restrict__ rank_expert,
    __half* __restrict__ w_f16_out,
    int rank_start_idx,
    int batch_experts,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k,
    size_t tr_stride_u32
) {
    __shared__ uint16_t s_b[128][24];
    const int b = static_cast<int>(blockIdx.z);
    if (b >= batch_experts) return;
    const int eid = rank_expert[rank_start_idx + b];
    const uint32_t* trellis = exp_tr + static_cast<size_t>(eid) * tr_stride_u32;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int a = static_cast<int>(blockIdx.y);
    const int a_tiles = in_dim >> 4;
    const int b_tiles = out_dim >> 4;
    if (a >= a_tiles || n_blk0 * 16 >= out_dim) return;

    const uint32_t t_idx = prefill_map_tile(
        static_cast<uint32_t>(a),
        static_cast<uint32_t>(n_blk0 + wave),
        static_cast<uint32_t>(a_tiles),
        static_cast<uint32_t>(b_tiles),
        static_cast<uint32_t>(mode),
        static_cast<uint32_t>(split_k)
    );
    decode_exl3_tile_to_lds<24>(trellis, t_idx, k2, cb_id, lane, &s_b[wave * 16]);
    __syncthreads();

    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(w_f16_out) + static_cast<size_t>(b) * out_dim * in_dim;
    const int gn_loc = threadIdx.x >> 1;
    const int k8 = (threadIdx.x & 1) << 3;
    const int gn = n_blk0 * 16 + gn_loc;
    *reinterpret_cast<uint4*>(dst_u16 + static_cast<size_t>(gn) * in_dim + a * 16 + k8) =
        *reinterpret_cast<const uint4*>(&s_b[gn_loc][k8]);
}

// Gather + dual WHT128(`exp_g_suh`, `exp_u_suh`) pack for 32-expert batched hipBLASLt GEMMs.
// Grid: `(hidden / 128, M_b.div_ceil(4), batch_experts)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_pack_batch_xh_f16_k(
    const float* __restrict__ x_chunk,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ rank_expert,
    const int* __restrict__ rank_count,
    const int* __restrict__ rank_start,
    const int* __restrict__ sorted_toks,
    __half* __restrict__ xh_g_out,
    __half* __restrict__ xh_u_out,
    int rank_start_idx,
    int batch_experts,
    int M_b,
    int hidden,
    size_t suh_stride_u16
) {
    const int b = static_cast<int>(blockIdx.z);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (b >= batch_experts || m >= M_b || off >= hidden) return;

    const int rk = rank_start_idx + b;
    const int cnt = rank_count[rk];
    const size_t dst_off = (static_cast<size_t>(b) * M_b + m) * hidden + off;
    if (m >= cnt) {
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(xh_g_out) + dst_off) = make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(xh_u_out) + dst_off) = make_uint2(0u, 0u);
        return;
    }

    const int eid = rank_expert[rk];
    const int tok = sorted_toks[rank_start[rk] + m];
    const float4 xv = *reinterpret_cast<const float4*>(x_chunk + static_cast<size_t>(tok) * hidden + off);
    const __half xh0 = __float2half_rn(xv.x);
    const __half xh1 = __float2half_rn(xv.y);
    const __half xh2 = __float2half_rn(xv.z);
    const __half xh3 = __float2half_rn(xv.w);
    const __half2 x01 = __halves2half2(xh0, xh1);
    const __half2 x23 = __halves2half2(xh2, xh3);

    const uint2 gs = exp_g_suh
        ? *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(eid) * suh_stride_u16 + off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 us = exp_u_suh
        ? *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(eid) * suh_stride_u16 + off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);

    constexpr float kNorm = 0.088388347648f;
    {
        const __half2 g01 = __hmul2(x01, *reinterpret_cast<const __half2*>(&gs.x));
        const __half2 g23 = __hmul2(x23, *reinterpret_cast<const __half2*>(&gs.y));
        float vg[4] = {
            __half2float(__low2half(g01)), __half2float(__high2half(g01)),
            __half2float(__low2half(g23)), __half2float(__high2half(g23))
        };
        wht128_wave32(vg);
        const __half2 h01 = __halves2half2(__float2half_rn(vg[0] * kNorm), __float2half_rn(vg[1] * kNorm));
        const __half2 h23 = __halves2half2(__float2half_rn(vg[2] * kNorm), __float2half_rn(vg[3] * kNorm));
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(xh_g_out) + dst_off) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
    }
    {
        const __half2 u01 = __hmul2(x01, *reinterpret_cast<const __half2*>(&us.x));
        const __half2 u23 = __hmul2(x23, *reinterpret_cast<const __half2*>(&us.y));
        float vu[4] = {
            __half2float(__low2half(u01)), __half2float(__high2half(u01)),
            __half2float(__low2half(u23)), __half2float(__high2half(u23))
        };
        wht128_wave32(vu);
        const __half2 h01 = __halves2half2(__float2half_rn(vu[0] * kNorm), __float2half_rn(vu[1] * kNorm));
        const __half2 h23 = __halves2half2(__float2half_rn(vu[2] * kNorm), __float2half_rn(vu[3] * kNorm));
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(xh_u_out) + dst_off) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
    }
}

// Batched routed-expert WHT128(gate)*svh + WHT128(up)*svh + SwiGLU + d_suh + WHT128 -> mid_xh_out.
// Grid: `(inter / 128, M_b.div_ceil(4), batch_experts)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_batch_swiglu_wht_f16_k(
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ exp_g_svh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const int* __restrict__ rank_expert,
    const int* __restrict__ rank_count,
    __half* __restrict__ mid_xh_out,
    int rank_start_idx,
    int batch_experts,
    int M_b,
    int inter,
    size_t svh_stride_u16
) {
    const int b = static_cast<int>(blockIdx.z);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (b >= batch_experts || m >= M_b || off >= inter) return;

    const int rk = rank_start_idx + b;
    const int cnt = rank_count[rk];
    const size_t idx = (static_cast<size_t>(b) * M_b + m) * inter + off;
    if (m >= cnt) {
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_out) + idx) = make_uint2(0u, 0u);
        return;
    }

    const int eid = rank_expert[rk];
    const uint2 gu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(gate_f16) + idx);
    const uint2 uu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(up_f16) + idx);
    float gv[4] = {
        f16_bits_to_f32(gu.x & 0xFFFFu), f16_bits_to_f32(gu.x >> 16),
        f16_bits_to_f32(gu.y & 0xFFFFu), f16_bits_to_f32(gu.y >> 16)
    };
    float uv[4] = {
        f16_bits_to_f32(uu.x & 0xFFFFu), f16_bits_to_f32(uu.x >> 16),
        f16_bits_to_f32(uu.y & 0xFFFFu), f16_bits_to_f32(uu.y >> 16)
    };
    wht128_wave32(gv);
    wht128_wave32(uv);

    constexpr float kNorm = 0.088388347648f;
    const size_t s_off = static_cast<size_t>(eid) * svh_stride_u16 + off;
    const uint2 gsv = exp_g_svh ? *reinterpret_cast<const uint2*>(exp_g_svh + s_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = exp_u_svh ? *reinterpret_cast<const uint2*>(exp_u_svh + s_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = exp_d_suh ? *reinterpret_cast<const uint2*>(exp_d_suh + s_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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
    float mid[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gval = gv[i] * kNorm * gs[i];
        const float uval = uv[i] * kNorm * us[i];
        const float act = (gval / (1.0f + expf(-gval))) * uval;
        const float a16 = __half2float(__float2half_rn(act));
        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
    }
    wht128_wave32(mid);
    __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
    __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
    out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_out) + idx) = out_u2;
}

// Batched routed-expert WHT128(down) + svh + weight * w_tok -> y_moe_slots[B, top_k+1, hidden].
// Grid: `(hidden / 128, M_b.div_ceil(4), batch_experts)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_batch_down_scatter_k(
    const __half* __restrict__ down_f16,
    const uint16_t* __restrict__ exp_d_svh,
    const int* __restrict__ rank_expert,
    const int* __restrict__ rank_count,
    const int* __restrict__ rank_start,
    const int* __restrict__ sorted_toks,
    const float* __restrict__ sorted_wts,
    const int* __restrict__ sorted_slots,
    float* __restrict__ y_moe_slots,
    int rank_start_idx,
    int batch_experts,
    int M_b,
    int hidden,
    int top_k_plus1,
    size_t d_svh_stride_u16
) {
    const int b = static_cast<int>(blockIdx.z);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (b >= batch_experts || m >= M_b || off >= hidden) return;

    const int rk = rank_start_idx + b;
    if (m >= rank_count[rk]) return;

    const int eid = rank_expert[rk];
    const int pos = rank_start[rk] + m;
    const int tok = sorted_toks[pos];
    const int slot = sorted_slots[pos];
    const float w_tok = sorted_wts[pos];

    const uint2 hu = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(down_f16) + (static_cast<size_t>(b) * M_b + m) * hidden + off
    );
    float v[4] = {
        f16_bits_to_f32(hu.x & 0xFFFFu), f16_bits_to_f32(hu.x >> 16),
        f16_bits_to_f32(hu.y & 0xFFFFu), f16_bits_to_f32(hu.y >> 16)
    };
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = exp_d_svh
        ? *reinterpret_cast<const uint2*>(exp_d_svh + static_cast<size_t>(eid) * d_svh_stride_u16 + off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    float* dst = y_moe_slots + (static_cast<size_t>(tok) * top_k_plus1 + slot) * hidden + off;
    *reinterpret_cast<float4*>(dst) = make_float4(
        w_tok * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu)),
        w_tok * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16)),
        w_tok * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu)),
        w_tok * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16))
    );
}

// Single-pass 32x384 WMMA HC ss + down-projection (`K_STEP=64`, direct L1/L2 `fn` reads, `lds_sync()`, `0 B` scratch).
// Grid: `(M.div_ceil(32), S, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 1)
void hc_ss_down_384_f16_wmma_f32(
    const __half* __restrict__ fn_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int num_rows_pad,
    int D,
    int S,
    int M
) {
    __shared__ uint16_t s_a_hi[32][72];
    __shared__ uint16_t s_a_lo[32][72];

    const int m_base = static_cast<int>(blockIdx.x) * 32;
    const int s = static_cast<int>(blockIdx.y);
    if (m_base >= M || s >= S) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int total_dots = num_rows * S;
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* fn_s = reinterpret_cast<const uint16_t*>(fn_f16)
        + static_cast<size_t>(s) * num_rows_pad * D;

    const int sr = tid >> 3;        // 0..31
    const int sk = (tid & 7) << 2;  // 0,4,...,28
    const bool live = (m_base + sr) < M;
    const float* src = live ? (H_m + static_cast<size_t>(m_base + sr) * W + static_cast<size_t>(s) * D + sk) : nullptr;

    float sq = 0.0f;
    f32x8 hi[2][3] = {};
    f32x8 lo[2][3] = {};

    auto load_h_step = [&](int k0, float4 (&nxt)[2]) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int gk = k0 + sk + i * 32;
            nxt[i] = (src && gk + 3 < D)
                ? *reinterpret_cast<const float4*>(src + k0 + i * 32)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };

    float4 next[2];
    load_h_step(0, next);

#pragma nounroll
    for (int k0 = 0; k0 < D; k0 += 64) {
        lds_sync();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float v[4] = {next[i].x, next[i].y, next[i].z, next[i].w};
            sq = __builtin_fmaf(v[0], v[0], sq);
            sq = __builtin_fmaf(v[1], v[1], sq);
            sq = __builtin_fmaf(v[2], v[2], sq);
            sq = __builtin_fmaf(v[3], v[3], sq);
            const __half h0 = __float2half_rn(v[0]);
            const __half h1 = __float2half_rn(v[1]);
            const __half h2 = __float2half_rn(v[2]);
            const __half h3 = __float2half_rn(v[3]);
            const __half l0 = __float2half_rn((v[0] - __half2float(h0)) * 2048.0f);
            const __half l1 = __float2half_rn((v[1] - __half2float(h1)) * 2048.0f);
            const __half l2 = __float2half_rn((v[2] - __half2float(h2)) * 2048.0f);
            const __half l3 = __float2half_rn((v[3] - __half2float(h3)) * 2048.0f);
            *reinterpret_cast<uint2*>(&s_a_hi[sr][sk + i * 32]) = make_uint2(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h0))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h1)) << 16),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h2))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h3)) << 16)
            );
            *reinterpret_cast<uint2*>(&s_a_lo[sr][sk + i * 32]) = make_uint2(
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l0))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l1)) << 16),
                static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l2))
                    | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l3)) << 16)
            );
        }
        lds_sync();
        if (k0 + 64 < D) {
            load_h_step(k0 + 64, next);
        }
#pragma unroll
        for (int kb = 0; kb < 64; kb += 16) {
            const int gk = k0 + kb;
            const f16x16 ah0 = load_f16x16_lds(&s_a_hi[r16][kb]);
            const f16x16 ah1 = load_f16x16_lds(&s_a_hi[16 + r16][kb]);
            const f16x16 al0 = load_f16x16_lds(&s_a_lo[r16][kb]);
            const f16x16 al1 = load_f16x16_lds(&s_a_lo[16 + r16][kb]);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int gr = (wave + 8 * j) * 16 + r16;
                f16x16 b = {};
                if (gr < num_rows && gk + 15 < D) {
                    b = load_f16x16_lds(fn_s + static_cast<size_t>(gr) * D + gk);
                }
#if defined(__AMDGCN__)
                hi[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b, hi[0][j]);
                lo[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al0, b, lo[0][j]);
                hi[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b, hi[1][j]);
                lo[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al1, b, lo[1][j]);
#endif
            }
        }
    }

    sq += __shfl_xor(sq, 1, 32);
    sq += __shfl_xor(sq, 2, 32);
    sq += __shfl_xor(sq, 4, 32);
    if ((tid & 7) == 0 && live) {
        ss_m[static_cast<size_t>(m_base + sr) * S + s] = sq;
    }

#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int gr = (wave + 8 * j) * 16 + r16;
        if (gr < num_rows) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const f32x8 out = hi[i][j] + lo[i][j] * (1.0f / 2048.0f);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m_base + i * 16 + 2 * e + half_lane;
                    if (gm < M) {
                        dots_m[static_cast<size_t>(gm) * total_dots + static_cast<size_t>(gr) * S + s] = out[e];
                    }
                }
            }
        }
    }
}

// 1-pass sorted MoE input prepare: reads x_chunk_f16[tok] ONCE, applies gate/up suh + WHT128 -> moe_xh_g/u[p].
// Grid: `(hidden / 128, (B * top_k).div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_prep_xh_f16_k(
    const __half* __restrict__ x_chunk_f16,    // [B, hidden]
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,
    const int* __restrict__ sorted_exps,
    const int* __restrict__ num_work_tiles,    // [1] = routed_count
    __half* __restrict__ moe_xh_g,             // [total_routed, hidden]
    __half* __restrict__ moe_xh_u,             // [total_routed, hidden]
    int hidden,
    size_t suh_stride_u16
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = static_cast<int>(blockIdx.y) * 4 + wave;
    const int c_off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (c_off >= hidden || p >= num_work_tiles[1]) return;

    const int tok = sorted_toks[p];
    const int ex = sorted_exps[p];
    const uint2 xv = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(x_chunk_f16) + static_cast<size_t>(tok) * hidden + c_off
    );
    const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);

    const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
    const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
    const __half2 gp01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&gsv.x));
    const __half2 gp23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&gsv.y));
    const __half2 up01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&usv.x));
    const __half2 up23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&usv.y));

    float gv[4] = {
        __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
        __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
    };
    float uv[4] = {
        __half2float(__low2half(up01)), __half2float(__high2half(up01)),
        __half2float(__low2half(up23)), __half2float(__high2half(up23))
    };
    wht128_wave32(gv);
    wht128_wave32(uv);

    constexpr float kNorm = 0.088388347648f;
    const __half2 go01 = __halves2half2(__float2half_rn(gv[0] * kNorm), __float2half_rn(gv[1] * kNorm));
    const __half2 go23 = __halves2half2(__float2half_rn(gv[2] * kNorm), __half2float(0.0f) == 0.0f ? __float2half_rn(gv[3] * kNorm) : __float2half_rn(0.0f));
    const __half2 uo01 = __halves2half2(__float2half_rn(uv[0] * kNorm), __float2half_rn(uv[1] * kNorm));
    const __half2 uo23 = __halves2half2(__float2half_rn(uv[2] * kNorm), __float2half_rn(uv[3] * kNorm));

    const size_t dst_off = static_cast<size_t>(p) * hidden + c_off;
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(moe_xh_g) + dst_off) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&go01), *reinterpret_cast<const uint32_t*>(&go23)
    );
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(moe_xh_u) + dst_off) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&uo01), *reinterpret_cast<const uint32_t*>(&uo23)
    );
}

// High-occupancy M_TILE=128 Grouped MoE Gate WMMA reading pre-transformed `moe_xh_g` (`12 KB` LDS, `0 B` scratch).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_128_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g,       // [total_routed, hidden]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    float* __restrict__ moe_gate_out,          // [total_slots, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            uint16_t a[128][24];
            uint16_t b[128][24];
        } tile;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1; // 0..3
    const int w_n = wave & 1;  // 0..1
    const bool active_ms[2] = { (w_m * 16) < wt.count, (64 + w_m * 16) < wt.count };

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g);

    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        lds_sync();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 3;
            const int c2 = (idx & 7) << 1;
            const uint32_t val = (r < wt.count)
                ? *reinterpret_cast<const uint32_t*>(xh_u16 + static_cast<size_t>(wt.start + r) * hidden + a * 16u + c2)
                : 0u;
            *reinterpret_cast<uint32_t*>(&s.tile.a[r][c2]) = val;
        }
        const uint32_t t_idx = prefill_map_tile(
            a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        decode_exl3_tile_to_lds<24>(g_tr, t_idx, exp_k2, cb_id, lane, &s.tile.b[wave * 16]);
        lds_sync();

        const int r16 = lane & 15;
        const f16x16 bf0 = load_f16x16_lds(&s.tile.b[w_n * 64 + 0 + r16][0]);
        const f16x16 bf1 = load_f16x16_lds(&s.tile.b[w_n * 64 + 16 + r16][0]);
        const f16x16 bf2 = load_f16x16_lds(&s.tile.b[w_n * 64 + 32 + r16][0]);
        const f16x16 bf3 = load_f16x16_lds(&s.tile.b[w_n * 64 + 48 + r16][0]);
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            if (active_ms[rt]) {
                const f16x16 af = load_f16x16_lds(&s.tile.a[rt * 64 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
                acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
                acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
                acc[rt][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf2, acc[rt][2]);
                acc[rt][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf3, acc[rt][3]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        for (int wm_s = 0; wm_s < 4; ++wm_s) {
            const int row0 = rt * 64 + wm_s * 16;
            if (row0 < wt.count) {
                lds_sync();
                if (w_m == wm_s) {
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                        wht128_wave32(gv);
                        const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                        *reinterpret_cast<float4*>(moe_gate_out + dst_off) = make_float4(
                            gv[0] * kNorm * gs[0],
                            gv[1] * kNorm * gs[1],
                            gv[2] * kNorm * gs[2],
                            gv[3] * kNorm * gs[3]
                        );
                    }
                }
            }
        }
    }
}

// High-occupancy M_TILE=128 Grouped MoE Up + SwiGLU + WHT128 reading pre-transformed `moe_xh_u` (`12 KB` LDS, `0 B` scratch).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_128_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u,       // [total_routed, hidden]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    const float* __restrict__ moe_gate_in,     // [total_slots, inter]
    __half* __restrict__ mid_xh_sorted,        // [total_slots, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            uint16_t a[128][24];
            uint16_t b[128][24];
        } tile;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const bool active_ms[2] = { (w_m * 16) < wt.count, (64 + w_m * 16) < wt.count };

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u);

    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        lds_sync();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 3;
            const int c2 = (idx & 7) << 1;
            const uint32_t val = (r < wt.count)
                ? *reinterpret_cast<const uint32_t*>(xh_u16 + static_cast<size_t>(wt.start + r) * hidden + a * 16u + c2)
                : 0u;
            *reinterpret_cast<uint32_t*>(&s.tile.a[r][c2]) = val;
        }
        const uint32_t t_idx = prefill_map_tile(
            a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        decode_exl3_tile_to_lds<24>(u_tr, t_idx, exp_k2, cb_id, lane, &s.tile.b[wave * 16]);
        lds_sync();

        const int r16 = lane & 15;
        const f16x16 bf0 = load_f16x16_lds(&s.tile.b[w_n * 64 + 0 + r16][0]);
        const f16x16 bf1 = load_f16x16_lds(&s.tile.b[w_n * 64 + 16 + r16][0]);
        const f16x16 bf2 = load_f16x16_lds(&s.tile.b[w_n * 64 + 32 + r16][0]);
        const f16x16 bf3 = load_f16x16_lds(&s.tile.b[w_n * 64 + 48 + r16][0]);
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            if (active_ms[rt]) {
                const f16x16 af = load_f16x16_lds(&s.tile.a[rt * 64 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
                acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
                acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
                acc[rt][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf2, acc[rt][2]);
                acc[rt][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf3, acc[rt][3]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        for (int wm_s = 0; wm_s < 4; ++wm_s) {
            const int row0 = rt * 64 + wm_s * 16;
            if (row0 < wt.count) {
                lds_sync();
                if (w_m == wm_s) {
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                        const float4 gp = *reinterpret_cast<const float4*>(moe_gate_in + dst_off);
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(uv);
                        const float gvals[4] = {gp.x, gp.y, gp.z, gp.w};
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gval = gvals[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gval / (1.0f + expf(-gval))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        uint2 out_u2;
                        out_u2.x = *reinterpret_cast<uint32_t*>(&h01);
                        out_u2.y = *reinterpret_cast<uint32_t*>(&h23);
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + dst_off) = out_u2;
                    }
                }
            }
        }
    }
}

// High-occupancy M_TILE=128 Grouped MoE Down WMMA + WHT128 + svh + slot scatter (`12 KB` LDS, `0 B` scratch).
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_scatter_128_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_sorted,
    const int* __restrict__ sorted_toks,
    const float* __restrict__ sorted_wts,
    const int* __restrict__ sorted_slots,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    float* __restrict__ y_moe_slots,
    int hidden,
    int inter,
    int top_k_plus1,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            uint16_t a[128][24];
            uint16_t b[128][24];
        } tile;
        float ep[16][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const bool active_ms[2] = { (w_m * 16) < wt.count, (64 + w_m * 16) < wt.count };

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_sorted);
    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        lds_sync();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = threadIdx.x + p * 256;
            const int r = idx >> 3;
            const int c2 = (idx & 7) << 1;
            const uint32_t val = (r < wt.count)
                ? *reinterpret_cast<const uint32_t*>(mid_u16 + static_cast<size_t>(wt.start + r) * inter + a * 16u + c2)
                : 0u;
            *reinterpret_cast<uint32_t*>(&s.tile.a[r][c2]) = val;
        }
        const uint32_t t_idx = prefill_map_tile(
            a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        decode_exl3_tile_to_lds<24>(d_tr, t_idx, exp_k2, cb_id, lane, &s.tile.b[wave * 16]);
        lds_sync();

        const int r16 = lane & 15;
        const f16x16 bf0 = load_f16x16_lds(&s.tile.b[w_n * 64 + 0 + r16][0]);
        const f16x16 bf1 = load_f16x16_lds(&s.tile.b[w_n * 64 + 16 + r16][0]);
        const f16x16 bf2 = load_f16x16_lds(&s.tile.b[w_n * 64 + 32 + r16][0]);
        const f16x16 bf3 = load_f16x16_lds(&s.tile.b[w_n * 64 + 48 + r16][0]);
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) {
            if (active_ms[rt]) {
                const f16x16 af = load_f16x16_lds(&s.tile.a[rt * 64 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
                acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
                acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
                acc[rt][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf2, acc[rt][2]);
                acc[rt][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf3, acc[rt][3]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv0 = f16_bits_to_f32(sv.x & 0xFFFFu);
    const float sv1 = f16_bits_to_f32(sv.x >> 16);
    const float sv2 = f16_bits_to_f32(sv.y & 0xFFFFu);
    const float sv3 = f16_bits_to_f32(sv.y >> 16);

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        for (int wm_s = 0; wm_s < 4; ++wm_s) {
            const int row0 = rt * 64 + wm_s * 16;
            if (row0 < wt.count) {
                lds_sync();
                if (w_m == wm_s) {
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const int tok = sorted_toks[pos_sorted];
                        const int slot = sorted_slots[pos_sorted];
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        float* dst = y_moe_slots + (static_cast<size_t>(tok) * top_k_plus1 + slot) * hidden + out_off;
                        *reinterpret_cast<float4*>(dst) = make_float4(
                            w_tok * (v[0] * kNorm * sv0),
                            w_tok * (v[1] * kNorm * sv1),
                            w_tok * (v[2] * kNorm * sv2),
                            w_tok * (v[3] * kNorm * sv3)
                        );
                    }
                }
            }
        }
    }
}

// Wave-private EXL3 tile decode to FP16 WMMA fragment using wave_sync() only (0 workgroup barriers).
__device__ __forceinline__ f16x16 decode_exl3_tile_wave_frag(
    const uint32_t* __restrict__ trellis_packed,
    uint32_t tile_idx,
    int k2,
    int cb_id,
    int lane,
    uint16_t (*wave_lds)[24]
) {
    decode_exl3_tile_to_lds<24>(trellis_packed, tile_idx, k2, cb_id, lane, wave_lds);
    wave_sync();
    const f16x16 frag = load_f16x16_lds(&wave_lds[lane & 15][0]);
    wave_sync();
    return frag;
}

// Zero-barrier fused Grouped MoE Gate + Up + SwiGLU + WHT128 (M_TILE=64, 17KB LDS, 0 WG barriers in K-loop).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_up_swiglu_64_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_g,       // [total_routed, hidden]
    const __half* __restrict__ moe_xh_u,       // [total_routed, hidden]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,        // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        uint16_t wb[8][16][24];   // 6,144 B wave-private
        struct {
            float g[16][132];
            float u[16][132];
        } ep;                     // 16,896 B epilogue
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xhg_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g);
    const uint16_t* xhu_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u);

    f32x8 acc_g[4] = {};
    f32x8 acc_u[4] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        const uint32_t t_idx = prefill_map_tile(
            a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const f16x16 bfg = decode_exl3_tile_wave_frag(g_tr, t_idx, exp_k2, cb_id, lane, s.wb[wave]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r * 16 < wt.count) {
                const int row = r * 16 + r16;
                const f16x16 af = (row < wt.count)
                    ? load_f16x16_lds(xhg_u16 + static_cast<size_t>(wt.start + row) * hidden + a * 16u)
                    : f16x16{};
#if defined(__AMDGCN__)
                acc_g[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bfg, acc_g[r]);
#endif
            }
        }
        const f16x16 bfu = decode_exl3_tile_wave_frag(u_tr, t_idx, exp_k2, cb_id, lane, s.wb[wave]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r * 16 < wt.count) {
                const int row = r * 16 + r16;
                const f16x16 af = (row < wt.count)
                    ? load_f16x16_lds(xhu_u16 + static_cast<size_t>(wt.start + row) * hidden + a * 16u)
                    : f16x16{};
#if defined(__AMDGCN__)
                acc_u[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bfu, acc_u[r]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row0 = r * 16;
        if (row0 < wt.count) {
            lds_sync();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s.ep.g[2 * e + half_lane][wave * 16 + n_in16] = acc_g[r][e];
                s.ep.u[2 * e + half_lane][wave * 16 + n_in16] = acc_u[r][e];
            }
            lds_sync();
            for (int pass = 0; pass < 2; ++pass) {
                const int rr = pass * 8 + wave;
                if (row0 + rr < wt.count) {
                    const float4 gp = *reinterpret_cast<const float4*>(&s.ep.g[rr][lane * 4]);
                    const float4 up = *reinterpret_cast<const float4*>(&s.ep.u[rr][lane * 4]);
                    float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                    float uv[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(gv);
                    wht128_wave32(uv);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gval = gv[i] * kNorm * gs[i];
                        const float uval = uv[i] * kNorm * us[i];
                        const float act = (gval / (1.0f + expf(-gval))) * uval;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                    const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                    const size_t dst_off = static_cast<size_t>(wt.start + row0 + rr) * inter + out_off;
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + dst_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
    }
}

// Zero-barrier Grouped MoE Down WMMA + WHT128 + direct atomicAdd to y_moe_sum[B, hidden].
// Grid: `(hidden.div_ceil(256), max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_atomic_64_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_sorted,
    const int* __restrict__ sorted_toks,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    float* __restrict__ y_moe_sum,           // [B, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 16;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        uint16_t wb[8][16][24];   //  6,144 B wave-private
        float ep[16][260];        // 16,640 B epilogue
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_sorted);

    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
            const uint32_t b_col = static_cast<uint32_t>(n_blk0 + wave * 2 + nb);
            f16x16 bf = {};
            if (b_col < b_tiles) {
                const uint32_t t_idx = prefill_map_tile(
                    a, b_col, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                bf = decode_exl3_tile_wave_frag(d_tr, t_idx, exp_k2, cb_id, lane, s.wb[wave]);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r * 16 < wt.count) {
                    const int row = r * 16 + r16;
                    const f16x16 af = (row < wt.count)
                        ? load_f16x16_lds(mid_u16 + static_cast<size_t>(wt.start + row) * inter + a * 16u)
                        : f16x16{};
#if defined(__AMDGCN__)
                    acc[nb][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[nb][r]);
#endif
                }
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int h_blk = wave >> 2;
    const int w_loc = wave & 3;
    const int out_off = n_col0 + h_blk * 128 + lane * 4;
    const bool valid_col = (out_off < hidden);
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = (d_svh && valid_col)
        ? *reinterpret_cast<const uint2*>(d_svh + out_off)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row0 = r * 16;
        if (row0 < wt.count) {
            lds_sync();
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.ep[2 * e + half_lane][wave * 32 + nb * 16 + n_in16] = acc[nb][r][e];
                }
            }
            lds_sync();
            for (int pass = 0; pass < 4; ++pass) {
                const int rr = pass * 4 + w_loc;
                if (row0 + rr < wt.count && valid_col) {
                    const int pos_sorted = wt.start + row0 + rr;
                    const int tok = sorted_toks[pos_sorted];
                    const float w_tok = sorted_wts[pos_sorted];
                    const float4 pv = *reinterpret_cast<const float4*>(&s.ep[rr][h_blk * 128 + lane * 4]);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    float* dst = y_moe_sum + static_cast<size_t>(tok) * hidden + out_off;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        atomicAdd(dst + i, w_tok * (v[i] * kNorm * sv_f[i]));
                    }
                }
            }
        }
    }
}

// Single-pass HC inject from pre-reduced y_moe_sum[B, hidden].
// Grid: `(hidden / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_hc_inject_sum_prefill_f32(
    float* __restrict__ hc_h,               // [M, S, hidden]
    const float* __restrict__ y_moe_sum,    // [M, hidden]
    const float* __restrict__ hc_inj,       // [M, S]
    int M,
    int hidden,
    int hc_streams
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gm = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (gm >= M || off >= hidden) return;

    const float4 y_sum = *reinterpret_cast<const float4*>(y_moe_sum + static_cast<size_t>(gm) * hidden + off);
    float* h_tok = hc_h + static_cast<size_t>(gm) * hc_streams * hidden;
    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    for (int s = 0; s < hc_streams; ++s) {
        const float inj = inj_tok[s];
        float* dst = h_tok + static_cast<size_t>(s) * hidden + off;
        float4 cur = *reinterpret_cast<const float4*>(dst);
        cur.x = __builtin_fmaf(inj, y_sum.x, cur.x);
        cur.y = __builtin_fmaf(inj, y_sum.y, cur.y);
        cur.z = __builtin_fmaf(inj, y_sum.z, cur.z);
        cur.w = __builtin_fmaf(inj, y_sum.w, cur.w);
        *reinterpret_cast<float4*>(dst) = cur;
    }
}

// Fragment-blocked Q8->FP16 dequant of HC fn_q8 into [S, num_rows_pad/16, D/16, 16, 16].
// Grid: `(num_rows_pad, S, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_dequant_fn_fb_f16_k(
    const uint8_t* __restrict__ fn_u8,
    const uint16_t* __restrict__ fn_sc,
    __half* __restrict__ fn_fb_out,
    int num_rows,
    int D,
    int S
) {
    const int gr = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    if (s >= S) return;

    const int sc_groups = D >> 6;
    const int nr_tiles = static_cast<int>(gridDim.x) >> 4;
    const int d_tiles = D >> 4;
    const size_t W = static_cast<size_t>(S) * D;
    uint16_t* dst_s = reinterpret_cast<uint16_t*>(fn_fb_out)
        + ((static_cast<size_t>(s) * nr_tiles + (gr >> 4)) * d_tiles) * 256u
        + static_cast<size_t>(gr & 15) * 16u;

    if (gr >= num_rows) {
        for (int c4 = tid * 4; c4 + 3 < D; c4 += 256 * 4) {
            uint16_t* dst = dst_s + static_cast<size_t>(c4 >> 4) * 256u + (c4 & 15);
            *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
        }
        return;
    }

    const uint8_t* src_u8 = fn_u8 + static_cast<size_t>(gr) * W + static_cast<size_t>(s) * D;
    const uint16_t* src_sc = fn_sc + (static_cast<size_t>(gr) * S + s) * sc_groups;
    for (int c4 = tid * 4; c4 + 3 < D; c4 += 256 * 4) {
        const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&src_sc[c4 >> 6]);
        const uint32_t wu = *reinterpret_cast<const uint32_t*>(src_u8 + c4);
        uint16_t out16[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bv = static_cast<int>((wu >> (i * 8)) & 0xFFu) - 128;
            const _Float16 h = static_cast<_Float16>(static_cast<float>(bv)) * sc_h;
            out16[i] = *reinterpret_cast<const uint16_t*>(&h);
        }
        uint16_t* dst = dst_s + static_cast<size_t>(c4 >> 4) * 256u + (c4 & 15);
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out16);
    }
}

// Single-pass 64x384 Single-FP16 WMMA HC ss + down-projection reading fragment-blocked fn_fb (`0 B` scratch).
// Grid: `(M.div_ceil(64), S, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_ss_down_384_fb_f16_wmma_f32(
    const __half* __restrict__ fn_fb_f16,
    const float* __restrict__ H_m,
    float* __restrict__ dots_m,
    float* __restrict__ ss_m,
    int num_rows,
    int num_rows_pad,
    int D,
    int S,
    int M
) {
    __shared__ uint16_t s_a[64][72];

    const int m_base = static_cast<int>(blockIdx.x) * 64;
    const int s = static_cast<int>(blockIdx.y);
    if (m_base >= M || s >= S) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int total_dots = num_rows * S;
    const int nr_tiles = num_rows_pad >> 4;
    const int d_tiles = D >> 4;
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* fn_s = reinterpret_cast<const uint16_t*>(fn_fb_f16)
        + static_cast<size_t>(s) * nr_tiles * d_tiles * 256u;

    const int sr0 = tid >> 4;       // 0..15
    const int sk = (tid & 15) << 2; // 0,4,...,60
    const float* H_s = H_m + static_cast<size_t>(s) * D;

    float sq[4] = {};
    f32x8 acc[4][3] = {};

#pragma nounroll
    for (int k0 = 0; k0 < D; k0 += 64) {
        lds_sync();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 16 + sr0;
            const int gm = m_base + r;
            uint2 hu2 = make_uint2(0u, 0u);
            if (gm < M && k0 + sk + 3 < D) {
                const float4 v4 = *reinterpret_cast<const float4*>(H_s + static_cast<size_t>(gm) * W + k0 + sk);
                sq[p] = __builtin_fmaf(v4.x, v4.x, sq[p]);
                sq[p] = __builtin_fmaf(v4.y, v4.y, sq[p]);
                sq[p] = __builtin_fmaf(v4.z, v4.z, sq[p]);
                sq[p] = __builtin_fmaf(v4.w, v4.w, sq[p]);
                const __half2 h01 = __halves2half2(__float2half_rn(v4.x), __float2half_rn(v4.y));
                const __half2 h23 = __halves2half2(__float2half_rn(v4.z), __float2half_rn(v4.w));
                hu2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            *reinterpret_cast<uint2*>(&s_a[r][sk]) = hu2;
        }
        lds_sync();

#pragma unroll
        for (int kb = 0; kb < 64; kb += 16) {
            const int kt = (k0 + kb) >> 4;
            const f16x16 a0 = load_f16x16_lds(&s_a[0 + r16][kb]);
            const f16x16 a1 = load_f16x16_lds(&s_a[16 + r16][kb]);
            const f16x16 a2 = load_f16x16_lds(&s_a[32 + r16][kb]);
            const f16x16 a3 = load_f16x16_lds(&s_a[48 + r16][kb]);
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int nt = wave + 8 * j;
                f16x16 b = {};
                if (nt * 16 < num_rows) {
                    b = load_f16x16_lds(
                        fn_s + (static_cast<size_t>(nt) * d_tiles + kt) * 256u + static_cast<size_t>(r16) * 16u
                    );
                }
#if defined(__AMDGCN__)
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
                acc[2][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc[2][j]);
                acc[3][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b, acc[3][j]);
#endif
            }
        }
    }

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        sq[p] += __shfl_xor(sq[p], 1, 32);
        sq[p] += __shfl_xor(sq[p], 2, 32);
        sq[p] += __shfl_xor(sq[p], 4, 32);
        sq[p] += __shfl_xor(sq[p], 8, 32);
        const int gm = m_base + p * 16 + sr0;
        if ((tid & 15) == 0 && gm < M) {
            ss_m[static_cast<size_t>(gm) * S + s] = sq[p];
        }
    }

#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int gr = (wave + 8 * j) * 16 + r16;
        if (gr < num_rows) {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m_base + mt * 16 + 2 * e + half_lane;
                    if (gm < M) {
                        dots_m[static_cast<size_t>(gm) * total_dots + static_cast<size_t>(gr) * S + s] = acc[mt][j][e];
                    }
                }
            }
        }
    }
}

// Fragment-blocked Q8->FP16 dequant of HC up_q8 into [S, D/16, L/16, 16, 16].
// Grid: `(L / 32, D / 32, S)`, Block: `(64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64)
void hc_dequant_up_fb_f16_k(
    const uint8_t* __restrict__ up_packed_u8,
    const uint16_t* __restrict__ up_sc,
    __half* __restrict__ up_fb_out,
    int D,
    int L,
    int S
) {
    const int g = static_cast<int>(blockIdx.x);
    const int db = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    const int G = L >> 5;
    const int d_blocks = D >> 5;
    if (g >= G || db >= d_blocks || s >= S) return;

    const int ld_d = threadIdx.x & 31;
    const int ld_kh = threadIdx.x >> 5;
    const int d = db * 32 + ld_d;
    const uint16_t sc_u16 = up_sc[(static_cast<size_t>(s) * G + g) * D + d];
    const _Float16 sc_h = *reinterpret_cast<const _Float16*>(&sc_u16);
    const size_t q_base = ((((static_cast<size_t>(s) * G + g) * d_blocks + db) * 2 + ld_kh) * 32 + ld_d) * 16;
    const uint4 w4 = *reinterpret_cast<const uint4*>(up_packed_u8 + q_base);
    const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
    uint16_t out16[16];
#pragma unroll
    for (int w_i = 0; w_i < 4; ++w_i) {
        const uint32_t wu = ww[w_i];
#pragma unroll
        for (int b_i = 0; b_i < 4; ++b_i) {
            const int byte_v = static_cast<int>((wu >> (b_i * 8)) & 0xFFu) - 128;
            const _Float16 hval = static_cast<_Float16>(static_cast<float>(byte_v)) * sc_h;
            out16[w_i * 4 + b_i] = *reinterpret_cast<const uint16_t*>(&hval);
        }
    }
    const int d_tile = d >> 4;
    const int k_tile = (g * 32 + ld_kh * 16) >> 4;
    const int d_tiles = D >> 4;
    const int l_tiles = L >> 4;
    uint16_t* dst = reinterpret_cast<uint16_t*>(up_fb_out)
        + (((static_cast<size_t>(s) * d_tiles + d_tile) * l_tiles + k_tile) * 256u)
        + static_cast<size_t>(d & 15) * 16u;
    *reinterpret_cast<uint4*>(dst + 0) = *reinterpret_cast<const uint4*>(&out16[0]);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&out16[8]);
}

extern "C" __global__ __launch_bounds__(64)
void hc_dequant_up_fb_q4_f16_k(
    const uint8_t* __restrict__ up_packed_u4,
    const uint16_t* __restrict__ up_sc,
    __half* __restrict__ up_fb_out,
    int D,
    int L,
    int S
) {
    const int g = static_cast<int>(blockIdx.x);
    const int db = static_cast<int>(blockIdx.y);
    const int s = static_cast<int>(blockIdx.z);
    if (g >= (L >> 5) || db >= (D >> 5) || s >= S) return;

    const int ld_d = threadIdx.x & 31;
    const int ld_kh = threadIdx.x >> 5;
    const int d = db * 32 + ld_d;
    uint16_t out16[16];
    hc_dequant_up_q4_half16(up_packed_u4, up_sc, g, db, s, ld_d, ld_kh, D, L, out16);
    const int d_tile = d >> 4;
    const int k_tile = (g * 32 + ld_kh * 16) >> 4;
    const int d_tiles = D >> 4;
    const int l_tiles = L >> 4;
    uint16_t* dst = reinterpret_cast<uint16_t*>(up_fb_out)
        + (((static_cast<size_t>(s) * d_tiles + d_tile) * l_tiles + k_tile) * 256u)
        + static_cast<size_t>(d & 15) * 16u;
    *reinterpret_cast<uint4*>(dst + 0) = *reinterpret_cast<const uint4*>(&out16[0]);
    *reinterpret_cast<uint4*>(dst + 8) = *reinterpret_cast<const uint4*>(&out16[8]);
}

// Fused Fragment-Blocked HC Up + Sigmoid Stream Mix (0 B LDS, 0 barriers, writes FP32 + FP16 outputs).
// Grid: `(D / 16, M.div_ceil(256), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_fb_prefill_f16_f32(
    const __half* __restrict__ up_fb_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    const int d_tile = static_cast<int>(blockIdx.x);
    const int d_tiles = D >> 4;
    if (d_tile >= d_tiles) return;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int m_base = static_cast<int>(blockIdx.y) * 256 + wave * 32;
    if (m_base >= M) return;

    const int gd = d_tile * 16 + r16;
    const int l_tiles = L >> 4;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_fb_f16);

    f32x8 acc00 = {}, acc01 = {}, acc02 = {}, acc03 = {};
    f32x8 acc10 = {}, acc11 = {}, acc12 = {}, acc13 = {};

#pragma nounroll
    for (int kt = 0; kt < l_tiles; ++kt) {
        const int row0 = m_base + r16;
        const int row1 = m_base + 16 + r16;
        const f16x16 ah0 = (row0 < M) ? load_f16x16_lds(t_u16 + static_cast<size_t>(row0) * L + kt * 16) : f16x16{};
        const f16x16 ah1 = (row1 < M) ? load_f16x16_lds(t_u16 + static_cast<size_t>(row1) * L + kt * 16) : f16x16{};
        auto load_b = [&](int st) -> f16x16 {
            return (st < S)
                ? load_f16x16_lds(up_u16 + (((static_cast<size_t>(st) * d_tiles + d_tile) * l_tiles + kt) * 256u) + static_cast<size_t>(r16) * 16u)
                : f16x16{};
        };
        const f16x16 b0 = load_b(0);
        const f16x16 b1 = load_b(1);
        const f16x16 b2 = load_b(2);
        const f16x16 b3 = load_b(3);
#if defined(__AMDGCN__)
        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b0, acc00);
        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b0, acc10);
        if (S > 1) {
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b1, acc01);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b1, acc11);
        }
        if (S > 2) {
            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b2, acc02);
            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b2, acc12);
        }
        if (S > 3) {
            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b3, acc03);
            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b3, acc13);
        }
#endif
    }

    const float nrm0 = (0 < S) ? (1.0f + f16_bits_to_f32(norm_f16[0 * D + gd])) : 0.0f;
    const float nrm1 = (1 < S) ? (1.0f + f16_bits_to_f32(norm_f16[1 * D + gd])) : 0.0f;
    const float nrm2 = (2 < S) ? (1.0f + f16_bits_to_f32(norm_f16[2 * D + gd])) : 0.0f;
    const float nrm3 = (3 < S) ? (1.0f + f16_bits_to_f32(norm_f16[3 * D + gd])) : 0.0f;
    const float inv_s = 1.0f / static_cast<float>(S);
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

    auto emit_tile = [&](int mt, const f32x8& g0, const f32x8& g1, const f32x8& g2, const f32x8& g3) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gm = m_base + mt * 16 + 2 * e + half_lane;
            if (gm < M) {
                const float* H_gm = H_m + static_cast<size_t>(gm) * W;
                const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
                auto load_h = [&](int st) -> float {
                    return H_hi_u16
                        ? f16_bits_to_f32(H_hi_u16[(static_cast<size_t>(st) * M + gm) * D + gd])
                        : H_gm[static_cast<size_t>(st) * D + gd];
                };
                float sum = 0.0f;
                if (S > 0) sum += (1.0f / (1.0f + expf(-g0[e]))) * load_h(0) * inv_gm[0] * nrm0;
                if (S > 1) sum += (1.0f / (1.0f + expf(-g1[e]))) * load_h(1) * inv_gm[1] * nrm1;
                if (S > 2) sum += (1.0f / (1.0f + expf(-g2[e]))) * load_h(2) * inv_gm[2] * nrm2;
                if (S > 3) sum += (1.0f / (1.0f + expf(-g3[e]))) * load_h(3) * inv_gm[3] * nrm3;
                const __half hh = __float2half_rn(sum * inv_s);
                const size_t out_idx = static_cast<size_t>(gm) * D + gd;
                if (x_out_m) {
                    x_out_m[out_idx] = __half2float(hh);
                }
                if (x_out_f16_opt) {
                    reinterpret_cast<uint16_t*>(x_out_f16_opt)[out_idx] = *reinterpret_cast<const uint16_t*>(&hh);
                }
            }
        }
    };
    emit_tile(0, acc00, acc01, acc02, acc03);
    if (m_base + 16 < M) {
        emit_tile(1, acc10, acc11, acc12, acc13);
    }
}

// 64-col coalesced Fragment-Blocked HC Up + Sigmoid Stream Mix (4 x_n waves span 128B cache line).
// Grid: `(D / 64, M.div_ceil(64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_fb64_prefill_f16_f32(
    const __half* __restrict__ up_fb_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int d_tile = static_cast<int>(blockIdx.x) * 4 + w_n;
    const int d_tiles = D >> 4;
    if (d_tile >= d_tiles) return;

    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int m_base = static_cast<int>(blockIdx.y) * 64 + w_m * 32;
    if (m_base >= M) return;

    const int gd = d_tile * 16 + r16;
    const int l_tiles = L >> 4;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_fb_f16);

    f32x8 acc00 = {}, acc01 = {}, acc02 = {}, acc03 = {};
    f32x8 acc10 = {}, acc11 = {}, acc12 = {}, acc13 = {};

#pragma nounroll
    for (int kt = 0; kt < l_tiles; ++kt) {
        const int row0 = m_base + r16;
        const int row1 = m_base + 16 + r16;
        const f16x16 ah0 = (row0 < M) ? load_f16x16_lds(t_u16 + static_cast<size_t>(row0) * L + kt * 16) : f16x16{};
        const f16x16 ah1 = (row1 < M) ? load_f16x16_lds(t_u16 + static_cast<size_t>(row1) * L + kt * 16) : f16x16{};
        auto load_b = [&](int st) -> f16x16 {
            return (st < S)
                ? load_f16x16_lds(up_u16 + (((static_cast<size_t>(st) * d_tiles + d_tile) * l_tiles + kt) * 256u) + static_cast<size_t>(r16) * 16u)
                : f16x16{};
        };
        const f16x16 b0 = load_b(0);
        const f16x16 b1 = load_b(1);
        const f16x16 b2 = load_b(2);
        const f16x16 b3 = load_b(3);
#if defined(__AMDGCN__)
        acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b0, acc00);
        acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b0, acc10);
        if (S > 1) {
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b1, acc01);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b1, acc11);
        }
        if (S > 2) {
            acc02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b2, acc02);
            acc12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b2, acc12);
        }
        if (S > 3) {
            acc03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b3, acc03);
            acc13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b3, acc13);
        }
#endif
    }

    const float nrm0 = (0 < S) ? (1.0f + f16_bits_to_f32(norm_f16[0 * D + gd])) : 0.0f;
    const float nrm1 = (1 < S) ? (1.0f + f16_bits_to_f32(norm_f16[1 * D + gd])) : 0.0f;
    const float nrm2 = (2 < S) ? (1.0f + f16_bits_to_f32(norm_f16[2 * D + gd])) : 0.0f;
    const float nrm3 = (3 < S) ? (1.0f + f16_bits_to_f32(norm_f16[3 * D + gd])) : 0.0f;
    const float inv_s = 1.0f / static_cast<float>(S);
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

    auto emit_tile = [&](int mt, const f32x8& g0, const f32x8& g1, const f32x8& g2, const f32x8& g3) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gm = m_base + mt * 16 + 2 * e + half_lane;
            if (gm < M) {
                const float* H_gm = H_m + static_cast<size_t>(gm) * W;
                const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
                auto load_h = [&](int st) -> float {
                    return H_hi_u16
                        ? f16_bits_to_f32(H_hi_u16[(static_cast<size_t>(st) * M + gm) * D + gd])
                        : H_gm[static_cast<size_t>(st) * D + gd];
                };
                float sum = 0.0f;
                if (S > 0) sum += (1.0f / (1.0f + expf(-g0[e]))) * load_h(0) * inv_gm[0] * nrm0;
                if (S > 1) sum += (1.0f / (1.0f + expf(-g1[e]))) * load_h(1) * inv_gm[1] * nrm1;
                if (S > 2) sum += (1.0f / (1.0f + expf(-g2[e]))) * load_h(2) * inv_gm[2] * nrm2;
                if (S > 3) sum += (1.0f / (1.0f + expf(-g3[e]))) * load_h(3) * inv_gm[3] * nrm3;
                const __half hh = __float2half_rn(sum * inv_s);
                const size_t out_idx = static_cast<size_t>(gm) * D + gd;
                if (x_out_m) {
                    x_out_m[out_idx] = __half2float(hh);
                }
                if (x_out_f16_opt) {
                    reinterpret_cast<uint16_t*>(x_out_f16_opt)[out_idx] = *reinterpret_cast<const uint16_t*>(&hh);
                }
            }
        }
    };
    emit_tile(0, acc00, acc01, acc02, acc03);
    if (m_base + 16 < M) {
        emit_tile(1, acc10, acc11, acc12, acc13);
    }
}

// 64-col coalesced Fragment-Blocked HC Up + Sigmoid Stream Mix with LDS-staged t_f16 (<= 128 VGPRs, 3 KB LDS).
// Grid: `(D / 64, M.div_ceil(64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_fb_d64_k(
    const __half* __restrict__ up_fb_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    __shared__ alignas(16) uint16_t s_t[64][24]; // 3,072 B
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int d_tile = static_cast<int>(blockIdx.x) * 4 + w_n;
    const int d_tiles = D >> 4;
    const int m_blk = static_cast<int>(blockIdx.y) * 64;
    if (m_blk >= M) return;

    const int m_base = m_blk + w_m * 32;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int t_r = static_cast<int>(threadIdx.x) >> 2;
    const int t_c = (static_cast<int>(threadIdx.x) & 3) << 2;
    const int l_tiles = L >> 4;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_fb_f16);

    f32x8 acc00 = {}, acc01 = {}, acc02 = {}, acc03 = {};
    f32x8 acc10 = {}, acc11 = {}, acc12 = {}, acc13 = {};

#pragma nounroll
    for (int kt = 0; kt < l_tiles; ++kt) {
        const uint2 tv = ((m_blk + t_r) < M)
            ? *reinterpret_cast<const uint2*>(t_u16 + static_cast<size_t>(m_blk + t_r) * L + kt * 16 + t_c)
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&s_t[t_r][t_c]) = tv;
        lds_sync();

        if (d_tile < d_tiles && m_base < M) {
            const f16x16 ah0 = load_f16x16_lds(&s_t[w_m * 32 + r16][0]);
            const f16x16 ah1 = load_f16x16_lds(&s_t[w_m * 32 + 16 + r16][0]);
            auto load_b = [&](int st) -> f16x16 {
                return load_f16x16_lds(
                    up_u16 + (((static_cast<size_t>(st) * d_tiles + d_tile) * l_tiles + kt) * 256u) + static_cast<size_t>(r16) * 16u
                );
            };
            {
                const f16x16 b0 = load_b(0);
#if defined(__AMDGCN__)
                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b0, acc00);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b0, acc10);
#endif
            }
            if (S > 1) {
                const f16x16 b1 = load_b(1);
#if defined(__AMDGCN__)
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b1, acc01);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b1, acc11);
#endif
            }
            if (S > 2) {
                const f16x16 b2 = load_b(2);
#if defined(__AMDGCN__)
                acc02 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b2, acc02);
                acc12 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b2, acc12);
#endif
            }
            if (S > 3) {
                const f16x16 b3 = load_b(3);
#if defined(__AMDGCN__)
                acc03 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b3, acc03);
                acc13 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b3, acc13);
#endif
            }
        }
        lds_sync();
    }

    if (d_tile >= d_tiles || m_base >= M) return;
    const int gd = d_tile * 16 + r16;
    const float nrm0 = (0 < S) ? (1.0f + f16_bits_to_f32(norm_f16[0 * D + gd])) : 0.0f;
    const float nrm1 = (1 < S) ? (1.0f + f16_bits_to_f32(norm_f16[1 * D + gd])) : 0.0f;
    const float nrm2 = (2 < S) ? (1.0f + f16_bits_to_f32(norm_f16[2 * D + gd])) : 0.0f;
    const float nrm3 = (3 < S) ? (1.0f + f16_bits_to_f32(norm_f16[3 * D + gd])) : 0.0f;
    const float inv_s = 1.0f / static_cast<float>(S);
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

    auto emit_tile = [&](int mt, const f32x8& g0, const f32x8& g1, const f32x8& g2, const f32x8& g3) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gm = m_base + mt * 16 + 2 * e + half_lane;
            if (gm < M) {
                const float* H_gm = H_m + static_cast<size_t>(gm) * W;
                const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
                auto load_h = [&](int st) -> float {
                    return H_hi_u16
                        ? f16_bits_to_f32(H_hi_u16[(static_cast<size_t>(st) * M + gm) * D + gd])
                        : H_gm[static_cast<size_t>(st) * D + gd];
                };
                float sum = 0.0f;
                if (S > 0) sum += (1.0f / (1.0f + expf(-g0[e]))) * load_h(0) * inv_gm[0] * nrm0;
                if (S > 1) sum += (1.0f / (1.0f + expf(-g1[e]))) * load_h(1) * inv_gm[1] * nrm1;
                if (S > 2) sum += (1.0f / (1.0f + expf(-g2[e]))) * load_h(2) * inv_gm[2] * nrm2;
                if (S > 3) sum += (1.0f / (1.0f + expf(-g3[e]))) * load_h(3) * inv_gm[3] * nrm3;
                const __half hh = __float2half_rn(sum * inv_s);
                const size_t out_idx = static_cast<size_t>(gm) * D + gd;
                if (x_out_m) {
                    x_out_m[out_idx] = __half2float(hh);
                }
                if (x_out_f16_opt) {
                    reinterpret_cast<uint16_t*>(x_out_f16_opt)[out_idx] = *reinterpret_cast<const uint16_t*>(&hh);
                }
            }
        }
    };
    emit_tile(0, acc00, acc01, acc02, acc03);
    if (m_base + 16 < M) {
        emit_tile(1, acc10, acc11, acc12, acc13);
    }
}

// 64-col coalesced LDS-tiled HC Up + Sigmoid Stream Mix reading row-major [S, D, L] up_f16 (25,600 B LDS, 2 blocks/CU).
// Grid: `(D / 64, M.div_ceil(64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_fb_d64_v2_k(
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t s_t[64][40];      //  5,120 B
            alignas(16) uint16_t s_up[4][64][40];  // 20,480 B -> 25,600 B (<= 32,768 B)
        } gemm;
        alignas(16) float s_g[4][16][68];          // 17,408 B
    } u;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2; // 0..1 (32 tokens = 2 M-tiles)
    const int w_n = wave & 3;  // 0..3 (16 D-cols = 1 N-tile)
    const int d0 = static_cast<int>(blockIdx.x) * 64;
    const int m_blk = static_cast<int>(blockIdx.y) * 64;
    if (d0 >= D || m_blk >= M) return;

    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int t_r = tid >> 2;
    const int t_c = (tid & 3) << 3;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_f16);

    f32x8 acc[2][4] = {};

#pragma nounroll
    for (int k32 = 0; k32 < L; k32 += 32) {
        const uint4 tv = (m_blk + t_r < M && k32 + t_c < L)
            ? *reinterpret_cast<const uint4*>(t_u16 + static_cast<size_t>(m_blk + t_r) * L + k32 + t_c)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&u.gemm.s_t[t_r][t_c]) = tv;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
                const uint4 uv = (d0 + t_r < D && k32 + t_c < L)
                    ? *reinterpret_cast<const uint4*>(
                        up_u16 + (static_cast<size_t>(st) * D + d0 + t_r) * L + k32 + t_c
                    )
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&u.gemm.s_up[st][t_r][t_c]) = uv;
            }
        }
        lds_sync();

#pragma unroll
        for (int k_sub = 0; k_sub < 32; k_sub += 16) {
            const f16x16 ah0 = load_f16x16_lds(&u.gemm.s_t[w_m * 32 +  0 + r16][k_sub]);
            const f16x16 ah1 = load_f16x16_lds(&u.gemm.s_t[w_m * 32 + 16 + r16][k_sub]);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
                    const f16x16 b_st = load_f16x16_lds(&u.gemm.s_up[st][w_n * 16 + r16][k_sub]);
#if defined(__AMDGCN__)
                    acc[0][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b_st, acc[0][st]);
                    acc[1][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b_st, acc[1][st]);
#endif
                }
            }
        }
        lds_sync();
    }

    const int ep_r = tid >> 4;        // 0..15
    const int ep_c4 = (tid & 15) * 4; // 0, 4, ..., 60
    float nrm_f[4][4] = {};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (st < S) {
            const uint2 nu = *reinterpret_cast<const uint2*>(norm_f16 + static_cast<size_t>(st) * D + d0 + ep_c4);
            nrm_f[st][0] = 1.0f + f16_bits_to_f32(nu.x & 0xFFFFu);
            nrm_f[st][1] = 1.0f + f16_bits_to_f32(nu.x >> 16);
            nrm_f[st][2] = 1.0f + f16_bits_to_f32(nu.y & 0xFFFFu);
            nrm_f[st][3] = 1.0f + f16_bits_to_f32(nu.y >> 16);
        }
    }
    const float inv_s = 1.0f / static_cast<float>(S);
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

#pragma unroll
    for (int mt_pass = 0; mt_pass < 4; ++mt_pass) {
        if (m_blk + mt_pass * 16 >= M) break;
        if (mt_pass > 0) lds_sync();
        if (w_m == (mt_pass >> 1)) {
            const int mt = mt_pass & 1;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float g = acc[mt][st][e];
                        u.s_g[st][2 * e + half_lane][w_n * 16 + r16] = 1.0f / (1.0f + expf(-g));
                    }
                }
            }
        }
        lds_sync();
        const int gm = m_blk + mt_pass * 16 + ep_r;
        if (gm < M) {
            const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
            const float* H_gm = H_m + static_cast<size_t>(gm) * W;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
                    const float inv = inv_gm[st];
                    const float4 sig = *reinterpret_cast<const float4*>(&u.s_g[st][ep_r][ep_c4]);
                    if (H_hi_u16) {
                        const uint2 hv = *reinterpret_cast<const uint2*>(
                            H_hi_u16 + (static_cast<size_t>(st) * M + gm) * D + d0 + ep_c4
                        );
                        sum0 += sig.x * f16_bits_to_f32(hv.x & 0xFFFFu) * inv * nrm_f[st][0];
                        sum1 += sig.y * f16_bits_to_f32(hv.x >> 16) * inv * nrm_f[st][1];
                        sum2 += sig.z * f16_bits_to_f32(hv.y & 0xFFFFu) * inv * nrm_f[st][2];
                        sum3 += sig.w * f16_bits_to_f32(hv.y >> 16) * inv * nrm_f[st][3];
                    } else {
                        const float4 hv = *reinterpret_cast<const float4*>(
                            H_gm + static_cast<size_t>(st) * D + d0 + ep_c4
                        );
                        sum0 += sig.x * hv.x * inv * nrm_f[st][0];
                        sum1 += sig.y * hv.y * inv * nrm_f[st][1];
                        sum2 += sig.z * hv.z * inv * nrm_f[st][2];
                        sum3 += sig.w * hv.w * inv * nrm_f[st][3];
                    }
                }
            }
            const __half h0 = __float2half_rn(sum0 * inv_s);
            const __half h1 = __float2half_rn(sum1 * inv_s);
            const __half h2 = __float2half_rn(sum2 * inv_s);
            const __half h3 = __float2half_rn(sum3 * inv_s);
            const size_t out_off = static_cast<size_t>(gm) * D + d0 + ep_c4;
            if (x_out_f16_opt) {
                const uint2 pk = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h3)) << 16)
                );
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(x_out_f16_opt) + out_off) = pk;
            }
            if (x_out_m) {
                *reinterpret_cast<float4*>(x_out_m + out_off) = make_float4(
                    __half2float(h0), __half2float(h1), __half2float(h2), __half2float(h3)
                );
            }
        }
    }
}

// Build inverse map inv_map[tok * top_k + slot] = sorted_pos p for routed MoE slots.
// Grid: `(total_slots.div_ceil(256), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_build_inv_map_k(
    const int* __restrict__ sorted_toks,
    const int* __restrict__ sorted_slots,
    const int* __restrict__ num_work_tiles,
    int* __restrict__ inv_map,
    int top_k
) {
    const int p = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (p >= num_work_tiles[1]) return;
    const int tok = sorted_toks[p];
    const int slot = sorted_slots[p];
    inv_map[tok * top_k + slot] = p;
}

// 1-pass sorted MoE input prepare in coalesced PACKED_X layout `[hidden/16, total_routed, 16]` FP16.
// Grid: `(hidden / 128, (B * top_k).div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_packed_f16_k(
    const __half* __restrict__ x_chunk_f16,    // [B, hidden]
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,
    const int* __restrict__ sorted_exps,
    const int* __restrict__ num_work_tiles,    // [1] = total_routed
    __half* __restrict__ moe_xh_g,             // [hidden/16, total_routed, 16]
    __half* __restrict__ moe_xh_u,             // [hidden/16, total_routed, 16]
    int hidden,
    size_t suh_stride_u16
) {
    __shared__ uint16_t s_g[8][136];
    __shared__ uint16_t s_u[8][136];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const int p0 = static_cast<int>(blockIdx.y) * 8;
    const int p = p0 + wave;
    const int c_off = bx * 128 + lane * 4;
    const int total_routed = num_work_tiles[1];
    if (bx * 128 >= hidden || p0 >= total_routed) return;

    if (p < total_routed) {
        const int tok = sorted_toks[p];
        const int ex = sorted_exps[p];
        const uint2 xv = *reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(x_chunk_f16) + static_cast<size_t>(tok) * hidden + c_off
        );
        const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);

        const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
        const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
        const __half2 gp01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&gsv.x));
        const __half2 gp23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&gsv.y));
        const __half2 up01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&usv.x));
        const __half2 up23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&usv.y));

        float gv[4] = {
            __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
            __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
        };
        float uv[4] = {
            __half2float(__low2half(up01)), __half2float(__high2half(up01)),
            __half2float(__low2half(up23)), __half2float(__high2half(up23))
        };
        wht128_wave32(gv);
        wht128_wave32(uv);

        constexpr float kNorm = 0.088388347648f;
        const __half2 go01 = __halves2half2(__float2half_rn(gv[0] * kNorm), __float2half_rn(gv[1] * kNorm));
        const __half2 go23 = __halves2half2(__float2half_rn(gv[2] * kNorm), __float2half_rn(gv[3] * kNorm));
        const __half2 uo01 = __halves2half2(__float2half_rn(uv[0] * kNorm), __float2half_rn(uv[1] * kNorm));
        const __half2 uo23 = __halves2half2(__float2half_rn(uv[2] * kNorm), __float2half_rn(uv[3] * kNorm));

        *reinterpret_cast<uint2*>(&s_g[wave][lane * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&go01), *reinterpret_cast<const uint32_t*>(&go23)
        );
        *reinterpret_cast<uint2*>(&s_u[wave][lane * 4]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&uo01), *reinterpret_cast<const uint32_t*>(&uo23)
        );
    }
    lds_sync();
    const int rr = lane >> 2;
    const int c4 = (lane & 3) * 4;
    if (p0 + rr < total_routed) {
        const size_t dst_off = (static_cast<size_t>(bx * 8 + wave) * total_routed + p0 + rr) * 16u + c4;
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(moe_xh_g) + dst_off) =
            *reinterpret_cast<const uint2*>(&s_g[rr][wave * 16 + c4]);
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(moe_xh_u) + dst_off) =
            *reinterpret_cast<const uint2*>(&s_u[rr][wave * 16 + c4]);
    }
}

// Shared p-sorted coalesced MoE WHT128(x_f16 * exp_suh) -> moe_xh_g, moe_xh_u[total_routed, hidden] (0 LDS, 0 barriers).
__device__ __forceinline__ void moe_prep_xh_sorted_p_core(
    const __half* __restrict__ x_chunk_f16,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,
    const int* __restrict__ sorted_exps,
    int total_routed,
    __half* __restrict__ moe_xh_g,
    __half* __restrict__ moe_xh_u,
    int hidden,
    size_t suh_stride_u16
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = static_cast<int>(blockIdx.y) * 8 + wave;
    const int c_off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (c_off >= hidden || p >= total_routed) return;

    const int tok = sorted_toks[p];
    const int ex = sorted_exps[p];
    const uint2 xv = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(x_chunk_f16) + static_cast<size_t>(tok) * hidden + c_off
    );
    const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);

    const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
    const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
    const __half2 gp01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&gsv.x));
    const __half2 gp23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&gsv.y));
    const __half2 up01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&usv.x));
    const __half2 up23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&usv.y));

    float gv[4] = {
        __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
        __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
    };
    float uv[4] = {
        __half2float(__low2half(up01)), __half2float(__high2half(up01)),
        __half2float(__low2half(up23)), __half2float(__high2half(up23))
    };
    wht128_wave32(gv);
    wht128_wave32(uv);

    constexpr float kNorm = 0.088388347648f;
    const __half2 go01 = __halves2half2(__float2half_rn(gv[0] * kNorm), __float2half_rn(gv[1] * kNorm));
    const __half2 go23 = __halves2half2(__float2half_rn(gv[2] * kNorm), __float2half_rn(gv[3] * kNorm));
    const __half2 uo01 = __halves2half2(__float2half_rn(uv[0] * kNorm), __float2half_rn(uv[1] * kNorm));
    const __half2 uo23 = __halves2half2(__float2half_rn(uv[2] * kNorm), __float2half_rn(uv[3] * kNorm));

    const size_t dst_off = static_cast<size_t>(p) * hidden + c_off;
    store_nt_u32x2_pf(
        reinterpret_cast<uint16_t*>(moe_xh_g) + dst_off,
        make_uint2(*reinterpret_cast<const uint32_t*>(&go01), *reinterpret_cast<const uint32_t*>(&go23))
    );
    store_nt_u32x2_pf(
        reinterpret_cast<uint16_t*>(moe_xh_u) + dst_off,
        make_uint2(*reinterpret_cast<const uint32_t*>(&uo01), *reinterpret_cast<const uint32_t*>(&uo23))
    );
}

// Grid: `(hidden / 128, (B * top_k).div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_row_f16_k(
    const __half* __restrict__ x_chunk_f16,    // [B, hidden]
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,
    const int* __restrict__ sorted_exps,
    const int* __restrict__ num_work_tiles,    // [1] = total_routed
    __half* __restrict__ moe_xh_g,             // [total_routed, hidden]
    __half* __restrict__ moe_xh_u,             // [total_routed, hidden]
    int hidden,
    size_t suh_stride_u16
) {
    moe_prep_xh_sorted_p_core(
        x_chunk_f16, exp_g_suh, exp_u_suh, sorted_toks, sorted_exps,
        num_work_tiles[1], moe_xh_g, moe_xh_u, hidden, suh_stride_u16
    );
}

// Grid: `(hidden / 128, total_routed.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_sorted_p_f16_k(
    const __half* __restrict__ x_chunk_f16,    // [B, hidden]
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,       // [total_routed]
    const int* __restrict__ sorted_exps,       // [total_routed]
    __half* __restrict__ moe_xh_g,             // [total_routed, hidden]
    __half* __restrict__ moe_xh_u,             // [total_routed, hidden]
    int total_routed,
    int hidden,
    size_t suh_stride_u16
) {
    moe_prep_xh_sorted_p_core(
        x_chunk_f16, exp_g_suh, exp_u_suh, sorted_toks, sorted_exps,
        total_routed, moe_xh_g, moe_xh_u, hidden, suh_stride_u16
    );
}

// Merge consecutive MT=64 MoeWorkTiles into MT=192 tiles (same expert_id, contiguous, count <= 192).
// Grid: `(1, 1, 1)`, Block: `(1, 1, 1)`.
extern "C" __global__ __launch_bounds__(1)
void moe_merge_tiles_64_to_192_k(
    const MoeWorkTile* __restrict__ tiles_in,
    const int* __restrict__ n_in,
    MoeWorkTile* __restrict__ tiles_out,
    int* __restrict__ n_out
) {
    const int n = n_in[0];
    int out_cnt = 0;
    int i = 0;
    while (i < n) {
        MoeWorkTile cur = tiles_in[i];
        int j = i + 1;
        while (j < n) {
            const MoeWorkTile nxt = tiles_in[j];
            if (nxt.expert_id == cur.expert_id
                && nxt.start == (cur.start + cur.count)
                && (cur.count + nxt.count) <= 192) {
                cur.count += nxt.count;
                ++j;
            } else {
                break;
            }
        }
        tiles_out[out_cnt++] = cur;
        i = j;
    }
    n_out[0] = out_cnt;
}

// Fused M_TILE=64 N_TILE=128 K_TILE=128 MoE Gate+Up+SwiGLU+WHT128 -> mid_xh_sorted (reads raw x_f16 directly via WHT128(x*suh)).
// Grid: `(inter / 128, max_work_tiles_64, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_fused_gu_64x128_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_f16,             // [M, hidden]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,           // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16,
    size_t d_suh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ int s_tok[64];
    __shared__ union {
        struct {
            uint16_t x[64][136];    // 17,408 B
            uint16_t b[2][128][24]; // 12,288 B
        } gemm;                     // 29,696 B
        struct {
            float g[16][132];       //  8,448 B
            float u[16][132];       //  8,448 B
        } ep;                       // 16,896 B -> total + s_tok = 29,952 B < 32 KB
    } s;

    const int tid = threadIdx.x;
    if (tid < 64) {
        s_tok[tid] = (tid < wt.count) ? sorted_toks[wt.start + tid] : -1;
    }
    lds_sync();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 1; // 0..3
    const int w_n = wave & 1;  // 0..1
    const int r16 = lane & 15;
    const bool active_m = (w_m * 16) < wt.count;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_suh = exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_suh = exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * d_suh_stride_u16;

    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);
    constexpr float kNorm = 0.088388347648f;

    auto load_w_pair = [&](const uint32_t* tr, uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    f32x8 acc_g[4] = {};
    f32x8 acc_u[4] = {};

    auto run_proj = [&](int k128, const uint32_t* tr, const uint16_t* suh, f32x8 (&acc)[4]) {
        lds_sync();
        const uint2 su_u = suh ? *reinterpret_cast<const uint2*>(suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float su_f[4] = {
            f16_bits_to_f32(su_u.x & 0xFFFFu), f16_bits_to_f32(su_u.x >> 16),
            f16_bits_to_f32(su_u.y & 0xFFFFu), f16_bits_to_f32(su_u.y >> 16)
        };
#pragma nounroll
        for (int p = 0; p < 8; ++p) {
            const int r = p * 8 + wave;
            uint2 pk = make_uint2(0u, 0u);
            if (r < wt.count) {
                const int tok = s_tok[r];
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + lane * 4);
                float v[4] = {
                    f16_bits_to_f32(xv.x & 0xFFFFu) * su_f[0],
                    f16_bits_to_f32(xv.x >> 16) * su_f[1],
                    f16_bits_to_f32(xv.y & 0xFFFFu) * su_f[2],
                    f16_bits_to_f32(xv.y >> 16) * su_f[3]
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            *reinterpret_cast<uint2*>(&s.gemm.x[r][lane * 4]) = pk;
        }
        const uint32_t a0 = static_cast<uint32_t>(k128 >> 4);
        if (fast_k4) {
            uint32_t w0 = 0u, w1 = 0u;
            load_w_pair(tr, a0, w0, w1);
            decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, &s.gemm.b[0][wave * 16], 0);
        } else {
            const uint32_t t0 = prefill_map_tile(
                a0, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
            );
            decode_exl3_tile_to_lds<24>(tr, t0, exp_k2, cb_id, lane, &s.gemm.b[0][wave * 16], 0);
        }
        lds_sync();

#pragma nounroll
        for (int sub = 0; sub < 8; ++sub) {
            const int buf = sub & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (sub + 1) < 8;
            uint32_t nw0 = 0u, nw1 = 0u;
            if (has_nxt && fast_k4) {
                load_w_pair(tr, a0 + static_cast<uint32_t>(sub + 1), nw0, nw1);
            }
            if (active_m) {
                const f16x16 af = load_f16x16_lds(&s.gemm.x[w_m * 16 + r16][sub * 16]);
#pragma unroll
                for (int ct = 0; ct < 4; ++ct) {
                    const f16x16 bf = load_f16x16_lds(&s.gemm.b[buf][w_n * 64 + ct * 16 + r16][0]);
#if defined(__AMDGCN__)
                    acc[ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[ct]);
#endif
                }
            }
            if (has_nxt) {
                if (fast_k4) {
                    decode_exl3_k4_mul1_regs_to_lds<24>(nw0, nw1, lane, &s.gemm.b[nxt][wave * 16], 0);
                } else {
                    const uint32_t tn = prefill_map_tile(
                        a0 + static_cast<uint32_t>(sub + 1), static_cast<uint32_t>(n_blk0 + wave),
                        a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                    );
                    decode_exl3_tile_to_lds<24>(tr, tn, exp_k2, cb_id, lane, &s.gemm.b[nxt][wave * 16], 0);
                }
                lds_sync();
            }
        }
    };

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        run_proj(k128, g_tr, g_suh, acc_g);
        run_proj(k128, u_tr, u_suh, acc_u);
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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

#pragma nounroll
    for (int wm = 0; wm < 4; ++wm) {
        const int row0 = wm * 16;
        if (row0 < wt.count) {
            lds_sync();
            if (w_m == wm) {
#pragma unroll
                for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep.g[2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc_g[ct][e];
                        s.ep.u[2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc_u[ct][e];
                    }
                }
            }
            lds_sync();
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const float4 gp = *reinterpret_cast<const float4*>(&s.ep.g[r][lane * 4]);
                    const float4 up = *reinterpret_cast<const float4*>(&s.ep.u[r][lane * 4]);
                    float vg[4] = {gp.x, gp.y, gp.z, gp.w};
                    float vu[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(vg);
                    wht128_wave32(vu);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gv = __half2float(__float2half_rn(vg[i] * kNorm * gs[i]));
                        const float uv = vu[i] * kNorm * us[i];
                        const float act = (gv / (1.0f + expf(-gv))) * uv;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                    const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                    const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + dst_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
    }
}

// Specialized K4/Mul1 M_TILE=192 N_TILE=128 K_TILE=128 MoE Gate+Up+SwiGLU+WHT128 -> mid_xh_sorted (64 KB LDS, 512T).
// Grid: `(inter / 128, max_work_tiles_192, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(512, 512), amdgpu_waves_per_eu(8)))
void exl3_wmma_moe_fused_gu_192x128_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_f16,             // [M, hidden]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,           // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16,
    size_t d_suh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t x[192][128];   // 49,152 B, XOR swizzle: c ^ ((r & 7) << 3)
            alignas(16) uint16_t b[2][128][32]; // 16,384 B, XOR swizzle: k ^ ((n & 3) << 3)
        } gemm;                                 // 65,536 B exact (1 block/CU, 16 waves/CU)
        struct {
            float g[32][132];                   // 16,896 B
            float u[32][132];                   // 16,896 B
        } ep;                                   // 33,792 B
    } s;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;  // 0..15
    const int lane = tid & 31;
    const int w_m = wave >> 2;  // 0..3
    const int w_n = wave & 3;   // 0..3
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int w_nb = wave & 7;  // 0..7
    const int w_kb = wave >> 3; // 0..1

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_suh = exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_suh = exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;

    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    constexpr float kNorm = 0.088388347648f;

    auto load_w_pair = [&](const uint32_t* tr, uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + w_nb), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };
    auto decode_k4_to_b_swiz = [&](uint32_t w0, uint32_t w1, int buf, int col_off) {
        const uint32_t q[4] = {
            __builtin_amdgcn_alignbit(w0, w1, 12),
            __builtin_amdgcn_alignbit(w0, w1, 8),
            __builtin_amdgcn_alignbit(w0, w1, 4),
            w1
        };
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = prefill_mul1_hi(q[i]);
            p[i + 4] = prefill_mul1_lo(q[i]);
        }
        __half2 P[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) P[i] = prefill_mul1_hfma(p[2 * i], p[2 * i + 1]);
        const int n_base = w_nb * 16;
        const int n_lo = lane >> 2;
        const int sh0 = (n_lo & 3) << 3;
        const int k_lo = col_off + 2 * (lane & 3);
        *reinterpret_cast<uint32_t*>(&s.gemm.b[buf][n_base + n_lo][k_lo ^ sh0]) = *reinterpret_cast<const uint32_t*>(&P[0]);
        *reinterpret_cast<uint32_t*>(&s.gemm.b[buf][n_base + n_lo][(8 + k_lo) ^ sh0]) = *reinterpret_cast<const uint32_t*>(&P[1]);
        *reinterpret_cast<uint32_t*>(&s.gemm.b[buf][n_base + 8 + n_lo][k_lo ^ sh0]) = *reinterpret_cast<const uint32_t*>(&P[2]);
        *reinterpret_cast<uint32_t*>(&s.gemm.b[buf][n_base + 8 + n_lo][(8 + k_lo) ^ sh0]) = *reinterpret_cast<const uint32_t*>(&P[3]);
    };
    auto load_x_swiz = [&](int row, int k_col) -> f16x16 {
        const int sh = (row & 7) << 3;
        union {
            uint4 v[2];
            f16x16 f;
        } u;
        u.v[0] = *reinterpret_cast<const uint4*>(&s.gemm.x[row][k_col ^ sh]);
        u.v[1] = *reinterpret_cast<const uint4*>(&s.gemm.x[row][(k_col + 8) ^ sh]);
        return u.f;
    };
    auto load_b_swiz = [&](int buf, int b_row, int col_off) -> f16x16 {
        const int sh = (b_row & 3) << 3;
        union {
            uint4 v[2];
            f16x16 f;
        } u;
        u.v[0] = *reinterpret_cast<const uint4*>(&s.gemm.b[buf][b_row][col_off ^ sh]);
        u.v[1] = *reinterpret_cast<const uint4*>(&s.gemm.b[buf][b_row][(col_off + 8) ^ sh]);
        return u.f;
    };

    f32x8 acc_g[3][2] = {};
    f32x8 acc_u[3][2] = {};

    auto run_proj = [&](int k128, const uint32_t* tr, const uint16_t* suh, f32x8 (&acc)[3][2]) {
        lds_sync();
        const uint2 su_u = suh ? *reinterpret_cast<const uint2*>(suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float su_f[4] = {
            f16_bits_to_f32(su_u.x & 0xFFFFu), f16_bits_to_f32(su_u.x >> 16),
            f16_bits_to_f32(su_u.y & 0xFFFFu), f16_bits_to_f32(su_u.y >> 16)
        };
        const int c4 = lane * 4;
#pragma nounroll
        for (int p = 0; p < 12; ++p) {
            const int r = p * 16 + wave;
            uint2 pk = make_uint2(0u, 0u);
            if (r < wt.count) {
                const int tok = sorted_toks[wt.start + r];
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + c4);
                float v[4] = {
                    f16_bits_to_f32(xv.x & 0xFFFFu) * su_f[0],
                    f16_bits_to_f32(xv.x >> 16) * su_f[1],
                    f16_bits_to_f32(xv.y & 0xFFFFu) * su_f[2],
                    f16_bits_to_f32(xv.y >> 16) * su_f[3]
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            *reinterpret_cast<uint2*>(&s.gemm.x[r][c4 ^ ((r & 7) << 3)]) = pk;
        }
        const uint32_t a0 = static_cast<uint32_t>(k128 >> 4);
        {
            uint32_t w0 = 0u, w1 = 0u;
            load_w_pair(tr, a0 + static_cast<uint32_t>(w_kb), w0, w1);
            decode_k4_to_b_swiz(w0, w1, 0, w_kb * 16);
        }
        lds_sync();

#pragma nounroll
        for (int sub = 0; sub < 4; ++sub) {
            const int buf = sub & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (sub + 1) < 4;
            uint32_t nw0 = 0u, nw1 = 0u;
            if (has_nxt) {
                load_w_pair(tr, a0 + static_cast<uint32_t>((sub + 1) * 2 + w_kb), nw0, nw1);
            }
            const int k_base = sub * 32;
            {
                const f16x16 bf0 = load_b_swiz(buf, w_n * 32 + r16, 0);
                const f16x16 bf1 = load_b_swiz(buf, w_n * 32 + 16 + r16, 0);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    const f16x16 af = load_x_swiz(rt * 64 + w_m * 16 + r16, k_base);
#if defined(__AMDGCN__)
                    acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
                    acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
                }
            }
            if (has_nxt) {
                decode_k4_to_b_swiz(nw0, nw1, nxt, w_kb * 16);
            }
            {
                const f16x16 bf0 = load_b_swiz(buf, w_n * 32 + r16, 16);
                const f16x16 bf1 = load_b_swiz(buf, w_n * 32 + 16 + r16, 16);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    const f16x16 af = load_x_swiz(rt * 64 + w_m * 16 + r16, k_base + 16);
#if defined(__AMDGCN__)
                    acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
                    acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
                }
            }
            if (has_nxt) {
                lds_sync();
            }
        }
    };

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        run_proj(k128, g_tr, g_suh, acc_g);
        run_proj(k128, u_tr, u_suh, acc_u);
    }

    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * d_suh_stride_u16;
    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
#pragma nounroll
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep.g[ep_r0 + 2 * e + half_lane][w_n * 32 + ct * 16 + r16] = acc_g[rt][ct][e];
                            s.ep.u[ep_r0 + 2 * e + half_lane][w_n * 32 + ct * 16 + r16] = acc_u[rt][ct][e];
                        }
                    }
                }
                lds_sync();
#pragma nounroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 16 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep.g[r][lane * 4]);
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep.u[r][lane * 4]);
                        float vg[4] = {gp.x, gp.y, gp.z, gp.w};
                        float vu[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(vg);
                        wht128_wave32(vu);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gv = __half2float(__float2half_rn(vg[i] * kNorm * gs[i]));
                            const float uv = vu[i] * kNorm * us[i];
                            const float act = (gv / (1.0f + expf(-gv))) * uv;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + dst_off) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23)
                        );
                    }
                }
            }
        }
    }
}

// High-occupancy M_TILE=192 PACKED_X + PF=2 Grouped MoE Gate WMMA -> FP16 moe_gate_f16 (8.4 KB LDS).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_192_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_packed, // [hidden/16, total_routed, 16]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,          // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        uint16_t b[2][128][40]; // 20,480 B (K=32 double-buffered)
        float ep[32][132];      // 16,896 B (32-row coalesced epilogue)
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1; // 0..3
    const int w_n = wave & 1;  // 0..1
    const int r16 = lane & 15;
    const bool active_ms[3] = { (w_m * 16) < wt.count, (64 + w_m * 16) < wt.count, (128 + w_m * 16) < wt.count };

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g_packed);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = g_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    if (a_tiles > 0u) {
        if (fast_k4) {
            uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
            load_w_pair(0u, w0_0, w1_0);
            if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
            decode_exl3_k4_mul1_regs_to_lds<40>(w0_0, w1_0, lane, &s.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_regs_to_lds<40>(w0_1, w1_1, lane, &s.b[0][wave * 16], 16);
            }
        } else {
            const uint32_t t0 = prefill_map_tile(
                0u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
            );
            decode_exl3_tile_to_lds<40>(g_tr, t0, exp_k2, cb_id, lane, &s.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                const uint32_t t1 = prefill_map_tile(
                    1u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<40>(g_tr, t1, exp_k2, cb_id, lane, &s.b[0][wave * 16], 16);
            }
        }
        lds_sync();
    }

    f32x8 acc[3][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (fast_k4) {
            if (has_nxt0) load_w_pair(a + 2u, nw0_0, nw1_0);
            if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);
        }

        const size_t k0_off = static_cast<size_t>(a) * 16u;
        {
            f16x16 af[3] = {};
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    if (row < wt.count) {
                        af[rt] = load_f16x16_lds(xh_u16 + static_cast<size_t>(wt.start + row) * hidden + k0_off);
                    }
                }
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.b[buf][w_n * 64 + ct * 16 + r16][0]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (active_ms[rt]) {
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[rt], bf, acc[rt][ct]);
#endif
                    }
                }
            }
        }
        if (has_nxt0 && fast_k4) {
            decode_exl3_k4_mul1_regs_to_lds<40>(nw0_0, nw1_0, lane, &s.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            const size_t k1_off = static_cast<size_t>(a + 1u) * 16u;
            f16x16 af[3] = {};
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    if (row < wt.count) {
                        af[rt] = load_f16x16_lds(xh_u16 + static_cast<size_t>(wt.start + row) * hidden + k1_off);
                    }
                }
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.b[buf][w_n * 64 + ct * 16 + r16][16]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (active_ms[rt]) {
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[rt], bf, acc[rt][ct]);
#endif
                    }
                }
            }
            if (has_nxt1 && fast_k4) {
                decode_exl3_k4_mul1_regs_to_lds<40>(nw0_1, nw1_1, lane, &s.b[nxt][wave * 16], 16);
            }
        }

        if (has_nxt0) {
            if (!fast_k4) {
                const uint32_t t0 = prefill_map_tile(
                    a + 2u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<40>(g_tr, t0, exp_k2, cb_id, lane, &s.b[nxt][wave * 16], 0);
                if (has_nxt1) {
                    const uint32_t t1 = prefill_map_tile(
                        a + 3u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                    );
                    decode_exl3_tile_to_lds<40>(g_tr, t1, exp_k2, cb_id, lane, &s.b[nxt][wave * 16], 16);
                }
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                        wht128_wave32(gv);
                        const __half2 h01 = __halves2half2(__float2half_rn(gv[0] * kNorm * gs[0]), __float2half_rn(gv[1] * kNorm * gs[1]));
                        const __half2 h23 = __halves2half2(__float2half_rn(gv[2] * kNorm * gs[2]), __float2half_rn(gv[3] * kNorm * gs[3]));
                        const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(moe_gate_f16) + dst_off) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23)
                        );
                    }
                }
            }
        }
    }
}

// High-occupancy M_TILE=192 PACKED_X + PF=2 Grouped MoE Up + SwiGLU + WHT128 -> PACKED_X mid_xh_packed.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_192_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_packed, // [hidden/16, total_routed, 16]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    const __half* __restrict__ moe_gate_f16,    // [total_routed, inter]
    __half* __restrict__ mid_xh_packed,         // [inter/16, total_routed, 16]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        uint16_t b[2][128][40]; // 20,480 B (K=32 double-buffered)
        float ep[32][132];      // 16,896 B (32-row coalesced epilogue)
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const bool active_ms[3] = { (w_m * 16) < wt.count, (64 + w_m * 16) < wt.count, (128 + w_m * 16) < wt.count };

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u_packed);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = u_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    if (a_tiles > 0u) {
        if (fast_k4) {
            uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
            load_w_pair(0u, w0_0, w1_0);
            if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
            decode_exl3_k4_mul1_regs_to_lds<40>(w0_0, w1_0, lane, &s.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_regs_to_lds<40>(w0_1, w1_1, lane, &s.b[0][wave * 16], 16);
            }
        } else {
            const uint32_t t0 = prefill_map_tile(
                0u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
            );
            decode_exl3_tile_to_lds<40>(u_tr, t0, exp_k2, cb_id, lane, &s.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                const uint32_t t1 = prefill_map_tile(
                    1u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<40>(u_tr, t1, exp_k2, cb_id, lane, &s.b[0][wave * 16], 16);
            }
        }
        lds_sync();
    }

    f32x8 acc[3][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (fast_k4) {
            if (has_nxt0) load_w_pair(a + 2u, nw0_0, nw1_0);
            if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);
        }

        const size_t k0_off = static_cast<size_t>(a) * 16u;
        {
            f16x16 af[3] = {};
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    if (row < wt.count) {
                        af[rt] = load_f16x16_lds(xh_u16 + static_cast<size_t>(wt.start + row) * hidden + k0_off);
                    }
                }
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.b[buf][w_n * 64 + ct * 16 + r16][0]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (active_ms[rt]) {
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[rt], bf, acc[rt][ct]);
#endif
                    }
                }
            }
        }
        if (has_nxt0 && fast_k4) {
            decode_exl3_k4_mul1_regs_to_lds<40>(nw0_0, nw1_0, lane, &s.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            const size_t k1_off = static_cast<size_t>(a + 1u) * 16u;
            f16x16 af[3] = {};
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    if (row < wt.count) {
                        af[rt] = load_f16x16_lds(xh_u16 + static_cast<size_t>(wt.start + row) * hidden + k1_off);
                    }
                }
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.b[buf][w_n * 64 + ct * 16 + r16][16]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (active_ms[rt]) {
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[rt], bf, acc[rt][ct]);
#endif
                    }
                }
            }
            if (has_nxt1 && fast_k4) {
                decode_exl3_k4_mul1_regs_to_lds<40>(nw0_1, nw1_1, lane, &s.b[nxt][wave * 16], 16);
            }
        }

        if (has_nxt0) {
            if (!fast_k4) {
                const uint32_t t0 = prefill_map_tile(
                    a + 2u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<40>(u_tr, t0, exp_k2, cb_id, lane, &s.b[nxt][wave * 16], 0);
                if (has_nxt1) {
                    const uint32_t t1 = prefill_map_tile(
                        a + 3u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                    );
                    decode_exl3_tile_to_lds<40>(u_tr, t1, exp_k2, cb_id, lane, &s.b[nxt][wave * 16], 16);
                }
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int p_idx = wt.start + row0 + r;
                        const size_t gate_off = static_cast<size_t>(p_idx) * inter + out_off;
                        const uint2 gp = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off);
                        const float gvals[4] = {
                            f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                            f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                        };
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gval = gvals[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gval / (1.0f + expf(-gval))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_packed) + gate_off) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23)
                        );
                    }
                }
            }
        }
    }
}

// High-occupancy M_TILE=192 Grouped MoE Down (LDS s.a[192][32] + zero-atomic contiguous FP16 y_moe_f16[total_routed, hidden]).
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,  // [total_routed, inter]
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,             // [total_routed, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            uint16_t b[2][128][40]; // 20,480 B (K=32 double-buffered)
            alignas(16) uint16_t a[192][32]; // 12,288 B -> Total = 32,768 B (2 blocks/CU)
        } gemm;
        float ep[32][132];          // 16,896 B (32-row coalesced epilogue)
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const bool active_ms[3] = { (w_m * 16) < wt.count, (64 + w_m * 16) < wt.count, (128 + w_m * 16) < wt.count };

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_packed);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = d_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };
    auto load_a_lds = [&](int row, int col_off) -> f16x16 {
        const int x_sh = (row & 3) << 3;
        const uint4 lo = *reinterpret_cast<const uint4*>(&s.gemm.a[row][col_off ^ x_sh]);
        const uint4 hi = *reinterpret_cast<const uint4*>(&s.gemm.a[row][(col_off + 8) ^ x_sh]);
        const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        f16x16 out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t l16 = static_cast<uint16_t>(w[i] & 0xFFFFu);
            const uint16_t h16 = static_cast<uint16_t>(w[i] >> 16);
            out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&l16);
            out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&h16);
        }
        return out;
    };

    if (a_tiles > 0u) {
        if (fast_k4) {
            uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
            load_w_pair(0u, w0_0, w1_0);
            if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
            decode_exl3_k4_mul1_regs_to_lds<40>(w0_0, w1_0, lane, &s.gemm.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_regs_to_lds<40>(w0_1, w1_1, lane, &s.gemm.b[0][wave * 16], 16);
            }
        } else {
            const uint32_t t0 = prefill_map_tile(
                0u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
            );
            decode_exl3_tile_to_lds<40>(d_tr, t0, exp_k2, cb_id, lane, &s.gemm.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                const uint32_t t1 = prefill_map_tile(
                    1u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<40>(d_tr, t1, exp_k2, cb_id, lane, &s.gemm.b[0][wave * 16], 16);
            }
        }
        lds_sync();
    }

    f32x8 acc[3][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;
        const size_t k0_off = static_cast<size_t>(a) * 16u;

        {
            const int a_r = threadIdx.x >> 2;
            const int a_c8 = (threadIdx.x & 3) << 3;
#pragma nounroll
            for (int p = 0; p < 3; ++p) {
                const int row = p * 64 + a_r;
                uint4 av = make_uint4(0u, 0u, 0u, 0u);
                if (row < wt.count && k0_off + a_c8 < static_cast<size_t>(inter)) {
                    av = *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + row) * inter + k0_off + a_c8);
                }
                *reinterpret_cast<uint4*>(&s.gemm.a[row][a_c8 ^ ((row & 3) << 3)]) = av;
            }
        }
        lds_sync();

        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (fast_k4) {
            if (has_nxt0) load_w_pair(a + 2u, nw0_0, nw1_0);
            if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);
        }

#pragma unroll
        for (int rt = 0; rt < 3; ++rt) {
            if (active_ms[rt]) {
                const int row = rt * 64 + w_m * 16 + r16;
                const f16x16 af = load_a_lds(row, 0);
#pragma unroll
                for (int ct = 0; ct < 4; ++ct) {
                    const f16x16 bf = load_f16x16_lds(&s.gemm.b[buf][w_n * 64 + ct * 16 + r16][0]);
#if defined(__AMDGCN__)
                    acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[rt][ct]);
#endif
                }
            }
        }
        if (has_nxt0 && fast_k4) {
            decode_exl3_k4_mul1_regs_to_lds<40>(nw0_0, nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    const f16x16 af = load_a_lds(row, 16);
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
                        const f16x16 bf = load_f16x16_lds(&s.gemm.b[buf][w_n * 64 + ct * 16 + r16][16]);
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[rt][ct]);
#endif
                    }
                }
            }
            if (has_nxt1 && fast_k4) {
                decode_exl3_k4_mul1_regs_to_lds<40>(nw0_1, nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
            }
        }

        if (has_nxt0) {
            if (!fast_k4) {
                const uint32_t t0 = prefill_map_tile(
                    a + 2u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<40>(d_tr, t0, exp_k2, cb_id, lane, &s.gemm.b[nxt][wave * 16], 0);
                if (has_nxt1) {
                    const uint32_t t1 = prefill_map_tile(
                        a + 3u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                    );
                    decode_exl3_tile_to_lds<40>(d_tr, t1, exp_k2, cb_id, lane, &s.gemm.b[nxt][wave * 16], 16);
                }
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                            __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                            __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                        );
                        store_nt_u32x2_pf(
                            reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off,
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23))
                        );
                    }
                }
            }
        }
    }
}

template <int N> struct RtTag { static constexpr int value = N; };

// Specialized K4/Mul1 M_TILE=192 Grouped MoE Down (zero branch WMMA + LDS s.a[192][32] -> FP16 y_moe_f16).
// Grid: `(hidden / 128, max_work_tiles_192, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_k4_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,  // [total_routed, inter]
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,             // [total_routed, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][32]; // 16,384 B (swiz32 K=32 double-buffered, 0 conflicts)
            alignas(16) uint16_t a[192][32];    // 12,288 B -> Total = 28,672 B (2 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B (32-row coalesced epilogue)
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_packed);

    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = d_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(d_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    const int a_sh2 = (((128 + a_r) >> 1) & 3) << 3;

    f32x8 acc[3][4] = {};
    auto run_k_loop = [&](auto num_rt_tag) {
        constexpr int NumRT = decltype(num_rt_tag)::value;
        auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
            const bool k_ok = (k_off + a_c8 < static_cast<size_t>(inter));
            a0 = ((NumRT >= 2 || a_r < wt.count) && k_ok)
                ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(io_start + a_r) * inter + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NumRT >= 2) {
                a1 = ((NumRT == 3 || 64 + a_r < wt.count) && k_ok)
                    ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(io_start + 64 + a_r) * inter + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (NumRT == 3) {
                a2 = (128 + a_r < wt.count && k_ok)
                    ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(io_start + 128 + a_r) * inter + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
            *reinterpret_cast<uint4*>(&s.gemm.a[a_r][a_c8 ^ a_sh0]) = a0;
            if constexpr (NumRT >= 2) {
                *reinterpret_cast<uint4*>(&s.gemm.a[64 + a_r][a_c8 ^ a_sh1]) = a1;
            }
            if constexpr (NumRT == 3) {
                *reinterpret_cast<uint4*>(&s.gemm.a[128 + a_r][a_c8 ^ a_sh2]) = a2;
            }
        };
        auto wmma_k_half = [&](int buf_idx, int k_sub) {
            const f16x16 af0 = load_swiz32_lds(s.gemm.a, 0 + w_m * 16 + r16, k_sub);
            f16x16 af1{}, af2{};
            if constexpr (NumRT >= 2) af1 = load_swiz32_lds(s.gemm.a, 64 + w_m * 16 + r16, k_sub);
            if constexpr (NumRT == 3) af2 = load_swiz32_lds(s.gemm.a, 128 + w_m * 16 + r16, k_sub);
            f16x16 bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 0 * 16 + r16, k_sub);
            f16x16 bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 1 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            if constexpr (NumRT >= 2) acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            if constexpr (NumRT == 3) acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 2 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            if constexpr (NumRT >= 2) acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
            if constexpr (NumRT == 3) acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 3 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][2]);
            if constexpr (NumRT >= 2) acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][2]);
            if constexpr (NumRT == 3) acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][2]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][3]);
            if constexpr (NumRT >= 2) acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][3]);
            if constexpr (NumRT == 3) acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][3]);
#endif
        };

        if (a_tiles > 0u) {
            uint4 a0_0 = make_uint4(0u, 0u, 0u, 0u), a1_0 = a0_0, a2_0 = a0_0;
            prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
            const uint32_t w1_0 = load_w_raw(0u);
            const uint32_t w1_1 = (1u < a_tiles) ? load_w_raw(1u) : 0u;
            store_a_k32(a0_0, a1_0, a2_0);
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_0, lane, &s.gemm.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_1, lane, &s.gemm.b[0][wave * 16], 16);
            }
            lds_sync();
        }

#pragma nounroll
        for (uint32_t a = 0u; a < a_tiles; a += 2u) {
            const int buf = static_cast<int>((a >> 1) & 1u);
            const int nxt = buf ^ 1;
            const bool has_k1 = (a + 1u) < a_tiles;
            const bool has_nxt0 = (a + 2u) < a_tiles;
            const bool has_nxt1 = (a + 3u) < a_tiles;

            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
            uint32_t nw1_0 = 0u, nw1_1 = 0u;
            if (has_nxt0) {
                nw1_0 = load_w_raw(a + 2u);
                if (has_nxt1) nw1_1 = load_w_raw(a + 3u);
                prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
            }

            wmma_k_half(buf, 0);
            if (has_nxt0) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
            }
            if (has_k1) {
                wmma_k_half(buf, 16);
            }
            if (has_nxt0) {
                if (has_nxt1) {
                    decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
                }
                lds_sync();
                store_a_k32(na0, na1, na2);
                lds_sync();
            }
        }
    };
    if (wt.count > 128) {
        run_k_loop(RtTag<3>{});
    } else if (wt.count > 64) {
        run_k_loop(RtTag<2>{});
    } else {
        run_k_loop(RtTag<1>{});
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                            __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                            __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                        );
                        store_nt_u32x2_pf(
                            reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off,
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23))
                        );
                    }
                }
            }
        }
    }
}

// 1-block-per-token zero-atomic gather from contiguous FP16 y_moe_f16 via inv_map + optional y_shared_f16_opt -> hc_h (+ optional pre-pack).
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_hc_inject_inv_tok_f16_k(
    float* __restrict__ hc_h,
    const __half* __restrict__ y_moe_f16,
    const int* __restrict__ inv_map,
    const __half* __restrict__ y_shared_f16_opt,
    const float* __restrict__ hc_inj,
    int M,
    int hidden,
    int top_k,
    int hc_streams,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt
) {
    __shared__ int s_inv[16];
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (tid < top_k && tid < 16) {
        s_inv[tid] = inv_map[static_cast<size_t>(gm) * top_k + tid];
    }
    lds_sync();

    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    float* h_tok = hc_h + static_cast<size_t>(gm) * hc_streams * hidden;
    const uint16_t* yd = reinterpret_cast<const uint16_t*>(y_moe_f16);
    const uint16_t* ysh = reinterpret_cast<const uint16_t*>(y_shared_f16_opt);
    float sq[8] = {};

    for (int blk = wave; blk < hidden / 128; blk += 8) {
        const int off = blk * 128 + lane * 4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (ysh) {
            const uint2 sh = *reinterpret_cast<const uint2*>(ysh + static_cast<size_t>(gm) * hidden + off);
            acc.x = f16_bits_to_f32(sh.x & 0xFFFFu);
            acc.y = f16_bits_to_f32(sh.x >> 16);
            acc.z = f16_bits_to_f32(sh.y & 0xFFFFu);
            acc.w = f16_bits_to_f32(sh.y >> 16);
        }
        const int lim = (top_k < 16) ? top_k : 16;
        for (int k = 0; k < lim; ++k) {
            const int p = s_inv[k];
            if (p >= 0) {
                const uint2 yv = load_nt_u32x2_pf(yd + static_cast<size_t>(p) * hidden + off);
                acc.x += f16_bits_to_f32(yv.x & 0xFFFFu);
                acc.y += f16_bits_to_f32(yv.x >> 16);
                acc.z += f16_bits_to_f32(yv.y & 0xFFFFu);
                acc.w += f16_bits_to_f32(yv.y >> 16);
            }
        }
        for (int s = 0; s < hc_streams; ++s) {
            const float inj = inj_tok[s];
            float* dst = h_tok + static_cast<size_t>(s) * hidden + off;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, acc.x, cur.x);
            cur.y = __builtin_fmaf(inj, acc.y, cur.y);
            cur.z = __builtin_fmaf(inj, acc.z, cur.z);
            cur.w = __builtin_fmaf(inj, acc.w, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
            if (hc_hi_f16_opt && hc_ss_opt) {
                const __half hi0 = __float2half_rn(cur.x);
                const __half hi1 = __float2half_rn(cur.y);
                const __half hi2 = __float2half_rn(cur.z);
                const __half hi3 = __float2half_rn(cur.w);
                const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + off;
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(hc_hi_f16_opt) + hi_off) = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
                );
                sq[s] = __builtin_fmaf(cur.x, cur.x, sq[s]);
                sq[s] = __builtin_fmaf(cur.y, cur.y, sq[s]);
                sq[s] = __builtin_fmaf(cur.z, cur.z, sq[s]);
                sq[s] = __builtin_fmaf(cur.w, cur.w, sq[s]);
            }
        }
    }
    if (hc_hi_f16_opt && hc_ss_opt) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss_opt[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// Shared-expert WHT128 + svh + shared_wt -> FP32 y_moe_acc_f32[M, hidden] (initializes accumulator with 0 memset).
// Grid: `(hidden / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_shared_to_acc_f32_k(
    const __half* __restrict__ y_raw_f16,
    const uint16_t* __restrict__ svh,
    const float* __restrict__ shared_wt_m,
    float* __restrict__ y_moe_acc_f32,
    int M,
    int hidden
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (m >= M || off >= hidden) return;

    const size_t idx = static_cast<size_t>(m) * hidden + off;
    const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_raw_f16) + idx);
    float v[4] = {
        f16_bits_to_f32(hu.x & 0xFFFFu), f16_bits_to_f32(hu.x >> 16),
        f16_bits_to_f32(hu.y & 0xFFFFu), f16_bits_to_f32(hu.y >> 16)
    };
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const float w_tok = shared_wt_m[m];
    const uint2 sv = svh ? *reinterpret_cast<const uint2*>(svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    *reinterpret_cast<float4*>(y_moe_acc_f32 + idx) = make_float4(
        w_tok * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu)),
        w_tok * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16)),
        w_tok * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu)),
        w_tok * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16))
    );
}

// 1-block-per-token zero-atomic HC inject from y_moe_acc_f32[M, hidden] + optional pre-pack (`hc_hi_f16_opt`, `hc_ss_opt`).
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_hc_inject_acc_f32_k(
    float* __restrict__ hc_h,                       // [M, S, hidden]
    const float* __restrict__ y_moe_acc_f32,        // [M, hidden]
    const float* __restrict__ hc_inj,               // [M, S]
    int M,
    int hidden,
    int hc_streams,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt
) {
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    float* h_tok = hc_h + static_cast<size_t>(gm) * hc_streams * hidden;
    const float* y_tok = y_moe_acc_f32 + static_cast<size_t>(gm) * hidden;
    float sq[8] = {};

    for (int c4 = tid * 4; c4 + 3 < hidden; c4 += 256 * 4) {
        const float4 yv = *reinterpret_cast<const float4*>(y_tok + c4);
        for (int s = 0; s < hc_streams; ++s) {
            const float inj = inj_tok[s];
            float* dst = h_tok + static_cast<size_t>(s) * hidden + c4;
            float4 cur = *reinterpret_cast<const float4*>(dst);
            cur.x = __builtin_fmaf(inj, yv.x, cur.x);
            cur.y = __builtin_fmaf(inj, yv.y, cur.y);
            cur.z = __builtin_fmaf(inj, yv.z, cur.z);
            cur.w = __builtin_fmaf(inj, yv.w, cur.w);
            *reinterpret_cast<float4*>(dst) = cur;
            if (hc_hi_f16_opt && hc_ss_opt) {
                const __half hi0 = __float2half_rn(cur.x);
                const __half hi1 = __float2half_rn(cur.y);
                const __half hi2 = __float2half_rn(cur.z);
                const __half hi3 = __float2half_rn(cur.w);
                const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + c4;
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(hc_hi_f16_opt) + hi_off) = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
                );
                sq[s] = __builtin_fmaf(cur.x, cur.x, sq[s]);
                sq[s] = __builtin_fmaf(cur.y, cur.y, sq[s]);
                sq[s] = __builtin_fmaf(cur.z, cur.z, sq[s]);
                sq[s] = __builtin_fmaf(cur.w, cur.w, sq[s]);
            }
        }
    }
    if (hc_hi_f16_opt && hc_ss_opt) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss_opt[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// 1-block-per-token zero-atomic gather from contiguous FP16 y_moe_f16 via inv_map updating [S, M, D] FP16 hc_h_f16 in-place.
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_hc_inject_inv_tok_hf16_k(
    __half* __restrict__ hc_h_f16,
    const __half* __restrict__ y_moe_f16,
    const int* __restrict__ inv_map,
    const __half* __restrict__ y_shared_f16_opt,
    const float* __restrict__ hc_inj,
    int M,
    int hidden,
    int top_k,
    int hc_streams,
    float* __restrict__ hc_ss_opt
) {
    __shared__ int s_inv[16];
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (tid < top_k && tid < 16) {
        s_inv[tid] = inv_map[static_cast<size_t>(gm) * top_k + tid];
    }
    lds_sync();

    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    uint16_t* hi_u16 = reinterpret_cast<uint16_t*>(hc_h_f16);
    const uint16_t* yd = reinterpret_cast<const uint16_t*>(y_moe_f16);
    const uint16_t* ysh = reinterpret_cast<const uint16_t*>(y_shared_f16_opt);
    float sq[8] = {};

    for (int blk = wave; blk < hidden / 128; blk += 8) {
        const int off = blk * 128 + lane * 4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint2 sh_u2 = make_uint2(0u, 0u);
        if (top_k == 10) {
            uint2 yv[10] = {};
            if (ysh) {
                sh_u2 = *reinterpret_cast<const uint2*>(ysh + static_cast<size_t>(gm) * hidden + off);
            }
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const int p = s_inv[k];
                if (p >= 0) {
                    yv[k] = load_nt_u32x2_pf(yd + static_cast<size_t>(p) * hidden + off);
                }
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            if (ysh) {
                const float2 slo = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.x));
                const float2 shi = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.y));
                acc.x = slo.x;
                acc.y = slo.y;
                acc.z = shi.x;
                acc.w = shi.y;
            }
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float2 ylo = __half22float2(*reinterpret_cast<const __half2*>(&yv[k].x));
                const float2 yhi = __half22float2(*reinterpret_cast<const __half2*>(&yv[k].y));
                acc.x += ylo.x;
                acc.y += ylo.y;
                acc.z += yhi.x;
                acc.w += yhi.y;
            }
        } else {
            const int lim = (top_k < 16) ? top_k : 16;
            if (ysh) {
                sh_u2 = *reinterpret_cast<const uint2*>(ysh + static_cast<size_t>(gm) * hidden + off);
                const float2 slo = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.x));
                const float2 shi = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.y));
                acc.x = slo.x;
                acc.y = slo.y;
                acc.z = shi.x;
                acc.w = shi.y;
            }
            for (int k = 0; k < lim; ++k) {
                const int p = s_inv[k];
                if (p >= 0) {
                    const uint2 yv = load_nt_u32x2_pf(yd + static_cast<size_t>(p) * hidden + off);
                    const float2 ylo = __half22float2(*reinterpret_cast<const __half2*>(&yv.x));
                    const float2 yhi = __half22float2(*reinterpret_cast<const __half2*>(&yv.y));
                    acc.x += ylo.x;
                    acc.y += ylo.y;
                    acc.z += yhi.x;
                    acc.w += yhi.y;
                }
            }
        }

        if (hc_streams == 4) {
            float inj4[4];
            uint2 cu4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                inj4[s] = inj_tok[s];
                cu4[s] = *reinterpret_cast<const uint2*>(
                    hi_u16 + (static_cast<size_t>(s) * M + gm) * hidden + off
                );
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float inj = inj4[s];
                const float2 clo = __half22float2(*reinterpret_cast<const __half2*>(&cu4[s].x));
                const float2 chi = __half22float2(*reinterpret_cast<const __half2*>(&cu4[s].y));
                const float c0 = __builtin_fmaf(inj, acc.x, clo.x);
                const float c1 = __builtin_fmaf(inj, acc.y, clo.y);
                const float c2 = __builtin_fmaf(inj, acc.z, chi.x);
                const float c3 = __builtin_fmaf(inj, acc.w, chi.y);
                const __half2 h01 = __float22half2_rn(make_float2(c0, c1));
                const __half2 h23 = __float22half2_rn(make_float2(c2, c3));
                *reinterpret_cast<uint2*>(hi_u16 + (static_cast<size_t>(s) * M + gm) * hidden + off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23)
                );
                if (hc_ss_opt) {
                    sq[s] = __builtin_fmaf(c0, c0, sq[s]);
                    sq[s] = __builtin_fmaf(c1, c1, sq[s]);
                    sq[s] = __builtin_fmaf(c2, c2, sq[s]);
                    sq[s] = __builtin_fmaf(c3, c3, sq[s]);
                }
            }
        } else {
            for (int s = 0; s < hc_streams; ++s) {
                const float inj = inj_tok[s];
                const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + off;
                const uint2 cu = *reinterpret_cast<const uint2*>(hi_u16 + hi_off);
                const float2 clo = __half22float2(*reinterpret_cast<const __half2*>(&cu.x));
                const float2 chi = __half22float2(*reinterpret_cast<const __half2*>(&cu.y));
                const float c0 = __builtin_fmaf(inj, acc.x, clo.x);
                const float c1 = __builtin_fmaf(inj, acc.y, clo.y);
                const float c2 = __builtin_fmaf(inj, acc.z, chi.x);
                const float c3 = __builtin_fmaf(inj, acc.w, chi.y);
                const __half2 h01 = __float22half2_rn(make_float2(c0, c1));
                const __half2 h23 = __float22half2_rn(make_float2(c2, c3));
                *reinterpret_cast<uint2*>(hi_u16 + hi_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23)
                );
                if (hc_ss_opt) {
                    sq[s] = __builtin_fmaf(c0, c0, sq[s]);
                    sq[s] = __builtin_fmaf(c1, c1, sq[s]);
                    sq[s] = __builtin_fmaf(c2, c2, sq[s]);
                    sq[s] = __builtin_fmaf(c3, c3, sq[s]);
                }
            }
        }
    }
    if (hc_ss_opt) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss_opt[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// Sparse MoE HC residual inject (INT8 y_moe + per-128-group FP16 scale) directly on packed [S, M, hidden] FP16.
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_hc_inject_inv_tok_i8_hf16_k(
    __half* __restrict__ hc_h_f16,
    const uint32_t* __restrict__ y_moe_i8_u32,
    const float* __restrict__ y_moe_scale_f32,
    const int* __restrict__ inv_map,
    const __half* __restrict__ y_shared_f16_opt,
    const float* __restrict__ hc_inj,
    int M,
    int hidden,
    int top_k,
    int hc_streams,
    float* __restrict__ hc_ss_opt
) {
    __shared__ int s_inv[16];
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (tid < top_k && tid < 16) {
        s_inv[tid] = inv_map[static_cast<size_t>(gm) * top_k + tid];
    }
    lds_sync();

    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    uint16_t* hi_u16 = reinterpret_cast<uint16_t*>(hc_h_f16);
    const uint16_t* ysh = reinterpret_cast<const uint16_t*>(y_shared_f16_opt);
    const size_t k_u32 = static_cast<size_t>(hidden >> 2);
    const size_t g_stride = static_cast<size_t>(hidden >> 7);
    float sq[8] = {};

    for (int blk = wave; blk < hidden / 128; blk += 8) {
        const int off = blk * 128 + lane * 4;
        const size_t off4 = static_cast<size_t>(blk) * 32 + lane;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint2 sh_u2 = make_uint2(0u, 0u);
        if (top_k == 10) {
            uint32_t pk[10] = {};
            float sc_f[10] = {};
            if (ysh) {
                sh_u2 = *reinterpret_cast<const uint2*>(ysh + static_cast<size_t>(gm) * hidden + off);
            }
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const int p = s_inv[k];
                if (p >= 0) {
                    pk[k] = prefill_load_nt_u32(y_moe_i8_u32 + static_cast<size_t>(p) * k_u32 + off4);
                    sc_f[k] = y_moe_scale_f32[static_cast<size_t>(p) * g_stride + blk];
                }
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
            if (ysh) {
                const float2 slo = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.x));
                const float2 shi = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.y));
                acc.x = slo.x;
                acc.y = slo.y;
                acc.z = shi.x;
                acc.w = shi.y;
            }
#pragma unroll
            for (int k = 0; k < 10; ++k) {
                const uint32_t w = pk[k];
                const float sc = sc_f[k];
                acc.x = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), sc, acc.x);
                acc.y = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), sc, acc.y);
                acc.z = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), sc, acc.z);
                acc.w = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), sc, acc.w);
            }
        } else {
            const int lim = (top_k < 16) ? top_k : 16;
            if (ysh) {
                sh_u2 = *reinterpret_cast<const uint2*>(ysh + static_cast<size_t>(gm) * hidden + off);
                const float2 slo = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.x));
                const float2 shi = __half22float2(*reinterpret_cast<const __half2*>(&sh_u2.y));
                acc.x = slo.x;
                acc.y = slo.y;
                acc.z = shi.x;
                acc.w = shi.y;
            }
            for (int k = 0; k < lim; ++k) {
                const int p = s_inv[k];
                if (p >= 0) {
                    const uint32_t w = prefill_load_nt_u32(y_moe_i8_u32 + static_cast<size_t>(p) * k_u32 + off4);
                    const float sc = y_moe_scale_f32[static_cast<size_t>(p) * g_stride + blk];
                    acc.x = __builtin_fmaf(static_cast<float>(static_cast<int8_t>(w & 0xFFu)), sc, acc.x);
                    acc.y = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu)), sc, acc.y);
                    acc.z = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)), sc, acc.z);
                    acc.w = __builtin_fmaf(static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu)), sc, acc.w);
                }
            }
        }

        if (hc_streams == 4) {
            float inj4[4];
            uint2 cu4[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                inj4[s] = inj_tok[s];
                cu4[s] = *reinterpret_cast<const uint2*>(
                    hi_u16 + (static_cast<size_t>(s) * M + gm) * hidden + off
                );
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float inj = inj4[s];
                const float2 clo = __half22float2(*reinterpret_cast<const __half2*>(&cu4[s].x));
                const float2 chi = __half22float2(*reinterpret_cast<const __half2*>(&cu4[s].y));
                const float c0 = __builtin_fmaf(inj, acc.x, clo.x);
                const float c1 = __builtin_fmaf(inj, acc.y, clo.y);
                const float c2 = __builtin_fmaf(inj, acc.z, chi.x);
                const float c3 = __builtin_fmaf(inj, acc.w, chi.y);
                const __half2 h01 = __float22half2_rn(make_float2(c0, c1));
                const __half2 h23 = __float22half2_rn(make_float2(c2, c3));
                *reinterpret_cast<uint2*>(hi_u16 + (static_cast<size_t>(s) * M + gm) * hidden + off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23)
                );
                if (hc_ss_opt) {
                    sq[s] = __builtin_fmaf(c0, c0, sq[s]);
                    sq[s] = __builtin_fmaf(c1, c1, sq[s]);
                    sq[s] = __builtin_fmaf(c2, c2, sq[s]);
                    sq[s] = __builtin_fmaf(c3, c3, sq[s]);
                }
            }
        } else {
            for (int s = 0; s < hc_streams; ++s) {
                const float inj = inj_tok[s];
                const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + off;
                const uint2 cu = *reinterpret_cast<const uint2*>(hi_u16 + hi_off);
                const float2 clo = __half22float2(*reinterpret_cast<const __half2*>(&cu.x));
                const float2 chi = __half22float2(*reinterpret_cast<const __half2*>(&cu.y));
                const float c0 = __builtin_fmaf(inj, acc.x, clo.x);
                const float c1 = __builtin_fmaf(inj, acc.y, clo.y);
                const float c2 = __builtin_fmaf(inj, acc.z, chi.x);
                const float c3 = __builtin_fmaf(inj, acc.w, chi.y);
                const __half2 h01 = __float22half2_rn(make_float2(c0, c1));
                const __half2 h23 = __float22half2_rn(make_float2(c2, c3));
                *reinterpret_cast<uint2*>(hi_u16 + hi_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23)
                );
                if (hc_ss_opt) {
                    sq[s] = __builtin_fmaf(c0, c0, sq[s]);
                    sq[s] = __builtin_fmaf(c1, c1, sq[s]);
                    sq[s] = __builtin_fmaf(c2, c2, sq[s]);
                    sq[s] = __builtin_fmaf(c3, c3, sq[s]);
                }
            }
        }
    }
    if (hc_ss_opt) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss_opt[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// Unpack `[S, M, D]` FP16 (`hc_up_logits_f16`) into `[M, S, D]` FP32 (`h_chunk`) for MTP warmup.
// Grid: `(M, S, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_unpack_chunk_f16_to_f32_k(
    const __half* __restrict__ hc_hi_f16,
    float* __restrict__ h_chunk_out,
    int D,
    int S,
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    const int s = static_cast<int>(blockIdx.y);
    if (m >= M || s >= S) return;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(hc_hi_f16) + (static_cast<size_t>(s) * M + m) * D;
    float* dst = h_chunk_out + (static_cast<size_t>(m) * S + s) * D;
    for (int d = threadIdx.x; d < D; d += 256) {
        dst[d] = f16_bits_to_f32(src[d]);
    }
}

// Extract token `gm` from `[S, M, D]` FP16 into `[S, D]` FP32 (`h_buf`).
// Grid: `(S, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_extract_last_f16_to_f32_k(
    const __half* __restrict__ hc_hi_f16,
    float* __restrict__ h_out,
    int D,
    int S,
    int M,
    int gm
) {
    const int s = static_cast<int>(blockIdx.x);
    if (s >= S) return;
    const uint16_t* src = reinterpret_cast<const uint16_t*>(hc_hi_f16) + (static_cast<size_t>(s) * M + gm) * D;
    float* dst = h_out + static_cast<size_t>(s) * D;
    for (int d = threadIdx.x; d < D; d += 256) {
        dst[d] = f16_bits_to_f32(src[d]);
    }
}

// Shared-expert WHT128 + svh + shared_wt -> FP16 y_shared_f16[M, hidden].
// Grid: `(hidden / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_shared_to_f16_k(
    const __half* __restrict__ y_raw_f16,
    const uint16_t* __restrict__ svh,
    const float* __restrict__ shared_wt_m,
    __half* __restrict__ y_shared_f16,
    int M,
    int hidden
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (m >= M || off >= hidden) return;

    const size_t idx = static_cast<size_t>(m) * hidden + off;
    const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_raw_f16) + idx);
    float v[4] = {
        f16_bits_to_f32(hu.x & 0xFFFFu), f16_bits_to_f32(hu.x >> 16),
        f16_bits_to_f32(hu.y & 0xFFFFu), f16_bits_to_f32(hu.y >> 16)
    };
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    const float w_tok = shared_wt_m[m];
    const uint2 sv = svh ? *reinterpret_cast<const uint2*>(svh + off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const __half2 h01 = __halves2half2(
        __float2half_rn(w_tok * (v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu))),
        __float2half_rn(w_tok * (v[1] * kNorm * f16_bits_to_f32(sv.x >> 16)))
    );
    const __half2 h23 = __halves2half2(
        __float2half_rn(w_tok * (v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu))),
        __float2half_rn(w_tok * (v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)))
    );
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_shared_f16) + idx) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23)
    );
}

// Gather routed FP16 expert outputs via inv_map + optional y_shared_f16 -> inject into hc_h[M, S, hidden] (+ optional pre-pack).
// Grid: `(hidden / 128, M.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void moe_hc_inject_inv_f16_k(
    float* __restrict__ hc_h,                       // [M, S, hidden]
    const __half* __restrict__ y_down_sorted_f16,   // [total_routed, hidden]
    const __half* __restrict__ y_shared_f16_opt,    // [M, hidden] or nullptr
    const float* __restrict__ hc_inj,               // [M, S]
    const int* __restrict__ inv_map,                // [M, top_k]
    const int* __restrict__ active_k_opt,           // [M] or nullptr
    int M,
    int hidden,
    int hc_streams,
    int top_k,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt
) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gm = static_cast<int>(blockIdx.y) * 4 + wave;
    const int off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (gm >= M || off >= hidden) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (y_shared_f16_opt) {
        const uint2 sh = *reinterpret_cast<const uint2*>(
            reinterpret_cast<const uint16_t*>(y_shared_f16_opt) + static_cast<size_t>(gm) * hidden + off
        );
        s0 = f16_bits_to_f32(sh.x & 0xFFFFu);
        s1 = f16_bits_to_f32(sh.x >> 16);
        s2 = f16_bits_to_f32(sh.y & 0xFFFFu);
        s3 = f16_bits_to_f32(sh.y >> 16);
    }
    const int ak = active_k_opt ? active_k_opt[gm] : top_k;
    const int* tok_inv = inv_map + static_cast<size_t>(gm) * top_k;
    const uint16_t* yd = reinterpret_cast<const uint16_t*>(y_down_sorted_f16);
    for (int k = 0; k < ak; ++k) {
        const int p = tok_inv[k];
        if (p >= 0) {
            const uint2 yv = *reinterpret_cast<const uint2*>(yd + static_cast<size_t>(p) * hidden + off);
            s0 += f16_bits_to_f32(yv.x & 0xFFFFu);
            s1 += f16_bits_to_f32(yv.x >> 16);
            s2 += f16_bits_to_f32(yv.y & 0xFFFFu);
            s3 += f16_bits_to_f32(yv.y >> 16);
        }
    }

    hc_inject_pack_f16_ss(
        hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, make_float4(s0, s1, s2, s3), gm, M, hidden, off, hc_streams, lane
    );
}

// High-occupancy M_TILE=192 PACKED_X + PF=2 Fused Dense EXL3 WMMA + WHT128 + svh + optional HC inject.
// Grid: `(M.div_ceil(192), out_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_dense_192_k(
    const uint32_t* __restrict__ trellis,
    const __half* __restrict__ xh_packed,  // [in_dim/16, M, 16]
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k,
    int hc_streams,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt
) {
    const int m_base = static_cast<int>(blockIdx.x) * 192;
    const int n_blk0 = static_cast<int>(blockIdx.y) * 8;
    const int n_col0 = n_blk0 * 16;
    if (m_base >= M || n_col0 >= out_dim) return;

    __shared__ union {
        uint16_t b[2][128][40]; // 20,480 B (K=32 double-buffered)
        float ep[16][132];      //  8,448 B
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const int rem_m = M - m_base;
    const bool active_ms[3] = { (w_m * 16) < rem_m, (64 + w_m * 16) < rem_m, (128 + w_m * 16) < rem_m };

    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(xh_packed);
    const bool fast_k4 = (k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx,
            static_cast<uint32_t>(n_blk0 + wave),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            static_cast<uint32_t>(split_k)
        );
        const uint32_t* tile = trellis + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    if (a_tiles > 0u) {
        if (fast_k4) {
            uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
            load_w_pair(0u, w0_0, w1_0);
            if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
            decode_exl3_k4_mul1_regs_to_lds<40>(w0_0, w1_0, lane, &s.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_regs_to_lds<40>(w0_1, w1_1, lane, &s.b[0][wave * 16], 16);
            }
        } else {
            const uint32_t t0 = prefill_map_tile(
                0u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(mode), static_cast<uint32_t>(split_k)
            );
            decode_exl3_tile_to_lds<40>(trellis, t0, k2, cb_id, lane, &s.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                const uint32_t t1 = prefill_map_tile(
                    1u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(mode), static_cast<uint32_t>(split_k)
                );
                decode_exl3_tile_to_lds<40>(trellis, t1, k2, cb_id, lane, &s.b[0][wave * 16], 16);
            }
        }
        lds_sync();
    }

    f32x8 acc[3][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (fast_k4) {
            if (has_nxt0) load_w_pair(a + 2u, nw0_0, nw1_0);
            if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);
        }

        const uint16_t* xh_a0 = xh_u16 + static_cast<size_t>(a) * M * 16u;
        const uint16_t* xh_a1 = has_k1 ? (xh_u16 + static_cast<size_t>(a + 1u) * M * 16u) : nullptr;
        {
            f16x16 af[3] = {};
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    if (row < rem_m) {
                        af[rt] = load_f16x16_lds(xh_a0 + static_cast<size_t>(m_base + row) * 16u);
                    }
                }
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.b[buf][w_n * 64 + ct * 16 + r16][0]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (active_ms[rt]) {
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[rt], bf, acc[rt][ct]);
#endif
                    }
                }
            }
        }
        if (has_k1) {
            f16x16 af[3] = {};
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (active_ms[rt]) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    if (row < rem_m) {
                        af[rt] = load_f16x16_lds(xh_a1 + static_cast<size_t>(m_base + row) * 16u);
                    }
                }
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.b[buf][w_n * 64 + ct * 16 + r16][16]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (active_ms[rt]) {
#if defined(__AMDGCN__)
                        acc[rt][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[rt], bf, acc[rt][ct]);
#endif
                    }
                }
            }
        }

        if (has_nxt0) {
            if (fast_k4) {
                decode_exl3_k4_mul1_regs_to_lds<40>(nw0_0, nw1_0, lane, &s.b[nxt][wave * 16], 0);
                if (has_nxt1) {
                    decode_exl3_k4_mul1_regs_to_lds<40>(nw0_1, nw1_1, lane, &s.b[nxt][wave * 16], 16);
                }
            } else {
                const uint32_t t0 = prefill_map_tile(
                    a + 2u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(mode), static_cast<uint32_t>(split_k)
                );
                decode_exl3_tile_to_lds<40>(trellis, t0, k2, cb_id, lane, &s.b[nxt][wave * 16], 0);
                if (has_nxt1) {
                    const uint32_t t1 = prefill_map_tile(
                        a + 3u, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(mode), static_cast<uint32_t>(split_k)
                    );
                    decode_exl3_tile_to_lds<40>(trellis, t1, k2, cb_id, lane, &s.b[nxt][wave * 16], 16);
                }
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_s = 0; wm_s < 4; ++wm_s) {
            const int row0 = rt * 64 + wm_s * 16;
            if (row0 < rem_m) {
                lds_sync();
                if (w_m == wm_s) {
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 8 + wave;
                    const int gm = m_base + row0 + r;
                    if (gm < M) {
                        wmma_epilogue_wht128_store(
                            s.ep[r], svh, y_out, hc_h, hc_inj, gm, out_dim, n_col0, hc_streams, lane,
                            M, hc_hi_f16_opt, hc_ss_opt
                        );
                    }
                }
            }
        }
    }
}

// Zero-barrier wave-independent M_TILE=128 PACKED_X + PF=2 Grouped MoE Gate -> FP16 moe_gate_f16.
// Each wave owns 16 output columns and 8 WMMA M-tiles (0..127 rows) with 0 LDS barriers in the K-loop.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 4)
void exl3_wmma_moe_gate_w128_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_packed, // [hidden/16, total_routed, 16]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,          // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ float s_ep[16][132]; // 8,448 B (epilogue only)

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const int total_routed = num_work_tiles[1];

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g_packed);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = g_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    uint32_t cur_w0 = 0u, cur_w1 = 0u, nxt_w0 = 0u, nxt_w1 = 0u;
    if (fast_k4) {
        if (a_tiles > 0u) load_w_pair(0u, cur_w0, cur_w1);
        if (a_tiles > 1u) load_w_pair(1u, nxt_w0, nxt_w1);
    }

    f32x8 acc[8] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        const f16x16 bf = fast_k4
            ? decode_exl3_k4_mul1_to_bf(cur_w0, cur_w1, lane)
            : decode_exl3_tile_to_bf(
                g_tr,
                prefill_map_tile(
                    a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                ),
                exp_k2,
                cb_id,
                lane
            );
        if (fast_k4) {
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
            if ((a + 2u) < a_tiles) load_w_pair(a + 2u, nxt_w0, nxt_w1);
        }

        const uint16_t* xh_a = xh_u16 + static_cast<size_t>(a) * total_routed * 16u;
#pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
            if (rm * 16 < wt.count) {
                const int row = rm * 16 + r16;
                const f16x16 af = (row < wt.count)
                    ? load_f16x16_lds(xh_a + static_cast<size_t>(wt.start + row) * 16u)
                    : f16x16{};
#if defined(__AMDGCN__)
                acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[rm]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rm = 0; rm < 8; ++rm) {
        const int row0 = rm * 16;
        if (row0 < wt.count) {
            if (rm > 0) lds_sync();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_ep[2 * e + half_lane][wave * 16 + n_in16] = acc[rm][e];
            }
            lds_sync();
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const float4 gp = *reinterpret_cast<const float4*>(&s_ep[r][lane * 4]);
                    float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                    wht128_wave32(gv);
                    const __half2 h01 = __halves2half2(__float2half_rn(gv[0] * kNorm * gs[0]), __float2half_rn(gv[1] * kNorm * gs[1]));
                    const __half2 h23 = __halves2half2(__float2half_rn(gv[2] * kNorm * gs[2]), __float2half_rn(gv[3] * kNorm * gs[3]));
                    const size_t dst_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(moe_gate_f16) + dst_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
    }
}

// Zero-barrier wave-independent M_TILE=128 PACKED_X + PF=2 Grouped MoE Up + SwiGLU -> coalesced PACKED_X mid_xh_packed.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 4)
void exl3_wmma_moe_up_swiglu_w128_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_packed, // [hidden/16, total_routed, 16]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    const __half* __restrict__ moe_gate_f16,    // [total_routed, inter]
    __half* __restrict__ mid_xh_packed,         // [inter/16, total_routed, 16]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ float s_ep[16][132];    // 8,448 B
    __shared__ uint16_t s_pk[16][136]; // 4,352 B -> 12,800 B total (<16 KB)

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const int total_routed = num_work_tiles[1];

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u_packed);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = u_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    uint32_t cur_w0 = 0u, cur_w1 = 0u, nxt_w0 = 0u, nxt_w1 = 0u;
    if (fast_k4) {
        if (a_tiles > 0u) load_w_pair(0u, cur_w0, cur_w1);
        if (a_tiles > 1u) load_w_pair(1u, nxt_w0, nxt_w1);
    }

    f32x8 acc[8] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        const f16x16 bf = fast_k4
            ? decode_exl3_k4_mul1_to_bf(cur_w0, cur_w1, lane)
            : decode_exl3_tile_to_bf(
                u_tr,
                prefill_map_tile(
                    a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                ),
                exp_k2,
                cb_id,
                lane
            );
        if (fast_k4) {
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
            if ((a + 2u) < a_tiles) load_w_pair(a + 2u, nxt_w0, nxt_w1);
        }

        const uint16_t* xh_a = xh_u16 + static_cast<size_t>(a) * total_routed * 16u;
#pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
            if (rm * 16 < wt.count) {
                const int row = rm * 16 + r16;
                const f16x16 af = (row < wt.count)
                    ? load_f16x16_lds(xh_a + static_cast<size_t>(wt.start + row) * 16u)
                    : f16x16{};
#if defined(__AMDGCN__)
                acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[rm]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rm = 0; rm < 8; ++rm) {
        const int row0 = rm * 16;
        if (row0 < wt.count) {
            if (rm > 0) lds_sync();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_ep[2 * e + half_lane][wave * 16 + n_in16] = acc[rm][e];
            }
            lds_sync();
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const int p_idx = wt.start + row0 + r;
                    const size_t gate_off = static_cast<size_t>(p_idx) * inter + out_off;
                    const uint2 gp = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off);
                    const float gvals[4] = {
                        f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                        f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                    };
                    const float4 up = *reinterpret_cast<const float4*>(&s_ep[r][lane * 4]);
                    float uv[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(uv);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gval = gvals[i];
                        const float uval = uv[i] * kNorm * us[i];
                        const float act = (gval / (1.0f + expf(-gval))) * uval;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                    const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                    *reinterpret_cast<uint2*>(&s_pk[r][lane * 4]) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
            lds_sync();
            const int rr_sub = lane >> 2;
            const int c4 = (lane & 3) * 4;
            for (int pass = 0; pass < 16; pass += 8) {
                const int rr = pass + rr_sub;
                if (row0 + rr < wt.count) {
                    const int p_idx = wt.start + row0 + rr;
                    const size_t pk_off = (static_cast<size_t>((n_col0 >> 4) + wave) * total_routed + p_idx) * 16u + c4;
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_packed) + pk_off) =
                        *reinterpret_cast<const uint2*>(&s_pk[rr][wave * 16 + c4]);
                }
            }
        }
    }
}

// Zero-barrier wave-independent M_TILE=128 PACKED_X + PF=2 Grouped MoE Down -> contiguous FP16 y_down_sorted[total_routed, hidden].
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 4)
void exl3_wmma_moe_down_w128_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,  // [inter/16, total_routed, 16]
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_down_sorted_f16,     // [total_routed, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ float s_ep[16][132]; // 8,448 B (epilogue only)

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const int total_routed = num_work_tiles[1];

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_packed);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = d_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    uint32_t cur_w0 = 0u, cur_w1 = 0u, nxt_w0 = 0u, nxt_w1 = 0u;
    if (fast_k4) {
        if (a_tiles > 0u) load_w_pair(0u, cur_w0, cur_w1);
        if (a_tiles > 1u) load_w_pair(1u, nxt_w0, nxt_w1);
    }

    f32x8 acc[8] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        const f16x16 bf = fast_k4
            ? decode_exl3_k4_mul1_to_bf(cur_w0, cur_w1, lane)
            : decode_exl3_tile_to_bf(
                d_tr,
                prefill_map_tile(
                    a, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                ),
                exp_k2,
                cb_id,
                lane
            );
        if (fast_k4) {
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
            if ((a + 2u) < a_tiles) load_w_pair(a + 2u, nxt_w0, nxt_w1);
        }

        const uint16_t* mid_a = mid_u16 + static_cast<size_t>(a) * total_routed * 16u;
#pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
            if (rm * 16 < wt.count) {
                const int row = rm * 16 + r16;
                const f16x16 af = (row < wt.count)
                    ? load_f16x16_lds(mid_a + static_cast<size_t>(wt.start + row) * 16u)
                    : f16x16{};
#if defined(__AMDGCN__)
                acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[rm]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rm = 0; rm < 8; ++rm) {
        const int row0 = rm * 16;
        if (row0 < wt.count) {
            if (rm > 0) lds_sync();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_ep[2 * e + half_lane][wave * 16 + n_in16] = acc[rm][e];
            }
            lds_sync();
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const int pos_sorted = wt.start + row0 + r;
                    const float w_tok = sorted_wts[pos_sorted];
                    const float4 pv = *reinterpret_cast<const float4*>(&s_ep[r][lane * 4]);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    const __half2 h01 = __halves2half2(
                        __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                        __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                    );
                    const __half2 h23 = __halves2half2(
                        __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                        __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                    );
                    const size_t dst_off = static_cast<size_t>(pos_sorted) * hidden + out_off;
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_down_sorted_f16) + dst_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01),
                        *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
    }
}

// Zero-barrier wave-independent M_TILE=128 PACKED_X + PF=2 Fused Dense EXL3 WMMA + WHT128 + svh + optional HC inject & pre-pack.
// Grid: `(M.div_ceil(128), out_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 4)
void exl3_wmma_dense_w128_k(
    const uint32_t* __restrict__ trellis,
    const __half* __restrict__ xh_packed,  // [in_dim/16, M, 16]
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    int M,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k,
    int hc_streams,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt
) {
    const int m_base = static_cast<int>(blockIdx.x) * 128;
    const int n_blk0 = static_cast<int>(blockIdx.y) * 8;
    const int n_col0 = n_blk0 * 16;
    if (m_base >= M || n_col0 >= out_dim) return;

    __shared__ float s_ep[16][132]; // 8,448 B (epilogue only)

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const int rem_m = M - m_base;

    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(xh_packed);
    const bool fast_k4 = (k2 == 8 && cb_id == 0);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx,
            static_cast<uint32_t>(n_blk0 + wave),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            static_cast<uint32_t>(split_k)
        );
        const uint32_t* tile = trellis + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };

    uint32_t cur_w0 = 0u, cur_w1 = 0u, nxt_w0 = 0u, nxt_w1 = 0u;
    if (fast_k4) {
        if (a_tiles > 0u) load_w_pair(0u, cur_w0, cur_w1);
        if (a_tiles > 1u) load_w_pair(1u, nxt_w0, nxt_w1);
    }

    f32x8 acc[8] = {};

#pragma nounroll
    for (uint32_t a = 0; a < a_tiles; ++a) {
        const f16x16 bf = fast_k4
            ? decode_exl3_k4_mul1_to_bf(cur_w0, cur_w1, lane)
            : decode_exl3_tile_to_bf(
                trellis,
                prefill_map_tile(
                    a,
                    static_cast<uint32_t>(n_blk0 + wave),
                    a_tiles,
                    b_tiles,
                    static_cast<uint32_t>(mode),
                    static_cast<uint32_t>(split_k)
                ),
                k2,
                cb_id,
                lane
            );
        if (fast_k4) {
            cur_w0 = nxt_w0;
            cur_w1 = nxt_w1;
            if ((a + 2u) < a_tiles) load_w_pair(a + 2u, nxt_w0, nxt_w1);
        }

        const uint16_t* xh_a = xh_u16 + static_cast<size_t>(a) * M * 16u;
#pragma unroll
        for (int rm = 0; rm < 8; ++rm) {
            if (rm * 16 < rem_m) {
                const int row = rm * 16 + r16;
                const f16x16 af = (row < rem_m)
                    ? load_f16x16_lds(xh_a + static_cast<size_t>(m_base + row) * 16u)
                    : f16x16{};
#if defined(__AMDGCN__)
                acc[rm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[rm]);
#endif
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

#pragma unroll
    for (int rm = 0; rm < 8; ++rm) {
        const int row0 = rm * 16;
        if (row0 < rem_m) {
            if (rm > 0) lds_sync();
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_ep[2 * e + half_lane][wave * 16 + n_in16] = acc[rm][e];
            }
            lds_sync();
            for (int pass = 0; pass < 2; ++pass) {
                const int r = pass * 8 + wave;
                const int gm = m_base + row0 + r;
                if (gm < M) {
                    wmma_epilogue_wht128_store(
                        s_ep[r], svh, y_out, hc_h, hc_inj, gm, out_dim, n_col0, hc_streams, lane,
                        M, hc_hi_f16_opt, hc_ss_opt
                    );
                }
            }
        }
    }
}


// WHT-absorbed 128x128 EXL3->FP16 dequantize: W_eff = diag(svh) * H128 * W_raw * H128 * diag(suh).
// Grid: `(out_dim / 128, in_dim / 128, batch_experts)`, Block: `(256, 1, 1)` (32 KB LDS = 2 blocks/CU).
extern "C" __global__ __launch_bounds__(256)
void exl3_dequant_wht_experts_f16_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_suh,
    const uint16_t* __restrict__ exp_svh,
    const int* __restrict__ rank_expert_opt,
    __half* __restrict__ dst_w_f16,
    int rank_start_idx,
    int batch_experts,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16,
    size_t dst_exp_stride_u16,
    size_t dst_row_offset_u16
) {
    const int b = static_cast<int>(blockIdx.z);
    if (b >= batch_experts) return;
    const int n0 = static_cast<int>(blockIdx.x) * 128;
    const int k0 = static_cast<int>(blockIdx.y) * 128;
    if (n0 >= out_dim || k0 >= in_dim) return;

    __shared__ alignas(16) uint16_t s_w[128][128];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int eid = rank_expert_opt ? rank_expert_opt[rank_start_idx + b] : 0;
    const uint32_t* tr = exp_tr + static_cast<size_t>(eid) * tr_stride_u32;
    const uint16_t* suh = exp_suh ? (exp_suh + static_cast<size_t>(eid) * suh_stride_u16) : nullptr;
    const uint16_t* svh = exp_svh ? (exp_svh + static_cast<size_t>(eid) * svh_stride_u16) : nullptr;

    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint32_t a_idx = static_cast<uint32_t>((k0 >> 4) + wave);
    const uint32_t b_base = static_cast<uint32_t>(n0 >> 4);

#pragma nounroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx,
            b_base + static_cast<uint32_t>(t),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            static_cast<uint32_t>(split_k)
        );
        decode_exl3_tile_to_lds<128>(
            tr,
            t_idx,
            k2,
            cb_id,
            lane,
            reinterpret_cast<uint16_t (*)[128]>(&s_w[t * 16][wave * 16]),
            0
        );
    }
    lds_sync();

    constexpr float kNorm = 0.088388347648f;
    const int col4 = lane * 4;
    const uint2 su_u = suh
        ? *reinterpret_cast<const uint2*>(suh + k0 + col4)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float su_f[4] = {
        kNorm * f16_bits_to_f32(su_u.x & 0xFFFFu),
        kNorm * f16_bits_to_f32(su_u.x >> 16),
        kNorm * f16_bits_to_f32(su_u.y & 0xFFFFu),
        kNorm * f16_bits_to_f32(su_u.y >> 16),
    };
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int r = p * 8 + wave;
        const uint2 xv = *reinterpret_cast<const uint2*>(&s_w[r][col4]);
        float v[4] = {
            f16_bits_to_f32(xv.x & 0xFFFFu),
            f16_bits_to_f32(xv.x >> 16),
            f16_bits_to_f32(xv.y & 0xFFFFu),
            f16_bits_to_f32(xv.y >> 16),
        };
        wht128_wave32(v);
        const __half2 h01 = __halves2half2(__float2half_rn(v[0] * su_f[0]), __float2half_rn(v[1] * su_f[1]));
        const __half2 h23 = __halves2half2(__float2half_rn(v[2] * su_f[2]), __float2half_rn(v[3] * su_f[3]));
        const int sw = col4 ^ ((r & 15) << 3);
        *reinterpret_cast<uint2*>(&s_w[r][sw]) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
    }
    lds_sync();

    const uint2 sv_u = svh
        ? *reinterpret_cast<const uint2*>(svh + n0 + col4)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        kNorm * f16_bits_to_f32(sv_u.x & 0xFFFFu),
        kNorm * f16_bits_to_f32(sv_u.x >> 16),
        kNorm * f16_bits_to_f32(sv_u.y & 0xFFFFu),
        kNorm * f16_bits_to_f32(sv_u.y >> 16),
    };
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int c = p * 8 + wave;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rr = col4 + i;
            v[i] = f16_bits_to_f32(s_w[rr][c ^ ((rr & 15) << 3)]);
        }
        wht128_wave32(v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int rr = col4 + i;
            const __half h = __float2half_rn(v[i] * sv_f[i]);
            s_w[rr][c ^ ((rr & 15) << 3)] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
    lds_sync();

    uint16_t* const dst_u16 = reinterpret_cast<uint16_t*>(dst_w_f16)
        + static_cast<size_t>(b) * dst_exp_stride_u16
        + dst_row_offset_u16;
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int r = p * 8 + wave;
        const int sw = col4 ^ ((r & 15) << 3);
        const uint2 out_v = *reinterpret_cast<const uint2*>(&s_w[r][sw]);
        *reinterpret_cast<uint2*>(dst_u16 + static_cast<size_t>(n0 + r) * in_dim + k0 + col4) = out_v;
    }
}

// One-shot load-time quantizer: decodes EXL3 lm_head `[out_dim, in_dim]` into `H128_in`-space
// per-128 Lloyd-Max Q2 (`168.85 MB` total for `248320x2560`) directly via 32 KB LDS with zero temp buffer.
// Grid: `(out_dim / 128, in_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_lm_head_to_q2_128_k(
    const uint32_t* __restrict__ lm_tr,
    const uint16_t* __restrict__ lm_svh,
    uint32_t* __restrict__ dst_q2,
    uint16_t* __restrict__ dst_sc,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    const int n0 = static_cast<int>(blockIdx.x) * 128;
    const int k0 = static_cast<int>(blockIdx.y) * 128;
    if (n0 >= out_dim || k0 >= in_dim) return;

    __shared__ alignas(16) uint16_t s_w[128][128];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint32_t a_idx = static_cast<uint32_t>((k0 >> 4) + wave);
    const uint32_t b_base = static_cast<uint32_t>(n0 >> 4);

#pragma nounroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx,
            b_base + static_cast<uint32_t>(t),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            static_cast<uint32_t>(split_k)
        );
        decode_exl3_tile_to_lds<128>(
            lm_tr,
            t_idx,
            k2,
            cb_id,
            lane,
            reinterpret_cast<uint16_t (*)[128]>(&s_w[t * 16][wave * 16]),
            0
        );
    }
    lds_sync();

    constexpr float kNorm = 0.088388347648f;
    const int col4 = lane * 4;
    const uint2 sv_u = lm_svh
        ? *reinterpret_cast<const uint2*>(lm_svh + n0 + col4)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        kNorm * f16_bits_to_f32(sv_u.x & 0xFFFFu),
        kNorm * f16_bits_to_f32(sv_u.x >> 16),
        kNorm * f16_bits_to_f32(sv_u.y & 0xFFFFu),
        kNorm * f16_bits_to_f32(sv_u.y >> 16),
    };
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int c = p * 8 + wave;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = f16_bits_to_f32(s_w[col4 + i][c]);
        }
        wht128_wave32(v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half h = __float2half_rn(v[i] * sv_f[i]);
            s_w[col4 + i][c] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
    lds_sync();

    const int n_words = in_dim >> 4;
    const int n_groups = in_dim >> 7;
    const int w_base = k0 >> 4;
    const int g_idx = k0 >> 7;
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int r = p * 8 + wave;
        const uint2 xv = *reinterpret_cast<const uint2*>(&s_w[r][col4]);
        const float v[4] = {
            f16_bits_to_f32(xv.x & 0xFFFFu),
            f16_bits_to_f32(xv.x >> 16),
            f16_bits_to_f32(xv.y & 0xFFFFu),
            f16_bits_to_f32(xv.y >> 16),
        };
        float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor(sq, off, 32);
        }
        const float rms = sqrtf(sq * (1.0f / 128.0f)) + 1e-8f;
        const float inv = 1.0f / rms;
        uint32_t b8 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float u = v[i] * inv;
            const uint32_t c = (u < -0.9816f) ? 0u : ((u < 0.0f) ? 1u : ((u < 0.9816f) ? 2u : 3u));
            b8 |= (c << (2 * i));
        }
        const uint32_t b_p1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(b8), 1, 32));
        const uint32_t b_p2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(b8), 2, 32));
        const uint32_t b_p3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(b8), 3, 32));
        if ((lane & 3) == 0) {
            const uint32_t w16 = b8 | (b_p1 << 8) | (b_p2 << 16) | (b_p3 << 24);
            dst_q2[static_cast<size_t>(n0 + r) * n_words + w_base + (lane >> 2)] = w16;
        }
        if (lane == 0) {
            const __half sc_h = __float2half_rn(rms);
            dst_sc[static_cast<size_t>(n0 + r) * n_groups + g_idx] = *reinterpret_cast<const uint16_t*>(&sc_h);
        }
    }
}

// Quantize EXL3 lm_head [out_dim, in_dim] into group-64 signed Q4 + F16 scale (drafting only).
// Grid: `(out_dim / 128, in_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_lm_head_to_q4_64_k(
    const uint32_t* __restrict__ lm_tr,
    const uint16_t* __restrict__ lm_svh,
    uint8_t* __restrict__ dst_q4,
    uint16_t* __restrict__ dst_sc,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    const int n0 = static_cast<int>(blockIdx.x) * 128;
    const int k0 = static_cast<int>(blockIdx.y) * 128;
    if (n0 >= out_dim || k0 >= in_dim) return;

    __shared__ alignas(16) uint16_t s_w[128][128];

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint32_t a_idx = static_cast<uint32_t>((k0 >> 4) + wave);
    const uint32_t b_base = static_cast<uint32_t>(n0 >> 4);

#pragma nounroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx,
            b_base + static_cast<uint32_t>(t),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            static_cast<uint32_t>(split_k)
        );
        decode_exl3_tile_to_lds<128>(
            lm_tr,
            t_idx,
            k2,
            cb_id,
            lane,
            reinterpret_cast<uint16_t (*)[128]>(&s_w[t * 16][wave * 16]),
            0
        );
    }
    lds_sync();

    constexpr float kNorm = 0.088388347648f;
    const int col4 = lane * 4;
    const uint2 sv_u = lm_svh
        ? *reinterpret_cast<const uint2*>(lm_svh + n0 + col4)
        : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        kNorm * f16_bits_to_f32(sv_u.x & 0xFFFFu),
        kNorm * f16_bits_to_f32(sv_u.x >> 16),
        kNorm * f16_bits_to_f32(sv_u.y & 0xFFFFu),
        kNorm * f16_bits_to_f32(sv_u.y >> 16),
    };
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int c = p * 8 + wave;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = f16_bits_to_f32(s_w[col4 + i][c]);
        }
        wht128_wave32(v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half h = __float2half_rn(v[i] * sv_f[i]);
            s_w[col4 + i][c] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
    lds_sync();

    const int n_bytes = in_dim >> 1;
    const int n_groups = in_dim >> 6;
    const int b_base_off = k0 >> 1;
    const int g_base = k0 >> 6;
    const int half = lane >> 4;
#pragma nounroll
    for (int p = 0; p < 16; ++p) {
        const int r = p * 8 + wave;
        if (n0 + r >= out_dim) continue;
        const uint2 xv = *reinterpret_cast<const uint2*>(&s_w[r][col4]);
        const float v[4] = {
            f16_bits_to_f32(xv.x & 0xFFFFu),
            f16_bits_to_f32(xv.x >> 16),
            f16_bits_to_f32(xv.y & 0xFFFFu),
            f16_bits_to_f32(xv.y >> 16),
        };
        float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        }
        const float sc_raw = fmaxf(amax * (1.0f / 7.0f), 1e-8f);
        const __half sc_h = __float2half_rn(sc_raw);
        const float inv = 1.0f / fmaxf(__half2float(sc_h), 1e-8f);
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qi = __float2int_rn(v[i] * inv) + 8;
            qi = (qi < 0) ? 0 : ((qi > 15) ? 15 : qi);
            q[i] = static_cast<uint32_t>(qi);
        }
        const uint16_t packed2 = static_cast<uint16_t>((q[0] | (q[1] << 4)) | ((q[2] | (q[3] << 4)) << 8));
        reinterpret_cast<uint16_t*>(dst_q4 + static_cast<size_t>(n0 + r) * n_bytes + b_base_off)[lane] = packed2;
        if ((lane & 15) == 0) {
            dst_sc[static_cast<size_t>(n0 + r) * n_groups + g_base + half] = *reinterpret_cast<const uint16_t*>(&sc_h);
        }
    }
}

// Rescore top-8 128-token vocab blocks from exact EXL3 lm_head in-place into logits[0..out_dim].
// Exploits linearity of output WHT-128 across input blocks: accumulates pre-WHT row sums across k0, then 1x WHT.
// Grid: `(8, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_lm_head_rescore_top8_k(
    const uint32_t* __restrict__ lm_tr,
    const uint16_t* __restrict__ lm_svh,
    const uint16_t* __restrict__ xh_f16,
    const int* __restrict__ top8_blocks,
    float* __restrict__ logits,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    const int blk = top8_blocks[blockIdx.x];
    if (blk < 0) return;
    const int n0 = blk * 128;
    if (n0 >= out_dim) return;

    __shared__ alignas(16) uint16_t s_w[128][128];
    __shared__ float s_x[128];
    __shared__ float s_u[128];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col4 = lane * 4;
    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint32_t b_base = static_cast<uint32_t>(n0 >> 4);

    float u_acc[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) u_acc[p] = 0.0f;

    for (int k0 = 0; k0 < in_dim; k0 += 128) {
        if (tid < 128) {
            s_x[tid] = f16_bits_to_f32(xh_f16[k0 + tid]);
        }
        const uint32_t a_idx = static_cast<uint32_t>((k0 >> 4) + wave);
#pragma nounroll
        for (int t = 0; t < 8; ++t) {
            const uint32_t t_idx = prefill_map_tile(
                a_idx,
                b_base + static_cast<uint32_t>(t),
                a_tiles,
                b_tiles,
                static_cast<uint32_t>(mode),
                static_cast<uint32_t>(split_k)
            );
            decode_exl3_tile_to_lds<128>(
                lm_tr,
                t_idx,
                k2,
                cb_id,
                lane,
                reinterpret_cast<uint16_t (*)[128]>(&s_w[t * 16][wave * 16]),
                0
            );
        }
        lds_sync();

        const float4 xv = *reinterpret_cast<const float4*>(s_x + col4);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int u = p * 8 + wave;
            const uint2 wv = *reinterpret_cast<const uint2*>(&s_w[u][col4]);
            float acc = u_acc[p];
            acc = __builtin_fmaf(f16_bits_to_f32(wv.x & 0xFFFFu), xv.x, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.x >> 16), xv.y, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.y & 0xFFFFu), xv.z, acc);
            acc = __builtin_fmaf(f16_bits_to_f32(wv.y >> 16), xv.w, acc);
            u_acc[p] = acc;
        }
        lds_sync();
    }

#pragma unroll
    for (int p = 0; p < 16; ++p) {
        float tot = u_acc[p];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot += __shfl_xor(tot, off, 32);
        }
        if (lane == 0) {
            s_u[p * 8 + wave] = tot;
        }
    }
    lds_sync();

    if (wave == 0) {
        constexpr float kNorm = 0.088388347648f;
        float v[4] = {
            s_u[col4 + 0],
            s_u[col4 + 1],
            s_u[col4 + 2],
            s_u[col4 + 3]
        };
        wht128_wave32(v);
        const uint2 sv_u = lm_svh
            ? *reinterpret_cast<const uint2*>(lm_svh + n0 + col4)
            : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float sv_f[4] = {
            kNorm * f16_bits_to_f32(sv_u.x & 0xFFFFu),
            kNorm * f16_bits_to_f32(sv_u.x >> 16),
            kNorm * f16_bits_to_f32(sv_u.y & 0xFFFFu),
            kNorm * f16_bits_to_f32(sv_u.y >> 16)
        };
        *reinterpret_cast<float4*>(logits + n0 + col4) = make_float4(
            v[0] * sv_f[0],
            v[1] * sv_f[1],
            v[2] * sv_f[2],
            v[3] * sv_f[3]
        );
    }
}

// Gather FP16 activations into padded `[batch_experts, m_pad, hidden]` for strided-batched hipBLASLt MoE.
// Grid: `(hidden.div_ceil(2048), m_pad, batch_experts)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_gather_x_batched_f16_k(
    const __half* __restrict__ x_chunk_f16,
    const int* __restrict__ rank_count,
    const int* __restrict__ rank_start,
    const int* __restrict__ sorted_toks,
    __half* __restrict__ x_batch,
    int rank_start_idx,
    int batch_experts,
    int m_pad,
    int hidden
) {
    const int b = static_cast<int>(blockIdx.z);
    const int m = static_cast<int>(blockIdx.y);
    const int c8 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 8;
    if (b >= batch_experts || m >= m_pad || c8 + 7 >= hidden) return;

    const int rk = rank_start_idx + b;
    const int cnt = rank_count[rk];
    uint16_t* const dst = reinterpret_cast<uint16_t*>(x_batch)
        + (static_cast<size_t>(b) * m_pad + m) * hidden + c8;
    if (m < cnt) {
        const int tok = sorted_toks[rank_start[rk] + m];
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(x_chunk_f16) + static_cast<size_t>(tok) * hidden + c8
        );
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// SwiGLU over `[batch_experts, m_pad, 2 * inter]` FP16 -> `[batch_experts, m_pad, inter]` FP16.
// Grid: `(inter.div_ceil(1024), m_pad, batch_experts)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_swiglu_batched_f16_k(
    const __half* __restrict__ gu_batch,
    const int* __restrict__ rank_count,
    __half* __restrict__ mid_batch,
    int rank_start_idx,
    int batch_experts,
    int m_pad,
    int inter
) {
    const int b = static_cast<int>(blockIdx.z);
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (b >= batch_experts || m >= m_pad || c4 + 3 >= inter) return;

    const int rk = rank_start_idx + b;
    const int cnt = rank_count[rk];
    uint16_t* const dst = reinterpret_cast<uint16_t*>(mid_batch)
        + (static_cast<size_t>(b) * m_pad + m) * inter + c4;
    if (m < cnt) {
        const uint16_t* const base = reinterpret_cast<const uint16_t*>(gu_batch)
            + (static_cast<size_t>(b) * m_pad + m) * (2 * inter) + c4;
        const uint2 gv = *reinterpret_cast<const uint2*>(base);
        const uint2 uv = *reinterpret_cast<const uint2*>(base + inter);
        const float g0 = f16_bits_to_f32(gv.x & 0xFFFFu);
        const float g1 = f16_bits_to_f32(gv.x >> 16);
        const float g2 = f16_bits_to_f32(gv.y & 0xFFFFu);
        const float g3 = f16_bits_to_f32(gv.y >> 16);
        const float u0 = f16_bits_to_f32(uv.x & 0xFFFFu);
        const float u1 = f16_bits_to_f32(uv.x >> 16);
        const float u2 = f16_bits_to_f32(uv.y & 0xFFFFu);
        const float u3 = f16_bits_to_f32(uv.y >> 16);
        const float y0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float y1 = (g1 / (1.0f + expf(-g1))) * u1;
        const float y2 = (g2 / (1.0f + expf(-g2))) * u2;
        const float y3 = (g3 / (1.0f + expf(-g3))) * u3;
        const __half2 h01 = __halves2half2(__float2half_rn(y0), __float2half_rn(y1));
        const __half2 h23 = __halves2half2(__float2half_rn(y2), __float2half_rn(y3));
        *reinterpret_cast<uint2*>(dst) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23)
        );
    } else {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    }
}

// Weighted scatter `[batch_experts, m_pad, hidden]` FP16 -> `y_moe[sorted_pos, hidden]` FP16.
// Grid: `(hidden.div_ceil(1024), m_pad, batch_experts)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_scatter_down_batched_f16_k(
    const __half* __restrict__ down_batch,
    const int* __restrict__ rank_count,
    const int* __restrict__ rank_start,
    const float* __restrict__ sorted_wts,
    __half* __restrict__ y_moe,
    int rank_start_idx,
    int batch_experts,
    int m_pad,
    int hidden
) {
    const int b = static_cast<int>(blockIdx.z);
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (b >= batch_experts || m >= m_pad || c4 + 3 >= hidden) return;

    const int rk = rank_start_idx + b;
    if (m >= rank_count[rk]) return;

    const int p = rank_start[rk] + m;
    const float w = sorted_wts[p];
    const uint2 dv = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(down_batch)
            + (static_cast<size_t>(b) * m_pad + m) * hidden + c4
    );
    const float d0 = f16_bits_to_f32(dv.x & 0xFFFFu) * w;
    const float d1 = f16_bits_to_f32(dv.x >> 16) * w;
    const float d2 = f16_bits_to_f32(dv.y & 0xFFFFu) * w;
    const float d3 = f16_bits_to_f32(dv.y >> 16) * w;
    const __half2 h01 = __halves2half2(__float2half_rn(d0), __float2half_rn(d1));
    const __half2 h23 = __halves2half2(__float2half_rn(d2), __float2half_rn(d3));
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_moe) + static_cast<size_t>(p) * hidden + c4) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23)
    );
}


// Shared-expert SwiGLU over fused `[B, 2 * inter]` FP16 Gate+Up output -> `[B, inter]` FP16.
// Grid: `(inter.div_ceil(1024), B, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_shared_swiglu_f16_k(
    const __half* __restrict__ gu_f16,
    __half* __restrict__ mid_f16,
    int B,
    int inter
) {
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (m >= B || c4 + 3 >= inter) return;

    const uint16_t* const base = reinterpret_cast<const uint16_t*>(gu_f16)
        + static_cast<size_t>(m) * (2 * inter) + c4;
    const uint2 gv = *reinterpret_cast<const uint2*>(base);
    const uint2 uv = *reinterpret_cast<const uint2*>(base + inter);
    const float g0 = f16_bits_to_f32(gv.x & 0xFFFFu);
    const float g1 = f16_bits_to_f32(gv.x >> 16);
    const float g2 = f16_bits_to_f32(gv.y & 0xFFFFu);
    const float g3 = f16_bits_to_f32(gv.y >> 16);
    const float u0 = f16_bits_to_f32(uv.x & 0xFFFFu);
    const float u1 = f16_bits_to_f32(uv.x >> 16);
    const float u2 = f16_bits_to_f32(uv.y & 0xFFFFu);
    const float u3 = f16_bits_to_f32(uv.y >> 16);
    const __half2 h01 = __halves2half2(
        __float2half_rn((g0 / (1.0f + expf(-g0))) * u0),
        __float2half_rn((g1 / (1.0f + expf(-g1))) * u1)
    );
    const __half2 h23 = __halves2half2(
        __float2half_rn((g2 / (1.0f + expf(-g2))) * u2),
        __float2half_rn((g3 / (1.0f + expf(-g3))) * u3)
    );
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_f16) + static_cast<size_t>(m) * inter + c4) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23)
    );
}

// Shared-expert SwiGLU over separate `[B, inter]` FP16 gate and up buffers -> `[B, inter]` FP16.
// Grid: `(inter.div_ceil(1024), B, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_shared_swiglu_2buf_f16_k(
    const __half* __restrict__ gate_f16,
    const __half* __restrict__ up_f16,
    __half* __restrict__ mid_f16,
    int B,
    int inter
) {
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (m >= B || c4 + 3 >= inter) return;

    const size_t off = static_cast<size_t>(m) * inter + c4;
    const uint2 gv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(gate_f16) + off);
    const uint2 uv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(up_f16) + off);
    const float g0 = f16_bits_to_f32(gv.x & 0xFFFFu);
    const float g1 = f16_bits_to_f32(gv.x >> 16);
    const float g2 = f16_bits_to_f32(gv.y & 0xFFFFu);
    const float g3 = f16_bits_to_f32(gv.y >> 16);
    const float u0 = f16_bits_to_f32(uv.x & 0xFFFFu);
    const float u1 = f16_bits_to_f32(uv.x >> 16);
    const float u2 = f16_bits_to_f32(uv.y & 0xFFFFu);
    const float u3 = f16_bits_to_f32(uv.y >> 16);
    const __half2 h01 = __halves2half2(
        __float2half_rn((g0 / (1.0f + expf(-g0))) * u0),
        __float2half_rn((g1 / (1.0f + expf(-g1))) * u1)
    );
    const __half2 h23 = __halves2half2(
        __float2half_rn((g2 / (1.0f + expf(-g2))) * u2),
        __float2half_rn((g3 / (1.0f + expf(-g3))) * u3)
    );
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_f16) + off) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23)
    );
}

// Shared-expert scalar router weight multiply `[B, hidden]` FP16 -> `[B, hidden]` FP16.
// Grid: `(hidden.div_ceil(1024), B, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_shared_scale_f16_k(
    const __half* __restrict__ y_in,
    const float* __restrict__ sh_wt,
    __half* __restrict__ y_out,
    int B,
    int hidden
) {
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (m >= B || c4 + 3 >= hidden) return;

    const float w = sh_wt[m];
    const size_t off = static_cast<size_t>(m) * hidden + c4;
    const uint2 yv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_in) + off);
    const __half2 h01 = __halves2half2(
        __float2half_rn(f16_bits_to_f32(yv.x & 0xFFFFu) * w),
        __float2half_rn(f16_bits_to_f32(yv.x >> 16) * w)
    );
    const __half2 h23 = __halves2half2(
        __float2half_rn(f16_bits_to_f32(yv.y & 0xFFFFu) * w),
        __float2half_rn(f16_bits_to_f32(yv.y >> 16) * w)
    );
    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_out) + off) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h01),
        *reinterpret_cast<const uint32_t*>(&h23)
    );
}

// 3-blocks/CU Double-Buffered EXL3 K4/Mul1 M_TILE=96 N_TILE=128 K_TILE=16 MoE Gate -> FP16 moe_gate_f16 (21,504 B LDS).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 3)
void exl3_wmma_moe_gate_96_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_row,    // [total_routed, hidden]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,          // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][24]; // 12,288 B
            alignas(16) uint16_t a[2][96][24];  //  9,216 B -> 21,504 B total (3 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int a_r = tid >> 1;
    const int a_c8 = (tid & 1) << 3;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g_row);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = g_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };
    auto load_a_pair = [&](uint32_t a_idx) -> uint4 {
        if (tid < 192 && a_r < wt.count && (static_cast<int>(a_idx) * 16 + a_c8) < hidden) {
            return *reinterpret_cast<const uint4*>(
                xh_u16 + static_cast<size_t>(wt.start + a_r) * hidden + static_cast<size_t>(a_idx) * 16u + a_c8
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    if (a_tiles > 0u) {
        uint32_t w0 = 0u, w1 = 0u;
        load_w_pair(0u, w0, w1);
        const uint4 av = load_a_pair(0u);
        decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, &s.gemm.b[0][wave * 16], 0);
        if (tid < 192) {
            *reinterpret_cast<uint4*>(&s.gemm.a[0][a_r][a_c8]) = av;
        }
        lds_sync();
    }

    f32x8 acc[3][2] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; ++a) {
        const int buf = static_cast<int>(a & 1u);
        const int nxt = buf ^ 1;
        const bool has_nxt = (a + 1u) < a_tiles;

        uint32_t nw0 = 0u, nw1 = 0u;
        uint4 na = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
            load_w_pair(a + 1u, nw0, nw1);
            na = load_a_pair(a + 1u);
        }

        const f16x16 bf0 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + r16][0]);
        const f16x16 bf1 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + 16 + r16][0]);
#pragma unroll
        for (int rt = 0; rt < 3; ++rt) {
            const f16x16 af = load_f16x16_lds(&s.gemm.a[buf][rt * 32 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
            acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
            acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
        }

        if (has_nxt) {
            decode_exl3_k4_mul1_regs_to_lds<24>(nw0, nw1, lane, &s.gemm.b[nxt][wave * 16], 0);
            if (tid < 192) {
                *reinterpret_cast<uint4*>(&s.gemm.a[nxt][a_r][a_c8]) = na;
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        const int row0 = rt * 32;
        if (row0 < wt.count) {
            lds_sync();
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.ep[w_m * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + r16] = acc[rt][ct][e];
                }
            }
            lds_sync();
#pragma nounroll
            for (int pass = 0; pass < 4; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float v[4] = {gp.x, gp.y, gp.z, gp.w};
                    wht128_wave32(v);
                    const __half2 h01 = __halves2half2(
                        __float2half_rn(v[0] * kNorm * gs[0]),
                        __float2half_rn(v[1] * kNorm * gs[1])
                    );
                    const __half2 h23 = __halves2half2(
                        __float2half_rn(v[2] * kNorm * gs[2]),
                        __float2half_rn(v[3] * kNorm * gs[3])
                    );
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                    ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
        }
    }
}

// 3-blocks/CU Double-Buffered EXL3 K4/Mul1 M_TILE=96 N_TILE=128 K_TILE=16 MoE Up+SwiGLU+WHT128 -> mid_xh_sorted.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 3)
void exl3_wmma_moe_up_swiglu_96_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_row,    // [total_routed, hidden]
    const __half* __restrict__ moe_gate_f16,    // [total_routed, inter]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,         // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][24]; // 12,288 B
            alignas(16) uint16_t a[2][96][24];  //  9,216 B -> 21,504 B total (3 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int a_r = tid >> 1;
    const int a_c8 = (tid & 1) << 3;

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u_row);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = u_tr + static_cast<size_t>(t_idx) * 32u;
        o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
        o1 = prefill_load_nt_u32(tile + lane);
    };
    auto load_a_pair = [&](uint32_t a_idx) -> uint4 {
        if (tid < 192 && a_r < wt.count && (static_cast<int>(a_idx) * 16 + a_c8) < hidden) {
            return *reinterpret_cast<const uint4*>(
                xh_u16 + static_cast<size_t>(wt.start + a_r) * hidden + static_cast<size_t>(a_idx) * 16u + a_c8
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    if (a_tiles > 0u) {
        uint32_t w0 = 0u, w1 = 0u;
        load_w_pair(0u, w0, w1);
        const uint4 av = load_a_pair(0u);
        decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, &s.gemm.b[0][wave * 16], 0);
        if (tid < 192) {
            *reinterpret_cast<uint4*>(&s.gemm.a[0][a_r][a_c8]) = av;
        }
        lds_sync();
    }

    f32x8 acc[3][2] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; ++a) {
        const int buf = static_cast<int>(a & 1u);
        const int nxt = buf ^ 1;
        const bool has_nxt = (a + 1u) < a_tiles;

        uint32_t nw0 = 0u, nw1 = 0u;
        uint4 na = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
            load_w_pair(a + 1u, nw0, nw1);
            na = load_a_pair(a + 1u);
        }

        const f16x16 bf0 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + r16][0]);
        const f16x16 bf1 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + 16 + r16][0]);
#pragma unroll
        for (int rt = 0; rt < 3; ++rt) {
            const f16x16 af = load_f16x16_lds(&s.gemm.a[buf][rt * 32 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
            acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
            acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
        }

        if (has_nxt) {
            decode_exl3_k4_mul1_regs_to_lds<24>(nw0, nw1, lane, &s.gemm.b[nxt][wave * 16], 0);
            if (tid < 192) {
                *reinterpret_cast<uint4*>(&s.gemm.a[nxt][a_r][a_c8]) = na;
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        const int row0 = rt * 32;
        if (row0 < wt.count) {
            lds_sync();
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.ep[w_m * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + r16] = acc[rt][ct][e];
                }
            }
            lds_sync();
#pragma nounroll
            for (int pass = 0; pass < 4; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const size_t gate_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                    const uint2 gp = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off
                    );
                    const float gvals[4] = {
                        f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                        f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                    };
                    const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float uv[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(uv);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gv = gvals[i];
                        const float uval = uv[i] * kNorm * us[i];
                        const float act = (gv / (1.0f + expf(-gv))) * uval;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                    const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + gate_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
    }
}

// 3-blocks/CU Double-Buffered EXL3 K4/Mul1 M_TILE=96 N_TILE=128 K_TILE=16 MoE Down -> FP16 y_moe_f16.
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 3)
void exl3_wmma_moe_down_96_k4_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_sorted,   // [total_routed, inter]
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,             // [total_routed, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][24]; // 12,288 B
            alignas(16) uint16_t a[2][96][24];  //  9,216 B -> 21,504 B total (3 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int a_r = tid >> 1;
    const int a_c8 = (tid & 1) << 3;

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_sorted);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = d_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    auto load_a_pair = [&](uint32_t a_idx) -> uint4 {
        if (tid < 192 && a_r < wt.count && (static_cast<int>(a_idx) * 16 + a_c8) < inter) {
            return *reinterpret_cast<const uint4*>(
                mid_u16 + static_cast<size_t>(wt.start + a_r) * inter + static_cast<size_t>(a_idx) * 16u + a_c8
            );
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    if (a_tiles > 0u) {
        uint32_t w0 = 0u, w1 = 0u;
        load_w_pair(0u, w0, w1);
        const uint4 av = load_a_pair(0u);
        decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, &s.gemm.b[0][wave * 16], 0);
        if (tid < 192) {
            *reinterpret_cast<uint4*>(&s.gemm.a[0][a_r][a_c8]) = av;
        }
        lds_sync();
    }

    f32x8 acc[3][2] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; ++a) {
        const int buf = static_cast<int>(a & 1u);
        const int nxt = buf ^ 1;
        const bool has_nxt = (a + 1u) < a_tiles;

        uint32_t nw0 = 0u, nw1 = 0u;
        uint4 na = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
            load_w_pair(a + 1u, nw0, nw1);
            na = load_a_pair(a + 1u);
        }

        {
            const f16x16 bf0 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + r16][0]);
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (rt * 32 + w_m * 16 < wt.count) {
                    const f16x16 af = load_f16x16_lds(&s.gemm.a[buf][rt * 32 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
                    acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
#endif
                }
            }
        }
        {
            const f16x16 bf1 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + 16 + r16][0]);
#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                if (rt * 32 + w_m * 16 < wt.count) {
                    const f16x16 af = load_f16x16_lds(&s.gemm.a[buf][rt * 32 + w_m * 16 + r16][0]);
#if defined(__AMDGCN__)
                    acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
                }
            }
        }

        if (has_nxt) {
            decode_exl3_k4_mul1_regs_to_lds<24>(nw0, nw1, lane, &s.gemm.b[nxt][wave * 16], 0);
            if (tid < 192) {
                *reinterpret_cast<uint4*>(&s.gemm.a[nxt][a_r][a_c8]) = na;
            }
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        const int row0 = rt * 32;
        if (row0 < wt.count) {
            lds_sync();
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.ep[w_m * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + r16] = acc[rt][ct][e];
                }
            }
            lds_sync();
#pragma nounroll
            for (int pass = 0; pass < 4; ++pass) {
                const int r = pass * 8 + wave;
                if (row0 + r < wt.count) {
                    const int pos_sorted = wt.start + row0 + r;
                    const float w_tok = sorted_wts[pos_sorted];
                    const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    const __half2 h01 = __halves2half2(
                        __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                        __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                    );
                    const __half2 h23 = __halves2half2(
                        __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                        __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                    );
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off
                    ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
        }
    }
}

// 2-blocks/CU Double-Buffered EXL3 K4/Mul1 M_TILE=96 N_TILE=128 Fused MoE Gate+Up+SwiGLU+WHT128 -> mid_xh_sorted (32,768 B LDS).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_fused_gu_96x128_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_f16,             // [M, hidden]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,           // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16,
    size_t d_suh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t x[96][128];    // 24,576 B (XOR-swizzled: (sub ^ (r & 7)) * 16)
            alignas(16) uint16_t b[2][128][16]; //  8,192 B -> 32,768 B exact (2 blocks/CU)
        } gemm;
        struct {
            float g[16][132];                   //  8,448 B
            float u[16][132];                   //  8,448 B -> 16,896 B
        } ep;
    } s;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_suh = exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_suh = exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * d_suh_stride_u16;

    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);
    constexpr float kNorm = 0.088388347648f;

    auto load_w_pair = [&](const uint32_t* tr, uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };

    f32x8 acc_g[3][2] = {};
    f32x8 acc_u[3][2] = {};

    auto run_proj = [&](int k128, const uint32_t* tr, const uint16_t* suh, f32x8 (&acc)[3][2]) {
        lds_sync();
        const uint2 su_u = suh ? *reinterpret_cast<const uint2*>(suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float su_f[4] = {
            f16_bits_to_f32(su_u.x & 0xFFFFu), f16_bits_to_f32(su_u.x >> 16),
            f16_bits_to_f32(su_u.y & 0xFFFFu), f16_bits_to_f32(su_u.y >> 16)
        };
#pragma nounroll
        for (int p = 0; p < 12; ++p) {
            if (p * 8 >= ((wt.count + 15) & ~15)) break;
            const int r = p * 8 + wave;
            uint2 pk = make_uint2(0u, 0u);
            if (r < wt.count) {
                const int tok = sorted_toks[wt.start + r];
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + lane * 4);
                float v[4] = {
                    f16_bits_to_f32(xv.x & 0xFFFFu) * su_f[0],
                    f16_bits_to_f32(xv.x >> 16) * su_f[1],
                    f16_bits_to_f32(xv.y & 0xFFFFu) * su_f[2],
                    f16_bits_to_f32(xv.y >> 16) * su_f[3]
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            const int swiz_sub = (lane >> 2) ^ (r & 7);
            *reinterpret_cast<uint2*>(&s.gemm.x[r][swiz_sub * 16 + (lane & 3) * 4]) = pk;
        }
        const uint32_t a0 = static_cast<uint32_t>(k128 >> 4);
        if (fast_k4) {
            uint32_t w0 = 0u, w1 = 0u;
            load_w_pair(tr, a0, w0, w1);
            decode_exl3_k4_mul1_regs_to_lds<16>(w0, w1, lane, &s.gemm.b[0][wave * 16], 0);
        } else {
            const uint32_t t0 = prefill_map_tile(
                a0, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
            );
            decode_exl3_tile_to_lds<16>(tr, t0, exp_k2, cb_id, lane, &s.gemm.b[0][wave * 16], 0);
        }
        lds_sync();

#pragma nounroll
        for (int sub = 0; sub < 8; ++sub) {
            const int buf = sub & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (sub + 1) < 8;
            uint32_t nw0 = 0u, nw1 = 0u;
            if (has_nxt && fast_k4) {
                load_w_pair(tr, a0 + static_cast<uint32_t>(sub + 1), nw0, nw1);
            }
            {
                const f16x16 bf0 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + r16][0]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (rt * 32 + w_m * 16 < wt.count) {
                        const int row = rt * 32 + w_m * 16 + r16;
                        const f16x16 af = load_f16x16_lds(&s.gemm.x[row][(sub ^ (row & 7)) * 16]);
#if defined(__AMDGCN__)
                        acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
#endif
                    }
                }
            }
            {
                const f16x16 bf1 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + 16 + r16][0]);
#pragma unroll
                for (int rt = 0; rt < 3; ++rt) {
                    if (rt * 32 + w_m * 16 < wt.count) {
                        const int row = rt * 32 + w_m * 16 + r16;
                        const f16x16 af = load_f16x16_lds(&s.gemm.x[row][(sub ^ (row & 7)) * 16]);
#if defined(__AMDGCN__)
                        acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
                    }
                }
            }
            if (has_nxt) {
                if (fast_k4) {
                    decode_exl3_k4_mul1_regs_to_lds<16>(nw0, nw1, lane, &s.gemm.b[nxt][wave * 16], 0);
                } else {
                    const uint32_t tn = prefill_map_tile(
                        a0 + static_cast<uint32_t>(sub + 1), static_cast<uint32_t>(n_blk0 + wave),
                        a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                    );
                    decode_exl3_tile_to_lds<16>(tr, tn, exp_k2, cb_id, lane, &s.gemm.b[nxt][wave * 16], 0);
                }
                lds_sync();
            }
        }
    };

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        run_proj(k128, g_tr, g_suh, acc_g);
        run_proj(k128, u_tr, u_suh, acc_u);
    }

    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
#pragma unroll
        for (int wm_pass = 0; wm_pass < 2; ++wm_pass) {
            const int row0 = rt * 32 + wm_pass * 16;
            if (row0 < wt.count) {
                lds_sync();
                if (w_m == wm_pass) {
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int erow = 2 * e + half_lane;
                            const int ecol = w_n * 32 + ct * 16 + r16;
                            s.ep.g[erow][ecol] = acc_g[rt][ct][e];
                            s.ep.u[erow][ecol] = acc_u[rt][ct][e];
                        }
                    }
                }
                lds_sync();
#pragma nounroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep.g[r][lane * 4]);
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep.u[r][lane * 4]);
                        float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(gv);
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gval = gv[i] * kNorm * gs[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gval / (1.0f + expf(-gval))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        *reinterpret_cast<uint2*>(
                            reinterpret_cast<uint16_t*>(mid_xh_sorted) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                        ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    }
                }
            }
        }
    }
}

// 1-block/CU (512t, 65,536 B LDS) WHT-on-W in LDS M_TILE=128 N_TILE=128 K_TILE=128 Fused MoE Gate+Up+SwiGLU+WHT128 -> mid_xh_sorted.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_fused_gu_128x128_whtw_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_f16,             // [M, hidden]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,           // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16,
    size_t d_suh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[128][128];   // 32,768 B (XOR-swizzled: ((sub) ^ (row & 7)) * 16)
            alignas(16) uint16_t b[128][128];   // 32,768 B -> 65,536 B exact
        } gemm;
        struct {
            alignas(16) float g[32][132];       // 16,896 B
            alignas(16) float u[32][132];       // 16,896 B -> 33,792 B
        } ep;
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;  // 0..15
    const int lane = tid & 31;  // 0..31
    const int w_m = wave >> 2;  // 0..3
    const int w_n = wave & 3;   // 0..3
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_suh = exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_suh = exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * d_suh_stride_u16;

    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    const bool fast_k4 = (exp_k2 == 8 && cb_id == 0);
    constexpr float kNorm = 0.088388347648f;

    auto load_w_pair = [&](const uint32_t* tr, uint32_t a_idx, uint32_t n_blk, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, n_blk, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };

    const int a_r_base = tid >> 4;
    const int a_c8 = (tid & 15) << 3;
    const int a_sub = a_c8 >> 4;
    const int a_c_lo = a_c8 & 8;
    const int n_sub = wave & 7;
    const int k_half = wave >> 3;

    f32x8 acc_g[2][2] = {};
    f32x8 acc_u[2][2] = {};

    auto run_whtw_proj = [&](int k128, const uint32_t* tr, const uint16_t* suh, f32x8 (&acc)[2][2], bool sync_in) {
        if (sync_in) lds_sync();
        const uint32_t a0 = static_cast<uint32_t>(k128 >> 4) + static_cast<uint32_t>(k_half * 4);
        const int b_col_off = k_half * 64;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (fast_k4) {
                uint32_t w0 = 0u, w1 = 0u;
                load_w_pair(tr, a0 + static_cast<uint32_t>(t), static_cast<uint32_t>(n_blk0 + n_sub), w0, w1);
                decode_exl3_k4_mul1_regs_to_lds<128>(w0, w1, lane, &s.gemm.b[n_sub * 16], b_col_off + t * 16);
            } else {
                const uint32_t ti = prefill_map_tile(
                    a0 + static_cast<uint32_t>(t), static_cast<uint32_t>(n_blk0 + n_sub),
                    a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
                );
                decode_exl3_tile_to_lds<128>(tr, ti, exp_k2, cb_id, lane, &s.gemm.b[n_sub * 16], b_col_off + t * 16);
            }
        }
        lds_sync();

        const uint2 su_u = suh ? *reinterpret_cast<const uint2*>(suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float su_f[4] = {
            kNorm * f16_bits_to_f32(su_u.x & 0xFFFFu),
            kNorm * f16_bits_to_f32(su_u.x >> 16),
            kNorm * f16_bits_to_f32(su_u.y & 0xFFFFu),
            kNorm * f16_bits_to_f32(su_u.y >> 16)
        };
#pragma nounroll
        for (int p = 0; p < 8; ++p) {
            const int r = p * 16 + wave;
            const uint2 wv = *reinterpret_cast<const uint2*>(&s.gemm.b[r][lane * 4]);
            float v[4] = {
                f16_bits_to_f32(wv.x & 0xFFFFu), f16_bits_to_f32(wv.x >> 16),
                f16_bits_to_f32(wv.y & 0xFFFFu), f16_bits_to_f32(wv.y >> 16)
            };
            wht128_wave32(v);
            const __half2 h01 = __halves2half2(__float2half_rn(v[0] * su_f[0]), __float2half_rn(v[1] * su_f[1]));
            const __half2 h23 = __halves2half2(__float2half_rn(v[2] * su_f[2]), __float2half_rn(v[3] * su_f[3]));
            const int sw_col = (((lane >> 2) ^ (r & 7)) * 16) + (lane & 3) * 4;
            *reinterpret_cast<uint2*>(&s.gemm.b[r][sw_col]) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)
            );
        }
        lds_sync();

#pragma nounroll
        for (int sub = 0; sub < 8; ++sub) {
            const int bn0 = w_n * 32 + r16;
            const int bn1 = w_n * 32 + 16 + r16;
            const f16x16 bf0 = load_f16x16_lds(&s.gemm.b[bn0][(sub ^ (bn0 & 7)) * 16]);
            const f16x16 bf1 = load_f16x16_lds(&s.gemm.b[bn1][(sub ^ (bn1 & 7)) * 16]);
#pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                if (rt * 64 + w_m * 16 < wt.count) {
                    const int row = rt * 64 + w_m * 16 + r16;
                    const f16x16 af = load_f16x16_lds(&s.gemm.a[row][(sub ^ (row & 7)) * 16]);
#if defined(__AMDGCN__)
                    acc[rt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rt][0]);
                    acc[rt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rt][1]);
#endif
                }
            }
        }
    };

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        if (k128 > 0) lds_sync();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            if (p * 32 >= wt.count) break;
            const int row = p * 32 + a_r_base;
            uint4 av = make_uint4(0u, 0u, 0u, 0u);
            if (row < wt.count) {
                const int tok = sorted_toks[wt.start + row];
                av = *reinterpret_cast<const uint4*>(
                    x_u16 + static_cast<size_t>(tok) * hidden + k128 + a_c8
                );
            }
            *reinterpret_cast<uint4*>(&s.gemm.a[row][((a_sub ^ (row & 7)) * 16) + a_c_lo]) = av;
        }
        run_whtw_proj(k128, g_tr, g_suh, acc_g, false);
        run_whtw_proj(k128, u_tr, u_suh, acc_u, true);
    }

    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int erow = ep_r0 + 2 * e + half_lane;
                            const int ecol = w_n * 32 + ct * 16 + r16;
                            s.ep.g[erow][ecol] = acc_g[rt][ct][e];
                            s.ep.u[erow][ecol] = acc_u[rt][ct][e];
                        }
                    }
                }
                lds_sync();
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 16 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep.g[r][lane * 4]);
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep.u[r][lane * 4]);
                        float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(gv);
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gval = gv[i] * kNorm * gs[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gval / (1.0f + expf(-gval))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        *reinterpret_cast<uint2*>(
                            reinterpret_cast<uint16_t*>(mid_xh_sorted) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                        ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    }
                }
            }
        }
    }
}

// 1-block/CU (512t, 65,536 B LDS) Double-Buffered K_TILE=64 M_TILE=128 N_TILE=128 EXL3 K4/Mul1 MoE Down -> FP16 y_moe_f16.
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_down_128x128x64_k4_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_sorted,   // [total_routed, inter]
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,             // [total_routed, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[2][128][64]; // 32,768 B (XOR-swizzled: ((sub ^ (r & 3)) * 16))
            alignas(16) uint16_t b[2][128][64]; // 32,768 B -> 65,536 B exact
        } gemm;
        alignas(16) float ep[32][132];          // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_sorted);

    const int n_sub = wave & 7;
    const int k_sub0 = (wave >> 3) * 2;
    const int a_r_base = tid >> 3;       // 0..63
    const int a_c8 = (tid & 7) << 3;     // 0, 8, ..., 56
    const int a_sub = a_c8 >> 4;         // 0..3
    const int a_c_lo = a_c8 & 8;

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + n_sub), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = d_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    auto load_a_pair = [&](uint32_t a_base, int row) -> uint4 {
        const size_t k_off = static_cast<size_t>(a_base) * 16u + a_c8;
        if (row < wt.count && k_off < static_cast<size_t>(inter)) {
            return *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + row) * inter + k_off);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    if (a_tiles > 0u) {
        uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
        if (static_cast<uint32_t>(k_sub0) < a_tiles) load_w_pair(static_cast<uint32_t>(k_sub0), w0_0, w1_0);
        if (static_cast<uint32_t>(k_sub0 + 1) < a_tiles) load_w_pair(static_cast<uint32_t>(k_sub0 + 1), w0_1, w1_1);
        const uint4 av0 = load_a_pair(0u, a_r_base);
        const uint4 av1 = load_a_pair(0u, 64 + a_r_base);
        if (static_cast<uint32_t>(k_sub0) < a_tiles) {
            decode_exl3_k4_mul1_regs_to_lds_swiz64(w0_0, w1_0, lane, &s.gemm.b[0][n_sub * 16], k_sub0);
        }
        if (static_cast<uint32_t>(k_sub0 + 1) < a_tiles) {
            decode_exl3_k4_mul1_regs_to_lds_swiz64(w0_1, w1_1, lane, &s.gemm.b[0][n_sub * 16], k_sub0 + 1);
        }
        *reinterpret_cast<uint4*>(&s.gemm.a[0][a_r_base][((a_sub ^ (a_r_base & 3)) * 16) + a_c_lo]) = av0;
        *reinterpret_cast<uint4*>(&s.gemm.a[0][64 + a_r_base][((a_sub ^ ((64 + a_r_base) & 3)) * 16) + a_c_lo]) = av1;
        lds_sync();
    }

    f32x8 acc[2][2] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 4u) {
        const int buf = static_cast<int>((a >> 2) & 1u);
        const int nxt = buf ^ 1;
        const bool has_nxt = (a + 4u) < a_tiles;
        const int n_sub_k = ((a_tiles - a) < 4u) ? static_cast<int>(a_tiles - a) : 4;

        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        uint4 na0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 na1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
            if (a + 4u + static_cast<uint32_t>(k_sub0) < a_tiles) {
                load_w_pair(a + 4u + static_cast<uint32_t>(k_sub0), nw0_0, nw1_0);
            }
            if (a + 4u + static_cast<uint32_t>(k_sub0 + 1) < a_tiles) {
                load_w_pair(a + 4u + static_cast<uint32_t>(k_sub0 + 1), nw0_1, nw1_1);
            }
            na0 = load_a_pair(a + 4u, a_r_base);
            na1 = load_a_pair(a + 4u, 64 + a_r_base);
        }

#pragma nounroll
        for (int sub = 0; sub < 4; ++sub) {
            if (sub < n_sub_k) {
                const int col_swiz = (sub ^ (r16 & 3)) * 16;
                const f16x16 bf0 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 +  0 + r16][col_swiz]);
                const f16x16 bf1 = load_f16x16_lds(&s.gemm.b[buf][w_n * 32 + 16 + r16][col_swiz]);
                const f16x16 af0 = (w_m * 16 < wt.count)
                    ? load_f16x16_lds(&s.gemm.a[buf][w_m * 16 + r16][col_swiz])
                    : f16x16{};
                const f16x16 af1 = (64 + w_m * 16 < wt.count)
                    ? load_f16x16_lds(&s.gemm.a[buf][64 + w_m * 16 + r16][col_swiz])
                    : f16x16{};
#if defined(__AMDGCN__)
                if (w_m * 16 < wt.count) {
                    acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                    acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                }
                if (64 + w_m * 16 < wt.count) {
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
                }
#endif
            }
        }

        if (has_nxt) {
            if (a + 4u + static_cast<uint32_t>(k_sub0) < a_tiles) {
                decode_exl3_k4_mul1_regs_to_lds_swiz64(nw0_0, nw1_0, lane, &s.gemm.b[nxt][n_sub * 16], k_sub0);
            }
            if (a + 4u + static_cast<uint32_t>(k_sub0 + 1) < a_tiles) {
                decode_exl3_k4_mul1_regs_to_lds_swiz64(nw0_1, nw1_1, lane, &s.gemm.b[nxt][n_sub * 16], k_sub0 + 1);
            }
            *reinterpret_cast<uint4*>(&s.gemm.a[nxt][a_r_base][((a_sub ^ (a_r_base & 3)) * 16) + a_c_lo]) = na0;
            *reinterpret_cast<uint4*>(&s.gemm.a[nxt][64 + a_r_base][((a_sub ^ ((64 + a_r_base) & 3)) * 16) + a_c_lo]) = na1;
            lds_sync();
        }
    }

    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
#pragma unroll
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 32 + ct * 16 + r16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 16 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                            __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                            __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                        );
                        store_nt_u32x2_pf(
                            reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off,
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23))
                        );
                    }
                }
            }
        }
    }
}

// Token-outer coalesced MoE WHT128(x_f16 * exp_suh) -> moe_xh_g, moe_xh_u[total_routed, hidden] (reads x ONCE per token).
// Grid: `(hidden / 128, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_row_tok_f16_k(
    const __half* __restrict__ x_chunk_f16,    // [B, hidden]
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ expert_ids,        // [B, top_k]
    const int* __restrict__ inv_map,           // [B, top_k] -> sorted_pos p
    __half* __restrict__ moe_xh_g,             // [total_routed, hidden]
    __half* __restrict__ moe_xh_u,             // [total_routed, hidden]
    int B,
    int hidden,
    int top_k,
    size_t suh_stride_u16
) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tok = static_cast<int>(blockIdx.y) * 8 + wave;
    const int c_off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (tok >= B || c_off >= hidden) return;

    const uint2 xv = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(x_chunk_f16) + static_cast<size_t>(tok) * hidden + c_off
    );
    const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);
    constexpr float kNorm = 0.088388347648f;

#pragma nounroll
    for (int k = 0; k < top_k; ++k) {
        const size_t slot_idx = static_cast<size_t>(tok) * top_k + k;
        const int p = inv_map[slot_idx];
        if (p < 0) continue;
        const int ex = expert_ids[slot_idx];
        const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
        const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
        const __half2 gp01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&gsv.x));
        const __half2 gp23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&gsv.y));
        const __half2 up01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&usv.x));
        const __half2 up23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&usv.y));
        float gv[4] = {
            __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
            __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
        };
        float uv[4] = {
            __half2float(__low2half(up01)), __half2float(__high2half(up01)),
            __half2float(__low2half(up23)), __half2float(__high2half(up23))
        };
        wht128_wave32(gv);
        wht128_wave32(uv);
        const __half2 go01 = __halves2half2(__float2half_rn(gv[0] * kNorm), __float2half_rn(gv[1] * kNorm));
        const __half2 go23 = __halves2half2(__float2half_rn(gv[2] * kNorm), __float2half_rn(gv[3] * kNorm));
        const __half2 uo01 = __halves2half2(__float2half_rn(uv[0] * kNorm), __float2half_rn(uv[1] * kNorm));
        const __half2 uo23 = __halves2half2(__float2half_rn(uv[2] * kNorm), __float2half_rn(uv[3] * kNorm));
        const size_t dst_off = static_cast<size_t>(p) * hidden + c_off;
        store_nt_u32x2_pf(
            reinterpret_cast<uint16_t*>(moe_xh_g) + dst_off,
            make_uint2(*reinterpret_cast<const uint32_t*>(&go01), *reinterpret_cast<const uint32_t*>(&go23))
        );
        store_nt_u32x2_pf(
            reinterpret_cast<uint16_t*>(moe_xh_u) + dst_off,
            make_uint2(*reinterpret_cast<const uint32_t*>(&uo01), *reinterpret_cast<const uint32_t*>(&uo23))
        );
    }
}

// Slice-local MoE WHT128(x_f16 * exp_suh) for MALL-resident gate/up/down pipeline.
// Grid: `(hidden / 128, tile_batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_slice_f16_k(
    const __half* __restrict__ x_chunk_f16,    // [B, hidden]
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,       // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_xh_g,             // slice-local [<= tile_batch*192, hidden]
    __half* __restrict__ moe_xh_u,             // slice-local [<= tile_batch*192, hidden]
    int hidden,
    size_t suh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c_off = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (c_off >= hidden) return;

    const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16 + c_off);
    const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16 + c_off);
    const __half2 g01 = *reinterpret_cast<const __half2*>(&gsv.x);
    const __half2 g23 = *reinterpret_cast<const __half2*>(&gsv.y);
    const __half2 u01 = *reinterpret_cast<const __half2*>(&usv.x);
    const __half2 u23 = *reinterpret_cast<const __half2*>(&usv.y);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_chunk_f16);
    uint16_t* g_dst_u16 = reinterpret_cast<uint16_t*>(moe_xh_g);
    uint16_t* u_dst_u16 = reinterpret_cast<uint16_t*>(moe_xh_u);
    constexpr float kNorm = 0.088388347648f;

    for (int r = wave; r < wt.count; r += 8) {
        const int tok = sorted_toks[wt.start + r];
        const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + c_off);
        const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);
        const __half2 gp01 = __hmul2(xh01, g01);
        const __half2 gp23 = __hmul2(xh23, g23);
        const __half2 up01 = __hmul2(xh01, u01);
        const __half2 up23 = __hmul2(xh23, u23);
        float gv[4] = {
            __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
            __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
        };
        float uv[4] = {
            __half2float(__low2half(up01)), __half2float(__high2half(up01)),
            __half2float(__low2half(up23)), __half2float(__high2half(up23))
        };
        wht128_wave32(gv);
        wht128_wave32(uv);
        const __half2 go01 = __halves2half2(__float2half_rn(gv[0] * kNorm), __float2half_rn(gv[1] * kNorm));
        const __half2 go23 = __halves2half2(__float2half_rn(gv[2] * kNorm), __float2half_rn(gv[3] * kNorm));
        const __half2 uo01 = __halves2half2(__float2half_rn(uv[0] * kNorm), __float2half_rn(uv[1] * kNorm));
        const __half2 uo23 = __halves2half2(__float2half_rn(uv[2] * kNorm), __float2half_rn(uv[3] * kNorm));
        const size_t dst_off = static_cast<size_t>(io_start + r) * hidden + c_off;
        const uint2 g_out = make_uint2(*reinterpret_cast<const uint32_t*>(&go01), *reinterpret_cast<const uint32_t*>(&go23));
        const uint2 u_out = make_uint2(*reinterpret_cast<const uint32_t*>(&uo01), *reinterpret_cast<const uint32_t*>(&uo23));
        if (local_io) {
            *reinterpret_cast<uint2*>(g_dst_u16 + dst_off) = g_out;
            *reinterpret_cast<uint2*>(u_dst_u16 + dst_off) = u_out;
        } else {
            store_nt_u32x2_pf(g_dst_u16 + dst_off, g_out);
            store_nt_u32x2_pf(u_dst_u16 + dst_off, u_out);
        }
    }
}

// Specialized K4/Mul1 M_TILE=192 K_TILE=32 Double-Buffered Grouped MoE Gate -> FP16 moe_gate_f16 (32,768 B LDS, 2 blocks/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_192_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_row,    // [total_routed, hidden]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,          // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][32]; // 16,384 B (swiz32 K=32 double-buffered, 0 conflicts)
            alignas(16) uint16_t a[192][32];    // 12,288 B -> Total = 28,672 B (2 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g_row);

    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = g_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(g_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    const int a_sh2 = (((128 + a_r) >> 1) & 3) << 3;

    f32x8 acc[3][4] = {};
    auto run_k_loop = [&](auto num_rt_tag) {
        constexpr int NumRT = decltype(num_rt_tag)::value;
        auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
            const bool k_ok = (k_off + a_c8 < static_cast<size_t>(hidden));
            a0 = ((NumRT >= 2 || a_r < wt.count) && k_ok)
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + a_r) * hidden + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NumRT >= 2) {
                a1 = ((NumRT == 3 || 64 + a_r < wt.count) && k_ok)
                    ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 64 + a_r) * hidden + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (NumRT == 3) {
                a2 = (128 + a_r < wt.count && k_ok)
                    ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 128 + a_r) * hidden + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
            *reinterpret_cast<uint4*>(&s.gemm.a[a_r][a_c8 ^ a_sh0]) = a0;
            if constexpr (NumRT >= 2) {
                *reinterpret_cast<uint4*>(&s.gemm.a[64 + a_r][a_c8 ^ a_sh1]) = a1;
            }
            if constexpr (NumRT == 3) {
                *reinterpret_cast<uint4*>(&s.gemm.a[128 + a_r][a_c8 ^ a_sh2]) = a2;
            }
        };
        auto wmma_k_half = [&](int buf_idx, int k_sub) {
            const f16x16 af0 = load_swiz32_lds(s.gemm.a, 0 + w_m * 16 + r16, k_sub);
            f16x16 af1{}, af2{};
            if constexpr (NumRT >= 2) af1 = load_swiz32_lds(s.gemm.a, 64 + w_m * 16 + r16, k_sub);
            if constexpr (NumRT == 3) af2 = load_swiz32_lds(s.gemm.a, 128 + w_m * 16 + r16, k_sub);
            f16x16 bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 0 * 16 + r16, k_sub);
            f16x16 bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 1 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            if constexpr (NumRT >= 2) acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            if constexpr (NumRT == 3) acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 2 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            if constexpr (NumRT >= 2) acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
            if constexpr (NumRT == 3) acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 3 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][2]);
            if constexpr (NumRT >= 2) acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][2]);
            if constexpr (NumRT == 3) acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][2]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][3]);
            if constexpr (NumRT >= 2) acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][3]);
            if constexpr (NumRT == 3) acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][3]);
#endif
        };

        if (a_tiles > 0u) {
            uint4 a0_0 = make_uint4(0u, 0u, 0u, 0u), a1_0 = a0_0, a2_0 = a0_0;
            prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
            const uint32_t w1_0 = load_w_raw(0u);
            const uint32_t w1_1 = (1u < a_tiles) ? load_w_raw(1u) : 0u;
            store_a_k32(a0_0, a1_0, a2_0);
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_0, lane, &s.gemm.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_1, lane, &s.gemm.b[0][wave * 16], 16);
            }
            lds_sync();
        }

#pragma nounroll
        for (uint32_t a = 0u; a < a_tiles; a += 2u) {
            const int buf = static_cast<int>((a >> 1) & 1u);
            const int nxt = buf ^ 1;
            const bool has_k1 = (a + 1u) < a_tiles;
            const bool has_nxt0 = (a + 2u) < a_tiles;
            const bool has_nxt1 = (a + 3u) < a_tiles;

            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
            uint32_t nw1_0 = 0u, nw1_1 = 0u;
            if (has_nxt0) {
                nw1_0 = load_w_raw(a + 2u);
                if (has_nxt1) nw1_1 = load_w_raw(a + 3u);
                prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
            }

            wmma_k_half(buf, 0);
            if (has_nxt0) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
            }
            if (has_k1) {
                wmma_k_half(buf, 16);
            }
            if (has_nxt0) {
                if (has_nxt1) {
                    decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
                }
                lds_sync();
                store_a_k32(na0, na1, na2);
                lds_sync();
            }
        }
    };
    if (wt.count > 128) {
        run_k_loop(RtTag<3>{});
    } else if (wt.count > 64) {
        run_k_loop(RtTag<2>{});
    } else {
        run_k_loop(RtTag<1>{});
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {gp.x, gp.y, gp.z, gp.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(v[0] * kNorm * gs[0]),
                            __float2half_rn(v[1] * kNorm * gs[1])
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(v[2] * kNorm * gs[2]),
                            __float2half_rn(v[3] * kNorm * gs[3])
                        );
                        const uint2 g_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                        uint16_t* g_dst = reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(io_start + row0 + r) * inter + out_off;
                        if (local_io) {
                            *reinterpret_cast<uint2*>(g_dst) = g_out;
                        } else {
                            store_nt_u32x2_pf(g_dst, g_out);
                        }
                    }
                }
            }
        }
    }
}

// Specialized K4/Mul1 M_TILE=192 K_TILE=32 Double-Buffered Grouped MoE Up+SwiGLU+WHT128 -> FP16 mid_xh_sorted (32,768 B LDS, 2 blocks/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_192_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_row,    // [total_routed, hidden]
    const __half* __restrict__ moe_gate_f16,    // [total_routed, inter]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,         // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][32]; // 16,384 B (swiz32 K=32 double-buffered, 0 conflicts)
            alignas(16) uint16_t a[192][32];    // 12,288 B -> Total = 28,672 B (2 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u_row);

    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = u_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(u_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    const int a_sh2 = (((128 + a_r) >> 1) & 3) << 3;

    f32x8 acc[3][4] = {};
    auto run_k_loop = [&](auto num_rt_tag) {
        constexpr int NumRT = decltype(num_rt_tag)::value;
        auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
            const bool k_ok = (k_off + a_c8 < static_cast<size_t>(hidden));
            a0 = ((NumRT >= 2 || a_r < wt.count) && k_ok)
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + a_r) * hidden + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NumRT >= 2) {
                a1 = ((NumRT == 3 || 64 + a_r < wt.count) && k_ok)
                    ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 64 + a_r) * hidden + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (NumRT == 3) {
                a2 = (128 + a_r < wt.count && k_ok)
                    ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 128 + a_r) * hidden + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
            *reinterpret_cast<uint4*>(&s.gemm.a[a_r][a_c8 ^ a_sh0]) = a0;
            if constexpr (NumRT >= 2) {
                *reinterpret_cast<uint4*>(&s.gemm.a[64 + a_r][a_c8 ^ a_sh1]) = a1;
            }
            if constexpr (NumRT == 3) {
                *reinterpret_cast<uint4*>(&s.gemm.a[128 + a_r][a_c8 ^ a_sh2]) = a2;
            }
        };
        auto wmma_k_half = [&](int buf_idx, int k_sub) {
            const f16x16 af0 = load_swiz32_lds(s.gemm.a, 0 + w_m * 16 + r16, k_sub);
            f16x16 af1{}, af2{};
            if constexpr (NumRT >= 2) af1 = load_swiz32_lds(s.gemm.a, 64 + w_m * 16 + r16, k_sub);
            if constexpr (NumRT == 3) af2 = load_swiz32_lds(s.gemm.a, 128 + w_m * 16 + r16, k_sub);
            f16x16 bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 0 * 16 + r16, k_sub);
            f16x16 bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 1 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            if constexpr (NumRT >= 2) acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            if constexpr (NumRT == 3) acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 2 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            if constexpr (NumRT >= 2) acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
            if constexpr (NumRT == 3) acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 3 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][2]);
            if constexpr (NumRT >= 2) acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][2]);
            if constexpr (NumRT == 3) acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][2]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][3]);
            if constexpr (NumRT >= 2) acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][3]);
            if constexpr (NumRT == 3) acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][3]);
#endif
        };

        if (a_tiles > 0u) {
            uint4 a0_0 = make_uint4(0u, 0u, 0u, 0u), a1_0 = a0_0, a2_0 = a0_0;
            prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
            const uint32_t w1_0 = load_w_raw(0u);
            const uint32_t w1_1 = (1u < a_tiles) ? load_w_raw(1u) : 0u;
            store_a_k32(a0_0, a1_0, a2_0);
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_0, lane, &s.gemm.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_1, lane, &s.gemm.b[0][wave * 16], 16);
            }
            lds_sync();
        }

#pragma nounroll
        for (uint32_t a = 0u; a < a_tiles; a += 2u) {
            const int buf = static_cast<int>((a >> 1) & 1u);
            const int nxt = buf ^ 1;
            const bool has_k1 = (a + 1u) < a_tiles;
            const bool has_nxt0 = (a + 2u) < a_tiles;
            const bool has_nxt1 = (a + 3u) < a_tiles;

            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
            uint32_t nw1_0 = 0u, nw1_1 = 0u;
            if (has_nxt0) {
                nw1_0 = load_w_raw(a + 2u);
                if (has_nxt1) nw1_1 = load_w_raw(a + 3u);
                prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
            }

            wmma_k_half(buf, 0);
            if (has_nxt0) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
            }
            if (has_k1) {
                wmma_k_half(buf, 16);
            }
            if (has_nxt0) {
                if (has_nxt1) {
                    decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
                }
                lds_sync();
                store_a_k32(na0, na1, na2);
                lds_sync();
            }
        }
    };
    if (wt.count > 128) {
        run_k_loop(RtTag<3>{});
    } else if (wt.count > 64) {
        run_k_loop(RtTag<2>{});
    } else {
        run_k_loop(RtTag<1>{});
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const size_t gate_off = static_cast<size_t>(io_start + row0 + r) * inter + out_off;
                        const uint16_t* gp_src = reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off;
                        const uint2 gp = local_io
                            ? *reinterpret_cast<const uint2*>(gp_src)
                            : load_nt_u32x2_pf(gp_src);
                        const float gvals[4] = {
                            f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                            f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                        };
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gv = gvals[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gv / (1.0f + __expf(-gv))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        const uint2 mid_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                        uint16_t* mid_dst = reinterpret_cast<uint16_t*>(mid_xh_sorted) + gate_off;
                        if (local_io) {
                            *reinterpret_cast<uint2*>(mid_dst) = mid_out;
                        } else {
                            store_nt_u32x2_pf(mid_dst, mid_out);
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ const T* pf_uniform_ptr(const T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint64_t lo = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u)))
    );
    const uint64_t hi = static_cast<uint32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<uint32_t>(u >> 32)))
    );
    return reinterpret_cast<const T*>(lo | (hi << 32));
}

__device__ __forceinline__ void moe_fx_transform_16_f16(
    const __half* __restrict__ x_chunk_f16,
    const uint16_t* __restrict__ exp_suh,
    const int* __restrict__ sorted_toks,
    int wt_start,
    int wt_count,
    int wt_eid,
    int sub,
    int dst_tile_row0,
    __half* __restrict__ moe_xh,
    int hidden,
    size_t suh_stride_u16,
    int wave,
    int lane
) {
    if (wt_eid < 0 || sub * 16 >= wt_count) return;
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_chunk_f16);
    uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(moe_xh);
    const uint16_t* suh_e = pf_uniform_ptr(exp_suh + static_cast<size_t>(wt_eid) * suh_stride_u16);
    constexpr float kNorm = 0.088388347648f;

    int toks[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r_in_tile = sub * 16 + wave * 2 + i;
        if (r_in_tile < wt_count) {
            toks[i] = sorted_toks[wt_start + r_in_tile];
        }
    }

    for (int c_off = lane * 4; c_off < hidden; c_off += 128) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh_e + c_off);
        const __half2 s01 = *reinterpret_cast<const __half2*>(&sv.x);
        const __half2 s23 = *reinterpret_cast<const __half2*>(&sv.y);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r_in_tile = sub * 16 + wave * 2 + i;
            if (r_in_tile < wt_count) {
                const uint2 xv = *reinterpret_cast<const uint2*>(
                    x_u16 + static_cast<size_t>(toks[i]) * hidden + c_off
                );
                const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
                const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);
                const __half2 p01 = __hmul2(xh01, s01);
                const __half2 p23 = __hmul2(xh23, s23);
                float v[4] = {
                    __half2float(__low2half(p01)), __half2float(__high2half(p01)),
                    __half2float(__low2half(p23)), __half2float(__high2half(p23))
                };
                wht128_wave32(v);
                const __half2 o01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 o23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                const size_t dst_off = static_cast<size_t>(dst_tile_row0 + r_in_tile) * hidden + c_off;
                *reinterpret_cast<uint2*>(dst_u16 + dst_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23)
                );
            }
        }
    }
}

__device__ __forceinline__ void moe_fx_produce_and_wait(
    const __half* __restrict__ x_chunk_f16,
    const uint16_t* __restrict__ exp_suh,
    const int* __restrict__ sorted_toks,
    const MoeWorkTile* __restrict__ work_tiles,
    __half* __restrict__ moe_xh,
    int* __restrict__ pc_ctl,
    int* s_claim_ptr,
    int tile_idx,
    int n_tiles,
    int n_col_grps,
    int hidden,
    int max_tiles_stride,
    int lead_tiles,
    int ring_slots,
    size_t suh_stride_u16
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int total_x = n_tiles * 12;
    const int x_limit = ((tile_idx + lead_tiles) * 12 < total_x) ? ((tile_idx + lead_tiles) * 12) : total_x;

    for (;;) {
        if (tid == 0) {
            int chosen = total_x;
            int cur_x = __hip_atomic_load(&pc_ctl[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            while (cur_x < x_limit) {
                const int prev_x = atomicCAS(&pc_ctl[0], cur_x, cur_x + 1);
                if (prev_x == cur_x) {
                    chosen = cur_x;
                    break;
                }
                cur_x = prev_x;
            }
            *s_claim_ptr = chosen;
        }
        lds_sync();
        const int x_item = __builtin_amdgcn_readfirstlane(*s_claim_ptr);
        lds_sync();
        if (x_item >= total_x) break;

        const int xt_tile = x_item / 12;
        const int sub = x_item - xt_tile * 12;
        const int xt_slot = (ring_slots > 0) ? (xt_tile % ring_slots) : 0;
        if (ring_slots > 0 && xt_tile >= ring_slots) {
            const int need_done = (xt_tile / ring_slots) * n_col_grps;
            if (tid == 0) {
                while (__hip_atomic_load(&pc_ctl[4 + max_tiles_stride + xt_slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < need_done) {
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            lds_sync();
        }

        const MoeWorkTile xwt = work_tiles[xt_tile];
        const int xwt_start = __builtin_amdgcn_readfirstlane(xwt.start);
        const int xwt_count = __builtin_amdgcn_readfirstlane(xwt.count);
        const int xwt_eid = __builtin_amdgcn_readfirstlane(xwt.expert_id);
        const int dst_tile_row0 = (ring_slots > 0) ? (xt_slot * 192) : xwt_start;

        moe_fx_transform_16_f16(
            x_chunk_f16,
            exp_suh,
            sorted_toks,
            xwt_start,
            xwt_count,
            xwt_eid,
            sub,
            dst_tile_row0,
            moe_xh,
            hidden,
            suh_stride_u16,
            wave,
            lane
        );
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_sync();
        if (tid == 0) {
            atomicAdd(&pc_ctl[4 + xt_tile], 1);
        }
        lds_sync();
    }

    if (tid == 0) {
        while (__hip_atomic_load(&pc_ctl[4 + tile_idx], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 12) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    lds_sync();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

template <int NumRT>
__device__ __forceinline__ void moe_192_k4_gemm_accum(
    const uint32_t* __restrict__ w_tr,
    const __half* __restrict__ x_row,
    int io_start,
    int wt_count,
    int n_blk0,
    int hidden,
    int inter,
    int exp_mode,
    uint16_t (&lds_b)[2][128][32],
    uint16_t (&lds_a)[192][32],
    f32x8 (&acc)[3][4]
) {
    w_tr = pf_uniform_ptr(w_tr);
    io_start = __builtin_amdgcn_readfirstlane(io_start);
    wt_count = __builtin_amdgcn_readfirstlane(wt_count);
    n_blk0 = __builtin_amdgcn_readfirstlane(n_blk0);
    hidden = __builtin_amdgcn_readfirstlane(hidden);
    inter = __builtin_amdgcn_readfirstlane(inter);
    exp_mode = __builtin_amdgcn_readfirstlane(exp_mode);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(x_row);

    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = pf_uniform_ptr(
        w_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u
    );
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(w_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    const int a_r = tid >> 2;
    const int a_c8 = (tid & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    const int a_sh2 = (((128 + a_r) >> 1) & 3) << 3;

    auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
        const bool k_ok = (k_off + a_c8 < static_cast<size_t>(hidden));
        a0 = ((NumRT >= 2 || a_r < wt_count) && k_ok)
            ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + a_r) * hidden + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (NumRT >= 2) {
            a1 = ((NumRT == 3 || 64 + a_r < wt_count) && k_ok)
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 64 + a_r) * hidden + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if constexpr (NumRT == 3) {
            a2 = (128 + a_r < wt_count && k_ok)
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 128 + a_r) * hidden + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
        *reinterpret_cast<uint4*>(&lds_a[a_r][a_c8 ^ a_sh0]) = a0;
        if constexpr (NumRT >= 2) {
            *reinterpret_cast<uint4*>(&lds_a[64 + a_r][a_c8 ^ a_sh1]) = a1;
        }
        if constexpr (NumRT == 3) {
            *reinterpret_cast<uint4*>(&lds_a[128 + a_r][a_c8 ^ a_sh2]) = a2;
        }
    };
    auto wmma_k_half = [&](int buf_idx, int k_sub) {
        const f16x16 af0 = load_swiz32_lds(lds_a, 0 + w_m * 16 + r16, k_sub);
        f16x16 af1{}, af2{};
        if constexpr (NumRT >= 2) af1 = load_swiz32_lds(lds_a, 64 + w_m * 16 + r16, k_sub);
        if constexpr (NumRT == 3) af2 = load_swiz32_lds(lds_a, 128 + w_m * 16 + r16, k_sub);
        f16x16 bf0 = load_swiz32_lds(lds_b[buf_idx], w_n * 64 + 0 * 16 + r16, k_sub);
        f16x16 bf1 = load_swiz32_lds(lds_b[buf_idx], w_n * 64 + 1 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
        if constexpr (NumRT >= 2) acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
        if constexpr (NumRT == 3) acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
        __builtin_amdgcn_sched_barrier(0);
#endif
        bf0 = load_swiz32_lds(lds_b[buf_idx], w_n * 64 + 2 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
        if constexpr (NumRT >= 2) acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
        if constexpr (NumRT == 3) acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
        __builtin_amdgcn_sched_barrier(0);
#endif
        bf1 = load_swiz32_lds(lds_b[buf_idx], w_n * 64 + 3 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][2]);
        if constexpr (NumRT >= 2) acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][2]);
        if constexpr (NumRT == 3) acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][2]);
        __builtin_amdgcn_sched_barrier(0);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][3]);
        if constexpr (NumRT >= 2) acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][3]);
        if constexpr (NumRT == 3) acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][3]);
#endif
    };

    if (a_tiles > 0u) {
        uint4 a0_0 = make_uint4(0u, 0u, 0u, 0u), a1_0 = a0_0, a2_0 = a0_0;
        prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
        const uint32_t w1_0 = load_w_raw(0u);
        const uint32_t w1_1 = (1u < a_tiles) ? load_w_raw(1u) : 0u;
        store_a_k32(a0_0, a1_0, a2_0);
        decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_0, lane, &lds_b[0][wave * 16], 0);
        if (1u < a_tiles) {
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_1, lane, &lds_b[0][wave * 16], 16);
        }
        lds_sync();
    }

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
        uint32_t nw1_0 = 0u, nw1_1 = 0u;
        if (has_nxt0) {
            nw1_0 = load_w_raw(a + 2u);
            if (has_nxt1) nw1_1 = load_w_raw(a + 3u);
            prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
        }

        wmma_k_half(buf, 0);
        if (has_nxt0) {
            decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_0, lane, &lds_b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            wmma_k_half(buf, 16);
        }
        if (has_nxt0) {
            if (has_nxt1) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_1, lane, &lds_b[nxt][wave * 16], 16);
            }
            lds_sync();
            store_a_k32(na0, na1, na2);
            lds_sync();
        }
    }
}

// Persistent Producer-Consumer K4/Mul1 192-row MoE Gate -> FP16 moe_gate_f16 (28,676 B LDS, 2 blocks/CU).
// Grid: `(pc_grid, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 4)
void exl3_wmma_moe_fx_gate_192_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ x_chunk_f16,
    const int* __restrict__ sorted_toks,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_xh_g,
    __half* __restrict__ moe_gate_f16,
    int* __restrict__ pc_ctl,
    int hidden,
    int inter,
    int exp_mode,
    int max_tiles_stride,
    int lead_tiles,
    int ring_slots,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    size_t suh_stride_u16
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][32]; // 16,384 B
            alignas(16) uint16_t a[192][32];    // 12,288 B -> 28,672 B (2 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;
    __shared__ int s_claim;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = __builtin_amdgcn_readfirstlane(num_work_tiles[0]);
    const int n_col_grps = __builtin_amdgcn_readfirstlane(inter / 128);
    if (n_tiles <= 0 || n_col_grps <= 0) return;
    const int total_items = n_tiles * n_col_grps;
    constexpr float kNorm = 0.088388347648f;

    for (;;) {
        if (tid == 0) {
            s_claim = atomicAdd(&pc_ctl[1], 1);
        }
        lds_sync();
        const int g = __builtin_amdgcn_readfirstlane(s_claim);
        lds_sync();
        if (g >= total_items) break;

        const int tile_idx = __builtin_amdgcn_readfirstlane(g / n_col_grps);
        const int col_grp = __builtin_amdgcn_readfirstlane(g - tile_idx * n_col_grps);
        const int n_blk0 = col_grp * 8;
        const int n_col0 = n_blk0 * 16;

        moe_fx_produce_and_wait(
            x_chunk_f16,
            exp_g_suh,
            sorted_toks,
            work_tiles,
            moe_xh_g,
            pc_ctl,
            &s_claim,
            tile_idx,
            n_tiles,
            n_col_grps,
            hidden,
            max_tiles_stride,
            lead_tiles,
            ring_slots,
            suh_stride_u16
        );

        const MoeWorkTile wt = work_tiles[tile_idx];
        const int wt_start = __builtin_amdgcn_readfirstlane(wt.start);
        const int wt_count = __builtin_amdgcn_readfirstlane(wt.count);
        const int wt_eid = __builtin_amdgcn_readfirstlane(wt.expert_id);
        const int cur_slot = (ring_slots > 0) ? (tile_idx % ring_slots) : 0;
        const int io_start = (ring_slots > 0) ? (cur_slot * 192) : wt_start;

        if (wt_count > 0 && wt_eid >= 0 && n_col0 < inter) {
            const uint32_t* g_tr = pf_uniform_ptr(exp_g_tr + static_cast<size_t>(wt_eid) * tr_stride_u32);
            const uint16_t* g_svh = pf_uniform_ptr(exp_g_svh + static_cast<size_t>(wt_eid) * svh_stride_u16);
            f32x8 acc[3][4] = {};
            if (wt_count > 128) {
                moe_192_k4_gemm_accum<3>(g_tr, moe_xh_g, io_start, wt_count, n_blk0, hidden, inter, exp_mode, s.gemm.b, s.gemm.a, acc);
            } else if (wt_count > 64) {
                moe_192_k4_gemm_accum<2>(g_tr, moe_xh_g, io_start, wt_count, n_blk0, hidden, inter, exp_mode, s.gemm.b, s.gemm.a, acc);
            } else {
                moe_192_k4_gemm_accum<1>(g_tr, moe_xh_g, io_start, wt_count, n_blk0, hidden, inter, exp_mode, s.gemm.b, s.gemm.a, acc);
            }

            const int w_m = wave >> 1;
            const int w_n = wave & 1;
            const int half_lane = lane >> 4;
            const int n_in16 = lane & 15;
            const int out_off = n_col0 + lane * 4;
            const uint2 gsv = exp_g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
            const float gs[4] = {
                f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
                f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
            };

#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
                    const int row0 = rt * 64 + wm_pair * 32;
                    if (row0 < wt_count) {
                        lds_sync();
                        if ((w_m >> 1) == wm_pair) {
                            const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                            for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                                }
                            }
                        }
                        lds_sync();
                        for (int pass = 0; pass < 4; ++pass) {
                            const int r = pass * 8 + wave;
                            if (row0 + r < wt_count) {
                                const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                                float v[4] = {gp.x, gp.y, gp.z, gp.w};
                                wht128_wave32(v);
                                const __half2 h01 = __halves2half2(
                                    __float2half_rn(v[0] * kNorm * gs[0]),
                                    __float2half_rn(v[1] * kNorm * gs[1])
                                );
                                const __half2 h23 = __halves2half2(
                                    __float2half_rn(v[2] * kNorm * gs[2]),
                                    __float2half_rn(v[3] * kNorm * gs[3])
                                );
                                const uint2 g_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                                uint16_t* g_dst = reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt_start + row0 + r) * inter + out_off;
                                store_nt_u32x2_pf(g_dst, g_out);
                            }
                        }
                    }
                }
            }
        }

        if (ring_slots > 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            lds_sync();
            if (tid == 0) {
                atomicAdd(&pc_ctl[4 + max_tiles_stride + cur_slot], 1);
            }
            lds_sync();
        }
    }
}

// Persistent Producer-Consumer K4/Mul1 192-row MoE Up+SwiGLU+WHT128 -> FP16 mid_xh_sorted (28,676 B LDS, 2 blocks/CU).
// Grid: `(pc_grid, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 4)
void exl3_wmma_moe_fx_up_swiglu_192_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_chunk_f16,
    const int* __restrict__ sorted_toks,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_xh_u,
    const __half* __restrict__ moe_gate_f16,
    __half* __restrict__ mid_xh_sorted,
    int* __restrict__ pc_ctl,
    int hidden,
    int inter,
    int exp_mode,
    int max_tiles_stride,
    int lead_tiles,
    int ring_slots,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    size_t suh_stride_u16
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][32]; // 16,384 B
            alignas(16) uint16_t a[192][32];    // 12,288 B -> 28,672 B (2 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;
    __shared__ int s_claim;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = __builtin_amdgcn_readfirstlane(num_work_tiles[0]);
    const int n_col_grps = __builtin_amdgcn_readfirstlane(inter / 128);
    if (n_tiles <= 0 || n_col_grps <= 0) return;
    const int total_items = n_tiles * n_col_grps;
    constexpr float kNorm = 0.088388347648f;

    for (;;) {
        if (tid == 0) {
            s_claim = atomicAdd(&pc_ctl[1], 1);
        }
        lds_sync();
        const int g = __builtin_amdgcn_readfirstlane(s_claim);
        lds_sync();
        if (g >= total_items) break;

        const int tile_idx = __builtin_amdgcn_readfirstlane(g / n_col_grps);
        const int col_grp = __builtin_amdgcn_readfirstlane(g - tile_idx * n_col_grps);
        const int n_blk0 = col_grp * 8;
        const int n_col0 = n_blk0 * 16;

        moe_fx_produce_and_wait(
            x_chunk_f16,
            exp_u_suh,
            sorted_toks,
            work_tiles,
            moe_xh_u,
            pc_ctl,
            &s_claim,
            tile_idx,
            n_tiles,
            n_col_grps,
            hidden,
            max_tiles_stride,
            lead_tiles,
            ring_slots,
            suh_stride_u16
        );

        const MoeWorkTile wt = work_tiles[tile_idx];
        const int wt_start = __builtin_amdgcn_readfirstlane(wt.start);
        const int wt_count = __builtin_amdgcn_readfirstlane(wt.count);
        const int wt_eid = __builtin_amdgcn_readfirstlane(wt.expert_id);
        const int cur_slot = (ring_slots > 0) ? (tile_idx % ring_slots) : 0;
        const int io_start = (ring_slots > 0) ? (cur_slot * 192) : wt_start;

        if (wt_count > 0 && wt_eid >= 0 && n_col0 < inter) {
            const uint32_t* u_tr = pf_uniform_ptr(exp_u_tr + static_cast<size_t>(wt_eid) * tr_stride_u32);
            const uint16_t* u_svh = pf_uniform_ptr(exp_u_svh + static_cast<size_t>(wt_eid) * svh_stride_u16);
            const uint16_t* d_suh = pf_uniform_ptr(exp_d_suh + static_cast<size_t>(wt_eid) * svh_stride_u16);
            f32x8 acc[3][4] = {};
            if (wt_count > 128) {
                moe_192_k4_gemm_accum<3>(u_tr, moe_xh_u, io_start, wt_count, n_blk0, hidden, inter, exp_mode, s.gemm.b, s.gemm.a, acc);
            } else if (wt_count > 64) {
                moe_192_k4_gemm_accum<2>(u_tr, moe_xh_u, io_start, wt_count, n_blk0, hidden, inter, exp_mode, s.gemm.b, s.gemm.a, acc);
            } else {
                moe_192_k4_gemm_accum<1>(u_tr, moe_xh_u, io_start, wt_count, n_blk0, hidden, inter, exp_mode, s.gemm.b, s.gemm.a, acc);
            }

            const int w_m = wave >> 1;
            const int w_n = wave & 1;
            const int half_lane = lane >> 4;
            const int n_in16 = lane & 15;
            const int out_off = n_col0 + lane * 4;
            const uint2 usv = exp_u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
            const uint2 dsv = exp_d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
            const float us[4] = {
                f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
                f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
            };
            const float ds[4] = {
                f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
                f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
            };

#pragma unroll
            for (int rt = 0; rt < 3; ++rt) {
                for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
                    const int row0 = rt * 64 + wm_pair * 32;
                    if (row0 < wt_count) {
                        lds_sync();
                        if ((w_m >> 1) == wm_pair) {
                            const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                            for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                                for (int e = 0; e < 8; ++e) {
                                    s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                                }
                            }
                        }
                        lds_sync();
                        for (int pass = 0; pass < 4; ++pass) {
                            const int r = pass * 8 + wave;
                            if (row0 + r < wt_count) {
                                const size_t gate_off = static_cast<size_t>(wt_start + row0 + r) * inter + out_off;
                                const uint16_t* gp_src = reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off;
                                const uint2 gp = load_nt_u32x2_pf(gp_src);
                                const float gvals[4] = {
                                    f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                                    f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                                };
                                const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                                float uv[4] = {up.x, up.y, up.z, up.w};
                                wht128_wave32(uv);
                                float mid[4];
#pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const float gv = gvals[i];
                                    const float uval = uv[i] * kNorm * us[i];
                                    const float act = (gv / (1.0f + __expf(-gv))) * uval;
                                    const float a16 = __half2float(__float2half_rn(act));
                                    mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                                }
                                wht128_wave32(mid);
                                const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                                const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                                const uint2 mid_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                                uint16_t* mid_dst = reinterpret_cast<uint16_t*>(mid_xh_sorted) + gate_off;
                                store_nt_u32x2_pf(mid_dst, mid_out);
                            }
                        }
                    }
                }
            }
        }

        if (ring_slots > 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            lds_sync();
            if (tid == 0) {
                atomicAdd(&pc_ctl[4 + max_tiles_stride + cur_slot], 1);
            }
            lds_sync();
        }
    }
}

// Fused K4/Mul1 192-row 16-wave Paired Gate+Up+SwiGLU+WHT128 -> FP16 mid_xh_sorted (57,344 B LDS, 1 block/CU = 16 waves/CU).
// Waves 0..7 compute Gate, Waves 8..15 compute Up over the same 192-row MoeWorkTile in lockstep,
// eliminating moe_gate_f16 (~20.1 GB DRAM R+W + 48 kernel launches) at exact 192_k4_k arithmetic.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_pair_192_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_g_row,    // [total_routed, hidden]
    const __half* __restrict__ moe_xh_u_row,    // [total_routed, hidden]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,         // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][2][128][32]; // 32,768 B ([side][buf][128][32] swiz32)
            alignas(16) uint16_t a[2][192][32];    // 24,576 B ([side][192][32] swiz32) -> 57,344 B
        } gemm;
        float ep[2][32][132];                      // 33,792 B ([side][32][132])
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_global = tid >> 5;  // 0..15
    const int side = tid >> 8;         // 0 = gate, 1 = up
    const int tid_s = tid & 255;       // 0..255
    const int w_local = tid_s >> 5;    // 0..7
    const int lane = tid_s & 31;
    const int w_m = w_local >> 1;      // 0..3
    const int w_n = w_local & 1;       // 0..1
    const int r16 = lane & 15;

    const uint32_t* side_tr = (side == 0 ? exp_g_tr : exp_u_tr) + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(side == 0 ? moe_xh_g_row : moe_xh_u_row);

    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + w_local));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = side_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(side_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    const int a_r = tid_s >> 2;
    const int a_c8 = (tid_s & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    const int a_sh2 = (((128 + a_r) >> 1) & 3) << 3;

    f32x8 acc[3][4] = {};
    auto run_k_loop = [&](auto num_rt_tag) {
        constexpr int NumRT = decltype(num_rt_tag)::value;
        auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
            const bool k_ok = (k_off + a_c8 < static_cast<size_t>(hidden));
            a0 = ((NumRT >= 2 || a_r < wt.count) && k_ok)
                ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + a_r) * hidden + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NumRT >= 2) {
                a1 = ((NumRT == 3 || 64 + a_r < wt.count) && k_ok)
                    ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 64 + a_r) * hidden + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (NumRT == 3) {
                a2 = (128 + a_r < wt.count && k_ok)
                    ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(io_start + 128 + a_r) * hidden + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
            *reinterpret_cast<uint4*>(&s.gemm.a[side][a_r][a_c8 ^ a_sh0]) = a0;
            if constexpr (NumRT >= 2) {
                *reinterpret_cast<uint4*>(&s.gemm.a[side][64 + a_r][a_c8 ^ a_sh1]) = a1;
            }
            if constexpr (NumRT == 3) {
                *reinterpret_cast<uint4*>(&s.gemm.a[side][128 + a_r][a_c8 ^ a_sh2]) = a2;
            }
        };
        auto wmma_k_half = [&](int buf_idx, int k_sub) {
            const f16x16 af0 = load_swiz32_lds(s.gemm.a[side], 0 + w_m * 16 + r16, k_sub);
            f16x16 af1{}, af2{};
            if constexpr (NumRT >= 2) af1 = load_swiz32_lds(s.gemm.a[side], 64 + w_m * 16 + r16, k_sub);
            if constexpr (NumRT == 3) af2 = load_swiz32_lds(s.gemm.a[side], 128 + w_m * 16 + r16, k_sub);
            f16x16 bf0 = load_swiz32_lds(s.gemm.b[side][buf_idx], w_n * 64 + 0 * 16 + r16, k_sub);
            f16x16 bf1 = load_swiz32_lds(s.gemm.b[side][buf_idx], w_n * 64 + 1 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            if constexpr (NumRT >= 2) acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            if constexpr (NumRT == 3) acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf0 = load_swiz32_lds(s.gemm.b[side][buf_idx], w_n * 64 + 2 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            if constexpr (NumRT >= 2) acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
            if constexpr (NumRT == 3) acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf1 = load_swiz32_lds(s.gemm.b[side][buf_idx], w_n * 64 + 3 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][2]);
            if constexpr (NumRT >= 2) acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][2]);
            if constexpr (NumRT == 3) acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][2]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][3]);
            if constexpr (NumRT >= 2) acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][3]);
            if constexpr (NumRT == 3) acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][3]);
#endif
        };

        if (a_tiles > 0u) {
            uint4 a0_0 = make_uint4(0u, 0u, 0u, 0u), a1_0 = a0_0, a2_0 = a0_0;
            prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
            const uint32_t w1_0 = load_w_raw(0u);
            const uint32_t w1_1 = (1u < a_tiles) ? load_w_raw(1u) : 0u;
            store_a_k32(a0_0, a1_0, a2_0);
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_0, lane, &s.gemm.b[side][0][w_local * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(w1_1, lane, &s.gemm.b[side][0][w_local * 16], 16);
            }
            lds_sync();
        }

#pragma nounroll
        for (uint32_t a = 0u; a < a_tiles; a += 2u) {
            const int buf = static_cast<int>((a >> 1) & 1u);
            const int nxt = buf ^ 1;
            const bool has_k1 = (a + 1u) < a_tiles;
            const bool has_nxt0 = (a + 2u) < a_tiles;
            const bool has_nxt1 = (a + 3u) < a_tiles;

            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
            uint32_t nw1_0 = 0u, nw1_1 = 0u;
            if (has_nxt0) {
                nw1_0 = load_w_raw(a + 2u);
                if (has_nxt1) nw1_1 = load_w_raw(a + 3u);
                prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
            }

            wmma_k_half(buf, 0);
            if (has_nxt0) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_0, lane, &s.gemm.b[side][nxt][w_local * 16], 0);
            }
            if (has_k1) {
                wmma_k_half(buf, 16);
            }
            if (has_nxt0) {
                if (has_nxt1) {
                    decode_exl3_k4_mul1_raw_to_lds_swiz32(nw1_1, lane, &s.gemm.b[side][nxt][w_local * 16], 16);
                }
                lds_sync();
                store_a_k32(na0, na1, na2);
                lds_sync();
            }
        }
    };
    if (wt.count > 128) {
        run_k_loop(RtTag<3>{});
    } else if (wt.count > 64) {
        run_k_loop(RtTag<2>{});
    } else {
        run_k_loop(RtTag<1>{});
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint2 gsv = exp_g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = exp_u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = exp_d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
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

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[side][ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 2; ++pass) {
                    const int r = pass * 16 + wave_global;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep[0][r][lane * 4]);
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep[1][r][lane * 4]);
                        float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(gv);
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gval = __half2float(__float2half_rn(gv[i] * kNorm * gs[i]));
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gval / (1.0f + __expf(-gval))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        uint16_t* mid_dst = reinterpret_cast<uint16_t*>(mid_xh_sorted) + static_cast<size_t>(io_start + row0 + r) * inter + out_off;
                        const uint2 mid_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                        if (local_io) {
                            *reinterpret_cast<uint2*>(mid_dst) = mid_out;
                        } else {
                            store_nt_u32x2_pf(mid_dst, mid_out);
                        }
                    }
                }
            }
        }
    }
}

union MoeNb192Shared {
    alignas(16) uint16_t b[8][2][16][24]; // 12,288 B (wave-private, zero K-loop barriers)
    float ep[32][132];                    // 16,896 B (epilogue only -> 3 blocks/CU headroom)
};

__device__ __forceinline__ void moe_nb_192_k4_gemm_loop(
    const uint32_t* __restrict__ tr,
    const __half* __restrict__ A_h,
    const MoeWorkTile& wt,
    int io_start,
    int n_blk0,
    int K,
    int N,
    int exp_mode,
    MoeNb192Shared& s,
    f32x8 (&acc)[2][6]
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int row_base = w_m * 96;
    const uint32_t a_tiles = static_cast<uint32_t>(K >> 4);
    if (row_base >= wt.count || a_tiles == 0u) return;

    const uint32_t b_tiles = static_cast<uint32_t>(N >> 4);
    const uint32_t b_col0 = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + w_n * 2));
    const uint32_t b_col1 = b_col0 + 1u;
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_f8_0 = tr + static_cast<size_t>(((b_col0 >> 3) * a_tiles) * 8u + (b_col0 & 7u)) * 32u;
    const uint32_t* const w_f8_1 = tr + static_cast<size_t>(((b_col1 >> 3) * a_tiles) * 8u + (b_col1 & 7u)) * 32u;
    const uint16_t* const A_u16 = reinterpret_cast<const uint16_t*>(A_h);

    auto load_w = [&](uint32_t b_col, const uint32_t* f8_base, uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(f8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, b_col, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    auto load_a_tile = [&](int row_rel, uint32_t a_idx) -> f16x16 {
        if (row_rel >= wt.count) return f16x16{};
        const uint16_t* p = A_u16 + static_cast<size_t>(io_start + row_rel) * K + static_cast<size_t>(a_idx) * 16u;
        const uint4 lo = *reinterpret_cast<const uint4*>(p);
        const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
        const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        f16x16 out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t l16 = static_cast<uint16_t>(w[i] & 0xFFFFu);
            const uint16_t h16 = static_cast<uint16_t>(w[i] >> 16);
            out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&l16);
            out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&h16);
        }
        return out;
    };

    uint32_t w1_0 = load_w(b_col0, w_f8_0, 0u);
    uint32_t w1_1 = load_w(b_col1, w_f8_1, 0u);

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; ++a) {
        f16x16 afr[2];
        afr[0] = load_a_tile(row_base + r16, a);
        afr[1] = (row_base + 16 < wt.count) ? load_a_tile(row_base + 16 + r16, a) : f16x16{};
        uint32_t nw1_0 = 0u, nw1_1 = 0u;
        if (a + 1u < a_tiles) {
            nw1_0 = load_w(b_col0, w_f8_0, a + 1u);
            nw1_1 = load_w(b_col1, w_f8_1, a + 1u);
        }
        decode_exl3_k4_mul1_raw_to_lds_24(w1_0, lane, s.b[wave][0]);
        decode_exl3_k4_mul1_raw_to_lds_24(w1_1, lane, s.b[wave][1]);
#if defined(__AMDGCN__)
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
        const f16x16 bf0 = load_b16_lds_24(s.b[wave][0], r16);
        const f16x16 bf1 = load_b16_lds_24(s.b[wave][1], r16);
#pragma unroll
        for (int r = 0; r < 6; ++r) {
            if (row_base + r * 16 >= wt.count) break;
            const f16x16 af = afr[r & 1];
#if defined(__AMDGCN__)
            acc[0][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[0][r]);
            acc[1][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[1][r]);
            asm volatile("" : : "v"(acc[0][r]), "v"(acc[1][r]) : "memory");
#endif
            if (r + 2 < 6 && row_base + (r + 2) * 16 < wt.count) {
                afr[r & 1] = load_a_tile(row_base + (r + 2) * 16 + r16, a);
            }
        }
        w1_0 = nw1_0;
        w1_1 = nw1_1;
    }
}

// Wave-independent zero-K-barrier K4/Mul1 M_TILE=192 Grouped MoE Gate -> FP16 moe_gate_f16 (16,896 B LDS).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_192_nb_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_row,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ MoeNb192Shared s;
    f32x8 acc[2][6] = {};
    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    moe_nb_192_k4_gemm_loop(g_tr, moe_xh_g_row, wt, io_start, n_blk0, hidden, inter, exp_mode, s, acc);

    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int owner_wm = pass / 3;
            const int r_pair = (pass % 3) * 2;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + n * 16 + r16] = acc[n][r_pair + mt][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + wave;
                if (row0 + r < wt.count) {
                    const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float v[4] = {gp.x, gp.y, gp.z, gp.w};
                    wht128_wave32(v);
                    const __half2 h01 = __halves2half2(
                        __float2half_rn(v[0] * kNorm * gs[0]),
                        __float2half_rn(v[1] * kNorm * gs[1])
                    );
                    const __half2 h23 = __halves2half2(
                        __float2half_rn(v[2] * kNorm * gs[2]),
                        __float2half_rn(v[3] * kNorm * gs[3])
                    );
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(io_start + row0 + r) * inter + out_off
                    ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
        }
    }
}

// Wave-independent zero-K-barrier K4/Mul1 M_TILE=192 Grouped MoE Up+SwiGLU+WHT128 -> FP16 mid_xh_sorted (16,896 B LDS).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_192_nb_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_row,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ MoeNb192Shared s;
    f32x8 acc[2][6] = {};
    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    moe_nb_192_k4_gemm_loop(u_tr, moe_xh_u_row, wt, io_start, n_blk0, hidden, inter, exp_mode, s, acc);

    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int owner_wm = pass / 3;
            const int r_pair = (pass % 3) * 2;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + n * 16 + r16] = acc[n][r_pair + mt][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + wave;
                if (row0 + r < wt.count) {
                    const size_t gate_off = static_cast<size_t>(io_start + row0 + r) * inter + out_off;
                    const uint2 gp = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off
                    );
                    const float gvals[4] = {
                        f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                        f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                    };
                    const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float uv[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(uv);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gv = gvals[i];
                        const float uval = uv[i] * kNorm * us[i];
                        const float act = (gv / (1.0f + __expf(-gv))) * uval;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                    const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + gate_off) = make_uint2(
                        *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)
                    );
                }
            }
        }
    }
}

// Wave-independent zero-K-barrier K4/Mul1 M_TILE=192 Grouped MoE Down -> FP16 y_moe_f16 (16,896 B LDS).
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_nb_k4_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ MoeNb192Shared s;
    f32x8 acc[2][6] = {};
    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    moe_nb_192_k4_gemm_loop(d_tr, mid_xh_packed, wt, io_start, n_blk0, inter, hidden, exp_mode, s, acc);

    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int owner_wm = pass / 3;
            const int r_pair = (pass % 3) * 2;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + n * 16 + r16] = acc[n][r_pair + mt][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + wave;
                if (row0 + r < wt.count) {
                    const int pos_sorted = wt.start + row0 + r;
                    const float w_tok = sorted_wts[pos_sorted];
                    const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    const __half2 h01 = __halves2half2(
                        __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                        __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                    );
                    const __half2 h23 = __halves2half2(
                        __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                        __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                    );
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off
                    ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
        }
    }
}

// Specialized K4/Mul1 M_TILE=192 K_TILE=32 Double-Buffered Grouped MoE Down -> direct FP32 atomicAdd into y_moe_acc_f32[B, hidden].
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_atomic_k4_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,  // [total_routed, inter]
    const int* __restrict__ sorted_toks,       // [total_routed]
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    float* __restrict__ y_moe_acc_f32,         // [B, hidden]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t b[2][128][40]; // 20,480 B
            alignas(16) uint16_t a[192][32];    // 12,288 B -> 32,768 B (2 blocks/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_packed);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = d_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    auto load_a_lds = [&](int row, int col_off) -> f16x16 {
        const int x_sh = (row & 3) << 3;
        const uint4 lo = *reinterpret_cast<const uint4*>(&s.gemm.a[row][col_off ^ x_sh]);
        const uint4 hi = *reinterpret_cast<const uint4*>(&s.gemm.a[row][(col_off + 8) ^ x_sh]);
        const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        f16x16 out;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint16_t l16 = static_cast<uint16_t>(w[i] & 0xFFFFu);
            const uint16_t h16 = static_cast<uint16_t>(w[i] >> 16);
            out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&l16);
            out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&h16);
        }
        return out;
    };

    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
        a0 = (a_r < wt.count && k_off + a_c8 < static_cast<size_t>(inter))
            ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + a_r) * inter + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        a1 = (64 + a_r < wt.count && k_off + a_c8 < static_cast<size_t>(inter))
            ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + 64 + a_r) * inter + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        a2 = (128 + a_r < wt.count && k_off + a_c8 < static_cast<size_t>(inter))
            ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + 128 + a_r) * inter + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
        *reinterpret_cast<uint4*>(&s.gemm.a[a_r][a_c8 ^ ((a_r & 3) << 3)]) = a0;
        *reinterpret_cast<uint4*>(&s.gemm.a[64 + a_r][a_c8 ^ (((64 + a_r) & 3) << 3)]) = a1;
        *reinterpret_cast<uint4*>(&s.gemm.a[128 + a_r][a_c8 ^ (((128 + a_r) & 3) << 3)]) = a2;
    };

    if (a_tiles > 0u) {
        uint4 a0_0, a1_0, a2_0;
        prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
        uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
        load_w_pair(0u, w0_0, w1_0);
        if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
        store_a_k32(a0_0, a1_0, a2_0);
        decode_exl3_k4_mul1_regs_to_lds<40>(w0_0, w1_0, lane, &s.gemm.b[0][wave * 16], 0);
        if (1u < a_tiles) {
            decode_exl3_k4_mul1_regs_to_lds<40>(w0_1, w1_1, lane, &s.gemm.b[0][wave * 16], 16);
        }
        lds_sync();
    }

    const bool active_ms[3] = {
        w_m * 16 < wt.count,
        64 + w_m * 16 < wt.count,
        128 + w_m * 16 < wt.count,
    };
    f32x8 acc[3][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (has_nxt0) {
            prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
            load_w_pair(a + 2u, nw0_0, nw1_0);
        }
        if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);

        {
            const f16x16 af0 = active_ms[0] ? load_a_lds(0 + w_m * 16 + r16, 0) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_a_lds(64 + w_m * 16 + r16, 0) : f16x16{};
            const f16x16 af2 = active_ms[2] ? load_a_lds(128 + w_m * 16 + r16, 0) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.gemm.b[buf][w_n * 64 + ct * 16 + r16][0]);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
                if (active_ms[2]) acc[2][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf, acc[2][ct]);
#endif
            }
        }
        if (has_nxt0) {
            decode_exl3_k4_mul1_regs_to_lds<40>(nw0_0, nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            const f16x16 af0 = active_ms[0] ? load_a_lds(0 + w_m * 16 + r16, 16) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_a_lds(64 + w_m * 16 + r16, 16) : f16x16{};
            const f16x16 af2 = active_ms[2] ? load_a_lds(128 + w_m * 16 + r16, 16) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.gemm.b[buf][w_n * 64 + ct * 16 + r16][16]);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
                if (active_ms[2]) acc[2][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf, acc[2][ct]);
#endif
            }
            if (has_nxt1) {
                decode_exl3_k4_mul1_regs_to_lds<40>(nw0_1, nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
            }
        }
        if (has_nxt0) {
            lds_sync();
            store_a_k32(na0, na1, na2);
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const int tok = sorted_toks[pos_sorted];
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        float* const dst_tok = y_moe_acc_f32 + static_cast<size_t>(tok) * hidden + out_off;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            atomicAdd(dst_tok + i, w_tok * (v[i] * kNorm * sv_f[i]));
                        }
                    }
                }
            }
        }
    }
}

// Shared-expert scalar router weight multiply `[B, hidden]` FP16 -> FP32 `y_out_f32[B, hidden]`.
// Grid: `(hidden.div_ceil(1024), B, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_shared_scale_to_f32_k(
    const __half* __restrict__ y_in,
    const float* __restrict__ sh_wt,
    float* __restrict__ y_out_f32,
    int B,
    int hidden
) {
    const int m = static_cast<int>(blockIdx.y);
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (m >= B || c4 + 3 >= hidden) return;

    const float w = sh_wt[m];
    const size_t off = static_cast<size_t>(m) * hidden + c4;
    const uint2 yv = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(y_in) + off);
    *reinterpret_cast<float4*>(y_out_f32 + off) = make_float4(
        f16_bits_to_f32(yv.x & 0xFFFFu) * w,
        f16_bits_to_f32(yv.x >> 16) * w,
        f16_bits_to_f32(yv.y & 0xFFFFu) * w,
        f16_bits_to_f32(yv.y >> 16) * w
    );
}

// 1-block-per-token zero-atomic HC inject from FP32 `y_moe_acc_f32[M, hidden]` updating `[S, M, hidden]` FP16 `hc_h_f16` in-place.
// Grid: `(M, 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_hc_inject_acc_hf16_k(
    __half* __restrict__ hc_h_f16,
    const float* __restrict__ y_moe_acc_f32,
    const float* __restrict__ hc_inj,
    int M,
    int hidden,
    int hc_streams,
    float* __restrict__ hc_ss_opt
) {
    __shared__ float s_sq[8][8];
    const int gm = static_cast<int>(blockIdx.x);
    if (gm >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* inj_tok = hc_inj + static_cast<size_t>(gm) * hc_streams;
    uint16_t* hi_u16 = reinterpret_cast<uint16_t*>(hc_h_f16);
    const float* y_tok = y_moe_acc_f32 + static_cast<size_t>(gm) * hidden;
    float sq[8] = {};

    if (hc_streams == 4 && (hidden & 7) == 0) {
        const float inj_arr[4] = {inj_tok[0], inj_tok[1], inj_tok[2], inj_tok[3]};
        const size_t stride = static_cast<size_t>(M) * hidden;
        for (int c8 = tid * 8; c8 + 7 < hidden; c8 += 256 * 8) {
            const uint4 y0u = load_nt_u32x4_pf(y_tok + c8);
            const uint4 y1u = load_nt_u32x4_pf(y_tok + c8 + 4);
            const float y0 = __uint_as_float(y0u.x);
            const float y1 = __uint_as_float(y0u.y);
            const float y2 = __uint_as_float(y0u.z);
            const float y3 = __uint_as_float(y0u.w);
            const float y4 = __uint_as_float(y1u.x);
            const float y5 = __uint_as_float(y1u.y);
            const float y6 = __uint_as_float(y1u.z);
            const float y7 = __uint_as_float(y1u.w);
            const size_t base = static_cast<size_t>(gm) * hidden + c8;
            const uint4 cu_arr[4] = {
                *reinterpret_cast<const uint4*>(hi_u16 + base + 0 * stride),
                *reinterpret_cast<const uint4*>(hi_u16 + base + 1 * stride),
                *reinterpret_cast<const uint4*>(hi_u16 + base + 2 * stride),
                *reinterpret_cast<const uint4*>(hi_u16 + base + 3 * stride),
            };
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float inj = inj_arr[s];
                const uint4 cu = cu_arr[s];
                const float c0 = __builtin_fmaf(inj, y0, f16_bits_to_f32(cu.x & 0xFFFFu));
                const float c1 = __builtin_fmaf(inj, y1, f16_bits_to_f32(cu.x >> 16));
                const float c2 = __builtin_fmaf(inj, y2, f16_bits_to_f32(cu.y & 0xFFFFu));
                const float c3 = __builtin_fmaf(inj, y3, f16_bits_to_f32(cu.y >> 16));
                const float c4 = __builtin_fmaf(inj, y4, f16_bits_to_f32(cu.z & 0xFFFFu));
                const float c5 = __builtin_fmaf(inj, y5, f16_bits_to_f32(cu.z >> 16));
                const float c6 = __builtin_fmaf(inj, y6, f16_bits_to_f32(cu.w & 0xFFFFu));
                const float c7 = __builtin_fmaf(inj, y7, f16_bits_to_f32(cu.w >> 16));
                const __half2 p0 = __float22half2_rn(make_float2(c0, c1));
                const __half2 p1 = __float22half2_rn(make_float2(c2, c3));
                const __half2 p2 = __float22half2_rn(make_float2(c4, c5));
                const __half2 p3 = __float22half2_rn(make_float2(c6, c7));
                store_nt_u32x4_pf(
                    hi_u16 + base + static_cast<size_t>(s) * stride,
                    make_uint4(
                        *reinterpret_cast<const uint32_t*>(&p0),
                        *reinterpret_cast<const uint32_t*>(&p1),
                        *reinterpret_cast<const uint32_t*>(&p2),
                        *reinterpret_cast<const uint32_t*>(&p3)
                    )
                );
                if (hc_ss_opt) {
                    sq[s] = __builtin_fmaf(c0, c0, sq[s]);
                    sq[s] = __builtin_fmaf(c1, c1, sq[s]);
                    sq[s] = __builtin_fmaf(c2, c2, sq[s]);
                    sq[s] = __builtin_fmaf(c3, c3, sq[s]);
                    sq[s] = __builtin_fmaf(c4, c4, sq[s]);
                    sq[s] = __builtin_fmaf(c5, c5, sq[s]);
                    sq[s] = __builtin_fmaf(c6, c6, sq[s]);
                    sq[s] = __builtin_fmaf(c7, c7, sq[s]);
                }
            }
        }
    } else {
        for (int c4 = tid * 4; c4 + 3 < hidden; c4 += 256 * 4) {
            const float4 yv = *reinterpret_cast<const float4*>(y_tok + c4);
            for (int s = 0; s < hc_streams; ++s) {
                const float inj = inj_tok[s];
                const size_t hi_off = (static_cast<size_t>(s) * M + gm) * hidden + c4;
                const uint2 cu = *reinterpret_cast<const uint2*>(hi_u16 + hi_off);
                const float c0 = __builtin_fmaf(inj, yv.x, f16_bits_to_f32(cu.x & 0xFFFFu));
                const float c1 = __builtin_fmaf(inj, yv.y, f16_bits_to_f32(cu.x >> 16));
                const float c2 = __builtin_fmaf(inj, yv.z, f16_bits_to_f32(cu.y & 0xFFFFu));
                const float c3 = __builtin_fmaf(inj, yv.w, f16_bits_to_f32(cu.y >> 16));
                const __half hi0 = __float2half_rn(c0);
                const __half hi1 = __float2half_rn(c1);
                const __half hi2 = __float2half_rn(c2);
                const __half hi3 = __float2half_rn(c3);
                *reinterpret_cast<uint2*>(hi_u16 + hi_off) = make_uint2(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi0))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi1)) << 16),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi2))
                        | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&hi3)) << 16)
                );
                if (hc_ss_opt) {
                    sq[s] = __builtin_fmaf(c0, c0, sq[s]);
                    sq[s] = __builtin_fmaf(c1, c1, sq[s]);
                    sq[s] = __builtin_fmaf(c2, c2, sq[s]);
                    sq[s] = __builtin_fmaf(c3, c3, sq[s]);
                }
            }
        }
    }
    if (hc_ss_opt) {
        for (int s = 0; s < hc_streams; ++s) {
            const float wsum = wave_sum_f32(sq[s]);
            if (lane == 0) s_sq[s][wave] = wsum;
        }
        lds_sync();
        if (wave == 0 && lane < hc_streams) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += s_sq[lane][w];
            hc_ss_opt[static_cast<size_t>(gm) * hc_streams + lane] = tot;
        }
    }
}

// 256-col x 32-token HC Up + Mix reusing persistent `s_t[32][L]` in LDS across 4 x 64-col chunks (31,232 B LDS, 2 blocks/CU).
// Grid: `(D / 256, M.div_ceil(32), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_d256_m32_k(
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    if (L > 320 || S > 4) return;
    __shared__ alignas(16) uint16_t s_t[32][328]; // 20,992 B (stays resident across d_chunk=0..3)
    __shared__ union {
        alignas(16) uint16_t s_up[4][64][20];     // 10,240 B -> 31,232 B total (<= 32,768 B)
        alignas(16) float s_g[2][16][68];         //  8,704 B
    } u;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2; // 0..1 (16 tokens each -> 32 tokens total)
    const int w_n = wave & 3;  // 0..3 (16 D-cols each -> 64 cols/chunk)
    const int d_blk0 = static_cast<int>(blockIdx.x) * 256;
    const int m_blk = static_cast<int>(blockIdx.y) * 32;
    if (d_blk0 >= D || m_blk >= M) return;

    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_f16);
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);
    const float inv_s = 1.0f / static_cast<float>(S);
    const size_t W = static_cast<size_t>(S) * D;

    {
        const int t_r = tid >> 3;         // 0..31
        const int t_c0 = (tid & 7) << 3;  // 0, 8, ..., 56
        for (int c = t_c0; c < L; c += 64) {
            const uint4 tv = (m_blk + t_r < M)
                ? *reinterpret_cast<const uint4*>(t_u16 + static_cast<size_t>(m_blk + t_r) * L + c)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_t[t_r][c]) = tv;
        }
        lds_sync();
    }

    const int u_r = (tid >> 1) & 63;
    const int u_c8 = (tid & 1) << 3;
    const int u_st0 = tid >> 7;
    const int ep_r = tid >> 4;        // 0..15
    const int ep_c4 = (tid & 15) * 4; // 0, 4, ..., 60

#pragma nounroll
    for (int d_chunk = 0; d_chunk < 4; ++d_chunk) {
        if (d_chunk > 0) lds_sync();
        const int d0 = d_blk0 + d_chunk * 64;
        f32x8 acc[4] = {};

#pragma nounroll
        for (int k16 = 0; k16 < L; k16 += 16) {
            if (u_st0 < S) {
                const uint4 uv = (d0 + u_r < D && k16 + u_c8 < L)
                    ? *reinterpret_cast<const uint4*>(
                        up_u16 + (static_cast<size_t>(u_st0) * D + d0 + u_r) * L + k16 + u_c8
                    )
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&u.s_up[u_st0][u_r][u_c8]) = uv;
            }
            if (2 + u_st0 < S) {
                const uint4 uv = (d0 + u_r < D && k16 + u_c8 < L)
                    ? *reinterpret_cast<const uint4*>(
                        up_u16 + (static_cast<size_t>(2 + u_st0) * D + d0 + u_r) * L + k16 + u_c8
                    )
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&u.s_up[2 + u_st0][u_r][u_c8]) = uv;
            }
            lds_sync();

            const f16x16 ah = load_f16x16_lds(&s_t[w_m * 16 + r16][k16]);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
                    const f16x16 b_st = load_f16x16_lds(&u.s_up[st][w_n * 16 + r16][0]);
#if defined(__AMDGCN__)
                    acc[st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, b_st, acc[st]);
#endif
                }
            }
            lds_sync();
        }

        float nrm_f[4][4] = {};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
                const uint2 nu = *reinterpret_cast<const uint2*>(norm_f16 + static_cast<size_t>(st) * D + d0 + ep_c4);
                nrm_f[st][0] = 1.0f + f16_bits_to_f32(nu.x & 0xFFFFu);
                nrm_f[st][1] = 1.0f + f16_bits_to_f32(nu.x >> 16);
                nrm_f[st][2] = 1.0f + f16_bits_to_f32(nu.y & 0xFFFFu);
                nrm_f[st][3] = 1.0f + f16_bits_to_f32(nu.y >> 16);
            }
        }

#pragma unroll
        for (int mt_pass = 0; mt_pass < 2; ++mt_pass) {
            if (m_blk + mt_pass * 16 >= M) break;
            if (mt_pass > 0) lds_sync();
            const int gm = m_blk + mt_pass * 16 + ep_r;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

            if (w_m == mt_pass) {
                for (int sh_st = 0; sh_st < 2; ++sh_st) {
                    if (sh_st < S) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            u.s_g[sh_st][2 * e + half_lane][w_n * 16 + r16] = 1.0f / (1.0f + expf(-acc[sh_st][e]));
                        }
                    }
                }
            }
            lds_sync();
            if (gm < M) {
                const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
                const float* H_gm = H_m + static_cast<size_t>(gm) * W;
                for (int sh_st = 0; sh_st < 2; ++sh_st) {
                    if (sh_st < S) {
                        const float inv = inv_gm[sh_st];
                        const float4 sig = *reinterpret_cast<const float4*>(&u.s_g[sh_st][ep_r][ep_c4]);
                        if (H_hi_u16) {
                            const uint2 hv = *reinterpret_cast<const uint2*>(
                                H_hi_u16 + (static_cast<size_t>(sh_st) * M + gm) * D + d0 + ep_c4
                            );
                            sum0 += sig.x * f16_bits_to_f32(hv.x & 0xFFFFu) * inv * nrm_f[sh_st][0];
                            sum1 += sig.y * f16_bits_to_f32(hv.x >> 16) * inv * nrm_f[sh_st][1];
                            sum2 += sig.z * f16_bits_to_f32(hv.y & 0xFFFFu) * inv * nrm_f[sh_st][2];
                            sum3 += sig.w * f16_bits_to_f32(hv.y >> 16) * inv * nrm_f[sh_st][3];
                        } else {
                            const float4 hv = *reinterpret_cast<const float4*>(
                                H_gm + static_cast<size_t>(sh_st) * D + d0 + ep_c4
                            );
                            sum0 += sig.x * hv.x * inv * nrm_f[sh_st][0];
                            sum1 += sig.y * hv.y * inv * nrm_f[sh_st][1];
                            sum2 += sig.z * hv.z * inv * nrm_f[sh_st][2];
                            sum3 += sig.w * hv.w * inv * nrm_f[sh_st][3];
                        }
                    }
                }
            }
            if (S > 2) {
                lds_sync();
                if (w_m == mt_pass) {
                    for (int sh_st = 0; sh_st < 2; ++sh_st) {
                        const int st = 2 + sh_st;
                        if (st < S) {
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                u.s_g[sh_st][2 * e + half_lane][w_n * 16 + r16] = 1.0f / (1.0f + expf(-acc[st][e]));
                            }
                        }
                    }
                }
                lds_sync();
                if (gm < M) {
                    const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
                    const float* H_gm = H_m + static_cast<size_t>(gm) * W;
                    for (int sh_st = 0; sh_st < 2; ++sh_st) {
                        const int st = 2 + sh_st;
                        if (st < S) {
                            const float inv = inv_gm[st];
                            const float4 sig = *reinterpret_cast<const float4*>(&u.s_g[sh_st][ep_r][ep_c4]);
                            if (H_hi_u16) {
                                const uint2 hv = *reinterpret_cast<const uint2*>(
                                    H_hi_u16 + (static_cast<size_t>(st) * M + gm) * D + d0 + ep_c4
                                );
                                sum0 += sig.x * f16_bits_to_f32(hv.x & 0xFFFFu) * inv * nrm_f[st][0];
                                sum1 += sig.y * f16_bits_to_f32(hv.x >> 16) * inv * nrm_f[st][1];
                                sum2 += sig.z * f16_bits_to_f32(hv.y & 0xFFFFu) * inv * nrm_f[st][2];
                                sum3 += sig.w * f16_bits_to_f32(hv.y >> 16) * inv * nrm_f[st][3];
                            } else {
                                const float4 hv = *reinterpret_cast<const float4*>(
                                    H_gm + static_cast<size_t>(st) * D + d0 + ep_c4
                                );
                                sum0 += sig.x * hv.x * inv * nrm_f[st][0];
                                sum1 += sig.y * hv.y * inv * nrm_f[st][1];
                                sum2 += sig.z * hv.z * inv * nrm_f[st][2];
                                sum3 += sig.w * hv.w * inv * nrm_f[st][3];
                            }
                        }
                    }
                }
            }
            if (gm < M) {
                const __half h0 = __float2half_rn(sum0 * inv_s);
                const __half h1 = __float2half_rn(sum1 * inv_s);
                const __half h2 = __float2half_rn(sum2 * inv_s);
                const __half h3 = __float2half_rn(sum3 * inv_s);
                const size_t out_off = static_cast<size_t>(gm) * D + d0 + ep_c4;
                if (x_out_f16_opt) {
                    const uint2 pk = make_uint2(
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h0))
                            | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h1)) << 16),
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h2))
                            | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h3)) << 16)
                    );
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(x_out_f16_opt) + out_off) = pk;
                }
                if (x_out_m) {
                    *reinterpret_cast<float4*>(x_out_m + out_off) = make_float4(
                        __half2float(h0), __half2float(h1), __half2float(h2), __half2float(h3)
                    );
                }
            }
        }
    }
}

// Register-pipelined 64-col HC Up + Sigmoid Mix with 2-pass concurrent 32-row FP16 vectorized epilogue (25,600 B LDS, 2 blocks/CU).
// Grid: `(D / 64, M.div_ceil(64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_fb_d64_v3_k(
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t s_t[64][40];      //  5,120 B
            alignas(16) uint16_t s_up[4][64][40];  // 20,480 B -> 25,600 B (2 blocks/CU)
        } gemm;
        alignas(16) uint16_t s_g[4][32][72];       // 18,432 B (16B-aligned rows, zero bank conflicts)
    } u;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2; // 0..1 (32 tokens = 2 M-tiles)
    const int w_n = wave & 3;  // 0..3 (16 D-cols = 1 N-tile)
    const int d0 = static_cast<int>(blockIdx.x) * 64;
    const int m_blk = static_cast<int>(blockIdx.y) * 64;
    if (d0 >= D || m_blk >= M) return;

    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int t_r = tid >> 2;
    const int t_c = (tid & 3) << 3;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_f16);

    auto load_t_k32 = [&](int k32) -> uint4 {
        return (m_blk + t_r < M && k32 + t_c < L)
            ? *reinterpret_cast<const uint4*>(t_u16 + static_cast<size_t>(m_blk + t_r) * L + k32 + t_c)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_up_k32 = [&](int k32, uint4 (&uv)[4]) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            uv[st] = (st < S && d0 + t_r < D && k32 + t_c < L)
                ? *reinterpret_cast<const uint4*>(up_u16 + (static_cast<size_t>(st) * D + d0 + t_r) * L + k32 + t_c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto store_gemm_k32 = [&](const uint4& tv, const uint4 (&uv)[4]) {
        *reinterpret_cast<uint4*>(&u.gemm.s_t[t_r][t_c]) = tv;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
                *reinterpret_cast<uint4*>(&u.gemm.s_up[st][t_r][t_c]) = uv[st];
            }
        }
    };

    if (L > 0) {
        const uint4 cur_t = load_t_k32(0);
        uint4 cur_up[4];
        load_up_k32(0, cur_up);
        store_gemm_k32(cur_t, cur_up);
        lds_sync();
    }

    f32x8 acc[2][4] = {};

#pragma nounroll
    for (int k32 = 0; k32 < L; k32 += 32) {
        const bool has_nxt = (k32 + 32) < L;
        uint4 nxt_t = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_up[4] = {};
        if (has_nxt) {
            nxt_t = load_t_k32(k32 + 32);
            load_up_k32(k32 + 32, nxt_up);
        }

#pragma unroll
        for (int k_sub = 0; k_sub < 32; k_sub += 16) {
            const f16x16 ah0 = load_f16x16_lds(&u.gemm.s_t[w_m * 32 +  0 + r16][k_sub]);
            const f16x16 ah1 = load_f16x16_lds(&u.gemm.s_t[w_m * 32 + 16 + r16][k_sub]);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
                    const f16x16 b_st = load_f16x16_lds(&u.gemm.s_up[st][w_n * 16 + r16][k_sub]);
#if defined(__AMDGCN__)
                    acc[0][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b_st, acc[0][st]);
                    acc[1][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b_st, acc[1][st]);
#endif
                }
            }
        }
        if (has_nxt) {
            lds_sync();
            store_gemm_k32(nxt_t, nxt_up);
            lds_sync();
        }
    }

    const int ep_r = tid >> 3;        // 0..31 (0..15 -> w_m=0, 16..31 -> w_m=1)
    const int ep_c8 = (tid & 7) << 3; // 0, 8, ..., 56
    const float inv_s = 1.0f / static_cast<float>(S);
    float nrm_f[4][8] = {};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (st < S) {
            const uint4 nu = *reinterpret_cast<const uint4*>(norm_f16 + static_cast<size_t>(st) * D + d0 + ep_c8);
            const uint32_t nw[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                nrm_f[st][2 * wi + 0] = (1.0f + f16_bits_to_f32(nw[wi] & 0xFFFFu)) * inv_s;
                nrm_f[st][2 * wi + 1] = (1.0f + f16_bits_to_f32(nw[wi] >> 16)) * inv_s;
            }
        }
    }
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        lds_sync();
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float g = acc[mt][st][e];
                    const __half gh = __float2half_rn(__fdividef(1.0f, 1.0f + __expf(-g)));
                    u.s_g[st][w_m * 16 + 2 * e + half_lane][w_n * 16 + r16] =
                        *reinterpret_cast<const uint16_t*>(&gh);
                }
            }
        }
        lds_sync();

        const int gm = m_blk + (ep_r >> 4) * 32 + mt * 16 + (ep_r & 15);
        if (gm < M) {
            const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
            const float* H_gm = H_m + static_cast<size_t>(gm) * W;
            float sum[8] = {};
            if (H_hi_u16) {
                uint4 hv_s[4];
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    if (st < S) {
                        hv_s[st] = load_nt_u32x4_pf(H_hi_u16 + (static_cast<size_t>(st) * M + gm) * D + d0 + ep_c8);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    if (st < S) {
                        const float inv = inv_gm[st];
                        const uint4 sg_u = *reinterpret_cast<const uint4*>(&u.s_g[st][ep_r][ep_c8]);
                        const uint32_t sg_w[4] = {sg_u.x, sg_u.y, sg_u.z, sg_u.w};
                        const uint32_t hv_w[4] = {hv_s[st].x, hv_s[st].y, hv_s[st].z, hv_s[st].w};
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const float sig0 = f16_bits_to_f32(sg_w[wi] & 0xFFFFu) * inv;
                            const float sig1 = f16_bits_to_f32(sg_w[wi] >> 16) * inv;
                            sum[2 * wi + 0] += sig0 * f16_bits_to_f32(hv_w[wi] & 0xFFFFu) * nrm_f[st][2 * wi + 0];
                            sum[2 * wi + 1] += sig1 * f16_bits_to_f32(hv_w[wi] >> 16) * nrm_f[st][2 * wi + 1];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    if (st < S) {
                        const float inv = inv_gm[st];
                        const uint4 sg_u = *reinterpret_cast<const uint4*>(&u.s_g[st][ep_r][ep_c8]);
                        const uint32_t sg_w[4] = {sg_u.x, sg_u.y, sg_u.z, sg_u.w};
                        const float4 hv0 = *reinterpret_cast<const float4*>(H_gm + static_cast<size_t>(st) * D + d0 + ep_c8 + 0);
                        const float4 hv1 = *reinterpret_cast<const float4*>(H_gm + static_cast<size_t>(st) * D + d0 + ep_c8 + 4);
                        const float hv_a[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const float sig0 = f16_bits_to_f32(sg_w[wi] & 0xFFFFu) * inv;
                            const float sig1 = f16_bits_to_f32(sg_w[wi] >> 16) * inv;
                            sum[2 * wi + 0] += sig0 * hv_a[2 * wi + 0] * nrm_f[st][2 * wi + 0];
                            sum[2 * wi + 1] += sig1 * hv_a[2 * wi + 1] * nrm_f[st][2 * wi + 1];
                        }
                    }
                }
            }
            uint32_t pk_w[4];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const __half2 h01 = __halves2half2(
                    __float2half_rn(sum[2 * wi + 0]),
                    __float2half_rn(sum[2 * wi + 1])
                );
                pk_w[wi] = *reinterpret_cast<const uint32_t*>(&h01);
            }
            const size_t out_off = static_cast<size_t>(gm) * D + d0 + ep_c8;
            if (x_out_f16_opt) {
                store_nt_u32x4_pf(
                    reinterpret_cast<uint16_t*>(x_out_f16_opt) + out_off,
                    make_uint4(pk_w[0], pk_w[1], pk_w[2], pk_w[3])
                );
            }
            if (x_out_m) {
                *reinterpret_cast<float4*>(x_out_m + out_off + 0) = make_float4(
                    f16_bits_to_f32(pk_w[0] & 0xFFFFu), f16_bits_to_f32(pk_w[0] >> 16),
                    f16_bits_to_f32(pk_w[1] & 0xFFFFu), f16_bits_to_f32(pk_w[1] >> 16)
                );
                *reinterpret_cast<float4*>(x_out_m + out_off + 4) = make_float4(
                    f16_bits_to_f32(pk_w[2] & 0xFFFFu), f16_bits_to_f32(pk_w[2] >> 16),
                    f16_bits_to_f32(pk_w[3] & 0xFFFFu), f16_bits_to_f32(pk_w[3] >> 16)
                );
            }
        }
    }
}

// 2D L2-swizzled, true double-buffered k16 HC Up + Sigmoid Mix (30,720 B LDS <= 32 KiB -> 2 blocks/CU, 1 barrier/k16).
// Grid: `((D / 64) * M.div_ceil(64), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void hc_up_mix_fb_d64_v4_k(
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t s_t[2][64][24];      //  6,144 B
            alignas(16) uint16_t s_up[2][4][64][24];  // 24,576 B -> 30,720 B (2 blocks/CU)
        } gemm;
        alignas(16) uint16_t s_g[4][32][72];          // 18,432 B
    } u;

    const int n_d = D >> 6;
    const int n_m = (M + 63) >> 6;
    const int lin = static_cast<int>(blockIdx.x);
    if (lin >= n_d * n_m) return;

    constexpr int kSwM = 8;
    constexpr int kSwD = 8;
    const int mg = lin / (kSwM * n_d);
    const int rem_m = lin - mg * (kSwM * n_d);
    const int m_rows_in_grp = ((mg + 1) * kSwM <= n_m) ? kSwM : (n_m - mg * kSwM);
    const int dg = rem_m / (m_rows_in_grp * kSwD);
    const int rem_d = rem_m - dg * (m_rows_in_grp * kSwD);
    const int d_cols_in_grp = ((dg + 1) * kSwD <= n_d) ? kSwD : (n_d - dg * kSwD);
    const int m_local = rem_d / d_cols_in_grp;
    const int d_local = rem_d - m_local * d_cols_in_grp;
    const int d0 = (dg * kSwD + d_local) * 64;
    const int m_blk = (mg * kSwM + m_local) * 64;
    if (d0 >= D || m_blk >= M) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2; // 0..1 (32 tokens)
    const int w_n = wave & 3;  // 0..3 (16 D-cols)
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;

    const bool load_t = (tid < 128);
    const int t_r = tid >> 1;
    const int t_c = (tid & 1) << 3;
    const int st_lo = tid >> 7;
    const int st_hi = 2 + st_lo;
    const int u_r = (tid >> 1) & 63;
    const int u_c = (tid & 1) << 3;
    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_f16);

    auto load_k16 = [&](int k16, uint4& tv, uint4& uv0, uint4& uv1) {
        tv = (load_t && m_blk + t_r < M && k16 + t_c < L)
            ? *reinterpret_cast<const uint4*>(t_u16 + static_cast<size_t>(m_blk + t_r) * L + k16 + t_c)
            : make_uint4(0u, 0u, 0u, 0u);
        uv0 = (st_lo < S && d0 + u_r < D && k16 + u_c < L)
            ? *reinterpret_cast<const uint4*>(up_u16 + (static_cast<size_t>(st_lo) * D + d0 + u_r) * L + k16 + u_c)
            : make_uint4(0u, 0u, 0u, 0u);
        uv1 = (st_hi < S && d0 + u_r < D && k16 + u_c < L)
            ? *reinterpret_cast<const uint4*>(up_u16 + (static_cast<size_t>(st_hi) * D + d0 + u_r) * L + k16 + u_c)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_k16 = [&](int buf, const uint4& tv, const uint4& uv0, const uint4& uv1) {
        if (load_t) {
            *reinterpret_cast<uint4*>(&u.gemm.s_t[buf][t_r][t_c]) = tv;
        }
        if (st_lo < S) {
            *reinterpret_cast<uint4*>(&u.gemm.s_up[buf][st_lo][u_r][u_c]) = uv0;
        }
        if (st_hi < S) {
            *reinterpret_cast<uint4*>(&u.gemm.s_up[buf][st_hi][u_r][u_c]) = uv1;
        }
    };

    if (L > 0) {
        uint4 tv0, uv0, uv1;
        load_k16(0, tv0, uv0, uv1);
        store_k16(0, tv0, uv0, uv1);
        lds_sync();
    }

    f32x8 acc[2][4] = {};

#pragma nounroll
    for (int k16 = 0; k16 < L; k16 += 16) {
        const int cur = (k16 >> 4) & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k16 + 16) < L;
        uint4 nxt_tv = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_uv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_uv1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_nxt) {
            load_k16(k16 + 16, nxt_tv, nxt_uv0, nxt_uv1);
        }

        const f16x16 ah0 = load_f16x16_lds(&u.gemm.s_t[cur][w_m * 32 +  0 + r16][0]);
        const f16x16 ah1 = load_f16x16_lds(&u.gemm.s_t[cur][w_m * 32 + 16 + r16][0]);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
                const f16x16 b_st = load_f16x16_lds(&u.gemm.s_up[cur][st][w_n * 16 + r16][0]);
#if defined(__AMDGCN__)
                acc[0][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b_st, acc[0][st]);
                acc[1][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b_st, acc[1][st]);
#endif
            }
        }
        if (has_nxt) {
            store_k16(nxt, nxt_tv, nxt_uv0, nxt_uv1);
            lds_sync();
        }
    }

    const int ep_r = tid >> 3;        // 0..31
    const int ep_c8 = (tid & 7) << 3; // 0, 8, ..., 56
    const float inv_s = 1.0f / static_cast<float>(S);
    float nrm_f[4][8] = {};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (st < S) {
            const uint4 nu = *reinterpret_cast<const uint4*>(norm_f16 + static_cast<size_t>(st) * D + d0 + ep_c8);
            const uint32_t nw[4] = {nu.x, nu.y, nu.z, nu.w};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                nrm_f[st][2 * wi + 0] = (1.0f + f16_bits_to_f32(nw[wi] & 0xFFFFu)) * inv_s;
                nrm_f[st][2 * wi + 1] = (1.0f + f16_bits_to_f32(nw[wi] >> 16)) * inv_s;
            }
        }
    }
    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        lds_sync();
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float g = acc[mt][st][e];
                    const __half gh = __float2half_rn(__builtin_amdgcn_rcpf(1.0f + __expf(-g)));
                    u.s_g[st][w_m * 16 + 2 * e + half_lane][w_n * 16 + r16] =
                        *reinterpret_cast<const uint16_t*>(&gh);
                }
            }
        }
        lds_sync();

        const int gm = m_blk + (ep_r >> 4) * 32 + mt * 16 + (ep_r & 15);
        if (gm < M) {
            const float* inv_gm = hc_inv + static_cast<size_t>(gm) * S;
            const float* H_gm = H_m + static_cast<size_t>(gm) * W;
            float sum[8] = {};
            if (H_hi_u16) {
                uint4 hv_s[4];
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    if (st < S) {
                        hv_s[st] = *reinterpret_cast<const uint4*>(H_hi_u16 + (static_cast<size_t>(st) * M + gm) * D + d0 + ep_c8);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    if (st < S) {
                        const float inv = inv_gm[st];
                        const uint4 sg_u = *reinterpret_cast<const uint4*>(&u.s_g[st][ep_r][ep_c8]);
                        const uint32_t sg_w[4] = {sg_u.x, sg_u.y, sg_u.z, sg_u.w};
                        const uint32_t hv_w[4] = {hv_s[st].x, hv_s[st].y, hv_s[st].z, hv_s[st].w};
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const float sig0 = f16_bits_to_f32(sg_w[wi] & 0xFFFFu) * inv;
                            const float sig1 = f16_bits_to_f32(sg_w[wi] >> 16) * inv;
                            sum[2 * wi + 0] += sig0 * f16_bits_to_f32(hv_w[wi] & 0xFFFFu) * nrm_f[st][2 * wi + 0];
                            sum[2 * wi + 1] += sig1 * f16_bits_to_f32(hv_w[wi] >> 16) * nrm_f[st][2 * wi + 1];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    if (st < S) {
                        const float inv = inv_gm[st];
                        const uint4 sg_u = *reinterpret_cast<const uint4*>(&u.s_g[st][ep_r][ep_c8]);
                        const uint32_t sg_w[4] = {sg_u.x, sg_u.y, sg_u.z, sg_u.w};
                        const float4 hv0 = *reinterpret_cast<const float4*>(H_gm + static_cast<size_t>(st) * D + d0 + ep_c8 + 0);
                        const float4 hv1 = *reinterpret_cast<const float4*>(H_gm + static_cast<size_t>(st) * D + d0 + ep_c8 + 4);
                        const float hv_a[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi) {
                            const float sig0 = f16_bits_to_f32(sg_w[wi] & 0xFFFFu) * inv;
                            const float sig1 = f16_bits_to_f32(sg_w[wi] >> 16) * inv;
                            sum[2 * wi + 0] += sig0 * hv_a[2 * wi + 0] * nrm_f[st][2 * wi + 0];
                            sum[2 * wi + 1] += sig1 * hv_a[2 * wi + 1] * nrm_f[st][2 * wi + 1];
                        }
                    }
                }
            }
            uint32_t pk_w[4];
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const __half2 h01 = __halves2half2(
                    __float2half_rn(sum[2 * wi + 0]),
                    __float2half_rn(sum[2 * wi + 1])
                );
                pk_w[wi] = *reinterpret_cast<const uint32_t*>(&h01);
            }
            const size_t out_off = static_cast<size_t>(gm) * D + d0 + ep_c8;
            if (x_out_f16_opt) {
                *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(x_out_f16_opt) + out_off) =
                    make_uint4(pk_w[0], pk_w[1], pk_w[2], pk_w[3]);
            }
            if (x_out_m) {
                *reinterpret_cast<float4*>(x_out_m + out_off + 0) = make_float4(
                    f16_bits_to_f32(pk_w[0] & 0xFFFFu), f16_bits_to_f32(pk_w[0] >> 16),
                    f16_bits_to_f32(pk_w[1] & 0xFFFFu), f16_bits_to_f32(pk_w[1] >> 16)
                );
                *reinterpret_cast<float4*>(x_out_m + out_off + 4) = make_float4(
                    f16_bits_to_f32(pk_w[2] & 0xFFFFu), f16_bits_to_f32(pk_w[2] >> 16),
                    f16_bits_to_f32(pk_w[3] & 0xFFFFu), f16_bits_to_f32(pk_w[3] >> 16)
                );
            }
        }
    }
}

// Zero-LDS RT=2 PrefillHcMixHiKernel port: 256 rows x 16 D-cols per block, 0 barriers, row-major up_f16 [S, D, L].
// Grid: `(D / 16, M.div_ceil(256), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hc_up_mix_hi_rt2_k(
    const __half* __restrict__ up_f16,
    const uint16_t* __restrict__ norm_f16,
    const __half* __restrict__ t_f16,
    const float* __restrict__ hc_inv,
    const float* __restrict__ H_m,
    float* __restrict__ x_out_m,
    __half* __restrict__ x_out_f16_opt,
    int D,
    int L,
    int S,
    int M,
    const __half* __restrict__ H_hi_f16_sm_opt
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int rb = static_cast<int>(blockIdx.y) * 256 + wave * 32;
    const int d = static_cast<int>(blockIdx.x) * 16 + r16;
    if (rb >= M || d >= D) return;

    const uint16_t* t_u16 = reinterpret_cast<const uint16_t*>(t_f16);
    const uint16_t* up_u16 = reinterpret_cast<const uint16_t*>(up_f16);

    f32x8 hi[2][4] = {};
#pragma unroll 2
    for (int k = 0; k < L; k += 16) {
        const int r0 = rb + r16;
        const int r1 = rb + 16 + r16;
        const f16x16 ah0 = (r0 < M) ? load_f16x16_lds(t_u16 + static_cast<size_t>(r0) * L + k) : f16x16{};
        const f16x16 ah1 = (r1 < M) ? load_f16x16_lds(t_u16 + static_cast<size_t>(r1) * L + k) : f16x16{};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st < S) {
                const f16x16 b = load_f16x16_lds(up_u16 + (static_cast<size_t>(st) * D + d) * L + k);
#if defined(__AMDGCN__)
                hi[0][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, b, hi[0][st]);
                hi[1][st] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, b, hi[1][st]);
#endif
            }
        }
    }

    const float inv_s = 1.0f / static_cast<float>(S);
    float w[4] = {};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (st < S) {
            w[st] = (1.0f + f16_bits_to_f32(norm_f16[static_cast<size_t>(st) * D + d])) * inv_s;
        }
    }

    const size_t W = static_cast<size_t>(S) * D;
    const uint16_t* H_hi_u16 = reinterpret_cast<const uint16_t*>(H_hi_f16_sm_opt);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r0 = rb + i * 16;
        if (r0 >= M) break;
        float hv[8][4];
#pragma unroll
        for (int z = 0; z < 8; ++z) {
            const int r = r0 + 2 * z + half_lane;
            const int rm = (r < M) ? r : (M - 1);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
                    hv[z][st] = H_hi_u16
                        ? f16_bits_to_f32(H_hi_u16[(static_cast<size_t>(st) * M + rm) * D + d])
                        : H_m[(static_cast<size_t>(rm) * W) + static_cast<size_t>(st) * D + d];
                }
            }
        }
#pragma unroll
        for (int z = 0; z < 8; ++z) {
            const int r = r0 + 2 * z + half_lane;
            if (r >= M) continue;
            const float* inv_r = hc_inv + static_cast<size_t>(r) * S;
            float sum = 0.0f;
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < S) {
                    const float sig = 1.0f / (1.0f + __expf(-hi[i][st][z]));
                    sum += sig * hv[z][st] * inv_r[st] * w[st];
                }
            }
            const __half hh = __float2half_rn(sum);
            const size_t out_idx = static_cast<size_t>(r) * D + d;
            if (x_out_m) {
                x_out_m[out_idx] = __half2float(hh);
            }
            if (x_out_f16_opt) {
                reinterpret_cast<uint16_t*>(x_out_f16_opt)[out_idx] = *reinterpret_cast<const uint16_t*>(&hh);
            }
        }
    }
}

// Merge contiguous expert work tiles (from 96-tile sort) up to 192 rows so 192-tile Down can consume them directly.
extern "C" __global__ __launch_bounds__(1)
void moe_merge_tiles_96_to_192_k(
    const MoeWorkTile* __restrict__ tiles_in,
    const int* __restrict__ n_in,
    MoeWorkTile* __restrict__ tiles_out,
    int* __restrict__ n_out
) {
    const int n = n_in[0];
    int out_cnt = 0;
    int i = 0;
    while (i < n) {
        MoeWorkTile cur = tiles_in[i];
        int j = i + 1;
        while (j < n) {
            const MoeWorkTile nxt = tiles_in[j];
            if (nxt.expert_id == cur.expert_id
                && nxt.start == (cur.start + cur.count)
                && (cur.count + nxt.count) <= 192) {
                cur.count += nxt.count;
                ++j;
            } else {
                break;
            }
        }
        tiles_out[out_cnt++] = cur;
        i = j;
    }
    n_out[0] = out_cnt;
}

// Fused-WHT M_TILE=96 N_TILE=128 K_TILE=128 EXL3 K4/Mul1 MoE Gate reading x_f16[sorted_toks] directly -> moe_gate_f16 (31,104 B LDS, 2 blk/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_96_k128_wht_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ x_f16,             // [B, hidden]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,            // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ int s_tok[96];                    //    384 B
    __shared__ union {
        struct {
            alignas(16) uint16_t a[96][128];     // 24,576 B (XOR-swizzled: ks ^ (row & 7))
            alignas(16) uint16_t b[128][24];     //  6,144 B -> Total = 31,104 B (<= 32,768 B)
        } gemm;
        float ep[32][132];                       // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 96) {
        s_tok[tid] = (tid < wt.count) ? sorted_toks[wt.start + tid] : -1;
    }
    lds_sync();

    const int wave = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int w_m = wave >> 2;   // 0..1 (48 rows = 3 M-tiles)
    const int w_n = wave & 3;    // 0..3 (32 cols = 2 N-tiles)
    const int r16 = lane & 15;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_suh = exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    constexpr float kNorm = 0.088388347648f;

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = g_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    const bool active_ms[3] = {
        w_m * 48 +  0 < wt.count,
        w_m * 48 + 16 < wt.count,
        w_m * 48 + 32 < wt.count,
    };
    f32x8 acc[3][2] = {};
    const int a_ks = lane >> 2;          // 0..7
    const int a_in16 = (lane & 3) << 2;  // 0, 4, 8, 12

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        lds_sync();
        const uint2 su_u = g_suh ? *reinterpret_cast<const uint2*>(g_suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float su_f[4] = {
            f16_bits_to_f32(su_u.x & 0xFFFFu), f16_bits_to_f32(su_u.x >> 16),
            f16_bits_to_f32(su_u.y & 0xFFFFu), f16_bits_to_f32(su_u.y >> 16)
        };
#pragma nounroll
        for (int p = 0; p < 12; ++p) {
            const int r = p * 8 + wave;
            uint2 pk = make_uint2(0u, 0u);
            if (r < wt.count) {
                const int tok = s_tok[r];
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + lane * 4);
                float v[4] = {
                    f16_bits_to_f32(xv.x & 0xFFFFu) * su_f[0],
                    f16_bits_to_f32(xv.x >> 16) * su_f[1],
                    f16_bits_to_f32(xv.y & 0xFFFFu) * su_f[2],
                    f16_bits_to_f32(xv.y >> 16) * su_f[3]
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            const int sw_c = (a_ks ^ (r & 7)) * 16 + a_in16;
            *reinterpret_cast<uint2*>(&s.gemm.a[r][sw_c]) = pk;
        }
        const uint32_t a0 = static_cast<uint32_t>(k128 >> 4);
        {
            uint32_t w0 = 0u, w1 = 0u;
            load_w_pair(a0, w0, w1);
            decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, &s.gemm.b[wave * 16], 0);
        }
        lds_sync();

#pragma nounroll
        for (int sub = 0; sub < 8; ++sub) {
            const bool has_nxt = (sub + 1) < 8;
            uint32_t nw0 = 0u, nw1 = 0u;
            if (has_nxt) load_w_pair(a0 + static_cast<uint32_t>(sub + 1), nw0, nw1);

            const int r0_a = w_m * 48 + 0 + r16;
            const int r1_a = w_m * 48 + 16 + r16;
            const int r2_a = w_m * 48 + 32 + r16;
            const f16x16 af0 = active_ms[0] ? load_f16x16_lds(&s.gemm.a[r0_a][(sub ^ (r0_a & 7)) * 16]) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_f16x16_lds(&s.gemm.a[r1_a][(sub ^ (r1_a & 7)) * 16]) : f16x16{};
            const f16x16 af2 = active_ms[2] ? load_f16x16_lds(&s.gemm.a[r2_a][(sub ^ (r2_a & 7)) * 16]) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.gemm.b[w_n * 32 + ct * 16 + r16][0]);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
                if (active_ms[2]) acc[2][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf, acc[2][ct]);
#endif
            }
            if (has_nxt) {
                lds_sync();
                decode_exl3_k4_mul1_regs_to_lds<24>(nw0, nw1, lane, &s.gemm.b[wave * 16], 0);
                lds_sync();
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        if (rt * 16 >= wt.count) break;
        lds_sync();
        const int ep_r0 = w_m * 16;
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s.ep[ep_r0 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = acc[rt][ct][e];
            }
        }
        lds_sync();
        for (int pass = 0; pass < 4; ++pass) {
            const int r = pass * 8 + wave;
            const int m_loc = (r < 16) ? (rt * 16 + r) : (48 + rt * 16 + (r - 16));
            if (m_loc < wt.count) {
                const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {gp.x, gp.y, gp.z, gp.w};
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(
                    __float2half_rn(v[0] * kNorm * gs[0]),
                    __float2half_rn(v[1] * kNorm * gs[1])
                );
                const __half2 h23 = __halves2half2(
                    __float2half_rn(v[2] * kNorm * gs[2]),
                    __float2half_rn(v[3] * kNorm * gs[3])
                );
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt.start + m_loc) * inter + out_off
                ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
    }
}

// Fused-WHT M_TILE=96 N_TILE=128 K_TILE=128 EXL3 K4/Mul1 MoE Up+SwiGLU+WHT128 reading x_f16[sorted_toks] directly -> mid_xh_sorted (31,104 B LDS, 2 blk/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_96_k128_wht_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_f16,             // [B, hidden]
    const __half* __restrict__ moe_gate_f16,      // [total_routed, inter]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,           // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ int s_tok[96];                    //    384 B
    __shared__ union {
        struct {
            alignas(16) uint16_t a[96][128];     // 24,576 B
            alignas(16) uint16_t b[128][24];     //  6,144 B -> Total = 31,104 B (<= 32,768 B)
        } gemm;
        float ep[32][132];                       // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 96) {
        s_tok[tid] = (tid < wt.count) ? sorted_toks[wt.start + tid] : -1;
    }
    lds_sync();

    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_suh = exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    constexpr float kNorm = 0.088388347648f;

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = u_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    const bool active_ms[3] = {
        w_m * 48 +  0 < wt.count,
        w_m * 48 + 16 < wt.count,
        w_m * 48 + 32 < wt.count,
    };
    f32x8 acc[3][2] = {};
    const int a_ks = lane >> 2;
    const int a_in16 = (lane & 3) << 2;

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        lds_sync();
        const uint2 su_u = u_suh ? *reinterpret_cast<const uint2*>(u_suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const float su_f[4] = {
            f16_bits_to_f32(su_u.x & 0xFFFFu), f16_bits_to_f32(su_u.x >> 16),
            f16_bits_to_f32(su_u.y & 0xFFFFu), f16_bits_to_f32(su_u.y >> 16)
        };
#pragma nounroll
        for (int p = 0; p < 12; ++p) {
            const int r = p * 8 + wave;
            uint2 pk = make_uint2(0u, 0u);
            if (r < wt.count) {
                const int tok = s_tok[r];
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + lane * 4);
                float v[4] = {
                    f16_bits_to_f32(xv.x & 0xFFFFu) * su_f[0],
                    f16_bits_to_f32(xv.x >> 16) * su_f[1],
                    f16_bits_to_f32(xv.y & 0xFFFFu) * su_f[2],
                    f16_bits_to_f32(xv.y >> 16) * su_f[3]
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            const int sw_c = (a_ks ^ (r & 7)) * 16 + a_in16;
            *reinterpret_cast<uint2*>(&s.gemm.a[r][sw_c]) = pk;
        }
        const uint32_t a0 = static_cast<uint32_t>(k128 >> 4);
        {
            uint32_t w0 = 0u, w1 = 0u;
            load_w_pair(a0, w0, w1);
            decode_exl3_k4_mul1_regs_to_lds<24>(w0, w1, lane, &s.gemm.b[wave * 16], 0);
        }
        lds_sync();

#pragma nounroll
        for (int sub = 0; sub < 8; ++sub) {
            const bool has_nxt = (sub + 1) < 8;
            uint32_t nw0 = 0u, nw1 = 0u;
            if (has_nxt) load_w_pair(a0 + static_cast<uint32_t>(sub + 1), nw0, nw1);

            const int r0_a = w_m * 48 + 0 + r16;
            const int r1_a = w_m * 48 + 16 + r16;
            const int r2_a = w_m * 48 + 32 + r16;
            const f16x16 af0 = active_ms[0] ? load_f16x16_lds(&s.gemm.a[r0_a][(sub ^ (r0_a & 7)) * 16]) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_f16x16_lds(&s.gemm.a[r1_a][(sub ^ (r1_a & 7)) * 16]) : f16x16{};
            const f16x16 af2 = active_ms[2] ? load_f16x16_lds(&s.gemm.a[r2_a][(sub ^ (r2_a & 7)) * 16]) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                const f16x16 bf = load_f16x16_lds(&s.gemm.b[w_n * 32 + ct * 16 + r16][0]);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
                if (active_ms[2]) acc[2][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf, acc[2][ct]);
#endif
            }
            if (has_nxt) {
                lds_sync();
                decode_exl3_k4_mul1_regs_to_lds<24>(nw0, nw1, lane, &s.gemm.b[wave * 16], 0);
                lds_sync();
            }
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        if (rt * 16 >= wt.count) break;
        lds_sync();
        const int ep_r0 = w_m * 16;
#pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s.ep[ep_r0 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = acc[rt][ct][e];
            }
        }
        lds_sync();
        for (int pass = 0; pass < 4; ++pass) {
            const int r = pass * 8 + wave;
            const int m_loc = (r < 16) ? (rt * 16 + r) : (48 + rt * 16 + (r - 16));
            if (m_loc < wt.count) {
                const size_t row_off = static_cast<size_t>(wt.start + m_loc) * inter + out_off;
                const uint2 gp = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(moe_gate_f16) + row_off);
                const float gvals[4] = {
                    f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                    f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                };
                const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float uv[4] = {up.x, up.y, up.z, up.w};
                wht128_wave32(uv);
                float mid[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gv = gvals[i];
                    const float uval = uv[i] * kNorm * us[i];
                    const float act = (gv / (1.0f + expf(-gv))) * uval;
                    const float a16 = __half2float(__float2half_rn(act));
                    mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                }
                wht128_wave32(mid);
                const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + row_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)
                );
            }
        }
    }
}

// Dual-double-buffered K4/Mul1 M_TILE=128 N_TILE=128 K_TILE=32 Grouped MoE Gate (32,768 B LDS, 2 blk/CU, 1 barrier/K32).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_128_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_row,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[2][128][32]; // 16,384 B
            alignas(16) uint16_t b[2][128][32]; // 16,384 B -> Total = 32,768 B (2 blk/CU)
        } gemm;
        float ep[32][132];                      // 16,896 B
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_g_row);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = g_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1) {
        a0 = (a_r < wt.count && k_off + a_c8 < static_cast<size_t>(hidden))
            ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(wt.start + a_r) * hidden + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        a1 = (64 + a_r < wt.count && k_off + a_c8 < static_cast<size_t>(hidden))
            ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(wt.start + 64 + a_r) * hidden + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a_k32 = [&](int dst_buf, const uint4& a0, const uint4& a1) {
        *reinterpret_cast<uint4*>(&s.gemm.a[dst_buf][a_r][a_c8 ^ a_sh0]) = a0;
        *reinterpret_cast<uint4*>(&s.gemm.a[dst_buf][64 + a_r][a_c8 ^ a_sh1]) = a1;
    };

    if (a_tiles > 0u) {
        uint4 a0_0, a1_0;
        prefetch_a_k32(0ull, a0_0, a1_0);
        uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
        load_w_pair(0u, w0_0, w1_0);
        if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
        store_a_k32(0, a0_0, a1_0);
        decode_exl3_k4_mul1_regs_to_lds_swiz32(w0_0, w1_0, lane, &s.gemm.b[0][wave * 16], 0);
        if (1u < a_tiles) {
            decode_exl3_k4_mul1_regs_to_lds_swiz32(w0_1, w1_1, lane, &s.gemm.b[0][wave * 16], 16);
        }
        lds_sync();
    }

    const bool active_ms[2] = {
        w_m * 16 < wt.count,
        64 + w_m * 16 < wt.count,
    };
    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0;
        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (has_nxt0) {
            prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1);
            load_w_pair(a + 2u, nw0_0, nw1_0);
        }
        if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);

        {
            const f16x16 af0 = active_ms[0] ? load_swiz32_lds(s.gemm.a[buf], 0 + w_m * 16 + r16, 0) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_swiz32_lds(s.gemm.a[buf], 64 + w_m * 16 + r16, 0) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_swiz32_lds(s.gemm.b[buf], w_n * 64 + ct * 16 + r16, 0);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
#endif
            }
        }
        if (has_nxt0) {
            store_a_k32(nxt, na0, na1);
            decode_exl3_k4_mul1_regs_to_lds_swiz32(nw0_0, nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            const f16x16 af0 = active_ms[0] ? load_swiz32_lds(s.gemm.a[buf], 0 + w_m * 16 + r16, 16) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_swiz32_lds(s.gemm.a[buf], 64 + w_m * 16 + r16, 16) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_swiz32_lds(s.gemm.b[buf], w_n * 64 + ct * 16 + r16, 16);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
#endif
            }
            if (has_nxt1) {
                decode_exl3_k4_mul1_regs_to_lds_swiz32(nw0_1, nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
            }
        }
        if (has_nxt0) {
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {gp.x, gp.y, gp.z, gp.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(v[0] * kNorm * gs[0]),
                            __float2half_rn(v[1] * kNorm * gs[1])
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(v[2] * kNorm * gs[2]),
                            __float2half_rn(v[3] * kNorm * gs[3])
                        );
                        *reinterpret_cast<uint2*>(
                            reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                        ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    }
                }
            }
        }
    }
}

// Dual-double-buffered K4/Mul1 M_TILE=128 N_TILE=128 K_TILE=32 Grouped MoE Up+SwiGLU+WHT128 (32,768 B LDS, 2 blk/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_128_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_row,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[2][128][32]; // 16,384 B
            alignas(16) uint16_t b[2][128][32]; // 16,384 B -> Total = 32,768 B (2 blk/CU)
        } gemm;
        float ep[32][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* xh_u16 = reinterpret_cast<const uint16_t*>(moe_xh_u_row);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = u_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1) {
        a0 = (a_r < wt.count && k_off + a_c8 < static_cast<size_t>(hidden))
            ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(wt.start + a_r) * hidden + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        a1 = (64 + a_r < wt.count && k_off + a_c8 < static_cast<size_t>(hidden))
            ? *reinterpret_cast<const uint4*>(xh_u16 + static_cast<size_t>(wt.start + 64 + a_r) * hidden + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a_k32 = [&](int dst_buf, const uint4& a0, const uint4& a1) {
        *reinterpret_cast<uint4*>(&s.gemm.a[dst_buf][a_r][a_c8 ^ a_sh0]) = a0;
        *reinterpret_cast<uint4*>(&s.gemm.a[dst_buf][64 + a_r][a_c8 ^ a_sh1]) = a1;
    };

    if (a_tiles > 0u) {
        uint4 a0_0, a1_0;
        prefetch_a_k32(0ull, a0_0, a1_0);
        uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
        load_w_pair(0u, w0_0, w1_0);
        if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
        store_a_k32(0, a0_0, a1_0);
        decode_exl3_k4_mul1_regs_to_lds_swiz32(w0_0, w1_0, lane, &s.gemm.b[0][wave * 16], 0);
        if (1u < a_tiles) {
            decode_exl3_k4_mul1_regs_to_lds_swiz32(w0_1, w1_1, lane, &s.gemm.b[0][wave * 16], 16);
        }
        lds_sync();
    }

    const bool active_ms[2] = {
        w_m * 16 < wt.count,
        64 + w_m * 16 < wt.count,
    };
    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0;
        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (has_nxt0) {
            prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1);
            load_w_pair(a + 2u, nw0_0, nw1_0);
        }
        if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);

        {
            const f16x16 af0 = active_ms[0] ? load_swiz32_lds(s.gemm.a[buf], 0 + w_m * 16 + r16, 0) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_swiz32_lds(s.gemm.a[buf], 64 + w_m * 16 + r16, 0) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_swiz32_lds(s.gemm.b[buf], w_n * 64 + ct * 16 + r16, 0);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
#endif
            }
        }
        if (has_nxt0) {
            store_a_k32(nxt, na0, na1);
            decode_exl3_k4_mul1_regs_to_lds_swiz32(nw0_0, nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            const f16x16 af0 = active_ms[0] ? load_swiz32_lds(s.gemm.a[buf], 0 + w_m * 16 + r16, 16) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_swiz32_lds(s.gemm.a[buf], 64 + w_m * 16 + r16, 16) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_swiz32_lds(s.gemm.b[buf], w_n * 64 + ct * 16 + r16, 16);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
#endif
            }
            if (has_nxt1) {
                decode_exl3_k4_mul1_regs_to_lds_swiz32(nw0_1, nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
            }
        }
        if (has_nxt0) {
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const size_t row_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                        const uint2 gp = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(moe_gate_f16) + row_off);
                        const float gvals[4] = {
                            f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                            f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                        };
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gv = gvals[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gv / (1.0f + __expf(-gv))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + row_off) = make_uint2(
                            *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)
                        );
                    }
                }
            }
        }
    }
}

// Dual-double-buffered K4/Mul1 M_TILE=128 N_TILE=128 K_TILE=32 Grouped MoE Down (32,768 B LDS, 2 blk/CU, 1 barrier/K32).
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_128_k4_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[2][128][32]; // 16,384 B
            alignas(16) uint16_t b[2][128][32]; // 16,384 B -> Total = 32,768 B (2 blk/CU)
        } gemm;
        float ep[32][132];
    } s;

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint16_t* mid_u16 = reinterpret_cast<const uint16_t*>(mid_xh_packed);

    auto load_w_pair = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1) {
        const uint32_t t_idx = prefill_map_tile(
            a_idx, static_cast<uint32_t>(n_blk0 + wave), a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        const uint32_t* tile = d_tr + static_cast<size_t>(t_idx) * 32u;
        o1 = prefill_load_nt_u32(tile + lane);
        o0 = __shfl(o1, static_cast<int>((lane + 31u) & 31u), 32);
    };
    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1) {
        a0 = (a_r < wt.count && k_off + a_c8 < static_cast<size_t>(inter))
            ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + a_r) * inter + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
        a1 = (64 + a_r < wt.count && k_off + a_c8 < static_cast<size_t>(inter))
            ? *reinterpret_cast<const uint4*>(mid_u16 + static_cast<size_t>(wt.start + 64 + a_r) * inter + k_off + a_c8)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a_k32 = [&](int dst_buf, const uint4& a0, const uint4& a1) {
        *reinterpret_cast<uint4*>(&s.gemm.a[dst_buf][a_r][a_c8 ^ a_sh0]) = a0;
        *reinterpret_cast<uint4*>(&s.gemm.a[dst_buf][64 + a_r][a_c8 ^ a_sh1]) = a1;
    };

    if (a_tiles > 0u) {
        uint4 a0_0, a1_0;
        prefetch_a_k32(0ull, a0_0, a1_0);
        uint32_t w0_0 = 0u, w1_0 = 0u, w0_1 = 0u, w1_1 = 0u;
        load_w_pair(0u, w0_0, w1_0);
        if (1u < a_tiles) load_w_pair(1u, w0_1, w1_1);
        store_a_k32(0, a0_0, a1_0);
        decode_exl3_k4_mul1_regs_to_lds_swiz32(w0_0, w1_0, lane, &s.gemm.b[0][wave * 16], 0);
        if (1u < a_tiles) {
            decode_exl3_k4_mul1_regs_to_lds_swiz32(w0_1, w1_1, lane, &s.gemm.b[0][wave * 16], 16);
        }
        lds_sync();
    }

    const bool active_ms[2] = {
        w_m * 16 < wt.count,
        64 + w_m * 16 < wt.count,
    };
    f32x8 acc[2][4] = {};

#pragma nounroll
    for (uint32_t a = 0u; a < a_tiles; a += 2u) {
        const int buf = static_cast<int>((a >> 1) & 1u);
        const int nxt = buf ^ 1;
        const bool has_k1 = (a + 1u) < a_tiles;
        const bool has_nxt0 = (a + 2u) < a_tiles;
        const bool has_nxt1 = (a + 3u) < a_tiles;

        uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0;
        uint32_t nw0_0 = 0u, nw1_0 = 0u, nw0_1 = 0u, nw1_1 = 0u;
        if (has_nxt0) {
            prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1);
            load_w_pair(a + 2u, nw0_0, nw1_0);
        }
        if (has_nxt1) load_w_pair(a + 3u, nw0_1, nw1_1);

        {
            const f16x16 af0 = active_ms[0] ? load_swiz32_lds(s.gemm.a[buf], 0 + w_m * 16 + r16, 0) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_swiz32_lds(s.gemm.a[buf], 64 + w_m * 16 + r16, 0) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_swiz32_lds(s.gemm.b[buf], w_n * 64 + ct * 16 + r16, 0);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
#endif
            }
        }
        if (has_nxt0) {
            store_a_k32(nxt, na0, na1);
            decode_exl3_k4_mul1_regs_to_lds_swiz32(nw0_0, nw1_0, lane, &s.gemm.b[nxt][wave * 16], 0);
        }
        if (has_k1) {
            const f16x16 af0 = active_ms[0] ? load_swiz32_lds(s.gemm.a[buf], 0 + w_m * 16 + r16, 16) : f16x16{};
            const f16x16 af1 = active_ms[1] ? load_swiz32_lds(s.gemm.a[buf], 64 + w_m * 16 + r16, 16) : f16x16{};
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const f16x16 bf = load_swiz32_lds(s.gemm.b[buf], w_n * 64 + ct * 16 + r16, 16);
#if defined(__AMDGCN__)
                if (active_ms[0]) acc[0][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf, acc[0][ct]);
                if (active_ms[1]) acc[1][ct] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf, acc[1][ct]);
#endif
            }
            if (has_nxt1) {
                decode_exl3_k4_mul1_regs_to_lds_swiz32(nw0_1, nw1_1, lane, &s.gemm.b[nxt][wave * 16], 16);
            }
        }
        if (has_nxt0) {
            lds_sync();
        }
    }

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                            __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                            __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                        );
                        store_nt_u32x2_pf(
                            reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off,
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23))
                        );
                    }
                }
            }
        }
    }
}

// 512-thread Fused-WHT M_TILE=192 N_TILE=128 K_TILE=128 EXL3 K4/Mul1 MoE Gate reading x_f16[sorted_toks] directly -> moe_gate_f16 (65,536 B LDS, 1 blk/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_gate_192_k128_wht_k4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ x_f16,             // [B, hidden]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,            // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[192][128];    // 49,152 B (swizzled (a_ks ^ (r & 7)) * 16 + a_in16)
            alignas(16) uint16_t b[2][128][32];  // 16,384 B (swiz32 K=32 double-buffered)
        } gemm;                                  // Total = 65,536 B (64 KiB)
        float ep[48][132];                       // 25,344 B (4 passes of 48 rows)
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int w_m = wave >> 2;   // 0..3 (48 rows = 3 M-tiles each)
    const int w_n = wave & 3;    // 0..3 (32 cols = 2 N-tiles each)
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_suh = exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    constexpr float kNorm = 0.088388347648f;

    const int w_nb = wave & 7;
    const int w_kb = wave >> 3;
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + w_nb));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = g_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(g_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    int tok_r[12];
#pragma unroll
    for (int p = 0; p < 12; ++p) {
        const int r = p * 16 + wave;
        tok_r[p] = __builtin_amdgcn_readfirstlane((r < wt.count) ? sorted_toks[wt.start + r] : -1);
    }

    f32x8 acc[3][2] = {};
    const int a_ks = lane >> 2;
    const int a_in16 = (lane & 3) << 2;

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        if (k128 > 0) lds_sync();
        const uint2 su_u = g_suh ? *reinterpret_cast<const uint2*>(g_suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su_u.x);
        const __half2 su23 = *reinterpret_cast<const __half2*>(&su_u.y);
#pragma nounroll
        for (int p = 0; p < 12; ++p) {
            const int r = p * 16 + wave;
            const int tok = tok_r[p];
            uint2 pk = make_uint2(0u, 0u);
            if (tok >= 0) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + lane * 4);
                const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&xv.x), su01);
                const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&xv.y), su23);
                float v[4] = {
                    __half2float(__low2half(p01)), __half2float(__high2half(p01)),
                    __half2float(__low2half(p23)), __half2float(__high2half(p23))
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            *reinterpret_cast<uint2*>(&s.gemm.a[r][(a_ks ^ (r & 7)) * 16 + a_in16]) = pk;
        }
        const uint32_t a_k128 = static_cast<uint32_t>(k128 >> 4);
        {
            const uint32_t w0 = load_w_raw(a_k128 + static_cast<uint32_t>(w_kb));
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w0, lane, &s.gemm.b[0][w_nb * 16], w_kb * 16);
        }
        lds_sync();

#pragma unroll
        for (int sub32 = 0; sub32 < 4; ++sub32) {
            const int buf = sub32 & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (sub32 + 1) < 4;
            uint32_t nw = 0u;
            if (has_nxt) nw = load_w_raw(a_k128 + static_cast<uint32_t>((sub32 + 1) * 2 + w_kb));

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int sub16 = sub32 * 2 + kh;
                const int k_sub = kh * 16;
                const int r0_a = w_m * 48 +  0 + r16;
                const int r1_a = w_m * 48 + 16 + r16;
                const int r2_a = w_m * 48 + 32 + r16;
                const f16x16 af0 = load_f16x16_lds(&s.gemm.a[r0_a][(sub16 ^ (r0_a & 7)) * 16]);
                const f16x16 af1 = load_f16x16_lds(&s.gemm.a[r1_a][(sub16 ^ (r1_a & 7)) * 16]);
                const f16x16 af2 = load_f16x16_lds(&s.gemm.a[r2_a][(sub16 ^ (r2_a & 7)) * 16]);
                const f16x16 bf0 = load_swiz32_lds(s.gemm.b[buf], w_n * 32 +  0 + r16, k_sub);
                const f16x16 bf1 = load_swiz32_lds(s.gemm.b[buf], w_n * 32 + 16 + r16, k_sub);
#if defined(__AMDGCN__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
                __builtin_amdgcn_sched_barrier(0);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
                acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
#endif
            }
            if (has_nxt) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw, lane, &s.gemm.b[nxt][w_nb * 16], w_kb * 16);
                lds_sync();
            }
        }
    }

    const int out_off = n_col0 + lane * 4;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

    for (int pass_wm = 0; pass_wm < 4; ++pass_wm) {
        const int row0 = pass_wm * 48;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == pass_wm) {
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = acc[mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 3; ++p) {
            const int r = p * 16 + wave;
            if (row0 + r < wt.count) {
                const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {gp.x, gp.y, gp.z, gp.w};
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(
                    __float2half_rn(v[0] * kNorm * gs[0]),
                    __float2half_rn(v[1] * kNorm * gs[1])
                );
                const __half2 h23 = __halves2half2(
                    __float2half_rn(v[2] * kNorm * gs[2]),
                    __float2half_rn(v[3] * kNorm * gs[3])
                );
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
    }
}

// 512-thread Fused-WHT M_TILE=192 N_TILE=128 K_TILE=128 EXL3 K4/Mul1 MoE Up+SwiGLU+WHT128 reading x_f16[sorted_toks] directly -> mid_xh_sorted (65,536 B LDS, 1 blk/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_up_swiglu_192_k128_wht_k4_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_suh,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ x_f16,             // [B, hidden]
    const __half* __restrict__ moe_gate_f16,      // [total_routed, inter]
    const int* __restrict__ sorted_toks,          // [total_routed]
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,           // [total_routed, inter]
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t suh_stride_u16,
    size_t svh_stride_u16
) {
    (void)exp_k2;
    (void)cb_id;
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint16_t a[192][128];    // 49,152 B (swizzled (a_ks ^ (r & 7)) * 16 + a_in16)
            alignas(16) uint16_t b[2][128][32];  // 16,384 B (swiz32 K=32 double-buffered)
        } gemm;                                  // Total = 65,536 B (64 KiB)
        float ep[48][132];                       // 25,344 B (4 passes of 48 rows)
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;   // 0..15
    const int lane = tid & 31;
    const int w_m = wave >> 2;   // 0..3
    const int w_n = wave & 3;    // 0..3
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_suh = exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_f16);
    constexpr float kNorm = 0.088388347648f;

    const int w_nb = wave & 7;
    const int w_kb = wave >> 3;
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + w_nb));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = u_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    auto load_w_raw = [&](uint32_t a_idx) -> uint32_t {
        if (is_front8) {
            return prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane);
        }
        const uint32_t t_idx = prefill_map_tile(
            a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
        );
        return prefill_load_nt_u32(u_tr + static_cast<size_t>(t_idx) * 32u + lane);
    };

    int tok_r[12];
#pragma unroll
    for (int p = 0; p < 12; ++p) {
        const int r = p * 16 + wave;
        tok_r[p] = __builtin_amdgcn_readfirstlane((r < wt.count) ? sorted_toks[wt.start + r] : -1);
    }

    f32x8 acc[3][2] = {};
    const int a_ks = lane >> 2;
    const int a_in16 = (lane & 3) << 2;

#pragma nounroll
    for (int k128 = 0; k128 < hidden; k128 += 128) {
        if (k128 > 0) lds_sync();
        const uint2 su_u = u_suh ? *reinterpret_cast<const uint2*>(u_suh + k128 + lane * 4) : make_uint2(0x3C003C00u, 0x3C003C00u);
        const __half2 su01 = *reinterpret_cast<const __half2*>(&su_u.x);
        const __half2 su23 = *reinterpret_cast<const __half2*>(&su_u.y);
#pragma nounroll
        for (int p = 0; p < 12; ++p) {
            const int r = p * 16 + wave;
            const int tok = tok_r[p];
            uint2 pk = make_uint2(0u, 0u);
            if (tok >= 0) {
                const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + k128 + lane * 4);
                const __half2 p01 = __hmul2(*reinterpret_cast<const __half2*>(&xv.x), su01);
                const __half2 p23 = __hmul2(*reinterpret_cast<const __half2*>(&xv.y), su23);
                float v[4] = {
                    __half2float(__low2half(p01)), __half2float(__high2half(p01)),
                    __half2float(__low2half(p23)), __half2float(__high2half(p23))
                };
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
                pk = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
            *reinterpret_cast<uint2*>(&s.gemm.a[r][(a_ks ^ (r & 7)) * 16 + a_in16]) = pk;
        }
        const uint32_t a_k128 = static_cast<uint32_t>(k128 >> 4);
        {
            const uint32_t w0 = load_w_raw(a_k128 + static_cast<uint32_t>(w_kb));
            decode_exl3_k4_mul1_raw_to_lds_swiz32(w0, lane, &s.gemm.b[0][w_nb * 16], w_kb * 16);
        }
        lds_sync();

#pragma unroll
        for (int sub32 = 0; sub32 < 4; ++sub32) {
            const int buf = sub32 & 1;
            const int nxt = buf ^ 1;
            const bool has_nxt = (sub32 + 1) < 4;
            uint32_t nw = 0u;
            if (has_nxt) nw = load_w_raw(a_k128 + static_cast<uint32_t>((sub32 + 1) * 2 + w_kb));

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int sub16 = sub32 * 2 + kh;
                const int k_sub = kh * 16;
                const int r0_a = w_m * 48 +  0 + r16;
                const int r1_a = w_m * 48 + 16 + r16;
                const int r2_a = w_m * 48 + 32 + r16;
                const f16x16 af0 = load_f16x16_lds(&s.gemm.a[r0_a][(sub16 ^ (r0_a & 7)) * 16]);
                const f16x16 af1 = load_f16x16_lds(&s.gemm.a[r1_a][(sub16 ^ (r1_a & 7)) * 16]);
                const f16x16 af2 = load_f16x16_lds(&s.gemm.a[r2_a][(sub16 ^ (r2_a & 7)) * 16]);
                const f16x16 bf0 = load_swiz32_lds(s.gemm.b[buf], w_n * 32 +  0 + r16, k_sub);
                const f16x16 bf1 = load_swiz32_lds(s.gemm.b[buf], w_n * 32 + 16 + r16, k_sub);
#if defined(__AMDGCN__)
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
                acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
                __builtin_amdgcn_sched_barrier(0);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
                acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
#endif
            }
            if (has_nxt) {
                decode_exl3_k4_mul1_raw_to_lds_swiz32(nw, lane, &s.gemm.b[nxt][w_nb * 16], w_kb * 16);
                lds_sync();
            }
        }
    }

    const int out_off = n_col0 + lane * 4;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

    for (int pass_wm = 0; pass_wm < 4; ++pass_wm) {
        const int row0 = pass_wm * 48;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == pass_wm) {
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = acc[mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 3; ++p) {
            const int r = p * 16 + wave;
            if (row0 + r < wt.count) {
                const size_t gate_off = static_cast<size_t>(wt.start + row0 + r) * inter + out_off;
                const uint2 gp = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off
                );
                const float gvals[4] = {
                    f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                    f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                };
                const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float uv[4] = {up.x, up.y, up.z, up.w};
                wht128_wave32(uv);
                float mid[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gv = gvals[i];
                    const float uval = uv[i] * kNorm * us[i];
                    const float act = (gv / (1.0f + __expf(-gv))) * uval;
                    const float a16 = __half2float(__float2half_rn(act));
                    mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                }
                wht128_wave32(mid);
                const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(mid_xh_sorted) + gate_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23)
                );
            }
        }
    }
}

// ======================= WMMA_IU4 (110 TOPS gfx1151) Dense Prefill Pipeline =======================

typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t clamp_pack_q4_x4(float a, float b, float c, float d) {
    auto q1 = [](float x) -> uint32_t {
        int q = __float2int_rn(x);
        q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
        return static_cast<uint32_t>(q & 0xF);
    };
    return q1(a) | (q1(b) << 4) | (q1(c) << 8) | (q1(d) << 12);
}

template <bool TrueG128>
__device__ __forceinline__ void quant_iu4_vec_store(
    const float v[4],
    uint32_t* __restrict__ q4_out,
    float* __restrict__ scale_out,
    int row,
    int row_stride_rows,
    int k_u32,
    int g,
    int lane
) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    if constexpr (TrueG128) {
        m = fmaxf(m, __shfl_xor(m, 16, 32));
        sq += __shfl_xor(sq, 16, 32);
    }
    m = fmaxf(m, __shfl_xor(m, 8, 32));
    m = fmaxf(m, __shfl_xor(m, 4, 32));
    m = fmaxf(m, __shfl_xor(m, 2, 32));
    m = fmaxf(m, __shfl_xor(m, 1, 32));
    sq += __shfl_xor(sq, 8, 32);
    sq += __shfl_xor(sq, 4, 32);
    sq += __shfl_xor(sq, 2, 32);
    sq += __shfl_xor(sq, 1, 32);

    constexpr float kInvCnt = TrueG128 ? (1.0f / 128.0f) : (1.0f / 64.0f);
    const float rms = sqrtf(sq * kInvCnt);
    const float clip = fminf(m, 2.55f * rms);
    const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
    const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
    const uint32_t p16 = clamp_pack_q4_x4(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
    const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
    if ((lane & 1) == 0) {
        q4_out[static_cast<size_t>(row) * k_u32 + static_cast<size_t>(g) * 16 + (lane >> 1)] =
            p16 | (odd << 16);
    }
    if constexpr (TrueG128) {
        if (lane == 0) {
            scale_out[static_cast<size_t>(g) * row_stride_rows + row] = scale;
        }
    } else {
        if ((lane & 15) == 0) {
            const int sg = lane >> 4;
            scale_out[static_cast<size_t>(g * 2 + sg) * row_stride_rows + row] = scale;
        }
    }
}

template <bool TrueG128, int NOut>
__device__ __forceinline__ void hadamard128_in_iu4_impl(
    const __half* __restrict__ x_f16,
    const uint16_t* const (&suhs)[NOut],
    uint32_t* const (&x_q4_outs)[NOut],
    float* const (&sx_outs)[NOut],
    int B,
    int in_dim
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y) * 8 + wave;
    if (row >= B || g * 128 >= in_dim) return;

    const int col = g * 128 + lane * 4;
    const uint2 xu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(x_f16) + static_cast<size_t>(row) * in_dim + col);
    const float base_v[4] = {
        f16_bits_to_f32(xu.x & 0xFFFFu),
        f16_bits_to_f32(xu.x >> 16),
        f16_bits_to_f32(xu.y & 0xFFFFu),
        f16_bits_to_f32(xu.y >> 16)
    };
    const int k_u32 = in_dim >> 3;
    constexpr float kNorm = 0.088388347648f;

#pragma unroll
    for (int i = 0; i < NOut; ++i) {
        float v[4] = {base_v[0], base_v[1], base_v[2], base_v[3]};
        if (suhs[i]) {
            const uint2 su = *reinterpret_cast<const uint2*>(suhs[i] + col);
            v[0] *= f16_bits_to_f32(su.x & 0xFFFFu);
            v[1] *= f16_bits_to_f32(su.x >> 16);
            v[2] *= f16_bits_to_f32(su.y & 0xFFFFu);
            v[3] *= f16_bits_to_f32(su.y >> 16);
        }
        wht128_wave32(v);
        v[0] *= kNorm; v[1] *= kNorm; v[2] *= kNorm; v[3] *= kNorm;
        quant_iu4_vec_store<TrueG128>(v, x_q4_outs[i], sx_outs[i], row, B, k_u32, g, lane);
    }
}

// Apply suh * WHT128 * kNorm on row-major `x_f16[B, in_dim]` and quantize per-64 group to packed int4 (`x_q4[B, in_dim/8]`, `sx[in_dim/64, B]`).
// Grid: `(in_dim / 128, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void hadamard128_in_iu4_g128_k(
    const __half* __restrict__ x_f16,
    const uint16_t* __restrict__ suh_opt,
    uint32_t* __restrict__ x_q4_out,
    float* __restrict__ sx_out,
    int B,
    int in_dim
) {
    const uint16_t* const suhs[1] = {suh_opt};
    uint32_t* const outs[1] = {x_q4_out};
    float* const sxs[1] = {sx_out};
    hadamard128_in_iu4_impl<false, 1>(x_f16, suhs, outs, sxs, B, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void hadamard128_in_iu4_true_g128_k(
    const __half* __restrict__ x_f16,
    const uint16_t* __restrict__ suh_opt,
    uint32_t* __restrict__ x_q4_out,
    float* __restrict__ sx_out,
    int B,
    int in_dim
) {
    const uint16_t* const suhs[1] = {suh_opt};
    uint32_t* const outs[1] = {x_q4_out};
    float* const sxs[1] = {sx_out};
    hadamard128_in_iu4_impl<true, 1>(x_f16, suhs, outs, sxs, B, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void hadamard128_in2_iu4_g64_k(
    const __half* __restrict__ x_f16,
    const uint16_t* __restrict__ suh0,
    const uint16_t* __restrict__ suh1,
    uint32_t* __restrict__ x_q4_0,
    float* __restrict__ sx_0,
    uint32_t* __restrict__ x_q4_1,
    float* __restrict__ sx_1,
    int B,
    int in_dim
) {
    const uint16_t* const suhs[2] = {suh0, suh1};
    uint32_t* const outs[2] = {x_q4_0, x_q4_1};
    float* const sxs[2] = {sx_0, sx_1};
    hadamard128_in_iu4_impl<false, 2>(x_f16, suhs, outs, sxs, B, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void hadamard128_in2_iu4_true_g128_k(
    const __half* __restrict__ x_f16,
    const uint16_t* __restrict__ suh0,
    const uint16_t* __restrict__ suh1,
    uint32_t* __restrict__ x_q4_0,
    float* __restrict__ sx_0,
    uint32_t* __restrict__ x_q4_1,
    float* __restrict__ sx_1,
    int B,
    int in_dim
) {
    const uint16_t* const suhs[2] = {suh0, suh1};
    uint32_t* const outs[2] = {x_q4_0, x_q4_1};
    float* const sxs[2] = {sx_0, sx_1};
    hadamard128_in_iu4_impl<true, 2>(x_f16, suhs, outs, sxs, B, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void hadamard128_in4_iu4_g64_k(
    const __half* __restrict__ x_f16,
    const uint16_t* __restrict__ suh0,
    const uint16_t* __restrict__ suh1,
    const uint16_t* __restrict__ suh2,
    const uint16_t* __restrict__ suh3,
    uint32_t* __restrict__ x_q4_0,
    float* __restrict__ sx_0,
    uint32_t* __restrict__ x_q4_1,
    float* __restrict__ sx_1,
    uint32_t* __restrict__ x_q4_2,
    float* __restrict__ sx_2,
    uint32_t* __restrict__ x_q4_3,
    float* __restrict__ sx_3,
    int B,
    int in_dim
) {
    const uint16_t* const suhs[4] = {suh0, suh1, suh2, suh3};
    uint32_t* const outs[4] = {x_q4_0, x_q4_1, x_q4_2, x_q4_3};
    float* const sxs[4] = {sx_0, sx_1, sx_2, sx_3};
    hadamard128_in_iu4_impl<false, 4>(x_f16, suhs, outs, sxs, B, in_dim);
}

extern "C" __global__ __launch_bounds__(256)
void hadamard128_in4_iu4_true_g128_k(
    const __half* __restrict__ x_f16,
    const uint16_t* __restrict__ suh0,
    const uint16_t* __restrict__ suh1,
    const uint16_t* __restrict__ suh2,
    const uint16_t* __restrict__ suh3,
    uint32_t* __restrict__ x_q4_0,
    float* __restrict__ sx_0,
    uint32_t* __restrict__ x_q4_1,
    float* __restrict__ sx_1,
    uint32_t* __restrict__ x_q4_2,
    float* __restrict__ sx_2,
    uint32_t* __restrict__ x_q4_3,
    float* __restrict__ sx_3,
    int B,
    int in_dim
) {
    const uint16_t* const suhs[4] = {suh0, suh1, suh2, suh3};
    uint32_t* const outs[4] = {x_q4_0, x_q4_1, x_q4_2, x_q4_3};
    float* const sxs[4] = {sx_0, sx_1, sx_2, sx_3};
    hadamard128_in_iu4_impl<true, 4>(x_f16, suhs, outs, sxs, B, in_dim);
}

template <bool TrueG128>
__device__ __forceinline__ void exl3_dequant_iu4_impl(
    const uint32_t* __restrict__ trellis,
    uint32_t* __restrict__ w_q4_out,
    float* __restrict__ sw_out,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    __shared__ uint16_t s_w[8][16][128];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_blk = static_cast<int>(blockIdx.x) * 8 + wave;
    const int g = static_cast<int>(blockIdx.y);
    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    const uint32_t a0 = static_cast<uint32_t>(g * 8);
    if (static_cast<uint32_t>(n_blk) >= b_tiles || a0 >= a_tiles) return;

    const bool fast_k4 = (k2 == 8 && cb_id == 0);
    for (int kk = 0; kk < 8; ++kk) {
        const uint32_t t_idx = prefill_map_tile(
            a0 + static_cast<uint32_t>(kk),
            static_cast<uint32_t>(n_blk),
            a_tiles,
            b_tiles,
            static_cast<uint32_t>(mode),
            static_cast<uint32_t>(split_k)
        );
        if (fast_k4) {
            const uint32_t* tile = trellis + static_cast<size_t>(t_idx) * 32u;
            const uint32_t w1 = prefill_load_nt_u32(tile + lane);
            const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), (lane + 31) & 31, 32));
            decode_exl3_k4_mul1_regs_to_lds<128>(w0, w1, lane, s_w[wave], kk * 16);
        } else {
            decode_exl3_tile_to_lds<128>(trellis, t_idx, k2, cb_id, lane, s_w[wave], kk * 16);
        }
    }
#if defined(__AMDGCN__)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif

    const int n_row0 = n_blk * 16;
    const int k_u32 = in_dim >> 3;
    for (int r = 0; r < 16; ++r) {
        const uint2 wu = *reinterpret_cast<const uint2*>(&s_w[wave][r][lane * 4]);
        const float v[4] = {
            f16_bits_to_f32(wu.x & 0xFFFFu),
            f16_bits_to_f32(wu.x >> 16),
            f16_bits_to_f32(wu.y & 0xFFFFu),
            f16_bits_to_f32(wu.y >> 16)
        };
        quant_iu4_vec_store<TrueG128>(v, w_q4_out, sw_out, n_row0 + r, out_dim, k_u32, g, lane);
    }
}

// Decode EXL3 trellis weights into packed int4 (`w_q4[out_dim, in_dim/8]`, `sw[in_dim/64, out_dim]`).
// Grid: `(out_dim / 128, in_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_dequant_iu4_g128_k(
    const uint32_t* __restrict__ trellis,
    uint32_t* __restrict__ w_q4_out,
    float* __restrict__ sw_out,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    exl3_dequant_iu4_impl<false>(trellis, w_q4_out, sw_out, in_dim, out_dim, k2, cb_id, mode, split_k);
}

// Decode EXL3 trellis weights into true group-128 packed int4 (`w_q4[out_dim, in_dim/8]`, `sw[in_dim/128, out_dim]`).
// Grid: `(out_dim / 128, in_dim / 128, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_dequant_iu4_true_g128_k(
    const uint32_t* __restrict__ trellis,
    uint32_t* __restrict__ w_q4_out,
    float* __restrict__ sw_out,
    int in_dim,
    int out_dim,
    int k2,
    int cb_id,
    int mode,
    int split_k
) {
    exl3_dequant_iu4_impl<true>(trellis, w_q4_out, sw_out, in_dim, out_dim, k2, cb_id, mode, split_k);
}

template <bool TrueG128, int HcMode = 2>
__device__ __forceinline__ void gemm_iu4_128x128x64_impl(
    const uint32_t* __restrict__ A_q,
    const uint32_t* __restrict__ B_q,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int M,
    int N,
    int K,
    int hc_streams,
    int out_is_f16
) {
    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int gx = static_cast<int>(blockIdx.x);
    const int gy = static_cast<int>(blockIdx.y);
    const int grid_x = static_cast<int>(gridDim.x);
    const int grid_y = static_cast<int>(gridDim.y);
    const int lin = gy * grid_x + gx;
    constexpr int kGroupM = 8;
    const int blocks_per_grp = kGroupM * grid_x;
    const int grp_id = lin / blocks_per_grp;
    const int m_start = grp_id * kGroupM;
    const int grp_m = (grid_y - m_start < kGroupM) ? (grid_y - m_start) : kGroupM;
    const int rem = lin - grp_id * blocks_per_grp;
    const int n0 = (rem / grp_m) * 128;
    const int m0 = (m_start + (rem % grp_m)) * 128;
    if (m0 >= M || n0 >= N) return;

    const int k_u32 = K >> 3;
    const int load_row = tid >> 1;
    const int load_u4  = (tid & 1) << 2;

    float facc[4][2][8] = {};
    const uint32_t* A_base = A_q + static_cast<size_t>(m0 + load_row) * k_u32 + load_u4;
    const uint32_t* B_base = B_q + static_cast<size_t>(n0 + load_row) * k_u32 + load_u4;

    auto prefetch_regs = [&](int k64, bool load_sc, uint4& av, uint4& bv, float& sc) {
        const int ku = k64 * 8;
        av = (m0 + load_row < M) ? *reinterpret_cast<const uint4*>(A_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        bv = (n0 + load_row < N) ? *reinterpret_cast<const uint4*>(B_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        if (load_sc) {
            const int s_k = TrueG128 ? (k64 >> 1) : k64;
            if (tid < 128) {
                sc = (m0 + tid < M) ? sa[static_cast<size_t>(s_k) * M + (m0 + tid)] : 0.0f;
            } else {
                const int r = tid - 128;
                sc = (n0 + r < N) ? sb[static_cast<size_t>(s_k) * N + (n0 + r)] : 0.0f;
            }
        }
    };
    auto store_lds = [&](int buf, int s_buf, bool store_sc, const uint4& av, const uint4& bv, float sc) {
        *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row][load_u4]) = av;
        *reinterpret_cast<uint4*>(&s.gemm.b[buf][load_row][load_u4]) = bv;
        if (store_sc) {
            if (tid < 128) {
                s.gemm.sa[s_buf][tid] = sc;
            } else {
                s.gemm.sb[s_buf][tid - 128] = sc;
            }
        }
    };

    const int n_k64 = K >> 6;
    const int half_lane = lane >> 4;
    if (n_k64 > 0) {
        uint4 av0, bv0;
        float sc0 = 0.0f;
        prefetch_regs(0, true, av0, bv0, sc0);
        store_lds(0, 0, true, av0, bv0, sc0);
        lds_sync();
    }

    if constexpr (!TrueG128) {
        for (int k64 = 0; k64 < n_k64; ++k64) {
            const int cur = k64 & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (k64 + 1 < n_k64);

            const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
            const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];

            // mt = 0: pure WMMA into ia0/ia1
            i32x8 ia0 = {}, ia1 = {};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a0 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 0 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                ia0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, ia0, false);
                ia1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, ia1, false);
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            // mt = 1 WMMA (ib) interleaved with mt = 0 scale/FMA (ia -> facc[0])
            i32x8 ib0 = {}, ib1 = {};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a1 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 16 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                ib0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, ib0, false);
                ib1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, ib1, false);
#endif
                const int e0 = 2 * k16;
                const int e1 = e0 + 1;
                const float sa0 = s.gemm.sa[cur][w_m * 64 + 0 + 2 * e0 + half_lane];
                const float sa1 = s.gemm.sa[cur][w_m * 64 + 0 + 2 * e1 + half_lane];
                facc[0][0][e0] = __builtin_fmaf(static_cast<float>(ia0[e0]), sa0 * sb0, facc[0][0][e0]);
                facc[0][1][e0] = __builtin_fmaf(static_cast<float>(ia1[e0]), sa0 * sb1, facc[0][1][e0]);
                facc[0][0][e1] = __builtin_fmaf(static_cast<float>(ia0[e1]), sa1 * sb0, facc[0][0][e1]);
                facc[0][1][e1] = __builtin_fmaf(static_cast<float>(ia1[e1]), sa1 * sb1, facc[0][1][e1]);
#if defined(__AMDGCN__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            // mt = 2 WMMA (ia) interleaved with mt = 1 scale/FMA (ib -> facc[1])
            ia0 = {}; ia1 = {};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a2 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 32 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                ia0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, b0, ia0, false);
                ia1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, b1, ia1, false);
#endif
                const int e0 = 2 * k16;
                const int e1 = e0 + 1;
                const float sa0 = s.gemm.sa[cur][w_m * 64 + 16 + 2 * e0 + half_lane];
                const float sa1 = s.gemm.sa[cur][w_m * 64 + 16 + 2 * e1 + half_lane];
                facc[1][0][e0] = __builtin_fmaf(static_cast<float>(ib0[e0]), sa0 * sb0, facc[1][0][e0]);
                facc[1][1][e0] = __builtin_fmaf(static_cast<float>(ib1[e0]), sa0 * sb1, facc[1][1][e0]);
                facc[1][0][e1] = __builtin_fmaf(static_cast<float>(ib0[e1]), sa1 * sb0, facc[1][0][e1]);
                facc[1][1][e1] = __builtin_fmaf(static_cast<float>(ib1[e1]), sa1 * sb1, facc[1][1][e1]);
#if defined(__AMDGCN__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            // mt = 3 WMMA (ib) interleaved with mt = 2 scale/FMA (ia -> facc[2])
            ib0 = {}; ib1 = {};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a3 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 48 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                ib0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, b0, ib0, false);
                ib1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, b1, ib1, false);
#endif
                const int e0 = 2 * k16;
                const int e1 = e0 + 1;
                const float sa0 = s.gemm.sa[cur][w_m * 64 + 32 + 2 * e0 + half_lane];
                const float sa1 = s.gemm.sa[cur][w_m * 64 + 32 + 2 * e1 + half_lane];
                facc[2][0][e0] = __builtin_fmaf(static_cast<float>(ia0[e0]), sa0 * sb0, facc[2][0][e0]);
                facc[2][1][e0] = __builtin_fmaf(static_cast<float>(ia1[e0]), sa0 * sb1, facc[2][1][e0]);
                facc[2][0][e1] = __builtin_fmaf(static_cast<float>(ia0[e1]), sa1 * sb0, facc[2][0][e1]);
                facc[2][1][e1] = __builtin_fmaf(static_cast<float>(ia1[e1]), sa1 * sb1, facc[2][1][e1]);
#if defined(__AMDGCN__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }

            // Issue next k64 DRAM prefetch AFTER mt = 3 WMMA, overlapping DRAM with mt = 3 drain
            uint4 nav = make_uint4(0u, 0u, 0u, 0u), nbv = make_uint4(0u, 0u, 0u, 0u);
            float nsc = 0.0f;
            if (has_nxt) {
                prefetch_regs(k64 + 1, true, nav, nbv, nsc);
            }

            // Drain mt = 3 (ib -> facc[3]) while nav/nbv/nsc complete from DRAM
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sam = s.gemm.sa[cur][w_m * 64 + 48 + 2 * e + half_lane];
                facc[3][0][e] = __builtin_fmaf(static_cast<float>(ib0[e]), sam * sb0, facc[3][0][e]);
                facc[3][1][e] = __builtin_fmaf(static_cast<float>(ib1[e]), sam * sb1, facc[3][1][e]);
            }

            if (has_nxt) {
                store_lds(nxt, nxt, true, nav, nbv, nsc);
                lds_sync();
            }
        }
    } else {
        i32x8 iacc[4][2] = {};
        for (int k64 = 0; k64 < n_k64; ++k64) {
            const int cur = k64 & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (k64 + 1 < n_k64);
            const bool nxt_needs_sc = has_nxt && (((k64 + 1) & 1) == 0);

            uint4 nav = make_uint4(0u, 0u, 0u, 0u), nbv = make_uint4(0u, 0u, 0u, 0u);
            float nsc = 0.0f;
            if (has_nxt) {
                prefetch_regs(k64 + 1, nxt_needs_sc, nav, nbv, nsc);
            }

            if ((k64 & 1) == 0) {
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    iacc[mt][0] = {};
                    iacc[mt][1] = {};
                }
            }

#pragma nounroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a0 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 +  0 + r16][ko]);
                const i32x2 a1 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 16 + r16][ko]);
                const i32x2 a2 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 32 + r16][ko]);
                const i32x2 a3 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 48 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, iacc[0][0], false);
                iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, iacc[0][1], false);
                iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, iacc[1][0], false);
                iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, iacc[1][1], false);
                iacc[2][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, b0, iacc[2][0], false);
                iacc[2][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, b1, iacc[2][1], false);
                iacc[3][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, b0, iacc[3][0], false);
                iacc[3][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, b1, iacc[3][1], false);
#endif
                __builtin_amdgcn_sched_barrier(0);
            }

            if ((k64 & 1) == 1 || (k64 + 1 == n_k64)) {
                const int s_cur = (k64 >> 1) & 1;
                const float sb0 = s.gemm.sb[s_cur][w_n * 32 +  0 + r16];
                const float sb1 = s.gemm.sb[s_cur][w_n * 32 + 16 + r16];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float sam = s.gemm.sa[s_cur][w_m * 64 + mt * 16 + 2 * e + half_lane];
                        facc[mt][0][e] = __builtin_fmaf(static_cast<float>(iacc[mt][0][e]), sam * sb0, facc[mt][0][e]);
                        facc[mt][1][e] = __builtin_fmaf(static_cast<float>(iacc[mt][1][e]), sam * sb1, facc[mt][1][e]);
                    }
                }
            }
            if (has_nxt) {
                const int s_nxt = ((k64 + 1) >> 1) & 1;
                store_lds(nxt, s_nxt, nxt_needs_sc, nav, nbv, nsc);
                lds_sync();
            }
        }
    }

    const int n_in16 = lane & 15;
    constexpr float kNorm = 0.088388347648f;
    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (m0 + row0 >= M) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            const int gm = m0 + row0 + r;
            const int gn = n0 + lane * 4;
            if (gm < M && gn + 3 < N) {
                const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {pv.x, pv.y, pv.z, pv.w};
                wht128_wave32(v);
                const uint2 sv = svh
                    ? *reinterpret_cast<const uint2*>(svh + gn)
                    : make_uint2(0x3C003C00u, 0x3C003C00u);
                const float4 yv = make_float4(
                    v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                    v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                    v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                    v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                );
                if constexpr (HcMode == 0) {
                    if (out_is_f16 != 0) {
                        const __half2 h01 = __halves2half2(__float2half_rn(yv.x), __float2half_rn(yv.y));
                        const __half2 h23 = __halves2half2(__float2half_rn(yv.z), __float2half_rn(yv.w));
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_out) + static_cast<size_t>(gm) * N + gn) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    } else {
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) = yv;
                    }
                } else if constexpr (HcMode == 1) {
                    hc_inject_hf16_part_ss(
                        hc_hi_f16_opt, hc_inj, hc_ss_opt, yv, gm, M, N, gn, n0 >> 7, N >> 7, hc_streams, lane
                    );
                } else {
                    if (hc_inj != nullptr) {
                        if (hc_h != nullptr) {
                            hc_inject_pack_f16_ss(
                                hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, yv, gm, M, N, gn, hc_streams, lane
                            );
                        } else if (hc_hi_f16_opt != nullptr) {
                            hc_inject_hf16_part_ss(
                                hc_hi_f16_opt, hc_inj, hc_ss_opt, yv, gm, M, N, gn, n0 >> 7, N >> 7, hc_streams, lane
                            );
                        }
                    } else if (out_is_f16 != 0) {
                        const __half2 h01 = __halves2half2(__float2half_rn(yv.x), __float2half_rn(yv.y));
                        const __half2 h23 = __halves2half2(__float2half_rn(yv.z), __float2half_rn(yv.w));
                        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_out) + static_cast<size_t>(gm) * N + gn) =
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    } else {
                        *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) = yv;
                    }
                }
            }
        }
    }
}

// 256-thread (2x4 waves) 128x128x64 double-buffered WMMA_IU4 g64 GEMM with fused WHT128 + svh + optional HC inject.
// Grid: `(N / 128, M.div_ceil(128), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void gemm_iu4_128x128x64_g128_wht128_k(
    const uint32_t* __restrict__ A_q,
    const uint32_t* __restrict__ B_q,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int M,
    int N,
    int K,
    int hc_streams,
    int out_is_f16
) {
    gemm_iu4_128x128x64_impl<false>(
        A_q, B_q, sa, sb, svh, y_out, hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, M, N, K, hc_streams, out_is_f16
    );
}

// 256-thread (2x4 waves) 128x128x64 double-buffered WMMA_IU4 true_g128 GEMM with fused WHT128 + svh + optional HC inject.
// Grid: `(N / 128, M.div_ceil(128), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void gemm_iu4_128x128x64_true_g128_wht128_k(
    const uint32_t* __restrict__ A_q,
    const uint32_t* __restrict__ B_q,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int M,
    int N,
    int K,
    int hc_streams,
    int out_is_f16
) {
    gemm_iu4_128x128x64_impl<true, 2>(
        A_q, B_q, sa, sb, svh, y_out, hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, M, N, K, hc_streams, out_is_f16
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void gemm_iu4_128x128x64_g64_nohc_k(
    const uint32_t* __restrict__ A_q,
    const uint32_t* __restrict__ B_q,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int M,
    int N,
    int K,
    int hc_streams,
    int out_is_f16
) {
    gemm_iu4_128x128x64_impl<false, 0>(
        A_q, B_q, sa, sb, svh, y_out, hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, M, N, K, hc_streams, out_is_f16
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void gemm_iu4_128x128x64_g64_hchf16_k(
    const uint32_t* __restrict__ A_q,
    const uint32_t* __restrict__ B_q,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int M,
    int N,
    int K,
    int hc_streams,
    int out_is_f16
) {
    gemm_iu4_128x128x64_impl<false, 1>(
        A_q, B_q, sa, sb, svh, y_out, hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, M, N, K, hc_streams, out_is_f16
    );
}

// 256-thread (2x4 waves) 64x128x64 high-occupancy (<=128 VGPR, 2 WGs/CU) WMMA_IU4 g64 GEMM with fused WHT128 + svh.
// Grid: `(N / 128, M.div_ceil(64), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void gemm_iu4_64x128x64_g64_wht128_k(
    const uint32_t* __restrict__ A_q,
    const uint32_t* __restrict__ B_q,
    const float* __restrict__ sa,
    const float* __restrict__ sb,
    const uint16_t* __restrict__ svh,
    void* __restrict__ y_out,
    float* __restrict__ hc_h,
    const float* __restrict__ hc_inj,
    __half* __restrict__ hc_hi_f16_opt,
    float* __restrict__ hc_ss_opt,
    int M,
    int N,
    int K,
    int hc_streams,
    int out_is_f16
) {
    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][64][10];  //  5,120 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][64];                    //    512 B
            float sb[2][128];                   //  1,024 B
        } gemm;                                 // 16,896 B
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int gx = static_cast<int>(blockIdx.x);
    const int gy = static_cast<int>(blockIdx.y);
    const int grid_x = static_cast<int>(gridDim.x);
    const int grid_y = static_cast<int>(gridDim.y);
    const int lin = gy * grid_x + gx;
    constexpr int kGroupM = 16;
    const int blocks_per_grp = kGroupM * grid_x;
    const int grp_id = lin / blocks_per_grp;
    const int m_start = grp_id * kGroupM;
    const int grp_m = (grid_y - m_start < kGroupM) ? (grid_y - m_start) : kGroupM;
    const int rem = lin - grp_id * blocks_per_grp;
    const int n0 = (rem / grp_m) * 128;
    const int m0 = (m_start + (rem % grp_m)) * 64;
    if (m0 >= M || n0 >= N) return;

    const int k_u32 = K >> 3;
    const int load_row = tid >> 1;
    const int load_u4 = (tid & 1) << 2;

    float facc[2][2][8] = {};
    const uint32_t* A_base = A_q + static_cast<size_t>(m0 + load_row) * k_u32 + load_u4;
    const uint32_t* B_base = B_q + static_cast<size_t>(n0 + load_row) * k_u32 + load_u4;

    auto prefetch_regs = [&](int k64, uint4& av, uint4& bv, float& sc) {
        const int ku = k64 * 8;
        av = (tid < 128 && m0 + load_row < M) ? *reinterpret_cast<const uint4*>(A_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        bv = (n0 + load_row < N) ? *reinterpret_cast<const uint4*>(B_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 64) {
            sc = (m0 + tid < M) ? sa[static_cast<size_t>(k64) * M + (m0 + tid)] : 0.0f;
        } else if (tid >= 128) {
            const int r = tid - 128;
            sc = (n0 + r < N) ? sb[static_cast<size_t>(k64) * N + (n0 + r)] : 0.0f;
        }
    };
    auto store_lds = [&](int buf, const uint4& av, const uint4& bv, float sc) {
        if (tid < 128) {
            *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row][load_u4]) = av;
        }
        *reinterpret_cast<uint4*>(&s.gemm.b[buf][load_row][load_u4]) = bv;
        if (tid < 64) {
            s.gemm.sa[buf][tid] = sc;
        } else if (tid >= 128) {
            s.gemm.sb[buf][tid - 128] = sc;
        }
    };

    const int n_k64 = K >> 6;
    const int half_lane = lane >> 4;
    if (n_k64 > 0) {
        uint4 av0, bv0;
        float sc0 = 0.0f;
        prefetch_regs(0, av0, bv0, sc0);
        store_lds(0, av0, bv0, sc0);
        lds_sync();
    }

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k64 + 1 < n_k64);

        uint4 nav = make_uint4(0u, 0u, 0u, 0u), nbv = make_uint4(0u, 0u, 0u, 0u);
        float nsc = 0.0f;
        if (has_nxt) {
            prefetch_regs(k64 + 1, nav, nbv, nsc);
        }

        i32x8 iacc[2][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            const int ko = k16 * 2;
            const i32x2 a0 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 32 +  0 + r16][ko]);
            const i32x2 a1 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 32 + 16 + r16][ko]);
            const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
            const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
            iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, iacc[0][0], false);
            iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, iacc[0][1], false);
            iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, iacc[1][0], false);
            iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, iacc[1][1], false);
#endif
        }
        const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sam = s.gemm.sa[cur][w_m * 32 + mt * 16 + 2 * e + half_lane];
                facc[mt][0][e] = __builtin_fmaf(static_cast<float>(iacc[mt][0][e]), sam * sb0, facc[mt][0][e]);
                facc[mt][1][e] = __builtin_fmaf(static_cast<float>(iacc[mt][1][e]), sam * sb1, facc[mt][1][e]);
            }
        }
        if (has_nxt) {
            store_lds(nxt, nav, nbv, nsc);
            lds_sync();
        }
    }

    const int n_in16 = lane & 15;
    constexpr float kNorm = 0.088388347648f;
    for (int pass = 0; pass < 2; ++pass) {
        const int row0 = pass * 32;
        if (m0 + row0 >= M) break;
        lds_sync();
        if (w_m == pass) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            const int gm = m0 + row0 + r;
            const int gn = n0 + lane * 4;
            if (gm < M && gn + 3 < N) {
                const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {pv.x, pv.y, pv.z, pv.w};
                wht128_wave32(v);
                const uint2 sv = svh
                    ? *reinterpret_cast<const uint2*>(svh + gn)
                    : make_uint2(0x3C003C00u, 0x3C003C00u);
                const float4 yv = make_float4(
                    v[0] * kNorm * f16_bits_to_f32(sv.x & 0xFFFFu),
                    v[1] * kNorm * f16_bits_to_f32(sv.x >> 16),
                    v[2] * kNorm * f16_bits_to_f32(sv.y & 0xFFFFu),
                    v[3] * kNorm * f16_bits_to_f32(sv.y >> 16)
                );
                if (hc_inj != nullptr) {
                    if (hc_h != nullptr) {
                        hc_inject_pack_f16_ss(
                            hc_h, hc_inj, hc_hi_f16_opt, hc_ss_opt, yv, gm, M, N, gn, hc_streams, lane
                        );
                    } else if (hc_hi_f16_opt != nullptr) {
                        hc_inject_hf16_ss(
                            hc_hi_f16_opt, hc_inj, hc_ss_opt, yv, gm, M, N, gn, hc_streams, lane
                        );
                    }
                } else if (out_is_f16 != 0) {
                    const __half2 h01 = __halves2half2(__float2half_rn(yv.x), __float2half_rn(yv.y));
                    const __half2 h23 = __halves2half2(__float2half_rn(yv.z), __float2half_rn(yv.w));
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(y_out) + static_cast<size_t>(gm) * N + gn) =
                        make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                } else {
                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(y_out) + static_cast<size_t>(gm) * N + gn) = yv;
                }
            }
        }
    }
}

// ======================= WMMA_IU4 (110 TOPS) Fused Grouped MoE Prefill (g64 + 2.55*rms) =======================

// Decode 4 adjacent K4/Mul1 16x16 tiles (k64 = 64 cols) from prefetched raw words directly into
// quantized int4 LDS `lds_b[16][10]` + FP32 g64 scales `lds_sb[16]`.
__device__ __forceinline__ void decode_exl3_k4_mul1_64_to_iu4_lds(
    const uint32_t w_raw[4],
    int lane,
    uint32_t (*lds_b)[10],
    float* lds_sb
) {
    const int n_lo = lane >> 2;
    const int sub_lane = lane & 3;
    const uint32_t prev_lane = static_cast<uint32_t>((lane + 31u) & 31u);

    __half2 lo[4][2];
    __half2 hi[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w1 = w_raw[t];
        const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), static_cast<int>(prev_lane), 32));
        const uint32_t q[4] = {
            __builtin_amdgcn_alignbit(w0, w1, 12),
            __builtin_amdgcn_alignbit(w0, w1, 8),
            __builtin_amdgcn_alignbit(w0, w1, 4),
            w1
        };
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = prefill_mul1_hi(q[i]);
            p[i + 4] = prefill_mul1_lo(q[i]);
        }
        lo[t][0] = prefill_mul1_hfma(p[0], p[1]);
        lo[t][1] = prefill_mul1_hfma(p[2], p[3]);
        hi[t][0] = prefill_mul1_hfma(p[4], p[5]);
        hi[t][1] = prefill_mul1_hfma(p[6], p[7]);
    }

    auto quant_row = [&](const __half2 h[4][2], int dst_row) {
        float m = 0.0f;
        float sq = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(h[t][0]);
            const float2 f1 = __half22float2(h[t][1]);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        sq += __shfl_xor(sq, 2, 32);
        sq += __shfl_xor(sq, 1, 32);

        const float rms = sqrtf(sq * (1.0f / 64.0f));
        const float clip = fminf(m, 2.55f * rms);
        const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
        const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
        const int shift = sub_lane * 8;

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(h[t][0]);
            const float2 f1 = __half22float2(h[t][1]);
            auto q4 = [](float x) -> uint32_t {
#if defined(__AMDGCN__)
                const float c = __builtin_amdgcn_fmed3f(x, -7.0f, 7.0f);
#else
                const float c = fminf(fmaxf(x, -7.0f), 7.0f);
#endif
                return static_cast<uint32_t>(__float2int_rn(c) & 0xF);
            };
            uint32_t b_lo = (q4(f0.x * inv_s) | (q4(f0.y * inv_s) << 4)) << shift;
            uint32_t b_hi = (q4(f1.x * inv_s) | (q4(f1.y * inv_s) << 4)) << shift;
            b_lo |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_lo), 1, 32));
            b_lo |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_lo), 2, 32));
            b_hi |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_hi), 1, 32));
            b_hi |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_hi), 2, 32));
            if (sub_lane == 0) {
                lds_b[dst_row][2 * t + 0] = b_lo;
                lds_b[dst_row][2 * t + 1] = b_hi;
            }
        }
        if (sub_lane == 0) {
            lds_sb[dst_row] = scale;
        }
    };

    quant_row(lo, n_lo);
    quant_row(hi, 8 + n_lo);
}

// Token-major MoE WHT128(x_f16 * exp_{g,u}_suh) + per-64-group (2.55*rms) IU4 quantization.
// Grid: `(hidden / 128, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_row_tok_iu4_g64_k(
    const __half* __restrict__ x_chunk_f16,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ expert_ids,
    const int* __restrict__ inv_map,
    uint32_t* __restrict__ moe_xh_g_q4,
    float* __restrict__ sx_g,
    uint32_t* __restrict__ moe_xh_u_q4,
    float* __restrict__ sx_u,
    int B,
    int hidden,
    int top_k,
    int total_routed,
    size_t suh_stride_u16
) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g128 = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y) * 8 + wave;
    const int c_off = g128 * 128 + lane * 4;
    if (tok >= B || c_off >= hidden) return;

    const uint2 xv = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(x_chunk_f16) + static_cast<size_t>(tok) * hidden + c_off
    );
    const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
    const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);
    constexpr float kNorm = 0.088388347648f;
    const int k_u32 = hidden >> 3;

#pragma nounroll
    for (int k = 0; k < top_k; ++k) {
        const size_t slot_idx = static_cast<size_t>(tok) * top_k + k;
        const int p = inv_map[slot_idx];
        if (p < 0) continue;
        const int ex = expert_ids[slot_idx];
        const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
        const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(ex) * suh_stride_u16 + c_off);
        const __half2 gp01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&gsv.x));
        const __half2 gp23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&gsv.y));
        const __half2 up01 = __hmul2(xh01, *reinterpret_cast<const __half2*>(&usv.x));
        const __half2 up23 = __hmul2(xh23, *reinterpret_cast<const __half2*>(&usv.y));
        float gv[4] = {
            __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
            __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
        };
        float uv[4] = {
            __half2float(__low2half(up01)), __half2float(__high2half(up01)),
            __half2float(__low2half(up23)), __half2float(__high2half(up23))
        };
        wht128_wave32(gv);
        wht128_wave32(uv);

        auto store_iu4_g64 = [&](float v[4], uint32_t* q4_dst, float* s_dst) {
            v[0] *= kNorm; v[1] *= kNorm; v[2] *= kNorm; v[3] *= kNorm;
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = fmaxf(m, __shfl_xor(m, 8, 32));
            m = fmaxf(m, __shfl_xor(m, 4, 32));
            m = fmaxf(m, __shfl_xor(m, 2, 32));
            m = fmaxf(m, __shfl_xor(m, 1, 32));
            const float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
            const float inv_s = (m > 0.0f) ? (7.0f / m) : 0.0f;
            const uint32_t p16 = clamp_pack_q4_x4(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
            const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
            const uint32_t w0 = p16 | (odd << 16);
            const uint32_t w1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(w0), 2, 32));
            const uint32_t w2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(w0), 4, 32));
            const uint32_t w3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(w1), 4, 32));
            if ((lane & 7) == 0) {
                *reinterpret_cast<uint4*>(
                    q4_dst + static_cast<size_t>(p) * k_u32 + static_cast<size_t>(g128) * 16 + (lane >> 1)
                ) = make_uint4(w0, w1, w2, w3);
            }
            if ((lane & 15) == 0) {
                const int sg = lane >> 4;
                s_dst[static_cast<size_t>(g128 * 2 + sg) * total_routed + p] = scale;
            }
        };
        store_iu4_g64(gv, moe_xh_g_q4, sx_g);
        store_iu4_g64(uv, moe_xh_u_q4, sx_u);
    }
}

// Slice-local MoE WHT128(x_f16 * exp_{g,u}_suh) + per-64-group IU4 quantization for MALL-resident 192_td_iu4.
// Grid: `(hidden / 128, tile_batch, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void moe_prep_xh_slice_iu4_g64_k(
    const __half* __restrict__ x_chunk_f16,
    const uint16_t* __restrict__ exp_g_suh,
    const uint16_t* __restrict__ exp_u_suh,
    const int* __restrict__ sorted_toks,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ moe_xh_g_q4,
    float* __restrict__ sx_g,
    uint32_t* __restrict__ moe_xh_u_q4,
    float* __restrict__ sx_u,
    int hidden,
    int slice_rows,
    size_t suh_stride_u16,
    int tile_start
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = static_cast<int>(blockIdx.y) * 192;

    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int g128 = static_cast<int>(blockIdx.x);
    const int c_off = g128 * 128 + lane * 4;
    if (c_off >= hidden) return;

    const uint2 gsv = *reinterpret_cast<const uint2*>(exp_g_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16 + c_off);
    const uint2 usv = *reinterpret_cast<const uint2*>(exp_u_suh + static_cast<size_t>(wt.expert_id) * suh_stride_u16 + c_off);
    const __half2 g01 = *reinterpret_cast<const __half2*>(&gsv.x);
    const __half2 g23 = *reinterpret_cast<const __half2*>(&gsv.y);
    const __half2 u01 = *reinterpret_cast<const __half2*>(&usv.x);
    const __half2 u23 = *reinterpret_cast<const __half2*>(&usv.y);
    const uint16_t* x_u16 = reinterpret_cast<const uint16_t*>(x_chunk_f16);
    constexpr float kNorm = 0.088388347648f;
    const int k_u32 = hidden >> 3;

    for (int r = wave; r < wt.count; r += 8) {
        const int tok = sorted_toks[wt.start + r];
        const int p = io_start + r;
        const uint2 xv = *reinterpret_cast<const uint2*>(x_u16 + static_cast<size_t>(tok) * hidden + c_off);
        const __half2 xh01 = *reinterpret_cast<const __half2*>(&xv.x);
        const __half2 xh23 = *reinterpret_cast<const __half2*>(&xv.y);
        const __half2 gp01 = __hmul2(xh01, g01);
        const __half2 gp23 = __hmul2(xh23, g23);
        const __half2 up01 = __hmul2(xh01, u01);
        const __half2 up23 = __hmul2(xh23, u23);
        float gv[4] = {
            __half2float(__low2half(gp01)), __half2float(__high2half(gp01)),
            __half2float(__low2half(gp23)), __half2float(__high2half(gp23))
        };
        float uv[4] = {
            __half2float(__low2half(up01)), __half2float(__high2half(up01)),
            __half2float(__low2half(up23)), __half2float(__high2half(up23))
        };
        wht128_wave32(gv);
        wht128_wave32(uv);

        auto store_iu4_g64 = [&](float v[4], uint32_t* q4_dst, float* s_dst) {
            v[0] *= kNorm; v[1] *= kNorm; v[2] *= kNorm; v[3] *= kNorm;
            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            m = fmaxf(m, __shfl_xor(m, 8, 32));
            m = fmaxf(m, __shfl_xor(m, 4, 32));
            m = fmaxf(m, __shfl_xor(m, 2, 32));
            m = fmaxf(m, __shfl_xor(m, 1, 32));
            const float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
            const float inv_s = (m > 0.0f) ? (7.0f / m) : 0.0f;
            const uint32_t p16 = clamp_pack_q4_x4(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
            const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
            const uint32_t w0 = p16 | (odd << 16);
            const uint32_t w1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(w0), 2, 32));
            const uint32_t w2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(w0), 4, 32));
            const uint32_t w3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(w1), 4, 32));
            if ((lane & 7) == 0) {
                *reinterpret_cast<uint4*>(
                    q4_dst + static_cast<size_t>(p) * k_u32 + static_cast<size_t>(g128) * 16 + (lane >> 1)
                ) = make_uint4(w0, w1, w2, w3);
            }
            if ((lane & 15) == 0) {
                const int sg = lane >> 4;
                s_dst[static_cast<size_t>(g128 * 2 + sg) * slice_rows + p] = scale;
            }
        };
        store_iu4_g64(gv, moe_xh_g_q4, sx_g);
        store_iu4_g64(uv, moe_xh_u_q4, sx_u);
    }
}

// Batched EXL3 K4/Mul1 -> g64 (2.55*rms) IU4 weight dequant into contiguous `batch_n` expert buffers.
// Grid: `(out_dim / 128, in_dim / 64, batch_n)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_dequant_moe_batch_iu4_g64_k(
    const uint32_t* __restrict__ exp_tr,
    uint32_t* __restrict__ w_q4_batch,
    float* __restrict__ sw_batch,
    int in_dim,
    int out_dim,
    int e0,
    int exp_mode,
    size_t tr_stride_u32,
    size_t w_q4_exp_stride_u32,
    size_t sw_exp_stride_f32
) {
    const int e_local = static_cast<int>(blockIdx.z);
    const int e_abs = e0 + e_local;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int n_blk = static_cast<int>(blockIdx.x) * 8 + wave;
    const int k64 = static_cast<int>(blockIdx.y);
    const uint32_t a_tiles = static_cast<uint32_t>(in_dim >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_dim >> 4);
    if (static_cast<uint32_t>(n_blk) >= b_tiles || static_cast<uint32_t>(k64 * 4) >= a_tiles) return;

    const uint32_t* tr = exp_tr + static_cast<size_t>(e_abs) * tr_stride_u32;
    uint32_t* w_q4_dst = w_q4_batch + static_cast<size_t>(e_local) * w_q4_exp_stride_u32;
    float* sw_dst = sw_batch + static_cast<size_t>(e_local) * sw_exp_stride_f32;

    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk));
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    const uint32_t prev_lane = static_cast<uint32_t>((lane + 31u) & 31u);

    __half2 lo[4][2];
    __half2 hi[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t a_idx = static_cast<uint32_t>(k64 * 4 + t);
        const uint32_t w1 = is_front8
            ? prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane)
            : prefill_load_nt_u32(tr + static_cast<size_t>(prefill_map_tile(
                  a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
              )) * 32u + lane);
        const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), static_cast<int>(prev_lane), 32));
        const uint32_t q[4] = {
            __builtin_amdgcn_alignbit(w0, w1, 12),
            __builtin_amdgcn_alignbit(w0, w1, 8),
            __builtin_amdgcn_alignbit(w0, w1, 4),
            w1
        };
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = prefill_mul1_hi(q[i]);
            p[i + 4] = prefill_mul1_lo(q[i]);
        }
        lo[t][0] = prefill_mul1_hfma(p[0], p[1]);
        lo[t][1] = prefill_mul1_hfma(p[2], p[3]);
        hi[t][0] = prefill_mul1_hfma(p[4], p[5]);
        hi[t][1] = prefill_mul1_hfma(p[6], p[7]);
    }

    const int n_lo = lane >> 2;
    const int sub_lane = lane & 3;
    const int k_u32 = in_dim >> 3;
    auto store_row = [&](const __half2 h[4][2], int dst_row) {
        float m = 0.0f;
        float sq = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(h[t][0]);
            const float2 f1 = __half22float2(h[t][1]);
            m = fmaxf(m, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        sq += __shfl_xor(sq, 2, 32);
        sq += __shfl_xor(sq, 1, 32);

        const float rms = sqrtf(sq * (1.0f / 64.0f));
        const float clip = fminf(m, 2.55f * rms);
        const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
        const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
        const int shift = sub_lane * 8;
        const int g_row = n_blk * 16 + dst_row;

#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(h[t][0]);
            const float2 f1 = __half22float2(h[t][1]);
            auto q4 = [](float x) -> uint32_t {
#if defined(__AMDGCN__)
                const float c = __builtin_amdgcn_fmed3f(x, -7.0f, 7.0f);
#else
                const float c = fminf(fmaxf(x, -7.0f), 7.0f);
#endif
                return static_cast<uint32_t>(__float2int_rn(c) & 0xF);
            };
            uint32_t b_lo = (q4(f0.x * inv_s) | (q4(f0.y * inv_s) << 4)) << shift;
            uint32_t b_hi = (q4(f1.x * inv_s) | (q4(f1.y * inv_s) << 4)) << shift;
            b_lo |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_lo), 1, 32));
            b_lo |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_lo), 2, 32));
            b_hi |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_hi), 1, 32));
            b_hi |= static_cast<uint32_t>(__shfl_xor(static_cast<int>(b_hi), 2, 32));
            if (sub_lane == t) {
                *reinterpret_cast<uint2*>(
                    w_q4_dst + static_cast<size_t>(g_row) * k_u32 + static_cast<size_t>(k64) * 8 + 2 * t
                ) = make_uint2(b_lo, b_hi);
            }
        }
        if (sub_lane == 0) {
            sw_dst[static_cast<size_t>(k64) * out_dim + g_row] = scale;
        }
    };

    store_row(lo, n_lo);
    store_row(hi, 8 + n_lo);
}

// Grouped MoE Gate M_TILE=128 WMMA_IU4 g64 GEMM consuming pre-dequantized expert batch [e0, e1).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_128_iu4_k(
    const uint32_t* __restrict__ w_q4_batch,
    const float* __restrict__ sw_batch,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int total_routed,
    int e0,
    int e1,
    size_t w_q4_exp_stride_u32,
    size_t sw_exp_stride_f32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < e0 || wt.expert_id >= e1) return;
    const int e_local = wt.expert_id - e0;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;

    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const float* sw_ptr = sw_batch + static_cast<size_t>(e_local) * sw_exp_stride_f32;
    const int k_u32 = hidden >> 3;
    const int load_row = tid >> 1;
    const int load_u4 = (tid & 1) << 2;
    const uint32_t* A_base = xh_g_q4 + static_cast<size_t>(wt.start + load_row) * k_u32 + load_u4;
    const uint32_t* B_base = w_q4_batch + static_cast<size_t>(e_local) * w_q4_exp_stride_u32
        + static_cast<size_t>(n_col0 + load_row) * k_u32 + load_u4;

    auto issue_loads = [&](int k64, int buf) {
        const int ku = k64 * 8;
        const uint4 av = (load_row < wt.count) ? *reinterpret_cast<const uint4*>(A_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bv = (n_col0 + load_row < inter) ? *reinterpret_cast<const uint4*>(B_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row][load_u4]) = av;
        *reinterpret_cast<uint4*>(&s.gemm.b[buf][load_row][load_u4]) = bv;
        if (tid < 128) {
            s.gemm.sa[buf][tid] = (tid < wt.count) ? sx_g[static_cast<size_t>(k64) * total_routed + (wt.start + tid)] : 0.0f;
        } else {
            const int r = tid - 128;
            s.gemm.sb[buf][r] = (n_col0 + r < inter) ? sw_ptr[static_cast<size_t>(k64) * inter + (n_col0 + r)] : 0.0f;
        }
    };

    float facc[4][2][8] = {};
    const int n_k64 = hidden >> 6;
    const int half_lane = lane >> 4;
    issue_loads(0, 0);
    lds_sync();

#pragma nounroll
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        if (k64 + 1 < n_k64) {
            issue_loads(k64 + 1, nxt);
        }
#if defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            i32x8 iacc0 = {};
            i32x8 iacc1 = {};
#pragma nounroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a_tile = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + mt * 16 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b0, iacc0, false);
                iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b1, iacc1, false);
#endif
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sam = s.gemm.sa[cur][w_m * 64 + mt * 16 + 2 * e + half_lane];
                facc[mt][0][e] = __builtin_fmaf(static_cast<float>(iacc0[e]), sam * sb0, facc[mt][0][e]);
                facc[mt][1][e] = __builtin_fmaf(static_cast<float>(iacc1[e]), sam * sb1, facc[mt][1][e]);
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if (k64 + 1 < n_k64) lds_sync();
    }

    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            if (row0 + r < wt.count) {
                const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {gp.x, gp.y, gp.z, gp.w};
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(
                    __float2half_rn(v[0] * kNorm * gs[0]),
                    __float2half_rn(v[1] * kNorm * gs[1])
                );
                const __half2 h23 = __halves2half2(
                    __float2half_rn(v[2] * kNorm * gs[2]),
                    __float2half_rn(v[3] * kNorm * gs[3])
                );
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
    }
}

// Grouped MoE Up + SwiGLU + WHT128 + g64 IU4 quantize consuming pre-dequantized expert batch [e0, e1).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_128_iu4_k(
    const uint32_t* __restrict__ w_q4_batch,
    const float* __restrict__ sw_batch,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int e0,
    int e1,
    size_t w_q4_exp_stride_u32,
    size_t sw_exp_stride_f32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < e0 || wt.expert_id >= e1) return;
    const int e_local = wt.expert_id - e0;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;

    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const float* sw_ptr = sw_batch + static_cast<size_t>(e_local) * sw_exp_stride_f32;
    const int k_u32 = hidden >> 3;
    const int load_row = tid >> 1;
    const int load_u4 = (tid & 1) << 2;
    const uint32_t* A_base = xh_u_q4 + static_cast<size_t>(wt.start + load_row) * k_u32 + load_u4;
    const uint32_t* B_base = w_q4_batch + static_cast<size_t>(e_local) * w_q4_exp_stride_u32
        + static_cast<size_t>(n_col0 + load_row) * k_u32 + load_u4;

    auto issue_loads = [&](int k64, int buf) {
        const int ku = k64 * 8;
        const uint4 av = (load_row < wt.count) ? *reinterpret_cast<const uint4*>(A_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bv = (n_col0 + load_row < inter) ? *reinterpret_cast<const uint4*>(B_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row][load_u4]) = av;
        *reinterpret_cast<uint4*>(&s.gemm.b[buf][load_row][load_u4]) = bv;
        if (tid < 128) {
            s.gemm.sa[buf][tid] = (tid < wt.count) ? sx_u[static_cast<size_t>(k64) * total_routed + (wt.start + tid)] : 0.0f;
        } else {
            const int r = tid - 128;
            s.gemm.sb[buf][r] = (n_col0 + r < inter) ? sw_ptr[static_cast<size_t>(k64) * inter + (n_col0 + r)] : 0.0f;
        }
    };

    float facc[4][2][8] = {};
    const int n_k64 = hidden >> 6;
    const int half_lane = lane >> 4;
    issue_loads(0, 0);
    lds_sync();

#pragma nounroll
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        if (k64 + 1 < n_k64) {
            issue_loads(k64 + 1, nxt);
        }
#if defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            i32x8 iacc0 = {};
            i32x8 iacc1 = {};
#pragma nounroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a_tile = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + mt * 16 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b0, iacc0, false);
                iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b1, iacc1, false);
#endif
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sam = s.gemm.sa[cur][w_m * 64 + mt * 16 + 2 * e + half_lane];
                facc[mt][0][e] = __builtin_fmaf(static_cast<float>(iacc0[e]), sam * sb0, facc[mt][0][e]);
                facc[mt][1][e] = __builtin_fmaf(static_cast<float>(iacc1[e]), sam * sb1, facc[mt][1][e]);
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if (k64 + 1 < n_k64) lds_sync();
    }

    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            if (row0 + r < wt.count) {
                const int row_p = wt.start + row0 + r;
                const size_t gate_off = static_cast<size_t>(row_p) * inter + out_off;
                const uint2 gp = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off
                );
                const float gvals[4] = {
                    f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                    f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                };
                const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float uv[4] = {up.x, up.y, up.z, up.w};
                wht128_wave32(uv);
                float mid[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gv = gvals[i];
                    const float uval = uv[i] * kNorm * us[i];
                    const float act = (gv / (1.0f + __expf(-gv))) * uval;
                    const float a16 = __half2float(__float2half_rn(act));
                    mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                }
                wht128_wave32(mid);
                mid[0] *= kNorm; mid[1] *= kNorm; mid[2] *= kNorm; mid[3] *= kNorm;

                float mm = fmaxf(fmaxf(fabsf(mid[0]), fabsf(mid[1])), fmaxf(fabsf(mid[2]), fabsf(mid[3])));
                float sq = mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2] + mid[3] * mid[3];
                mm = fmaxf(mm, __shfl_xor(mm, 8, 32));
                mm = fmaxf(mm, __shfl_xor(mm, 4, 32));
                mm = fmaxf(mm, __shfl_xor(mm, 2, 32));
                mm = fmaxf(mm, __shfl_xor(mm, 1, 32));
                sq += __shfl_xor(sq, 8, 32);
                sq += __shfl_xor(sq, 4, 32);
                sq += __shfl_xor(sq, 2, 32);
                sq += __shfl_xor(sq, 1, 32);
                const float rms = sqrtf(sq * (1.0f / 64.0f));
                const float clip = fminf(mm, 2.55f * rms);
                const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
                const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
                const uint32_t p16 = clamp_pack_q4_x4(mid[0] * inv_s, mid[1] * inv_s, mid[2] * inv_s, mid[3] * inv_s);
                const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
                if ((lane & 1) == 0) {
                    mid_q4[static_cast<size_t>(row_p) * (inter >> 3) + static_cast<size_t>(n_col0 >> 3) + (lane >> 1)] =
                        p16 | (odd << 16);
                }
                if ((lane & 15) == 0) {
                    sx_mid[static_cast<size_t>((n_col0 >> 6) + (lane >> 4)) * total_routed + row_p] = scale;
                }
            }
        }
    }
}

// Grouped MoE Down M_TILE=128 WMMA_IU4 g64 GEMM consuming pre-dequantized expert batch [e0, e1).
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_128_iu4_k(
    const uint32_t* __restrict__ w_q4_batch,
    const float* __restrict__ sw_batch,
    const uint16_t* __restrict__ exp_d_svh,
    const uint32_t* __restrict__ mid_q4,
    const float* __restrict__ sx_mid,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int total_routed,
    int e0,
    int e1,
    size_t w_q4_exp_stride_u32,
    size_t sw_exp_stride_f32,
    size_t svh_stride_u16
) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < e0 || wt.expert_id >= e1) return;
    const int e_local = wt.expert_id - e0;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;

    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const float* sw_ptr = sw_batch + static_cast<size_t>(e_local) * sw_exp_stride_f32;
    const int k_u32 = inter >> 3;
    const int load_row = tid >> 1;
    const int load_u4 = (tid & 1) << 2;
    const uint32_t* A_base = mid_q4 + static_cast<size_t>(wt.start + load_row) * k_u32 + load_u4;
    const uint32_t* B_base = w_q4_batch + static_cast<size_t>(e_local) * w_q4_exp_stride_u32
        + static_cast<size_t>(n_col0 + load_row) * k_u32 + load_u4;

    auto issue_loads = [&](int k64, int buf) {
        const int ku = k64 * 8;
        const uint4 av = (load_row < wt.count) ? *reinterpret_cast<const uint4*>(A_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 bv = (n_col0 + load_row < hidden) ? *reinterpret_cast<const uint4*>(B_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row][load_u4]) = av;
        *reinterpret_cast<uint4*>(&s.gemm.b[buf][load_row][load_u4]) = bv;
        if (tid < 128) {
            s.gemm.sa[buf][tid] = (tid < wt.count) ? sx_mid[static_cast<size_t>(k64) * total_routed + (wt.start + tid)] : 0.0f;
        } else {
            const int r = tid - 128;
            s.gemm.sb[buf][r] = (n_col0 + r < hidden) ? sw_ptr[static_cast<size_t>(k64) * hidden + (n_col0 + r)] : 0.0f;
        }
    };

    float facc[4][2][8] = {};
    const int n_k64 = inter >> 6;
    const int half_lane = lane >> 4;
    issue_loads(0, 0);
    lds_sync();

#pragma nounroll
    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        if (k64 + 1 < n_k64) {
            issue_loads(k64 + 1, nxt);
        }
#if defined(__AMDGCN__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            i32x8 iacc0 = {};
            i32x8 iacc1 = {};
#pragma nounroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const int ko = k16 * 2;
                const i32x2 a_tile = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + mt * 16 + r16][ko]);
                const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b0, iacc0, false);
                iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b1, iacc1, false);
#endif
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sam = s.gemm.sa[cur][w_m * 64 + mt * 16 + 2 * e + half_lane];
                facc[mt][0][e] = __builtin_fmaf(static_cast<float>(iacc0[e]), sam * sb0, facc[mt][0][e]);
                facc[mt][1][e] = __builtin_fmaf(static_cast<float>(iacc1[e]), sam * sb1, facc[mt][1][e]);
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        if (k64 + 1 < n_k64) lds_sync();
    }

    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            if (row0 + r < wt.count) {
                const int pos_sorted = wt.start + row0 + r;
                const float w_tok = sorted_wts[pos_sorted];
                const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {pv.x, pv.y, pv.z, pv.w};
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(
                    __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                    __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                );
                const __half2 h23 = __halves2half2(
                    __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                    __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                );
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off
                ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
    }
}

__device__ __forceinline__ void prefetch_exl3_k4_4tiles(
    const uint32_t* __restrict__ tr,
    const uint32_t* __restrict__ w_front8_base,
    bool is_front8,
    uint32_t w_b,
    uint32_t a_tiles,
    uint32_t b_tiles,
    uint32_t exp_mode,
    int k64,
    int lane,
    uint32_t out_w1[4]
) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t a_idx = static_cast<uint32_t>(k64 * 4 + t);
        out_w1[t] = is_front8
            ? prefill_load_nt_u32(w_front8_base + static_cast<size_t>(a_idx) * 256u + lane)
            : prefill_load_nt_u32(tr + static_cast<size_t>(prefill_map_tile(
                  a_idx, w_b, a_tiles, b_tiles, exp_mode, 1u
              )) * 32u + lane);
    }
}

__device__ __forceinline__ void decode_exl3_k4_4tiles_to_lds_iu4_g64(
    const uint32_t in_w1[4],
    int lane,
    uint32_t b_lds_16x10[16][10],
    float sb_lds_16[16]
) {
    const int prev_lane = (lane + 31) & 31;
    __half2 lo[4][2];
    __half2 hi[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t w1 = in_w1[t];
        const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), prev_lane, 32));
        const uint32_t q[4] = {
            __builtin_amdgcn_alignbit(w0, w1, 12),
            __builtin_amdgcn_alignbit(w0, w1, 8),
            __builtin_amdgcn_alignbit(w0, w1, 4),
            w1
        };
        uint32_t p[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = prefill_mul1_hi(q[i]);
            p[i + 4] = prefill_mul1_lo(q[i]);
        }
        lo[t][0] = prefill_mul1_hfma(p[0], p[1]);
        lo[t][1] = prefill_mul1_hfma(p[2], p[3]);
        hi[t][0] = prefill_mul1_hfma(p[4], p[5]);
        hi[t][1] = prefill_mul1_hfma(p[6], p[7]);
    }
    const int n_lo = lane >> 2;
    const int sub_lane = lane & 3;
    auto quant_row_to_lds = [&](const __half2 h[4][2], int dst_row) {
        float m = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(__habs2(h[t][0]));
            const float2 f1 = __half22float2(__habs2(h[t][1]));
            m = fmaxf(m, fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)));
        }
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        const float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
        const float inv_s = (m > 0.0f) ? (7.0f / m) : 0.0f;
        uint8_t* const b_u8 = reinterpret_cast<uint8_t*>(&b_lds_16x10[dst_row][0]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(h[t][0]);
            const float2 f1 = __half22float2(h[t][1]);
            auto q4 = [](float x) -> uint32_t {
#if defined(__AMDGCN__)
                const float c = __builtin_amdgcn_fmed3f(x, -7.0f, 7.0f);
#else
                const float c = fminf(fmaxf(x, -7.0f), 7.0f);
#endif
                return static_cast<uint32_t>(__float2int_rn(c) & 0xF);
            };
            b_u8[8 * t + sub_lane]     = static_cast<uint8_t>(q4(f0.x * inv_s) | (q4(f0.y * inv_s) << 4));
            b_u8[8 * t + 4 + sub_lane] = static_cast<uint8_t>(q4(f1.x * inv_s) | (q4(f1.y * inv_s) << 4));
        }
        if (sub_lane == 0) {
            sb_lds_16[dst_row] = scale;
        }
    };
    quant_row_to_lds(lo, n_lo);
    quant_row_to_lds(hi, 8 + n_lo);
}

__device__ __forceinline__ void prefetch_exl3_k5_4tiles(
    const uint32_t* __restrict__ tr,
    const uint32_t* __restrict__ w_front8_base,
    bool is_front8,
    uint32_t w_b,
    uint32_t a_tiles,
    uint32_t b_tiles,
    uint32_t exp_mode,
    int k64,
    int lane,
    uint32_t out_wa[4],
    uint32_t out_wb[4]
) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint32_t a_idx = static_cast<uint32_t>(k64 * 4 + t);
        const uint32_t* const tile = is_front8
            ? (w_front8_base + static_cast<size_t>(a_idx) * 320u)
            : (tr + static_cast<size_t>(prefill_map_tile(
                  a_idx, w_b, a_tiles, b_tiles, exp_mode, 1u
              )) * 40u);
        out_wa[t] = prefill_load_nt_u32(tile + lane);
        out_wb[t] = (lane < 8) ? prefill_load_nt_u32(tile + 32 + lane) : 0u;
    }
}

__device__ __forceinline__ void decode_exl3_k5_4tiles_to_lds_iu4_g64(
    const uint32_t in_wa[4],
    const uint32_t in_wb[4],
    int lane,
    int d0,
    int d1,
    int d2,
    uint32_t sh,
    uint32_t b_lds_16x10[16][10],
    float sb_lds_16[16]
) {
    __half2 lo[4][2];
    __half2 hi[4][2];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        auto get_w = [&](uint32_t wa, uint32_t wb, int idx) -> uint32_t {
            const uint32_t lo_w = static_cast<uint32_t>(__shfl(static_cast<int>(wa), idx & 31, 32));
            const uint32_t hi_w = static_cast<uint32_t>(__shfl(static_cast<int>(wb), idx & 7, 32));
            return (idx < 32) ? lo_w : hi_w;
        };
        const uint32_t w0 = get_w(in_wa[t], in_wb[t], d0);
        const uint32_t w1 = get_w(in_wa[t], in_wb[t], d1);
        const uint32_t w2 = get_w(in_wa[t], in_wb[t], d2);
        const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, sh);
        uint32_t st[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int end = j * 5 + 16;
            if (j == 0) {
                st[0] = a0;
            } else if (end <= 32) {
                st[j] = a0 >> (32 - end);
            } else {
                st[j] = __builtin_amdgcn_alignbit(a0, a1, 64 - end);
            }
        }
        uint32_t p[8];
        p[0] = prefill_mul1_hi(st[0]);
#pragma unroll
        for (int j = 1; j < 8; ++j) {
            p[j] = prefill_mul1_lo(st[j]);
        }
        lo[t][0] = prefill_mul1_hfma(p[0], p[1]);
        lo[t][1] = prefill_mul1_hfma(p[2], p[3]);
        hi[t][0] = prefill_mul1_hfma(p[4], p[5]);
        hi[t][1] = prefill_mul1_hfma(p[6], p[7]);
    }
    const int n_lo = lane >> 2;
    const int sub_lane = lane & 3;
    auto quant_row_to_lds = [&](const __half2 h[4][2], int dst_row) {
        float m = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(__habs2(h[t][0]));
            const float2 f1 = __half22float2(__habs2(h[t][1]));
            m = fmaxf(m, fmaxf(fmaxf(f0.x, f0.y), fmaxf(f1.x, f1.y)));
        }
        m = fmaxf(m, __shfl_xor(m, 2, 32));
        m = fmaxf(m, __shfl_xor(m, 1, 32));
        const float scale = (m > 0.0f) ? (m * (1.0f / 7.0f)) : 0.0f;
        const float inv_s = (m > 0.0f) ? (7.0f / m) : 0.0f;
        uint8_t* const b_u8 = reinterpret_cast<uint8_t*>(&b_lds_16x10[dst_row][0]);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const float2 f0 = __half22float2(h[t][0]);
            const float2 f1 = __half22float2(h[t][1]);
            auto q4 = [](float x) -> uint32_t {
#if defined(__AMDGCN__)
                const float c = __builtin_amdgcn_fmed3f(x, -7.0f, 7.0f);
#else
                const float c = fminf(fmaxf(x, -7.0f), 7.0f);
#endif
                return static_cast<uint32_t>(__float2int_rn(c) & 0xF);
            };
            b_u8[8 * t + sub_lane]     = static_cast<uint8_t>(q4(f0.x * inv_s) | (q4(f0.y * inv_s) << 4));
            b_u8[8 * t + 4 + sub_lane] = static_cast<uint8_t>(q4(f1.x * inv_s) | (q4(f1.y * inv_s) << 4));
        }
        if (sub_lane == 0) {
            sb_lds_16[dst_row] = scale;
        }
    };
    quant_row_to_lds(lo, n_lo);
    quant_row_to_lds(hi, 8 + n_lo);
}

template <typename SharedT>
__device__ __forceinline__ void moe_td_iu4_gemm_loop(
    const uint32_t* __restrict__ exp_tr,
    const uint32_t* __restrict__ A_q,
    const float* __restrict__ sx_a,
    const MoeWorkTile& wt,
    int n_blk0,
    int K,
    int N,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    SharedT& s,
    float (&facc)[4][2][8]
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int load_row = tid >> 1;
    const int load_u4 = (tid & 1) << 2;
    const int k_u32 = K >> 3;

    const int exp_id = __builtin_amdgcn_readfirstlane(wt.expert_id);
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const uint32_t a_tiles = static_cast<uint32_t>(K >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(N >> 4);
    const uint32_t* tr = exp_tr + static_cast<size_t>(exp_id) * tr_stride_u32;
    const bool is_front8 = (exp_mode == 1);
    const uint32_t* const w_front8_base = tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * 32u;
    const uint32_t* A_base = A_q + static_cast<size_t>(wt.start + load_row) * k_u32 + load_u4;

    auto prefetch_a = [&](int k64, uint4& av, float& sa) {
        const int ku = k64 * 8;
        av = (load_row < wt.count) ? *reinterpret_cast<const uint4*>(A_base + ku) : make_uint4(0u, 0u, 0u, 0u);
        if (tid < 128) {
            sa = (tid < wt.count) ? sx_a[static_cast<size_t>(k64) * total_routed + (wt.start + tid)] : 0.0f;
        }
    };
    auto store_a = [&](int buf, const uint4& av, float sa) {
        *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row][load_u4]) = av;
        if (tid < 128) {
            s.gemm.sa[buf][tid] = sa;
        }
    };

    const int n_k64 = K >> 6;
    if (n_k64 > 0) {
        uint32_t w0[4];
        uint4 av0;
        float sa0 = 0.0f;
        prefetch_exl3_k4_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 0, lane, w0);
        prefetch_a(0, av0, sa0);
        decode_exl3_k4_4tiles_to_lds_iu4_g64(w0, lane, &s.gemm.b[0][wave * 16], &s.gemm.sb[0][wave * 16]);
        store_a(0, av0, sa0);
        lds_sync();
    }

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k64 + 1 < n_k64);

        uint32_t nw[4] = {};
        uint4 nav = make_uint4(0u, 0u, 0u, 0u);
        float nsa = 0.0f;
        if (has_nxt) {
            prefetch_exl3_k4_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), k64 + 1, lane, nw);
            prefetch_a(k64 + 1, nav, nsa);
        }

        i32x8 iacc[4][2] = {};
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            const int ko = k16 * 2;
            const i32x2 a0 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 +  0 + r16][ko]);
            const i32x2 a1 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 16 + r16][ko]);
            const i32x2 a2 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 32 + r16][ko]);
            const i32x2 a3 = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][w_m * 64 + 48 + r16][ko]);
            const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
            const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
            iacc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b0, iacc[0][0], false);
            iacc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, b1, iacc[0][1], false);
            iacc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b0, iacc[1][0], false);
            iacc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, b1, iacc[1][1], false);
            iacc[2][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, b0, iacc[2][0], false);
            iacc[2][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a2, true, b1, iacc[2][1], false);
            iacc[3][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, b0, iacc[3][0], false);
            iacc[3][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a3, true, b1, iacc[3][1], false);
#endif
        }
        const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sam = s.gemm.sa[cur][w_m * 64 + mt * 16 + 2 * e + half_lane];
                facc[mt][0][e] = __builtin_fmaf(static_cast<float>(iacc[mt][0][e]), sam * sb0, facc[mt][0][e]);
                facc[mt][1][e] = __builtin_fmaf(static_cast<float>(iacc[mt][1][e]), sam * sb1, facc[mt][1][e]);
            }
        }
        if (has_nxt) {
            decode_exl3_k4_4tiles_to_lds_iu4_g64(nw, lane, &s.gemm.b[nxt][wave * 16], &s.gemm.sb[nxt][wave * 16]);
            store_a(nxt, nav, nsa);
            lds_sync();
        }
    }
}

// Trellis-Direct In-LDS Grouped MoE Gate M_TILE=128 WMMA_IU4 g64 GEMM across all experts.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_gate_128_td_iu4_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int row_base_io = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    float facc[4][2][8] = {};
    moe_td_iu4_gemm_loop(exp_tr, xh_g_q4, sx_g, wt, n_blk0, hidden, inter, total_routed, exp_mode, tr_stride_u32, s, facc);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            if (row0 + r < wt.count) {
                const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {gp.x, gp.y, gp.z, gp.w};
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(
                    __float2half_rn(v[0] * kNorm * gs[0]),
                    __float2half_rn(v[1] * kNorm * gs[1])
                );
                const __half2 h23 = __halves2half2(
                    __float2half_rn(v[2] * kNorm * gs[2]),
                    __float2half_rn(v[3] * kNorm * gs[3])
                );
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(wt.start + row0 + r) * inter + out_off
                ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
    }
}

// Trellis-Direct In-LDS Grouped MoE Up + SwiGLU + WHT128 + g64 IU4 quantize across all experts.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_up_swiglu_128_td_iu4_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int row_base_io = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    float facc[4][2][8] = {};
    moe_td_iu4_gemm_loop(exp_tr, xh_u_q4, sx_u, wt, n_blk0, hidden, inter, total_routed, exp_mode, tr_stride_u32, s, facc);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            if (row0 + r < wt.count) {
                const int row_p = wt.start + row0 + r;
                const size_t gate_off = static_cast<size_t>(row_p) * inter + out_off;
                const uint2 gp = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off
                );
                const float gvals[4] = {
                    f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                    f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                };
                const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float uv[4] = {up.x, up.y, up.z, up.w};
                wht128_wave32(uv);
                float mid[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float gv = gvals[i];
                    const float uval = uv[i] * kNorm * us[i];
                    const float act = (gv / (1.0f + __expf(-gv))) * uval;
                    const float a16 = __half2float(__float2half_rn(act));
                    mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                }
                wht128_wave32(mid);
                mid[0] *= kNorm; mid[1] *= kNorm; mid[2] *= kNorm; mid[3] *= kNorm;

                float mm = fmaxf(fmaxf(fabsf(mid[0]), fabsf(mid[1])), fmaxf(fabsf(mid[2]), fabsf(mid[3])));
                float sq = mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2] + mid[3] * mid[3];
                mm = fmaxf(mm, __shfl_xor(mm, 8, 32));
                mm = fmaxf(mm, __shfl_xor(mm, 4, 32));
                mm = fmaxf(mm, __shfl_xor(mm, 2, 32));
                mm = fmaxf(mm, __shfl_xor(mm, 1, 32));
                sq += __shfl_xor(sq, 8, 32);
                sq += __shfl_xor(sq, 4, 32);
                sq += __shfl_xor(sq, 2, 32);
                sq += __shfl_xor(sq, 1, 32);
                const float rms = sqrtf(sq * (1.0f / 64.0f));
                const float clip = fminf(mm, 2.55f * rms);
                const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
                const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
                const uint32_t p16 = clamp_pack_q4_x4(mid[0] * inv_s, mid[1] * inv_s, mid[2] * inv_s, mid[3] * inv_s);
                const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
                if ((lane & 1) == 0) {
                    mid_q4[static_cast<size_t>(row_p) * (inter >> 3) + static_cast<size_t>(n_col0 >> 3) + (lane >> 1)] =
                        p16 | (odd << 16);
                }
                if ((lane & 15) == 0) {
                    sx_mid[static_cast<size_t>((n_col0 >> 6) + (lane >> 4)) * total_routed + row_p] = scale;
                }
            }
        }
    }
}

// Trellis-Direct In-LDS Grouped MoE Down M_TILE=128 WMMA_IU4 g64 GEMM across all experts.
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void exl3_wmma_moe_down_128_td_iu4_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const uint32_t* __restrict__ mid_q4,
    const float* __restrict__ sx_mid,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int row_base_io = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ union {
        struct {
            alignas(16) uint32_t a[2][128][10]; // 10,240 B
            alignas(16) uint32_t b[2][128][10]; // 10,240 B
            float sa[2][128];                   // 1,024 B
            float sb[2][128];                   // 1,024 B
        } gemm;                                 // 22,528 B
        float ep[32][132];                      // 16,896 B
    } s;

    float facc[4][2][8] = {};
    moe_td_iu4_gemm_loop(exp_tr, mid_q4, sx_mid, wt, n_blk0, inter, hidden, total_routed, exp_mode, tr_stride_u32, s, facc);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

    for (int pass = 0; pass < 4; ++pass) {
        const int row0 = pass * 32;
        if (row0 >= wt.count) break;
        lds_sync();
        if (w_m == (pass >> 1)) {
            const int mt0 = (pass & 1) * 2;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[mt0 + mt][ct][e];
                    }
                }
            }
        }
        lds_sync();
        for (int p = 0; p < 4; ++p) {
            const int r = p * 8 + wave;
            if (row0 + r < wt.count) {
                const int pos_sorted = wt.start + row0 + r;
                const float w_tok = sorted_wts[pos_sorted];
                const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                float v[4] = {pv.x, pv.y, pv.z, pv.w};
                wht128_wave32(v);
                const __half2 h01 = __halves2half2(
                    __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                    __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                );
                const __half2 h23 = __halves2half2(
                    __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                    __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                );
                *reinterpret_cast<uint2*>(
                    reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off
                ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
            }
        }
    }
}

union MoeTd192Shared {
    struct {
        alignas(16) uint32_t a[2][192][10]; // 15,360 B
        alignas(16) uint32_t b[2][128][10]; // 10,240 B
        float sa[2][192];                   //  1,536 B
        float sb[2][128];                   //  1,024 B
    } gemm;                                 // 28,160 B
    float ep[32][132];                      // 16,896 B
};

template <int K2 = 8, typename SharedT>
__device__ __forceinline__ void moe_td_192_iu4_gemm_loop(
    const uint32_t* __restrict__ exp_tr,
    const uint32_t* __restrict__ A_q,
    const float* __restrict__ sx_a,
    const MoeWorkTile& wt,
    int io_start,
    int n_blk0,
    int K,
    int N,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    SharedT& s,
    float (&facc)[6][2][8]
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int load_row0 = tid >> 1;
    const int k_u32 = K >> 3;
    const int n_rt = __builtin_amdgcn_readfirstlane((wt.count + 63) >> 6);

    const int exp_id = __builtin_amdgcn_readfirstlane(wt.expert_id);
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const uint32_t a_tiles = static_cast<uint32_t>(K >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(N >> 4);
    const uint32_t* tr = exp_tr + static_cast<size_t>(exp_id) * tr_stride_u32;
    const bool is_front8 = (exp_mode == 1);
    constexpr uint32_t kWords = (K2 == 10) ? 40u : 32u;
    const uint32_t* const w_front8_base = tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * kWords;
    const uint32_t* const A_base0 = A_q + static_cast<size_t>(io_start + load_row0) * k_u32 + ((tid & 1) << 2);

    int k5_d0 = 0, k5_d1 = 0, k5_d2 = 0;
    uint32_t k5_sh = 0u;
    if constexpr (K2 == 10) {
        const int e0 = (8 * lane + 1) * 5;
        const int s_bit = e0 - 16;
        const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
        k5_d0 = ((dw % 40) + 40) % 40;
        k5_d1 = (k5_d0 + 1 < 40) ? (k5_d0 + 1) : (k5_d0 + 1 - 40);
        k5_d2 = (k5_d0 + 2 < 40) ? (k5_d0 + 2) : (k5_d0 + 2 - 40);
        k5_sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));
    }

    auto prefetch_a = [&](int k64, uint4& av0, uint4& av1) {
        const int ku = k64 * 8;
        av0 = (load_row0 < wt.count) ? *reinterpret_cast<const uint4*>(A_base0 + ku) : make_uint4(0u, 0u, 0u, 0u);
        av1 = (n_rt == 3 && tid < 128 && (128 + load_row0) < wt.count)
            ? *reinterpret_cast<const uint4*>(A_base0 + static_cast<size_t>(128) * k_u32 + ku)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a = [&](int buf, int k64, const uint4& av0, const uint4& av1) {
        const int lu4 = (tid & 1) << 2;
        *reinterpret_cast<uint4*>(&s.gemm.a[buf][load_row0][lu4]) = av0;
        if (n_rt == 3 && tid < 128) {
            *reinterpret_cast<uint4*>(&s.gemm.a[buf][128 + load_row0][lu4]) = av1;
        }
        if (tid < n_rt * 64) {
            s.gemm.sa[buf][tid] = (tid < wt.count) ? sx_a[static_cast<size_t>(k64) * total_routed + (io_start + tid)] : 0.0f;
        }
    };

    const int n_k64 = K >> 6;
    if (n_k64 > 0) {
        uint4 av0, av1;
        if constexpr (K2 == 8) {
            uint32_t w0[4];
            prefetch_exl3_k4_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 0, lane, w0);
            prefetch_a(0, av0, av1);
            decode_exl3_k4_4tiles_to_lds_iu4_g64(w0, lane, &s.gemm.b[0][wave * 16], &s.gemm.sb[0][wave * 16]);
        } else {
            uint32_t w0a[4], w0b[4];
            prefetch_exl3_k5_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 0, lane, w0a, w0b);
            prefetch_a(0, av0, av1);
            decode_exl3_k5_4tiles_to_lds_iu4_g64(w0a, w0b, lane, k5_d0, k5_d1, k5_d2, k5_sh, &s.gemm.b[0][wave * 16], &s.gemm.sb[0][wave * 16]);
        }
        store_a(0, 0, av0, av1);
        lds_sync();
    }

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k64 + 1 < n_k64);

        uint32_t nw[4] = {};
        uint32_t nwb[4] = {};
        if (has_nxt) {
            if constexpr (K2 == 8) {
                prefetch_exl3_k4_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), k64 + 1, lane, nw);
            } else {
                prefetch_exl3_k5_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), k64 + 1, lane, nw, nwb);
            }
        }

        const float sb0 = s.gemm.sb[cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int rt = 0; rt < 3; ++rt) {
            if (rt < n_rt) {
                const int row_base = rt * 64 + w_m * 32;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    i32x8 iacc0 = {};
                    i32x8 iacc1 = {};
#pragma unroll
                    for (int k16 = 0; k16 < 4; ++k16) {
                        const int ko = k16 * 2;
                        const i32x2 a_tile = *reinterpret_cast<const i32x2*>(&s.gemm.a[cur][row_base + mt * 16 + r16][ko]);
                        const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 +  0 + r16][ko]);
                        const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                        iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b0, iacc0, false);
                        iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b1, iacc1, false);
#endif
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float sam = s.gemm.sa[cur][row_base + mt * 16 + 2 * e + half_lane];
                        facc[rt * 2 + mt][0][e] = __builtin_fmaf(static_cast<float>(iacc0[e]), sam * sb0, facc[rt * 2 + mt][0][e]);
                        facc[rt * 2 + mt][1][e] = __builtin_fmaf(static_cast<float>(iacc1[e]), sam * sb1, facc[rt * 2 + mt][1][e]);
                    }
                }
            }
        }
        if (has_nxt) {
            uint4 nav0, nav1;
            prefetch_a(k64 + 1, nav0, nav1);
            if constexpr (K2 == 8) {
                decode_exl3_k4_4tiles_to_lds_iu4_g64(nw, lane, &s.gemm.b[nxt][wave * 16], &s.gemm.sb[nxt][wave * 16]);
            } else {
                decode_exl3_k5_4tiles_to_lds_iu4_g64(nw, nwb, lane, k5_d0, k5_d1, k5_d2, k5_sh, &s.gemm.b[nxt][wave * 16], &s.gemm.sb[nxt][wave * 16]);
            }
            store_a(nxt, k64 + 1, nav0, nav1);
            lds_sync();
        }
    }
}

template <int K2>
__device__ __forceinline__ void exl3_wmma_moe_gate_192_td_iu4_impl(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ MoeTd192Shared s;
    float facc[6][2][8] = {};
    moe_td_192_iu4_gemm_loop<K2>(exp_tr, xh_g_q4, sx_g, wt, io_start, n_blk0, hidden, inter, total_routed, exp_mode, tr_stride_u32, s, facc);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int rt = pass >> 1;
            const int owner_wm = pass & 1;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[rt * 2 + mt][ct][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + wave;
                if (row0 + r < wt.count) {
                    const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float v[4] = {gp.x, gp.y, gp.z, gp.w};
                    wht128_wave32(v);
                    const __half2 h01 = __halves2half2(
                        __float2half_rn(v[0] * kNorm * gs[0]),
                        __float2half_rn(v[1] * kNorm * gs[1])
                    );
                    const __half2 h23 = __halves2half2(
                        __float2half_rn(v[2] * kNorm * gs[2]),
                        __float2half_rn(v[3] * kNorm * gs[3])
                    );
                    *reinterpret_cast<uint2*>(
                        reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(io_start + row0 + r) * inter + out_off
                    ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_192_td_iu4_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_gate_192_td_iu4_impl<8>(exp_tr, exp_g_svh, xh_g_q4, sx_g, work_tiles, num_work_tiles, moe_gate_f16, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, tile_start, local_io);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_192_td_iu4_k5_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_gate_192_td_iu4_impl<10>(exp_tr, exp_g_svh, xh_g_q4, sx_g, work_tiles, num_work_tiles, moe_gate_f16, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, tile_start, local_io);
}

template <int K2>
__device__ __forceinline__ void exl3_wmma_moe_up_swiglu_192_td_iu4_impl(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ MoeTd192Shared s;
    float facc[6][2][8] = {};
    moe_td_192_iu4_gemm_loop<K2>(exp_tr, xh_u_q4, sx_u, wt, io_start, n_blk0, hidden, inter, total_routed, exp_mode, tr_stride_u32, s, facc);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int rt = pass >> 1;
            const int owner_wm = pass & 1;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[rt * 2 + mt][ct][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + wave;
                if (row0 + r < wt.count) {
                    const int row_p = io_start + row0 + r;
                    const size_t gate_off = static_cast<size_t>(row_p) * inter + out_off;
                    const uint2 gp = *reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off
                    );
                    const float gvals[4] = {
                        f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                        f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                    };
                    const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float uv[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(uv);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gv = gvals[i];
                        const float uval = uv[i] * kNorm * us[i];
                        const float act = (gv / (1.0f + __expf(-gv))) * uval;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    mid[0] *= kNorm; mid[1] *= kNorm; mid[2] *= kNorm; mid[3] *= kNorm;

                    float mm = fmaxf(fmaxf(fabsf(mid[0]), fabsf(mid[1])), fmaxf(fabsf(mid[2]), fabsf(mid[3])));
                    float sq = mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2] + mid[3] * mid[3];
                    mm = fmaxf(mm, __shfl_xor(mm, 8, 32));
                    mm = fmaxf(mm, __shfl_xor(mm, 4, 32));
                    mm = fmaxf(mm, __shfl_xor(mm, 2, 32));
                    mm = fmaxf(mm, __shfl_xor(mm, 1, 32));
                    sq += __shfl_xor(sq, 8, 32);
                    sq += __shfl_xor(sq, 4, 32);
                    sq += __shfl_xor(sq, 2, 32);
                    sq += __shfl_xor(sq, 1, 32);
                    const float rms = sqrtf(sq * (1.0f / 64.0f));
                    const float clip = fminf(mm, 2.55f * rms);
                    const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
                    const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
                    const uint32_t p16 = clamp_pack_q4_x4(mid[0] * inv_s, mid[1] * inv_s, mid[2] * inv_s, mid[3] * inv_s);
                    const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
                    if ((lane & 1) == 0) {
                        mid_q4[static_cast<size_t>(row_p) * (inter >> 3) + static_cast<size_t>(n_col0 >> 3) + (lane >> 1)] =
                            p16 | (odd << 16);
                    }
                    if ((lane & 15) == 0) {
                        sx_mid[static_cast<size_t>((n_col0 >> 6) + (lane >> 4)) * total_routed + row_p] = scale;
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_192_td_iu4_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_up_swiglu_192_td_iu4_impl<8>(exp_tr, exp_u_svh, exp_d_suh, xh_u_q4, sx_u, moe_gate_f16, work_tiles, num_work_tiles, mid_q4, sx_mid, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, tile_start, local_io);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_192_td_iu4_k5_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_up_swiglu_192_td_iu4_impl<10>(exp_tr, exp_u_svh, exp_d_suh, xh_u_q4, sx_u, moe_gate_f16, work_tiles, num_work_tiles, mid_q4, sx_mid, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, tile_start, local_io);
}

template <int K2>
__device__ __forceinline__ void exl3_wmma_moe_down_192_td_iu4_impl(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const uint32_t* __restrict__ mid_q4,
    const float* __restrict__ sx_mid,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    float* __restrict__ y_moe_scale_f32_opt,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ MoeTd192Shared s;
    float facc[6][2][8] = {};
    moe_td_192_iu4_gemm_loop<K2>(exp_tr, mid_q4, sx_mid, wt, io_start, n_blk0, inter, hidden, total_routed, exp_mode, tr_stride_u32, s, facc);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int w_m = wave >> 2;
    const int w_n = wave & 3;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int rt = pass >> 1;
            const int owner_wm = pass & 1;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[rt * 2 + mt][ct][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 4; ++p) {
                const int r = p * 8 + wave;
                if (row0 + r < wt.count) {
                    const int pos_sorted = wt.start + row0 + r;
                    const float w_tok = sorted_wts[pos_sorted];
                    const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                    float v[4] = {pv.x, pv.y, pv.z, pv.w};
                    wht128_wave32(v);
                    const float o0 = w_tok * (v[0] * kNorm * sv_f[0]);
                    const float o1 = w_tok * (v[1] * kNorm * sv_f[1]);
                    const float o2 = w_tok * (v[2] * kNorm * sv_f[2]);
                    const float o3 = w_tok * (v[3] * kNorm * sv_f[3]);
                    if (y_moe_scale_f32_opt) {
                        float mx = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
#pragma unroll
                        for (int off_s = 16; off_s > 0; off_s >>= 1) {
                            mx = fmaxf(mx, __shfl_xor(mx, off_s, 32));
                        }
                        const float sc = (mx > 0.0f) ? (mx * (1.0f / 127.0f)) : 0.0f;
                        const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                        auto q8 = [](float x) -> uint32_t {
#if defined(__AMDGCN__)
                            const float c = __builtin_amdgcn_fmed3f(x, -127.0f, 127.0f);
#else
                            const float c = fminf(fmaxf(x, -127.0f), 127.0f);
#endif
                            return static_cast<uint32_t>(static_cast<int8_t>(__float2int_rn(c))) & 0xFFu;
                        };
                        const uint32_t pk = q8(o0 * inv) | (q8(o1 * inv) << 8) | (q8(o2 * inv) << 16) | (q8(o3 * inv) << 24);
                        reinterpret_cast<uint32_t*>(y_moe_f16)[(static_cast<size_t>(pos_sorted) * hidden + out_off) >> 2] = pk;
                        if (lane == 0) {
                            y_moe_scale_f32_opt[static_cast<size_t>(pos_sorted) * (hidden >> 7) + (n_col0 >> 7)] = sc;
                        }
                    } else {
                        const __half2 h01 = __halves2half2(__float2half_rn(o0), __float2half_rn(o1));
                        const __half2 h23 = __halves2half2(__float2half_rn(o2), __float2half_rn(o3));
                        *reinterpret_cast<uint2*>(
                            reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off
                        ) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_td_iu4_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const uint32_t* __restrict__ mid_q4,
    const float* __restrict__ sx_mid,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    float* __restrict__ y_moe_scale_f32_opt,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_down_192_td_iu4_impl<8>(exp_tr, exp_d_svh, mid_q4, sx_mid, sorted_wts, work_tiles, num_work_tiles, y_moe_f16, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, y_moe_scale_f32_opt, tile_start, local_io);
}

extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_td_iu4_k5_k(
    const uint32_t* __restrict__ exp_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const uint32_t* __restrict__ mid_q4,
    const float* __restrict__ sx_mid,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    float* __restrict__ y_moe_scale_f32_opt,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_down_192_td_iu4_impl<10>(exp_tr, exp_d_svh, mid_q4, sx_mid, sorted_wts, work_tiles, num_work_tiles, y_moe_f16, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, y_moe_scale_f32_opt, tile_start, local_io);
}

union MoeTd192PairShared {
    struct {
        alignas(16) uint32_t a[2][2][192][10]; // 30,720 B ([side][buf][192][10])
        alignas(16) uint32_t b[2][2][128][10]; // 20,480 B ([side][buf][128][10])
        float sa[2][2][192];                   //  3,072 B
        float sb[2][2][128];                   //  2,048 B
    } gemm;                                    // 56,320 B (<= 65,536 B, 1 block/CU = 16 waves/CU)
    float ep[2][32][132];                      // 33,792 B ([side][32][132])
};

// Fused Trellis-Direct In-LDS Paired Gate+Up+SwiGLU+WHT128+g64 IU4 M_TILE=192 WMMA_IU4 kernel.
// Waves 0..7 compute Gate, Waves 8..15 compute Up over the same MoeWorkTile in lockstep,
// eliminating moe_gate_f16 (~20.2 GB DRAM R+W + 48 barriers) at exact 192_td_iu4 arithmetic.
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(512, 1, 1)`.
template <int K2>
__device__ __forceinline__ void exl3_wmma_moe_pair_192_td_iu4_impl(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int row_base_io = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ MoeTd192PairShared s;
    float facc[6][2][8] = {};

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_global = tid >> 5;  // 0..15
    const int side = tid >> 8;         // 0 = gate, 1 = up
    const int tid_s = tid & 255;       // 0..255
    const int w_local = tid_s >> 5;    // 0..7
    const int lane = tid_s & 31;
    const int w_m = w_local >> 2;      // 0..1
    const int w_n = w_local & 3;       // 0..3
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int load_row0 = tid_s >> 1;
    const int lu4 = (tid_s & 1) << 2;
    const int k_u32 = hidden >> 3;
    const int n_rt = __builtin_amdgcn_readfirstlane((wt.count + 63) >> 6);

    const int exp_id = __builtin_amdgcn_readfirstlane(wt.expert_id);
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + w_local));
    const uint32_t a_tiles = static_cast<uint32_t>(hidden >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(inter >> 4);
    const uint32_t* const tr = (side == 0 ? exp_g_tr : exp_u_tr) + static_cast<size_t>(exp_id) * tr_stride_u32;
    const bool is_front8 = (exp_mode == 1);
    constexpr uint32_t kWords = (K2 == 10) ? 40u : 32u;
    const uint32_t* const w_front8_base = tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * kWords;
    const uint32_t* const A_q = (side == 0 ? xh_g_q4 : xh_u_q4);
    const float* const sx_a = (side == 0 ? sx_g : sx_u);
    const uint32_t* const A_base0 = A_q + static_cast<size_t>(row_base_io + load_row0) * k_u32 + lu4;

    int k5_d0 = 0, k5_d1 = 0, k5_d2 = 0;
    uint32_t k5_sh = 0u;
    if constexpr (K2 == 10) {
        const int e0 = (8 * lane + 1) * 5;
        const int s_bit = e0 - 16;
        const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
        k5_d0 = ((dw % 40) + 40) % 40;
        k5_d1 = (k5_d0 + 1 < 40) ? (k5_d0 + 1) : (k5_d0 + 1 - 40);
        k5_d2 = (k5_d0 + 2 < 40) ? (k5_d0 + 2) : (k5_d0 + 2 - 40);
        k5_sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));
    }

    auto prefetch_a = [&](int k64, uint4& av0, uint4& av1) {
        const int ku = k64 * 8;
        av0 = (load_row0 < wt.count) ? *reinterpret_cast<const uint4*>(A_base0 + ku) : make_uint4(0u, 0u, 0u, 0u);
        av1 = (n_rt == 3 && tid_s < 128 && (128 + load_row0) < wt.count)
            ? *reinterpret_cast<const uint4*>(A_base0 + static_cast<size_t>(128) * k_u32 + ku)
            : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_a = [&](int buf, int k64, const uint4& av0, const uint4& av1) {
        *reinterpret_cast<uint4*>(&s.gemm.a[side][buf][load_row0][lu4]) = av0;
        if (n_rt == 3 && tid_s < 128) {
            *reinterpret_cast<uint4*>(&s.gemm.a[side][buf][128 + load_row0][lu4]) = av1;
        }
        if (tid_s < n_rt * 64) {
            s.gemm.sa[side][buf][tid_s] = (tid_s < wt.count) ? sx_a[static_cast<size_t>(k64) * total_routed + (row_base_io + tid_s)] : 0.0f;
        }
    };

    const int n_k64 = hidden >> 6;
    if (n_k64 > 0) {
        uint4 av0, av1;
        prefetch_a(0, av0, av1);
        if constexpr (K2 == 8) {
            uint32_t w0[4];
            prefetch_exl3_k4_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 0, lane, w0);
            decode_exl3_k4_4tiles_to_lds_iu4_g64(w0, lane, &s.gemm.b[side][0][w_local * 16], &s.gemm.sb[side][0][w_local * 16]);
        } else {
            uint32_t w0a[4], w0b[4];
            prefetch_exl3_k5_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 0, lane, w0a, w0b);
            decode_exl3_k5_4tiles_to_lds_iu4_g64(w0a, w0b, lane, k5_d0, k5_d1, k5_d2, k5_sh, &s.gemm.b[side][0][w_local * 16], &s.gemm.sb[side][0][w_local * 16]);
        }
        store_a(0, 0, av0, av1);
        lds_sync();
    }

    for (int k64 = 0; k64 < n_k64; ++k64) {
        const int cur = k64 & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (k64 + 1 < n_k64);

        uint32_t nw[4] = {};
        uint32_t nwb[4] = {};
        if (has_nxt) {
            if constexpr (K2 == 8) {
                prefetch_exl3_k4_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), k64 + 1, lane, nw);
            } else {
                prefetch_exl3_k5_4tiles(tr, w_front8_base, is_front8, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), k64 + 1, lane, nw, nwb);
            }
        }

        const float sb0 = s.gemm.sb[side][cur][w_n * 32 +  0 + r16];
        const float sb1 = s.gemm.sb[side][cur][w_n * 32 + 16 + r16];
#pragma unroll
        for (int rt = 0; rt < 3; ++rt) {
            if (rt < n_rt) {
                const int row_base = rt * 64 + w_m * 32;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    i32x8 iacc0 = {};
                    i32x8 iacc1 = {};
#pragma unroll
                    for (int k16 = 0; k16 < 4; ++k16) {
                        const int ko = k16 * 2;
                        const i32x2 a_tile = *reinterpret_cast<const i32x2*>(&s.gemm.a[side][cur][row_base + mt * 16 + r16][ko]);
                        const i32x2 b0 = *reinterpret_cast<const i32x2*>(&s.gemm.b[side][cur][w_n * 32 +  0 + r16][ko]);
                        const i32x2 b1 = *reinterpret_cast<const i32x2*>(&s.gemm.b[side][cur][w_n * 32 + 16 + r16][ko]);
#if defined(__AMDGCN__)
                        iacc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b0, iacc0, false);
                        iacc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a_tile, true, b1, iacc1, false);
                        __builtin_amdgcn_sched_barrier(0);
#endif
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float sam = s.gemm.sa[side][cur][row_base + mt * 16 + 2 * e + half_lane];
                        facc[rt * 2 + mt][0][e] = __builtin_fmaf(static_cast<float>(iacc0[e]), sam * sb0, facc[rt * 2 + mt][0][e]);
                        facc[rt * 2 + mt][1][e] = __builtin_fmaf(static_cast<float>(iacc1[e]), sam * sb1, facc[rt * 2 + mt][1][e]);
                    }
                }
            }
        }
        if (has_nxt) {
            uint4 nav0, nav1;
            prefetch_a(k64 + 1, nav0, nav1);
            if constexpr (K2 == 8) {
                decode_exl3_k4_4tiles_to_lds_iu4_g64(nw, lane, &s.gemm.b[side][nxt][w_local * 16], &s.gemm.sb[side][nxt][w_local * 16]);
            } else {
                decode_exl3_k5_4tiles_to_lds_iu4_g64(nw, nwb, lane, k5_d0, k5_d1, k5_d2, k5_sh, &s.gemm.b[side][nxt][w_local * 16], &s.gemm.sb[side][nxt][w_local * 16]);
            }
            store_a(nxt, k64 + 1, nav0, nav1);
            lds_sync();
        }
    }

    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(exp_id) * svh_stride_u16;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(exp_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(exp_id) * svh_stride_u16;
    const uint2 gsv = exp_g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 usv = exp_u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = exp_d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);

#pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
        const int row0 = pass * 32;
        if (row0 < wt.count) {
            const int rt = pass >> 1;
            const int owner_wm = pass & 1;
            lds_sync();
            if (w_m == owner_wm) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[side][mt * 16 + 2 * e + half_lane][w_n * 32 + ct * 16 + n_in16] = facc[rt * 2 + mt][ct][e];
                        }
                    }
                }
            }
            lds_sync();
            for (int p = 0; p < 2; ++p) {
                const int r = p * 16 + wave_global;
                if (row0 + r < wt.count) {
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
                    const int row_p = row_base_io + row0 + r;
                    const float4 gp = *reinterpret_cast<const float4*>(&s.ep[0][r][lane * 4]);
                    const float4 up = *reinterpret_cast<const float4*>(&s.ep[1][r][lane * 4]);
                    float gv[4] = {gp.x, gp.y, gp.z, gp.w};
                    float uv[4] = {up.x, up.y, up.z, up.w};
                    wht128_wave32(gv);
                    wht128_wave32(uv);
                    float mid[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gval = __half2float(__float2half_rn(gv[i] * kNorm * gs[i]));
                        const float uval = uv[i] * kNorm * us[i];
                        const float act = (gval / (1.0f + __expf(-gval))) * uval;
                        const float a16 = __half2float(__float2half_rn(act));
                        mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                    }
                    wht128_wave32(mid);
                    mid[0] *= kNorm; mid[1] *= kNorm; mid[2] *= kNorm; mid[3] *= kNorm;

                    float mm = fmaxf(fmaxf(fabsf(mid[0]), fabsf(mid[1])), fmaxf(fabsf(mid[2]), fabsf(mid[3])));
                    float sq = mid[0] * mid[0] + mid[1] * mid[1] + mid[2] * mid[2] + mid[3] * mid[3];
                    mm = fmaxf(mm, __shfl_xor(mm, 8, 32));
                    mm = fmaxf(mm, __shfl_xor(mm, 4, 32));
                    mm = fmaxf(mm, __shfl_xor(mm, 2, 32));
                    mm = fmaxf(mm, __shfl_xor(mm, 1, 32));
                    sq += __shfl_xor(sq, 8, 32);
                    sq += __shfl_xor(sq, 4, 32);
                    sq += __shfl_xor(sq, 2, 32);
                    sq += __shfl_xor(sq, 1, 32);
                    const float rms = sqrtf(sq * (1.0f / 64.0f));
                    const float clip = fminf(mm, 2.55f * rms);
                    const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
                    const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
                    const uint32_t p16 = clamp_pack_q4_x4(mid[0] * inv_s, mid[1] * inv_s, mid[2] * inv_s, mid[3] * inv_s);
                    const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
                    if ((lane & 1) == 0) {
                        mid_q4[static_cast<size_t>(row_p) * (inter >> 3) + static_cast<size_t>(n_col0 >> 3) + (lane >> 1)] =
                            p16 | (odd << 16);
                    }
                    if ((lane & 15) == 0) {
                        sx_mid[static_cast<size_t>((n_col0 >> 6) + (lane >> 4)) * total_routed + row_p] = scale;
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_pair_192_td_iu4_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_pair_192_td_iu4_impl<8>(exp_g_tr, exp_g_svh, exp_u_tr, exp_u_svh, exp_d_suh, xh_g_q4, sx_g, xh_u_q4, sx_u, work_tiles, num_work_tiles, mid_q4, sx_mid, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, tile_start, local_io);
}

extern "C" __global__ __launch_bounds__(512, 1)
void exl3_wmma_moe_pair_192_td_iu4_k5_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const uint32_t* __restrict__ xh_g_q4,
    const float* __restrict__ sx_g,
    const uint32_t* __restrict__ xh_u_q4,
    const float* __restrict__ sx_u,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    uint32_t* __restrict__ mid_q4,
    float* __restrict__ sx_mid,
    int hidden,
    int inter,
    int total_routed,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    exl3_wmma_moe_pair_192_td_iu4_impl<10>(exp_g_tr, exp_g_svh, exp_u_tr, exp_u_svh, exp_d_suh, xh_g_q4, sx_g, xh_u_q4, sx_u, work_tiles, num_work_tiles, mid_q4, sx_mid, hidden, inter, total_routed, exp_mode, tr_stride_u32, svh_stride_u16, tile_start, local_io);
}

union Moe192GenSmem {
    struct {
        alignas(16) uint16_t b[2][128][32];
        alignas(16) uint16_t a[192][32];
    } gemm;
    float ep[32][132];
};

__device__ __forceinline__ void moe_192_gen_kloop(
    const uint32_t* __restrict__ w_tr,
    const uint16_t* __restrict__ a_u16,
    int wt_count,
    int io_start,
    int n_blk0,
    int k_elems,
    int out_elems,
    int exp_k2,
    int exp_mode,
    int wave,
    int lane,
    Moe192GenSmem& s,
    f32x8 (&acc)[3][4]
) {
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const uint32_t a_tiles = static_cast<uint32_t>(k_elems >> 4);
    const uint32_t b_tiles = static_cast<uint32_t>(out_elems >> 4);
    const uint32_t w_b = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(n_blk0 + wave));
    const bool is_front8 = (exp_mode == 1);
    const int n_words = 4 * exp_k2;
    const int k_floor = exp_k2 >> 1;
    const int e0 = (8 * lane + 1) * k_floor;
    const int s_bit = e0 - 16;
    const int dw = (s_bit - 1 >= 0) ? ((s_bit - 1) >> 5) : -((32 - s_bit) >> 5);
    const int d0 = ((dw % n_words) + n_words) % n_words;
    const int d1 = (d0 + 1 < n_words) ? (d0 + 1) : (d0 + 1 - n_words);
    const int d2 = (d0 + 2 < n_words) ? (d0 + 2) : (d0 + 2 - n_words);
    const uint32_t sh = 32u - static_cast<uint32_t>(s_bit - (dw << 5));
    const uint32_t* const w_front8_base =
        w_tr + static_cast<size_t>(((w_b >> 3) * a_tiles) * 8u + (w_b & 7u)) * n_words;

    auto load_w_words = [&](uint32_t a_idx, uint32_t& o0, uint32_t& o1, uint32_t& o2) {
        const uint32_t* tile;
        if (is_front8) {
            tile = w_front8_base + static_cast<size_t>(a_idx) * (8u * n_words);
        } else {
            const uint32_t t_idx = prefill_map_tile(
                a_idx, w_b, a_tiles, b_tiles, static_cast<uint32_t>(exp_mode), 1u
            );
            tile = w_tr + static_cast<size_t>(t_idx) * n_words;
        }
        if (exp_k2 == 8) {
            o1 = prefill_load_nt_u32(tile + lane);
            o0 = prefill_load_nt_u32(tile + ((lane + 31u) & 31u));
            o2 = 0u;
        } else {
            o0 = prefill_load_nt_u32(tile + d0);
            o1 = prefill_load_nt_u32(tile + d1);
            o2 = (exp_k2 > 8) ? prefill_load_nt_u32(tile + d2) : 0u;
        }
    };

    const int a_r = static_cast<int>(threadIdx.x) >> 2;
    const int a_c8 = (static_cast<int>(threadIdx.x) & 3) << 3;
    const int a_sh0 = ((a_r >> 1) & 3) << 3;
    const int a_sh1 = (((64 + a_r) >> 1) & 3) << 3;
    const int a_sh2 = (((128 + a_r) >> 1) & 3) << 3;

    auto run_k_loop = [&](auto num_rt_tag) {
        constexpr int NumRT = decltype(num_rt_tag)::value;
        auto prefetch_a_k32 = [&](size_t k_off, uint4& a0, uint4& a1, uint4& a2) {
            const bool k_ok = (k_off + a_c8 < static_cast<size_t>(k_elems));
            a0 = ((NumRT >= 2 || a_r < wt_count) && k_ok)
                ? *reinterpret_cast<const uint4*>(a_u16 + static_cast<size_t>(io_start + a_r) * k_elems + k_off + a_c8)
                : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (NumRT >= 2) {
                a1 = ((NumRT == 3 || 64 + a_r < wt_count) && k_ok)
                    ? *reinterpret_cast<const uint4*>(a_u16 + static_cast<size_t>(io_start + 64 + a_r) * k_elems + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (NumRT == 3) {
                a2 = (128 + a_r < wt_count && k_ok)
                    ? *reinterpret_cast<const uint4*>(a_u16 + static_cast<size_t>(io_start + 128 + a_r) * k_elems + k_off + a_c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto store_a_k32 = [&](const uint4& a0, const uint4& a1, const uint4& a2) {
            *reinterpret_cast<uint4*>(&s.gemm.a[a_r][a_c8 ^ a_sh0]) = a0;
            if constexpr (NumRT >= 2) {
                *reinterpret_cast<uint4*>(&s.gemm.a[64 + a_r][a_c8 ^ a_sh1]) = a1;
            }
            if constexpr (NumRT == 3) {
                *reinterpret_cast<uint4*>(&s.gemm.a[128 + a_r][a_c8 ^ a_sh2]) = a2;
            }
        };
        auto wmma_k_half = [&](int buf_idx, int k_sub) {
            const f16x16 af0 = load_swiz32_lds(s.gemm.a, 0 + w_m * 16 + r16, k_sub);
            f16x16 af1{}, af2{};
            if constexpr (NumRT >= 2) af1 = load_swiz32_lds(s.gemm.a, 64 + w_m * 16 + r16, k_sub);
            if constexpr (NumRT == 3) af2 = load_swiz32_lds(s.gemm.a, 128 + w_m * 16 + r16, k_sub);
            f16x16 bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 0 * 16 + r16, k_sub);
            f16x16 bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 1 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][0]);
            if constexpr (NumRT >= 2) acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][0]);
            if constexpr (NumRT == 3) acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][0]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf0 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 2 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][1]);
            if constexpr (NumRT >= 2) acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][1]);
            if constexpr (NumRT == 3) acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][1]);
            __builtin_amdgcn_sched_barrier(0);
#endif
            bf1 = load_swiz32_lds(s.gemm.b[buf_idx], w_n * 64 + 3 * 16 + r16, k_sub);
#if defined(__AMDGCN__)
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf0, acc[0][2]);
            if constexpr (NumRT >= 2) acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf0, acc[1][2]);
            if constexpr (NumRT == 3) acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf0, acc[2][2]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf1, acc[0][3]);
            if constexpr (NumRT >= 2) acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf1, acc[1][3]);
            if constexpr (NumRT == 3) acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af2, bf1, acc[2][3]);
#endif
        };

        if (a_tiles > 0u) {
            uint4 a0_0 = make_uint4(0u, 0u, 0u, 0u), a1_0 = a0_0, a2_0 = a0_0;
            prefetch_a_k32(0ull, a0_0, a1_0, a2_0);
            uint32_t w0_0 = 0u, w1_0 = 0u, w2_0 = 0u;
            uint32_t w0_1 = 0u, w1_1 = 0u, w2_1 = 0u;
            load_w_words(0u, w0_0, w1_0, w2_0);
            if (1u < a_tiles) load_w_words(1u, w0_1, w1_1, w2_1);
            store_a_k32(a0_0, a1_0, a2_0);
            decode_exl3_mul1_regs_to_lds_swiz32(w0_0, w1_0, w2_0, exp_k2, sh, lane, &s.gemm.b[0][wave * 16], 0);
            if (1u < a_tiles) {
                decode_exl3_mul1_regs_to_lds_swiz32(w0_1, w1_1, w2_1, exp_k2, sh, lane, &s.gemm.b[0][wave * 16], 16);
            }
            lds_sync();
        }

#pragma nounroll
        for (uint32_t a = 0u; a < a_tiles; a += 2u) {
            const int buf = static_cast<int>((a >> 1) & 1u);
            const int nxt = buf ^ 1;
            const bool has_k1 = (a + 1u) < a_tiles;
            const bool has_nxt0 = (a + 2u) < a_tiles;
            const bool has_nxt1 = (a + 3u) < a_tiles;

            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = na0, na2 = na0;
            uint32_t nw0_0 = 0u, nw1_0 = 0u, nw2_0 = 0u;
            uint32_t nw0_1 = 0u, nw1_1 = 0u, nw2_1 = 0u;
            if (has_nxt0) {
                load_w_words(a + 2u, nw0_0, nw1_0, nw2_0);
                if (has_nxt1) load_w_words(a + 3u, nw0_1, nw1_1, nw2_1);
                prefetch_a_k32(static_cast<size_t>(a + 2u) * 16u, na0, na1, na2);
            }

            wmma_k_half(buf, 0);
            if (has_nxt0) {
                decode_exl3_mul1_regs_to_lds_swiz32(nw0_0, nw1_0, nw2_0, exp_k2, sh, lane, &s.gemm.b[nxt][wave * 16], 0);
            }
            if (has_k1) {
                wmma_k_half(buf, 16);
            }
            if (has_nxt0) {
                if (has_nxt1) {
                    decode_exl3_mul1_regs_to_lds_swiz32(nw0_1, nw1_1, nw2_1, exp_k2, sh, lane, &s.gemm.b[nxt][wave * 16], 16);
                }
                lds_sync();
                store_a_k32(na0, na1, na2);
                lds_sync();
            }
        }
    };
    if (wt_count > 128) {
        run_k_loop(RtTag<3>{});
    } else if (wt_count > 64) {
        run_k_loop(RtTag<2>{});
    } else {
        run_k_loop(RtTag<1>{});
    }
}

// Generic-k2 (4,6,8,10,12,14,16 / Mul1) M_TILE=192 K_TILE=32 Double-Buffered Swiz32 Grouped MoE Gate -> FP16 moe_gate_f16 (28,672 B LDS, 2 blocks/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_gate_192_gen_k(
    const uint32_t* __restrict__ exp_g_tr,
    const uint16_t* __restrict__ exp_g_svh,
    const __half* __restrict__ moe_xh_g_row,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ moe_gate_f16,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    if (cb_id != 0) __builtin_trap();
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ Moe192GenSmem s;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;

    const uint32_t* g_tr = exp_g_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* g_svh = exp_g_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    f32x8 acc[3][4] = {};
    moe_192_gen_kloop(
        g_tr, reinterpret_cast<const uint16_t*>(moe_xh_g_row),
        wt.count, io_start, n_blk0, hidden, inter, exp_k2, exp_mode, wave, lane, s, acc
    );

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 gsv = g_svh ? *reinterpret_cast<const uint2*>(g_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float gs[4] = {
        f16_bits_to_f32(gsv.x & 0xFFFFu), f16_bits_to_f32(gsv.x >> 16),
        f16_bits_to_f32(gsv.y & 0xFFFFu), f16_bits_to_f32(gsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const float4 gp = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {gp.x, gp.y, gp.z, gp.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(v[0] * kNorm * gs[0]),
                            __float2half_rn(v[1] * kNorm * gs[1])
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(v[2] * kNorm * gs[2]),
                            __float2half_rn(v[3] * kNorm * gs[3])
                        );
                        const uint2 g_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                        uint16_t* g_dst = reinterpret_cast<uint16_t*>(moe_gate_f16) + static_cast<size_t>(io_start + row0 + r) * inter + out_off;
                        if (local_io) {
                            *reinterpret_cast<uint2*>(g_dst) = g_out;
                        } else {
                            store_nt_u32x2_pf(g_dst, g_out);
                        }
                    }
                }
            }
        }
    }
}

// Generic-k2 (4,6,8,10,12,14,16 / Mul1) M_TILE=192 K_TILE=32 Double-Buffered Swiz32 Grouped MoE Up+SwiGLU+WHT128 -> FP16 mid_xh_sorted (28,672 B LDS, 2 blocks/CU).
// Grid: `(inter / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_up_swiglu_192_gen_k(
    const uint32_t* __restrict__ exp_u_tr,
    const uint16_t* __restrict__ exp_u_svh,
    const uint16_t* __restrict__ exp_d_suh,
    const __half* __restrict__ moe_xh_u_row,
    const __half* __restrict__ moe_gate_f16,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ mid_xh_sorted,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    if (cb_id != 0) __builtin_trap();
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= inter) return;

    __shared__ Moe192GenSmem s;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;

    const uint32_t* u_tr = exp_u_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* u_svh = exp_u_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    const uint16_t* d_suh = exp_d_suh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    f32x8 acc[3][4] = {};
    moe_192_gen_kloop(
        u_tr, reinterpret_cast<const uint16_t*>(moe_xh_u_row),
        wt.count, io_start, n_blk0, hidden, inter, exp_k2, exp_mode, wave, lane, s, acc
    );

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 usv = u_svh ? *reinterpret_cast<const uint2*>(u_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const uint2 dsv = d_suh ? *reinterpret_cast<const uint2*>(d_suh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float us[4] = {
        f16_bits_to_f32(usv.x & 0xFFFFu), f16_bits_to_f32(usv.x >> 16),
        f16_bits_to_f32(usv.y & 0xFFFFu), f16_bits_to_f32(usv.y >> 16)
    };
    const float ds[4] = {
        f16_bits_to_f32(dsv.x & 0xFFFFu), f16_bits_to_f32(dsv.x >> 16),
        f16_bits_to_f32(dsv.y & 0xFFFFu), f16_bits_to_f32(dsv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const size_t gate_off = static_cast<size_t>(io_start + row0 + r) * inter + out_off;
                        const uint16_t* gp_src = reinterpret_cast<const uint16_t*>(moe_gate_f16) + gate_off;
                        const uint2 gp = local_io
                            ? *reinterpret_cast<const uint2*>(gp_src)
                            : load_nt_u32x2_pf(gp_src);
                        const float gvals[4] = {
                            f16_bits_to_f32(gp.x & 0xFFFFu), f16_bits_to_f32(gp.x >> 16),
                            f16_bits_to_f32(gp.y & 0xFFFFu), f16_bits_to_f32(gp.y >> 16)
                        };
                        const float4 up = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float uv[4] = {up.x, up.y, up.z, up.w};
                        wht128_wave32(uv);
                        float mid[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const float gv = gvals[i];
                            const float uval = uv[i] * kNorm * us[i];
                            const float act = (gv / (1.0f + __expf(-gv))) * uval;
                            const float a16 = __half2float(__float2half_rn(act));
                            mid[i] = __half2float(__float2half_rn(a16 * ds[i]));
                        }
                        wht128_wave32(mid);
                        const __half2 h01 = __halves2half2(__float2half_rn(mid[0] * kNorm), __float2half_rn(mid[1] * kNorm));
                        const __half2 h23 = __halves2half2(__float2half_rn(mid[2] * kNorm), __float2half_rn(mid[3] * kNorm));
                        const uint2 mid_out = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
                        uint16_t* mid_dst = reinterpret_cast<uint16_t*>(mid_xh_sorted) + gate_off;
                        if (local_io) {
                            *reinterpret_cast<uint2*>(mid_dst) = mid_out;
                        } else {
                            store_nt_u32x2_pf(mid_dst, mid_out);
                        }
                    }
                }
            }
        }
    }
}

// Generic-k2 (4,6,8,10,12,14,16 / Mul1) M_TILE=192 K_TILE=32 Double-Buffered Swiz32 Grouped MoE Down -> weighted FP16 y_moe_f16 (28,672 B LDS, 2 blocks/CU).
// Grid: `(hidden / 128, max_work_tiles, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void exl3_wmma_moe_down_192_gen_k(
    const uint32_t* __restrict__ exp_d_tr,
    const uint16_t* __restrict__ exp_d_svh,
    const __half* __restrict__ mid_xh_packed,
    const float* __restrict__ sorted_wts,
    const MoeWorkTile* __restrict__ work_tiles,
    const int* __restrict__ num_work_tiles,
    __half* __restrict__ y_moe_f16,
    int hidden,
    int inter,
    int exp_k2,
    int cb_id,
    int exp_mode,
    size_t tr_stride_u32,
    size_t svh_stride_u16,
    int tile_start,
    int local_io
) {
    if (cb_id != 0) __builtin_trap();
    const int tile_idx = tile_start + static_cast<int>(blockIdx.y);
    if (tile_idx >= num_work_tiles[0]) return;
    const MoeWorkTile wt = work_tiles[tile_idx];
    if (wt.expert_id < 0) return;
    const int io_start = local_io ? (static_cast<int>(blockIdx.y) * 192) : wt.start;
    const int n_blk0 = static_cast<int>(blockIdx.x) * 8;
    const int n_col0 = n_blk0 * 16;
    if (n_col0 >= hidden) return;

    __shared__ Moe192GenSmem s;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;

    const uint32_t* d_tr = exp_d_tr + static_cast<size_t>(wt.expert_id) * tr_stride_u32;
    const uint16_t* d_svh = exp_d_svh + static_cast<size_t>(wt.expert_id) * svh_stride_u16;
    f32x8 acc[3][4] = {};
    moe_192_gen_kloop(
        d_tr, reinterpret_cast<const uint16_t*>(mid_xh_packed),
        wt.count, io_start, n_blk0, inter, hidden, exp_k2, exp_mode, wave, lane, s, acc
    );

    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;
    const int out_off = n_col0 + lane * 4;
    constexpr float kNorm = 0.088388347648f;
    const uint2 sv = d_svh ? *reinterpret_cast<const uint2*>(d_svh + out_off) : make_uint2(0x3C003C00u, 0x3C003C00u);
    const float sv_f[4] = {
        f16_bits_to_f32(sv.x & 0xFFFFu), f16_bits_to_f32(sv.x >> 16),
        f16_bits_to_f32(sv.y & 0xFFFFu), f16_bits_to_f32(sv.y >> 16)
    };

#pragma unroll
    for (int rt = 0; rt < 3; ++rt) {
        for (int wm_pair = 0; wm_pair < 2; ++wm_pair) {
            const int row0 = rt * 64 + wm_pair * 32;
            if (row0 < wt.count) {
                lds_sync();
                if ((w_m >> 1) == wm_pair) {
                    const int ep_r0 = (w_m & 1) * 16;
#pragma unroll
                    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            s.ep[ep_r0 + 2 * e + half_lane][w_n * 64 + ct * 16 + n_in16] = acc[rt][ct][e];
                        }
                    }
                }
                lds_sync();
                for (int pass = 0; pass < 4; ++pass) {
                    const int r = pass * 8 + wave;
                    if (row0 + r < wt.count) {
                        const int pos_sorted = wt.start + row0 + r;
                        const float w_tok = sorted_wts[pos_sorted];
                        const float4 pv = *reinterpret_cast<const float4*>(&s.ep[r][lane * 4]);
                        float v[4] = {pv.x, pv.y, pv.z, pv.w};
                        wht128_wave32(v);
                        const __half2 h01 = __halves2half2(
                            __float2half_rn(w_tok * (v[0] * kNorm * sv_f[0])),
                            __float2half_rn(w_tok * (v[1] * kNorm * sv_f[1]))
                        );
                        const __half2 h23 = __halves2half2(
                            __float2half_rn(w_tok * (v[2] * kNorm * sv_f[2])),
                            __float2half_rn(w_tok * (v[3] * kNorm * sv_f[3]))
                        );
                        store_nt_u32x2_pf(
                            reinterpret_cast<uint16_t*>(y_moe_f16) + static_cast<size_t>(pos_sorted) * hidden + out_off,
                            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23))
                        );
                    }
                }
            }
        }
    }
}
