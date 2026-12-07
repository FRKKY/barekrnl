#include "common_wave32.hiph"

// FlashAttention-2 WMMA & QSA Prefill Kernels for gfx1151 (Wave32, 0 B scratch).

typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t fa2_f32_to_f16_bits(float x) {
    const __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ void fa2_split_f32_to_f16x2(float x, uint16_t& hi_bits, uint16_t& lo_bits) {
    const __half h_hi = __float2half_rn(x);
    hi_bits = *reinterpret_cast<const uint16_t*>(&h_hi);
    const __half h_lo = __float2half_rn((x - __half2float(h_hi)) * 2048.0f);
    lo_bits = *reinterpret_cast<const uint16_t*>(&h_lo);
}

__device__ __forceinline__ uint32_t fa2_pack_f32x2_to_f16x2_bits(float a, float b) {
    const __half2 h = __halves2half2(__float2half_rn(a), __float2half_rn(b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint4 fa2_pack_f32x8_to_u4(const float v[8]) {
    return make_uint4(
        fa2_pack_f32x2_to_f16x2_bits(v[0], v[1]),
        fa2_pack_f32x2_to_f16x2_bits(v[2], v[3]),
        fa2_pack_f32x2_to_f16x2_bits(v[4], v[5]),
        fa2_pack_f32x2_to_f16x2_bits(v[6], v[7])
    );
}

__device__ __forceinline__ void fa2_unpack_f16_u4_to_f32(uint4 raw, float out[8]) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i * 2] = f16_bits_to_f32(static_cast<uint16_t>(w[i] & 0xFFFFu));
        out[i * 2 + 1] = f16_bits_to_f32(static_cast<uint16_t>(w[i] >> 16));
    }
}

__device__ __forceinline__ void fa2_unpack_bf16_u4_to_1p_f32(uint4 raw, float out[8]) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i * 2] = 1.0f + bf16_to_f32(static_cast<uint16_t>(w[i] & 0xFFFFu));
        out[i * 2 + 1] = 1.0f + bf16_to_f32(static_cast<uint16_t>(w[i] >> 16));
    }
}

__device__ __forceinline__ void fa2_unpack_f16_u2_to_f32(uint2 raw, float out[4]) {
    out[0] = f16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    out[1] = f16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
    out[2] = f16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    out[3] = f16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
}

// 1. Batched causal Q/K/V/idx norms + partial RoPE across 8 tokens/block (`s_freq` + norms cached).
// Grid: `(num_q_heads + num_kv_heads + idx_heads + 1, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_chunk_f32(
    const void* __restrict__ q_proj_m,
    const void* __restrict__ k_raw_m,
    const void* __restrict__ v_raw_m,
    const void* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    float* __restrict__ q_out_m,
    void* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int pos0,
    int B,
    float eps,
    int q_is_f16,
    __half* __restrict__ q_f16_out_opt,
    __half* __restrict__ k_f16_out_opt,
    __half* __restrict__ v_f16_out_opt
) {
    __shared__ float s_red[8];
    __shared__ float s_vec[256];
    __shared__ double s_freq[128];
    const int blk = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    const int d = threadIdx.x;
    const int half_rot = rotary_dim >> 1;
    const int m_lim = ((B - m0) < 8) ? (B - m0) : 8;
    if (m_lim <= 0) return;

    const bool q_in_f16 = (q_is_f16 & 1) != 0;
    const bool kv_idx_in_f16 = (q_is_f16 & 2) != 0;
    const bool q_gate_f16_only = (q_is_f16 & 4) != 0;
    const bool kv_cache_is_f16 = (q_is_f16 & 8) != 0;

    if (d < half_rot) {
        const double neg_2_log2 = -2.0 * log2(rope_theta) / static_cast<double>(rotary_dim);
        s_freq[d] = exp2(static_cast<double>(d) * neg_2_log2);
    }
    __syncthreads();

    if (blk < num_q_heads) {
        if (hd == 256 && rotary_dim == 64 && q_in_f16 && q_gate_f16_only && q_f16_out_opt) {
            const int wave = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (wave < m_lim) {
                const int m = m0 + wave;
                const int pos = pos0 + m;
                const size_t q_stride = static_cast<size_t>(num_q_heads) * 512ull;
                const size_t in_base = static_cast<size_t>(m) * q_stride + static_cast<size_t>(blk) * 512ull;
                const size_t lane8 = static_cast<size_t>(lane) * 8ull;
                const size_t out_off = (static_cast<size_t>(m) * num_q_heads + blk) * 256ull + lane8;
                const uint16_t* qp_u16 = reinterpret_cast<const uint16_t*>(q_proj_m);
                *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(gate_out_m) + out_off) =
                    *reinterpret_cast<const uint4*>(qp_u16 + in_base + 256ull + lane8);

                const uint4 qraw = *reinterpret_cast<const uint4*>(qp_u16 + in_base + lane8);
                const uint4 nwraw = *reinterpret_cast<const uint4*>(q_norm_bf16 + lane8);
                float qv[8], nw[8];
                fa2_unpack_f16_u4_to_f32(qraw, qv);
                fa2_unpack_bf16_u4_to_1p_f32(nwraw, nw);
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sq = __builtin_fmaf(qv[i], qv[i], sq);
                }
                sq = wave_sum_f32(sq);
                const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    qv[i] *= inv_rms * nw[i];
                }
                if (lane < 8) {
                    const int j0 = (lane & 3) * 8;
                    const bool is_hi = (lane & 4) != 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float peer = __shfl_xor(qv[i], 4, 32);
                        const float ang = static_cast<float>(static_cast<double>(pos) * s_freq[j0 + i]);
                        float s, c;
                        sincosf(ang, &s, &c);
                        qv[i] = is_hi ? (qv[i] * c + peer * s) : (qv[i] * c - peer * s);
                    }
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(q_f16_out_opt) + out_off) =
                    fa2_pack_f32x8_to_u4(qv);
            }
            return;
        }
        const float nw = (d < hd) ? (1.0f + bf16_to_f32(q_norm_bf16[d])) : 0.0f;
        const size_t q_stride = static_cast<size_t>(num_q_heads) * (2 * hd);
        const uint16_t* qp_u16 = reinterpret_cast<const uint16_t*>(q_proj_m);
        const float* qp_f32 = reinterpret_cast<const float*>(q_proj_m);
        uint16_t* gate_u16 = reinterpret_cast<uint16_t*>(gate_out_m);
        float* gate_f32 = reinterpret_cast<float*>(gate_out_m);
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t in_base = static_cast<size_t>(m) * q_stride + static_cast<size_t>(blk) * (2 * hd);
            const size_t out_off = (static_cast<size_t>(m) * num_q_heads + blk) * hd + d;
            float qv = 0.0f;
            if (d < hd) {
                float gv;
                if (q_in_f16) {
                    qv = f16_bits_to_f32(qp_u16[in_base + d]);
                    if (q_gate_f16_only) {
                        gate_u16[out_off] = qp_u16[in_base + hd + d];
                    } else {
                        gv = f16_bits_to_f32(qp_u16[in_base + hd + d]);
                        gate_f32[out_off] = gv;
                    }
                } else {
                    qv = qp_f32[in_base + d];
                    gv = qp_f32[in_base + hd + d];
                    if (q_gate_f16_only) {
                        const __half gh = __float2half_rn(gv);
                        gate_u16[out_off] = *reinterpret_cast<const uint16_t*>(&gh);
                    } else {
                        gate_f32[out_off] = gv;
                    }
                }
            }
            const float sq = block_sum_f32<256>(qv * qv, s_red);
            if (d < hd) {
                s_vec[d] = qv * rsqrtf(sq / static_cast<float>(hd) + eps) * nw;
            }
            __syncthreads();
            if (d < hd) {
                float res = s_vec[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const float ang = static_cast<float>(static_cast<double>(pos) * s_freq[j]);
                    const float c = cosf(ang), s = sinf(ang);
                    res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                         : (s_vec[j + half_rot] * c + s_vec[j] * s);
                }
                if (!(q_gate_f16_only && q_f16_out_opt)) {
                    q_out_m[out_off] = res;
                }
                if (q_f16_out_opt) {
                    q_f16_out_opt[out_off] = __float2half_rn(res);
                }
            }
            __syncthreads();
        }
        return;
    }

    const int kv_blk = blk - num_q_heads;
    if (kv_blk < num_kv_heads) {
        if (hd == 256 && rotary_dim == 64 && kv_idx_in_f16 && (kv_cache_is_f16 || (k_f16_out_opt && v_f16_out_opt))) {
            const int wave = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (wave < m_lim) {
                const int m = m0 + wave;
                const int pos = pos0 + m;
                const size_t lane8 = static_cast<size_t>(lane) * 8ull;
                const size_t in_off = (static_cast<size_t>(m) * num_kv_heads + kv_blk) * 256ull + lane8;
                const size_t dst = (static_cast<size_t>(pos) * num_kv_heads + kv_blk) * 256ull + lane8;
                const uint4 kraw = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(k_raw_m) + in_off);
                const uint4 vraw = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(v_raw_m) + in_off);
                const uint4 nwraw = *reinterpret_cast<const uint4*>(k_norm_bf16 + lane8);
                float kv[8], nw[8], vv[8];
                fa2_unpack_f16_u4_to_f32(kraw, kv);
                fa2_unpack_bf16_u4_to_1p_f32(nwraw, nw);
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sq = __builtin_fmaf(kv[i], kv[i], sq);
                }
                sq = wave_sum_f32(sq);
                const float inv_rms = rsqrtf(sq * (1.0f / 256.0f) + eps);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    kv[i] *= inv_rms * nw[i];
                }
                if (lane < 8) {
                    const int j0 = (lane & 3) * 8;
                    const bool is_hi = (lane & 4) != 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float peer = __shfl_xor(kv[i], 4, 32);
                        const float ang = static_cast<float>(static_cast<double>(pos) * s_freq[j0 + i]);
                        float s, c;
                        sincosf(ang, &s, &c);
                        kv[i] = is_hi ? (kv[i] * c + peer * s) : (kv[i] * c - peer * s);
                    }
                }
                const uint4 ku4 = fa2_pack_f32x8_to_u4(kv);
                if (kv_cache_is_f16) {
                    *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(k_cache) + dst) = ku4;
                    *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(v_cache) + dst) = vraw;
                } else {
                    *reinterpret_cast<float4*>(k_cache + dst) = make_float4(kv[0], kv[1], kv[2], kv[3]);
                    *reinterpret_cast<float4*>(k_cache + dst + 4) = make_float4(kv[4], kv[5], kv[6], kv[7]);
                    fa2_unpack_f16_u4_to_f32(vraw, vv);
                    *reinterpret_cast<float4*>(v_cache + dst) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                    *reinterpret_cast<float4*>(v_cache + dst + 4) = make_float4(vv[4], vv[5], vv[6], vv[7]);
                }
                if (k_f16_out_opt && k_f16_out_opt != reinterpret_cast<const __half*>(k_cache)) {
                    *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(k_f16_out_opt) + dst) = ku4;
                }
                if (v_f16_out_opt && v_f16_out_opt != reinterpret_cast<const __half*>(v_cache)) {
                    *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(v_f16_out_opt) + dst) = vraw;
                }
            }
            return;
        }
        const float nw = (d < hd) ? (1.0f + bf16_to_f32(k_norm_bf16[d])) : 0.0f;
        const uint16_t* k_u16 = reinterpret_cast<const uint16_t*>(k_raw_m);
        const float* k_f32 = reinterpret_cast<const float*>(k_raw_m);
        const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v_raw_m);
        const float* v_f32 = reinterpret_cast<const float*>(v_raw_m);
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t in_off = (static_cast<size_t>(m) * num_kv_heads + kv_blk) * hd + d;
            const float kv = (d < hd)
                ? (kv_idx_in_f16 ? f16_bits_to_f32(k_u16[in_off]) : k_f32[in_off])
                : 0.0f;
            const float sq = block_sum_f32<256>(kv * kv, s_red);
            if (d < hd) {
                s_vec[d] = kv * rsqrtf(sq / static_cast<float>(hd) + eps) * nw;
            }
            __syncthreads();
            if (d < hd) {
                float res = s_vec[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const float ang = static_cast<float>(static_cast<double>(pos) * s_freq[j]);
                    const float c = cosf(ang), s = sinf(ang);
                    res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                         : (s_vec[j + half_rot] * c + s_vec[j] * s);
                }
                const size_t dst = (static_cast<size_t>(pos) * num_kv_heads + kv_blk) * hd + d;
                const float vv = kv_idx_in_f16 ? f16_bits_to_f32(v_u16[in_off]) : v_f32[in_off];
                if (kv_cache_is_f16) {
                    reinterpret_cast<__half*>(k_cache)[dst] = __float2half_rn(res);
                    reinterpret_cast<__half*>(v_cache)[dst] = __float2half_rn(vv);
                } else {
                    k_cache[dst] = res;
                    v_cache[dst] = vv;
                }
                if (k_f16_out_opt && k_f16_out_opt != reinterpret_cast<const __half*>(k_cache)) {
                    k_f16_out_opt[dst] = __float2half_rn(res);
                }
                if (v_f16_out_opt && v_f16_out_opt != reinterpret_cast<const __half*>(v_cache)) {
                    v_f16_out_opt[dst] = __float2half_rn(vv);
                }
            }
            __syncthreads();
        }
        return;
    }

    const int iq_blk = kv_blk - num_kv_heads;
    const size_t iq_stride = static_cast<size_t>(idx_heads + 1) * idx_hd;
    const uint16_t* iqk_u16 = reinterpret_cast<const uint16_t*>(idx_qk_m);
    const float* iqk_f32 = reinterpret_cast<const float*>(idx_qk_m);
    if (iq_blk < idx_heads) {
        if (idx_hd == 128 && rotary_dim == 64 && kv_idx_in_f16) {
            const int wave = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            if (wave < m_lim) {
                const int m = m0 + wave;
                const int pos = pos0 + m;
                const size_t lane4 = static_cast<size_t>(lane) * 4ull;
                const size_t iq_off = static_cast<size_t>(m) * iq_stride + static_cast<size_t>(iq_blk) * 128ull + lane4;
                const uint2 qraw = *reinterpret_cast<const uint2*>(iqk_u16 + iq_off);
                const uint2 nwraw = *reinterpret_cast<const uint2*>(idx_q_norm_bf16 + lane4);
                float qv[4];
                fa2_unpack_f16_u2_to_f32(qraw, qv);
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sq = __builtin_fmaf(qv[i], qv[i], sq);
                }
                sq = wave_sum_f32(sq);
                const float inv_rms = rsqrtf(sq * (1.0f / 128.0f) + eps);
                const float nw[4] = {
                    1.0f + bf16_to_f32(static_cast<uint16_t>(nwraw.x & 0xFFFFu)),
                    1.0f + bf16_to_f32(static_cast<uint16_t>(nwraw.x >> 16)),
                    1.0f + bf16_to_f32(static_cast<uint16_t>(nwraw.y & 0xFFFFu)),
                    1.0f + bf16_to_f32(static_cast<uint16_t>(nwraw.y >> 16)),
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    qv[i] *= inv_rms * nw[i];
                }
                if (lane < 16) {
                    const int j0 = (lane & 7) * 4;
                    const bool is_hi = (lane & 8) != 0;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float peer = __shfl_xor(qv[i], 8, 32);
                        const float ang = static_cast<float>(static_cast<double>(pos) * s_freq[j0 + i]);
                        float s, c;
                        sincosf(ang, &s, &c);
                        qv[i] = is_hi ? (qv[i] * c + peer * s) : (qv[i] * c - peer * s);
                    }
                }
                *reinterpret_cast<float4*>(idx_q_out_m + (static_cast<size_t>(m) * idx_heads + iq_blk) * 128ull + lane4) =
                    make_float4(qv[0], qv[1], qv[2], qv[3]);
            }
            return;
        }
        const float nw = (d < idx_hd) ? (1.0f + bf16_to_f32(idx_q_norm_bf16[d])) : 0.0f;
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t iq_off = static_cast<size_t>(m) * iq_stride + static_cast<size_t>(iq_blk) * idx_hd + d;
            const float qv = (d < idx_hd)
                ? (kv_idx_in_f16 ? f16_bits_to_f32(iqk_u16[iq_off]) : iqk_f32[iq_off])
                : 0.0f;
            const float sq = block_sum_f32<256>(qv * qv, s_red);
            if (d < idx_hd) {
                s_vec[d] = qv * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * nw;
            }
            __syncthreads();
            if (d < idx_hd) {
                float res = s_vec[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const float ang = static_cast<float>(static_cast<double>(pos) * s_freq[j]);
                    const float c = cosf(ang), s = sinf(ang);
                    res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                         : (s_vec[j + half_rot] * c + s_vec[j] * s);
                }
                idx_q_out_m[(static_cast<size_t>(m) * idx_heads + iq_blk) * idx_hd + d] = res;
            }
            __syncthreads();
        }
        return;
    }

    if (idx_hd == 128 && kv_idx_in_f16) {
        const int wave = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (wave < m_lim) {
            const int m = m0 + wave;
            const int pos = pos0 + m;
            const size_t lane4 = static_cast<size_t>(lane) * 4ull;
            const size_t iq_k_off = static_cast<size_t>(m) * iq_stride + static_cast<size_t>(idx_heads) * 128ull + lane4;
            float kv[4];
            fa2_unpack_f16_u2_to_f32(*reinterpret_cast<const uint2*>(iqk_u16 + iq_k_off), kv);
            *reinterpret_cast<float4*>(idx_k_raw_cache + static_cast<size_t>(pos) * 128ull + lane4) =
                make_float4(kv[0], kv[1], kv[2], kv[3]);
        }
        return;
    }
    if (d < idx_hd) {
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t iq_k_off = static_cast<size_t>(m) * iq_stride + static_cast<size_t>(idx_heads) * idx_hd + d;
            idx_k_raw_cache[static_cast<size_t>(pos) * idx_hd + d] = kv_idx_in_f16
                ? f16_bits_to_f32(iqk_u16[iq_k_off])
                : iqk_f32[iq_k_off];
        }
    }
}

// 2. Separate race-free pool reduction for completed compressed blocks in `[b0 .. b0 + gridDim.x)`.
// Grid: `((pos0 + B) / cr - pos0 / cr, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128)
void qsa_pool_idx_chunk_f32(
    const float* __restrict__ idx_k_raw_cache,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ idx_k_pool_cache,
    int b0,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int compress_ratio,
    float eps
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    const int d = threadIdx.x;
    if (d >= idx_hd) return;

    const int b_id = b0 + static_cast<int>(blockIdx.x);
    const int p0 = b_id * compress_ratio;
    const int half_rot = rotary_dim >> 1;

    float pooled = 0.0f;
    for (int r = 0; r < compress_ratio; ++r) {
        pooled += idx_k_raw_cache[static_cast<size_t>(p0 + r) * idx_hd + d];
    }
    pooled /= static_cast<float>(compress_ratio);
    const float sq = block_sum_f32<128>(pooled * pooled, s_red);
    const float kn = pooled * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * (1.0f + bf16_to_f32(idx_k_norm_bf16[d]));
    s_vec[d] = kn;
    __syncthreads();

    float res = kn;
    if (d < rotary_dim) {
        const int j = (d < half_rot) ? d : (d - half_rot);
        const double freq = exp2(static_cast<double>(j) * (-2.0 * log2(rope_theta) / static_cast<double>(rotary_dim)));
        const float ang = static_cast<float>(static_cast<double>(p0) * freq);
        const float c = cosf(ang), s = sinf(ang);
        res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                             : (s_vec[j + half_rot] * c + s_vec[j] * s);
    }
    idx_k_pool_cache[static_cast<size_t>(b_id) * idx_hd + d] = res;
}

__device__ __forceinline__ int fa2_mrope_axis(int j, int sec1, int sec2) {
    if ((j % 3) == 1 && j < 3 * sec1) return 1;
    if ((j % 3) == 2 && j < 3 * sec2) return 2;
    return 0;
}

// Multimodal 3D Interleaved M-RoPE variant of `qsa_prep_cache_chunk_f32`.
// `pos3_seq` is `[plen, 3]` (`i32` T, H, W per global KV index `pos = pos0 + m`).
extern "C" __global__ __launch_bounds__(256)
void qsa_prep_cache_chunk_mrope_f32(
    const void* __restrict__ q_proj_m,
    const void* __restrict__ k_raw_m,
    const void* __restrict__ v_raw_m,
    const void* __restrict__ idx_qk_m,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    const uint16_t* __restrict__ idx_q_norm_bf16,
    float* __restrict__ q_out_m,
    void* __restrict__ gate_out_m,
    float* __restrict__ idx_q_out_m,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ idx_k_raw_cache,
    int num_q_heads,
    int num_kv_heads,
    int hd,
    int idx_heads,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int pos0,
    int B,
    float eps,
    int q_is_f16,
    __half* __restrict__ q_f16_out_opt,
    __half* __restrict__ k_f16_out_opt,
    __half* __restrict__ v_f16_out_opt,
    const int* __restrict__ pos3_seq,
    int sec1,
    int sec2
) {
    __shared__ float s_red[8];
    __shared__ float s_vec[256];
    __shared__ double s_freq[128];
    const int blk = static_cast<int>(blockIdx.x);
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    const int d = threadIdx.x;
    const int half_rot = rotary_dim >> 1;
    const int m_lim = ((B - m0) < 8) ? (B - m0) : 8;
    if (m_lim <= 0) return;

    const bool q_in_f16 = (q_is_f16 & 1) != 0;
    const bool kv_idx_in_f16 = (q_is_f16 & 2) != 0;
    const bool q_gate_f16_only = (q_is_f16 & 4) != 0;
    const bool kv_cache_is_f16 = (q_is_f16 & 8) != 0;

    if (d < half_rot) {
        const double neg_2_log2 = -2.0 * log2(rope_theta) / static_cast<double>(rotary_dim);
        s_freq[d] = exp2(static_cast<double>(d) * neg_2_log2);
    }
    __syncthreads();

    if (blk < num_q_heads) {
        const float nw = (d < hd) ? (1.0f + bf16_to_f32(q_norm_bf16[d])) : 0.0f;
        const size_t q_stride = static_cast<size_t>(num_q_heads) * (2 * hd);
        const uint16_t* qp_u16 = reinterpret_cast<const uint16_t*>(q_proj_m);
        const float* qp_f32 = reinterpret_cast<const float*>(q_proj_m);
        uint16_t* gate_u16 = reinterpret_cast<uint16_t*>(gate_out_m);
        float* gate_f32 = reinterpret_cast<float*>(gate_out_m);
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t in_base = static_cast<size_t>(m) * q_stride + static_cast<size_t>(blk) * (2 * hd);
            const size_t out_off = (static_cast<size_t>(m) * num_q_heads + blk) * hd + d;
            float qv = 0.0f;
            if (d < hd) {
                float gv;
                if (q_in_f16) {
                    qv = f16_bits_to_f32(qp_u16[in_base + d]);
                    if (q_gate_f16_only) {
                        gate_u16[out_off] = qp_u16[in_base + hd + d];
                    } else {
                        gv = f16_bits_to_f32(qp_u16[in_base + hd + d]);
                        gate_f32[out_off] = gv;
                    }
                } else {
                    qv = qp_f32[in_base + d];
                    gv = qp_f32[in_base + hd + d];
                    if (q_gate_f16_only) {
                        const __half gh = __float2half_rn(gv);
                        gate_u16[out_off] = *reinterpret_cast<const uint16_t*>(&gh);
                    } else {
                        gate_f32[out_off] = gv;
                    }
                }
            }
            const float sq = block_sum_f32<256>(qv * qv, s_red);
            if (d < hd) {
                s_vec[d] = qv * rsqrtf(sq / static_cast<float>(hd) + eps) * nw;
            }
            __syncthreads();
            if (d < hd) {
                float res = s_vec[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const int ax = fa2_mrope_axis(j, sec1, sec2);
                    const int rp = pos3_seq[pos * 3 + ax];
                    const float ang = static_cast<float>(static_cast<double>(rp) * s_freq[j]);
                    const float c = cosf(ang), s = sinf(ang);
                    res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                         : (s_vec[j + half_rot] * c + s_vec[j] * s);
                }
                if (!(q_gate_f16_only && q_f16_out_opt)) {
                    q_out_m[out_off] = res;
                }
                if (q_f16_out_opt) {
                    q_f16_out_opt[out_off] = __float2half_rn(res);
                }
            }
            __syncthreads();
        }
        return;
    }

    const int kv_blk = blk - num_q_heads;
    if (kv_blk < num_kv_heads) {
        const float nw = (d < hd) ? (1.0f + bf16_to_f32(k_norm_bf16[d])) : 0.0f;
        const uint16_t* k_u16 = reinterpret_cast<const uint16_t*>(k_raw_m);
        const float* k_f32 = reinterpret_cast<const float*>(k_raw_m);
        const uint16_t* v_u16 = reinterpret_cast<const uint16_t*>(v_raw_m);
        const float* v_f32 = reinterpret_cast<const float*>(v_raw_m);
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t in_off = (static_cast<size_t>(m) * num_kv_heads + kv_blk) * hd + d;
            const float kv = (d < hd)
                ? (kv_idx_in_f16 ? f16_bits_to_f32(k_u16[in_off]) : k_f32[in_off])
                : 0.0f;
            const float sq = block_sum_f32<256>(kv * kv, s_red);
            if (d < hd) {
                s_vec[d] = kv * rsqrtf(sq / static_cast<float>(hd) + eps) * nw;
            }
            __syncthreads();
            if (d < hd) {
                float res = s_vec[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const int ax = fa2_mrope_axis(j, sec1, sec2);
                    const int rp = pos3_seq[pos * 3 + ax];
                    const float ang = static_cast<float>(static_cast<double>(rp) * s_freq[j]);
                    const float c = cosf(ang), s = sinf(ang);
                    res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                         : (s_vec[j + half_rot] * c + s_vec[j] * s);
                }
                const size_t dst = (static_cast<size_t>(pos) * num_kv_heads + kv_blk) * hd + d;
                const float vv = kv_idx_in_f16 ? f16_bits_to_f32(v_u16[in_off]) : v_f32[in_off];
                if (kv_cache_is_f16) {
                    reinterpret_cast<__half*>(k_cache)[dst] = __float2half_rn(res);
                    reinterpret_cast<__half*>(v_cache)[dst] = __float2half_rn(vv);
                } else {
                    k_cache[dst] = res;
                    v_cache[dst] = vv;
                }
                if (k_f16_out_opt && k_f16_out_opt != reinterpret_cast<const __half*>(k_cache)) {
                    k_f16_out_opt[dst] = __float2half_rn(res);
                }
                if (v_f16_out_opt && v_f16_out_opt != reinterpret_cast<const __half*>(v_cache)) {
                    v_f16_out_opt[dst] = __float2half_rn(vv);
                }
            }
            __syncthreads();
        }
        return;
    }

    const int iq_blk = kv_blk - num_kv_heads;
    const size_t iq_stride = static_cast<size_t>(idx_heads + 1) * idx_hd;
    const uint16_t* iqk_u16 = reinterpret_cast<const uint16_t*>(idx_qk_m);
    const float* iqk_f32 = reinterpret_cast<const float*>(idx_qk_m);
    if (iq_blk < idx_heads) {
        const float nw = (d < idx_hd) ? (1.0f + bf16_to_f32(idx_q_norm_bf16[d])) : 0.0f;
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t iq_off = static_cast<size_t>(m) * iq_stride + static_cast<size_t>(iq_blk) * idx_hd + d;
            const float qv = (d < idx_hd)
                ? (kv_idx_in_f16 ? f16_bits_to_f32(iqk_u16[iq_off]) : iqk_f32[iq_off])
                : 0.0f;
            const float sq = block_sum_f32<256>(qv * qv, s_red);
            if (d < idx_hd) {
                s_vec[d] = qv * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * nw;
            }
            __syncthreads();
            if (d < idx_hd) {
                float res = s_vec[d];
                if (d < rotary_dim) {
                    const int j = (d < half_rot) ? d : (d - half_rot);
                    const int ax = fa2_mrope_axis(j, sec1, sec2);
                    const int rp = pos3_seq[pos * 3 + ax];
                    const float ang = static_cast<float>(static_cast<double>(rp) * s_freq[j]);
                    const float c = cosf(ang), s = sinf(ang);
                    res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                                         : (s_vec[j + half_rot] * c + s_vec[j] * s);
                }
                idx_q_out_m[(static_cast<size_t>(m) * idx_heads + iq_blk) * idx_hd + d] = res;
            }
            __syncthreads();
        }
        return;
    }

    if (d < idx_hd) {
        for (int tm = 0; tm < m_lim; ++tm) {
            const int m = m0 + tm;
            const int pos = pos0 + m;
            const size_t iq_k_off = static_cast<size_t>(m) * iq_stride + static_cast<size_t>(idx_heads) * idx_hd + d;
            idx_k_raw_cache[static_cast<size_t>(pos) * idx_hd + d] = kv_idx_in_f16
                ? f16_bits_to_f32(iqk_u16[iq_k_off])
                : iqk_f32[iq_k_off];
        }
    }
}

extern "C" __global__ __launch_bounds__(128)
void qsa_pool_idx_chunk_mrope_f32(
    const float* __restrict__ idx_k_raw_cache,
    const uint16_t* __restrict__ idx_k_norm_bf16,
    float* __restrict__ idx_k_pool_cache,
    int b0,
    int idx_hd,
    int rotary_dim,
    double rope_theta,
    int compress_ratio,
    float eps,
    const int* __restrict__ pos3_seq,
    int sec1,
    int sec2
) {
    __shared__ float s_red[4];
    __shared__ float s_vec[256];
    const int d = threadIdx.x;
    if (d >= idx_hd) return;

    const int b_id = b0 + static_cast<int>(blockIdx.x);
    const int p0 = b_id * compress_ratio;
    const int half_rot = rotary_dim >> 1;

    float pooled = 0.0f;
    for (int r = 0; r < compress_ratio; ++r) {
        pooled += idx_k_raw_cache[static_cast<size_t>(p0 + r) * idx_hd + d];
    }
    pooled /= static_cast<float>(compress_ratio);
    const float sq = block_sum_f32<128>(pooled * pooled, s_red);
    const float kn = pooled * rsqrtf(sq / static_cast<float>(idx_hd) + eps) * (1.0f + bf16_to_f32(idx_k_norm_bf16[d]));
    s_vec[d] = kn;
    __syncthreads();

    float res = kn;
    if (d < rotary_dim) {
        const int j = (d < half_rot) ? d : (d - half_rot);
        const int ax = fa2_mrope_axis(j, sec1, sec2);
        const int rp = pos3_seq[p0 * 3 + ax];
        const double freq = exp2(static_cast<double>(j) * (-2.0 * log2(rope_theta) / static_cast<double>(rotary_dim)));
        const float ang = static_cast<float>(static_cast<double>(rp) * freq);
        const float c = cosf(ang), s = sinf(ang);
        res = (d < half_rot) ? (s_vec[j] * c - s_vec[j + half_rot] * s)
                             : (s_vec[j + half_rot] * c + s_vec[j] * s);
    }
    idx_k_pool_cache[static_cast<size_t>(b_id) * idx_hd + d] = res;
}

// 3. Per-16-token query-group indexer scoring + top-K ascending block selection (`0 B` scratch).
// `g_scores_tmp`: optional `[B.div_ceil(16), max_blocks]` float scratch when `n_pool_blocks > 4096`.
// Grid: `(B.div_ceil(16), 1, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void qsa_indexer_topk_chunk_f32(
    const float* __restrict__ idx_q_m,
    const float* __restrict__ idx_k_pool,
    float* __restrict__ g_scores_tmp,
    int* __restrict__ sel_blocks,
    int* __restrict__ sel_counts,
    int B,
    int pos0,
    int idx_heads,
    int idx_hd,
    int compress_ratio,
    int top_k_blocks,
    int max_blocks
) {
    __shared__ float s_qmean[4][128];
    __shared__ float s_scores[4096];
    __shared__ int s_cnt;
    __shared__ float s_min;
    __shared__ float s_max;

    const int g = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0 = g * 16;
    const int m_len = ((B - m0) < 16) ? (B - m0) : 16;
    if (m_len <= 0) return;

    const int pos_end = pos0 + m0 + m_len - 1;
    const int n_blocks = (pos_end + 1) / compress_ratio;
    const int k_sel = (n_blocks < top_k_blocks) ? n_blocks : top_k_blocks;
    if (tid == 0) sel_counts[g] = k_sel;
    if (n_blocks <= 0) return;

    int* dst_blk = sel_blocks + static_cast<size_t>(g) * top_k_blocks;
    if (n_blocks <= top_k_blocks) {
        for (int b = tid; b < n_blocks; b += 256) dst_blk[b] = b;
        return;
    }

    // Build group-representative unit query per idx head (`idx_heads <= 4, idx_hd <= 128`).
    for (int idx = tid; idx < idx_heads * idx_hd; idx += 256) {
        const int h = idx / idx_hd;
        const int d = idx % idx_hd;
        float acc = 0.0f;
        for (int r = 0; r < m_len; ++r) {
            acc += idx_q_m[(static_cast<size_t>(m0 + r) * idx_heads + h) * idx_hd + d];
        }
        s_qmean[h][d] = acc / static_cast<float>(m_len);
    }
    __syncthreads();

    float* scores = (n_blocks <= 4096 || !g_scores_tmp)
        ? s_scores
        : (g_scores_tmp + static_cast<size_t>(g) * max_blocks);

    const float inv_sqrt_hd = rsqrtf(static_cast<float>(idx_hd));
    float loc_min = 1e30f;
    float loc_max = -1e30f;

    // 8 waves score blocks `b = wave, wave+8, ...`; all 32 lanes dot `idx_hd=128` (4 dims/lane).
    for (int b = wave; b < n_blocks; b += 8) {
        const int c4 = lane * 4;
        const float4 kv = (c4 < idx_hd)
            ? *reinterpret_cast<const float4*>(idx_k_pool + static_cast<size_t>(b) * idx_hd + c4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const float4 qv = (c4 < idx_hd)
                ? *reinterpret_cast<const float4*>(&s_qmean[h][c4])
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
        s_qmean[0][wave] = loc_min;
        s_qmean[0][8 + wave] = loc_max;
    }
    __syncthreads();
    if (tid == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_qmean[0][w]);
            mx = fmaxf(mx, s_qmean[0][8 + w]);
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
        for (int b = tid; b < n_blocks; b += 256) {
            if (scores[b] >= mid) c++;
        }
        const int wc = static_cast<int>(__popc(__ballot(false))); // unused placeholder avoided
        (void)wc;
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

    // First emit strictly greater `scores[b] > thresh`, then tie-fill `scores[b] == thresh`.
    // Keep sequential scan order by recording a bitmap in s_qmean (`<= 4096` -> `128` u32 masks,
    // or fallback unordered top-K for > 4096 which FA2 handles identically).
    if (n_blocks <= 4096) {
        uint32_t* keep_bits = reinterpret_cast<uint32_t*>(&s_qmean[0][0]);
        const int n_words = (n_blocks + 31) >> 5;
        for (int w = tid; w < n_words; w += 256) {
            uint32_t mask = 0u;
            const int b0 = w << 5;
            for (int r = 0; r < 32; ++r) {
                if (b0 + r < n_blocks && scores[b0 + r] > thresh) mask |= (1u << r);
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
                if (b0 + r < n_blocks && !(mask & (1u << r)) && scores[b0 + r] == thresh) {
                    const int slot = atomicAdd(&s_cnt, 1);
                    if (slot < k_sel) mask |= (1u << r);
                }
            }
            keep_bits[w] = mask;
        }
        __syncthreads();
        // Compact ascending block IDs cleanly (block-parallel prefix over `n_words <= 128`).
        if (tid == 0) {
            int out_idx = 0;
            for (int w = 0; w < n_words && out_idx < k_sel; ++w) {
                uint32_t m = keep_bits[w];
                while (m && out_idx < k_sel) {
                    const int bit = __ffs(m) - 1;
                    dst_blk[out_idx++] = (w << 5) + bit;
                    m &= m - 1u;
                }
            }
        }
    } else {
        for (int b = tid; b < n_blocks; b += 256) {
            if (scores[b] > thresh) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < k_sel) dst_blk[slot] = b;
            }
        }
        __syncthreads();
        for (int b = tid; b < n_blocks; b += 256) {
            if (scores[b] == thresh) {
                const int slot = atomicAdd(&s_cnt, 1);
                if (slot < k_sel) dst_blk[slot] = b;
            }
        }
    }
}

// 4. Pure FP16 FlashAttention-2 WMMA Prefill for QSA (`B_q=16, B_kv=32, hd=256`, 4 waves = 128 threads, <= 96 VGPRs).
// Supports both dense causal (`sel_blocks == nullptr`) and sparse top-K (`sel_blocks != nullptr` + recent tail).
// Grid: `(num_q_heads, B.div_ceil(16), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 2)
void fa2_wmma_qsa_prefill_f32(
    const float* __restrict__ q_m,          // [B, num_q_heads, hd]
    const float* __restrict__ gate_m,       // [B, num_q_heads, hd]
    const float* __restrict__ k_cache,      // [max_seq, num_kv_heads, hd]
    const float* __restrict__ v_cache,      // [max_seq, num_kv_heads, hd]
    const int* __restrict__ sel_blocks,     // [B.div_ceil(16), top_k_blocks] or nullptr
    const int* __restrict__ sel_counts,     // [B.div_ceil(16)] or nullptr
    float* __restrict__ out_m,              // [B, num_q_heads, hd]
    int B,
    int pos0,
    int num_q_heads,
    int num_kv_heads,
    int hd,                                 // must be <= 256 (QSA = 256)
    int compress_ratio,
    int top_k_blocks
) {
    __shared__ union {
        struct {
            uint16_t hi[32][264];
            uint16_t lo[32][264];
        } k;
        uint16_t v[256][40];
    } s_kv;
    __shared__ uint16_t s_q_hi[16][264];
    __shared__ uint16_t s_q_lo[16][264];
    __shared__ float s_scores[4][16][34];
    __shared__ uint16_t s_prob[16][40];
    __shared__ float s_row_max[16];
    __shared__ float s_row_denom[16];
    __shared__ float s_corr[16];
    __shared__ int s_kv_pos[32];

    const int h = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int lo_hi = lane >> 4;
    if (h >= num_q_heads) return;

    const int q0 = g * 16;
    const int q_len = ((B - q0) < 16) ? (B - q0) : 16;
    if (q_len <= 0) return;

    const int kvh = h / (num_q_heads / num_kv_heads);
    const float scale = rsqrtf(static_cast<float>(hd));

    auto pack21_4 = [](float4 v, uint2& hi_u2, uint2& lo_u2) {
        const __half h0 = __float2half_rn(v.x);
        const __half h1 = __float2half_rn(v.y);
        const __half h2 = __float2half_rn(v.z);
        const __half h3 = __float2half_rn(v.w);
        const __half l0 = __float2half_rn((v.x - __half2float(h0)) * 2048.0f);
        const __half l1 = __float2half_rn((v.y - __half2float(h1)) * 2048.0f);
        const __half l2 = __float2half_rn((v.z - __half2float(h2)) * 2048.0f);
        const __half l3 = __float2half_rn((v.w - __half2float(h3)) * 2048.0f);
        hi_u2.x = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h0))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h1)) << 16);
        hi_u2.y = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h2))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h3)) << 16);
        lo_u2.x = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l0))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l1)) << 16);
        lo_u2.y = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l2))
                | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&l3)) << 16);
    };

    if (tid < 16) {
        s_row_max[tid] = -1e30f;
        s_row_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }
    // Coalesced float4 load of Q[16, 256] -> 21-bit (s_kv.k.hi[0..15] + s_q_lo[0..15]).
#pragma nounroll
    for (int r = wave; r < 16; r += 4) {
        const float* qr = (r < q_len) ? (q_m + (static_cast<size_t>(q0 + r) * num_q_heads + h) * hd) : nullptr;
#pragma nounroll
        for (int h128 = 0; h128 < 2; ++h128) {
            const int c4 = h128 * 128 + lane * 4;
            uint2 hi_u2 = make_uint2(0u, 0u), lo_u2 = make_uint2(0u, 0u);
            if (qr && c4 + 3 < hd) {
                pack21_4(*reinterpret_cast<const float4*>(qr + c4), hi_u2, lo_u2);
            } else if (qr && c4 < hd) {
                const float4 qv = make_float4(
                    (c4 + 0 < hd) ? qr[c4 + 0] : 0.0f,
                    (c4 + 1 < hd) ? qr[c4 + 1] : 0.0f,
                    (c4 + 2 < hd) ? qr[c4 + 2] : 0.0f,
                    (c4 + 3 < hd) ? qr[c4 + 3] : 0.0f
                );
                pack21_4(qv, hi_u2, lo_u2);
            }
            *reinterpret_cast<uint2*>(&s_q_hi[r][c4]) = hi_u2;
            *reinterpret_cast<uint2*>(&s_q_lo[r][c4]) = lo_u2;
        }
    }
    __syncthreads();

    // Wave `w` holds O[16, 64] for cols `[w*64 .. w*64+63]` (32 VGPRs).
    f32x8 o_acc[4] = {};

    const int max_q_pos = pos0 + q0 + q_len - 1;
    const bool sparse_mode = (sel_blocks != nullptr);
    const int n_pool_complete = (max_q_pos + 1) / compress_ratio;
    const int sparse_blk_cnt = sparse_mode ? sel_counts[g] : 0;
    const int tail_start = n_pool_complete * compress_ratio;
    const int tail_len = (sparse_mode && max_q_pos >= tail_start) ? (max_q_pos - tail_start + 1) : 0;
    const int sparse_key_total = sparse_blk_cnt * compress_ratio + tail_len;
    const int total_keys = sparse_mode ? sparse_key_total : (max_q_pos + 1);
    const int num_kv_tiles = (total_keys + 31) >> 5;
    const int* g_sel = sparse_mode ? (sel_blocks + static_cast<size_t>(g) * top_k_blocks) : nullptr;

#pragma nounroll
    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        __syncthreads();
        if (tid < 32) {
            const int k_idx = kv_tile * 32 + tid;
            int kp = -1;
            if (k_idx < total_keys) {
                if (!sparse_mode) {
                    kp = k_idx;
                } else if (k_idx < sparse_blk_cnt * compress_ratio) {
                    const int b_i = k_idx / compress_ratio;
                    const int r_i = k_idx - b_i * compress_ratio;
                    kp = g_sel[b_i] * compress_ratio + r_i;
                } else {
                    kp = tail_start + (k_idx - sparse_blk_cnt * compress_ratio);
                }
            }
            s_kv_pos[tid] = kp;
        }
        __syncthreads();

        // Coalesced float4 K tile load `[32, hd]` -> 21-bit (`s_kv.k.hi`, `s_kv.k.lo`).
#pragma nounroll
        for (int r = wave; r < 32; r += 4) {
            const int kp = s_kv_pos[r];
            const float* kp_base = (kp >= 0) ? (k_cache + (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd) : nullptr;
#pragma nounroll
            for (int h128 = 0; h128 < 2; ++h128) {
                const int c4 = h128 * 128 + lane * 4;
                uint2 hi_u2 = make_uint2(0u, 0u), lo_u2 = make_uint2(0u, 0u);
                if (kp_base && c4 + 3 < hd) {
                    pack21_4(*reinterpret_cast<const float4*>(kp_base + c4), hi_u2, lo_u2);
                } else if (kp_base && c4 < hd) {
                    const float4 kv = make_float4(
                        (c4 + 0 < hd) ? kp_base[c4 + 0] : 0.0f,
                        (c4 + 1 < hd) ? kp_base[c4 + 1] : 0.0f,
                        (c4 + 2 < hd) ? kp_base[c4 + 2] : 0.0f,
                        (c4 + 3 < hd) ? kp_base[c4 + 3] : 0.0f
                    );
                    pack21_4(kv, hi_u2, lo_u2);
                }
                *reinterpret_cast<uint2*>(&s_kv.k.hi[r][c4]) = hi_u2;
                *reinterpret_cast<uint2*>(&s_kv.k.lo[r][c4]) = lo_u2;
            }
        }
        __syncthreads();

        // Each wave computes partial 21-bit S_w[16, 32] = Q_w[16, 64] @ K_w[32, 64]^T.
        f32x8 s_hi[2] = {};
        f32x8 s_lo[2] = {};
#pragma nounroll
        for (int kt = 0; kt < 4; ++kt) {
            const int d0 = wave * 64 + kt * 16;
            const f16x16 qh = load_f16x16_lds(&s_q_hi[r16][d0]);
            const f16x16 kh0 = load_f16x16_lds(&s_kv.k.hi[r16][d0]);
            const f16x16 kh1 = load_f16x16_lds(&s_kv.k.hi[16 + r16][d0]);
#if defined(__AMDGCN__)
            s_hi[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh, kh0, s_hi[0]);
            s_hi[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh, kh1, s_hi[1]);
            const f16x16 ql = load_f16x16_lds(&s_q_lo[r16][d0]);
            s_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ql, kh0, s_lo[0]);
            s_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ql, kh1, s_lo[1]);
            const f16x16 kl0 = load_f16x16_lds(&s_kv.k.lo[r16][d0]);
            const f16x16 kl1 = load_f16x16_lds(&s_kv.k.lo[16 + r16][d0]);
            s_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh, kl0, s_lo[0]);
            s_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh, kl1, s_lo[1]);
#endif
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_scores[wave][2 * e + lo_hi][nt * 16 + r16] = s_hi[nt][e] + (1.0f / 2048.0f) * s_lo[nt][e];
            }
        }
        __syncthreads();

        // Online softmax across 16 query rows x 32 KV cols: 4 rows/wave, 8 lanes/row (4 cols/lane).
        const int r_soft = wave * 4 + (lane >> 3);
        const int c_soft = lane & 7;
        const int q_pos = pos0 + q0 + r_soft;
        float sc_v[4];
        bool ok_v[4];
        float tile_max = -1e30f;
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            const int col = c_soft + ci * 8;
            const int kp = s_kv_pos[col];
            const float raw = s_scores[0][r_soft][col] + s_scores[1][r_soft][col]
                            + s_scores[2][r_soft][col] + s_scores[3][r_soft][col];
            ok_v[ci] = (r_soft < q_len) && (kp >= 0) && (kp <= q_pos);
            sc_v[ci] = ok_v[ci] ? (raw * scale) : -1e30f;
            tile_max = fmaxf(tile_max, sc_v[ci]);
        }
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 4, 32));

        const float old_max = s_row_max[r_soft];
        const float new_max = fmaxf(old_max, tile_max);
        const float corr = (tile_max > -1e20f || old_max > -1e20f) ? expf(old_max - new_max) : 1.0f;

        float p_sum = 0.0f;
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            const int col = c_soft + ci * 8;
            const float pv = (ok_v[ci] && new_max > -1e20f) ? expf(sc_v[ci] - new_max) : 0.0f;
            p_sum += pv;
            s_prob[r_soft][col] = fa2_f32_to_f16_bits(pv * 1024.0f);
        }
        p_sum += __shfl_xor(p_sum, 1, 32);
        p_sum += __shfl_xor(p_sum, 2, 32);
        p_sum += __shfl_xor(p_sum, 4, 32);

        if (c_soft == 0) {
            s_corr[r_soft] = corr;
            s_row_max[r_soft] = new_max;
            s_row_denom[r_soft] = s_row_denom[r_soft] * corr + p_sum;
        }
        __syncthreads();

        // Rescale O_acc[4] BEFORE V load/WMMA.
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float c_f = s_corr[2 * e + lo_hi];
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                o_acc[kt][e] *= c_f;
            }
        }

        // Load V[32, hd] transposed into `s_kv.v[256][40]` (`#pragma nounroll` to keep VGPRs <= 112).
#pragma nounroll
        for (int r = wave; r < 32; r += 4) {
            const int kp = s_kv_pos[r];
            const float* vp_base = (kp >= 0) ? (v_cache + (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd) : nullptr;
#pragma nounroll
            for (int h128 = 0; h128 < 2; ++h128) {
                const int d4 = h128 * 128 + lane * 4;
                uint16_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
                if (vp_base && d4 + 3 < hd) {
                    const float4 vv = *reinterpret_cast<const float4*>(vp_base + d4);
                    v0 = fa2_f32_to_f16_bits(vv.x);
                    v1 = fa2_f32_to_f16_bits(vv.y);
                    v2 = fa2_f32_to_f16_bits(vv.z);
                    v3 = fa2_f32_to_f16_bits(vv.w);
                } else if (vp_base && d4 < hd) {
                    if (d4 + 0 < hd) v0 = fa2_f32_to_f16_bits(vp_base[d4 + 0]);
                    if (d4 + 1 < hd) v1 = fa2_f32_to_f16_bits(vp_base[d4 + 1]);
                    if (d4 + 2 < hd) v2 = fa2_f32_to_f16_bits(vp_base[d4 + 2]);
                    if (d4 + 3 < hd) v3 = fa2_f32_to_f16_bits(vp_base[d4 + 3]);
                }
                s_kv.v[d4 + 0][r] = v0;
                s_kv.v[d4 + 1][r] = v1;
                s_kv.v[d4 + 2][r] = v2;
                s_kv.v[d4 + 3][r] = v3;
            }
        }
        __syncthreads();

        // O_w += P[16, 32] @ V[32, hd].
#pragma nounroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ks = kh * 16;
            const f16x16 ap = load_f16x16_lds(&s_prob[r16][ks]);
#pragma nounroll
            for (int kt = 0; kt < 4; ++kt) {
                const f16x16 bv = load_f16x16_lds(&s_kv.v[wave * 64 + kt * 16 + r16][ks]);
#if defined(__AMDGCN__)
                o_acc[kt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv, o_acc[kt]);
#endif
            }
        }
    }

    // Final normalize & gated write: `out = (O / denom) * sigmoid(gate)`.
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int col_d = wave * 64 + kt * 16 + r16;
        if (col_d < hd) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 2 * e + lo_hi;
                if (r < q_len) {
                    const float denom = s_row_denom[r];
                    const float ctx = (denom > 0.0f) ? (o_acc[kt][e] / (1024.0f * denom)) : 0.0f;
                    const size_t out_off = (static_cast<size_t>(q0 + r) * num_q_heads + h) * hd + col_d;
                    const float g_val = gate_m[out_off];
                    out_m[out_off] = ctx * (1.0f / (1.0f + expf(-g_val)));
                }
            }
        }
    }
}

__device__ __forceinline__ f16x16 load_f16x16_lds_u2(const uint16_t* row_k0) {
    const uint2 v0 = *reinterpret_cast<const uint2*>(row_k0 + 0);
    const uint2 v1 = *reinterpret_cast<const uint2*>(row_k0 + 4);
    const uint2 v2 = *reinterpret_cast<const uint2*>(row_k0 + 8);
    const uint2 v3 = *reinterpret_cast<const uint2*>(row_k0 + 12);
    f16x16 out;
    const uint32_t w[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t lo = static_cast<uint16_t>(w[i] & 0xFFFFu);
        const uint16_t hi = static_cast<uint16_t>(w[i] >> 16);
        out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&lo);
        out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&hi);
    }
    return out;
}

__device__ __forceinline__ uint4 pack_f32x8_to_u4(const float* src, int valid_n) {
    if (valid_n >= 8) {
        const float4 a = *reinterpret_cast<const float4*>(src + 0);
        const float4 b = *reinterpret_cast<const float4*>(src + 4);
        const __half2 h01 = __halves2half2(__float2half_rn(a.x), __float2half_rn(a.y));
        const __half2 h23 = __halves2half2(__float2half_rn(a.z), __float2half_rn(a.w));
        const __half2 h45 = __halves2half2(__float2half_rn(b.x), __float2half_rn(b.y));
        const __half2 h67 = __halves2half2(__float2half_rn(b.z), __float2half_rn(b.w));
        return make_uint4(
            *reinterpret_cast<const uint32_t*>(&h01),
            *reinterpret_cast<const uint32_t*>(&h23),
            *reinterpret_cast<const uint32_t*>(&h45),
            *reinterpret_cast<const uint32_t*>(&h67)
        );
    }
    const uint32_t h0 = (valid_n > 0) ? fa2_f32_to_f16_bits(src[0]) : 0u;
    const uint32_t h1 = (valid_n > 1) ? fa2_f32_to_f16_bits(src[1]) : 0u;
    const uint32_t h2 = (valid_n > 2) ? fa2_f32_to_f16_bits(src[2]) : 0u;
    const uint32_t h3 = (valid_n > 3) ? fa2_f32_to_f16_bits(src[3]) : 0u;
    const uint32_t h4 = (valid_n > 4) ? fa2_f32_to_f16_bits(src[4]) : 0u;
    const uint32_t h5 = (valid_n > 5) ? fa2_f32_to_f16_bits(src[5]) : 0u;
    const uint32_t h6 = (valid_n > 6) ? fa2_f32_to_f16_bits(src[6]) : 0u;
    return make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6);
}

__device__ __forceinline__ uint4 fa2_pack_u16x8(const uint16_t* src, int valid_n) {
    if (valid_n >= 8) {
        return *reinterpret_cast<const uint4*>(src);
    }
    const uint32_t h0 = (valid_n > 0) ? static_cast<uint32_t>(src[0]) : 0u;
    const uint32_t h1 = (valid_n > 1) ? static_cast<uint32_t>(src[1]) : 0u;
    const uint32_t h2 = (valid_n > 2) ? static_cast<uint32_t>(src[2]) : 0u;
    const uint32_t h3 = (valid_n > 3) ? static_cast<uint32_t>(src[3]) : 0u;
    const uint32_t h4 = (valid_n > 4) ? static_cast<uint32_t>(src[4]) : 0u;
    const uint32_t h5 = (valid_n > 5) ? static_cast<uint32_t>(src[5]) : 0u;
    const uint32_t h6 = (valid_n > 6) ? static_cast<uint32_t>(src[6]) : 0u;
    return make_uint4(h0 | (h1 << 16), h2 | (h3 << 16), h4 | (h5 << 16), h6);
}

__device__ __forceinline__ f16x16 fa2_u4x2_to_f16x16(uint4 lo, uint4 hi) {
    f16x16 out;
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t l16 = static_cast<uint16_t>(w[i] & 0xFFFFu);
        const uint16_t h16 = static_cast<uint16_t>(w[i] >> 16);
        out[2 * i + 0] = *reinterpret_cast<const _Float16*>(&l16);
        out[2 * i + 1] = *reinterpret_cast<const _Float16*>(&h16);
    }
    return out;
}

__device__ __forceinline__ f16x16 fa2_load_f16x16_global(const uint16_t* src, int valid_n) {
    if (valid_n >= 16) {
        return load_f16x16_lds(src);
    }
    const uint4 lo = fa2_pack_u16x8(src, valid_n);
    const uint4 hi = (valid_n > 8) ? fa2_pack_u16x8(src + 8, valid_n - 8) : make_uint4(0u, 0u, 0u, 0u);
    return fa2_u4x2_to_f16x16(lo, hi);
}

__device__ __forceinline__ f16x16 fa2_load_f16x16_f32(const float* src, int valid_n) {
    const uint4 lo = pack_f32x8_to_u4(src, valid_n);
    const uint4 hi = (valid_n > 8) ? pack_f32x8_to_u4(src + 8, valid_n - 8) : make_uint4(0u, 0u, 0u, 0u);
    return fa2_u4x2_to_f16x16(lo, hi);
}

// 5. GQA-12 Shared-KV FlashAttention-2 WMMA Prefill for QSA (`48 Q-rows = 4 tokens x 12 GQA heads`, 25.4 KB LDS -> 2 blocks/CU).
// Reads Q directly via L1/L2 (zero s_q LDS), optional FP16 Q/K/V, and ks=32 P@V loop (2 barriers).
// Grid: `(num_kv_heads * (gqa.div_ceil(12)), B.div_ceil(4), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void fa2_wmma_qsa_gqa12_f32(
    const float* __restrict__ q_m,          // [B, num_q_heads, hd]
    const float* __restrict__ gate_m,       // [B, num_q_heads, hd]
    const float* __restrict__ k_cache,      // [max_seq, num_kv_heads, hd]
    const float* __restrict__ v_cache,      // [max_seq, num_kv_heads, hd]
    const int* __restrict__ sel_blocks,     // [B.div_ceil(16), top_k_blocks] or nullptr
    const int* __restrict__ sel_counts,     // [B.div_ceil(16)] or nullptr
    float* __restrict__ out_m,              // [B, num_q_heads, hd]
    int B,
    int pos0,
    int num_q_heads,
    int num_kv_heads,
    int hd,                                 // must be <= 256 (QSA = 256)
    int compress_ratio,
    int top_k_blocks,
    const __half* __restrict__ q_f16_opt,
    const __half* __restrict__ k_f16_opt,
    const __half* __restrict__ v_f16_opt
) {
    __shared__ union {
        uint16_t k[64][136];                // 17,408 B (16B-aligned rows, 128 dims/step)
        float score[48][66];                // 12,672 B
        struct {
            uint16_t p[48][64];             //  6,144 B (16B-aligned rows)
            uint16_t v[256][36];            // 18,432 B (8B-aligned rows, ks step 32)
        } pv;
    } u;                                    // 24,576 B
    __shared__ float s_max[48];
    __shared__ float s_denom[48];
    __shared__ float s_corr[48];
    __shared__ int s_pos[64];               //    832 B -> Total = 25,408 B (< 32 KB -> 2 blocks/CU)

    const int gqa = num_q_heads / num_kv_heads;
    const int n_hg = (gqa + 11) / 12;
    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / n_hg;
    const int hg = bx - kvh * n_hg;
    const int r0 = static_cast<int>(blockIdx.y) * 4;
    if (r0 >= B || kvh >= num_kv_heads) return;

    const int h_base = kvh * gqa + hg * 12;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int lo_hi = lane >> 4;
    const float scale = rsqrtf(static_cast<float>(hd));

    if (tid < 48) {
        s_max[tid] = -1e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    const int w_m = wave >> 2; // 0..1
    const int w_n = wave & 3;  // 0..3 (16 KV cols)
    const int kr_base = tid >> 4; // 0..15 (4 passes -> 64 rows)
    const int kc = (tid & 15) << 3; // 0..120 (16 threads * 8 halfs = 128 dims)

    const int row_a = w_m * 16 + r16;
    const int rr_a = row_a / 12;
    const int hh_a = row_a - rr_a * 12;
    const int qr_a = r0 + rr_a;
    const bool valid_a = (qr_a < B) && ((hg * 12 + hh_a) < gqa);
    const size_t off_qa = (static_cast<size_t>(qr_a) * num_q_heads + h_base + hh_a) * hd;
    const uint16_t* qa_16 = (valid_a && q_f16_opt) ? (reinterpret_cast<const uint16_t*>(q_f16_opt) + off_qa) : nullptr;
    const float* qa_32 = (valid_a && !q_f16_opt) ? (q_m + off_qa) : nullptr;

    const int row_2 = 32 + r16;
    const int rr_2 = row_2 / 12;
    const int hh_2 = row_2 - rr_2 * 12;
    const int qr_2 = r0 + rr_2;
    const bool valid_2 = (qr_2 < B) && ((hg * 12 + hh_2) < gqa);
    const size_t off_q2 = (static_cast<size_t>(qr_2) * num_q_heads + h_base + hh_2) * hd;
    const uint16_t* q2_16 = (valid_2 && q_f16_opt) ? (reinterpret_cast<const uint16_t*>(q_f16_opt) + off_q2) : nullptr;
    const float* q2_32 = (valid_2 && !q_f16_opt) ? (q_m + off_q2) : nullptr;

    f32x8 o_acc[3][2] = {};

    const bool sparse_mode = (sel_blocks != nullptr);
    const int g = r0 >> 4;
    const int g_len = ((B - g * 16) < 16) ? (B - g * 16) : 16;
    const int max_q_pos_g = pos0 + g * 16 + g_len - 1;
    const int max_r_tile = ((B - r0) < 4) ? (B - r0 - 1) : 3;
    const int max_q_pos_tile = pos0 + r0 + max_r_tile;
    const int n_pool_complete = (max_q_pos_g + 1) / compress_ratio;
    const int sparse_blk_cnt = sparse_mode ? sel_counts[g] : 0;
    const int tail_start = n_pool_complete * compress_ratio;
    const int tail_len = (sparse_mode && max_q_pos_tile >= tail_start) ? (max_q_pos_tile - tail_start + 1) : 0;
    const int total_keys = sparse_mode ? (sparse_blk_cnt * compress_ratio + tail_len) : (max_q_pos_tile + 1);
    const int num_kv_tiles = (total_keys + 63) >> 6;
    const int* g_sel = sparse_mode ? (sel_blocks + static_cast<size_t>(g) * top_k_blocks) : nullptr;

#pragma nounroll
    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        lds_sync();
        if (tid < 64) {
            const int k_idx = kv_tile * 64 + tid;
            int kp = -1;
            if (k_idx < total_keys) {
                if (!sparse_mode) {
                    kp = k_idx;
                } else if (k_idx < sparse_blk_cnt * compress_ratio) {
                    const int b_i = k_idx / compress_ratio;
                    const int r_i = k_idx - b_i * compress_ratio;
                    kp = g_sel[b_i] * compress_ratio + r_i;
                } else {
                    kp = tail_start + (k_idx - sparse_blk_cnt * compress_ratio);
                }
            }
            if (kp > max_q_pos_tile) kp = -1;
            s_pos[tid] = kp;
        }
        lds_sync();

        f32x8 sc_acc_a = {};
        f32x8 sc_acc_2 = {};
        const uint16_t* k16_base = reinterpret_cast<const uint16_t*>(k_f16_opt);

#pragma nounroll
        for (int d0 = 0; d0 < hd; d0 += 128) {
            if (d0 > 0) lds_sync();
            const int rem = hd - (d0 + kc);
#pragma nounroll
            for (int p = 0; p < 4; ++p) {
                const int kr = kr_base + p * 16;
                const int kp = s_pos[kr];
                uint4 k4 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && rem > 0) {
                    const size_t k_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + d0 + kc;
                    k4 = k_f16_opt
                        ? fa2_pack_u16x8(k16_base + k_off, rem)
                        : pack_f32x8_to_u4(k_cache + k_off, rem);
                }
                *reinterpret_cast<uint4*>(&u.k[kr][kc]) = k4;
            }
            lds_sync();

            const int n_sub = ((hd - d0) + 15) >> 4;
#pragma nounroll
            for (int sub = 0; sub < 8; ++sub) {
                if (sub < n_sub) {
                    const int d_off = d0 + sub * 16;
                    const int rem_d = hd - d_off;
                    const f16x16 kf = load_f16x16_lds(&u.k[w_n * 16 + r16][sub * 16]);
                    const f16x16 qf_a = qa_16
                        ? fa2_load_f16x16_global(qa_16 + d_off, rem_d)
                        : (qa_32 ? fa2_load_f16x16_f32(qa_32 + d_off, rem_d) : f16x16{});
#if defined(__AMDGCN__)
                    sc_acc_a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf_a, kf, sc_acc_a);
#endif
                    if ((sub >> 2) == w_m) {
                        const f16x16 qf_2 = q2_16
                            ? fa2_load_f16x16_global(q2_16 + d_off, rem_d)
                            : (q2_32 ? fa2_load_f16x16_f32(q2_32 + d_off, rem_d) : f16x16{});
#if defined(__AMDGCN__)
                        sc_acc_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf_2, kf, sc_acc_2);
#endif
                    }
                }
            }
        }
        lds_sync();

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            u.score[w_m * 16 + 2 * e + lo_hi][w_n * 16 + r16] = sc_acc_a[e];
        }
        if (w_m == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u.score[32 + 2 * e + lo_hi][w_n * 16 + r16] = sc_acc_2[e];
            }
        }
        lds_sync();
        if (w_m == 1) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u.score[32 + 2 * e + lo_hi][w_n * 16 + r16] += sc_acc_2[e];
            }
        }
        lds_sync();

        // 2-pass online softmax across 48 Q-rows x 64 KV-cols (8 threads/row); store u.pv.p after both passes read u.score.
        const int c_s = tid & 7;
        auto softmax_row = [&](int r_s, uint16_t (&p_out)[8]) {
            const int row_loc = r_s / 12;
            const int h_loc = r_s - row_loc * 12;
            const int q_pos_r = pos0 + r0 + row_loc;
            const bool valid_row = ((r0 + row_loc) < B) && ((hg * 12 + h_loc) < gqa);
            float sc_v[8];
            uint32_t ok_mask = 0u;
            float tile_max = -1e30f;
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int col = c_s + ci * 8;
                const int kp = s_pos[col];
                const bool ok = valid_row && (kp >= 0) && (kp <= q_pos_r);
                if (ok) ok_mask |= (1u << ci);
                sc_v[ci] = ok ? (u.score[r_s][col] * scale) : -1e30f;
                tile_max = fmaxf(tile_max, sc_v[ci]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 4, 32));

            const float old_max = s_max[r_s];
            const float new_max = fmaxf(old_max, tile_max);
            const float corr = (tile_max > -1e20f || old_max > -1e20f) ? expf(old_max - new_max) : 1.0f;

            float p_sum = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const float pv = ((ok_mask & (1u << ci)) && new_max > -1e20f) ? expf(sc_v[ci] - new_max) : 0.0f;
                p_out[ci] = fa2_f32_to_f16_bits(pv);
                p_sum += pv;
            }
            p_sum += __shfl_xor(p_sum, 1, 32);
            p_sum += __shfl_xor(p_sum, 2, 32);
            p_sum += __shfl_xor(p_sum, 4, 32);

            if (c_s == 0) {
                s_corr[r_s] = corr;
                s_max[r_s] = new_max;
                s_denom[r_s] = s_denom[r_s] * corr + p_sum;
            }
        };

        const int r_s0 = tid >> 3; // 0..31
        uint16_t p0[8], p1[8];
        softmax_row(r_s0, p0);
        if (tid < 128) {
            softmax_row(32 + r_s0, p1);
        }

        // Must finish reading u.score across both passes before overwriting u.pv.p inside the union.
        lds_sync();
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) {
            u.pv.p[r_s0][c_s + ci * 8] = p0[ci];
        }
        if (tid < 128) {
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                u.pv.p[32 + r_s0][c_s + ci * 8] = p1[ci];
            }
        }
        lds_sync();

#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c_f = s_corr[mt * 16 + 2 * e + lo_hi];
                o_acc[mt][0][e] *= c_f;
                o_acc[mt][1][e] *= c_f;
            }
        }

        const int v_r = tid >> 5;
        const int v_d = (tid & 31) << 3;
        const uint16_t* v16_base = reinterpret_cast<const uint16_t*>(v_f16_opt);
#pragma nounroll
        for (int ks = 0; ks < 64; ks += 32) {
            if (ks > 0) lds_sync();
#pragma nounroll
            for (int kk0 = 0; kk0 < 32; kk0 += 8) {
                const int kk = kk0 + v_r;
                const int kp = s_pos[ks + kk];
                uint4 v4_16 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && v_d < hd) {
                    const size_t v_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + v_d;
                    v4_16 = v_f16_opt
                        ? fa2_pack_u16x8(v16_base + v_off, hd - v_d)
                        : pack_f32x8_to_u4(v_cache + v_off, hd - v_d);
                }
                u.pv.v[v_d + 0][kk] = static_cast<uint16_t>(v4_16.x & 0xFFFFu);
                u.pv.v[v_d + 1][kk] = static_cast<uint16_t>(v4_16.x >> 16);
                u.pv.v[v_d + 2][kk] = static_cast<uint16_t>(v4_16.y & 0xFFFFu);
                u.pv.v[v_d + 3][kk] = static_cast<uint16_t>(v4_16.y >> 16);
                u.pv.v[v_d + 4][kk] = static_cast<uint16_t>(v4_16.z & 0xFFFFu);
                u.pv.v[v_d + 5][kk] = static_cast<uint16_t>(v4_16.z >> 16);
                u.pv.v[v_d + 6][kk] = static_cast<uint16_t>(v4_16.w & 0xFFFFu);
                u.pv.v[v_d + 7][kk] = static_cast<uint16_t>(v4_16.w >> 16);
            }
            lds_sync();

#pragma unroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const int k_off = k_sub * 16;
                const f16x16 bv0 = load_f16x16_lds_u2(&u.pv.v[wave * 32 + 0 + r16][k_off]);
                const f16x16 bv1 = load_f16x16_lds_u2(&u.pv.v[wave * 32 + 16 + r16][k_off]);
#pragma unroll
                for (int mt = 0; mt < 3; ++mt) {
                    const f16x16 ap = load_f16x16_lds(&u.pv.p[mt * 16 + r16][ks + k_off]);
#if defined(__AMDGCN__)
                    o_acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv0, o_acc[mt][0]);
                    o_acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv1, o_acc[mt][1]);
#endif
                }
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col_d = wave * 32 + nt * 16 + r16;
        if (col_d < hd) {
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mt * 16 + 2 * e + lo_hi;
                    const int row_loc = m / 12;
                    const int h_loc = m - row_loc * 12;
                    const int r = r0 + row_loc;
                    const int hg_h = hg * 12 + h_loc;
                    if (r < B && hg_h < gqa) {
                        const float denom = s_denom[m];
                        const float ctx = (denom > 0.0f) ? (o_acc[mt][nt][e] / denom) : 0.0f;
                        const size_t out_off = (static_cast<size_t>(r) * num_q_heads + h_base + h_loc) * hd + col_d;
                        const float g_val = gate_m[out_off];
                        out_m[out_off] = ctx * (1.0f / (1.0f + expf(-g_val)));
                    }
                }
            }
        }
    }
}

// 6. 8-token GQA-12 Shared-KV FlashAttention-2 WMMA Prefill (`96 Q-rows = 8 tokens x 12 GQA heads`, 32,128 B LDS -> 2 blocks/CU).
// Grid: `(num_kv_heads * (gqa.div_ceil(12)), B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void fa2_wmma_qsa_gqa12_t8_f32(
    const float* __restrict__ q_m,          // [B, num_q_heads, hd]
    const float* __restrict__ gate_m,       // [B, num_q_heads, hd]
    const float* __restrict__ k_cache,      // [max_seq, num_kv_heads, hd]
    const float* __restrict__ v_cache,      // [max_seq, num_kv_heads, hd]
    const int* __restrict__ sel_blocks,     // [B.div_ceil(16), top_k_blocks] or nullptr
    const int* __restrict__ sel_counts,     // [B.div_ceil(16)] or nullptr
    float* __restrict__ out_m,              // [B, num_q_heads, hd]
    int B,
    int pos0,
    int num_q_heads,
    int num_kv_heads,
    int hd,                                 // must be <= 256 (QSA = 256)
    int compress_ratio,
    int top_k_blocks,
    const __half* __restrict__ q_f16_opt,
    const __half* __restrict__ k_f16_opt,
    const __half* __restrict__ v_f16_opt
) {
    __shared__ union {
        uint16_t k[64][136];                // 17,408 B
        float score[96][66];                // 25,344 B
        struct {
            uint16_t p[96][64];             // 12,288 B
            uint16_t v[256][36];            // 18,432 B
        } pv;                               // 30,720 B
    } u;                                    // 30,720 B
    __shared__ float s_max[96];
    __shared__ float s_denom[96];
    __shared__ float s_corr[96];
    __shared__ int s_pos[64];               //  1,408 B -> Total = 32,128 B (< 32 KB -> 2 blocks/CU)

    const int gqa = num_q_heads / num_kv_heads;
    const int n_hg = (gqa + 11) / 12;
    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / n_hg;
    const int hg = bx - kvh * n_hg;
    const int r0 = static_cast<int>(blockIdx.y) * 8;
    if (r0 >= B || kvh >= num_kv_heads) return;

    const int h_base = kvh * gqa + hg * 12;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int lo_hi = lane >> 4;
    const float scale = rsqrtf(static_cast<float>(hd));

    if (tid < 96) {
        s_max[tid] = -1e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    const int w_m = wave >> 2; // 0..1 (48 Q-rows each -> total 96 Q-rows)
    const int w_n = wave & 3;  // 0..3 (16 KV cols each -> total 64 KV cols)
    const int kr_base = tid >> 4; // 0..15
    const int kc = (tid & 15) << 3; // 0..120

    f32x8 o_acc[6][2] = {};

    const bool sparse_mode = (sel_blocks != nullptr);
    const int g = r0 >> 4;
    const int g_len = ((B - g * 16) < 16) ? (B - g * 16) : 16;
    const int max_q_pos_g = pos0 + g * 16 + g_len - 1;
    const int max_r_tile = ((B - r0) < 8) ? (B - r0 - 1) : 7;
    const int max_q_pos_tile = pos0 + r0 + max_r_tile;
    const int n_pool_complete = (max_q_pos_g + 1) / compress_ratio;
    const int sparse_blk_cnt = sparse_mode ? sel_counts[g] : 0;
    const int tail_start = n_pool_complete * compress_ratio;
    const int tail_len = (sparse_mode && max_q_pos_tile >= tail_start) ? (max_q_pos_tile - tail_start + 1) : 0;
    const int total_keys = sparse_mode ? (sparse_blk_cnt * compress_ratio + tail_len) : (max_q_pos_tile + 1);
    const int num_kv_tiles = (total_keys + 63) >> 6;
    const int* g_sel = sparse_mode ? (sel_blocks + static_cast<size_t>(g) * top_k_blocks) : nullptr;
    const uint16_t* q16_base = reinterpret_cast<const uint16_t*>(q_f16_opt);
    const uint16_t* k16_base = reinterpret_cast<const uint16_t*>(k_f16_opt);
    const uint16_t* v16_base = reinterpret_cast<const uint16_t*>(v_f16_opt);

#pragma nounroll
    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        lds_sync();
        if (tid < 64) {
            const int k_idx = kv_tile * 64 + tid;
            int kp = -1;
            if (k_idx < total_keys) {
                if (!sparse_mode) {
                    kp = k_idx;
                } else if (k_idx < sparse_blk_cnt * compress_ratio) {
                    const int b_i = k_idx / compress_ratio;
                    const int r_i = k_idx - b_i * compress_ratio;
                    kp = g_sel[b_i] * compress_ratio + r_i;
                } else {
                    kp = tail_start + (k_idx - sparse_blk_cnt * compress_ratio);
                }
            }
            if (kp > max_q_pos_tile) kp = -1;
            s_pos[tid] = kp;
        }
        lds_sync();

        f32x8 sc_acc[3] = {};

#pragma nounroll
        for (int d0 = 0; d0 < hd; d0 += 128) {
            if (d0 > 0) lds_sync();
            const int rem = hd - (d0 + kc);
#pragma nounroll
            for (int p = 0; p < 4; ++p) {
                const int kr = kr_base + p * 16;
                const int kp = s_pos[kr];
                uint4 k4 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && rem > 0) {
                    const size_t k_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + d0 + kc;
                    k4 = k_f16_opt
                        ? fa2_pack_u16x8(k16_base + k_off, rem)
                        : pack_f32x8_to_u4(k_cache + k_off, rem);
                }
                *reinterpret_cast<uint4*>(&u.k[kr][kc]) = k4;
            }
            lds_sync();

            const int n_sub = ((hd - d0) + 15) >> 4;
#pragma nounroll
            for (int sub = 0; sub < 8; ++sub) {
                if (sub < n_sub) {
                    const int d_off = d0 + sub * 16;
                    const int rem_d = hd - d_off;
                    const f16x16 kf = load_f16x16_lds(&u.k[w_n * 16 + r16][sub * 16]);
                    if (q_f16_opt && (hd & 15) == 0) {
#pragma unroll
                        for (int mt = 0; mt < 3; ++mt) {
                            const int row_q = (w_m * 3 + mt) * 16 + r16;
                            const int rr = row_q / 12;
                            const int hh = row_q - rr * 12;
                            const int qr = r0 + rr;
                            const bool qv = (qr < B) && ((hg * 12 + hh) < gqa);
                            const size_t q_off = (static_cast<size_t>(qr) * num_q_heads + h_base + hh) * hd + d_off;
                            const f16x16 qf = qv ? load_f16x16_lds(q16_base + q_off) : f16x16{};
#if defined(__AMDGCN__)
                            sc_acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, sc_acc[mt]);
#endif
                        }
                    } else {
#pragma unroll
                        for (int mt = 0; mt < 3; ++mt) {
                            const int row_q = (w_m * 3 + mt) * 16 + r16;
                            const int rr = row_q / 12;
                            const int hh = row_q - rr * 12;
                            const int qr = r0 + rr;
                            const bool qv = (qr < B) && ((hg * 12 + hh) < gqa);
                            const size_t q_off = (static_cast<size_t>(qr) * num_q_heads + h_base + hh) * hd + d_off;
                            const f16x16 qf = qv
                                ? (q_f16_opt
                                    ? fa2_load_f16x16_global(q16_base + q_off, rem_d)
                                    : fa2_load_f16x16_f32(q_m + q_off, rem_d))
                                : f16x16{};
#if defined(__AMDGCN__)
                            sc_acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, sc_acc[mt]);
#endif
                        }
                    }
                }
            }
        }
        lds_sync();

#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u.score[(w_m * 3 + mt) * 16 + 2 * e + lo_hi][w_n * 16 + r16] = sc_acc[mt][e];
            }
        }
        lds_sync();

        const int c_s = tid & 7;
        const int r_s0 = tid >> 3; // 0..31
        auto softmax_row = [&](int r_s, uint32_t (&p_pk)[4]) {
            const int row_loc = r_s / 12;
            const int h_loc = r_s - row_loc * 12;
            const int q_pos_r = pos0 + r0 + row_loc;
            const bool valid_row = ((r0 + row_loc) < B) && ((hg * 12 + h_loc) < gqa);
            float sc_v[8];
            uint32_t ok_mask = 0u;
            float tile_max = -1e30f;
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int col = c_s + ci * 8;
                const int kp = s_pos[col];
                const bool ok = valid_row && (kp >= 0) && (kp <= q_pos_r);
                if (ok) ok_mask |= (1u << ci);
                sc_v[ci] = ok ? (u.score[r_s][col] * scale) : -1e30f;
                tile_max = fmaxf(tile_max, sc_v[ci]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 4, 32));

            const float old_max = s_max[r_s];
            const float new_max = fmaxf(old_max, tile_max);
            const float corr = (tile_max > -1e20f || old_max > -1e20f) ? expf(old_max - new_max) : 1.0f;

            float p_sum = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float pv0 = ((ok_mask & (1u << (2 * ci + 0))) && new_max > -1e20f) ? expf(sc_v[2 * ci + 0] - new_max) : 0.0f;
                const float pv1 = ((ok_mask & (1u << (2 * ci + 1))) && new_max > -1e20f) ? expf(sc_v[2 * ci + 1] - new_max) : 0.0f;
                p_pk[ci] = fa2_f32_to_f16_bits(pv0) | (static_cast<uint32_t>(fa2_f32_to_f16_bits(pv1)) << 16);
                p_sum += pv0 + pv1;
            }
            p_sum += __shfl_xor(p_sum, 1, 32);
            p_sum += __shfl_xor(p_sum, 2, 32);
            p_sum += __shfl_xor(p_sum, 4, 32);

            if (c_s == 0) {
                s_corr[r_s] = corr;
                s_max[r_s] = new_max;
                s_denom[r_s] = s_denom[r_s] * corr + p_sum;
            }
        };

        auto write_p_row = [&](int row_s, const uint32_t (&p_pk)[4]) {
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                u.pv.p[row_s][c_s + (2 * ci + 0) * 8] = static_cast<uint16_t>(p_pk[ci] & 0xFFFFu);
                u.pv.p[row_s][c_s + (2 * ci + 1) * 8] = static_cast<uint16_t>(p_pk[ci] >> 16);
            }
        };
#pragma nounroll
        for (int sr = 0; sr < 3; ++sr) {
            const int row_s = sr * 32 + r_s0;
            uint32_t p_pk[4];
            softmax_row(row_s, p_pk);
            lds_sync();
            write_p_row(row_s, p_pk);
        }
        lds_sync();

#pragma unroll
        for (int mt = 0; mt < 6; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c_f = s_corr[mt * 16 + 2 * e + lo_hi];
                o_acc[mt][0][e] *= c_f;
                o_acc[mt][1][e] *= c_f;
            }
        }

        const int v_r = tid >> 5;
        const int v_d = (tid & 31) << 3;
#pragma nounroll
        for (int ks = 0; ks < 64; ks += 32) {
            if (ks > 0) lds_sync();
#pragma nounroll
            for (int kk0 = 0; kk0 < 32; kk0 += 8) {
                const int kk = kk0 + v_r;
                const int kp = s_pos[ks + kk];
                uint4 v4_16 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && v_d < hd) {
                    const size_t v_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + v_d;
                    v4_16 = v_f16_opt
                        ? fa2_pack_u16x8(v16_base + v_off, hd - v_d)
                        : pack_f32x8_to_u4(v_cache + v_off, hd - v_d);
                }
                u.pv.v[v_d + 0][kk] = static_cast<uint16_t>(v4_16.x & 0xFFFFu);
                u.pv.v[v_d + 1][kk] = static_cast<uint16_t>(v4_16.x >> 16);
                u.pv.v[v_d + 2][kk] = static_cast<uint16_t>(v4_16.y & 0xFFFFu);
                u.pv.v[v_d + 3][kk] = static_cast<uint16_t>(v4_16.y >> 16);
                u.pv.v[v_d + 4][kk] = static_cast<uint16_t>(v4_16.z & 0xFFFFu);
                u.pv.v[v_d + 5][kk] = static_cast<uint16_t>(v4_16.z >> 16);
                u.pv.v[v_d + 6][kk] = static_cast<uint16_t>(v4_16.w & 0xFFFFu);
                u.pv.v[v_d + 7][kk] = static_cast<uint16_t>(v4_16.w >> 16);
            }
            lds_sync();

#pragma nounroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const int k_off = k_sub * 16;
                {
                    const f16x16 bv0 = load_f16x16_lds_u2(&u.pv.v[wave * 32 + 0 + r16][k_off]);
#pragma unroll
                    for (int mt = 0; mt < 6; ++mt) {
                        const f16x16 ap = load_f16x16_lds(&u.pv.p[mt * 16 + r16][ks + k_off]);
#if defined(__AMDGCN__)
                        o_acc[mt][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv0, o_acc[mt][0]);
#endif
                    }
                }
                {
                    const f16x16 bv1 = load_f16x16_lds_u2(&u.pv.v[wave * 32 + 16 + r16][k_off]);
#pragma unroll
                    for (int mt = 0; mt < 6; ++mt) {
                        const f16x16 ap = load_f16x16_lds(&u.pv.p[mt * 16 + r16][ks + k_off]);
#if defined(__AMDGCN__)
                        o_acc[mt][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv1, o_acc[mt][1]);
#endif
                    }
                }
            }
        }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col_d = wave * 32 + nt * 16 + r16;
        if (col_d < hd) {
#pragma unroll
            for (int mt = 0; mt < 6; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = mt * 16 + 2 * e + lo_hi;
                    const int row_loc = m / 12;
                    const int h_loc = m - row_loc * 12;
                    const int r = r0 + row_loc;
                    const int hg_h = hg * 12 + h_loc;
                    if (r < B && hg_h < gqa) {
                        const float denom = s_denom[m];
                        const float ctx = (denom > 0.0f) ? (o_acc[mt][nt][e] / denom) : 0.0f;
                        const size_t out_off = (static_cast<size_t>(r) * num_q_heads + h_base + h_loc) * hd + col_d;
                        const float g_val = gate_m[out_off];
                        out_m[out_off] = ctx * (1.0f / (1.0f + expf(-g_val)));
                    }
                }
            }
        }
    }
}

// 7. 4-token GQA-12 Q-in-LDS FlashAttention-2 WMMA Prefill (`48 Q-rows = 4 tokens x 12 GQA heads`, 32,448 B LDS -> 2 blocks/CU).
// Grid: `(num_kv_heads * (gqa.div_ceil(12)), B.div_ceil(4), 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 2)
void fa2_wmma_qsa_gqa12_t4_qlds_f32(
    const float* __restrict__ q_m,          // [B, num_q_heads, hd]
    const void* __restrict__ gate_m,        // [B, num_q_heads, hd] (FP16 if io_flags & 1 else FP32)
    const float* __restrict__ k_cache,      // [max_seq, num_kv_heads, hd]
    const float* __restrict__ v_cache,      // [max_seq, num_kv_heads, hd]
    const int* __restrict__ sel_blocks,     // [B.div_ceil(16), top_k_blocks] or nullptr
    const int* __restrict__ sel_counts,     // [B.div_ceil(16)] or nullptr
    void* __restrict__ out_m,               // [B, num_q_heads, hd] (FP16 if io_flags & 2 else FP32)
    int B,
    int pos0,
    int num_q_heads,
    int num_kv_heads,
    int hd,                                 // must be <= 256 (QSA = 256)
    int compress_ratio,
    int top_k_blocks,
    const __half* __restrict__ q_f16_opt,
    const __half* __restrict__ k_f16_opt,
    const __half* __restrict__ v_f16_opt,
    int io_flags
) {
    __shared__ alignas(16) uint16_t s_q[48][256]; // 24,576 B (XOR-swizzled: ((sub & 7) ^ (row & 7)) | (sub & 8))
    __shared__ union {
        alignas(16) uint16_t k[32][64];           //  4,096 B
        alignas(16) float score[48][34];          //  6,528 B
        alignas(16) struct {
            uint16_t p[48][32];                   //  3,072 B
            uint16_t v[128][16];                  //  4,096 B
        } pv;                                     //  7,168 B
    } u;                                          //  7,168 B
    __shared__ float s_max[48];                   //    192 B
    __shared__ float s_denom[48];                 //    192 B
    __shared__ float s_corr[48];                  //    192 B
    __shared__ int s_pos[32];                     //    128 B -> Total = 32,448 B (<= 32,768 B -> 2 blocks/CU)

    const int gqa = num_q_heads / num_kv_heads;
    const int n_hg = (gqa + 11) / 12;
    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / n_hg;
    const int hg = bx - kvh * n_hg;
    const int r0 = static_cast<int>(blockIdx.y) * 4;
    if (r0 >= B || kvh >= num_kv_heads) return;

    const int h_base = kvh * gqa + hg * 12;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int lo_hi = lane >> 4;
    const float scale = rsqrtf(static_cast<float>(hd));

    if (tid < 48) {
        s_max[tid] = -1e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    const uint16_t* q16_base = reinterpret_cast<const uint16_t*>(q_f16_opt);
    const uint16_t* k16_base = reinterpret_cast<const uint16_t*>(k_f16_opt);
    const uint16_t* v16_base = reinterpret_cast<const uint16_t*>(v_f16_opt);

    // Preload Q into XOR-swizzled LDS once per block (48 rows x 256 cols = 12 passes of 4 rows x 32 uint4s).
    {
        const int d8 = (tid & 31) << 3;
        const int sub = d8 >> 4;
        const int rem_qd = hd - d8;
        for (int rp = 0; rp < 12; ++rp) {
            const int row = rp * 4 + wave;
            const int rr = row / 12;
            const int hh = row - rr * 12;
            const int qr = r0 + rr;
            uint4 q4 = make_uint4(0u, 0u, 0u, 0u);
            if (qr < B && (hg * 12 + hh) < gqa && rem_qd > 0) {
                const size_t q_off = (static_cast<size_t>(qr) * num_q_heads + h_base + hh) * hd + d8;
                q4 = q_f16_opt
                    ? fa2_pack_u16x8(q16_base + q_off, rem_qd)
                    : pack_f32x8_to_u4(q_m + q_off, rem_qd);
            }
            const int swiz_sub = ((sub & 7) ^ (row & 7)) | (sub & 8);
            *reinterpret_cast<uint4*>(&s_q[row][swiz_sub * 16 + (d8 & 8)]) = q4;
        }
    }
    lds_sync();

    uint32_t valid_mask = 0u;
#pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        const int row = mt * 16 + r16;
        const int rr = row / 12;
        const int hh = row - rr * 12;
        if (((r0 + rr) < B) && ((hg * 12 + hh) < gqa)) {
            valid_mask |= (1u << mt);
        }
    }

    const int c_s = tid & 7;
    const int r_s0 = tid >> 3;
    uint32_t sm_row_locs = 0u;
    const int q_pos_base = pos0 + r0;
#pragma unroll
    for (int sr = 0; sr < 3; ++sr) {
        const int row_s = sr * 16 + r_s0;
        const int row_loc = row_s / 12;
        const int h_loc = row_s - row_loc * 12;
        sm_row_locs |= (static_cast<uint32_t>(row_loc & 3) << (2 * sr));
        if (((r0 + row_loc) < B) && ((hg * 12 + h_loc) < gqa)) {
            valid_mask |= (1u << (3 + sr));
        }
    }

    const int w_n = wave & 1;   // 0..1 (K cols 0..15, 16..31)
    const int w_k = wave >> 1;  // 0..1 (d-half 0..127, 128..255)
    const int kr = tid >> 2;    // 0..31
    const int kc = (tid & 3) << 3;

    f32x8 o_acc[3][2][2] = {};

    const bool sparse_mode = (sel_blocks != nullptr);
    const int g = r0 >> 4;
    const int g_len = ((B - g * 16) < 16) ? (B - g * 16) : 16;
    const int max_q_pos_g = pos0 + g * 16 + g_len - 1;
    const int max_r_tile = ((B - r0) < 4) ? (B - r0 - 1) : 3;
    const int max_q_pos_tile = pos0 + r0 + max_r_tile;
    const int n_pool_complete = (max_q_pos_g + 1) / compress_ratio;
    const int sparse_blk_cnt = sparse_mode ? sel_counts[g] : 0;
    const int tail_start = n_pool_complete * compress_ratio;
    const int tail_len = (sparse_mode && max_q_pos_tile >= tail_start) ? (max_q_pos_tile - tail_start + 1) : 0;
    const int total_keys = sparse_mode ? (sparse_blk_cnt * compress_ratio + tail_len) : (max_q_pos_tile + 1);
    const int num_kv_tiles = (total_keys + 31) >> 5;
    const int* g_sel = sparse_mode ? (sel_blocks + static_cast<size_t>(g) * top_k_blocks) : nullptr;
    const int n_d_steps = (hd >= 128) ? 4 : ((hd + 31) >> 5);
    const bool use_hi_d = (hd > 128);

#pragma nounroll
    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        lds_sync();
        if (tid < 32) {
            const int k_idx = kv_tile * 32 + tid;
            int kp = -1;
            if (k_idx < total_keys) {
                if (!sparse_mode) {
                    kp = k_idx;
                } else if (k_idx < sparse_blk_cnt * compress_ratio) {
                    const int b_i = k_idx / compress_ratio;
                    const int r_i = k_idx - b_i * compress_ratio;
                    kp = g_sel[b_i] * compress_ratio + r_i;
                } else {
                    kp = tail_start + (k_idx - sparse_blk_cnt * compress_ratio);
                }
            }
            if (kp > max_q_pos_tile) kp = -1;
            s_pos[tid] = kp;
        }
        lds_sync();

        const int kp_load = s_pos[kr];
        auto load_k_pair = [&](int d_step, uint4& k0, uint4& k1) {
            k0 = make_uint4(0u, 0u, 0u, 0u);
            k1 = make_uint4(0u, 0u, 0u, 0u);
            if (kp_load >= 0) {
                const size_t k_row = (static_cast<size_t>(kp_load) * num_kv_heads + kvh) * hd;
                const int d0 = d_step * 32 + kc;
                const int rem0 = hd - d0;
                if (rem0 > 0) {
                    k0 = k_f16_opt ? fa2_pack_u16x8(k16_base + k_row + d0, rem0)
                                   : pack_f32x8_to_u4(k_cache + k_row + d0, rem0);
                }
                const int d1 = 128 + d_step * 32 + kc;
                const int rem1 = hd - d1;
                if (use_hi_d && rem1 > 0) {
                    k1 = k_f16_opt ? fa2_pack_u16x8(k16_base + k_row + d1, rem1)
                                   : pack_f32x8_to_u4(k_cache + k_row + d1, rem1);
                }
            }
        };

        f32x8 sc_acc[3] = {};
        uint4 cur_k0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 cur_k1 = make_uint4(0u, 0u, 0u, 0u);
        if (n_d_steps > 0) {
            load_k_pair(0, cur_k0, cur_k1);
        }

#pragma nounroll
        for (int d_step = 0; d_step < n_d_steps; ++d_step) {
            if (d_step > 0) lds_sync();
            *reinterpret_cast<uint4*>(&u.k[kr][kc]) = cur_k0;
            if (use_hi_d) {
                *reinterpret_cast<uint4*>(&u.k[kr][32 + kc]) = cur_k1;
            }
            lds_sync();

            if (d_step + 1 < n_d_steps) {
                load_k_pair(d_step + 1, cur_k0, cur_k1);
            }

            if (w_k == 0 || use_hi_d) {
#pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const f16x16 kf = load_f16x16_lds(&u.k[w_n * 16 + r16][w_k * 32 + sub2 * 16]);
                    const int sub = (w_k << 3) | (d_step << 1) | sub2;
#pragma unroll
                    for (int mt = 0; mt < 3; ++mt) {
                        const int row = mt * 16 + r16;
                        const int swiz_sub = ((sub & 7) ^ (row & 7)) | (sub & 8);
                        const f16x16 qf = (valid_mask & (1u << mt))
                            ? load_f16x16_lds(&s_q[row][swiz_sub * 16])
                            : f16x16{};
#if defined(__AMDGCN__)
                        sc_acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, sc_acc[mt]);
#endif
                    }
                }
            }
        }
        lds_sync();

        if (w_k == 0) {
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    u.score[mt * 16 + 2 * e + lo_hi][w_n * 16 + r16] = sc_acc[mt][e];
                }
            }
        }
        lds_sync();
        if (w_k == 1 && use_hi_d) {
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    u.score[mt * 16 + 2 * e + lo_hi][w_n * 16 + r16] += sc_acc[mt][e];
                }
            }
        }
        lds_sync();

        uint32_t p_pk[3][2];
#pragma unroll
        for (int sr = 0; sr < 3; ++sr) {
            const int row_s = sr * 16 + r_s0;
            const int q_pos_r = q_pos_base + static_cast<int>((sm_row_locs >> (2 * sr)) & 3u);
            const bool valid_row = (valid_mask & (1u << (3 + sr))) != 0u;
            float sc_v[4];
            uint32_t ok_mask = 0u;
            float tile_max = -1e30f;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const int col = c_s + ci * 8;
                const int kp = s_pos[col];
                const bool ok = valid_row && (kp >= 0) && (kp <= q_pos_r);
                if (ok) ok_mask |= (1u << ci);
                sc_v[ci] = ok ? (u.score[row_s][col] * scale) : -1e30f;
                tile_max = fmaxf(tile_max, sc_v[ci]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 4, 32));

            const float old_max = s_max[row_s];
            const float new_max = fmaxf(old_max, tile_max);
            const float corr = (tile_max > -1e20f || old_max > -1e20f) ? expf(old_max - new_max) : 1.0f;

            float p_sum = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                const float pv0 = ((ok_mask & (1u << (2 * ci + 0))) && new_max > -1e20f) ? expf(sc_v[2 * ci + 0] - new_max) : 0.0f;
                const float pv1 = ((ok_mask & (1u << (2 * ci + 1))) && new_max > -1e20f) ? expf(sc_v[2 * ci + 1] - new_max) : 0.0f;
                p_pk[sr][ci] = fa2_f32_to_f16_bits(pv0) | (static_cast<uint32_t>(fa2_f32_to_f16_bits(pv1)) << 16);
                p_sum += pv0 + pv1;
            }
            p_sum += __shfl_xor(p_sum, 1, 32);
            p_sum += __shfl_xor(p_sum, 2, 32);
            p_sum += __shfl_xor(p_sum, 4, 32);

            if (c_s == 0) {
                s_corr[row_s] = corr;
                s_max[row_s] = new_max;
                s_denom[row_s] = s_denom[row_s] * corr + p_sum;
            }
        }
        lds_sync();

#pragma unroll
        for (int sr = 0; sr < 3; ++sr) {
            const int row_s = sr * 16 + r_s0;
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                u.pv.p[row_s][c_s + (2 * ci + 0) * 8] = static_cast<uint16_t>(p_pk[sr][ci] & 0xFFFFu);
                u.pv.p[row_s][c_s + (2 * ci + 1) * 8] = static_cast<uint16_t>(p_pk[sr][ci] >> 16);
            }
        }
        lds_sync();

#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c_f = s_corr[mt * 16 + 2 * e + lo_hi];
#pragma unroll
                for (int dh = 0; dh < 2; ++dh) {
                    o_acc[mt][dh][0][e] *= c_f;
                    o_acc[mt][dh][1][e] *= c_f;
                }
            }
        }

        const int kv_r0 = tid >> 4;        // 0..7
        const int vd_loc = (tid & 15) << 3; // 0, 8, ..., 120
#pragma nounroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int ks = k_sub * 16;
            auto pv_half = [&](int dh) {
                const int d_base = dh * 128;
                const int kp0 = s_pos[ks + kv_r0];
                const int kp1 = s_pos[ks + kv_r0 + 8];
                uint4 v4_0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 v4_1 = make_uint4(0u, 0u, 0u, 0u);
                const int rem_vd = hd - (d_base + vd_loc);
                if (rem_vd > 0) {
                    if (kp0 >= 0) {
                        const size_t vo0 = (static_cast<size_t>(kp0) * num_kv_heads + kvh) * hd + d_base + vd_loc;
                        v4_0 = v_f16_opt ? fa2_pack_u16x8(v16_base + vo0, rem_vd)
                                         : pack_f32x8_to_u4(v_cache + vo0, rem_vd);
                    }
                    if (kp1 >= 0) {
                        const size_t vo1 = (static_cast<size_t>(kp1) * num_kv_heads + kvh) * hd + d_base + vd_loc;
                        v4_1 = v_f16_opt ? fa2_pack_u16x8(v16_base + vo1, rem_vd)
                                         : pack_f32x8_to_u4(v_cache + vo1, rem_vd);
                    }
                }
                auto store_v8 = [&](int kk, const uint4& v4) {
                    u.pv.v[vd_loc + 0][kk] = static_cast<uint16_t>(v4.x & 0xFFFFu);
                    u.pv.v[vd_loc + 1][kk] = static_cast<uint16_t>(v4.x >> 16);
                    u.pv.v[vd_loc + 2][kk] = static_cast<uint16_t>(v4.y & 0xFFFFu);
                    u.pv.v[vd_loc + 3][kk] = static_cast<uint16_t>(v4.y >> 16);
                    u.pv.v[vd_loc + 4][kk] = static_cast<uint16_t>(v4.z & 0xFFFFu);
                    u.pv.v[vd_loc + 5][kk] = static_cast<uint16_t>(v4.z >> 16);
                    u.pv.v[vd_loc + 6][kk] = static_cast<uint16_t>(v4.w & 0xFFFFu);
                    u.pv.v[vd_loc + 7][kk] = static_cast<uint16_t>(v4.w >> 16);
                };
                store_v8(kv_r0, v4_0);
                store_v8(kv_r0 + 8, v4_1);
                lds_sync();

                {
                    const f16x16 bv0 = load_f16x16_lds(&u.pv.v[wave * 32 + 0 + r16][0]);
#pragma unroll
                    for (int mt = 0; mt < 3; ++mt) {
                        const f16x16 ap = load_f16x16_lds(&u.pv.p[mt * 16 + r16][ks]);
#if defined(__AMDGCN__)
                        o_acc[mt][dh][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv0, o_acc[mt][dh][0]);
#endif
                    }
                }
                {
                    const f16x16 bv1 = load_f16x16_lds(&u.pv.v[wave * 32 + 16 + r16][0]);
#pragma unroll
                    for (int mt = 0; mt < 3; ++mt) {
                        const f16x16 ap = load_f16x16_lds(&u.pv.p[mt * 16 + r16][ks]);
#if defined(__AMDGCN__)
                        o_acc[mt][dh][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv1, o_acc[mt][dh][1]);
#endif
                    }
                }
                lds_sync();
            };
            pv_half(0);
            if (use_hi_d) pv_half(1);
        }
    }

    const bool gate_is_f16 = (io_flags & 1) != 0;
    const bool out_is_f16 = (io_flags & 2) != 0;
    const uint16_t* gate_u16 = reinterpret_cast<const uint16_t*>(gate_m);
    const float* gate_f32 = reinterpret_cast<const float*>(gate_m);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);
    float* out_f32 = reinterpret_cast<float*>(out_m);

    auto emit_half = [&](int dh) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col_d = dh * 128 + wave * 32 + nt * 16 + r16;
            if (col_d < hd) {
#pragma unroll
                for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int m = mt * 16 + 2 * e + lo_hi;
                        const int row_loc = m / 12;
                        const int h_loc = m - row_loc * 12;
                        const int r = r0 + row_loc;
                        const int hg_h = hg * 12 + h_loc;
                        if (r < B && hg_h < gqa) {
                            const float denom = s_denom[m];
                            const float ctx = (denom > 0.0f) ? (o_acc[mt][dh][nt][e] / denom) : 0.0f;
                            const size_t out_off = (static_cast<size_t>(r) * num_q_heads + h_base + h_loc) * hd + col_d;
                            const float g_val = gate_is_f16 ? f16_bits_to_f32(gate_u16[out_off]) : gate_f32[out_off];
                            const float val = ctx * (1.0f / (1.0f + expf(-g_val)));
                            if (out_is_f16) {
                                const __half vh = __float2half_rn(val);
                                out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&vh);
                            } else {
                                out_f32[out_off] = val;
                            }
                        }
                    }
                }
            }
        }
    };
    emit_half(0);
    if (use_hi_d) emit_half(1);
}

// 8. 16-token GQA-12 FlashAttention-2 WMMA Prefill (`192 Q-rows = 16 tokens x 12 GQA heads`, 53,248 B LDS -> 1 block/CU, 16 waves/CU).
// Matches `sel_blocks` 16-token group granularity for 2x K/V reuse over `t8`.
// Grid: `(num_kv_heads * (gqa.div_ceil(12)), B.div_ceil(16), 1)`, Block: `(512, 1, 1)`.
extern "C" __global__ __launch_bounds__(512, 1)
void fa2_wmma_qsa_gqa12_t16_f32(
    const float* __restrict__ q_m,          // [B, num_q_heads, hd]
    const void* __restrict__ gate_m,        // [B, num_q_heads, hd] (FP16 if io_flags & 1 else FP32)
    const float* __restrict__ k_cache,      // [max_seq, num_kv_heads, hd]
    const float* __restrict__ v_cache,      // [max_seq, num_kv_heads, hd]
    const int* __restrict__ sel_blocks,     // [B.div_ceil(16), top_k_blocks] or nullptr
    const int* __restrict__ sel_counts,     // [B.div_ceil(16)] or nullptr
    void* __restrict__ out_m,               // [B, num_q_heads, hd] (FP16 if io_flags & 2 else FP32)
    int B,
    int pos0,
    int num_q_heads,
    int num_kv_heads,
    int hd,                                 // must be <= 256 (QSA = 256)
    int compress_ratio,
    int top_k_blocks,
    const __half* __restrict__ q_f16_opt,
    const __half* __restrict__ k_f16_opt,
    const __half* __restrict__ v_f16_opt,
    int io_flags
) {
    __shared__ union {
        alignas(16) uint16_t k[64][264];        // 33,792 B (single-pass full hd=256!)
        alignas(16) float score[192][66];       // 50,688 B
        alignas(16) struct {
            uint16_t p[192][68];                // 26,112 B (8B-aligned, 0-conflict load_f16x16_lds_u2!)
            uint16_t v_raw[32][264];            // 16,896 B (16B-aligned, 0-conflict uint4 store!)
            uint16_t v[256][36];                // 18,432 B (8B-aligned, 0-conflict load_f16x16_lds_u2!)
        } pv;                                   // 61,440 B
    } u;                                        // 61,440 B
    __shared__ float s_max[192];                //    768 B
    __shared__ float s_denom[192];              //    768 B
    __shared__ float s_corr[192];               //    768 B
    __shared__ int s_pos[64];                   //    256 B -> Total = 64,000 B (<= 65,536 B)

    const int gqa = num_q_heads / num_kv_heads;
    const int n_hg = (gqa + 11) / 12;
    const int bx = static_cast<int>(blockIdx.y);
    const int kvh = bx / n_hg;
    const int hg = bx - kvh * n_hg;
    const int r0 = static_cast<int>(blockIdx.x) * 16;
    if (r0 >= B || kvh >= num_kv_heads) return;

    const int h_base = kvh * gqa + hg * 12;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int lo_hi = lane >> 4;
    const float scale = rsqrtf(static_cast<float>(hd));

    if (tid < 192) {
        s_max[tid] = -1e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    const int w_m = wave >> 2;  // 0..3 (48 Q-rows each = 3 M-tiles -> 192 Q-rows total)
    const int w_n = wave & 3;   // 0..3 (16 K-cols in Q@K^T; 64 D-cols in P@V)
    const int k_row0 = tid >> 5;       // 0..15
    const int k_col = (tid & 31) << 3; // 0, 8, ..., 248
    const int rem_kd = hd - k_col;

    f32x8 o_acc[3][4] = {};

    const bool sparse_mode = (sel_blocks != nullptr);
    const int g = r0 >> 4;
    const int g_len = ((B - g * 16) < 16) ? (B - g * 16) : 16;
    const int max_q_pos_g = pos0 + g * 16 + g_len - 1;
    const int max_r_tile = ((B - r0) < 16) ? (B - r0 - 1) : 15;
    const int max_q_pos_tile = pos0 + r0 + max_r_tile;
    const int n_pool_complete = (max_q_pos_g + 1) / compress_ratio;
    const int sparse_blk_cnt = sparse_mode ? sel_counts[g] : 0;
    const int tail_start = n_pool_complete * compress_ratio;
    const int tail_len = (sparse_mode && max_q_pos_tile >= tail_start) ? (max_q_pos_tile - tail_start + 1) : 0;
    const int total_keys = sparse_mode ? (sparse_blk_cnt * compress_ratio + tail_len) : (max_q_pos_tile + 1);
    const int num_kv_tiles = (total_keys + 63) >> 6;
    const int* g_sel = sparse_mode ? (sel_blocks + static_cast<size_t>(g) * top_k_blocks) : nullptr;
    const uint16_t* q16_base = reinterpret_cast<const uint16_t*>(q_f16_opt);
    const uint16_t* k16_base = reinterpret_cast<const uint16_t*>(k_f16_opt);
    const uint16_t* v16_base = reinterpret_cast<const uint16_t*>(v_f16_opt);

    const int c_s = tid & 7;
    const int r_s0 = tid >> 3; // 0..63
    const int v_r = tid >> 5;  // 0..15
    const int v_d = (tid & 31) << 3; // 0, 8, ..., 248

    uint32_t q_row_off[3] = {0u, 0u, 0u};
    uint32_t q_valid_mask = 0u;
#pragma unroll
    for (int mt = 0; mt < 3; ++mt) {
        const int row_q = (w_m * 3 + mt) * 16 + r16;
        const int rr = row_q / 12;
        const int hh = row_q - rr * 12;
        const int qr = r0 + rr;
        if ((qr < B) && ((hg * 12 + hh) < gqa)) {
            q_valid_mask |= (1u << mt);
            q_row_off[mt] = static_cast<uint32_t>((static_cast<size_t>(qr) * num_q_heads + h_base + hh) * hd);
        }
    }

    const bool cr_pow2 = (compress_ratio > 0) && ((compress_ratio & (compress_ratio - 1)) == 0);
    const int cr_shift = cr_pow2 ? (__ffs(compress_ratio) - 1) : 0;
    const int cr_mask = compress_ratio - 1;
    const bool fast_k16 = (k_f16_opt != nullptr) && ((hd & 7) == 0);
    const bool fast_v16 = (v_f16_opt != nullptr) && ((hd & 7) == 0);

    auto k_pos_for_idx = [&](int k_idx) -> int {
        int kp = -1;
        if (k_idx < total_keys) {
            if (!sparse_mode) {
                kp = k_idx;
            } else if (k_idx < sparse_blk_cnt * compress_ratio) {
                const int b_i = cr_pow2 ? (k_idx >> cr_shift) : (k_idx / compress_ratio);
                const int r_i = cr_pow2 ? (k_idx & cr_mask) : (k_idx - b_i * compress_ratio);
                kp = g_sel[b_i] * compress_ratio + r_i;
            } else {
                kp = tail_start + (k_idx - sparse_blk_cnt * compress_ratio);
            }
        }
        if (kp > max_q_pos_tile) kp = -1;
        return kp;
    };

    if (num_kv_tiles > 0 && tid < 64) {
        s_pos[tid] = k_pos_for_idx(tid);
    }
    lds_sync();

#pragma nounroll
    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        if (kv_tile > 0) lds_sync();

        if (fast_k16) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int row_k = p * 16 + k_row0;
                const int kp = s_pos[row_k];
                uint4 k4 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && k_col < hd) {
                    const size_t k_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + k_col;
                    k4 = *reinterpret_cast<const uint4*>(k16_base + k_off);
                }
                *reinterpret_cast<uint4*>(&u.k[row_k][k_col]) = k4;
            }
        } else {
#pragma nounroll
            for (int p = 0; p < 4; ++p) {
                const int row_k = p * 16 + k_row0;
                const int kp = s_pos[row_k];
                uint4 k4 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && rem_kd > 0) {
                    const size_t k_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + k_col;
                    k4 = k_f16_opt
                        ? fa2_pack_u16x8(k16_base + k_off, rem_kd)
                        : pack_f32x8_to_u4(k_cache + k_off, rem_kd);
                }
                *reinterpret_cast<uint4*>(&u.k[row_k][k_col]) = k4;
            }
        }
        lds_sync();

        f32x8 sc_acc[3] = {};

#pragma nounroll
        for (int sub = 0; sub < 16; ++sub) {
            const int d_off = sub * 16;
            const int rem_d = hd - d_off;
            if (d_off < hd) {
                const f16x16 kf = load_f16x16_lds(&u.k[w_n * 16 + r16][d_off]);
                if (q_f16_opt && (hd & 15) == 0) {
                    const f16x16 qf0 = (q_valid_mask & 1u) ? load_f16x16_lds(q16_base + q_row_off[0] + d_off) : f16x16{};
                    const f16x16 qf1 = (q_valid_mask & 2u) ? load_f16x16_lds(q16_base + q_row_off[1] + d_off) : f16x16{};
                    const f16x16 qf2 = (q_valid_mask & 4u) ? load_f16x16_lds(q16_base + q_row_off[2] + d_off) : f16x16{};
#if defined(__AMDGCN__)
                    sc_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf0, kf, sc_acc[0]);
                    sc_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf1, kf, sc_acc[1]);
                    sc_acc[2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf2, kf, sc_acc[2]);
#endif
                } else {
#pragma unroll
                    for (int mt = 0; mt < 3; ++mt) {
                        const size_t q_off = static_cast<size_t>(q_row_off[mt]) + d_off;
                        const f16x16 qf = (q_valid_mask & (1u << mt))
                            ? (q_f16_opt
                                ? fa2_load_f16x16_global(q16_base + q_off, rem_d)
                                : fa2_load_f16x16_f32(q_m + q_off, rem_d))
                            : f16x16{};
#if defined(__AMDGCN__)
                        sc_acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf, sc_acc[mt]);
#endif
                    }
                }
            }
        }
        lds_sync();

#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u.score[(w_m * 3 + mt) * 16 + 2 * e + lo_hi][w_n * 16 + r16] = sc_acc[mt][e];
            }
        }
        lds_sync();

        uint32_t p_pk[3][4];
#pragma unroll
        for (int sr = 0; sr < 3; ++sr) {
            const int row_s = sr * 64 + r_s0;
            const int row_loc = row_s / 12;
            const int h_loc = row_s - row_loc * 12;
            const int q_pos_r = pos0 + r0 + row_loc;
            const bool valid_row = ((r0 + row_loc) < B) && ((hg * 12 + h_loc) < gqa);
            float sc_v[8];
            uint32_t ok_mask = 0u;
            float tile_max = -1e30f;
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int col = c_s + ci * 8;
                const int kp = s_pos[col];
                const bool ok = valid_row && (kp >= 0) && (kp <= q_pos_r);
                if (ok) ok_mask |= (1u << ci);
                sc_v[ci] = ok ? (u.score[row_s][col] * scale) : -1e30f;
                tile_max = fmaxf(tile_max, sc_v[ci]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 4, 32));

            const float old_max = s_max[row_s];
            const float new_max = fmaxf(old_max, tile_max);
            const float corr = (tile_max > -1e20f || old_max > -1e20f) ? __expf(old_max - new_max) : 1.0f;

            float p_sum = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float pv0 = ((ok_mask & (1u << (2 * ci + 0))) && new_max > -1e20f) ? __expf(sc_v[2 * ci + 0] - new_max) : 0.0f;
                const float pv1 = ((ok_mask & (1u << (2 * ci + 1))) && new_max > -1e20f) ? __expf(sc_v[2 * ci + 1] - new_max) : 0.0f;
                p_pk[sr][ci] = fa2_f32_to_f16_bits(pv0) | (static_cast<uint32_t>(fa2_f32_to_f16_bits(pv1)) << 16);
                p_sum += pv0 + pv1;
            }
            p_sum += __shfl_xor(p_sum, 1, 32);
            p_sum += __shfl_xor(p_sum, 2, 32);
            p_sum += __shfl_xor(p_sum, 4, 32);

            if (c_s == 0) {
                s_corr[row_s] = corr;
                s_max[row_s] = new_max;
                s_denom[row_s] = s_denom[row_s] * corr + p_sum;
            }
        }
        lds_sync();

        auto load_v_half = [&](int ks_off, uint4 (&v_out)[2]) {
            if (fast_v16) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int kk = p * 16 + v_r;
                    const int kp = s_pos[ks_off + kk];
                    uint4 v4_16 = make_uint4(0u, 0u, 0u, 0u);
                    if (kp >= 0 && v_d < hd) {
                        const size_t v_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + v_d;
                        v4_16 = *reinterpret_cast<const uint4*>(v16_base + v_off);
                    }
                    v_out[p] = v4_16;
                }
            } else {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int kk = p * 16 + v_r;
                    const int kp = s_pos[ks_off + kk];
                    uint4 v4_16 = make_uint4(0u, 0u, 0u, 0u);
                    if (kp >= 0 && v_d < hd) {
                        const size_t v_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + v_d;
                        v4_16 = v_f16_opt
                            ? fa2_pack_u16x8(v16_base + v_off, hd - v_d)
                            : pack_f32x8_to_u4(v_cache + v_off, hd - v_d);
                    }
                    v_out[p] = v4_16;
                }
            }
        };
        uint4 v_cur[2];
        load_v_half(0, v_cur);

#pragma unroll
        for (int sr = 0; sr < 3; ++sr) {
            const int row_s = sr * 64 + r_s0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                u.pv.p[row_s][c_s + (2 * ci + 0) * 8] = static_cast<uint16_t>(p_pk[sr][ci] & 0xFFFFu);
                u.pv.p[row_s][c_s + (2 * ci + 1) * 8] = static_cast<uint16_t>(p_pk[sr][ci] >> 16);
            }
        }

#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float c_f = s_corr[w_m * 48 + mt * 16 + 2 * e + lo_hi];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    o_acc[mt][nt][e] *= c_f;
                }
            }
        }

        // Half 0 (ks = 0): store prefetched V, transpose, prefetch ks = 32 during P@V WMMAs.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            *reinterpret_cast<uint4*>(&u.pv.v_raw[p * 16 + v_r][v_d]) = v_cur[p];
        }
        lds_sync();

#pragma nounroll
        for (int it = 0; it < 8; ++it) {
            const int t = it * 512 + tid;
            const int kp_pair = (t >> 5) & 15;
            const int d_col = ((t >> 9) << 5) | (t & 31);
            const uint32_t lo = u.pv.v_raw[2 * kp_pair + 0][d_col];
            const uint32_t hi = u.pv.v_raw[2 * kp_pair + 1][d_col];
            *reinterpret_cast<uint32_t*>(&u.pv.v[d_col][2 * kp_pair]) = lo | (hi << 16);
        }
        lds_sync();

        uint4 v_nxt[2];
        load_v_half(32, v_nxt);

#pragma nounroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_off = k_sub * 16;
            const f16x16 ap0 = load_f16x16_lds_u2(&u.pv.p[w_m * 48 +  0 + r16][0 + k_off]);
            const f16x16 ap1 = load_f16x16_lds_u2(&u.pv.p[w_m * 48 + 16 + r16][0 + k_off]);
            const f16x16 ap2 = load_f16x16_lds_u2(&u.pv.p[w_m * 48 + 32 + r16][0 + k_off]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const f16x16 bv = load_f16x16_lds_u2(&u.pv.v[w_n * 64 + nt * 16 + r16][k_off]);
#if defined(__AMDGCN__)
                o_acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap0, bv, o_acc[0][nt]);
                o_acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap1, bv, o_acc[1][nt]);
                o_acc[2][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap2, bv, o_acc[2][nt]);
#endif
            }
        }

        // Half 1 (ks = 32): store prefetched V (disjoint from u.pv.p / u.pv.v), transpose, P@V WMMAs.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            *reinterpret_cast<uint4*>(&u.pv.v_raw[p * 16 + v_r][v_d]) = v_nxt[p];
        }
        lds_sync();
        if (kv_tile + 1 < num_kv_tiles && tid < 64) {
            s_pos[tid] = k_pos_for_idx((kv_tile + 1) * 64 + tid);
        }

#pragma nounroll
        for (int it = 0; it < 8; ++it) {
            const int t = it * 512 + tid;
            const int kp_pair = (t >> 5) & 15;
            const int d_col = ((t >> 9) << 5) | (t & 31);
            const uint32_t lo = u.pv.v_raw[2 * kp_pair + 0][d_col];
            const uint32_t hi = u.pv.v_raw[2 * kp_pair + 1][d_col];
            *reinterpret_cast<uint32_t*>(&u.pv.v[d_col][2 * kp_pair]) = lo | (hi << 16);
        }
        lds_sync();

#pragma nounroll
        for (int k_sub = 0; k_sub < 2; ++k_sub) {
            const int k_off = k_sub * 16;
            const f16x16 ap0 = load_f16x16_lds_u2(&u.pv.p[w_m * 48 +  0 + r16][32 + k_off]);
            const f16x16 ap1 = load_f16x16_lds_u2(&u.pv.p[w_m * 48 + 16 + r16][32 + k_off]);
            const f16x16 ap2 = load_f16x16_lds_u2(&u.pv.p[w_m * 48 + 32 + r16][32 + k_off]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const f16x16 bv = load_f16x16_lds_u2(&u.pv.v[w_n * 64 + nt * 16 + r16][k_off]);
#if defined(__AMDGCN__)
                o_acc[0][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap0, bv, o_acc[0][nt]);
                o_acc[1][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap1, bv, o_acc[1][nt]);
                o_acc[2][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap2, bv, o_acc[2][nt]);
#endif
            }
        }
    }

    const bool gate_is_f16 = (io_flags & 1) != 0;
    const bool out_is_f16 = (io_flags & 2) != 0;
    const uint16_t* gate_u16 = reinterpret_cast<const uint16_t*>(gate_m);
    const float* gate_f32 = reinterpret_cast<const float*>(gate_m);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);
    float* out_f32 = reinterpret_cast<float*>(out_m);

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col_d = w_n * 64 + nt * 16 + r16;
        if (col_d < hd) {
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int m = w_m * 48 + mt * 16 + 2 * e + lo_hi;
                    const int row_loc = m / 12;
                    const int h_loc = m - row_loc * 12;
                    const int r = r0 + row_loc;
                    const int hg_h = hg * 12 + h_loc;
                    if (r < B && hg_h < gqa) {
                        const float denom = s_denom[m];
                        const float ctx = (denom > 0.0f) ? (o_acc[mt][nt][e] / denom) : 0.0f;
                        const size_t out_off = (static_cast<size_t>(r) * num_q_heads + h_base + h_loc) * hd + col_d;
                        const float g_val = gate_is_f16 ? f16_bits_to_f32(gate_u16[out_off]) : gate_f32[out_off];
                        const float val = ctx * (1.0f / (1.0f + __expf(-g_val)));
                        if (out_is_f16) {
                            const __half vh = __float2half_rn(val);
                            out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&vh);
                        } else {
                            out_f32[out_off] = val;
                        }
                    }
                }
            }
        }
    }
}

// 9. 8-token Q-in-Registers GQA-12 FlashAttention-2 WMMA Prefill (`96 Q-rows = 8 tokens x 12 GQA heads`, 52,096 B LDS).
// Each wave holds one D-half (128 cols) of 16 Q-rows in VGPRs across all KV tiles -> ZERO repeated global Q loads.
// Grid: `(num_kv_heads * (gqa.div_ceil(12)), B.div_ceil(8), 1)`, Block: `(384, 1, 1)`.
extern "C" __global__ __launch_bounds__(384, 1)
void fa2_wmma_qsa_gqa12_t8_qreg_f32(
    const float* __restrict__ q_m,          // [B, num_q_heads, hd]
    const void* __restrict__ gate_m,        // [B, num_q_heads, hd] (FP16 if io_flags & 1 else FP32)
    const float* __restrict__ k_cache,      // [max_seq, num_kv_heads, hd]
    const float* __restrict__ v_cache,      // [max_seq, num_kv_heads, hd]
    const int* __restrict__ sel_blocks,     // [B.div_ceil(16), top_k_blocks] or nullptr
    const int* __restrict__ sel_counts,     // [B.div_ceil(16)] or nullptr
    void* __restrict__ out_m,               // [B, num_q_heads, hd] (FP16 if io_flags & 2 else FP32)
    int B,
    int pos0,
    int num_q_heads,
    int num_kv_heads,
    int hd,                                 // must be <= 256 (QSA = 256)
    int compress_ratio,
    int top_k_blocks,
    const __half* __restrict__ q_f16_opt,
    const __half* __restrict__ k_f16_opt,
    const __half* __restrict__ v_f16_opt,
    int io_flags
) {
    __shared__ union {
        alignas(16) uint16_t k[64][264];         // 33,792 B
        alignas(16) float score_pair[2][96][66]; // 50,688 B
        alignas(16) struct {
            uint16_t p[96][72];                  // 13,824 B (16B-aligned)
            uint16_t v_raw[32][264];             // 16,896 B (16B-aligned, 0-conflict uint4 store)
            uint16_t v[256][36];                 // 18,432 B (8B-aligned, 0-conflict load_f16x16_lds_u2)
        } pv;                                    // 49,152 B <= 50,688 B
    } u;                                         // 50,688 B
    __shared__ float s_max[96];                  //    384 B
    __shared__ float s_denom[96];                //    384 B
    __shared__ float s_corr[96];                 //    384 B
    __shared__ int s_pos[64];                    //    256 B -> Total = 52,096 B (<= 65,536 B)

    const int gqa = num_q_heads / num_kv_heads;
    const int n_hg = (gqa + 11) / 12;
    const int bx = static_cast<int>(blockIdx.y);
    const int kvh = bx / n_hg;
    const int hg = bx - kvh * n_hg;
    const int r0 = static_cast<int>(blockIdx.x) * 8;
    if (r0 >= B || kvh >= num_kv_heads) return;

    const int h_base = kvh * gqa + hg * 12;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..11
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int lo_hi = lane >> 4;
    const float scale = rsqrtf(static_cast<float>(hd));

    if (tid < 96) {
        s_max[tid] = -1e30f;
        s_denom[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }

    const int w_m = wave >> 1;   // 0..5 (6 M-tiles = 96 Q-rows)
    const int w_n = wave & 1;    // 0..1 (D-half 0..127 vs 128..255)
    const uint16_t* q16_base = reinterpret_cast<const uint16_t*>(q_f16_opt);
    const uint16_t* k16_base = reinterpret_cast<const uint16_t*>(k_f16_opt);
    const uint16_t* v16_base = reinterpret_cast<const uint16_t*>(v_f16_opt);

    // Preload Q ONCE into VGPRs (`f16x16 q_reg[8]` = 64 VGPRs per thread).
    f16x16 q_reg[8] = {};
    {
        const int row_q = w_m * 16 + r16;
        const int rr = row_q / 12;
        const int hh = row_q - rr * 12;
        const int qr = r0 + rr;
        const bool q_valid = (qr < B) && ((hg * 12 + hh) < gqa);
        const size_t q_row_off = q_valid
            ? (static_cast<size_t>(qr) * num_q_heads + h_base + hh) * hd
            : 0ull;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int d_off = w_n * 128 + sub * 16;
            const int rem_qd = hd - d_off;
            if (q_valid && rem_qd > 0) {
                if (q_f16_opt && (hd & 15) == 0) {
                    q_reg[sub] = load_f16x16_lds(q16_base + q_row_off + d_off);
                } else {
                    q_reg[sub] = q_f16_opt
                        ? fa2_load_f16x16_global(q16_base + q_row_off + d_off, rem_qd)
                        : fa2_load_f16x16_f32(q_m + q_row_off + d_off, rem_qd);
                }
            }
        }
    }

    f32x8 o_acc[8] = {};

    const bool sparse_mode = (sel_blocks != nullptr);
    const int g = r0 >> 4;
    const int g_len = ((B - g * 16) < 16) ? (B - g * 16) : 16;
    const int max_q_pos_g = pos0 + g * 16 + g_len - 1;
    const int max_r_tile = ((B - r0) < 8) ? (B - r0 - 1) : 7;
    const int max_q_pos_tile = pos0 + r0 + max_r_tile;
    const int n_pool_complete = (max_q_pos_g + 1) / compress_ratio;
    const int sparse_blk_cnt = sparse_mode ? sel_counts[g] : 0;
    const int tail_start = n_pool_complete * compress_ratio;
    const int tail_len = (sparse_mode && max_q_pos_tile >= tail_start) ? (max_q_pos_tile - tail_start + 1) : 0;
    const int total_keys = sparse_mode ? (sparse_blk_cnt * compress_ratio + tail_len) : (max_q_pos_tile + 1);
    const int num_kv_tiles = (total_keys + 63) >> 6;
    const int* g_sel = sparse_mode ? (sel_blocks + static_cast<size_t>(g) * top_k_blocks) : nullptr;

    const int k_row0 = tid >> 5;       // 0..11
    const int k_col = (tid & 31) << 3; // 0, 8, ..., 248
    const int rem_kd = hd - k_col;
    const int c_s = tid & 7;
    const int r_s0 = tid >> 3;         // 0..47
    const int v_r0 = tid >> 5;         // 0..11
    const int v_d = (tid & 31) << 3;   // 0, 8, ..., 248

    auto k_pos_for_idx = [&](int k_idx) -> int {
        int kp = -1;
        if (k_idx < total_keys) {
            if (!sparse_mode) {
                kp = k_idx;
            } else if (k_idx < sparse_blk_cnt * compress_ratio) {
                const int b_i = k_idx / compress_ratio;
                const int r_i = k_idx - b_i * compress_ratio;
                kp = g_sel[b_i] * compress_ratio + r_i;
            } else {
                kp = tail_start + (k_idx - sparse_blk_cnt * compress_ratio);
            }
        }
        if (kp > max_q_pos_tile) kp = -1;
        return kp;
    };

#pragma nounroll
    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        if (kv_tile > 0) lds_sync();
        if (tid < 64) {
            s_pos[tid] = k_pos_for_idx(kv_tile * 64 + tid);
        }

#pragma unroll
        for (int p = 0; p < 6; ++p) {
            const int row_k = p * 12 + k_row0;
            if (row_k < 64) {
                const int kp = k_pos_for_idx(kv_tile * 64 + row_k);
                uint4 k4 = make_uint4(0u, 0u, 0u, 0u);
                if (kp >= 0 && rem_kd > 0) {
                    const size_t k_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + k_col;
                    k4 = k_f16_opt
                        ? fa2_pack_u16x8(k16_base + k_off, rem_kd)
                        : pack_f32x8_to_u4(k_cache + k_off, rem_kd);
                }
                *reinterpret_cast<uint4*>(&u.k[row_k][k_col]) = k4;
            }
        }
        lds_sync();

        f32x8 sc_acc[4] = {};
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int d_col = w_n * 128 + sub * 16;
            if (d_col < hd) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const f16x16 kf = load_f16x16_lds(&u.k[nt * 16 + r16][d_col]);
#if defined(__AMDGCN__)
                    sc_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[sub], kf, sc_acc[nt]);
#endif
                }
            }
        }
        lds_sync();

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u.score_pair[w_n][w_m * 16 + 2 * e + lo_hi][nt * 16 + r16] = sc_acc[nt][e];
            }
        }
        lds_sync();

        uint32_t p_pk[2][4];
#pragma unroll
        for (int sr = 0; sr < 2; ++sr) {
            const int row_s = sr * 48 + r_s0;
            const int row_loc = row_s / 12;
            const int h_loc = row_s - row_loc * 12;
            const int q_pos_r = pos0 + r0 + row_loc;
            const bool valid_row = ((r0 + row_loc) < B) && ((hg * 12 + h_loc) < gqa);
            float sc_v[8];
            uint32_t ok_mask = 0u;
            float tile_max = -1e30f;
#pragma unroll
            for (int ci = 0; ci < 8; ++ci) {
                const int col = c_s + ci * 8;
                const int kp = s_pos[col];
                const bool ok = valid_row && (kp >= 0) && (kp <= q_pos_r);
                if (ok) ok_mask |= (1u << ci);
                const float raw = ok ? (u.score_pair[0][row_s][col] + u.score_pair[1][row_s][col]) : 0.0f;
                sc_v[ci] = ok ? (raw * scale) : -1e30f;
                tile_max = fmaxf(tile_max, sc_v[ci]);
            }
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 1, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 2, 32));
            tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 4, 32));

            const float old_max = s_max[row_s];
            const float new_max = fmaxf(old_max, tile_max);
            const float corr = (tile_max > -1e20f || old_max > -1e20f) ? __expf(old_max - new_max) : 1.0f;

            float p_sum = 0.0f;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float pv0 = ((ok_mask & (1u << (2 * ci + 0))) && new_max > -1e20f) ? __expf(sc_v[2 * ci + 0] - new_max) : 0.0f;
                const float pv1 = ((ok_mask & (1u << (2 * ci + 1))) && new_max > -1e20f) ? __expf(sc_v[2 * ci + 1] - new_max) : 0.0f;
                p_pk[sr][ci] = fa2_f32_to_f16_bits(pv0) | (static_cast<uint32_t>(fa2_f32_to_f16_bits(pv1)) << 16);
                p_sum += pv0 + pv1;
            }
            p_sum += __shfl_xor(p_sum, 1, 32);
            p_sum += __shfl_xor(p_sum, 2, 32);
            p_sum += __shfl_xor(p_sum, 4, 32);

            if (c_s == 0) {
                s_corr[row_s] = corr;
                s_max[row_s] = new_max;
                s_denom[row_s] = s_denom[row_s] * corr + p_sum;
            }
        }
        lds_sync();

#pragma unroll
        for (int sr = 0; sr < 2; ++sr) {
            const int row_s = sr * 48 + r_s0;
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                u.pv.p[row_s][c_s + (2 * ci + 0) * 8] = static_cast<uint16_t>(p_pk[sr][ci] & 0xFFFFu);
                u.pv.p[row_s][c_s + (2 * ci + 1) * 8] = static_cast<uint16_t>(p_pk[sr][ci] >> 16);
            }
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float c_f = s_corr[w_m * 16 + 2 * e + lo_hi];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][e] *= c_f;
            }
        }

#pragma nounroll
        for (int ks = 0; ks < 64; ks += 32) {
            if (ks > 0) lds_sync();
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int kk = p * 12 + v_r0;
                if (kk < 32) {
                    const int kp = s_pos[ks + kk];
                    uint4 v4_16 = make_uint4(0u, 0u, 0u, 0u);
                    if (kp >= 0 && v_d < hd) {
                        const size_t v_off = (static_cast<size_t>(kp) * num_kv_heads + kvh) * hd + v_d;
                        v4_16 = v_f16_opt
                            ? fa2_pack_u16x8(v16_base + v_off, hd - v_d)
                            : pack_f32x8_to_u4(v_cache + v_off, hd - v_d);
                    }
                    *reinterpret_cast<uint4*>(&u.pv.v_raw[kk][v_d]) = v4_16;
                }
            }
            lds_sync();

#pragma nounroll
            for (int it = 0; it < 11; ++it) {
                const int t = it * 384 + tid;
                if (t < 4096) {
                    const int kp_pair = (t >> 5) & 15;
                    const int d_col = ((t >> 9) << 5) | (t & 31);
                    const uint32_t lo = u.pv.v_raw[2 * kp_pair + 0][d_col];
                    const uint32_t hi = u.pv.v_raw[2 * kp_pair + 1][d_col];
                    *reinterpret_cast<uint32_t*>(&u.pv.v[d_col][2 * kp_pair]) = lo | (hi << 16);
                }
            }
            lds_sync();

#pragma nounroll
            for (int k_sub = 0; k_sub < 2; ++k_sub) {
                const int k_off = k_sub * 16;
                const f16x16 ap = load_f16x16_lds(&u.pv.p[w_m * 16 + r16][ks + k_off]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const f16x16 bv = load_f16x16_lds_u2(&u.pv.v[w_n * 128 + nt * 16 + r16][k_off]);
#if defined(__AMDGCN__)
                    o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv, o_acc[nt]);
#endif
                }
            }
        }
    }

    const bool gate_is_f16 = (io_flags & 1) != 0;
    const bool out_is_f16 = (io_flags & 2) != 0;
    const uint16_t* gate_u16 = reinterpret_cast<const uint16_t*>(gate_m);
    const float* gate_f32 = reinterpret_cast<const float*>(gate_m);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);
    float* out_f32 = reinterpret_cast<float*>(out_m);

#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col_d = w_n * 128 + nt * 16 + r16;
        if (col_d < hd) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = w_m * 16 + 2 * e + lo_hi;
                const int row_loc = m / 12;
                const int h_loc = m - row_loc * 12;
                const int r = r0 + row_loc;
                const int hg_h = hg * 12 + h_loc;
                if (r < B && hg_h < gqa) {
                    const float denom = s_denom[m];
                    const float ctx = (denom > 0.0f) ? (o_acc[nt][e] / denom) : 0.0f;
                    const size_t out_off = (static_cast<size_t>(r) * num_q_heads + h_base + h_loc) * hd + col_d;
                    const float g_val = gate_is_f16 ? f16_bits_to_f32(gate_u16[out_off]) : gate_f32[out_off];
                    const float val = ctx * (1.0f / (1.0f + __expf(-g_val)));
                    if (out_is_f16) {
                        const __half vh = __float2half_rn(val);
                        out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&vh);
                    } else {
                        out_f32[out_off] = val;
                    }
                }
            }
        }
    }
}
