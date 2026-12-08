#include "common_wave32.hiph"

// Chunked WY Gated DeltaNet Prefill Kernels for gfx1151 (Wave32, C=64, 0 B scratch).


// Causal 4-tap depthwise conv1d + SiLU across `B` tokens starting at `pos0` (128 tokens/Y-block).
// `in_is_f16`: bit 0 = `raw_qkv` is FP16, bit 1 = `qkv_conv` & `v_t_out_opt` outputs are FP16.
// Safe when `conv_hist_in != conv_hist_out` (or when `B <= 128`).
// Grid: `(C.div_ceil(256), B.div_ceil(128), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_conv_silu_chunk_f32(
    const void* __restrict__ raw_qkv,
    void* __restrict__ qkv_conv,
    const float* __restrict__ conv_hist_in,
    float* __restrict__ conv_hist_out,
    const uint16_t* __restrict__ conv_w_bf16,
    int C,
    int pos0,
    int B,
    int in_is_f16,
    void* __restrict__ v_t_out_opt,
    int qk_dim,
    int v_heads,
    float* __restrict__ ckpt_hist_out_opt,
    int ckpt_len
) {
    const int c4 = (static_cast<int>(blockIdx.x) * 256 + threadIdx.x) * 4;
    const int t0 = static_cast<int>(blockIdx.y) * 128;
    const int t_end = ((t0 + 128) < B) ? (t0 + 128) : B;
    if (c4 + 3 >= C || t0 >= B) return;

    const bool raw_is_f16 = (in_is_f16 & 1) != 0;
    const bool out_is_f16 = (in_is_f16 & 2) != 0;
    auto load_raw4 = [&](size_t off) -> float4 {
        if (raw_is_f16) {
            const uint2 hu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(raw_qkv) + off);
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&hu.x));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&hu.y));
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(raw_qkv) + off);
    };
    auto read_tap4 = [&](int ti) -> float4 {
        if (ti >= 0) {
            return load_raw4(static_cast<size_t>(ti) * C + c4);
        }
        return *reinterpret_cast<const float4*>(
            conv_hist_in + static_cast<size_t>((pos0 + 3 + ti) % 3) * C + c4
        );
    };
    float4 h0 = read_tap4(t0 - 3);
    float4 h1 = read_tap4(t0 - 2);
    float4 h2 = read_tap4(t0 - 1);

    float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint16_t* cw = conv_w_bf16 + static_cast<size_t>(c4 + k) * 4;
        w0[k] = bf16_to_f32(cw[0]);
        w1[k] = bf16_to_f32(cw[1]);
        w2[k] = bf16_to_f32(cw[2]);
        w3[k] = bf16_to_f32(cw[3]);
    }

    float* qkv_f32 = reinterpret_cast<float*>(qkv_conv);
    uint16_t* qkv_u16 = reinterpret_cast<uint16_t*>(qkv_conv);
    float* vt_f32 = reinterpret_cast<float*>(v_t_out_opt);
    uint16_t* vt_u16 = reinterpret_cast<uint16_t*>(v_t_out_opt);

    float4 h3 = (t0 < t_end)
        ? load_raw4(static_cast<size_t>(t0) * C + c4)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int t = t0; t < t_end; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c4;
        const float4 next_h3 = (t + 1 < t_end)
            ? load_raw4(static_cast<size_t>(t + 1) * C + c4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float sx = __builtin_fmaf(w3[0], h3.x, __builtin_fmaf(w2[0], h2.x, __builtin_fmaf(w1[0], h1.x, w0[0] * h0.x)));
        const float sy = __builtin_fmaf(w3[1], h3.y, __builtin_fmaf(w2[1], h2.y, __builtin_fmaf(w1[1], h1.y, w0[1] * h0.y)));
        const float sz = __builtin_fmaf(w3[2], h3.z, __builtin_fmaf(w2[2], h2.z, __builtin_fmaf(w1[2], h1.z, w0[2] * h0.z)));
        const float sw = __builtin_fmaf(w3[3], h3.w, __builtin_fmaf(w2[3], h2.w, __builtin_fmaf(w1[3], h1.w, w0[3] * h0.w)));
        const float4 y_out = make_float4(
            sx / (1.0f + __expf(-sx)),
            sy / (1.0f + __expf(-sy)),
            sz / (1.0f + __expf(-sz)),
            sw / (1.0f + __expf(-sw))
        );
        auto write4 = [&](float* fdst, uint16_t* hdst, size_t dst_off) {
            if (out_is_f16) {
                const __half2 h01 = __halves2half2(__float2half_rn(y_out.x), __float2half_rn(y_out.y));
                const __half2 h23 = __halves2half2(__float2half_rn(y_out.z), __float2half_rn(y_out.w));
                *reinterpret_cast<uint2*>(hdst + dst_off) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23)
                );
            } else {
                *reinterpret_cast<float4*>(fdst + dst_off) = y_out;
            }
        };
        if (v_t_out_opt && c4 >= 2 * qk_dim) {
            const int v_off_c = c4 - 2 * qk_dim;
            const int vh_i = v_off_c >> 7;
            if (vh_i < v_heads) {
                const int hd_i = v_off_c & 127;
                write4(vt_f32, vt_u16, (static_cast<size_t>(vh_i) * B + t) * 128 + hd_i);
            } else {
                write4(qkv_f32, qkv_u16, off);
            }
        } else {
            write4(qkv_f32, qkv_u16, off);
        }
        h0 = h1;
        h1 = h2;
        h2 = h3;
        h3 = next_h3;
    }

    if (conv_hist_out && t_end == B) {
        const int pend = pos0 + B;
        *reinterpret_cast<float4*>(conv_hist_out + static_cast<size_t>(pend % 3) * C + c4) = h0;
        *reinterpret_cast<float4*>(conv_hist_out + static_cast<size_t>((pend + 1) % 3) * C + c4) = h1;
        *reinterpret_cast<float4*>(conv_hist_out + static_cast<size_t>((pend + 2) % 3) * C + c4) = h2;
    }
    if (ckpt_hist_out_opt && ckpt_len > 0 && t_end == ckpt_len) {
        const int pend = pos0 + ckpt_len;
        *reinterpret_cast<float4*>(ckpt_hist_out_opt + static_cast<size_t>(pend % 3) * C + c4) = h0;
        *reinterpret_cast<float4*>(ckpt_hist_out_opt + static_cast<size_t>((pend + 1) % 3) * C + c4) = h1;
        *reinterpret_cast<float4*>(ckpt_hist_out_opt + static_cast<size_t>((pend + 2) % 3) * C + c4) = h2;
    }
}

// Per-(chunk=64, head) WY prep: L2-norms Q/K, 21-bit WMMA Q@K^T & K@K^T, parallel block-recursive (I+A)^{-1},
// accumulates log-decay in FP64 to avoid cancellation, and writes pure FP32 W, U, K_scaled, Q_scaled, M_attn, G_last.
// Grid: `(B.div_ceil(64), v_heads, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_wy_prep_chunk_f32(
    const float* __restrict__ qkv_conv,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ W_out,
    float* __restrict__ U_out,
    float* __restrict__ K_scaled_out,
    float* __restrict__ Q_scaled_out,
    float* __restrict__ M_attn_out,
    float* __restrict__ G_last_out,
    int B,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    __shared__ union {
        struct {
            uint16_t a[64][136];
            uint16_t b[64][136];
        } wm;
        float fp[64][132];
    } u;
    __shared__ float s_mat[64][65];
    __shared__ double s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_bexpG[64];

    const int chunk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = gridDim.x;
    if (h >= v_heads) return;

    const int t0 = chunk * 64;
    const int len = ((B - t0) < 64) ? (B - t0) : 64;
    if (len <= 0) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const int ab_stride = 2 * v_heads;
    const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
    const float dt_b = bf16_to_f32(dt_bias_bf16[h]);

    const size_t chunk_head = static_cast<size_t>(h) * num_chunks + chunk;
    float* w_dst = W_out + chunk_head * (64 * 128);
    float* u_dst = U_out + chunk_head * (64 * 128);
    float* ks_dst = K_scaled_out + chunk_head * (64 * 128);
    float* qs_dst = Q_scaled_out + chunk_head * (64 * 128);
    float* ma_dst = M_attn_out + chunk_head * (64 * 64);

    if (tid < len) {
        const int t = t0 + tid;
        float a_val = 0.0f, b_val = 0.0f;
        const float* ab_t = ab_part + static_cast<size_t>(t) * ab_split_k * ab_stride;
        for (int sp = 0; sp < ab_split_k; ++sp) {
            a_val += ab_t[static_cast<size_t>(sp) * ab_stride + h];
            b_val += ab_t[static_cast<size_t>(sp) * ab_stride + v_heads + h];
        }
        const float ax = a_val + dt_b;
        const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
        s_G[tid] = static_cast<double>(-a_exp * sp_val);
        s_beta[tid] = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    if (tid == 0) {
        double g_cum = 0.0;
        for (int i = 0; i < len; ++i) {
            g_cum += s_G[i];
            s_G[i] = g_cum;
            s_bexpG[i] = s_beta[i] * expf(static_cast<float>(g_cum));
        }
        G_last_out[chunk_head] = expf(static_cast<float>(s_G[len - 1]));
    }
    __syncthreads();

    const double G_last = s_G[len - 1];
    uint16_t* q_hi_tmp = reinterpret_cast<uint16_t*>(ma_dst);
    uint16_t* q_lo_tmp = reinterpret_cast<uint16_t*>(u_dst);
    uint16_t* k_lo_tmp = q_lo_tmp + (64 * 128);

    auto pack21_4 = [](float4 v, uint16_t (&hi)[4], uint16_t (&lo)[4]) {
        const float arr[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half hh = __float2half_rn(arr[i]);
            const __half hl = __float2half_rn((arr[i] - __half2float(hh)) * 2048.0f);
            hi[i] = *reinterpret_cast<const uint16_t*>(&hh);
            lo[i] = *reinterpret_cast<const uint16_t*>(&hl);
        }
    };

    // Pass 1 (8 waves in parallel, 0 barriers): L2-norm Q/K, write qs/ks/k_norm->w_dst, pack Q/K 21-bit.
    for (int i = wave; i < 64; i += 8) {
        const int c4 = lane * 4;
        if (i < len) {
            const float* qkv = qkv_conv + static_cast<size_t>(t0 + i) * qkv_stride;
            const float4 qv = *reinterpret_cast<const float4*>(qkv + static_cast<size_t>(kh) * 128 + c4);
            const float4 kv = *reinterpret_cast<const float4*>(qkv + qk_dim + static_cast<size_t>(kh) * 128 + c4);

            const float q_sq = wave_sum_f32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float k_sq = wave_sum_f32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float iq = rsqrtf(q_sq + eps);
            const float ik = rsqrtf(k_sq + eps);
            const float4 qn = make_float4(qv.x * iq, qv.y * iq, qv.z * iq, qv.w * iq);
            const float4 kn = make_float4(kv.x * ik, kv.y * ik, kv.z * ik, kv.w * ik);

            const double gi = s_G[i];
            const float qsc = expf(static_cast<float>(gi));
            const float ksc = expf(static_cast<float>(G_last - gi));
            *reinterpret_cast<float4*>(qs_dst + static_cast<size_t>(i) * 128 + c4) =
                make_float4(qsc * qn.x, qsc * qn.y, qsc * qn.z, qsc * qn.w);
            *reinterpret_cast<float4*>(ks_dst + static_cast<size_t>(i) * 128 + c4) =
                make_float4(ksc * kn.x, ksc * kn.y, ksc * kn.z, ksc * kn.w);
            *reinterpret_cast<float4*>(w_dst + static_cast<size_t>(i) * 128 + c4) = kn;

            uint16_t qh[4], ql[4], kh16[4], kl[4];
            pack21_4(qn, qh, ql);
            pack21_4(kn, kh16, kl);
            const uint2 qh_u2 = *reinterpret_cast<const uint2*>(qh);
            *reinterpret_cast<uint2*>(&u.wm.a[i][c4]) = qh_u2;
            *reinterpret_cast<uint2*>(&u.wm.b[i][c4]) = *reinterpret_cast<const uint2*>(kh16);
            *reinterpret_cast<uint2*>(q_hi_tmp + static_cast<size_t>(i) * 128 + c4) = qh_u2;
            *reinterpret_cast<uint2*>(q_lo_tmp + static_cast<size_t>(i) * 128 + c4) = *reinterpret_cast<const uint2*>(ql);
            *reinterpret_cast<uint2*>(k_lo_tmp + static_cast<size_t>(i) * 128 + c4) = *reinterpret_cast<const uint2*>(kl);
        } else {
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(qs_dst + static_cast<size_t>(i) * 128 + c4) = z4;
            *reinterpret_cast<float4*>(ks_dst + static_cast<size_t>(i) * 128 + c4) = z4;
            *reinterpret_cast<float4*>(w_dst + static_cast<size_t>(i) * 128 + c4) = z4;
            *reinterpret_cast<uint2*>(&u.wm.a[i][c4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&u.wm.b[i][c4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(q_hi_tmp + static_cast<size_t>(i) * 128 + c4) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(q_lo_tmp + static_cast<size_t>(i) * 128 + c4) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(k_lo_tmp + static_cast<size_t>(i) * 128 + c4) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // 21-bit WMMA Q@K^T & K@K^T across all 8 waves (`w_m` owns 16 rows, `w_n` owns 32 cols = 2 x 16).
    const int w_m = wave >> 1; // 0..3
    const int w_n = wave & 1;  // 0..1
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

    f32x8 qk_hi[2] = {}, qk_lo[2] = {};
    f32x8 kk_hi[2] = {}, kk_lo[2] = {};

    // Step A1: Q_hi @ K_hi^T and K_hi @ K_hi^T (both already in u.wm.a / u.wm.b).
    for (int kt = 0; kt < 8; ++kt) {
        const int ks = kt * 16;
        const f16x16 qf = load_f16x16_lds(&u.wm.a[w_m * 16 + r16][ks]);
        const f16x16 krf = load_f16x16_lds(&u.wm.b[w_m * 16 + r16][ks]);
        const f16x16 kcf0 = load_f16x16_lds(&u.wm.b[w_n * 32 + r16][ks]);
        const f16x16 kcf1 = load_f16x16_lds(&u.wm.b[w_n * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
        qk_hi[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kcf0, qk_hi[0]);
        qk_hi[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kcf1, qk_hi[1]);
        kk_hi[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(krf, kcf0, kk_hi[0]);
        kk_hi[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(krf, kcf1, kk_hi[1]);
#endif
    }

    auto load_64x128_u16 = [&](const uint16_t* src, uint16_t (*dst)[136]) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&dst[r][c8]) =
                *reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * 128 + c8);
        }
        __syncthreads();
    };

    // Step A2: K_lo @ K_hi^T (load K_lo -> u.wm.a, b = K_hi stays).
    load_64x128_u16(k_lo_tmp, u.wm.a);
    for (int kt = 0; kt < 8; ++kt) {
        const int ks = kt * 16;
        const f16x16 af = load_f16x16_lds(&u.wm.a[w_m * 16 + r16][ks]);
        const f16x16 bf0 = load_f16x16_lds(&u.wm.b[w_n * 32 + r16][ks]);
        const f16x16 bf1 = load_f16x16_lds(&u.wm.b[w_n * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
        kk_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, kk_lo[0]);
        kk_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, kk_lo[1]);
#endif
    }

    // Step A3: Q_lo @ K_hi^T (load Q_lo -> u.wm.a, b = K_hi stays).
    load_64x128_u16(q_lo_tmp, u.wm.a);
    for (int kt = 0; kt < 8; ++kt) {
        const int ks = kt * 16;
        const f16x16 af = load_f16x16_lds(&u.wm.a[w_m * 16 + r16][ks]);
        const f16x16 bf0 = load_f16x16_lds(&u.wm.b[w_n * 32 + r16][ks]);
        const f16x16 bf1 = load_f16x16_lds(&u.wm.b[w_n * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
        qk_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, qk_lo[0]);
        qk_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, qk_lo[1]);
#endif
    }

    // Step A4: K_hi @ K_lo^T (repack K_norm->w_dst hi -> u.wm.a, load K_lo -> u.wm.b).
    __syncthreads();
    for (int i = wave; i < 64; i += 8) {
        const int c4 = lane * 4;
        uint16_t kh16[4] = {};
        if (i < len) {
            const float4 kn = *reinterpret_cast<const float4*>(w_dst + static_cast<size_t>(i) * 128 + c4);
            const float arr[4] = {kn.x, kn.y, kn.z, kn.w};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const __half hh = __float2half_rn(arr[t]);
                kh16[t] = *reinterpret_cast<const uint16_t*>(&hh);
            }
        }
        *reinterpret_cast<uint2*>(&u.wm.a[i][c4]) = *reinterpret_cast<const uint2*>(kh16);
    }
    load_64x128_u16(k_lo_tmp, u.wm.b);
    for (int kt = 0; kt < 8; ++kt) {
        const int ks = kt * 16;
        const f16x16 af = load_f16x16_lds(&u.wm.a[w_m * 16 + r16][ks]);
        const f16x16 bf0 = load_f16x16_lds(&u.wm.b[w_n * 32 + r16][ks]);
        const f16x16 bf1 = load_f16x16_lds(&u.wm.b[w_n * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
        kk_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, kk_lo[0]);
        kk_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, kk_lo[1]);
#endif
    }

    // Step A5: Q_hi @ K_lo^T (load Q_hi saved in ma_dst -> u.wm.a, b = K_lo stays).
    load_64x128_u16(q_hi_tmp, u.wm.a);
    for (int kt = 0; kt < 8; ++kt) {
        const int ks = kt * 16;
        const f16x16 af = load_f16x16_lds(&u.wm.a[w_m * 16 + r16][ks]);
        const f16x16 bf0 = load_f16x16_lds(&u.wm.b[w_n * 32 + r16][ks]);
        const f16x16 bf1 = load_f16x16_lds(&u.wm.b[w_n * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
        qk_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, qk_lo[0]);
        qk_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, qk_lo[1]);
#endif
    }

    // Write causal scaled M_attn (global) and strict-lower A (s_mat).
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = w_n * 32 + nt * 16 + n_in16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = w_m * 16 + 2 * e + half_lane;
            float m_val = 0.0f;
            float a_val = 0.0f;
            if (row < len && col <= row) {
                const float dec = expf(static_cast<float>(s_G[row] - s_G[col]));
                const float qk = qk_hi[nt][e] + (1.0f / 2048.0f) * qk_lo[nt][e];
                m_val = dec * qk;
                if (col < row) {
                    const float kk = kk_hi[nt][e] + (1.0f / 2048.0f) * kk_lo[nt][e];
                    a_val = s_beta[row] * dec * kk;
                }
            }
            ma_dst[static_cast<size_t>(row) * 64 + col] = m_val;
            s_mat[row][col] = a_val;
        }
    }
    __syncthreads();

    // Pass 2: Parallel block-recursive inversion T = (I + A)^{-1}.
    // 2a. Invert 4 diagonal 16x16 blocks simultaneously (`tid < 64`: blk = tid >> 4, c_loc = tid & 15).
    {
        const int blk = tid >> 4;
        const int c_loc = tid & 15;
        const int rc = blk * 16;
        for (int i = 1; i < 16; ++i) {
            float t_val = 0.0f;
            if (tid < 64 && c_loc < i && rc + i < len) {
                float sum = -s_mat[rc + i][rc + c_loc];
                for (int m = c_loc + 1; m < i; ++m) {
                    sum = __builtin_fmaf(-s_mat[rc + i][rc + m], s_mat[rc + m][rc + c_loc], sum);
                }
                t_val = sum;
            }
            __syncthreads();
            if (tid < 64 && c_loc < i && rc + i < len) {
                s_mat[rc + i][rc + c_loc] = t_val;
            }
            __syncthreads();
        }
    }
    // 2b. Merge [16..31, 0..15] & [48..63, 32..47] in parallel (2 * 256 = 512 elements).
    {
        float p_val[2] = {};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            if (gr < len && gc < len) {
                float acc = s_mat[gr][gc]; // T_00[c][c] = 1
                for (int k = c + 1; k < 16; ++k) {
                    acc = __builtin_fmaf(s_mat[gr][m_blk * 32 + k], s_mat[m_blk * 32 + k][gc], acc);
                }
                p_val[p] = acc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            if (gr < len && gc < len) s_mat[gr][gc] = p_val[p];
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            float l_val = 0.0f;
            if (gr < len && gc < len) {
                float acc = -s_mat[gr][gc]; // T_11[r][r] = 1
                for (int k = 0; k < r; ++k) {
                    acc = __builtin_fmaf(-s_mat[gr][m_blk * 32 + 16 + k], s_mat[m_blk * 32 + 16 + k][gc], acc);
                }
                l_val = acc;
            }
            p_val[p] = l_val;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            if (gr < len && gc < len) s_mat[gr][gc] = p_val[p];
        }
        __syncthreads();
    }
    // 2c. Merge [32..63, 0..31] (32 * 32 = 1024 elements -> 4 elements/thread).
    if (len > 32) {
        float p_val[4] = {};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gr = 32 + r;
            if (gr < len && c < 32) {
                float acc = s_mat[gr][c];
                for (int k = c + 1; k < 32; ++k) {
                    acc = __builtin_fmaf(s_mat[gr][k], s_mat[k][c], acc);
                }
                p_val[p] = acc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int gr = 32 + (idx >> 5);
            const int c = idx & 31;
            if (gr < len) s_mat[gr][c] = p_val[p];
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gr = 32 + r;
            float l_val = 0.0f;
            if (gr < len) {
                float acc = -s_mat[gr][c];
                for (int k = 0; k < r; ++k) {
                    acc = __builtin_fmaf(-s_mat[gr][32 + k], s_mat[32 + k][c], acc);
                }
                l_val = acc;
            }
            p_val[p] = l_val;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int gr = 32 + (idx >> 5);
            const int c = idx & 31;
            if (gr < len) s_mat[gr][c] = p_val[p];
        }
        __syncthreads();
    }

    // Pass 3: W = T @ diag(bexpG) @ K_norm and U = T @ diag(beta) @ V using 256 threads (2 rows/col at once).
    const int d_col = tid & 127;
    const int half = tid >> 7; // 0: even/low 32 rows, 1: upper 32 rows

    for (int j = half; j < len; j += 2) {
        u.fp[j][d_col] = s_bexpG[j] * w_dst[static_cast<size_t>(j) * 128 + d_col];
    }
    __syncthreads();

    for (int i0 = half * 4; i0 < len; i0 += 8) {
        const int r1 = i0 + 1, r2 = i0 + 2, r3 = i0 + 3;
        float a0 = u.fp[i0][d_col];
        float a1 = (r1 < len) ? u.fp[r1][d_col] : 0.0f;
        float a2 = (r2 < len) ? u.fp[r2][d_col] : 0.0f;
        float a3 = (r3 < len) ? u.fp[r3][d_col] : 0.0f;
        const int j_end = (r3 < len) ? r3 : (len - 1);
#pragma unroll 4
        for (int j = 0; j < j_end; ++j) {
            const float wj = u.fp[j][d_col];
            if (j < i0) a0 = __builtin_fmaf(s_mat[i0][j], wj, a0);
            if (j < r1 && r1 < len) a1 = __builtin_fmaf(s_mat[r1][j], wj, a1);
            if (j < r2 && r2 < len) a2 = __builtin_fmaf(s_mat[r2][j], wj, a2);
            if (j < r3 && r3 < len) a3 = __builtin_fmaf(s_mat[r3][j], wj, a3);
        }
        w_dst[static_cast<size_t>(i0) * 128 + d_col] = a0;
        if (r1 < len) w_dst[static_cast<size_t>(r1) * 128 + d_col] = a1;
        if (r2 < len) w_dst[static_cast<size_t>(r2) * 128 + d_col] = a2;
        if (r3 < len) w_dst[static_cast<size_t>(r3) * 128 + d_col] = a3;
    }
    __syncthreads();

    for (int j = half; j < len; j += 2) {
        const float* v_raw = qkv_conv + static_cast<size_t>(t0 + j) * qkv_stride + 2 * qk_dim + static_cast<size_t>(h) * 128;
        u.fp[j][d_col] = s_beta[j] * v_raw[d_col];
    }
    __syncthreads();

    for (int i0 = half * 4; i0 < len; i0 += 8) {
        const int r1 = i0 + 1, r2 = i0 + 2, r3 = i0 + 3;
        float a0 = u.fp[i0][d_col];
        float a1 = (r1 < len) ? u.fp[r1][d_col] : 0.0f;
        float a2 = (r2 < len) ? u.fp[r2][d_col] : 0.0f;
        float a3 = (r3 < len) ? u.fp[r3][d_col] : 0.0f;
        const int j_end = (r3 < len) ? r3 : (len - 1);
#pragma unroll 4
        for (int j = 0; j < j_end; ++j) {
            const float vj = u.fp[j][d_col];
            if (j < i0) a0 = __builtin_fmaf(s_mat[i0][j], vj, a0);
            if (j < r1 && r1 < len) a1 = __builtin_fmaf(s_mat[r1][j], vj, a1);
            if (j < r2 && r2 < len) a2 = __builtin_fmaf(s_mat[r2][j], vj, a2);
            if (j < r3 && r3 < len) a3 = __builtin_fmaf(s_mat[r3][j], vj, a3);
        }
        u_dst[static_cast<size_t>(i0) * 128 + d_col] = a0;
        if (r1 < len) u_dst[static_cast<size_t>(r1) * 128 + d_col] = a1;
        if (r2 < len) u_dst[static_cast<size_t>(r2) * 128 + d_col] = a2;
        if (r3 < len) u_dst[static_cast<size_t>(r3) * 128 + d_col] = a3;
    }
}

template <int StateFmt>
__device__ __forceinline__ void gdn_wy_recur_chunk_core(
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ K_scaled_in,
    const float* __restrict__ Q_scaled_in,
    const float* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    void* __restrict__ state_buf,
    float* __restrict__ out_m,
    int v_heads,
    int B
) {
    // Scaled 21-bit WMMA WY chunk recurrence (`4` blocks/head x `32` V-cols = `128` blocks, `0 B` scratch).
    __shared__ union {
        struct {
            uint16_t s_s_hi[32][136];
            uint16_t s_s_lo[32][136];
        } state;
        float s_upd[8][16][34];
    } u_ws;
    __shared__ float s_d[64][36];
    __shared__ union {
        struct {
            uint16_t s_a_hi[64][40];
            uint16_t s_a_lo[64][40];
        } k32;
        struct {
            uint16_t s_m_hi[64][40];
            uint16_t s_m_lo[64][40];
            uint16_t s_d_hi[32][40];
            uint16_t s_d_lo[32][40];
        } md;
        struct {
            uint16_t s_k_hi[128][40];
            uint16_t s_k_lo[128][40];
            uint16_t s_d_hi[32][40];
            uint16_t s_d_lo[32][40];
        } step3;
    } u_t;
    __shared__ float s_a_sc[64];
    __shared__ float s_col_sc[32];
    __shared__ float s_col_sc2[32];
    __shared__ float s_mx_tmp[8][32];

    const int v_blk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_base = v_blk * 32;
    const int v_col = v_base + lane;
    if (h >= v_heads || v_base >= 128) return;

    const int num_chunks = (B + 63) / 64;
    const int w_m = wave >> 1; // 0..3 (16 rows/tile -> 64 rows)
    const int w_n = wave & 1;  // 0..1 (16 cols/tile -> 32 V-cols)
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

    auto pack21 = [](float x, uint16_t& hi_b, uint16_t& lo_b) {
        const __half hh = __float2half_rn(x);
        const __half hl = __float2half_rn((x - __half2float(hh)) * 2048.0f);
        hi_b = *reinterpret_cast<const uint16_t*>(&hh);
        lo_b = *reinterpret_cast<const uint16_t*>(&hl);
    };

    float s_reg[16];
    if constexpr (StateFmt == 2) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_buf) + (static_cast<size_t>(h) * 16 + wave * 2) * 128 + v_col;
        unpack_bf16x8(oct_in[0], &s_reg[0]);
        unpack_bf16x8(oct_in[128], &s_reg[8]);
    } else {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const size_t idx = (static_cast<size_t>(h) * 128 + wave * 16 + k) * 128 + v_col;
            if constexpr (StateFmt == 1) {
                s_reg[k] = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(state_buf)[idx]);
            } else {
                s_reg[k] = reinterpret_cast<const float*>(state_buf)[idx];
            }
        }
    }

#pragma nounroll
    for (int ch = 0; ch < num_chunks; ++ch) {
        const int t0 = ch * 64;
        const int ch_len = ((B - t0) < 64) ? (B - t0) : 64;
        const size_t chunk_head = static_cast<size_t>(h) * num_chunks + ch;
        const size_t base_64x128 = chunk_head * (64 * 128);
        const size_t base_64x64 = chunk_head * (64 * 64);

        // Compute per-column state scale and pack transposed 21-bit S[32_V, 128_K].
        float mx_s = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) mx_s = fmaxf(mx_s, fabsf(s_reg[k]));
        s_mx_tmp[wave][lane] = mx_s;
        __syncthreads();
        if (wave == 0) {
            float cmx = 0.0f;
            for (int w = 0; w < 8; ++w) cmx = fmaxf(cmx, s_mx_tmp[w][lane]);
            s_col_sc[lane] = fmaxf(cmx * (1.0f / 16384.0f), 1e-30f);
        }
        __syncthreads();
        {
            const float inv_sc = 1.0f / s_col_sc[lane];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint16_t hi_b, lo_b;
                pack21(s_reg[k] * inv_sc, hi_b, lo_b);
                u_ws.state.s_s_hi[lane][wave * 16 + k] = hi_b;
                u_ws.state.s_s_lo[lane][wave * 16 + k] = lo_b;
            }
        }

        // Compute per-row W scale (`s_a_sc[64]`).
        for (int r = wave; r < 64; r += 8) {
            float rm = 0.0f;
            if (r < ch_len) {
                const float4 wv = *reinterpret_cast<const float4*>(W_in + base_64x128 + static_cast<size_t>(r) * 128 + lane * 4);
                rm = fmaxf(fmaxf(fabsf(wv.x), fabsf(wv.y)), fmaxf(fabsf(wv.z), fabsf(wv.w)));
            }
            for (int off = 16; off > 0; off >>= 1) rm = fmaxf(rm, __shfl_xor(rm, off, 32));
            if (lane == 0) s_a_sc[r] = fmaxf(rm * (1.0f / 16384.0f), 1e-30f);
        }
        __syncthreads();

        // Step 1: D = U - W @ S (WMMA 64x32 over K=128 in k0=0..96 step 32).
        {
            f32x8 acc_hi = {}, acc_lo = {};
#pragma nounroll
            for (int k0 = 0; k0 < 128; k0 += 32) {
                __syncthreads();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 256;
                    const int r = idx >> 3;
                    const int k4 = (idx & 7) << 2;
                    uint16_t hi[4] = {}, lo[4] = {};
                    if (r < ch_len) {
                        const float inv_w = 1.0f / s_a_sc[r];
                        const float4 wv = *reinterpret_cast<const float4*>(W_in + base_64x128 + static_cast<size_t>(r) * 128 + k0 + k4);
                        pack21(wv.x * inv_w, hi[0], lo[0]);
                        pack21(wv.y * inv_w, hi[1], lo[1]);
                        pack21(wv.z * inv_w, hi[2], lo[2]);
                        pack21(wv.w * inv_w, hi[3], lo[3]);
                    }
                    *reinterpret_cast<uint2*>(&u_t.k32.s_a_hi[r][k4]) = *reinterpret_cast<const uint2*>(hi);
                    *reinterpret_cast<uint2*>(&u_t.k32.s_a_lo[r][k4]) = *reinterpret_cast<const uint2*>(lo);
                }
                __syncthreads();

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kh * 16;
                    const f16x16 bf_hi = load_f16x16_lds(&u_ws.state.s_s_hi[w_n * 16 + r16][k0 + ks]);
                    const f16x16 bf_lo = load_f16x16_lds(&u_ws.state.s_s_lo[w_n * 16 + r16][k0 + ks]);
                    const f16x16 af_hi = load_f16x16_lds(&u_t.k32.s_a_hi[w_m * 16 + r16][ks]);
                    const f16x16 af_lo = load_f16x16_lds(&u_t.k32.s_a_lo[w_m * 16 + r16][ks]);
#if defined(__AMDGCN__)
                    acc_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf_hi, acc_hi);
                    acc_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf_lo, acc_lo);
                    acc_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_lo, bf_hi, acc_lo);
#endif
                }
            }
            const int col = w_n * 16 + n_in16;
            const float csc = s_col_sc[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = w_m * 16 + 2 * e + half_lane;
                float dv = 0.0f;
                if (row < ch_len) {
                    const float ws = s_a_sc[row] * csc * (acc_hi[e] + (1.0f / 2048.0f) * acc_lo[e]);
                    dv = U_in[base_64x128 + static_cast<size_t>(row) * 128 + v_base + col] - ws;
                }
                s_d[row][col] = dv;
            }
        }
        __syncthreads();

        // Compute per-column D scale (`s_col_sc2[32]`).
        {
            float dmx = 0.0f;
            for (int r = wave; r < ch_len; r += 8) dmx = fmaxf(dmx, fabsf(s_d[r][lane]));
            s_mx_tmp[wave][lane] = dmx;
            __syncthreads();
            if (wave == 0) {
                float cmx = 0.0f;
                for (int w = 0; w < 8; ++w) cmx = fmaxf(cmx, s_mx_tmp[w][lane]);
                s_col_sc2[lane] = fmaxf(cmx * (1.0f / 16384.0f), 1e-30f);
            }
        }
        __syncthreads();

        // Step 2: Y = (Q_scaled @ S + M_attn @ D) * kQScale (no per-row Q/M scale needed, |Q|,|M| <= 1).
        {
            f32x8 q_hi = {}, q_lo = {};
#pragma nounroll
            for (int k0 = 0; k0 < 128; k0 += 32) {
                __syncthreads();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 256;
                    const int r = idx >> 3;
                    const int k4 = (idx & 7) << 2;
                    uint16_t hi[4] = {}, lo[4] = {};
                    if (r < ch_len) {
                        const float4 qv = *reinterpret_cast<const float4*>(Q_scaled_in + base_64x128 + static_cast<size_t>(r) * 128 + k0 + k4);
                        pack21(qv.x, hi[0], lo[0]);
                        pack21(qv.y, hi[1], lo[1]);
                        pack21(qv.z, hi[2], lo[2]);
                        pack21(qv.w, hi[3], lo[3]);
                    }
                    *reinterpret_cast<uint2*>(&u_t.k32.s_a_hi[r][k4]) = *reinterpret_cast<const uint2*>(hi);
                    *reinterpret_cast<uint2*>(&u_t.k32.s_a_lo[r][k4]) = *reinterpret_cast<const uint2*>(lo);
                }
                __syncthreads();

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kh * 16;
                    const f16x16 bf_hi = load_f16x16_lds(&u_ws.state.s_s_hi[w_n * 16 + r16][k0 + ks]);
                    const f16x16 bf_lo = load_f16x16_lds(&u_ws.state.s_s_lo[w_n * 16 + r16][k0 + ks]);
                    const f16x16 af_hi = load_f16x16_lds(&u_t.k32.s_a_hi[w_m * 16 + r16][ks]);
                    const f16x16 af_lo = load_f16x16_lds(&u_t.k32.s_a_lo[w_m * 16 + r16][ks]);
#if defined(__AMDGCN__)
                    q_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf_hi, q_hi);
                    q_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf_lo, q_lo);
                    q_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_lo, bf_hi, q_lo);
#endif
                }
            }

            f32x8 m_hi = {}, m_lo = {};
#pragma nounroll
            for (int t0_k = 0; t0_k < ch_len; t0_k += 32) {
                __syncthreads();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int idx = tid + p * 256;
                    const int r = idx >> 3;
                    const int k4 = (idx & 7) << 2;
                    uint16_t hi[4] = {}, lo[4] = {};
                    if (r < ch_len && t0_k + k4 < ch_len) {
                        const float4 mv = *reinterpret_cast<const float4*>(M_attn_in + base_64x64 + static_cast<size_t>(r) * 64 + t0_k + k4);
                        pack21(mv.x, hi[0], lo[0]);
                        pack21(mv.y, hi[1], lo[1]);
                        pack21(mv.z, hi[2], lo[2]);
                        pack21(mv.w, hi[3], lo[3]);
                    }
                    *reinterpret_cast<uint2*>(&u_t.md.s_m_hi[r][k4]) = *reinterpret_cast<const uint2*>(hi);
                    *reinterpret_cast<uint2*>(&u_t.md.s_m_lo[r][k4]) = *reinterpret_cast<const uint2*>(lo);
                }
                {
                    const int vc = tid & 31;
                    const int kt_base = (tid >> 5) * 4;
                    const float inv_d = 1.0f / s_col_sc2[vc];
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const int kt = kt_base + t;
                        uint16_t hi_b = 0u, lo_b = 0u;
                        if (t0_k + kt < ch_len) pack21(s_d[t0_k + kt][vc] * inv_d, hi_b, lo_b);
                        u_t.md.s_d_hi[vc][kt] = hi_b;
                        u_t.md.s_d_lo[vc][kt] = lo_b;
                    }
                }
                __syncthreads();

                const int k_tiles = (ch_len - t0_k > 16) ? 2 : 1;
#pragma nounroll
                for (int kh = 0; kh < k_tiles; ++kh) {
                    const int ks = kh * 16;
                    const f16x16 bf_hi = load_f16x16_lds(&u_t.md.s_d_hi[w_n * 16 + r16][ks]);
                    const f16x16 bf_lo = load_f16x16_lds(&u_t.md.s_d_lo[w_n * 16 + r16][ks]);
                    const f16x16 af_hi = load_f16x16_lds(&u_t.md.s_m_hi[w_m * 16 + r16][ks]);
                    const f16x16 af_lo = load_f16x16_lds(&u_t.md.s_m_lo[w_m * 16 + r16][ks]);
#if defined(__AMDGCN__)
                    m_hi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf_hi, m_hi);
                    m_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf_lo, m_lo);
                    m_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_lo, bf_hi, m_lo);
#endif
                }
            }

            constexpr float kQScale = 0.088388347648f;
            const int col = w_n * 16 + n_in16;
            const float sc_q = s_col_sc[col];
            const float sc_m = s_col_sc2[col];
            const int out_stride = v_heads * 128;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = w_m * 16 + 2 * e + half_lane;
                if (row < ch_len) {
                    const float yv = (sc_q * (q_hi[e] + (1.0f / 2048.0f) * q_lo[e])
                                    + sc_m * (m_hi[e] + (1.0f / 2048.0f) * m_lo[e])) * kQScale;
                    out_m[(static_cast<size_t>(t0 + row) * out_stride) + static_cast<size_t>(h) * 128 + v_base + col] = yv;
                }
            }
        }

        // Step 3: S_new = g_last * S_init + K_scaled^T @ D (`|K_scaled| <= 1`).
        const float g_last = G_last_in[chunk_head];
        f32x8 kd_hi[2] = {}, kd_lo[2] = {};
#pragma nounroll
        for (int t_sub = 0; t_sub < ch_len; t_sub += 32) {
            __syncthreads();
    #pragma nounroll
        for (int dt = wave; dt < 32; dt += 8) {
                const int k4 = lane * 4;
                uint16_t hi[4] = {}, lo[4] = {};
                if (t_sub + dt < ch_len) {
                    const float4 kv = *reinterpret_cast<const float4*>(K_scaled_in + base_64x128 + static_cast<size_t>(t_sub + dt) * 128 + k4);
                    pack21(kv.x, hi[0], lo[0]);
                    pack21(kv.y, hi[1], lo[1]);
                    pack21(kv.z, hi[2], lo[2]);
                    pack21(kv.w, hi[3], lo[3]);
                }
                for (int c = 0; c < 4; ++c) {
                    u_t.step3.s_k_hi[k4 + c][dt] = hi[c];
                    u_t.step3.s_k_lo[k4 + c][dt] = lo[c];
                }
            }
            {
                const int vc = tid & 31;
                const int dt_base = (tid >> 5) * 4;
                const float inv_d = 1.0f / s_col_sc2[vc];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int dt = dt_base + t;
                    uint16_t hi_b = 0u, lo_b = 0u;
                    if (t_sub + dt < ch_len) pack21(s_d[t_sub + dt][vc] * inv_d, hi_b, lo_b);
                    u_t.step3.s_d_hi[vc][dt] = hi_b;
                    u_t.step3.s_d_lo[vc][dt] = lo_b;
                }
            }
            __syncthreads();

            const int k_tiles = (ch_len - t_sub > 16) ? 2 : 1;
#pragma nounroll
            for (int kh = 0; kh < k_tiles; ++kh) {
                const int ks = kh * 16;
                const f16x16 af_hi = load_f16x16_lds(&u_t.step3.s_k_hi[wave * 16 + r16][ks]);
                const f16x16 af_lo = load_f16x16_lds(&u_t.step3.s_k_lo[wave * 16 + r16][ks]);
                const f16x16 bf0_hi = load_f16x16_lds(&u_t.step3.s_d_hi[r16][ks]);
                const f16x16 bf0_lo = load_f16x16_lds(&u_t.step3.s_d_lo[r16][ks]);
                const f16x16 bf1_hi = load_f16x16_lds(&u_t.step3.s_d_hi[16 + r16][ks]);
                const f16x16 bf1_lo = load_f16x16_lds(&u_t.step3.s_d_lo[16 + r16][ks]);
#if defined(__AMDGCN__)
                kd_hi[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf0_hi, kd_hi[0]);
                kd_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf0_lo, kd_lo[0]);
                kd_lo[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_lo, bf0_hi, kd_lo[0]);
                kd_hi[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf1_hi, kd_hi[1]);
                kd_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_hi, bf1_lo, kd_lo[1]);
                kd_lo[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af_lo, bf1_hi, kd_lo[1]);
#endif
            }
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = nt * 16 + n_in16;
            const float sc_d = s_col_sc2[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u_ws.s_upd[wave][2 * e + half_lane][col] = sc_d * (kd_hi[nt][e] + (1.0f / 2048.0f) * kd_lo[nt][e]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float v = __builtin_fmaf(g_last, s_reg[k], u_ws.s_upd[wave][k][lane]);
            if constexpr (StateFmt == 1) {
                v = __half2float(__float2half_rn(v));
            }
            s_reg[k] = v;
        }
        __syncthreads();
    }

    if constexpr (StateFmt == 2) {
        uint4* oct_out = reinterpret_cast<uint4*>(state_buf) + (static_cast<size_t>(h) * 16 + wave * 2) * 128 + v_col;
        oct_out[0] = pack_bf16x8(&s_reg[0]);
        oct_out[128] = pack_bf16x8(&s_reg[8]);
    } else {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const size_t idx = (static_cast<size_t>(h) * 128 + wave * 16 + k) * 128 + v_col;
            if constexpr (StateFmt == 1) {
                const __half hh = __float2half_rn(s_reg[k]);
                reinterpret_cast<uint16_t*>(state_buf)[idx] = *reinterpret_cast<const uint16_t*>(&hh);
            } else {
                reinterpret_cast<float*>(state_buf)[idx] = s_reg[k];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3)
void gdn_wy_recur_chunk_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ K_scaled_in,
    const float* __restrict__ Q_scaled_in,
    const float* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    float* __restrict__ state_f32,
    float* __restrict__ out_m,
    int v_heads,
    int B
) {
    gdn_wy_recur_chunk_core<0>(W_in, U_in, K_scaled_in, Q_scaled_in, M_attn_in, G_last_in, state_f32, out_m, v_heads, B);
}

extern "C" __global__ __launch_bounds__(256, 3)
void gdn_wy_recur_chunk_f16state_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ K_scaled_in,
    const float* __restrict__ Q_scaled_in,
    const float* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    __half* __restrict__ state_f16,
    float* __restrict__ out_m,
    int v_heads,
    int B
) {
    gdn_wy_recur_chunk_core<1>(W_in, U_in, K_scaled_in, Q_scaled_in, M_attn_in, G_last_in, state_f16, out_m, v_heads, B);
}

extern "C" __global__ __launch_bounds__(256, 3)
void gdn_wy_recur_chunk_bf16state_f32(
    const float* __restrict__ W_in,
    const float* __restrict__ U_in,
    const float* __restrict__ K_scaled_in,
    const float* __restrict__ Q_scaled_in,
    const float* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    uint16_t* __restrict__ state_bf16,
    float* __restrict__ out_m,
    int v_heads,
    int B
) {
    gdn_wy_recur_chunk_core<2>(W_in, U_in, K_scaled_in, Q_scaled_in, M_attn_in, G_last_in, state_bf16, out_m, v_heads, B);
}

// Per-(head, 8 tokens) GDN output RMSNorm + norm_w_bf16 + SiLU(z_m) in-place.
// Grid: `(v_heads, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_rmsnorm_silu_chunk_f32(
    float* __restrict__ out_m,
    const float* __restrict__ z_m,
    const uint16_t* __restrict__ norm_w_bf16,
    int v_heads,
    int B,
    float eps
) {
    const int h = static_cast<int>(blockIdx.x);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = static_cast<int>(blockIdx.y) * 8 + wave;
    if (h >= v_heads || t >= B) return;

    const int c4 = lane * 4;
    const size_t off = (static_cast<size_t>(t) * v_heads + h) * 128 + c4;
    const float4 y4 = *reinterpret_cast<const float4*>(out_m + off);
    const float sq = wave_sum_f32(y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float4 res = make_float4(
        y4.x * inv * bf16_to_f32(norm_w_bf16[c4 + 0]),
        y4.y * inv * bf16_to_f32(norm_w_bf16[c4 + 1]),
        y4.z * inv * bf16_to_f32(norm_w_bf16[c4 + 2]),
        y4.w * inv * bf16_to_f32(norm_w_bf16[c4 + 3])
    );
    if (z_m) {
        const float4 z4 = *reinterpret_cast<const float4*>(z_m + off);
        res.x /= (1.0f + expf(-z4.x));
        res.y /= (1.0f + expf(-z4.y));
        res.z /= (1.0f + expf(-z4.z));
        res.w /= (1.0f + expf(-z4.w));
    }
    *reinterpret_cast<float4*>(out_m + off) = res;
}

// Per-(head, 8 tokens) GDN output RMSNorm + norm_w_bf16 + SiLU(z_m) + optional suh + WHT128 -> FP16 (row-major or PACKED_X).
// `out_is_hb`: bit 0 = HB layout, bit 1 = `out_m` is FP16, bit 2 = skip WHT128 & `suh_out_opt`.
// Grid: `(v_heads, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_rmsnorm_silu_wht_f16_k(
    const void* __restrict__ out_m,
    const void* __restrict__ z_m,
    const uint16_t* __restrict__ norm_w_bf16,
    const uint16_t* __restrict__ suh_out_opt,
    __half* __restrict__ xh_out,
    int v_heads,
    int B,
    float eps,
    int pack_xh,
    int z_is_f16,
    int out_is_hb,
    const uint16_t* __restrict__ z_svh_opt
) {
    __shared__ uint16_t s_pk[8][136];
    const int h = static_cast<int>(blockIdx.x);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t0 = static_cast<int>(blockIdx.y) * 8;
    const int t = t0 + wave;
    if (h >= v_heads || t0 >= B) return;

    const bool hb_layout = (out_is_hb & 1) != 0;
    const bool out_in_f16 = (out_is_hb & 2) != 0;
    const bool skip_wht = (out_is_hb & 4) != 0;
    const int c4 = lane * 4;
    const size_t off = (static_cast<size_t>(t) * v_heads + h) * 128 + c4;
    uint2 out_u2 = make_uint2(0u, 0u);
    if (t < B) {
        const size_t y_off = hb_layout
            ? ((static_cast<size_t>(h) * B + t) * 128 + c4)
            : off;
        float4 y4;
        if (out_in_f16) {
            const uint2 yu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(out_m) + y_off);
            y4 = make_float4(
                f16_bits_to_f32(yu.x & 0xFFFFu),
                f16_bits_to_f32(yu.x >> 16),
                f16_bits_to_f32(yu.y & 0xFFFFu),
                f16_bits_to_f32(yu.y >> 16)
            );
        } else {
            y4 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(out_m) + y_off);
        }
        const float sq = wave_sum_f32(y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w);
        const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
        float4 res = make_float4(
            y4.x * inv * bf16_to_f32(norm_w_bf16[c4 + 0]),
            y4.y * inv * bf16_to_f32(norm_w_bf16[c4 + 1]),
            y4.z * inv * bf16_to_f32(norm_w_bf16[c4 + 2]),
            y4.w * inv * bf16_to_f32(norm_w_bf16[c4 + 3])
        );
        constexpr float kNorm = 0.088388347648f;
        if (z_m) {
            float4 z4;
            if (z_is_f16 != 0) {
                const uint2 zu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(z_m) + off);
                z4 = make_float4(
                    f16_bits_to_f32(zu.x & 0xFFFFu),
                    f16_bits_to_f32(zu.x >> 16),
                    f16_bits_to_f32(zu.y & 0xFFFFu),
                    f16_bits_to_f32(zu.y >> 16)
                );
            } else {
                z4 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_m) + off);
            }
            if (z_svh_opt) {
                float zv[4] = {z4.x, z4.y, z4.z, z4.w};
                wht128_wave32(zv);
                const uint2 zsv = *reinterpret_cast<const uint2*>(z_svh_opt + h * 128 + c4);
                z4.x = zv[0] * kNorm * f16_bits_to_f32(zsv.x & 0xFFFFu);
                z4.y = zv[1] * kNorm * f16_bits_to_f32(zsv.x >> 16);
                z4.z = zv[2] * kNorm * f16_bits_to_f32(zsv.y & 0xFFFFu);
                z4.w = zv[3] * kNorm * f16_bits_to_f32(zsv.y >> 16);
            }
            res.x /= (1.0f + expf(-z4.x));
            res.y /= (1.0f + expf(-z4.y));
            res.z /= (1.0f + expf(-z4.z));
            res.w /= (1.0f + expf(-z4.w));
        }
        const __half2 x01 = __halves2half2(__float2half_rn(res.x), __float2half_rn(res.y));
        const __half2 x23 = __halves2half2(__float2half_rn(res.z), __float2half_rn(res.w));
        if (skip_wht) {
            out_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&x01), *reinterpret_cast<const uint32_t*>(&x23));
        } else {
            float v[4];
            if (suh_out_opt) {
                const int su_off = h * 128 + c4;
                const uint2 sv = *reinterpret_cast<const uint2*>(suh_out_opt + su_off);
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
            const __half2 h01 = __halves2half2(__float2half_rn(v[0] * kNorm), __float2half_rn(v[1] * kNorm));
            const __half2 h23 = __halves2half2(__float2half_rn(v[2] * kNorm), __float2half_rn(v[3] * kNorm));
            out_u2 = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        }
    }

    if (pack_xh != 0) {
        if (t < B) {
            *reinterpret_cast<uint2*>(&s_pk[wave][c4]) = out_u2;
        }
        __syncthreads();
        const int rr = lane >> 2;
        const int c_sub = (lane & 3) * 4;
        if (t0 + rr < B) {
            const size_t pk_off = (static_cast<size_t>(h * 8 + wave) * B + t0 + rr) * 16u + c_sub;
            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(xh_out) + pk_off) =
                *reinterpret_cast<const uint2*>(&s_pk[rr][wave * 16 + c_sub]);
        }
    } else if (t < B) {
        *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(xh_out) + off) = out_u2;
    }
}

__device__ __forceinline__ uint32_t gdn_clamp_pack_q4_x4(float a, float b, float c, float d) {
    auto q1 = [](float x) -> uint32_t {
        int q = __float2int_rn(x);
        q = (q < -7) ? -7 : ((q > 7) ? 7 : q);
        return static_cast<uint32_t>(q & 0xF);
    };
    return q1(a) | (q1(b) << 4) | (q1(c) << 8) | (q1(d) << 12);
}

// Fused GDN RMSNorm * SiLU(z) + suh * WHT128 * kNorm + g64 IU4 quantization directly for `out_proj` IU4 GEMM.
// `out_is_hb`: bit 0 = HB layout, bit 1 = `out_m` is FP16.
// Grid: `(v_heads, B.div_ceil(8), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_rmsnorm_silu_iu4_g64_k(
    const void* __restrict__ out_m,
    const void* __restrict__ z_m,
    const uint16_t* __restrict__ norm_w_bf16,
    const uint16_t* __restrict__ suh_out_opt,
    uint32_t* __restrict__ x_q4_out,
    float* __restrict__ sx_out,
    int v_heads,
    int B,
    float eps,
    int z_is_f16,
    int out_is_hb
) {
    const int h = static_cast<int>(blockIdx.x);
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = static_cast<int>(blockIdx.y) * 8 + wave;
    if (h >= v_heads || t >= B) return;

    const bool hb_layout = (out_is_hb & 1) != 0;
    const bool out_in_f16 = (out_is_hb & 2) != 0;
    const int c4 = lane * 4;
    const size_t off = (static_cast<size_t>(t) * v_heads + h) * 128 + c4;
    const size_t y_off = hb_layout
        ? ((static_cast<size_t>(h) * B + t) * 128 + c4)
        : off;

    float4 y4;
    if (out_in_f16) {
        const uint2 yu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(out_m) + y_off);
        y4 = make_float4(
            f16_bits_to_f32(yu.x & 0xFFFFu),
            f16_bits_to_f32(yu.x >> 16),
            f16_bits_to_f32(yu.y & 0xFFFFu),
            f16_bits_to_f32(yu.y >> 16)
        );
    } else {
        y4 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(out_m) + y_off);
    }
    const float y_sq = wave_sum_f32(y4.x * y4.x + y4.y * y4.y + y4.z * y4.z + y4.w * y4.w);
    const float inv = rsqrtf(y_sq * (1.0f / 128.0f) + eps);
    float4 res = make_float4(
        y4.x * inv * bf16_to_f32(norm_w_bf16[c4 + 0]),
        y4.y * inv * bf16_to_f32(norm_w_bf16[c4 + 1]),
        y4.z * inv * bf16_to_f32(norm_w_bf16[c4 + 2]),
        y4.w * inv * bf16_to_f32(norm_w_bf16[c4 + 3])
    );
    if (z_m) {
        float4 z4;
        if (z_is_f16 != 0) {
            const uint2 zu = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(z_m) + off);
            z4 = make_float4(
                f16_bits_to_f32(zu.x & 0xFFFFu),
                f16_bits_to_f32(zu.x >> 16),
                f16_bits_to_f32(zu.y & 0xFFFFu),
                f16_bits_to_f32(zu.y >> 16)
            );
        } else {
            z4 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(z_m) + off);
        }
        res.x /= (1.0f + expf(-z4.x));
        res.y /= (1.0f + expf(-z4.y));
        res.z /= (1.0f + expf(-z4.z));
        res.w /= (1.0f + expf(-z4.w));
    }

    float v[4] = {res.x, res.y, res.z, res.w};
    if (suh_out_opt) {
        const uint2 sv = *reinterpret_cast<const uint2*>(suh_out_opt + h * 128 + c4);
        v[0] *= f16_bits_to_f32(sv.x & 0xFFFFu);
        v[1] *= f16_bits_to_f32(sv.x >> 16);
        v[2] *= f16_bits_to_f32(sv.y & 0xFFFFu);
        v[3] *= f16_bits_to_f32(sv.y >> 16);
    }
    wht128_wave32(v);
    constexpr float kNorm = 0.088388347648f;
    v[0] *= kNorm;
    v[1] *= kNorm;
    v[2] *= kNorm;
    v[3] *= kNorm;

    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    float sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    m = fmaxf(m, __shfl_xor(m, 8, 32));
    m = fmaxf(m, __shfl_xor(m, 4, 32));
    m = fmaxf(m, __shfl_xor(m, 2, 32));
    m = fmaxf(m, __shfl_xor(m, 1, 32));
    sq += __shfl_xor(sq, 8, 32);
    sq += __shfl_xor(sq, 4, 32);
    sq += __shfl_xor(sq, 2, 32);
    sq += __shfl_xor(sq, 1, 32);

    const float rms = sqrtf(sq * (1.0f / 64.0f));
    const float clip = fminf(m, 2.55f * rms);
    const float scale = (clip > 0.0f) ? (clip / 7.0f) : 0.0f;
    const float inv_s = (clip > 0.0f) ? (7.0f / clip) : 0.0f;
    const uint32_t p16 = gdn_clamp_pack_q4_x4(v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s);
    const uint32_t odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p16), 1, 32));
    const int k_u32 = v_heads << 4;
    if ((lane & 1) == 0) {
        x_q4_out[static_cast<size_t>(t) * k_u32 + static_cast<size_t>(h) * 16 + (lane >> 1)] =
            p16 | (odd << 16);
    }
    if ((lane & 15) == 0) {
        const int sg = lane >> 4;
        sx_out[static_cast<size_t>(h * 2 + sg) * B + t] = scale;
    }
}

template <bool InF16, bool OutQkF16>
__device__ __forceinline__ void gdn_prep_qk_ab_core(
    const void* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    void* __restrict__ q_norm_out,
    void* __restrict__ k_norm_out,
    float* __restrict__ g_decay_out,
    float* __restrict__ beta_out,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int B,
    float eps,
    void* __restrict__ v_t_out_opt
) {
    const int bx = static_cast<int>(blockIdx.x);
    const int r0 = static_cast<int>(blockIdx.y) * 4;
    const int tid = threadIdx.x;
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    auto load_qkv = [&](size_t idx) -> float {
        if constexpr (InF16) {
            return f16_bits_to_f32(reinterpret_cast<const uint16_t*>(qkv_conv_m)[idx]);
        } else {
            return reinterpret_cast<const float*>(qkv_conv_m)[idx];
        }
    };
    auto store_vt = [&](void* dst, size_t idx, float val) {
        if constexpr (InF16) {
            const __half hh = __float2half_rn(val);
            reinterpret_cast<uint16_t*>(dst)[idx] = *reinterpret_cast<const uint16_t*>(&hh);
        } else {
            reinterpret_cast<float*>(dst)[idx] = val;
        }
    };
    auto store_qk = [&](void* dst, size_t idx, float val) {
        if constexpr (OutQkF16) {
            const __half hh = __float2half_rn(val);
            reinterpret_cast<uint16_t*>(dst)[idx] = *reinterpret_cast<const uint16_t*>(&hh);
        } else {
            reinterpret_cast<float*>(dst)[idx] = val;
        }
    };

    if (bx > k_heads) {
        const int vh = bx - (k_heads + 1);
        if (!v_t_out_opt || vh >= v_heads) return;
        const int c = tid & 127;
        const int u0 = tid >> 7;
        const size_t src_head_off = 2ull * qk_dim + static_cast<size_t>(vh) * 128 + c;
        const size_t dst_head_base = static_cast<size_t>(vh) * B * 128;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r0 + p * 2 + u0;
            if (r < B) {
                store_vt(v_t_out_opt, dst_head_base + static_cast<size_t>(r) * 128 + c,
                         load_qkv(static_cast<size_t>(r) * qkv_stride + src_head_off));
            }
        }
        return;
    }

    if (bx == k_heads) {
        const int ab_stride = 2 * v_heads;
        for (int idx = tid; idx < 4 * v_heads; idx += 256) {
            const int u = idx / v_heads;
            const int h = idx - u * v_heads;
            const int r = r0 + u;
            if (r < B) {
                const float* ab_r = ab_m + static_cast<size_t>(r) * ab_split_k * ab_stride;
                float a_val = 0.0f, b_val = 0.0f;
                for (int sp = 0; sp < ab_split_k; ++sp) {
                    a_val += ab_r[static_cast<size_t>(sp) * ab_stride + h];
                    b_val += ab_r[static_cast<size_t>(sp) * ab_stride + v_heads + h];
                }
                const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
                const float dt_b = bf16_to_f32(dt_bias_bf16[h]);
                const float ax = a_val + dt_b;
                const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
                const size_t dst = static_cast<size_t>(h) * B + r;
                g_decay_out[dst] = expf(-a_exp * sp_val);
                beta_out[dst] = 1.0f / (1.0f + expf(-b_val));
            }
        }
        return;
    }

    if constexpr (InF16 && OutQkF16) {
        const int w = tid >> 5;
        const int lane = tid & 31;
        const int u = w >> 1;
        const int is_k = w & 1;
        const int r = r0 + u;
        if (r < B) {
            const size_t src_off = static_cast<size_t>(r) * qkv_stride
                + (is_k ? static_cast<size_t>(qk_dim) : 0ull)
                + static_cast<size_t>(bx) * 128ull
                + static_cast<size_t>(lane) * 4ull;
            const uint2 raw = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const uint16_t*>(qkv_conv_m) + src_off
            );
            const float v0 = f16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            const float v1 = f16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16));
            const float v2 = f16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            const float v3 = f16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16));
            const float sq = wave_sum_f32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
            const float scale = is_k ? rsqrtf(sq + eps) : (rsqrtf(sq + eps) * 0.088388347648f);
            const __half2 h01 = __halves2half2(__float2half_rn(v0 * scale), __float2half_rn(v1 * scale));
            const __half2 h23 = __halves2half2(__float2half_rn(v2 * scale), __float2half_rn(v3 * scale));
            uint16_t* const dst_u16 = reinterpret_cast<uint16_t*>(is_k ? k_norm_out : q_norm_out)
                + (static_cast<size_t>(bx) * B + r) * 128ull
                + static_cast<size_t>(lane) * 4ull;
            *reinterpret_cast<uint2*>(dst_u16) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23)
            );
        }
        return;
    }

    __shared__ float s_red[8];
    const int wave = tid >> 5;
    const int j = tid & 127;
    const int is_k = tid >> 7;
    const size_t src_head_off = (is_k ? static_cast<size_t>(qk_dim) : 0ull) + static_cast<size_t>(bx) * 128 + j;
    void* const dst_base = reinterpret_cast<uint8_t*>(is_k ? k_norm_out : q_norm_out)
        + static_cast<size_t>(bx) * B * 128 * (OutQkF16 ? sizeof(uint16_t) : sizeof(float));

    for (int u = 0; u < 4; ++u) {
        const int r = r0 + u;
        if (r >= B) break;
        const float v = load_qkv(static_cast<size_t>(r) * qkv_stride + src_head_off);
        const float ws = wave_sum_f32(v * v);
        __syncthreads();
        if ((tid & 31) == 0) s_red[wave] = ws;
        __syncthreads();
        const int w_base = is_k * 4;
        const float sq = s_red[w_base] + s_red[w_base + 1] + s_red[w_base + 2] + s_red[w_base + 3];
        const float scale = is_k ? rsqrtf(sq + eps) : (rsqrtf(sq + eps) * 0.088388347648f);
        store_qk(dst_base, static_cast<size_t>(r) * 128 + j, v * scale);
    }
}

// Exact FP32 GDN prep for register-resident linear scan: normalizes Q/K [k_heads, B, 128], precomputes decay & beta [v_heads, B], and optionally transposes V -> [v_heads, B, 128].
// Grid: `(k_heads + 1 (+ v_heads if v_t_out_opt), B.div_ceil(4), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_prep_qk_ab_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ q_norm_out,
    float* __restrict__ k_norm_out,
    float* __restrict__ g_decay_out,
    float* __restrict__ beta_out,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int B,
    float eps,
    float* __restrict__ v_t_out_opt
) {
    gdn_prep_qk_ab_core<false, false>(qkv_conv_m, ab_m, a_log_bf16, dt_bias_bf16, q_norm_out, k_norm_out,
                                      g_decay_out, beta_out, k_heads, v_heads, ab_split_k, B, eps, v_t_out_opt);
}

// FP16-IO GDN prep for `gdn_scan_prefill_f16io_f32` (reads FP16 qkv_conv, writes FP16 q_norm/k_norm, keeps FP32 g_decay/beta).
// Grid: `(k_heads + 1 (+ v_heads if v_t_out_opt), B.div_ceil(4), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_prep_qk_ab_f16_f32(
    const __half* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    __half* __restrict__ q_norm_out,
    __half* __restrict__ k_norm_out,
    float* __restrict__ g_decay_out,
    float* __restrict__ beta_out,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int B,
    float eps,
    __half* __restrict__ v_t_out_opt
) {
    gdn_prep_qk_ab_core<true, true>(qkv_conv_m, ab_m, a_log_bf16, dt_bias_bf16, q_norm_out, k_norm_out,
                                    g_decay_out, beta_out, k_heads, v_heads, ab_split_k, B, eps, v_t_out_opt);
}

// Mixed-precision GDN prep for dual-issue FP32-QK scan: reads FP16 qkv_conv, writes FP32 q_norm/k_norm, keeps FP16 v_t & FP32 g_decay/beta.
// Grid: `(k_heads + 1 (+ v_heads if v_t_out_opt), B.div_ceil(4), 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_prep_qk_ab_f16in_f32qk_f32(
    const __half* __restrict__ qkv_conv_m,
    const float* __restrict__ ab_m,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    float* __restrict__ q_norm_out,
    float* __restrict__ k_norm_out,
    float* __restrict__ g_decay_out,
    float* __restrict__ beta_out,
    int k_heads,
    int v_heads,
    int ab_split_k,
    int B,
    float eps,
    __half* __restrict__ v_t_out_opt
) {
    gdn_prep_qk_ab_core<true, false>(qkv_conv_m, ab_m, a_log_bf16, dt_bias_bf16, q_norm_out, k_norm_out,
                                     g_decay_out, beta_out, k_heads, v_heads, ab_split_k, B, eps, v_t_out_opt);
}

template <int StateFmt>
__device__ __forceinline__ void gdn_scan_prefill_core(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    void* __restrict__ state_buf,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const float* __restrict__ v_t_opt,
    int out_is_hb
) {
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int blk = static_cast<int>(blockIdx.x) & 3;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 3;
    const int j = blk * 32 + wave * 8 + (lane >> 2);
    if (h >= v_heads) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const size_t qk_head_base = static_cast<size_t>(kh) * B * 128 + static_cast<size_t>(sub) * 32;
    const size_t v_head_off = 2ull * qk_dim + static_cast<size_t>(h) * 128 + j;
    const size_t state_head_base = (static_cast<size_t>(h) * 128 + static_cast<size_t>(sub) * 32) * 128 + j;

    float S[32];
    if constexpr (StateFmt == 2) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_buf) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            unpack_bf16x8(oct_in[static_cast<size_t>(q) * 128], &S[q * 8]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const size_t s_off = state_head_base + static_cast<size_t>(i) * 128;
            if constexpr (StateFmt == 1) {
                S[i] = f16_bits_to_f32(reinterpret_cast<const uint16_t*>(state_buf)[s_off]);
            } else {
                S[i] = reinterpret_cast<const float*>(state_buf)[s_off];
            }
        }
    }

    float scale = 1.0f;
#pragma nounroll
    for (int r = 0; r < B; ++r) {
        const size_t row_qk_off = qk_head_base + static_cast<size_t>(r) * 128;
        const float4* kp = reinterpret_cast<const float4*>(k_norm + row_qk_off);
        const float4* qp = reinterpret_cast<const float4*>(q_norm + row_qk_off);
        const float v = v_t_opt
            ? v_t_opt[(static_cast<size_t>(h) * B + r) * 128 + j]
            : qkv_conv_m[static_cast<size_t>(r) * qkv_stride + v_head_off];
        const float decay = g_decay[static_cast<size_t>(h) * B + r];
        const float beta = beta_arr[static_cast<size_t>(h) * B + r];

        const float4 kv[8] = {kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]};

        if constexpr (StateFmt != 1) {
            const float next_scale = scale * decay;
            if (next_scale < 0x1p-20f) {
#pragma unroll
                for (int i = 0; i < 32; ++i) S[i] *= scale;
                scale = decay;
                if (scale < 0x1p-20f) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) S[i] *= scale;
                    scale = 1.0f;
                }
            } else {
                scale = next_scale;
            }
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const int b4 = bi * 4;
                m0 = __builtin_fmaf(S[b4 + 0], kv[bi].x, m0);
                m1 = __builtin_fmaf(S[b4 + 1], kv[bi].y, m1);
                m0 = __builtin_fmaf(S[b4 + 2], kv[bi].z, m0);
                m1 = __builtin_fmaf(S[b4 + 3], kv[bi].w, m1);
            }
            float mem = m0 + m1;
            mem += __shfl_xor(mem, 1, 32);
            mem += __shfl_xor(mem, 2, 32);
            const float delta = beta * (v - mem * scale);
            const float d_scaled = delta / scale;

            float y0 = 0.0f, y1 = 0.0f;
#pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const float4 qv = qp[bi];
                const int b4 = bi * 4;
                S[b4 + 0] = __builtin_fmaf(kv[bi].x, d_scaled, S[b4 + 0]);
                S[b4 + 1] = __builtin_fmaf(kv[bi].y, d_scaled, S[b4 + 1]);
                S[b4 + 2] = __builtin_fmaf(kv[bi].z, d_scaled, S[b4 + 2]);
                S[b4 + 3] = __builtin_fmaf(kv[bi].w, d_scaled, S[b4 + 3]);
                y0 = __builtin_fmaf(S[b4 + 0], qv.x, y0);
                y1 = __builtin_fmaf(S[b4 + 1], qv.y, y1);
                y0 = __builtin_fmaf(S[b4 + 2], qv.z, y0);
                y1 = __builtin_fmaf(S[b4 + 3], qv.w, y1);
            }
            float y = y0 + y1;
            y += __shfl_xor(y, 1, 32);
            y += __shfl_xor(y, 2, 32);
            if (sub == 0) {
                const size_t out_off = out_is_hb
                    ? ((static_cast<size_t>(h) * B + r) * 128 + j)
                    : ((static_cast<size_t>(r) * v_heads + h) * 128 + j);
                out_m[out_off] = y * scale;
            }
        } else {
            float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                S[i] *= decay;
            }
#pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const int b4 = bi * 4;
                m0 = __builtin_fmaf(S[b4 + 0], kv[bi].x, m0);
                m1 = __builtin_fmaf(S[b4 + 1], kv[bi].y, m1);
                m0 = __builtin_fmaf(S[b4 + 2], kv[bi].z, m0);
                m1 = __builtin_fmaf(S[b4 + 3], kv[bi].w, m1);
            }
            float mem = m0 + m1;
            mem += __shfl_xor(mem, 1, 32);
            mem += __shfl_xor(mem, 2, 32);
            const float delta = beta * (v - mem);

            float y0 = 0.0f, y1 = 0.0f;
#pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                const float4 qv = qp[bi];
                const int b4 = bi * 4;
                S[b4 + 0] = __half2float(__float2half_rn(__builtin_fmaf(kv[bi].x, delta, S[b4 + 0])));
                S[b4 + 1] = __half2float(__float2half_rn(__builtin_fmaf(kv[bi].y, delta, S[b4 + 1])));
                S[b4 + 2] = __half2float(__float2half_rn(__builtin_fmaf(kv[bi].z, delta, S[b4 + 2])));
                S[b4 + 3] = __half2float(__float2half_rn(__builtin_fmaf(kv[bi].w, delta, S[b4 + 3])));
                y0 = __builtin_fmaf(S[b4 + 0], qv.x, y0);
                y1 = __builtin_fmaf(S[b4 + 1], qv.y, y1);
                y0 = __builtin_fmaf(S[b4 + 2], qv.z, y0);
                y1 = __builtin_fmaf(S[b4 + 3], qv.w, y1);
            }
            float y = y0 + y1;
            y += __shfl_xor(y, 1, 32);
            y += __shfl_xor(y, 2, 32);
            if (sub == 0) {
                const size_t out_off = out_is_hb
                    ? ((static_cast<size_t>(h) * B + r) * 128 + j)
                    : ((static_cast<size_t>(r) * v_heads + h) * 128 + j);
                out_m[out_off] = y;
            }
        }
    }

    if constexpr (StateFmt == 2) {
        uint4* oct_out = reinterpret_cast<uint4*>(state_buf) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float tmp[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) tmp[e] = S[q * 8 + e] * scale;
            oct_out[static_cast<size_t>(q) * 128] = pack_bf16x8(tmp);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const size_t s_off = state_head_base + static_cast<size_t>(i) * 128;
            if constexpr (StateFmt == 1) {
                const __half hh = __float2half_rn(S[i]);
                reinterpret_cast<uint16_t*>(state_buf)[s_off] = *reinterpret_cast<const uint16_t*>(&hh);
            } else {
                reinterpret_cast<float*>(state_buf)[s_off] = S[i] * scale;
            }
        }
    }
}

// Register-resident FP32 GDN prefill scan (`0` LDS, `0 B` scratch).
// Grid: `(v_heads * 4, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    float* __restrict__ state_f32,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const float* __restrict__ v_t_opt,
    int out_is_hb
) {
    gdn_scan_prefill_core<0>(qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_f32, out_m, k_heads, v_heads, B, v_t_opt, out_is_hb);
}

// Register-resident FP16-state GDN prefill scan (`0` LDS, `0 B` scratch).
// Grid: `(v_heads * 8, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_f16state_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    __half* __restrict__ state_f16,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const float* __restrict__ v_t_opt,
    int out_is_hb
) {
    gdn_scan_prefill_core<1>(qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_f16, out_m, k_heads, v_heads, B, v_t_opt, out_is_hb);
}

// Register-resident BF16-state GDN prefill scan (`0` LDS, `0 B` scratch).
// Grid: `(v_heads * 4, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_bf16state_f32(
    const float* __restrict__ qkv_conv_m,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    uint16_t* __restrict__ state_bf16,
    float* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const float* __restrict__ v_t_opt,
    int out_is_hb
) {
    gdn_scan_prefill_core<2>(qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_bf16, out_m, k_heads, v_heads, B, v_t_opt, out_is_hb);
}

// Register-resident FP32/FP16/BF16-state / FP16-IO GDN prefill scan (`uint4` x4 k/q loads + r+1 prefetch + HW rcp).
template <int BlockThreads, int StateFmt = 0>
__device__ __forceinline__ void gdn_scan_prefill_f16io_impl(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    void* __restrict__ state_ptr,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    constexpr int WavesPerBlk = BlockThreads >> 5;
    constexpr int BlksPerHead = 16 / WavesPerBlk;
    constexpr int Shift = (BlksPerHead == 16) ? 4 : 2;
    const int h = static_cast<int>(blockIdx.x) >> Shift;
    const int blk = static_cast<int>(blockIdx.x) & (BlksPerHead - 1);
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sub = lane & 3;
    const int j = (blk * WavesPerBlk + wave) * 8 + (lane >> 2);
    if (h >= v_heads || B <= 0) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const size_t qk_head_base = static_cast<size_t>(kh) * B * 128 + static_cast<size_t>(sub) * 32;
    const size_t v_head_off = 2ull * qk_dim + static_cast<size_t>(h) * 128 + j;
    const size_t state_head_base = (static_cast<size_t>(h) * 128 + static_cast<size_t>(sub) * 32) * 128 + j;
    const uint16_t* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv_conv_m);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm);
    const uint16_t* vt_u16 = reinterpret_cast<const uint16_t*>(v_t_opt);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);

    float S[32];
    if constexpr (StateFmt == 2) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_ptr) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            unpack_bf16x8(oct_in[static_cast<size_t>(q) * 128], &S[q * 8]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if constexpr (StateFmt == 1) {
                const uint16_t* st_u16 = reinterpret_cast<const uint16_t*>(state_ptr);
                S[i] = f16_bits_to_f32(st_u16[state_head_base + static_cast<size_t>(i) * 128]);
            } else {
                const float* st_f32 = reinterpret_cast<const float*>(state_ptr);
                S[i] = st_f32[state_head_base + static_cast<size_t>(i) * 128];
            }
        }
    }

    auto load_row_inputs = [&](int r, uint4 (&ku)[4], uint4 (&qu)[4], float& v, float& decay, float& beta) {
        const size_t row_qk_off = qk_head_base + static_cast<size_t>(r) * 128;
        const uint4* kp4 = reinterpret_cast<const uint4*>(kn_u16 + row_qk_off);
        const uint4* qp4 = reinterpret_cast<const uint4*>(qn_u16 + row_qk_off);
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            ku[bi] = kp4[bi];
            qu[bi] = qp4[bi];
        }
        v = f16_bits_to_f32(
            vt_u16
                ? vt_u16[(static_cast<size_t>(h) * B + r) * 128 + j]
                : qkv_u16[static_cast<size_t>(r) * qkv_stride + v_head_off]
        );
        decay = g_decay[static_cast<size_t>(h) * B + r];
        beta = beta_arr[static_cast<size_t>(h) * B + r];
    };

    uint4 cur_ku[4], cur_qu[4];
    float cur_v = 0.0f, cur_decay = 1.0f, cur_beta = 0.0f;
    load_row_inputs(0, cur_ku, cur_qu, cur_v, cur_decay, cur_beta);

    float scale = 1.0f;
#pragma nounroll
    for (int r = 0; r < B; ++r) {
        uint4 nxt_ku[4], nxt_qu[4];
        float nxt_v = 0.0f, nxt_decay = 1.0f, nxt_beta = 0.0f;
        if (r + 1 < B) {
            load_row_inputs(r + 1, nxt_ku, nxt_qu, nxt_v, nxt_decay, nxt_beta);
        }

        const float next_scale = scale * cur_decay;
        if (next_scale < 0x1p-20f) {
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] *= scale;
            scale = cur_decay;
            if (scale < 0x1p-20f) {
#pragma unroll
                for (int i = 0; i < 32; ++i) S[i] *= scale;
                scale = 1.0f;
            }
        } else {
            scale = next_scale;
        }

        const __half2* kh2 = reinterpret_cast<const __half2*>(cur_ku);
        float kv[32];
        float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 16; ++bi) {
            const float k0 = __low2float(kh2[bi]);
            const float k1 = __high2float(kh2[bi]);
            kv[2 * bi + 0] = k0;
            kv[2 * bi + 1] = k1;
            m0 = __builtin_fmaf(S[2 * bi + 0], k0, m0);
            m1 = __builtin_fmaf(S[2 * bi + 1], k1, m1);
        }
        float mem = m0 + m1;
        mem += __shfl_xor(mem, 1, 32);
        mem += __shfl_xor(mem, 2, 32);
        const float delta = cur_beta * (cur_v - mem * scale);
        const float d_scaled = delta * __builtin_amdgcn_rcpf(scale);

        const __half2* qh2 = reinterpret_cast<const __half2*>(cur_qu);
        float y0 = 0.0f, y1 = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 16; ++bi) {
            const float q0 = __low2float(qh2[bi]);
            const float q1 = __high2float(qh2[bi]);
            S[2 * bi + 0] = __builtin_fmaf(kv[2 * bi + 0], d_scaled, S[2 * bi + 0]);
            S[2 * bi + 1] = __builtin_fmaf(kv[2 * bi + 1], d_scaled, S[2 * bi + 1]);
            y0 = __builtin_fmaf(S[2 * bi + 0], q0, y0);
            y1 = __builtin_fmaf(S[2 * bi + 1], q1, y1);
        }
        float y = y0 + y1;
        y += __shfl_xor(y, 1, 32);
        y += __shfl_xor(y, 2, 32);
        if (sub == 0) {
            const size_t out_off = out_is_hb
                ? ((static_cast<size_t>(h) * B + r) * 128 + j)
                : ((static_cast<size_t>(r) * v_heads + h) * 128 + j);
            const __half yh = __float2half_rn(y * scale);
            out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&yh);
        }
        if (ckpt_state_opt && ckpt_len > 0 && r == ckpt_len - 1) {
            if constexpr (StateFmt == 2) {
                uint4* ck_oct = reinterpret_cast<uint4*>(ckpt_state_opt) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float tmp[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) tmp[e] = S[q * 8 + e] * scale;
                    ck_oct[static_cast<size_t>(q) * 128] = pack_bf16x8(tmp);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    if constexpr (StateFmt == 1) {
                        uint16_t* ck_u16 = reinterpret_cast<uint16_t*>(ckpt_state_opt);
                        const __half sh = __float2half_rn(S[i] * scale);
                        ck_u16[state_head_base + static_cast<size_t>(i) * 128] = *reinterpret_cast<const uint16_t*>(&sh);
                    } else {
                        float* ck_f32 = reinterpret_cast<float*>(ckpt_state_opt);
                        ck_f32[state_head_base + static_cast<size_t>(i) * 128] = S[i] * scale;
                    }
                }
            }
        }

        if (r + 1 < B) {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                cur_ku[bi] = nxt_ku[bi];
                cur_qu[bi] = nxt_qu[bi];
            }
            cur_v = nxt_v;
            cur_decay = nxt_decay;
            cur_beta = nxt_beta;
        }
    }

    if constexpr (StateFmt == 2) {
        uint4* oct_out = reinterpret_cast<uint4*>(state_ptr) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float tmp[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) tmp[e] = S[q * 8 + e] * scale;
            oct_out[static_cast<size_t>(q) * 128] = pack_bf16x8(tmp);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            if constexpr (StateFmt == 1) {
                uint16_t* st_u16 = reinterpret_cast<uint16_t*>(state_ptr);
                const __half sh = __float2half_rn(S[i] * scale);
                st_u16[state_head_base + static_cast<size_t>(i) * 128] = *reinterpret_cast<const uint16_t*>(&sh);
            } else {
                float* st_f32 = reinterpret_cast<float*>(state_ptr);
                st_f32[state_head_base + static_cast<size_t>(i) * 128] = S[i] * scale;
            }
        }
    }
}

// Grid: `(v_heads * 4, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_f16io_f32(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    float* __restrict__ state_f32,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    float* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_scan_prefill_f16io_impl<128, 0>(
        qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_f32, out_m,
        k_heads, v_heads, B, v_t_opt, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

// FP16-state + FP16-IO GDN prefill scan (keeps 16K prefill at full speed AND emits FP16 GDN state).
// Grid: `(v_heads * 4, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_f16io_f16state_f32(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    void* __restrict__ state_f16,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_scan_prefill_f16io_impl<128, 1>(
        qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_f16, out_m,
        k_heads, v_heads, B, v_t_opt, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

// BF16-state + FP16-IO GDN prefill scan (zero overflow/underflow + 2x smaller GDN state & checkpoints).
// Grid: `(v_heads * 4, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_f16io_bf16state_f32(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    void* __restrict__ state_bf16,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_scan_prefill_f16io_impl<128, 2>(
        qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_bf16, out_m,
        k_heads, v_heads, B, v_t_opt, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

// 1-wave-per-block variant (`512` blocks x `32` threads) to remove 40-CU tail imbalance.
// Grid: `(v_heads * 16, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ __launch_bounds__(32, 12)
void gdn_scan_prefill_f16io_w32_k(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    float* __restrict__ state_f32,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    float* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_scan_prefill_f16io_impl<32>(
        qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_f32, out_m,
        k_heads, v_heads, B, v_t_opt, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

// Dual-issue FP32-QK / FP16-VO GDN prefill scan (FP32 float4 Q/K avoids v_fma_mix_f32 -> pairs into v_dual_fmac_f32, 0 B scratch).
// Grid: `(v_heads * 4, 1, 1)`, Block: `(128, 1, 1)`.
extern "C" __global__ __launch_bounds__(128, 6)
void gdn_scan_prefill_f32qk_f16vo_k(
    const __half* __restrict__ qkv_conv_m,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    float* __restrict__ state_f32,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    float* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int blk = static_cast<int>(blockIdx.x) & 3;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 3;
    const int j = blk * 32 + wave * 8 + (lane >> 2);
    if (h >= v_heads || B <= 0) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const size_t qk_head_base = static_cast<size_t>(kh) * B * 128 + static_cast<size_t>(sub) * 32;
    const size_t v_head_off = 2ull * qk_dim + static_cast<size_t>(h) * 128 + j;
    const size_t state_head_base = (static_cast<size_t>(h) * 128 + static_cast<size_t>(sub) * 32) * 128 + j;
    const uint16_t* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv_conv_m);
    const uint16_t* vt_u16 = reinterpret_cast<const uint16_t*>(v_t_opt);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);

    float S[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        S[i] = state_f32[state_head_base + static_cast<size_t>(i) * 128];
    }

    float scale = 1.0f;
#pragma nounroll
    for (int r = 0; r < B; ++r) {
        const size_t row_qk_off = qk_head_base + static_cast<size_t>(r) * 128;
        const float4* kp = reinterpret_cast<const float4*>(k_norm + row_qk_off);
        const float4* qp = reinterpret_cast<const float4*>(q_norm + row_qk_off);
        const float v = f16_bits_to_f32(
            vt_u16
                ? vt_u16[(static_cast<size_t>(h) * B + r) * 128 + j]
                : qkv_u16[static_cast<size_t>(r) * qkv_stride + v_head_off]
        );
        const float decay = g_decay[static_cast<size_t>(h) * B + r];
        const float beta = beta_arr[static_cast<size_t>(h) * B + r];

        const float4 kv[8] = {kp[0], kp[1], kp[2], kp[3], kp[4], kp[5], kp[6], kp[7]};

        const float next_scale = scale * decay;
        if (next_scale < 0x1p-20f) {
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] *= scale;
            scale = decay;
            if (scale < 0x1p-20f) {
#pragma unroll
                for (int i = 0; i < 32; ++i) S[i] *= scale;
                scale = 1.0f;
            }
        } else {
            scale = next_scale;
        }

        float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int b4 = bi * 4;
            m0 = __builtin_fmaf(S[b4 + 0], kv[bi].x, m0);
            m1 = __builtin_fmaf(S[b4 + 1], kv[bi].y, m1);
            m2 = __builtin_fmaf(S[b4 + 2], kv[bi].z, m2);
            m3 = __builtin_fmaf(S[b4 + 3], kv[bi].w, m3);
        }
        float mem = (m0 + m1) + (m2 + m3);
        mem += __shfl_xor(mem, 1, 32);
        mem += __shfl_xor(mem, 2, 32);
        const float delta = beta * (v - mem * scale);
        const float d_scaled = delta * __builtin_amdgcn_rcpf(scale);

        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const float4 qv = qp[bi];
            const int b4 = bi * 4;
            S[b4 + 0] = __builtin_fmaf(kv[bi].x, d_scaled, S[b4 + 0]);
            S[b4 + 1] = __builtin_fmaf(kv[bi].y, d_scaled, S[b4 + 1]);
            S[b4 + 2] = __builtin_fmaf(kv[bi].z, d_scaled, S[b4 + 2]);
            S[b4 + 3] = __builtin_fmaf(kv[bi].w, d_scaled, S[b4 + 3]);
            y0 = __builtin_fmaf(S[b4 + 0], qv.x, y0);
            y1 = __builtin_fmaf(S[b4 + 1], qv.y, y1);
            y2 = __builtin_fmaf(S[b4 + 2], qv.z, y2);
            y3 = __builtin_fmaf(S[b4 + 3], qv.w, y3);
        }
        float y = (y0 + y1) + (y2 + y3);
        y += __shfl_xor(y, 1, 32);
        y += __shfl_xor(y, 2, 32);
        if (sub == 0) {
            const size_t out_off = out_is_hb
                ? ((static_cast<size_t>(h) * B + r) * 128 + j)
                : ((static_cast<size_t>(r) * v_heads + h) * 128 + j);
            const __half yh = __float2half_rn(y * scale);
            out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&yh);
        }
        if (ckpt_state_opt && ckpt_len > 0 && r == ckpt_len - 1) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                ckpt_state_opt[state_head_base + static_cast<size_t>(i) * 128] = S[i] * scale;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 32; ++i) {
        state_f32[state_head_base + static_cast<size_t>(i) * 128] = S[i] * scale;
    }
}

// Zero-LDS zero-barrier 64-thread GDN prefill scan (`StateFmt`: 0 = F32, 2 = BF16 oct-packed).
template <int StateFmt>
__device__ __forceinline__ void gdn_scan_prefill_f16io_v2_impl(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    void* __restrict__ state_ptr,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    const int h = static_cast<int>(blockIdx.x) >> 3;
    const int blk = static_cast<int>(blockIdx.x) & 7;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 3;
    const int j = blk * 16 + wave * 8 + (lane >> 2);
    if (h >= v_heads || B <= 0) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const size_t qk_head_base = static_cast<size_t>(kh) * B * 128 + static_cast<size_t>(sub) * 32;
    const size_t v_head_off = 2ull * qk_dim + static_cast<size_t>(h) * 128 + j;
    const size_t state_head_base = (static_cast<size_t>(h) * 128 + static_cast<size_t>(sub) * 32) * 128 + j;
    const uint16_t* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv_conv_m);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm);
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm);
    const uint16_t* vt_u16 = reinterpret_cast<const uint16_t*>(v_t_opt);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);

    float S[32];
    if constexpr (StateFmt == 2) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_ptr) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            unpack_bf16x8(oct_in[static_cast<size_t>(q) * 128], &S[q * 8]);
        }
    } else {
        const float* state_f32 = reinterpret_cast<const float*>(state_ptr);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            S[i] = state_f32[state_head_base + static_cast<size_t>(i) * 128];
        }
    }

    auto load_row_inputs = [&](int r, uint4 (&ku)[4], uint4 (&qu)[4], float& v, float& decay, float& beta) {
        const size_t row_qk_off = qk_head_base + static_cast<size_t>(r) * 128;
        const uint4* kp4 = reinterpret_cast<const uint4*>(kn_u16 + row_qk_off);
        const uint4* qp4 = reinterpret_cast<const uint4*>(qn_u16 + row_qk_off);
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            ku[bi] = kp4[bi];
            qu[bi] = qp4[bi];
        }
        v = f16_bits_to_f32(
            vt_u16
                ? vt_u16[(static_cast<size_t>(h) * B + r) * 128 + j]
                : qkv_u16[static_cast<size_t>(r) * qkv_stride + v_head_off]
        );
        decay = g_decay[static_cast<size_t>(h) * B + r];
        beta = beta_arr[static_cast<size_t>(h) * B + r];
    };

    uint4 cur_ku[4], cur_qu[4];
    float cur_v = 0.0f, cur_decay = 1.0f, cur_beta = 0.0f;
    load_row_inputs(0, cur_ku, cur_qu, cur_v, cur_decay, cur_beta);

    float scale = 1.0f;
#pragma nounroll
    for (int r = 0; r < B; ++r) {
        uint4 nxt_ku[4], nxt_qu[4];
        float nxt_v = 0.0f, nxt_decay = 1.0f, nxt_beta = 0.0f;
        if (r + 1 < B) {
            load_row_inputs(r + 1, nxt_ku, nxt_qu, nxt_v, nxt_decay, nxt_beta);
        }

        const float next_scale = scale * cur_decay;
        if (next_scale < 0x1p-20f) {
#pragma unroll
            for (int i = 0; i < 32; ++i) S[i] *= scale;
            scale = cur_decay;
            if (scale < 0x1p-20f) {
#pragma unroll
                for (int i = 0; i < 32; ++i) S[i] *= scale;
                scale = 1.0f;
            }
        } else {
            scale = next_scale;
        }

        const __half2* kh2 = reinterpret_cast<const __half2*>(cur_ku);
        float kv[32];
        float m0 = 0.0f, m1 = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 16; ++bi) {
            const float k0 = __low2float(kh2[bi]);
            const float k1 = __high2float(kh2[bi]);
            kv[2 * bi + 0] = k0;
            kv[2 * bi + 1] = k1;
            m0 = __builtin_fmaf(S[2 * bi + 0], k0, m0);
            m1 = __builtin_fmaf(S[2 * bi + 1], k1, m1);
        }
        float mem = m0 + m1;
        mem += __shfl_xor(mem, 1, 32);
        mem += __shfl_xor(mem, 2, 32);
        const float delta = cur_beta * (cur_v - mem * scale);
        const float d_scaled = delta * __builtin_amdgcn_rcpf(scale);

        const __half2* qh2 = reinterpret_cast<const __half2*>(cur_qu);
        float y0 = 0.0f, y1 = 0.0f;
#pragma unroll
        for (int bi = 0; bi < 16; ++bi) {
            const float q0 = __low2float(qh2[bi]);
            const float q1 = __high2float(qh2[bi]);
            S[2 * bi + 0] = __builtin_fmaf(kv[2 * bi + 0], d_scaled, S[2 * bi + 0]);
            S[2 * bi + 1] = __builtin_fmaf(kv[2 * bi + 1], d_scaled, S[2 * bi + 1]);
            y0 = __builtin_fmaf(S[2 * bi + 0], q0, y0);
            y1 = __builtin_fmaf(S[2 * bi + 1], q1, y1);
        }
        float y = y0 + y1;
        y += __shfl_xor(y, 1, 32);
        y += __shfl_xor(y, 2, 32);
        if (sub == 0) {
            const size_t out_off = out_is_hb
                ? ((static_cast<size_t>(h) * B + r) * 128 + j)
                : ((static_cast<size_t>(r) * v_heads + h) * 128 + j);
            const __half yh = __float2half_rn(y * scale);
            out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&yh);
        }
        if (ckpt_state_opt && ckpt_len > 0 && r == ckpt_len - 1) {
            if constexpr (StateFmt == 2) {
                uint4* ck_oct = reinterpret_cast<uint4*>(ckpt_state_opt) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float tmp[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) tmp[e] = S[q * 8 + e] * scale;
                    ck_oct[static_cast<size_t>(q) * 128] = pack_bf16x8(tmp);
                }
            } else {
                float* ck_f32 = reinterpret_cast<float*>(ckpt_state_opt);
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    ck_f32[state_head_base + static_cast<size_t>(i) * 128] = S[i] * scale;
                }
            }
        }

        if (r + 1 < B) {
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                cur_ku[bi] = nxt_ku[bi];
                cur_qu[bi] = nxt_qu[bi];
            }
            cur_v = nxt_v;
            cur_decay = nxt_decay;
            cur_beta = nxt_beta;
        }
    }

    if constexpr (StateFmt == 2) {
        uint4* oct_out = reinterpret_cast<uint4*>(state_ptr) + (static_cast<size_t>(h) * 16 + sub * 4) * 128 + j;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float tmp[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) tmp[e] = S[q * 8 + e] * scale;
            oct_out[static_cast<size_t>(q) * 128] = pack_bf16x8(tmp);
        }
    } else {
        float* state_f32 = reinterpret_cast<float*>(state_ptr);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            state_f32[state_head_base + static_cast<size_t>(i) * 128] = S[i] * scale;
        }
    }
}

// Grid: `(v_heads * 8, 1, 1)`, Block: `(64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64, 8)
void gdn_scan_prefill_f16io_v2_k(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    float* __restrict__ state_f32,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    float* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_scan_prefill_f16io_v2_impl<0>(
        qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_f32, out_m,
        k_heads, v_heads, B, v_t_opt, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

// BF16-state zero-LDS GDN prefill scan v2. Grid: `(v_heads * 8, 1, 1)`, Block: `(64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64, 8)
void gdn_scan_prefill_f16io_v2_bf16state_k(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    void* __restrict__ state_bf16,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_scan_prefill_f16io_v2_impl<2>(
        qkv_conv_m, q_norm, k_norm, g_decay, beta_arr, state_bf16, out_m,
        k_heads, v_heads, B, v_t_opt, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

__device__ __forceinline__ f16x16 gdn_load_swiz128_lds(const uint16_t (*mat)[128], int row, int k_off) {
    const int sw = (row & 7) << 3;
    const uint4 lo = *reinterpret_cast<const uint4*>(&mat[row][k_off ^ sw]);
    const uint4 hi = *reinterpret_cast<const uint4*>(&mat[row][(k_off + 8) ^ sw]);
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

__device__ __forceinline__ f16x16 gdn_load_swiz16_lds(const uint16_t (*mat)[16], int row) {
    const int sw = ((row >> 2) & 1) << 3;
    const uint4 lo = *reinterpret_cast<const uint4*>(&mat[row][0 ^ sw]);
    const uint4 hi = *reinterpret_cast<const uint4*>(&mat[row][8 ^ sw]);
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

__device__ __forceinline__ f16x16 gdn_pack_s_tile_inv(const f32x8& st, int half_lane, float inv) {
    uint32_t p[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const __half2 h2 = __halves2half2(
            __float2half_rn(st[2 * m + 0] * inv),
            __float2half_rn(st[2 * m + 1] * inv)
        );
        p[m] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    f16x16 out;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t q = __shfl_xor(p[m], 16, 32);
        const uint32_t ev = half_lane ? q : p[m];
        const uint32_t od = half_lane ? p[m] : q;
        const uint16_t e0 = static_cast<uint16_t>(ev & 0xFFFFu);
        const uint16_t o0 = static_cast<uint16_t>(od & 0xFFFFu);
        const uint16_t e1 = static_cast<uint16_t>(ev >> 16);
        const uint16_t o1 = static_cast<uint16_t>(od >> 16);
        out[4 * m + 0] = *reinterpret_cast<const _Float16*>(&e0);
        out[4 * m + 1] = *reinterpret_cast<const _Float16*>(&o0);
        out[4 * m + 2] = *reinterpret_cast<const _Float16*>(&e1);
        out[4 * m + 3] = *reinterpret_cast<const _Float16*>(&o1);
    }
    return out;
}

__device__ __forceinline__ f16x16 gdn_pack_s_tile(const f32x8& st, int half_lane, float& out_scale) {
    float mx = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        mx = fmaxf(mx, fabsf(st[e]));
    }
    mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
    out_scale = mx;
    const float inv = (mx > 1e-30f) ? (1.0f / mx) : 0.0f;
    return gdn_pack_s_tile_inv(st, half_lane, inv);
}

// Fused zero-intermediate-DRAM C=16 2-wave (64-thread) full-K WMMA GDN prefill scan (`0 B` scratch, 5 blocks/CU -> 192 blocks in 1 wave, 4 barriers/chunk).
// Grid: `(v_heads * 4, 1, 1)`, Block: `(64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64, 5)
void gdn_scan_wmma16_f16io_f32(
    const __half* __restrict__ qkv_conv_m,
    const __half* __restrict__ q_norm,
    const __half* __restrict__ k_norm,
    const float* __restrict__ g_decay,
    const float* __restrict__ beta_arr,
    float* __restrict__ state_f32,
    __half* __restrict__ out_m,
    int k_heads,
    int v_heads,
    int B,
    const __half* __restrict__ v_t_opt,
    int out_is_hb,
    float* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    __shared__ alignas(16) uint16_t s_k[16][128];     // 4,096 B (swiz128)
    __shared__ union {
        alignas(16) uint16_t q[16][128];              // 4,096 B (swiz128)
        alignas(16) uint16_t kdec_t[128][16];         // 4,096 B (swiz16)
    } u_qk;
    __shared__ alignas(16) float s_T[16][16];         // 1,024 B
    __shared__ alignas(16) float s_P[16][16];         // 1,024 B
    __shared__ alignas(16) float s_w[2][16][16];      // 2,048 B
    __shared__ double s_G[16];                        //   128 B
    __shared__ float s_expG[16];                      //    64 B
    __shared__ float s_beta[16];                      //    64 B
    __shared__ float s_kdec[16];                      //    64 B
    __shared__ float s_glast;                         //     4 B

    const int h = static_cast<int>(blockIdx.x) >> 2;
    const int blk = static_cast<int>(blockIdx.x) & 3;
    if (h >= v_heads || B <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int j0 = blk * 32;
    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;

    const uint16_t* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv_conv_m);
    const uint16_t* qn_u16 = reinterpret_cast<const uint16_t*>(q_norm) + static_cast<size_t>(kh) * B * 128;
    const uint16_t* kn_u16 = reinterpret_cast<const uint16_t*>(k_norm) + static_cast<size_t>(kh) * B * 128;
    const uint16_t* vt_u16 = reinterpret_cast<const uint16_t*>(v_t_opt);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);
    const int v_col = j0 + wave * 16 + r16;
    const size_t state_head_off = static_cast<size_t>(h) * 128 * 128 + static_cast<size_t>(v_col);
    const size_t v_step = static_cast<size_t>(vt_u16 ? 128 : qkv_stride) * 2;
    const size_t o_step = static_cast<size_t>(out_is_hb ? 128 : (v_heads * 128)) * 2;

    f32x8 S[8];
    {
        const float* sp = state_f32 + state_head_off + static_cast<size_t>(half_lane) * 128;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                S[kt][e] = *sp;
                sp += 256;
            }
        }
    }

    const int r_ld0 = tid >> 4;        // 0..3
    const int c8_ld = (tid & 15) << 3; // 0..120

#pragma nounroll
    for (int t0 = 0; t0 < B;) {
        int len = ((B - t0) < 16) ? (B - t0) : 16;
        if (ckpt_state_opt && ckpt_len > t0 && ckpt_len < t0 + len) {
            len = ckpt_len - t0;
        }

        // Stage 0: 64 threads load K, Q, g, beta.
#pragma nounroll
        for (int p = 0; p < 4; ++p) {
            const int r = r_ld0 + p * 4;
            const int c_sw = c8_ld ^ ((r & 7) << 3);
            uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
            uint4 qv4 = make_uint4(0u, 0u, 0u, 0u);
            if (r < len) {
                const size_t off = static_cast<size_t>(t0 + r) * 128 + c8_ld;
                kv4 = *reinterpret_cast<const uint4*>(kn_u16 + off);
                qv4 = *reinterpret_cast<const uint4*>(qn_u16 + off);
            }
            *reinterpret_cast<uint4*>(&s_k[r][c_sw]) = kv4;
            *reinterpret_cast<uint4*>(&u_qk.q[r][c_sw]) = qv4;
        }
        if (tid < 16) {
            if (tid < len) {
                const float g_val = g_decay[static_cast<size_t>(h) * B + t0 + tid];
                s_beta[tid] = beta_arr[static_cast<size_t>(h) * B + t0 + tid];
                s_G[tid] = (g_val > 1e-30f) ? static_cast<double>(logf(g_val)) : -100.0;
            } else {
                s_beta[tid] = 0.0f;
                s_G[tid] = 0.0;
            }
        }
        lds_sync();

        if (tid == 0) {
            double cum = 0.0;
            for (int i = 0; i < len; ++i) {
                cum += s_G[i];
                s_G[i] = cum;
            }
            const double glast = s_G[len - 1];
            s_glast = expf(static_cast<float>(glast));
            for (int i = 0; i < 16; ++i) {
                if (i < len) {
                    s_expG[i] = expf(static_cast<float>(s_G[i]));
                    s_kdec[i] = expf(static_cast<float>(glast - s_G[i]));
                } else {
                    s_expG[i] = 0.0f;
                    s_kdec[i] = 0.0f;
                }
            }
        }

        // Stage 1: Non-unrolled K@K^T / Q@K^T first (0 S reads), then direct-accumulated K@S + Q@S.
        f32x8 dot_part = {}, ms = {}, qs = {};
#pragma nounroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_off = kt * 16;
            const f16x16 kf = gdn_load_swiz128_lds(s_k, r16, k_off);
            const f16x16 af = (wave == 0) ? kf : gdn_load_swiz128_lds(u_qk.q, r16, k_off);
#if defined(__AMDGCN__)
            dot_part = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, kf, dot_part);
#endif
        }

        float s_sc = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_sc = fmaxf(s_sc, fabsf(S[kt][e]));
            }
        }
        s_sc = fmaxf(s_sc, __shfl_xor(s_sc, 16, 32));
        const float s_inv = (s_sc > 1e-30f) ? (1.0f / s_sc) : 0.0f;

#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_off = kt * 16;
            const f16x16 kf = gdn_load_swiz128_lds(s_k, r16, k_off);
            const f16x16 qf = gdn_load_swiz128_lds(u_qk.q, r16, k_off);
            const f16x16 sf = gdn_pack_s_tile_inv(S[kt], half_lane, s_inv);
#if defined(__AMDGCN__)
            ms = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, sf, ms);
            qs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, sf, qs);
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            ms[e] *= s_sc;
            qs[e] *= s_sc;
        }
        lds_sync();

        // Stage 2a: wave 0 builds T=(I+A)^{-1} -> s_T, wave 1 builds P -> s_P, both transpose s_k -> kdec_t.
        if (wave == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 2 * e + half_lane;
                s_w[0][row][r16] = (row > r16 && row < len)
                    ? (s_beta[row] * expf(static_cast<float>(s_G[row] - s_G[r16])) * dot_part[e])
                    : 0.0f;
            }
            wave_sync();
            if (lane < 16) {
                const int c = lane;
                for (int i = 0; i < c; ++i) s_T[i][c] = 0.0f;
                s_T[c][c] = (c < len) ? 1.0f : 0.0f;
#pragma nounroll
                for (int i = c + 1; i < 16; ++i) {
                    float acc = 0.0f;
                    if (i < len) {
                        acc = -s_w[0][i][c];
                        for (int k = c + 1; k < i; ++k) {
                            acc = __builtin_fmaf(-s_w[0][i][k], s_T[k][c], acc);
                        }
                    }
                    s_T[i][c] = acc;
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 2 * e + half_lane;
                s_P[row][r16] = (row >= r16 && row < len)
                    ? (expf(static_cast<float>(s_G[row] - s_G[r16])) * dot_part[e])
                    : 0.0f;
            }
        }

        {
#pragma nounroll
            for (int p = 0; p < 2; ++p) {
                const int k_col = p * 64 + tid;
                const int sw_k = ((k_col >> 2) & 1) << 3;
#pragma nounroll
                for (int t = 0; t < 16; ++t) {
                    u_qk.kdec_t[k_col][t ^ sw_k] = s_k[t][k_col ^ ((t & 7) << 3)];
                }
            }
        }
        lds_sync();

        // Stage 2b + Stage 3 (100% wave-local): R -> U -> O, then S = exp(G_last)*S + K_dec^T @ U.
        {
            const uint16_t* v_ptr = (vt_u16
                ? (vt_u16 + (static_cast<size_t>(h) * B + t0 + half_lane) * 128)
                : (qkv_u16 + static_cast<size_t>(t0 + half_lane) * qkv_stride + 2ull * qk_dim + static_cast<size_t>(h) * 128)) + v_col;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 2 * e + half_lane;
                float r_val = 0.0f;
                if (row < len) {
                    const float v_f = f16_bits_to_f32(*v_ptr);
                    r_val = s_beta[row] * (v_f - s_expG[row] * ms[e]);
                }
                s_w[wave][row][r16] = r_val;
                v_ptr += v_step;
            }
        }
        wave_sync();

        f32x8 u_vec = {};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = 2 * e + half_lane;
            float acc = s_w[wave][row][r16];
#pragma nounroll
            for (int j = 0; j < row; ++j) {
                acc = __builtin_fmaf(s_T[row][j], s_w[wave][j][r16], acc);
            }
            u_vec[e] = (row < len) ? acc : 0.0f;
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        wave_sync();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_w[wave][2 * e + half_lane][r16] = u_vec[e];
        }
        wave_sync();

        {
            uint16_t* o_ptr = out_u16 + (out_is_hb
                ? ((static_cast<size_t>(h) * B + t0 + half_lane) * 128)
                : ((static_cast<size_t>(t0 + half_lane) * v_heads + h) * 128)) + v_col;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = 2 * e + half_lane;
                if (row < len) {
                    float acc = s_expG[row] * qs[e];
#pragma nounroll
                    for (int j = 0; j <= row; ++j) {
                        acc = __builtin_fmaf(s_P[row][j], s_w[wave][j][r16], acc);
                    }
                    const __half oh = __float2half_rn(acc);
                    *o_ptr = *reinterpret_cast<const uint16_t*>(&oh);
                }
                o_ptr += o_step;
#if defined(__AMDGCN__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            u_vec[e] *= s_kdec[2 * e + half_lane];
        }
        float u_sc = 0.0f;
        const f16x16 bu = gdn_pack_s_tile(u_vec, half_lane, u_sc);
        const float gl = s_glast;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const f16x16 ak = gdn_load_swiz16_lds(u_qk.kdec_t, kt * 16 + r16);
            f32x8 upd = {};
#if defined(__AMDGCN__)
            upd = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak, bu, upd);
            __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                S[kt][e] = __builtin_fmaf(S[kt][e], gl, upd[e] * u_sc);
            }
#if defined(__AMDGCN__)
            __builtin_amdgcn_sched_barrier(0);
#endif
        }

        t0 += len;
        if (ckpt_state_opt && ckpt_len > 0 && t0 == ckpt_len) {
            float* ckp = ckpt_state_opt + state_head_off + static_cast<size_t>(half_lane) * 128;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    *ckp = S[kt][e];
                    ckp += 256;
                }
            }
        }
        lds_sync();
    }

    {
        float* sp = state_f32 + state_head_off + static_cast<size_t>(half_lane) * 128;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                *sp = S[kt][e];
                sp += 256;
            }
        }
    }
}

// Native FP16 C=64 Chunked-WY GDN Prep: FP16 inputs/outputs + 1x F16 WMMA Q@K^T, K@K^T, T@K_norm, T@V + exact FP32 (I+A)^{-1}.
// Grid: `(B.div_ceil(64), v_heads, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256)
void gdn_wy_prep_f16_k(
    const __half* __restrict__ qkv_conv,
    const float* __restrict__ ab_part,
    const uint16_t* __restrict__ a_log_bf16,
    const uint16_t* __restrict__ dt_bias_bf16,
    __half* __restrict__ W_out,
    __half* __restrict__ U_out,
    __half* __restrict__ K_scaled_out,
    __half* __restrict__ Q_scaled_out,
    __half* __restrict__ M_attn_out,
    float* __restrict__ G_last_out,
    int B,
    int k_heads,
    int v_heads,
    int ab_split_k,
    float eps
) {
    __shared__ union {
        struct {
            alignas(16) uint16_t a[64][136]; // 17,408 B (Q_norm f16)
            alignas(16) uint16_t b[64][136]; // 17,408 B (K_norm f16)
        } wm; // 34,816 B
        struct {
            alignas(16) uint16_t t[64][72];   //  9,216 B (scaled T f16)
            alignas(16) uint16_t bt[128][72]; // 18,432 B (transposed W_raw or U_raw f16)
        } p3; // 27,648 B
    } u;
    __shared__ float s_mat[64][65];  // 16,640 B (strict-lower A -> unit-lower T in FP32)
    __shared__ double s_G[64];
    __shared__ float s_beta[64];
    __shared__ float s_bexpG[64];
    __shared__ float s_t_sc[64];

    const int chunk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int num_chunks = static_cast<int>(gridDim.x);
    if (h >= v_heads) return;

    const int t0 = chunk * 64;
    const int len = ((B - t0) < 64) ? (B - t0) : 64;
    if (len <= 0) return;

    const int kh = h / (v_heads / k_heads);
    const int qk_dim = k_heads * 128;
    const int qkv_stride = 2 * qk_dim + v_heads * 128;
    const int ab_stride = 2 * v_heads;
    const float a_exp = expf(bf16_to_f32(a_log_bf16[h]));
    const float dt_b = bf16_to_f32(dt_bias_bf16[h]);

    const size_t chunk_head = static_cast<size_t>(h) * num_chunks + chunk;
    uint16_t* w_dst = reinterpret_cast<uint16_t*>(W_out) + chunk_head * (64 * 128);
    uint16_t* u_dst = reinterpret_cast<uint16_t*>(U_out) + chunk_head * (64 * 128);
    uint16_t* ks_dst = reinterpret_cast<uint16_t*>(K_scaled_out) + chunk_head * (64 * 128);
    uint16_t* qs_dst = reinterpret_cast<uint16_t*>(Q_scaled_out) + chunk_head * (64 * 128);
    uint16_t* ma_dst = reinterpret_cast<uint16_t*>(M_attn_out) + chunk_head * (64 * 64);
    const uint16_t* qkv_u16 = reinterpret_cast<const uint16_t*>(qkv_conv);

    if (tid < len) {
        const int t = t0 + tid;
        float a_val = 0.0f, b_val = 0.0f;
        const float* ab_t = ab_part + static_cast<size_t>(t) * ab_split_k * ab_stride;
        for (int sp = 0; sp < ab_split_k; ++sp) {
            a_val += ab_t[static_cast<size_t>(sp) * ab_stride + h];
            b_val += ab_t[static_cast<size_t>(sp) * ab_stride + v_heads + h];
        }
        const float ax = a_val + dt_b;
        const float sp_val = (ax > 20.0f) ? ax : log1pf(expf(ax));
        s_G[tid] = static_cast<double>(-a_exp * sp_val);
        s_beta[tid] = 1.0f / (1.0f + expf(-b_val));
    }
    __syncthreads();

    if (tid == 0) {
        double g_cum = 0.0;
        for (int i = 0; i < len; ++i) {
            g_cum += s_G[i];
            s_G[i] = g_cum;
            s_bexpG[i] = s_beta[i] * expf(static_cast<float>(g_cum));
        }
        G_last_out[chunk_head] = expf(static_cast<float>(s_G[len - 1]));
    }
    __syncthreads();

    const double G_last = s_G[len - 1];
    auto f4_to_u2 = [](float x, float y, float z, float w) -> uint2 {
        const __half2 h01 = __halves2half2(__float2half_rn(x), __float2half_rn(y));
        const __half2 h23 = __halves2half2(__float2half_rn(z), __float2half_rn(w));
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    };

    // Pass 1: L2-normalize FP16 Q/K, write FP16 Q_scaled/K_scaled, stash K_norm into W_out, load Q_norm/K_norm to LDS.
    for (int i = wave; i < 64; i += 8) {
        const int c4 = lane * 4;
        if (i < len) {
            const uint16_t* qkv = qkv_u16 + static_cast<size_t>(t0 + i) * qkv_stride;
            const uint2 qu = *reinterpret_cast<const uint2*>(qkv + static_cast<size_t>(kh) * 128 + c4);
            const uint2 ku = *reinterpret_cast<const uint2*>(qkv + qk_dim + static_cast<size_t>(kh) * 128 + c4);
            const float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&qu.x));
            const float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&qu.y));
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));

            const float q_sq = wave_sum_f32(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
            const float k_sq = wave_sum_f32(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float iq = rsqrtf(q_sq + eps);
            const float ik = rsqrtf(k_sq + eps);
            const float4 qn = make_float4(q01.x * iq, q01.y * iq, q23.x * iq, q23.y * iq);
            const float4 kn = make_float4(k01.x * ik, k01.y * ik, k23.x * ik, k23.y * ik);

            const double gi = s_G[i];
            const float qsc = expf(static_cast<float>(gi));
            const float ksc = expf(static_cast<float>(G_last - gi));
            *reinterpret_cast<uint2*>(qs_dst + static_cast<size_t>(i) * 128 + c4) =
                f4_to_u2(qsc * qn.x, qsc * qn.y, qsc * qn.z, qsc * qn.w);
            *reinterpret_cast<uint2*>(ks_dst + static_cast<size_t>(i) * 128 + c4) =
                f4_to_u2(ksc * kn.x, ksc * kn.y, ksc * kn.z, ksc * kn.w);
            const uint2 qn_u2 = f4_to_u2(qn.x, qn.y, qn.z, qn.w);
            const uint2 kn_u2 = f4_to_u2(kn.x, kn.y, kn.z, kn.w);
            *reinterpret_cast<uint2*>(w_dst + static_cast<size_t>(i) * 128 + c4) = kn_u2;
            *reinterpret_cast<uint2*>(&u.wm.a[i][c4]) = qn_u2;
            *reinterpret_cast<uint2*>(&u.wm.b[i][c4]) = kn_u2;
        } else {
            *reinterpret_cast<uint2*>(&u.wm.a[i][c4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&u.wm.b[i][c4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // Pass 2: Single-pass 1x FP16 WMMA Q@K^T & K@K^T.
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

    f32x8 qk[2] = {}, kk[2] = {};
    for (int kt = 0; kt < 8; ++kt) {
        const int ks = kt * 16;
        const f16x16 qf = load_f16x16_lds(&u.wm.a[w_m * 16 + r16][ks]);
        const f16x16 krf = load_f16x16_lds(&u.wm.b[w_m * 16 + r16][ks]);
        const f16x16 kcf0 = load_f16x16_lds(&u.wm.b[w_n * 32 + r16][ks]);
        const f16x16 kcf1 = load_f16x16_lds(&u.wm.b[w_n * 32 + 16 + r16][ks]);
#if defined(__AMDGCN__)
        qk[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kcf0, qk[0]);
        qk[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kcf1, qk[1]);
        kk[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(krf, kcf0, kk[0]);
        kk[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(krf, kcf1, kk[1]);
#endif
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = w_n * 32 + nt * 16 + n_in16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = w_m * 16 + 2 * e + half_lane;
            float m_val = 0.0f;
            float a_val = 0.0f;
            if (row < len && col <= row) {
                const float dec = expf(static_cast<float>(s_G[row] - s_G[col]));
                m_val = dec * qk[nt][e];
                if (col < row) {
                    a_val = s_beta[row] * dec * kk[nt][e];
                }
            }
            const __half mh = __float2half_rn(m_val);
            ma_dst[static_cast<size_t>(row) * 64 + col] = *reinterpret_cast<const uint16_t*>(&mh);
            s_mat[row][col] = a_val;
        }
    }
    __syncthreads();

    // Parallel block-recursive inversion T = (I + A)^{-1} in FP32.
    {
        const int blk = tid >> 4;
        const int c_loc = tid & 15;
        const int rc = blk * 16;
        for (int i = 1; i < 16; ++i) {
            float t_val = 0.0f;
            if (tid < 64 && c_loc < i && rc + i < len) {
                float sum = -s_mat[rc + i][rc + c_loc];
                for (int m = c_loc + 1; m < i; ++m) {
                    sum = __builtin_fmaf(-s_mat[rc + i][rc + m], s_mat[rc + m][rc + c_loc], sum);
                }
                t_val = sum;
            }
            __syncthreads();
            if (tid < 64 && c_loc < i && rc + i < len) {
                s_mat[rc + i][rc + c_loc] = t_val;
            }
            __syncthreads();
        }
    }
    {
        float p_val[2] = {};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            if (gr < len && gc < len) {
                float acc = s_mat[gr][gc];
                for (int k = c + 1; k < 16; ++k) {
                    acc = __builtin_fmaf(s_mat[gr][m_blk * 32 + k], s_mat[m_blk * 32 + k][gc], acc);
                }
                p_val[p] = acc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            if (gr < len && gc < len) s_mat[gr][gc] = p_val[p];
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            float l_val = 0.0f;
            if (gr < len && gc < len) {
                float acc = -s_mat[gr][gc];
                for (int k = 0; k < r; ++k) {
                    acc = __builtin_fmaf(-s_mat[gr][m_blk * 32 + 16 + k], s_mat[m_blk * 32 + 16 + k][gc], acc);
                }
                l_val = acc;
            }
            p_val[p] = l_val;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = tid + p * 256;
            const int m_blk = idx >> 8;
            const int r = (idx >> 4) & 15;
            const int c = idx & 15;
            const int gr = m_blk * 32 + 16 + r;
            const int gc = m_blk * 32 + c;
            if (gr < len && gc < len) s_mat[gr][gc] = p_val[p];
        }
        __syncthreads();
    }
    if (len > 32) {
        float p_val[4] = {};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gr = 32 + r;
            if (gr < len && c < 32) {
                float acc = s_mat[gr][c];
                for (int k = c + 1; k < 32; ++k) {
                    acc = __builtin_fmaf(s_mat[gr][k], s_mat[k][c], acc);
                }
                p_val[p] = acc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int gr = 32 + (idx >> 5);
            const int c = idx & 31;
            if (gr < len) s_mat[gr][c] = p_val[p];
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gr = 32 + r;
            float l_val = 0.0f;
            if (gr < len) {
                float acc = -s_mat[gr][c];
                for (int k = 0; k < r; ++k) {
                    acc = __builtin_fmaf(-s_mat[gr][32 + k], s_mat[32 + k][c], acc);
                }
                l_val = acc;
            }
            p_val[p] = l_val;
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int gr = 32 + (idx >> 5);
            const int c = idx & 31;
            if (gr < len) s_mat[gr][c] = p_val[p];
        }
        __syncthreads();
    }

    // Pass 3: Pack scaled T -> u.p3.t[64][72], then 1x FP16 WMMA W = T @ W_raw and U = T @ U_raw.
    for (int r = wave; r < 64; r += 8) {
        const float v0 = (r < len && lane < r) ? s_mat[r][lane] : ((r < len && lane == r) ? 1.0f : 0.0f);
        const float v1 = (r < len && (lane + 32) < r) ? s_mat[r][lane + 32] : ((r < len && (lane + 32) == r) ? 1.0f : 0.0f);
        float rmax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, off, 32));
        const float sc = fmaxf(rmax * (1.0f / 1024.0f), 1e-12f);
        const float inv_sc = 1.0f / sc;
        if (lane == 0) s_t_sc[r] = sc;
        const __half h0 = __float2half_rn(v0 * inv_sc);
        const __half h1 = __float2half_rn(v1 * inv_sc);
        u.p3.t[r][lane] = *reinterpret_cast<const uint16_t*>(&h0);
        u.p3.t[r][lane + 32] = *reinterpret_cast<const uint16_t*>(&h1);
    }
    for (int j = wave; j < 64; j += 8) {
        const int c4 = lane * 4;
        if (j < len) {
            const uint2 ku = *reinterpret_cast<const uint2*>(w_dst + static_cast<size_t>(j) * 128 + c4);
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&ku.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&ku.y));
            const float sc = s_bexpG[j];
            const __half w0 = __float2half_rn(sc * k01.x);
            const __half w1 = __float2half_rn(sc * k01.y);
            const __half w2 = __float2half_rn(sc * k23.x);
            const __half w3 = __float2half_rn(sc * k23.y);
            u.p3.bt[c4 + 0][j] = *reinterpret_cast<const uint16_t*>(&w0);
            u.p3.bt[c4 + 1][j] = *reinterpret_cast<const uint16_t*>(&w1);
            u.p3.bt[c4 + 2][j] = *reinterpret_cast<const uint16_t*>(&w2);
            u.p3.bt[c4 + 3][j] = *reinterpret_cast<const uint16_t*>(&w3);
        } else {
            u.p3.bt[c4 + 0][j] = 0u;
            u.p3.bt[c4 + 1][j] = 0u;
            u.p3.bt[c4 + 2][j] = 0u;
            u.p3.bt[c4 + 3][j] = 0u;
        }
    }
    __syncthreads();

    {
        f32x8 acc[4] = {};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int ks = kt * 16;
            const f16x16 af = load_f16x16_lds(&u.p3.t[w_m * 16 + r16][ks]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const f16x16 bf = load_f16x16_lds(&u.p3.bt[w_n * 64 + nt * 16 + r16][ks]);
#if defined(__AMDGCN__)
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[nt]);
#endif
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = w_n * 64 + nt * 16 + n_in16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = w_m * 16 + 2 * e + half_lane;
                const __half wh = (row < len) ? __float2half_rn(acc[nt][e] * s_t_sc[row]) : __float2half_rn(0.0f);
                w_dst[static_cast<size_t>(row) * 128 + col] = *reinterpret_cast<const uint16_t*>(&wh);
            }
        }
    }
    __syncthreads();

    for (int j = wave; j < 64; j += 8) {
        const int c4 = lane * 4;
        if (j < len) {
            const uint2 vu = *reinterpret_cast<const uint2*>(
                qkv_u16 + static_cast<size_t>(t0 + j) * qkv_stride + 2 * qk_dim + static_cast<size_t>(h) * 128 + c4
            );
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vu.x));
            const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vu.y));
            const float sc = s_beta[j];
            const __half u0 = __float2half_rn(sc * v01.x);
            const __half u1 = __float2half_rn(sc * v01.y);
            const __half u2 = __float2half_rn(sc * v23.x);
            const __half u3 = __float2half_rn(sc * v23.y);
            u.p3.bt[c4 + 0][j] = *reinterpret_cast<const uint16_t*>(&u0);
            u.p3.bt[c4 + 1][j] = *reinterpret_cast<const uint16_t*>(&u1);
            u.p3.bt[c4 + 2][j] = *reinterpret_cast<const uint16_t*>(&u2);
            u.p3.bt[c4 + 3][j] = *reinterpret_cast<const uint16_t*>(&u3);
        } else {
            u.p3.bt[c4 + 0][j] = 0u;
            u.p3.bt[c4 + 1][j] = 0u;
            u.p3.bt[c4 + 2][j] = 0u;
            u.p3.bt[c4 + 3][j] = 0u;
        }
    }
    __syncthreads();

    {
        f32x8 acc[4] = {};
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int ks = kt * 16;
            const f16x16 af = load_f16x16_lds(&u.p3.t[w_m * 16 + r16][ks]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const f16x16 bf = load_f16x16_lds(&u.p3.bt[w_n * 64 + nt * 16 + r16][ks]);
#if defined(__AMDGCN__)
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[nt]);
#endif
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = w_n * 64 + nt * 16 + n_in16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = w_m * 16 + 2 * e + half_lane;
                const __half uh = (row < len) ? __float2half_rn(acc[nt][e] * s_t_sc[row]) : __float2half_rn(0.0f);
                u_dst[static_cast<size_t>(row) * 128 + col] = *reinterpret_cast<const uint16_t*>(&uh);
            }
        }
    }
}

// Native FP16 C=64 Chunked-WY GDN Recurrence (`StateFmt`: 0 = F32, 2 = BF16 oct-packed).
template <int StateFmt>
__device__ __forceinline__ void gdn_wy_recur_f16_impl(
    const __half* __restrict__ W_in,
    const __half* __restrict__ U_in,
    const __half* __restrict__ K_scaled_in,
    const __half* __restrict__ Q_scaled_in,
    const __half* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    void* __restrict__ state_buf,
    __half* __restrict__ out_m,
    int v_heads,
    int B,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    __shared__ float s_d[64][33];        //  8,448 B
    __shared__ float s_mx_tmp[8][33];    //  1,056 B
    __shared__ float s_col_sc[32];       //    128 B
    __shared__ float s_col_sc2[32];      //    128 B
    __shared__ union {
        struct {
            alignas(16) uint16_t s_s[32][136]; //  8,704 B
            alignas(16) uint16_t s_a[64][72];  //  9,216 B
        } ws; // 17,920 B
        struct {
            alignas(16) uint16_t s_m[64][72];  //  9,216 B
            alignas(16) uint16_t s_dh[32][72]; //  4,608 B
        } md; // 13,824 B
        struct {
            alignas(16) uint16_t s_k[128][40]; // 10,240 B
            alignas(16) uint16_t s_dh[32][40]; //  2,560 B
        } kd; // 12,800 B
        float s_upd[8][16][34];                // 17,408 B
    } u;

    const int v_blk = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int v_base = v_blk * 32;
    const int v_col = v_base + lane;
    if (h >= v_heads || v_base >= 128) return;

    const int num_chunks = (B + 63) / 64;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int r16 = lane & 15;
    const int half_lane = lane >> 4;
    const int n_in16 = lane & 15;

    const uint16_t* W_u16 = reinterpret_cast<const uint16_t*>(W_in);
    const uint16_t* U_u16 = reinterpret_cast<const uint16_t*>(U_in);
    const uint16_t* Ks_u16 = reinterpret_cast<const uint16_t*>(K_scaled_in);
    const uint16_t* Qs_u16 = reinterpret_cast<const uint16_t*>(Q_scaled_in);
    const uint16_t* Ma_u16 = reinterpret_cast<const uint16_t*>(M_attn_in);
    uint16_t* out_u16 = reinterpret_cast<uint16_t*>(out_m);

    float s_reg[16];
    if constexpr (StateFmt == 2) {
        const uint4* oct_in = reinterpret_cast<const uint4*>(state_buf) + (static_cast<size_t>(h) * 16 + wave * 2) * 128 + v_col;
        unpack_bf16x8(oct_in[0], &s_reg[0]);
        unpack_bf16x8(oct_in[128], &s_reg[8]);
    } else {
        const float* st_f32 = reinterpret_cast<const float*>(state_buf);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const size_t idx = (static_cast<size_t>(h) * 128 + wave * 16 + k) * 128 + v_col;
            s_reg[k] = st_f32[idx];
        }
    }

#pragma nounroll
    for (int ch = 0; ch < num_chunks; ++ch) {
        const int t0 = ch * 64;
        const int ch_len = ((B - t0) < 64) ? (B - t0) : 64;
        const size_t chunk_head = static_cast<size_t>(h) * num_chunks + ch;
        const size_t base_64x128 = chunk_head * (64 * 128);
        const size_t base_64x64 = chunk_head * (64 * 64);

        // 1. Scale persistent FP32 state S[32_V, 128_K] into FP16 LDS u.ws.s_s.
        float mx_s = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) mx_s = fmaxf(mx_s, fabsf(s_reg[k]));
        s_mx_tmp[wave][lane] = mx_s;
        __syncthreads();
        if (wave == 0) {
            float cmx = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) cmx = fmaxf(cmx, s_mx_tmp[w][lane]);
            s_col_sc[lane] = fmaxf(cmx * (1.0f / 1024.0f), 1e-12f);
        }
        __syncthreads();
        {
            const float inv_sc = 1.0f / s_col_sc[lane];
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const __half hs = __float2half_rn(s_reg[k] * inv_sc);
                u.ws.s_s[lane][wave * 16 + k] = *reinterpret_cast<const uint16_t*>(&hs);
            }
        }

        // 2. Step 1: D = U - W @ S (2 x 64-K slices of FP16 WMMA).
        f32x8 acc = {};
#pragma nounroll
        for (int k0 = 0; k0 < 128; k0 += 64) {
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                *reinterpret_cast<uint4*>(&u.ws.s_a[r][c8]) = (r < ch_len)
                    ? *reinterpret_cast<const uint4*>(W_u16 + base_64x128 + static_cast<size_t>(r) * 128 + k0 + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
#pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const int ks = kh * 16;
                const f16x16 af = load_f16x16_lds(&u.ws.s_a[w_m * 16 + r16][ks]);
                const f16x16 bf = load_f16x16_lds(&u.ws.s_s[w_n * 16 + r16][k0 + ks]);
#if defined(__AMDGCN__)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
            }
        }
        {
            const int col = w_n * 16 + n_in16;
            const float csc = s_col_sc[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = w_m * 16 + 2 * e + half_lane;
                float dv = 0.0f;
                if (row < ch_len) {
                    const float uv = f16_bits_to_f32(U_u16[base_64x128 + static_cast<size_t>(row) * 128 + v_base + col]);
                    dv = uv - csc * acc[e];
                }
                s_d[row][col] = dv;
            }
        }
        __syncthreads();

        // 3. Per-column D scale.
        {
            float dmx = 0.0f;
            for (int r = wave; r < ch_len; r += 8) dmx = fmaxf(dmx, fabsf(s_d[r][lane]));
            s_mx_tmp[wave][lane] = dmx;
            __syncthreads();
            if (wave == 0) {
                float cmx = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) cmx = fmaxf(cmx, s_mx_tmp[w][lane]);
                s_col_sc2[lane] = fmaxf(cmx * (1.0f / 1024.0f), 1e-12f);
            }
        }

        // 4. Step 2a: Q_scaled @ S (reuses u.ws.s_s).
        f32x8 q_acc = {};
#pragma nounroll
        for (int k0 = 0; k0 < 128; k0 += 64) {
            __syncthreads();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                *reinterpret_cast<uint4*>(&u.ws.s_a[r][c8]) = (r < ch_len)
                    ? *reinterpret_cast<const uint4*>(Qs_u16 + base_64x128 + static_cast<size_t>(r) * 128 + k0 + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
#pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const int ks = kh * 16;
                const f16x16 af = load_f16x16_lds(&u.ws.s_a[w_m * 16 + r16][ks]);
                const f16x16 bf = load_f16x16_lds(&u.ws.s_s[w_n * 16 + r16][k0 + ks]);
#if defined(__AMDGCN__)
                q_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, q_acc);
#endif
            }
        }
        __syncthreads();

        // 5. Step 2b: M_attn @ D (full 64x64 in one LDS pass) and write FP16 output.
        {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = tid + p * 256;
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                *reinterpret_cast<uint4*>(&u.md.s_m[r][c8]) = (r < ch_len)
                    ? *reinterpret_cast<const uint4*>(Ma_u16 + base_64x64 + static_cast<size_t>(r) * 64 + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            const int vc = tid & 31;
            const int t_base = (tid >> 5) * 8;
            const float inv_d = 1.0f / s_col_sc2[vc];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int dt = t_base + t;
                const __half dh = (dt < ch_len) ? __float2half_rn(s_d[dt][vc] * inv_d) : __float2half_rn(0.0f);
                u.md.s_dh[vc][dt] = *reinterpret_cast<const uint16_t*>(&dh);
            }
            __syncthreads();

            f32x8 m_acc = {};
#pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const int ks = kh * 16;
                const f16x16 af = load_f16x16_lds(&u.md.s_m[w_m * 16 + r16][ks]);
                const f16x16 bf = load_f16x16_lds(&u.md.s_dh[w_n * 16 + r16][ks]);
#if defined(__AMDGCN__)
                m_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, m_acc);
#endif
            }

            constexpr float kQScale = 0.088388347648f;
            const int col = w_n * 16 + n_in16;
            const float sc_q = s_col_sc[col];
            const float sc_m = s_col_sc2[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int row = w_m * 16 + 2 * e + half_lane;
                if (row < ch_len) {
                    const float yv = (sc_q * q_acc[e] + sc_m * m_acc[e]) * kQScale;
                    const size_t out_off = out_is_hb
                        ? ((static_cast<size_t>(h) * B + (t0 + row)) * 128 + v_base + col)
                        : ((static_cast<size_t>(t0 + row) * v_heads + h) * 128 + v_base + col);
                    const __half yh = __float2half_rn(yv);
                    out_u16[out_off] = *reinterpret_cast<const uint16_t*>(&yh);
                }
            }
        }

        // 6. Step 3: S_new = g_last * S + K_scaled^T @ D.
        const float g_last = G_last_in[chunk_head];
        f32x8 kd[2] = {};
#pragma nounroll
        for (int t_sub = 0; t_sub < ch_len; t_sub += 32) {
            __syncthreads();
            for (int dt = wave; dt < 32; dt += 8) {
                const int k4 = lane * 4;
                if (t_sub + dt < ch_len) {
                    const uint2 ku = *reinterpret_cast<const uint2*>(
                        Ks_u16 + base_64x128 + static_cast<size_t>(t_sub + dt) * 128 + k4
                    );
                    u.kd.s_k[k4 + 0][dt] = static_cast<uint16_t>(ku.x & 0xFFFFu);
                    u.kd.s_k[k4 + 1][dt] = static_cast<uint16_t>(ku.x >> 16);
                    u.kd.s_k[k4 + 2][dt] = static_cast<uint16_t>(ku.y & 0xFFFFu);
                    u.kd.s_k[k4 + 3][dt] = static_cast<uint16_t>(ku.y >> 16);
                } else {
                    u.kd.s_k[k4 + 0][dt] = 0u;
                    u.kd.s_k[k4 + 1][dt] = 0u;
                    u.kd.s_k[k4 + 2][dt] = 0u;
                    u.kd.s_k[k4 + 3][dt] = 0u;
                }
            }
            {
                const int vc = tid & 31;
                const int dt_base = (tid >> 5) * 4;
                const float inv_d = 1.0f / s_col_sc2[vc];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int dt = dt_base + t;
                    const __half dh = (t_sub + dt < ch_len)
                        ? __float2half_rn(s_d[t_sub + dt][vc] * inv_d)
                        : __float2half_rn(0.0f);
                    u.kd.s_dh[vc][dt] = *reinterpret_cast<const uint16_t*>(&dh);
                }
            }
            __syncthreads();

            const int k_tiles = (ch_len - t_sub > 16) ? 2 : 1;
#pragma nounroll
            for (int kh = 0; kh < k_tiles; ++kh) {
                const int ks = kh * 16;
                const f16x16 af = load_f16x16_lds(&u.kd.s_k[wave * 16 + r16][ks]);
                const f16x16 bf0 = load_f16x16_lds(&u.kd.s_dh[r16][ks]);
                const f16x16 bf1 = load_f16x16_lds(&u.kd.s_dh[16 + r16][ks]);
#if defined(__AMDGCN__)
                kd[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, kd[0]);
                kd[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, kd[1]);
#endif
            }
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = nt * 16 + n_in16;
            const float sc_d = s_col_sc2[col];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                u.s_upd[wave][2 * e + half_lane][col] = sc_d * kd[nt][e];
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            s_reg[k] = __builtin_fmaf(g_last, s_reg[k], u.s_upd[wave][k][lane]);
        }
        if (ckpt_state_opt != nullptr && ckpt_len > 0 && (t0 + ch_len) == ckpt_len) {
            if constexpr (StateFmt == 2) {
                uint4* ck_oct = reinterpret_cast<uint4*>(ckpt_state_opt) + (static_cast<size_t>(h) * 16 + wave * 2) * 128 + v_col;
                ck_oct[0] = pack_bf16x8(&s_reg[0]);
                ck_oct[128] = pack_bf16x8(&s_reg[8]);
            } else {
                float* ck_f32 = reinterpret_cast<float*>(ckpt_state_opt);
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const size_t idx = (static_cast<size_t>(h) * 128 + wave * 16 + k) * 128 + v_col;
                    ck_f32[idx] = s_reg[k];
                }
            }
        }
        __syncthreads();
    }

    if constexpr (StateFmt == 2) {
        uint4* oct_out = reinterpret_cast<uint4*>(state_buf) + (static_cast<size_t>(h) * 16 + wave * 2) * 128 + v_col;
        oct_out[0] = pack_bf16x8(&s_reg[0]);
        oct_out[128] = pack_bf16x8(&s_reg[8]);
    } else {
        float* st_f32 = reinterpret_cast<float*>(state_buf);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const size_t idx = (static_cast<size_t>(h) * 128 + wave * 16 + k) * 128 + v_col;
            st_f32[idx] = s_reg[k];
        }
    }
}

// Grid: `(4, v_heads, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void gdn_wy_recur_f16_k(
    const __half* __restrict__ W_in,
    const __half* __restrict__ U_in,
    const __half* __restrict__ K_scaled_in,
    const __half* __restrict__ Q_scaled_in,
    const __half* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    float* __restrict__ state_buf,
    __half* __restrict__ out_m,
    int v_heads,
    int B,
    int out_is_hb,
    float* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_wy_recur_f16_impl<0>(
        W_in, U_in, K_scaled_in, Q_scaled_in, M_attn_in, G_last_in,
        state_buf, out_m, v_heads, B, out_is_hb, ckpt_state_opt, ckpt_len
    );
}

// BF16-state Chunked-WY GDN Recurrence. Grid: `(4, v_heads, 1)`, Block: `(256, 1, 1)`.
extern "C" __global__ __launch_bounds__(256, 2)
void gdn_wy_recur_f16_bf16state_k(
    const __half* __restrict__ W_in,
    const __half* __restrict__ U_in,
    const __half* __restrict__ K_scaled_in,
    const __half* __restrict__ Q_scaled_in,
    const __half* __restrict__ M_attn_in,
    const float* __restrict__ G_last_in,
    void* __restrict__ state_bf16,
    __half* __restrict__ out_m,
    int v_heads,
    int B,
    int out_is_hb,
    void* __restrict__ ckpt_state_opt,
    int ckpt_len
) {
    gdn_wy_recur_f16_impl<2>(
        W_in, U_in, K_scaled_in, Q_scaled_in, M_attn_in, G_last_in,
        state_bf16, out_m, v_heads, B, out_is_hb, ckpt_state_opt, ckpt_len
    );
}
