#include "common_wave32.hiph"

// M=1 Wave32 non-temporal GEMV kernels (Pass 2: 128-bit load_nt_u32x4 everywhere + high wave occupancy).
// Preserves 32 MB MALL cache on gfx1151 via __builtin_nontemporal_load.

__device__ __forceinline__ uint32_t load_nt_u32(const void* ptr) {
#if defined(__AMDGCN__)
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

extern "C" __global__ __launch_bounds__(256)
void gemv_m1_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows) return;

    const float* w_row = w + static_cast<size_t>(row) * cols;
    float acc = 0.0f;

    int c = lane * 4;
    for (; c + 3 < cols; c += 128) {
        uint4 wv = load_nt_u32x4(w_row + c);
        float4 xv = *reinterpret_cast<const float4*>(x + c);
        acc = __builtin_fmaf(__uint_as_float(wv.x), xv.x, acc);
        acc = __builtin_fmaf(__uint_as_float(wv.y), xv.y, acc);
        acc = __builtin_fmaf(__uint_as_float(wv.z), xv.z, acc);
        acc = __builtin_fmaf(__uint_as_float(wv.w), xv.w, acc);
    }
    const int tail_start = (cols / 128) * 128;
    for (int col = tail_start + lane; col < cols; col += 32) {
        acc = __builtin_fmaf(w_row[col], x[col], acc);
    }
    acc = wave_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void gemv_m1_bf16(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    // 2 rows per wave (16 rows/WG) keeps VGPR <= 24 for max wave occupancy on RDNA 3.5 CUs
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
        float4 x0 = *reinterpret_cast<const float4*>(x + c);
        float4 x1 = *reinterpret_cast<const float4*>(x + c + 4);
        uint4 wv0 = load_nt_u32x4(w0 + c);
        uint4 wv1 = has_r1 ? load_nt_u32x4(w1 + c) : make_uint4(0, 0, 0, 0);

        acc0 = __builtin_fmaf(bf16_to_f32(wv0.x & 0xFFFFu), x0.x, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.x >> 16), x0.y, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.y & 0xFFFFu), x0.z, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.y >> 16), x0.w, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.z & 0xFFFFu), x1.x, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.z >> 16), x1.y, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.w & 0xFFFFu), x1.z, acc0);
        acc0 = __builtin_fmaf(bf16_to_f32(wv0.w >> 16), x1.w, acc0);

        if (has_r1) {
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.x & 0xFFFFu), x0.x, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.x >> 16), x0.y, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.y & 0xFFFFu), x0.z, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.y >> 16), x0.w, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.z & 0xFFFFu), x1.x, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.z >> 16), x1.y, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.w & 0xFFFFu), x1.z, acc1);
            acc1 = __builtin_fmaf(bf16_to_f32(wv1.w >> 16), x1.w, acc1);
        }
    }
    const int tail_start = (cols / 256) * 256;
    for (int col = tail_start + lane; col < cols; col += 32) {
        float xv = x[col];
        acc0 = __builtin_fmaf(bf16_to_f32(w0[col]), xv, acc0);
        if (has_r1) acc1 = __builtin_fmaf(bf16_to_f32(w1[col]), xv, acc1);
    }
    acc0 = wave_sum_f32(acc0);
    if (has_r1) acc1 = wave_sum_f32(acc1);
    if (lane == 0) {
        out[row0] = acc0;
        if (has_r1) out[row0 + 1] = acc1;
    }
}

// Q8_0 Pass 2: process 4 blocks (128 weights = 136 bytes) at a time with 32-bit coalesced NT loads
extern "C" __global__ __launch_bounds__(256)
void gemv_m1_q8_0(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    // 2 rows per wave (16 rows/WG); each group of 8 lanes handles 1 Q8_0 block (4 int8 weights/lane via u32 load!)
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + wave_id) * 2;
    if (row0 >= rows) return;
    const bool has_r1 = (row0 + 1) < rows;

    const int n_blocks = cols / 32;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34;
    const uint8_t* r0 = w_blocks + static_cast<size_t>(row0) * row_bytes;
    const uint8_t* r1 = has_r1 ? (r0 + row_bytes) : r0;

    const int blk_in_4 = lane >> 3;      // 0..3
    const int sub_lane = (lane & 7) * 4; // 0,4,8,...,28

    float acc0 = 0.0f, acc1 = 0.0f;
    int b = 0;
    for (; b + 3 < n_blocks; b += 4) {
        int xb_off = (b + blk_in_4) * 32 + sub_lane;
        float4 xv = *reinterpret_cast<const float4*>(x + xb_off);

        const uint8_t* p0 = r0 + (b + blk_in_4) * 34;
        float d0 = f16_bits_to_f32(static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p0[1]) << 8));
        // Load 4 int8s in 1 load (handle unaligned 34B stride cleanly via byte or u16+u16)
        uint16_t q0_lo = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub_lane);
        uint16_t q0_hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub_lane + 2);
        acc0 = __builtin_fmaf(d0 * static_cast<float>(static_cast<int8_t>(q0_lo & 0xFF)), xv.x, acc0);
        acc0 = __builtin_fmaf(d0 * static_cast<float>(static_cast<int8_t>(q0_lo >> 8)), xv.y, acc0);
        acc0 = __builtin_fmaf(d0 * static_cast<float>(static_cast<int8_t>(q0_hi & 0xFF)), xv.z, acc0);
        acc0 = __builtin_fmaf(d0 * static_cast<float>(static_cast<int8_t>(q0_hi >> 8)), xv.w, acc0);

        if (has_r1) {
            const uint8_t* p1 = r1 + (b + blk_in_4) * 34;
            float d1 = f16_bits_to_f32(static_cast<uint16_t>(p1[0]) | (static_cast<uint16_t>(p1[1]) << 8));
            uint16_t q1_lo = *reinterpret_cast<const uint16_t*>(p1 + 2 + sub_lane);
            uint16_t q1_hi = *reinterpret_cast<const uint16_t*>(p1 + 2 + sub_lane + 2);
            acc1 = __builtin_fmaf(d1 * static_cast<float>(static_cast<int8_t>(q1_lo & 0xFF)), xv.x, acc1);
            acc1 = __builtin_fmaf(d1 * static_cast<float>(static_cast<int8_t>(q1_lo >> 8)), xv.y, acc1);
            acc1 = __builtin_fmaf(d1 * static_cast<float>(static_cast<int8_t>(q1_hi & 0xFF)), xv.z, acc1);
            acc1 = __builtin_fmaf(d1 * static_cast<float>(static_cast<int8_t>(q1_hi >> 8)), xv.w, acc1);
        }
    }
    for (; b < n_blocks; ++b) {
        float xv = x[b * 32 + lane];
        const uint8_t* p0 = r0 + b * 34;
        float d0 = f16_bits_to_f32(static_cast<uint16_t>(p0[0]) | (static_cast<uint16_t>(p0[1]) << 8));
        acc0 = __builtin_fmaf(d0 * static_cast<float>(static_cast<int8_t>(p0[2 + lane])), xv, acc0);
        if (has_r1) {
            const uint8_t* p1 = r1 + b * 34;
            float d1 = f16_bits_to_f32(static_cast<uint16_t>(p1[0]) | (static_cast<uint16_t>(p1[1]) << 8));
            acc1 = __builtin_fmaf(d1 * static_cast<float>(static_cast<int8_t>(p1[2 + lane])), xv, acc1);
        }
    }
    acc0 = wave_sum_f32(acc0);
    if (has_r1) acc1 = wave_sum_f32(acc1);
    if (lane == 0) {
        out[row0] = acc0;
        if (has_r1) out[row0 + 1] = acc1;
    }
}

__device__ __forceinline__ float eval_q4_k_128b(
    uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
    uint4 q16,
    int group_idx, // 0..3 (each group = 64 weights; each lane of 8 handles 16 bytes = 16 low + 16 high)
    const float* xb_g // points to x + b*256 + g*64 + (lane_in_g*16)
) {
    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
    float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
    auto get_s = [&](int idx) -> uint8_t {
        uint32_t word = (idx < 4) ? h1 : (idx < 8) ? h2 : h3;
        return static_cast<uint8_t>((word >> ((idx & 3) * 8)) & 0xFFu);
    };
    const int j = group_idx * 2;
    uint8_t sc1, mn1, sc2, mn2;
    if (j < 4) {
        sc1 = get_s(j) & 63u;
        mn1 = get_s(j + 4) & 63u;
        sc2 = get_s(j + 1) & 63u;
        mn2 = get_s(j + 5) & 63u;
    } else {
        sc1 = (get_s(j + 4) & 0x0Fu) | ((get_s(j - 4) >> 6) << 4);
        mn1 = (get_s(j + 4) >> 4) | ((get_s(j) >> 6) << 4);
        sc2 = (get_s(j + 5) & 0x0Fu) | ((get_s(j - 3) >> 6) << 4);
        mn2 = (get_s(j + 5) >> 4) | ((get_s(j + 1) >> 6) << 4);
    }
    const float d1 = d * static_cast<float>(sc1);
    const float dm1 = dmin * static_cast<float>(mn1);
    const float d2 = d * static_cast<float>(sc2);
    const float dm2 = dmin * static_cast<float>(mn2);

    float sum = 0.0f;
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t w = words[wi];
        float4 xlo = *reinterpret_cast<const float4*>(xb_g + wi * 4);
        float4 xhi = *reinterpret_cast<const float4*>(xb_g + 32 + wi * 4);
        uint8_t b0 = w & 0xFFu, b1 = (w >> 8) & 0xFFu, b2 = (w >> 16) & 0xFFu, b3 = w >> 24;
        sum = __builtin_fmaf(d1 * static_cast<float>(b0 & 0x0Fu) - dm1, xlo.x, sum);
        sum = __builtin_fmaf(d1 * static_cast<float>(b1 & 0x0Fu) - dm1, xlo.y, sum);
        sum = __builtin_fmaf(d1 * static_cast<float>(b2 & 0x0Fu) - dm1, xlo.z, sum);
        sum = __builtin_fmaf(d1 * static_cast<float>(b3 & 0x0Fu) - dm1, xlo.w, sum);
        sum = __builtin_fmaf(d2 * static_cast<float>(b0 >> 4) - dm2, xhi.x, sum);
        sum = __builtin_fmaf(d2 * static_cast<float>(b1 >> 4) - dm2, xhi.y, sum);
        sum = __builtin_fmaf(d2 * static_cast<float>(b2 >> 4) - dm2, xhi.z, sum);
        sum = __builtin_fmaf(d2 * static_cast<float>(b3 >> 4) - dm2, xhi.w, sum);
    }
    return sum;
}

// Q4_K Pass 2b: 1 row/wave (8 rows/WG) with 4-block 128-bit load_nt_u32x4 (keeps VGPR <= 36 for max occupancy!).
extern "C" __global__ __launch_bounds__(256)
void gemv_m1_q4_k(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows) return;

    const int n_blocks = cols / 256;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 144;
    const uint8_t* r0 = w_blocks + static_cast<size_t>(row) * row_bytes;

    float acc = 0.0f;

    const int blk_idx = lane >> 3;        // 0..3
    const int sub8 = lane & 7;            // 0..7
    const int g4 = sub8 >> 1;             // group 0..3
    const int half_in_g = (sub8 & 1) * 16;

    int b = 0;
    for (; b + 3 < n_blocks; b += 4) {
        const uint8_t* p_base = r0 + b * 144;
        uint4 h_blk = (lane < 4) ? load_nt_u32x4(p_base + lane * 144) : make_uint4(0, 0, 0, 0);
        uint4 q_16 = load_nt_u32x4(p_base + blk_idx * 144 + 16 + sub8 * 16);

        uint32_t h0 = __shfl(h_blk.x, blk_idx, 32);
        uint32_t h1 = __shfl(h_blk.y, blk_idx, 32);
        uint32_t h2 = __shfl(h_blk.z, blk_idx, 32);
        uint32_t h3 = __shfl(h_blk.w, blk_idx, 32);
        const float* xb = x + (b + blk_idx) * 256 + g4 * 64 + half_in_g;
        acc += eval_q4_k_128b(h0, h1, h2, h3, q_16, g4, xb);
    }

    const int tg = lane >> 3;
    const int tk = (lane & 7) * 4;
    for (; b < n_blocks; ++b) {
        const uint8_t* p0 = r0 + b * 144;
        uint32_t hw0 = (lane < 4) ? load_nt_u32(reinterpret_cast<const uint32_t*>(p0) + lane) : 0u;
        uint32_t h0 = __shfl(hw0, 0, 32), h1 = __shfl(hw0, 1, 32), h2 = __shfl(hw0, 2, 32), h3 = __shfl(hw0, 3, 32);
        uint32_t q4 = load_nt_u32(reinterpret_cast<const uint32_t*>(p0 + 16) + lane);
        const float* xb = x + b * 256 + tg * 64 + tk;
        float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
        float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
        auto gs = [&](int idx) -> uint8_t {
            uint32_t w = (idx < 4) ? h1 : (idx < 8) ? h2 : h3;
            return static_cast<uint8_t>((w >> ((idx & 3) * 8)) & 0xFFu);
        };
        int j = tg * 2;
        uint8_t sc1 = (j < 4) ? (gs(j) & 63u) : ((gs(j + 4) & 0x0Fu) | ((gs(j - 4) >> 6) << 4));
        uint8_t mn1 = (j < 4) ? (gs(j + 4) & 63u) : ((gs(j + 4) >> 4) | ((gs(j) >> 6) << 4));
        uint8_t sc2 = (j < 4) ? (gs(j + 1) & 63u) : ((gs(j + 5) & 0x0Fu) | ((gs(j - 3) >> 6) << 4));
        uint8_t mn2 = (j < 4) ? (gs(j + 5) & 63u) : ((gs(j + 5) >> 4) | ((gs(j + 1) >> 6) << 4));
        float d1 = d * sc1, dm1 = dmin * mn1, d2 = d * sc2, dm2 = dmin * mn2;
        float4 xlo = *reinterpret_cast<const float4*>(xb);
        float4 xhi = *reinterpret_cast<const float4*>(xb + 32);
        uint8_t b0 = q4 & 0xFFu, b1 = (q4 >> 8) & 0xFFu, b2 = (q4 >> 16) & 0xFFu, b3 = q4 >> 24;
        acc = __builtin_fmaf(d1 * (b0 & 15) - dm1, xlo.x, acc);
        acc = __builtin_fmaf(d1 * (b1 & 15) - dm1, xlo.y, acc);
        acc = __builtin_fmaf(d1 * (b2 & 15) - dm1, xlo.z, acc);
        acc = __builtin_fmaf(d1 * (b3 & 15) - dm1, xlo.w, acc);
        acc = __builtin_fmaf(d2 * (b0 >> 4) - dm2, xhi.x, acc);
        acc = __builtin_fmaf(d2 * (b1 >> 4) - dm2, xhi.y, acc);
        acc = __builtin_fmaf(d2 * (b2 >> 4) - dm2, xhi.z, acc);
        acc = __builtin_fmaf(d2 * (b3 >> 4) - dm2, xhi.w, acc);
    }

    acc = wave_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void gemv_m1_q6_k(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows) return;

    const int n_blocks = cols / 256;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 210;
    const uint8_t* r0 = w_blocks + static_cast<size_t>(row) * row_bytes;
    const int is = lane >> 4;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = r0 + static_cast<size_t>(b) * 210;
        const float d = f16_bits_to_f32(static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8));
#pragma unroll
        for (int n128 = 0; n128 < 2; ++n128) {
            const uint8_t* qlp = blk + n128 * 64;
            const uint8_t* qhp = blk + 128 + n128 * 32;
            const uint8_t* scp = blk + 192 + n128 * 8;
            const uint8_t ql0 = qlp[lane];
            const uint8_t ql1 = qlp[lane + 32];
            const uint8_t qhv = qhp[lane];
            const int q1 = static_cast<int>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
            const float s0 = d * static_cast<float>(static_cast<int8_t>(scp[is]));
            const float s1 = d * static_cast<float>(static_cast<int8_t>(scp[is + 2]));
            const float s2 = d * static_cast<float>(static_cast<int8_t>(scp[is + 4]));
            const float s3 = d * static_cast<float>(static_cast<int8_t>(scp[is + 6]));
            const float* xb = x + b * 256 + n128 * 128;
            acc = __builtin_fmaf(s0 * static_cast<float>(q1), xb[lane], acc);
            acc = __builtin_fmaf(s1 * static_cast<float>(q2), xb[lane + 32], acc);
            acc = __builtin_fmaf(s2 * static_cast<float>(q3), xb[lane + 64], acc);
            acc = __builtin_fmaf(s3 * static_cast<float>(q4), xb[lane + 96], acc);
        }
    }
    acc = wave_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void gemv_m1_mxfp4(
    const uint8_t* __restrict__ w_blocks,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows) return;

    const int n_blocks = cols / 32;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 17;
    const uint8_t* row_ptr = w_blocks + static_cast<size_t>(row) * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 17;
        uint8_t e8m0 = blk[0];
        float scale = (e8m0 == 255) ? 0.0f
                    : (e8m0 == 0) ? (__uint_as_float(1u << 23) * 0.5f)
                                  : __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
        uint8_t byte = blk[1 + (lane & 15)];
        uint8_t nib = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
        float w = mxfp4_nibble_to_f32(nib) * scale;
        acc = __builtin_fmaf(w, x[b * 32 + lane], acc);
    }
    acc = wave_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}

extern "C" __global__ __launch_bounds__(256)
void gemv_m1_fp8(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int is_uz
) {
    const int wave_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave_id;
    if (row >= rows) return;

    const uint8_t* w_row = w + static_cast<size_t>(row) * cols;
    float acc = 0.0f;
    int c = lane * 16;
    for (; c + 15 < cols; c += 512) {
        uint4 wv = load_nt_u32x4(w_row + c);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            float4 xv = *reinterpret_cast<const float4*>(x + c + wi * 4);
            uint32_t word = words[wi];
            float f0 = is_uz ? fp8_e4m3fnuz_to_f32(word & 0xFFu) : fp8_e4m3fn_to_f32(word & 0xFFu);
            float f1 = is_uz ? fp8_e4m3fnuz_to_f32((word >> 8) & 0xFFu) : fp8_e4m3fn_to_f32((word >> 8) & 0xFFu);
            float f2 = is_uz ? fp8_e4m3fnuz_to_f32((word >> 16) & 0xFFu) : fp8_e4m3fn_to_f32((word >> 16) & 0xFFu);
            float f3 = is_uz ? fp8_e4m3fnuz_to_f32(word >> 24) : fp8_e4m3fn_to_f32(word >> 24);
            acc = __builtin_fmaf(f0, xv.x, acc);
            acc = __builtin_fmaf(f1, xv.y, acc);
            acc = __builtin_fmaf(f2, xv.z, acc);
            acc = __builtin_fmaf(f3, xv.w, acc);
        }
    }
    const int tail_start = (cols / 512) * 512;
    for (int col = tail_start + lane; col < cols; col += 32) {
        uint8_t b = w_row[col];
        float fw = is_uz ? fp8_e4m3fnuz_to_f32(b) : fp8_e4m3fn_to_f32(b);
        acc = __builtin_fmaf(fw, x[col], acc);
    }
    acc = wave_sum_f32(acc);
    if (lane == 0) out[row] = acc;
}
