#include "common_wave32.hiph"

struct Exl3RepackJob {
    const uint8_t* src;
    uint8_t* dst;
    uint32_t a_tiles;
    uint32_t b_tiles;
    uint32_t k2;
    uint32_t mode;    // 0 = ColMajor, 1 = Front8, 2 = Front4x8
    uint32_t split_k; // used when mode == 2
    uint32_t pad;
};

__device__ __forceinline__ uint32_t map_dst_tile(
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
        const uint32_t b_grp = b >> 3;
        const uint32_t b_loc = b & 7u;
        return (b_grp * a_tiles + a) * 8u + b_loc;
    }
    const uint32_t span = a_tiles / split_k;
    const uint32_t s = a / span;
    const uint32_t a2 = a - s * span;
    const uint32_t b_groups = b_tiles >> 3;
    const uint32_t items = split_k * b_groups;
    return ((a2 >> 2) * items + s * b_groups + (b >> 3)) * 32u + ((b & 7u) << 2) + (a2 & 3u);
}

// Swizzle a single EXL3 trellis tensor from [a_tiles, b_tiles, k2*16B] into ColMajor/Front8/Front4x8.
// grid = (ceil(total_tiles / 64), 1, 1), block = (256, 1, 1): 4 threads/tile or 1 thread/tile.
extern "C" __global__ __launch_bounds__(256)
void exl3_repack_tile_k(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint32_t a_tiles,
    uint32_t b_tiles,
    uint32_t k2,
    uint32_t mode,
    uint32_t split_k
) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total_tiles = a_tiles * b_tiles;
    if (tid >= total_tiles) return;

    const uint32_t a = tid / b_tiles;
    const uint32_t b = tid - a * b_tiles;
    const uint32_t dst_tile = map_dst_tile(a, b, a_tiles, b_tiles, mode, split_k);

    // Every EXL3 tile is exactly k2 * 16 bytes -> vectorize with uint4 (`16 B`).
    const uint4* src_v = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(tid) * k2;
    uint4* dst_v = reinterpret_cast<uint4*>(dst) + static_cast<size_t>(dst_tile) * k2;
    for (uint32_t w = 0; w < k2; ++w) {
        dst_v[w] = src_v[w];
    }
}

// Batched multi-tensor EXL3 swizzle (`grid = (n_jobs * blocks_per_job_max_cap, 1, 1)` or grid-stride over total jobs/tiles).
// Launch with `grid = (min(total_tiles_hint, 1024), 1, 1)`, `block = (256, 1, 1)` so all threads cooperatively walk `jobs`.
extern "C" __global__ __launch_bounds__(256)
void exl3_repack_batch_k(
    const Exl3RepackJob* __restrict__ jobs,
    const uint64_t* __restrict__ prefix_tiles, // len = n_jobs + 1; prefix_tiles[0] = 0
    uint32_t n_jobs
) {
    const uint64_t total_tiles = prefix_tiles[n_jobs];
    uint64_t gtid = static_cast<uint64_t>(blockIdx.x) * 256u + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256u;

    uint32_t j_hint = 0u;
    while (gtid < total_tiles) {
        // Monotonic binary search starting from j_hint.
        uint32_t lo = j_hint;
        uint32_t hi = n_jobs;
        while (lo + 1u < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (prefix_tiles[mid] <= gtid) lo = mid;
            else hi = mid;
        }
        j_hint = lo;

        const Exl3RepackJob job = jobs[lo];
        const uint32_t local_tile = static_cast<uint32_t>(gtid - prefix_tiles[lo]);
        const uint32_t a = local_tile / job.b_tiles;
        const uint32_t b = local_tile - a * job.b_tiles;
        const uint32_t dst_tile = map_dst_tile(a, b, job.a_tiles, job.b_tiles, job.mode, job.split_k);

        const uint4* src_v = reinterpret_cast<const uint4*>(job.src) + static_cast<size_t>(local_tile) * job.k2;
        uint4* dst_v = reinterpret_cast<uint4*>(job.dst) + static_cast<size_t>(dst_tile) * job.k2;
        for (uint32_t w = 0; w < job.k2; ++w) {
            dst_v[w] = src_v[w];
        }
        gtid += stride;
    }
}

// GPU quantization of HC down/inject matrices `[rows, cols]` f16 (optionally folded with `1 + hc_norm[cols]`)
// into unsigned `Q8_64` (`q + 128`) + per-64 f16 scale.
// Launch with `grid = (rows, cols / 64, 1)`, `block = (64, 1, 1)` (2 waves/group, 1 thread/elem).
extern "C" __global__ __launch_bounds__(64)
void hc_quantize_q8_64_k(
    const uint16_t* __restrict__ src_f16,
    const uint16_t* __restrict__ hc_norm_f16, // nullptr if unfolded
    uint8_t* __restrict__ dst_u8,
    uint16_t* __restrict__ scales_f16,
    int rows,
    int cols
) {
    const int r = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    const int n_groups = cols >> 6;
    const int c = (g << 6) + i;
    const int idx = r * cols + c;

    float v = f16_bits_to_f32(src_f16[idx]);
    if (hc_norm_f16) {
        const float n = 1.0f + f16_bits_to_f32(hc_norm_f16[c]);
        v = __half2float(__float2half_rn(v * n));
    }

    // Group-wide max(|v|) across 64 threads (2 waves via LDS).
    __shared__ float smem_max[2];
    const int wave = i >> 5;
    const int lane = i & 31;
    float av = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor(av, off, 32));
    }
    if (lane == 0) smem_max[wave] = av;
    __syncthreads();
    const float max_abs = fmaxf(smem_max[0], smem_max[1]);

    if (max_abs == 0.0f) {
        dst_u8[idx] = 128u;
        if (i == 0) scales_f16[r * n_groups + g] = 0u;
        return;
    }

    __half sc_h = __float2half_rn(max_abs * (1.0f / 127.0f));
    uint16_t sc_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
    if (__half2float(sc_h) * 127.0f < max_abs) {
        sc_bits += 1u;
    }
    const float sc = f16_bits_to_f32(sc_bits);
    const float inv = 1.0f / sc;
    int q = __float2int_rn(v * inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    dst_u8[idx] = static_cast<uint8_t>(q + 128);
    if (i == 0) scales_f16[r * n_groups + g] = sc_bits;
}

// GPU quantization of `hc_up` `[s_cnt * d_dim, l_dim]` f16 into coalesced `Q8_32`
// (`[s_cnt][l_dim/32][d_dim/32][2_k16][32_d][16B]`, scales `[s_cnt][l_dim/32][d_dim]`).
// Launch with `grid = (s_cnt, d_dim, l_dim / 32)`, `block = (32, 1, 1)` (1 wave per 32-elem group).
extern "C" __global__ __launch_bounds__(32)
void hc_quantize_q8_32_up_packed_k(
    const uint16_t* __restrict__ src_f16,
    uint8_t* __restrict__ dst_u8,
    uint16_t* __restrict__ scales_f16,
    int s_cnt,
    int d_dim,
    int l_dim
) {
    const int s = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y);
    const int g = static_cast<int>(blockIdx.z);
    const int i = static_cast<int>(threadIdx.x);
    if (s >= s_cnt || d >= d_dim) return;

    const int row = s * d_dim + d;
    const float v = f16_bits_to_f32(src_f16[row * l_dim + g * 32 + i]);

    float av = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor(av, off, 32));
    }
    const int g_cnt = l_dim >> 5;
    const int db = d >> 5;
    const int d_blocks = d_dim >> 5;
    const int lane_d = d & 31;
    const int sc_off = (s * g_cnt + g) * d_dim + d;

    int q_u8 = 128;
    uint16_t sc_bits = 0u;
    if (av > 0.0f) {
        __half sc_h = __float2half_rn(av * (1.0f / 127.0f));
        sc_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
        if (__half2float(sc_h) * 127.0f < av) {
            sc_bits += 1u;
        }
        const float inv = 1.0f / f16_bits_to_f32(sc_bits);
        int q = __float2int_rn(v * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        q_u8 = q + 128;
    }
    if (i == 0) {
        scales_f16[sc_off] = sc_bits;
    }
    const int k16 = i >> 4;
    const int j = i & 15;
    const int dst_off = (((((s * g_cnt + g) * d_blocks + db) * 2 + k16) * 32 + lane_d) * 16) + j;
    dst_u8[dst_off] = static_cast<uint8_t>(q_u8);
}

// Seedless deterministic Rademacher (+1/-1) sign bit shared identically between GPU & CPU (no storage!).
__device__ __forceinline__ float rademacher_sign(uint32_t r, uint32_t c) {
    uint32_t h = (r + 1u) * 0x9E3779B1u ^ (c + 1u) * 0x85EBCA77u;
    h ^= h >> 13;
    h *= 0xC2B2AE3Du;
    h ^= h >> 16;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Compress a `[num_experts, hidden]` f16 router matrix into `[num_experts, 128]` int8 + `[num_experts]` f16 scales
// using an implicit Rademacher projection (`68 KiB/layer` -> `3.15 MiB` total across 48 layers inside CCD0 L3!).
// Launch with `grid = (num_experts, 1, 1)`, `block = (128, 1, 1)` (1 thread per projected dim `r in 0..128`).
extern "C" __global__ __launch_bounds__(128)
void build_rademacher128_hint_router_k(
    const uint16_t* __restrict__ router_f16,
    int8_t* __restrict__ dst_i8,
    uint16_t* __restrict__ dst_scales_f16,
    int num_experts,
    int hidden
) {
    const int e = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(threadIdx.x);
    if (e >= num_experts) return;

    const uint16_t* row = router_f16 + static_cast<size_t>(e) * hidden;
    float acc = 0.0f;
    const float inv_sqrt_h = rsqrtf(static_cast<float>(hidden));
    for (int c = 0; c < hidden; ++c) {
        const float w = f16_bits_to_f32(row[c]);
        acc += w * rademacher_sign(static_cast<uint32_t>(r), static_cast<uint32_t>(c));
    }
    acc *= inv_sqrt_h;

    // Reduction over 128 threads (4 waves) to get per-expert INT8 scale.
    __shared__ float smem_max[4];
    float av = fabsf(acc);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor(av, off, 32));
    }
    const int wave = r >> 5;
    const int lane = r & 31;
    if (lane == 0) smem_max[wave] = av;
    __syncthreads();

    const float max_abs = fmaxf(fmaxf(smem_max[0], smem_max[1]), fmaxf(smem_max[2], smem_max[3]));
    if (max_abs == 0.0f) {
        dst_i8[e * 128 + r] = 0;
        if (r == 0) dst_scales_f16[e] = 0u;
        return;
    }
    __half sc_h = __float2half_rn(max_abs * (1.0f / 127.0f));
    uint16_t sc_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
    if (__half2float(sc_h) * 127.0f < max_abs) {
        sc_bits += 1u;
    }
    const float inv = 1.0f / f16_bits_to_f32(sc_bits);
    int q = __float2int_rn(acc * inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    dst_i8[e * 128 + r] = static_cast<int8_t>(q);
    if (r == 0) dst_scales_f16[e] = sc_bits;
}

// Quantize `[rows, cols]` f16 (e.g. MoE router `[513, 2560]`) directly into signed int8 `Q8_64` for `gemv_q8_64_part_f32`.
// Launch with `grid = (rows, cols / 64, 1)`, `block = (64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64)
void quantize_f16_to_q8_64_i8_k(
    const uint16_t* __restrict__ src_f16,
    int8_t* __restrict__ dst_i8,
    uint16_t* __restrict__ scales_f16,
    int rows,
    int cols
) {
    const int r = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    const int n_groups = cols >> 6;
    const int c = (g << 6) + i;
    const int idx = r * cols + c;
    const float v = f16_bits_to_f32(src_f16[idx]);

    __shared__ float smem_max[2];
    const int wave = i >> 5;
    const int lane = i & 31;
    float av = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor(av, off, 32));
    }
    if (lane == 0) smem_max[wave] = av;
    __syncthreads();
    const float max_abs = fmaxf(smem_max[0], smem_max[1]);

    if (max_abs == 0.0f) {
        dst_i8[idx] = 0;
        if (i == 0) scales_f16[r * n_groups + g] = 0u;
        return;
    }

    __half sc_h = __float2half_rn(max_abs * (1.0f / 127.0f));
    uint16_t sc_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
    if (__half2float(sc_h) * 127.0f < max_abs) {
        sc_bits += 1u;
    }
    const float inv = 1.0f / f16_bits_to_f32(sc_bits);
    int q = __float2int_rn(v * inv);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    dst_i8[idx] = static_cast<int8_t>(q);
    if (i == 0) scales_f16[r * n_groups + g] = sc_bits;
}

// Packed Q4_64 (`[-7..+7] + 8` unsigned nibbles, 2 cols/byte) with optional HC norm folding.
// Launch with `grid = (rows, cols / 64, 1)`, `block = (64, 1, 1)`.
extern "C" __global__ __launch_bounds__(64)
void hc_quantize_q4_64_k(
    const uint16_t* __restrict__ src_f16,
    const uint16_t* __restrict__ hc_norm_f16,
    uint8_t* __restrict__ dst_u4,
    uint16_t* __restrict__ scales_f16,
    int rows,
    int cols
) {
    const int r = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(threadIdx.x);
    if (r >= rows) return;

    const int n_groups = cols >> 6;
    const int c = (g << 6) + i;
    float v = f16_bits_to_f32(src_f16[r * cols + c]);
    if (hc_norm_f16) {
        const float n = 1.0f + f16_bits_to_f32(hc_norm_f16[c]);
        v = __half2float(__float2half_rn(v * n));
    }

    __shared__ float smem_max[2];
    __shared__ float smem_sq[2];
    __shared__ uint8_t smem_nib[64];
    const int wave = i >> 5;
    const int lane = i & 31;
    float av = fabsf(v);
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor(av, off, 32));
        sq += __shfl_xor(sq, off, 32);
    }
    if (lane == 0) {
        smem_max[wave] = av;
        smem_sq[wave] = sq;
    }
    __syncthreads();
    const float max_abs = fmaxf(smem_max[0], smem_max[1]);
    const float rms = sqrtf((smem_sq[0] + smem_sq[1]) * (1.0f / 64.0f));
    const float clip = fminf(max_abs, 2.55f * rms);

    uint8_t nib = 8u;
    if (clip > 0.0f) {
        __half sc_h = __float2half_rn(clip * (1.0f / 7.0f));
        uint16_t sc_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
        if (sc_bits == 0u) sc_bits = 1u;
        const float inv = 1.0f / f16_bits_to_f32(sc_bits);
        int q = __float2int_rn(v * inv);
        if (q < -7) q = -7;
        if (q > 7) q = 7;
        nib = static_cast<uint8_t>(q + 8);
        if (i == 0) scales_f16[r * n_groups + g] = sc_bits;
    } else if (i == 0) {
        scales_f16[r * n_groups + g] = 0u;
    }
    smem_nib[i] = nib;
    __syncthreads();

    if (i < 32) {
        const uint8_t lo = smem_nib[2 * i];
        const uint8_t hi = smem_nib[2 * i + 1];
        dst_u4[static_cast<size_t>(r) * (cols >> 1) + (g << 5) + i] = static_cast<uint8_t>((hi << 4) | (lo & 0x0Fu));
    }
}

// Coalesced Q4_32 HC up-mix: layout `[s_cnt][l_dim/32][d_dim/32][32_d][16B]`, scales `[s_cnt][l_dim/32][d_dim]`.
// Launch with `grid = (s_cnt, d_dim, l_dim / 32)`, `block = (32, 1, 1)`.
extern "C" __global__ __launch_bounds__(32)
void hc_quantize_q4_32_up_packed_k(
    const uint16_t* __restrict__ src_f16,
    uint8_t* __restrict__ dst_u4,
    uint16_t* __restrict__ scales_f16,
    int s_cnt,
    int d_dim,
    int l_dim
) {
    const int s = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y);
    const int g = static_cast<int>(blockIdx.z);
    const int i = static_cast<int>(threadIdx.x);
    if (s >= s_cnt || d >= d_dim) return;

    const int row = s * d_dim + d;
    const float v = f16_bits_to_f32(src_f16[row * l_dim + g * 32 + i]);
    float av = fabsf(v);
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        av = fmaxf(av, __shfl_xor(av, off, 32));
        sq += __shfl_xor(sq, off, 32);
    }
    const float rms = sqrtf(sq * (1.0f / 32.0f));
    const float clip = fminf(av, 2.55f * rms);
    const int g_cnt = l_dim >> 5;
    const int db = d >> 5;
    const int d_blocks = d_dim >> 5;
    const int lane_d = d & 31;
    const int sc_off = (s * g_cnt + g) * d_dim + d;

    int nib = 8;
    uint16_t sc_bits = 0u;
    if (clip > 0.0f) {
        __half sc_h = __float2half_rn(clip * (1.0f / 7.0f));
        sc_bits = *reinterpret_cast<const uint16_t*>(&sc_h);
        if (sc_bits == 0u) sc_bits = 1u;
        const float inv = 1.0f / f16_bits_to_f32(sc_bits);
        int q = __float2int_rn(v * inv);
        if (q < -7) q = -7;
        if (q > 7) q = 7;
        nib = q + 8;
    }
    if (i == 0) scales_f16[sc_off] = sc_bits;

    const int partner = __shfl(nib, (i < 16) ? (2 * i + 1) : 0, 32);
    const int lo = __shfl(nib, (i < 16) ? (2 * i) : 0, 32);
    if (i < 16) {
        const size_t dst_off = ((((static_cast<size_t>(s) * g_cnt + g) * d_blocks + db) * 32) + lane_d) * 16 + i;
        dst_u4[dst_off] = static_cast<uint8_t>((partner << 4) | (lo & 0x0Fu));
    }
}
