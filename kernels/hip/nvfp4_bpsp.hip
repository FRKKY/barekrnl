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
