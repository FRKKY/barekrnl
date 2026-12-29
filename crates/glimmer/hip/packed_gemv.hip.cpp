#include "crates/glimmer/hip/packed_gemv.hpp"

#include <algorithm>
#include <cstring>

#include "crates/glimmer/hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

/// One block per activation row.
__global__ void QuantizeKernel(const float* x, DeviceActivations out,
                               std::uint32_t cols) {
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % kLanes;
  x += std::size_t{row} * cols;
  float top = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads)
    top = fmaxf(top, fabsf(x[i]));
  const float scale = ActivationScale(BlockMax(top, scratch));
  if (threadIdx.x == 0)
    out.scale[row] = out.blocks != nullptr ? 1.0F : scale;
  for (std::uint32_t g = threadIdx.x / kLanes; g < cols / kGroup; g += kWaves) {
    float values[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      values[i] = x[g * kGroup + lane * 8 + i];
    StoreActivationGroup(values, scale, g,
                         out.codes + std::size_t{row} * (cols / 4),
                         out.sums + std::size_t{row} * (cols / kGroup),
                         out.blocks != nullptr
                             ? out.blocks + std::size_t{row} * (cols / 32)
                             : nullptr);
  }
}

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

/// One block per group of weight rows, a wave per 16 of them, for one tile of
/// 16 activation rows. Lanes l and l + 16 hold weight row l and activation row
/// l of their tiles; element i of a product is weight row 2 i + l / 16.
template<bool kFine>
__global__ void __launch_bounds__(kThreads)
    GemvKernel(Parts parts, const uint4* __restrict__ x,
               const float* __restrict__ x_sums,
               const float* __restrict__ x_scales,
               const float* __restrict__ x_blocks, int cols, int rows) {
  constexpr int kTile = 16;
  constexpr int kChunks = 8;  // of 32 columns in a group of 256
  // Two stages of 256 columns: one in use while the next is written.
  __shared__ uint4 s_x[2][kTile][2 * kChunks];
  __shared__ float2 s_scale[2][kRowGroup];  // scale, scale * offset
  __shared__ float s_sum[2][kTile];
  __shared__ float s_block[2][kFine ? kTile : 1][kChunks];
  const PartRows w = FindRows(parts, static_cast<int>(blockIdx.x), cols);
  const int groups = cols / static_cast<int>(kGroup);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int sub = lane % kTile;
  const int half = lane / kTile;
  const int tile = tid / 32 * kTile;
  const bool live = tile + sub < w.tall;
  const uint4* const codes = w.codes + (live ? tile + sub : 0) * kChunks;
  // Chunks are permuted so that a read of one per row covers every bank.
  const auto bank = [](int row, int chunk) { return chunk ^ (row % 8); };

  // This thread's share of the next stage.
  const int x_row = tid / kTile;
  const int x_chunk = tid % kTile;
  uint4 x_next;
  // Converted when stored: doing it here would wait for the loads.
  std::uint16_t scale_bits = 0;
  std::uint16_t offset_bits = 0;
  float sum_next = 0.0F;
  float block_next = 0.0F;
  const auto fetch = [&](int g) {
    x_next =
        x_row < rows
            ? x[std::size_t(x_row) * (cols / 16) + g * 2 * kChunks + x_chunk]
            : make_uint4(0, 0, 0, 0);
    if (tid < w.tall) {
      scale_bits = w.scale[g * w.tall + tid];
      offset_bits = w.offset[g * w.tall + tid];
    }
    if (tid < rows)
      sum_next = x_sums[std::size_t(tid) * groups + g];
    if constexpr (kFine) {
      if (tid / kChunks < rows)
        block_next = x_blocks[(std::size_t(tid / kChunks) * groups + g) *
                                  kChunks +
                              tid % kChunks];
    }
  };
  const auto commit = [&](int g) {
    s_x[g % 2][x_row][bank(x_row, x_chunk)] = x_next;
    const float scale = Half(scale_bits);
    if (tid < static_cast<int>(kRowGroup))
      s_scale[g % 2][tid] = make_float2(scale, scale * Half(offset_bits));
    if (tid < kTile)
      s_sum[g % 2][tid] = sum_next;
    if constexpr (kFine) {
      if (tid < kTile * kChunks)
        s_block[g % 2][tid / kChunks][tid % kChunks] = block_next;
    }
  };
  uint4 next[kChunks];
  const auto fetch_codes = [&](int g) {
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      next[c] = codes[std::size_t(g) * w.tall * kChunks + c];
  };

  float total[8] = {};
  fetch(0);
  fetch_codes(0);
  commit(0);
  if (groups > 1)
    fetch(1);
  for (int g = 0; g < groups; ++g) {
    uint4 now[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      now[c] = next[c];
    if (g + 1 < groups)
      fetch_codes(g + 1);
    __syncthreads();
    if (g + 1 < groups)
      commit(g + 1);
    if (g + 2 < groups)
      fetch(g + 2);
    // Keeps the loads above the products, which then hide their latency.
    __builtin_amdgcn_sched_barrier(0);
    // At most 256 * 15 * 127, far inside 32 bits.
    v8i sum{0, 0, 0, 0, 0, 0, 0, 0};
    float fine[8] = {};  // kFine: the chunks' sums, each on its own scale
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      // The even and odd nibbles of four words, in the byte order of the
      // activation codes.
      constexpr std::uint32_t kLow = 0x0F0F0F0FU;
      const uint4 word = live ? now[c] : make_uint4(0, 0, 0, 0);
      const v4i a[2] = {{int(word.x & kLow), int((word.x >> 4) & kLow),
                         int(word.y & kLow), int((word.y >> 4) & kLow)},
                        {int(word.z & kLow), int((word.z >> 4) & kLow),
                         int(word.w & kLow), int((word.w >> 4) & kLow)}};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 q = s_x[g % 2][sub][bank(sub, 2 * c + h)];
        sum = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            false, a[h], true, v4i{int(q.x), int(q.y), int(q.z), int(q.w)}, sum,
            false);
      }
      if constexpr (kFine) {
        const float step = s_block[g % 2][sub][c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          fine[i] = fmaf(static_cast<float>(sum[i]), step, fine[i]);
          sum[i] = 0;
        }
      }
    }
    const float x_sum = s_sum[g % 2][sub];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 s = s_scale[g % 2][tile + 2 * i + half];
      total[i] =
          fmaf(kFine ? fine[i] : static_cast<float>(sum[i]), s.x,
               fmaf(x_sum, s.y, total[i]));
    }
  }
  if (sub >= rows)
    return;
  const float x_scale = x_scales[sub];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = w.first + tile + 2 * i + half;
    if (row < w.rows)
      w.y[std::size_t(sub) * w.rows + row] = total[i] * x_scale;
  }
}

}  // namespace

void QuantizeActivationRows(const float* x, const DeviceActivations& out,
                            std::uint32_t rows, std::uint32_t cols,
                            hipStream_t stream) {
  QuantizeKernel<<<rows, kThreads, 0, stream>>>(x, out, cols);
  CheckLaunch("QuantizeActivationRows");
}

void GroupRows(const std::uint8_t* from, std::uint8_t* to, std::size_t rows,
               std::size_t units, std::size_t unit_bytes) {
  for (std::size_t first = 0; first < rows; first += kRowGroup) {
    const std::size_t tall = std::min<std::size_t>(kRowGroup, rows - first);
    for (std::size_t unit = 0; unit < units; ++unit) {
      for (std::size_t row = 0; row < tall; ++row, to += unit_bytes)
        std::memcpy(to, from + ((first + row) * units + unit) * unit_bytes,
                    unit_bytes);
    }
  }
}

bool LaunchPackedGemv(std::span<const Projection> projections,
                      const DeviceActivations& x, std::uint32_t rows,
                      hipStream_t stream) {
  Parts parts;
  std::uint32_t groups = 0;
  if (rows == 0 || rows > kMaxGemvRows ||
      !Collect(projections, &parts, &groups))
    return false;
  const auto launch = [&]<bool kFine>() {
    GemvKernel<kFine><<<groups, kThreads, 0, stream>>>(
        parts, reinterpret_cast<const uint4*>(x.codes), x.sums, x.scale,
        x.blocks, static_cast<int>(projections[0].w.cols),
        static_cast<int>(rows));
  };
  if (x.blocks != nullptr)
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  CheckLaunch("PackedGemv");
  return true;
}

}  // namespace gufo::models::muse_glimmer::rocm
