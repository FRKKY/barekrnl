#include "crates/glimmer/hip/packed_gemm.hpp"

#include <algorithm>

#include "crates/glimmer/hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

using v4i = int __attribute__((ext_vector_type(4)));
using v8i = int __attribute__((ext_vector_type(8)));

constexpr int kBlock = static_cast<int>(kThreads);
constexpr int kRows = static_cast<int>(kRowGroup);  // weight rows of a block
constexpr int kTokens = 128;  // activation rows of a block
constexpr int kStage = 32;    // columns staged at a time
constexpr int kStages = static_cast<int>(kGroup) / kStage;  // of a scale group
constexpr int kRowTiles = 2;  // 16-row tiles of a wave; four waves of rows
constexpr int kTokTiles = 4;  // 16-token tiles of a wave; two of tokens
// 16-byte chunks of a stage: one of a weight row, two of an activation row.
constexpr int kActChunks = kStage / 16;
static_assert(kRows <= kBlock && kTokens * kActChunks == kBlock);

/// Block (row group, token tile) computes that group of weight rows for tokens
/// [token0, +128). Each wave holds 32 rows by 64 tokens. `kPartial` leaves out
/// the 16-token tiles past the batch, and deals the others to the two waves of
/// the same rows in turn.
template<bool kPartial>
__launch_bounds__(kBlock) __global__
    void GemmKernel(Parts parts, const uint4* __restrict__ x,
                    const float* __restrict__ x_sums,
                    const float* __restrict__ x_scales, int cols, int batch,
                    int row_blocks, int tok_blocks, int sweep) {
  // Two stages: one in use while the next is written. The scales and sums of a
  // group take turns the same way. Padded to 3 uint4s (12 LDS banks) per token
  // so 16 consecutive tokens spread over all 32 banks without 4-way conflicts.
  constexpr int kActStride = kActChunks + 1;
  constexpr int kPad = 36;
  __shared__ union {
    struct {
      uint4 codes[2][kRows];
      uint4 acts[2][kTokens][kActStride];
      float2 scale[2][kRows];  // scale, scale * offset
      float sum[2][kTokens];
    } stage;
    float out[4][16][kPad];
  } smem;
  auto& s_codes = smem.stage.codes;
  auto& s_acts = smem.stage.acts;
  auto& s_scale = smem.stage.scale;
  auto& s_sum = smem.stage.sum;

  const int index = static_cast<int>(blockIdx.x);
  const int strip = index / (row_blocks * sweep);
  const int within = index - strip * row_blocks * sweep;
  const int width = min(sweep, tok_blocks - strip * sweep);
  const PartRows w = FindRows(parts, within / width, cols);
  const int token0 = (strip * sweep + within % width) * kTokens;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int half = lane >> 4;
  const int wave = tid >> 5;
  const int wave_row = (wave >> 1) * kRowTiles * 16;
  // The wave's token tile j starts at wave_tok + j * tok_step.
  constexpr int tok_step = kPartial ? 32 : 16;
  const int wave_tok = (wave & 1) * (kPartial ? 16 : kTokTiles * 16);
  const int groups = cols / 256;
  const int live_tiles =
      kPartial ? (batch - token0 - wave_tok + tok_step - 1) >> 5 : kTokTiles;

  // This thread's share of the next stage. Rows past the end repeat the last
  // one; their results are not stored.
  const int code_row = min(tid, w.tall - 1);
  const int act_row = min(token0 + tid / kActChunks, batch - 1);
  const int sum_row = min(token0 + min(tid, kTokens - 1), batch - 1);
  const uint4* const act_base =
      x + std::size_t(act_row) * (cols / 16) + tid % kActChunks;
  uint4 code;
  uint4 act;
  // Converted when stored: doing it here would wait for the loads.
  std::uint16_t scale_bits = 0;
  std::uint16_t offset_bits = 0;
  float sum;
  const auto fetch_stage = [&](int g, int s) {
    code = w.codes[(std::size_t(g) * w.tall + code_row) * kStages + s];
    act = act_base[(g * kStages + s) * kActChunks];
  };
  const auto fetch_group = [&](int g) {
    scale_bits = w.scale[g * w.tall + code_row];
    offset_bits = w.offset[g * w.tall + code_row];
    sum = x_sums[std::size_t(sum_row) * groups + g];
  };
  const auto commit_stage = [&](int s) {
    if (tid < kRows)
      s_codes[s & 1][tid] = code;
    s_acts[s & 1][tid / kActChunks][tid % kActChunks] = act;
  };
  const auto commit_group = [&](int g) {
    const float scale = Half(scale_bits);
    if (tid < kRows)
      s_scale[g & 1][tid] = make_float2(scale, scale * Half(offset_bits));
    if (tid < kTokens)
      s_sum[g & 1][tid] = sum;
  };

  // A group's products: at most 256 * 15 * 127, far inside 32 bits.
  v8i acc[kRowTiles][kTokTiles];
  float total[kRowTiles][kTokTiles][8];
#pragma unroll
  for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[i][j] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int l = 0; l < 8; ++l)
        total[i][j][l] = 0.0F;
    }
  }

  fetch_stage(0, 0);
  fetch_group(0);
  commit_stage(0);
  commit_group(0);
  fetch_stage(0, 1);
  for (int g = 0; g < groups; ++g) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      __syncthreads();
      if (s + 1 < kStages) {
        commit_stage(s + 1);
      } else if (g + 1 < groups) {
        commit_stage(0);
        commit_group(g + 1);
      }
      if (s + 2 < kStages) {
        fetch_stage(g, s + 2);
      } else if (g + 1 < groups) {
        fetch_stage(g + 1, s + 2 - kStages);
        if (s == kStages - 2)
          fetch_group(g + 1);
      }
      // Keeps those loads ahead of the matrix work instead of sunk below it.
      __builtin_amdgcn_sched_barrier(0);
      // 32 columns of 16 rows: the even and odd nibbles of four words, in the
      // byte order of the activation codes.
      v4i a[kRowTiles][2];
#pragma unroll
      for (int i = 0; i < kRowTiles; ++i) {
        const uint4 word = s_codes[s & 1][wave_row + i * 16 + sub];
        constexpr std::uint32_t kLow = 0x0F0F0F0FU;
        a[i][0] = v4i{int(word.x & kLow), int((word.x >> 4) & kLow),
                      int(word.y & kLow), int((word.y >> 4) & kLow)};
        a[i][1] = v4i{int(word.z & kLow), int((word.z >> 4) & kLow),
                      int(word.w & kLow), int((word.w >> 4) & kLow)};
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if (kPartial && j >= live_tiles)
          break;
        const int token = wave_tok + j * tok_step + sub;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint4 q = s_acts[s & 1][token][h];
          const v4i b{int(q.x), int(q.y), int(q.z), int(q.w)};
#pragma unroll
          for (int i = 0; i < kRowTiles; ++i)
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                false, a[i][h], true, b, acc[i][j], false);
        }
      }
    }
    // Element l of a lane is row 2 l + half, token `sub` of the tile.
    float token_sum[kTokTiles];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j)
      token_sum[j] = s_sum[g & 1][wave_tok + j * tok_step + sub];
#pragma unroll
    for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        const float2 sc = s_scale[g & 1][wave_row + i * 16 + 2 * l + half];
#pragma unroll
        for (int j = 0; j < kTokTiles; ++j) {
          total[i][j][l] = fmaf(static_cast<float>(acc[i][j][l]), sc.x,
                                fmaf(token_sum[j], sc.y, total[i][j][l]));
          acc[i][j][l] = 0;
        }
      }
    }
  }

  // Transposed through LDS, so a wave stores 32 outputs of one token at once:
  // a whole cache line. Rows are padded to spread the bank conflicts.
  __syncthreads();
  // Waves of the two token halves take turns in the four row slots.
#pragma unroll
  for (int turn = 0; turn < 2; ++turn) {
    if ((wave & 1) == turn) {
      float (*out)[kPad] = smem.out[wave >> 1];
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        const int token = token0 + wave_tok + j * tok_step;
        const float x_scale =
            token + sub < batch ? x_scales[token + sub] : 0.0F;
#pragma unroll
        for (int i = 0; i < kRowTiles; ++i) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            out[sub][i * 16 + 2 * l + half] = total[i][j][l] * x_scale;
        }
        __builtin_amdgcn_wave_barrier();
        const int row = w.first + wave_row + lane;
#pragma unroll
        for (int t = 0; t < 16; ++t) {
          if (row < w.rows && token + t < batch)
            w.y[std::size_t(token + t) * w.rows + row] = out[t][lane];
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
    __syncthreads();
  }
}

}  // namespace

bool LaunchPackedGemm(std::span<const Projection> projections,
                      const DeviceActivations& x, std::uint32_t rows,
                      hipStream_t stream, std::uint32_t sweep) {
  Parts parts;
  std::uint32_t row_blocks = 0;
  if (rows == 0 || sweep == 0 || !Collect(projections, &parts, &row_blocks))
    return false;
  const auto launch = [&]<bool kPartial>(std::uint32_t first,
                                         std::uint32_t count) {
    Parts some = parts;
    for (auto& part : some.at)
      part.y += std::size_t{first} * part.rows;
    const std::size_t cols = projections[0].w.cols;
    const std::uint32_t tok_blocks = (count + kTokens - 1) / kTokens;
    GemmKernel<kPartial><<<row_blocks * tok_blocks, kThreads, 0, stream>>>(
        some, reinterpret_cast<const uint4*>(x.codes) + first * (cols / 16),
        x.sums + first * (cols / kGroup), x.scale + first,
        static_cast<int>(cols), static_cast<int>(count),
        static_cast<int>(row_blocks), static_cast<int>(tok_blocks),
        static_cast<int>(std::min(sweep, tok_blocks)));
  };
  const std::uint32_t whole = rows / kTokens * kTokens;
  if (whole != 0)
    launch.template operator()<false>(0, whole);
  if (whole != rows)
    launch.template operator()<true>(whole, rows - whole);
  CheckLaunch("PackedGemm");
  return true;
}

void Project(std::initializer_list<Projection> projections,
             const DeviceActivations& x, std::uint32_t rows,
             hipStream_t stream) {
  const std::span<const Projection> all(projections.begin(),
                                        projections.size());
  if (!(rows <= kMaxGemvRows ? LaunchPackedGemv(all, x, rows, stream)
                             : LaunchPackedGemm(all, x, rows, stream)))
    throw std::logic_error("muse_glimmer: unsupported projection");
}

}  // namespace gufo::models::muse_glimmer::rocm
