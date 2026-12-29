#include "crates/glimmer/hip/draft_layers.hpp"

#include <stdexcept>

#include "crates/glimmer/hip/attend.hip.hpp"
#include "crates/glimmer/hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

__device__ __forceinline__ float Brain(std::uint16_t bits) {
  return __builtin_bit_cast(float, std::uint32_t{bits} << 16);
}

__global__ void AddKernel(float* y, const float* x, std::size_t count) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x)
    y[i] += x[i];
}

__global__ void __launch_bounds__(kThreads)
    ResidualNormKernel(float* x, const float* add, const float* gain, float eps,
                       float* out, std::uint32_t cols) {
  __shared__ float scratch[kWaves];
  const std::size_t at = std::size_t{blockIdx.x} * cols;
  float squares = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads) {
    float value = x[at + i];
    if (add != nullptr) {
      value += add[at + i];
      x[at + i] = value;
    }
    squares = fmaf(value, value, squares);
  }
  const float scale = 1.0F / sqrtf(BlockSum(squares, scratch) / cols + eps);
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads)
    out[at + i] = x[at + i] * scale * gain[i];
}

using v16y = __bf16 __attribute__((ext_vector_type(16)));

/// Four values rounded to bfloat16, ties to even.
__device__ __forceinline__ uint2 ToBrain(float4 x) {
  const auto round = [](float value) {
    const auto bits = __builtin_bit_cast(std::uint32_t, value);
    return (bits + 0x7FFFU + (bits >> 16 & 1U)) >> 16;
  };
  return make_uint2(round(x.x) | round(x.y) << 16, round(x.z) | round(x.w)
                                                                    << 16);
}

/// One block per group of kRowGroup matrix rows and tile of 16 input rows; a
/// wave per 16 matrix rows; lanes and elements as in PackedGemv.
__global__ void __launch_bounds__(kThreads)
    BrainKernel(const uint4* __restrict__ matrix, int m,
                const float4* __restrict__ x, float* __restrict__ y, int rows,
                int cols) {
  constexpr int kTile = 16;
  constexpr int kStage = static_cast<int>(kBrainUnit);
  constexpr int kChunks = kStage / 8;  // of a matrix row
  constexpr int kParts = kStage / 4;   // of an input row
  static_assert(kTile * kParts == static_cast<int>(kThreads));
  // Two stages of columns: one in use while the next is written.
  __shared__ uint2 s_x[2][kTile][kParts];
  constexpr int kTall = static_cast<int>(kRowGroup);
  const int groups = (m + kTall - 1) / kTall;
  const int first = static_cast<int>(blockIdx.x) % groups * kTall;
  const int row0 = static_cast<int>(blockIdx.x) / groups * kTile;
  const int tall = min(kTall, m - first);
  const int count = min(kTile, rows - row0);
  const int stages = cols / kStage;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int sub = lane % kTile;
  const int half = lane / kTile;
  const int tile = tid / 32 * kTile;
  const bool live = tile + sub < tall;
  const uint4* const from = matrix + std::size_t(first) * (cols / 8) +
                            (live ? tile + sub : 0) * kChunks;
  const int x_row = tid / kParts;
  const int x_part = tid % kParts;
  const float4* const x_from =
      x + std::size_t(row0 + x_row) * (cols / 4) + x_part;
  // Pairs of parts are permuted so that a read covers every bank.
  const auto bank = [](int row, int part) { return part ^ (row % 8 * 2); };

  uint2 x_next = make_uint2(0, 0);
  const auto fetch = [&](int stage) {
    if (x_row < count)
      x_next = ToBrain(x_from[stage * kParts]);
  };
  uint4 next[kChunks];
  const auto fetch_matrix = [&](int stage) {
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      next[c] = from[std::size_t(stage) * tall * kChunks + c];
  };
  v8f sum{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  fetch(0);
  fetch_matrix(0);
  s_x[0][x_row][bank(x_row, x_part)] = x_next;
  if (stages > 1)
    fetch(1);
  for (int stage = 0; stage < stages; ++stage) {
    const int cur = stage & 1;
    uint4 now[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      now[c] = next[c];
    if (stage + 1 < stages)
      fetch_matrix(stage + 1);
    __syncthreads();
    if (stage + 1 < stages)
      s_x[cur ^ 1][x_row][bank(x_row, x_part)] = x_next;
    if (stage + 2 < stages)
      fetch(stage + 2);
    // Keeps the loads above the products, which then hide their latency.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int c = 0; c < kChunks; c += 2) {
      const uint4 a[2] = {now[c], now[c + 1]};
      uint2 q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        q[i] = s_x[cur][sub][bank(sub, c * 2 + i)];
      v16y left;
      v16y right;
      __builtin_memcpy(&left, a, sizeof(left));
      __builtin_memcpy(&right, q, sizeof(right));
      sum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(left, right, sum);
    }
  }
  if (sub >= count)
    return;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = tile + 2 * i + half;
    if (row < tall)
      y[std::size_t(row0 + sub) * m + first + row] = sum[i];
  }
}

__global__ void __launch_bounds__(kThreads)
    ConvolveKernel(DeviceConv conv, std::uint32_t side, const float* dynamic,
                   const float* x, float* y, std::uint32_t cols) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t groups = cols / kConvGroup;
  const std::uint16_t* base = conv.base + std::size_t{side} * kConvTaps * cols;
  dynamic += (std::size_t{row} * 2 + side) * kConvTaps * groups;
  x += std::size_t{row} * cols;
  y += std::size_t{row} * cols;
  const bool first = row % kDraftBlock == 0;
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads) {
    const std::uint32_t group = i / kConvGroup;
    float value = (dynamic[group] + Brain(base[i])) * x[i];
    if (!first)
      value += (dynamic[groups + group] + Brain(base[cols + i])) *
               x[static_cast<std::ptrdiff_t>(i) - cols];
    y[i] = value;
  }
}

__global__ void __launch_bounds__(kThreads)
    ConvolveQuantizeKernel(DeviceConv conv, const float* dynamic,
                           const float* x, DeviceActivations out,
                           std::uint32_t cols) {
  constexpr std::uint32_t kGroupsPerWave = kMaxNormColumns / kGroup / kWaves;
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t cgroups = cols / kConvGroup;
  const std::uint16_t* base = conv.base;  // side 0
  dynamic += std::size_t{row} * 2 * kConvTaps * cgroups;
  x += std::size_t{row} * cols;
  const bool first = row % kDraftBlock == 0;
  float value[kGroupsPerWave][8];
  float top = 0.0F;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
    if (g < groups) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t col = g * kGroup + lane * 8 + i;
        const std::uint32_t cg = col / kConvGroup;
        float v = (dynamic[cg] + Brain(base[col])) * x[col];
        if (!first)
          v += (dynamic[cgroups + cg] + Brain(base[cols + col])) *
               x[static_cast<std::ptrdiff_t>(col) - cols];
        value[n][i] = v;
        top = fmaxf(top, fabsf(v));
      }
    }
  }
  const float scale = ActivationScale(BlockMax(top, scratch));
  if (threadIdx.x == 0)
    out.scale[row] = scale;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
    if (g < groups)
      StoreActivationGroup(value[n], scale, g,
                           out.codes + std::size_t{row} * (cols / 4),
                           out.sums + std::size_t{row} * groups);
  }
}

__global__ void __launch_bounds__(kThreads)
    ConvolveResidualNormKernel(DeviceConv conv, const float* dynamic,
                               const float* in, float* x, const float* gain,
                               float eps, float* out, std::uint32_t cols) {
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t cgroups = cols / kConvGroup;
  const std::uint16_t* base = conv.base + std::size_t{kConvTaps} * cols;
  dynamic += (std::size_t{row} * 2 + 1) * kConvTaps * cgroups;
  in += std::size_t{row} * cols;
  x += std::size_t{row} * cols;
  out += std::size_t{row} * cols;
  const bool first = row % kDraftBlock == 0;
  float squares = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads) {
    const std::uint32_t cg = i / kConvGroup;
    float conv_val = (dynamic[cg] + Brain(base[i])) * in[i];
    if (!first)
      conv_val += (dynamic[cgroups + cg] + Brain(base[cols + i])) *
                  in[static_cast<std::ptrdiff_t>(i) - cols];
    const float value = x[i] + conv_val;
    x[i] = value;
    squares = fmaf(value, value, squares);
  }
  const float scale = 1.0F / sqrtf(BlockSum(squares, scratch) / cols + eps);
  for (std::uint32_t i = threadIdx.x; i < cols; i += kThreads)
    out[i] = x[i] * scale * gain[i];
}

constexpr std::uint32_t kAttendWaves = 4;

/// Block (kv head, quarter of the draft): 16 queries of four rows. Each wave
/// attends a part of the keys, then the waves merge their parts.
__global__ void __launch_bounds__(kAttendWaves* kLanes)
    BlockAttentionKernel(BlockAttentionArgs a) {
  constexpr std::uint32_t kRows = 16 / kDraftShare;
  constexpr std::uint32_t kParts = kDraftBlock / kRows;
  __shared__ float tops[kAttendWaves][16];
  __shared__ float sums[kAttendWaves][16];
  __shared__ float values[kAttendWaves][kSlices][8][kLanes];
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t kv = blockIdx.x / kParts;
  const std::uint32_t row = blockIdx.x % kParts * kRows + sub / kDraftShare;
  const std::size_t at =
      ((std::size_t{row} * a.kv_heads + kv) * kDraftShare + sub % kDraftShare) *
      kHeadDim;
  const std::uint32_t from =
      a.position + 1 > a.window ? a.position + 1 - a.window : 0;
  const std::uint32_t to = a.position + kDraftBlock;
  const std::uint32_t first = from / kKeyTile;
  const std::uint32_t tiles = (to + kKeyTile - 1) / kKeyTile - first;
  const auto bound = [&](std::uint32_t part) {
    return (first + tiles * part / kAttendWaves) * kKeyTile;
  };
  State st = Attend(a.cache, a.kv_heads, a.q + at, kv, max(from, bound(wave)),
                    min(to, bound(wave + 1)));
  if (lane < 16) {
    tops[wave][sub] = st.top;
    sums[wave][sub] = st.sum;
  }
  __syncthreads();
  float top = tops[0][sub];
#pragma unroll
  for (std::uint32_t w = 1; w < kAttendWaves; ++w)
    top = fmaxf(top, tops[w][sub]);
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t w = 0; w < kAttendWaves; ++w)
    sum += sums[w][sub] * __builtin_amdgcn_exp2f(tops[w][sub] - top);
  const float scale = __builtin_amdgcn_exp2f(st.top - top) / sum;
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l)
      values[wave][d][l][lane] = st.values[d][l] * scale;
  }
  __syncthreads();
  constexpr std::uint32_t kShareOfSlices = kSlices / kAttendWaves;
#pragma unroll
  for (std::uint32_t i = 0; i < kShareOfSlices; ++i) {
    const std::uint32_t d = wave * kShareOfSlices + i;
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      float value = values[0][d][l][lane];
#pragma unroll
      for (std::uint32_t w = 1; w < kAttendWaves; ++w)
        value += values[w][d][l][lane];
      a.out[at + d * 16 + 2 * l + lane / 16] = value;
    }
  }
}

__global__ void __launch_bounds__(kThreads)
    CandidateKernel(const float* logits, std::int32_t* best,
                    std::uint32_t cols) {
  // Every thread's best kCandidates, then rounds of taking the best of all.
  __shared__ float tops[kThreads];
  __shared__ std::uint32_t indices[kThreads];
  const std::uint32_t id = threadIdx.x;
  logits += std::size_t{blockIdx.x} * cols;
  best += std::size_t{blockIdx.x} * kCandidates;
  float value[kCandidates];
  std::uint32_t index[kCandidates];
#pragma unroll
  for (std::uint32_t c = 0; c < kCandidates; ++c) {
    value[c] = -INFINITY;
    index[c] = 0xFFFFFFFFU;
  }
  for (std::uint32_t i = id; i < cols; i += kThreads) {
    float v = logits[i];
    if (!(v > value[kCandidates - 1]))
      continue;
    std::uint32_t at = i;
#pragma unroll
    for (std::uint32_t c = 0; c < kCandidates; ++c) {
      if (v > value[c]) {
        const float other = value[c];
        const std::uint32_t other_at = index[c];
        value[c] = v;
        index[c] = at;
        v = other;
        at = other_at;
      }
    }
  }
  std::uint32_t used = 0;
  for (std::uint32_t round = 0; round < kCandidates; ++round) {
    tops[id] = used < kCandidates ? value[used] : -INFINITY;
    indices[id] = used < kCandidates ? index[used] : 0xFFFFFFFFU;
    __syncthreads();
    for (std::uint32_t step = kThreads / 2; step > 0; step /= 2) {
      if (id < step) {
        const float other = tops[id + step];
        const std::uint32_t other_index = indices[id + step];
        if (other > tops[id] ||
            (other == tops[id] && other_index < indices[id])) {
          tops[id] = other;
          indices[id] = other_index;
        }
      }
      __syncthreads();
    }
    const std::uint32_t winner = indices[0];
    if (id == 0)
      best[round] = static_cast<std::int32_t>(winner < cols ? winner : 0);
    if (used < kCandidates && index[used] == winner)
      ++used;
    __syncthreads();
  }
}

struct CandidatePair {
  float value;
  std::uint32_t index;
};

constexpr std::uint32_t kCandidateSplits = 4;

__global__ void __launch_bounds__(kThreads)
    CandidateSplitKernel(const float* logits, CandidatePair* partials,
                         std::uint32_t cols) {
  __shared__ float tops[kThreads];
  __shared__ std::uint32_t indices[kThreads];
  const std::uint32_t id = threadIdx.x;
  const std::uint32_t row = blockIdx.x / kCandidateSplits;
  const std::uint32_t split = blockIdx.x % kCandidateSplits;
  const std::uint32_t begin = cols * split / kCandidateSplits;
  const std::uint32_t end = cols * (split + 1) / kCandidateSplits;
  logits += std::size_t{row} * cols;
  partials += std::size_t{blockIdx.x} * kCandidates;
  float value[kCandidates];
  std::uint32_t index[kCandidates];
#pragma unroll
  for (std::uint32_t c = 0; c < kCandidates; ++c) {
    value[c] = -INFINITY;
    index[c] = 0xFFFFFFFFU;
  }
  for (std::uint32_t i = begin + id; i < end; i += kThreads) {
    float v = logits[i];
    if (!(v > value[kCandidates - 1]))
      continue;
    std::uint32_t at = i;
#pragma unroll
    for (std::uint32_t c = 0; c < kCandidates; ++c) {
      if (v > value[c]) {
        const float other = value[c];
        const std::uint32_t other_at = index[c];
        value[c] = v;
        index[c] = at;
        v = other;
        at = other_at;
      }
    }
  }
  std::uint32_t used = 0;
  for (std::uint32_t round = 0; round < kCandidates; ++round) {
    tops[id] = used < kCandidates ? value[used] : -INFINITY;
    indices[id] = used < kCandidates ? index[used] : 0xFFFFFFFFU;
    __syncthreads();
    for (std::uint32_t step = kThreads / 2; step > 0; step /= 2) {
      if (id < step) {
        const float other = tops[id + step];
        const std::uint32_t other_index = indices[id + step];
        if (other > tops[id] ||
            (other == tops[id] && other_index < indices[id])) {
          tops[id] = other;
          indices[id] = other_index;
        }
      }
      __syncthreads();
    }
    const std::uint32_t winner = indices[0];
    if (id == 0)
      partials[round] = {tops[0], winner};
    if (used < kCandidates && index[used] == winner)
      ++used;
    __syncthreads();
  }
}

__global__ void __launch_bounds__(kCandidateSplits* kCandidates)
    CandidateMergeKernel(const CandidatePair* partials, std::int32_t* best,
                         std::uint32_t cols) {
  constexpr std::uint32_t kTotal = kCandidateSplits * kCandidates;
  __shared__ float vals[kTotal];
  __shared__ std::uint32_t idxs[kTotal];
  const std::uint32_t id = threadIdx.x;
  const CandidatePair p = partials[std::size_t{blockIdx.x} * kTotal + id];
  vals[id] = p.value;
  idxs[id] = p.index;
  __syncthreads();
  best += std::size_t{blockIdx.x} * kCandidates;
  bool taken = false;
  for (std::uint32_t round = 0; round < kCandidates; ++round) {
    __shared__ float tops[kTotal];
    __shared__ std::uint32_t indices[kTotal];
    tops[id] = taken ? -INFINITY : vals[id];
    indices[id] = taken ? 0xFFFFFFFFU : idxs[id];
    __syncthreads();
    for (std::uint32_t step = kTotal / 2; step > 0; step /= 2) {
      if (id < step) {
        const float other = tops[id + step];
        const std::uint32_t other_index = indices[id + step];
        if (other > tops[id] ||
            (other == tops[id] && other_index < indices[id])) {
          tops[id] = other;
          indices[id] = other_index;
        }
      }
      __syncthreads();
    }
    const std::uint32_t winner = indices[0];
    if (id == 0)
      best[round] = static_cast<std::int32_t>(winner < cols ? winner : 0);
    if (!taken && idxs[id] == winner)
      taken = true;
    __syncthreads();
  }
}

/// Thread (previous, next).
__global__ void __launch_bounds__(kThreads) ScoreKernel(SelectorArgs a) {
  static_assert(kThreads == kCandidates * kCandidates);
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t previous = threadIdx.x / kCandidates;
  const std::uint32_t next = threadIdx.x % kCandidates;
  const std::uint32_t in_block = row % (kDraftBlock - 1);
  const std::size_t before =
      in_block == 0
          ? a.anchors[row / (kDraftBlock - 1)]
          : a.candidates[std::size_t{row - 1} * kCandidates + previous];
  const std::size_t token = a.candidates[std::size_t{row} * kCandidates + next];
  const std::uint16_t* from = a.predecessor + before * a.rank;
  const std::uint16_t* to = a.successor + token * a.rank;
  const float* condition = a.condition + std::size_t{row} * a.rank;
  float score = a.logits[std::size_t{row} * a.vocab + token];
  for (std::uint32_t r = 0; r < a.rank; ++r)
    score = fmaf(condition[r] * Brain(from[r]), Brain(to[r]), score);
  a.scores[std::size_t{row} * kThreads + threadIdx.x] = score;
}

}  // namespace

void AddRows(float* y, const float* x, std::size_t count, hipStream_t stream) {
  const std::size_t blocks = (count + kThreads - 1) / kThreads;
  AddKernel<<<static_cast<std::uint32_t>(blocks < 1024 ? blocks : 1024),
              kThreads, 0, stream>>>(y, x, count);
  CheckLaunch("AddRows");
}

void ResidualNorm(float* x, const float* add, const float* gain, float eps,
                  float* out, std::uint32_t rows, std::uint32_t cols,
                  hipStream_t stream) {
  ResidualNormKernel<<<rows, kThreads, 0, stream>>>(x, add, gain, eps, out,
                                                    cols);
  CheckLaunch("ResidualNorm");
}

void MultiplyBrain(const std::uint16_t* matrix, std::uint32_t m, const float* x,
                   float* y, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream) {
  if (cols % kBrainUnit != 0)
    throw std::invalid_argument("MultiplyBrain: unsupported width");
  const std::uint32_t blocks =
      (m + kRowGroup - 1) / kRowGroup * ((rows + 15) / 16);
  BrainKernel<<<blocks, kThreads, 0, stream>>>(
      reinterpret_cast<const uint4*>(matrix), static_cast<int>(m),
      reinterpret_cast<const float4*>(x), y, static_cast<int>(rows),
      static_cast<int>(cols));
  CheckLaunch("MultiplyBrain");
}

void Convolve(const DeviceConv& conv, std::uint32_t side, const float* dynamic,
              const float* x, float* y, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream) {
  ConvolveKernel<<<rows, kThreads, 0, stream>>>(conv, side, dynamic, x, y,
                                                cols);
  CheckLaunch("Convolve");
}

void ConvolveQuantize(const DeviceConv& conv, const float* dynamic,
                      const float* x, const DeviceActivations& out,
                      std::uint32_t rows, std::uint32_t cols,
                      hipStream_t stream) {
  ConvolveQuantizeKernel<<<rows, kThreads, 0, stream>>>(conv, dynamic, x, out,
                                                        cols);
  CheckLaunch("ConvolveQuantize");
}

void ConvolveResidualNorm(const DeviceConv& conv, const float* dynamic,
                          const float* in, float* x, const float* gain,
                          float eps, float* out, std::uint32_t rows,
                          std::uint32_t cols, hipStream_t stream) {
  ConvolveResidualNormKernel<<<rows, kThreads, 0, stream>>>(
      conv, dynamic, in, x, gain, eps, out, cols);
  CheckLaunch("ConvolveResidualNorm");
}

void BlockAttention(const BlockAttentionArgs& args, hipStream_t stream) {
  BlockAttentionKernel<<<args.kv_heads * kDraftBlock * kDraftShare / 16,
                         kAttendWaves * kLanes, 0, stream>>>(args);
  CheckLaunch("BlockAttention");
}

void TopCandidates(const float* logits, std::int32_t* best, std::uint32_t rows,
                   std::uint32_t cols, hipStream_t stream, void* scratch) {
  if (scratch != nullptr && cols >= 65536 && rows <= 64) {
    auto* partials = static_cast<CandidatePair*>(scratch);
    CandidateSplitKernel<<<rows * kCandidateSplits, kThreads, 0, stream>>>(
        logits, partials, cols);
    CheckLaunch("TopCandidates split");
    CandidateMergeKernel<<<rows, kCandidateSplits * kCandidates, 0, stream>>>(
        partials, best, cols);
    CheckLaunch("TopCandidates merge");
    return;
  }
  CandidateKernel<<<rows, kThreads, 0, stream>>>(logits, best, cols);
  CheckLaunch("TopCandidates");
}

void ScoreCandidates(const SelectorArgs& args, std::uint32_t rows,
                     hipStream_t stream) {
  ScoreKernel<<<rows, kThreads, 0, stream>>>(args);
  CheckLaunch("ScoreCandidates");
}

}  // namespace gufo::models::muse_glimmer::rocm
