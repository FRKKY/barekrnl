#include "crates/glimmer/hip/layers.hpp"

#include <stdexcept>

#include "crates/glimmer/hip/device.hip.hpp"

namespace gufo::models::muse_glimmer::rocm {
namespace {

constexpr std::uint32_t kGroupsPerWave = kMaxNormColumns / kGroup / kWaves;

// Row layout of these kernels: wave w takes groups w, w + 8, ... and lane l
// columns 8 l .. 8 l + 7 of each.

__global__ void __launch_bounds__(kThreads)
    EmbedKernel(const std::uint32_t* codes, const std::uint16_t* scales,
                const std::uint16_t* offsets, const std::int32_t* tokens,
                float* x, std::uint32_t cols, float eps, bool normalize) {
  __shared__ float scratch[kWaves];
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t groups = cols / kGroup;
  const auto token = static_cast<std::size_t>(tokens[blockIdx.x]);
  codes += token * (cols / 8);
  scales += token * groups;
  offsets += token * groups;
  x += std::size_t{blockIdx.x} * cols;
  float value[kGroupsPerWave][8];
  float squares = 0.0F;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
    if (g < groups) {
      const std::uint32_t word = codes[g * kLanes + lane];
      const float scale = Half(scales[g]);
      const float offset = Half(offsets[g]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        value[n][i] =
            (static_cast<float>((word >> (4 * i)) & 15U) + offset) * scale;
        squares = fmaf(value[n][i], value[n][i], squares);
      }
    }
  }
  const float scale =
      normalize ? 1.0F / sqrtf(BlockSum(squares, scratch) / cols + eps) : 1.0F;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
    if (g < groups) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i)
        x[g * kGroup + lane * 8 + i] = value[n][i] * scale;
    }
  }
}

__global__ void __launch_bounds__(kThreads) AddNormKernel(AddNormArgs a) {
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t groups = a.cols / kGroup;
  float* x = a.x + std::size_t{row} * a.cols;
  const auto column = [&](std::uint32_t g, std::uint32_t i) {
    return g * kGroup + lane * 8 + i;
  };
  float value[kGroupsPerWave][8];
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      value[n][i] = g < groups ? x[column(g, i)] : 0.0F;
  }
  if (a.add != nullptr) {
    const float* add = a.add + std::size_t{row} * a.cols;
    float addend[kGroupsPerWave][8];
    float squares = 0.0F;
#pragma unroll
    for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
      const std::uint32_t g = wave + n * kWaves;
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        addend[n][i] = g < groups ? add[column(g, i)] : 0.0F;
        squares = fmaf(addend[n][i], addend[n][i], squares);
      }
    }
    const float scale =
        1.0F / sqrtf(BlockSum(squares, scratch) / a.cols + a.add_eps);
#pragma unroll
    for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
      const std::uint32_t g = wave + n * kWaves;
      if (g < groups) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          value[n][i] += addend[n][i] * (scale * a.add_gain[column(g, i)]);
          x[column(g, i)] = value[n][i];
        }
      }
    }
  }
  float squares = 0.0F;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      squares = fmaf(value[n][i], value[n][i], squares);
  }
  const float scale = 1.0F / sqrtf(BlockSum(squares, scratch) / a.cols + a.eps);
  float top = 0.0F;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      value[n][i] *= g < groups ? scale * a.gain[column(g, i)] : 0.0F;
      top = fmaxf(top, fabsf(value[n][i]));
    }
  }
  if (a.out_float != nullptr) {
    float* out = a.out_float + std::size_t{row} * a.cols;
    const bool write_q8 = a.out_q8.codes != nullptr;
    const std::uint32_t sbs_per_row = a.cols / 32;
#pragma unroll
    for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
      const std::uint32_t g = wave + n * kWaves;
      if (g < groups) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          out[column(g, i)] = value[n][i];
        if (write_q8) {
          float sb_top = 0.0F;
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            sb_top = fmaxf(sb_top, fabsf(value[n][i]));
          sb_top = fmaxf(sb_top, __shfl_xor(sb_top, 1, 32));
          sb_top = fmaxf(sb_top, __shfl_xor(sb_top, 2, 32));
          const float sb_scale = sb_top * (1.0F / 127.0F);
          const float sb_inv = sb_top > 0.0F ? (127.0F / sb_top) : 0.0F;
          std::uint32_t w0 = 0;
          std::uint32_t w1 = 0;
          int qsum = 0;
#pragma unroll
          for (std::uint32_t i = 0; i < 4; ++i) {
            const int q0 = static_cast<int>(
                fminf(fmaxf(rintf(value[n][i] * sb_inv), -127.0F), 127.0F));
            const int q1 = static_cast<int>(
                fminf(fmaxf(rintf(value[n][4 + i] * sb_inv), -127.0F), 127.0F));
            w0 |= (static_cast<std::uint32_t>(q0) & 0xFFU) << (8U * i);
            w1 |= (static_cast<std::uint32_t>(q1) & 0xFFU) << (8U * i);
            qsum += q0 + q1;
          }
          const std::size_t sb_idx =
              std::size_t{row} * sbs_per_row + std::size_t{g} * 8 + (lane >> 2);
          const std::uint32_t sub_lane = lane & 3U;
          a.out_q8.codes[sb_idx * 8 + sub_lane * 2] = w0;
          a.out_q8.codes[sb_idx * 8 + sub_lane * 2 + 1] = w1;
          qsum += __shfl_xor(qsum, 1, 32);
          qsum += __shfl_xor(qsum, 2, 32);
          if (sub_lane == 0U) {
            a.out_q8.scales[sb_idx] = sb_scale;
            a.out_q8.sums[sb_idx] = sb_scale * static_cast<float>(qsum);
          }
        }
      }
    }
    return;
  }
  const float step = ActivationScale(BlockMax(top, scratch));
  if (threadIdx.x == 0)
    a.out.scale[row] = a.out.blocks != nullptr ? 1.0F : step;
#pragma unroll
  for (std::uint32_t n = 0; n < kGroupsPerWave; ++n) {
    const std::uint32_t g = wave + n * kWaves;
    if (g < groups)
      StoreActivationGroup(value[n], step, g,
                           a.out.codes + std::size_t{row} * (a.cols / 4),
                           a.out.sums + std::size_t{row} * groups,
                           a.out.blocks != nullptr
                               ? a.out.blocks + std::size_t{row} * (a.cols / 32)
                               : nullptr);
  }
}

__device__ __forceinline__ float SwiGlu(float gate, float up) {
  return gate / (1.0F + expf(-gate)) * up;
}

__global__ void __launch_bounds__(kThreads)
    SwiGluKernel(const float* gate, const float* up, DeviceActivations out,
                 std::uint32_t cols) {
  __shared__ float scratch[kWaves];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t groups = cols / kGroup;
  gate += std::size_t{row} * cols;
  up += std::size_t{row} * cols;
  float top = 0.0F;
  for (std::uint32_t g = threadIdx.x / kLanes; g < groups; g += kWaves) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t at = g * kGroup + lane * 8 + i;
      top = fmaxf(top, fabsf(SwiGlu(gate[at], up[at])));
    }
  }
  const float step = ActivationScale(BlockMax(top, scratch));
  if (threadIdx.x == 0)
    out.scale[row] = out.blocks != nullptr ? 1.0F : step;
  for (std::uint32_t g = threadIdx.x / kLanes; g < groups; g += kWaves) {
    float value[8];
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i) {
      const std::uint32_t at = g * kGroup + lane * 8 + i;
      value[i] = SwiGlu(gate[at], up[at]);
    }
    StoreActivationGroup(value, step, g,
                         out.codes + std::size_t{row} * (cols / 4),
                         out.sums + std::size_t{row} * groups,
                         out.blocks != nullptr
                             ? out.blocks + std::size_t{row} * (cols / 32)
                             : nullptr);
  }
}

__global__ void SwiGluFloatKernel(const float* gate, const float* up,
                                  float* out, std::size_t count) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x)
    out[i] = SwiGlu(gate[i], up[i]);
}

__global__ void __launch_bounds__(kThreads)
    SwiGluQ8Kernel(const float* __restrict__ gate, const float* __restrict__ up,
                   float* out_float, Q8Activations out_q8, std::uint32_t cols) {
  const std::uint32_t groups = cols / kGroup;
  const std::uint32_t row = blockIdx.x / groups;
  const std::uint32_t g = blockIdx.x % groups;
  const std::uint32_t wave = threadIdx.x / kLanes;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::size_t sb_idx =
      std::size_t{row} * (cols / 32) + std::size_t{g} * 8 + wave;
  const std::size_t idx = sb_idx * 32 + lane;
  const float v = SwiGlu(gate[idx], up[idx]);
  if (out_float != nullptr)
    out_float[idx] = v;
  const float top = WaveMax(fabsf(v));
  const float scale = top * (1.0F / 127.0F);
  const float inv = top > 0.0F ? (127.0F / top) : 0.0F;
  const int q = static_cast<int>(fminf(fmaxf(rintf(v * inv), -127.0F), 127.0F));
  const std::uint32_t b0 = static_cast<std::uint32_t>(q) & 0xFFU;
  const std::uint32_t b1 = __shfl_xor(b0, 1, 32);
  const std::uint32_t b2 = __shfl_xor(b0, 2, 32);
  const std::uint32_t b3 = __shfl_xor(b1, 2, 32);
  if ((lane & 3U) == 0U) {
    out_q8.codes[sb_idx * 8 + (lane >> 2U)] =
        b0 | (b1 << 8U) | (b2 << 16U) | (b3 << 24U);
  }
  int qsum = q;
#pragma unroll
  for (int step = 16; step > 0; step >>= 1)
    qsum += __shfl_xor(qsum, step, 32);
  if (lane == 0) {
    out_q8.scales[sb_idx] = scale;
    out_q8.sums[sb_idx] = scale * static_cast<float>(qsum);
  }
}

__global__ void CapKernel(float* logits, std::size_t count, float multiplier,
                          float cap) {
  for (std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
       i < count; i += std::size_t{gridDim.x} * blockDim.x)
    logits[i] = cap * tanhf(logits[i] * multiplier / cap);
}

__global__ void __launch_bounds__(kThreads)
    ArgmaxKernel(const float* logits, std::int32_t* best, std::uint32_t cols) {
  __shared__ float tops[kThreads];
  __shared__ std::uint32_t indices[kThreads];
  const std::uint32_t id = threadIdx.x;
  logits += std::size_t{blockIdx.x} * cols;
  float top = -INFINITY;
  std::uint32_t index = id;
  for (std::uint32_t i = id; i < cols; i += kThreads) {
    if (logits[i] > top) {
      top = logits[i];
      index = i;
    }
  }
  tops[id] = top;
  indices[id] = index;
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
  if (id == 0)
    best[blockIdx.x] = static_cast<std::int32_t>(indices[0]);
}

/// One wave per head: lane l holds components l + 32 e, e < 4.
__global__ void __launch_bounds__(kThreads) PrepareKernel(PrepareArgs a) {
  constexpr std::uint32_t kQuarters = kHeadDim / kLanes;
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t heads = a.heads;
  const std::uint32_t position = a.first_position + row;
  const std::size_t tile = position / kKeyTile % a.cache.ring_tiles;
  const std::uint32_t slot = position % kKeyTile;
  // Rotary pairs (l, l + 64) and (l + 32, l + 96), or with interleaved_rope
  // components (2p, 2p + 1): lane l holds component l + 32 e, whose pair is p =
  // (l + 32 e) / 2 and whose partner is on the neighboring lane.
  float sine[4] = {0.0F, 0.0F, 0.0F, 0.0F};
  float cosine[4] = {1.0F, 1.0F, 1.0F, 1.0F};
  if (a.turns != nullptr) {
    const std::uint32_t angles = a.interleaved_rope ? 4 : 2;
#pragma unroll
    for (std::uint32_t e = 0; e < 4; ++e) {
      if (e < angles) {
        const std::uint32_t pair =
            a.interleaved_rope ? (lane + 32 * e) / 2 : lane + 32 * e;
        const double turns = position * a.turns[pair];
        sincospif(2.0F * static_cast<float>(turns - floor(turns)), &sine[e],
                  &cosine[e]);
      }
    }
  }
  for (std::uint32_t job = threadIdx.x / kLanes; job < heads + 2 * a.kv_heads;
       job += kWaves) {
    const bool query = job < heads;
    const bool value_job = job >= heads + a.kv_heads;
    const std::uint32_t head = query       ? job
                               : value_job ? job - heads - a.kv_heads
                                           : job - heads;
    const float* source =
        (query ? a.q + std::size_t{row} * heads * kHeadDim
               : (value_job ? a.v : a.k) +
                     std::size_t{row} * a.kv_heads * kHeadDim) +
        head * kHeadDim;
    float c[kQuarters];
#pragma unroll
    for (std::uint32_t e = 0; e < kQuarters; ++e)
      c[e] = source[lane + 32 * e];
    if (!value_job) {
      float squares = 0.0F;
#pragma unroll
      for (std::uint32_t e = 0; e < kQuarters; ++e)
        squares = fmaf(c[e], c[e], squares);
      float scale = 1.0F / sqrtf(WaveSum(squares) / kHeadDim + a.eps);
      if (query) {
        // qk_scale / sqrt(128) * log2(e): scores then exponentiate base 2.
        scale *= a.qk_scale * (1.44269504F / 11.3137085F);
      }
      const float* gain = query ? a.q_gain : a.k_gain;
#pragma unroll
      for (std::uint32_t e = 0; e < kQuarters; ++e)
        c[e] *= gain != nullptr ? scale * gain[lane + 32 * e] : scale;
      if (a.interleaved_rope) {
        if (a.turns != nullptr) {
#pragma unroll
          for (std::uint32_t e = 0; e < kQuarters; ++e) {
            const float other = __shfl_xor(c[e], 1, 32);
            c[e] = (lane & 1U) == 0U ? c[e] * cosine[e] - other * sine[e]
                                     : c[e] * cosine[e] + other * sine[e];
          }
        }
      } else {
#pragma unroll
        for (std::uint32_t e = 0; e < 2; ++e) {
          const float low = c[e];
          const float high = c[e + 2];
          c[e] = low * cosine[e] - high * sine[e];
          c[e + 2] = high * cosine[e] + low * sine[e];
        }
      }
    }
    if (query) {
      auto* out = reinterpret_cast<__half*>(a.q_out) +
                  (std::size_t{row} * heads + head) * kHeadDim;
#pragma unroll
      for (std::uint32_t e = 0; e < kQuarters; ++e)
        out[lane + 32 * e] = SaturateToHalf(c[e]);
      continue;
    }
    if (a.int4_kv) {
      // QuantizeKv: every 32 consecutive components, so one `e`.
#pragma unroll
      for (std::uint32_t e = 0; e < kQuarters; ++e) {
        const float high = WaveMax(c[e]);
        const float low = -WaveMax(-c[e]);
        const float span = high - low > 0.0F ? high - low : fabsf(high);
        float scale = RoundToHalf(fmaxf(span / 15.0F, 0x1p-24F));
        float offset = RoundToHalf(low / scale);
        if (!isfinite(offset)) {  // as in the reference's QuantizeKv
          scale = RoundToHalf(fmaxf(fabsf(low) * 0x1p-15F, 0x1p-24F));
          offset = RoundToHalf(low / scale);
        }
        const std::uint32_t code = static_cast<std::uint32_t>(
            fminf(fmaxf(rintf(c[e] / scale - offset), 0.0F), 15.0F));
        if (a.cache.packed) {
          std::uint32_t word = code << (4U * (lane & 7U));
          word |= __shfl_xor(word, 1, 32);
          word |= __shfl_xor(word, 2, 32);
          word |= __shfl_xor(word, 4, 32);
          const std::size_t g_idx =
              ((tile * a.kv_heads + head) * kKeyTile + slot) * kKvGroups + e;
          if ((lane & 7U) == 0U) {
            auto* out_codes = reinterpret_cast<std::uint32_t*>(
                value_job ? a.cache.v : a.cache.k);
            out_codes[g_idx * 4 + (lane >> 3U)] = word;
          }
          if (lane == 0U) {
            const std::uint16_t s_bits =
                __builtin_bit_cast(std::uint16_t, __float2half(scale));
            const std::uint16_t o_bits =
                __builtin_bit_cast(std::uint16_t, __float2half(offset));
            (value_job ? a.cache.v_meta : a.cache.k_meta)[g_idx] =
                std::uint32_t{s_bits} | (std::uint32_t{o_bits} << 16U);
          }
        } else {
          c[e] = (static_cast<float>(code) + offset) * scale;
        }
      }
      if (a.cache.packed)
        continue;
    }
    const std::size_t base = (tile * a.kv_heads + head) * kKeyTile * kHeadDim;
    auto* out = reinterpret_cast<__half*>(value_job ? a.cache.v : a.cache.k);
#pragma unroll
    for (std::uint32_t e = 0; e < kQuarters; ++e) {
      const std::uint32_t dim = lane + 32 * e;
      out[base + (value_job ? dim * kKeyTile + slot : slot * kHeadDim + dim)] =
          SaturateToHalf(c[e]);
    }
  }
}

}  // namespace

void EmbedTokens(const DeviceTable& embedding, const std::int32_t* tokens,
                 float* x, std::uint32_t rows, float eps, hipStream_t stream,
                 bool normalize) {
  if (embedding.cols > kMaxNormColumns)
    throw std::invalid_argument("EmbedTokens: row too wide");
  EmbedKernel<<<rows, kThreads, 0, stream>>>(embedding.codes, embedding.scale,
                                             embedding.offset, tokens, x,
                                             embedding.cols, eps, normalize);
  CheckLaunch("EmbedTokens");
}

void AddNormQuantize(const AddNormArgs& args, hipStream_t stream) {
  if (args.cols > kMaxNormColumns || args.cols % kGroup != 0)
    throw std::invalid_argument("AddNormQuantize: unsupported width");
  AddNormKernel<<<args.rows, kThreads, 0, stream>>>(args);
  CheckLaunch("AddNormQuantize");
}

void SwiGluQuantize(const float* gate, const float* up,
                    const DeviceActivations& out, std::uint32_t rows,
                    std::uint32_t cols, hipStream_t stream) {
  SwiGluKernel<<<rows, kThreads, 0, stream>>>(gate, up, out, cols);
  CheckLaunch("SwiGluQuantize");
}

void SwiGluFloat(const float* gate, const float* up, float* out,
                 std::size_t count, hipStream_t stream) {
  const std::size_t blocks = (count + kThreads - 1) / kThreads;
  SwiGluFloatKernel<<<static_cast<std::uint32_t>(blocks < 4096 ? blocks : 4096),
                      kThreads, 0, stream>>>(gate, up, out, count);
  CheckLaunch("SwiGluFloat");
}

void SwiGluQ8(const float* gate, const float* up, float* out_float,
              Q8Activations out_q8, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream) {
  SwiGluQ8Kernel<<<rows*(cols / kGroup), kThreads, 0, stream>>>(
      gate, up, out_float, out_q8, cols);
  CheckLaunch("SwiGluQ8");
}

void CapLogits(float* logits, std::size_t count, float multiplier, float cap,
               hipStream_t stream) {
  const std::size_t blocks = (count + kThreads - 1) / kThreads;
  CapKernel<<<static_cast<std::uint32_t>(blocks < 1024 ? blocks : 1024),
              kThreads, 0, stream>>>(logits, count, multiplier, cap);
  CheckLaunch("CapLogits");
}

void ArgmaxRows(const float* logits, std::int32_t* best, std::uint32_t rows,
                std::uint32_t cols, hipStream_t stream) {
  ArgmaxKernel<<<rows, kThreads, 0, stream>>>(logits, best, cols);
  CheckLaunch("ArgmaxRows");
}

void PrepareAttention(const PrepareArgs& args, hipStream_t stream) {
  PrepareKernel<<<args.rows, kThreads, 0, stream>>>(args);
  CheckLaunch("PrepareAttention");
}

}  // namespace gufo::models::muse_glimmer::rocm
