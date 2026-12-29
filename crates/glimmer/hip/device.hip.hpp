#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_HIP_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_HIP_HPP_

// Device helpers shared by the HIP sources. Blocks have 256 threads: eight
// waves of 32 lanes.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>

#include "crates/glimmer/hip/block_round.hpp"
#include "crates/glimmer/hip/packed_gemv.hpp"

namespace gufo::models::muse_glimmer::rocm {

inline constexpr std::uint32_t kGroup = 256;  ///< columns per weight scale
inline constexpr std::uint32_t kLanes = 32;
inline constexpr std::uint32_t kThreads = 256;
inline constexpr std::uint32_t kWaves = kThreads / kLanes;

inline void CheckLaunch(const char* what) {
  const hipError_t status = hipGetLastError();
  if (status != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
}

__device__ __forceinline__ float Half(std::uint16_t bits) {
  return __half2float(__builtin_bit_cast(__half, bits));
}
__device__ __forceinline__ float RoundToHalf(float value) {
  return __half2float(__float2half(value));
}
__device__ __forceinline__ __half SaturateToHalf(float value) {
  return __float2half(fminf(fmaxf(value, -65504.0F), 65504.0F));
}

__device__ __forceinline__ float WaveSum(float v) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    v += __shfl_xor(v, step, 32);
  return v;
}
__device__ __forceinline__ float WaveMax(float v) {
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    v = fmaxf(v, __shfl_xor(v, step, 32));
  return v;
}

/// Sum and maximum over the block; `scratch` is in LDS.
__device__ __forceinline__ float BlockSum(float v, float* scratch) {
  v = WaveSum(v);
  if (threadIdx.x % kLanes == 0)
    scratch[threadIdx.x / kLanes] = v;
  __syncthreads();
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t i = 0; i < kWaves; ++i)
    sum += scratch[i];
  __syncthreads();
  return sum;
}
__device__ __forceinline__ float BlockMax(float v, float* scratch) {
  v = WaveMax(v);
  if (threadIdx.x % kLanes == 0)
    scratch[threadIdx.x / kLanes] = v;
  __syncthreads();
  float top = scratch[0];
#pragma unroll
  for (std::uint32_t i = 1; i < kWaves; ++i)
    top = fmaxf(top, scratch[i]);
  __syncthreads();
  return top;
}

/// The trained activation scale of a row whose largest magnitude is `top`.
__device__ __forceinline__ float ActivationScale(float top) {
  return RoundToHalf(fmaxf(top / 127.0F, 0x1p-24F));
}

/// Called by a whole wave: lane l holds columns 8 l .. 8 l + 7 of group `g`.
/// `codes`, `sums` and `blocks` are the row's (DeviceActivations). With
/// `blocks`, every 32 columns round on their own scale and `scale` is unused.
__device__ __forceinline__ void StoreActivationGroup(const float (&values)[8],
                                                     float scale,
                                                     std::uint32_t g,
                                                     std::uint32_t* codes,
                                                     float* sums,
                                                     float* blocks = nullptr) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  if (blocks != nullptr) {  // 32 columns are lanes 4 b .. 4 b + 3
    float top = 0.0F;
#pragma unroll
    for (std::uint32_t i = 0; i < 8; ++i)
      top = fmaxf(top, fabsf(values[i]));
    top = fmaxf(top, __shfl_xor(top, 1, 32));
    top = fmaxf(top, __shfl_xor(top, 2, 32));
    scale = BlockStep(top);
  }
  std::uint32_t words[2] = {0, 0};
  int sum = 0;
#pragma unroll
  for (std::uint32_t i = 0; i < 8; ++i) {
    const int code = ActivationCode(values[i], scale);
    words[i % 2] |= (static_cast<std::uint32_t>(code) & 0xFFU) << (8 * (i / 2));
    sum += code;
  }
  codes[(g * kLanes + lane) * 2] = words[0];
  codes[(g * kLanes + lane) * 2 + 1] = words[1];
  if (blocks != nullptr) {
    sum += __shfl_xor(sum, 1, 32);
    sum += __shfl_xor(sum, 2, 32);
    const bool first = lane % 4 == 0;
    if (first)
      blocks[g * 8 + lane / 4] = scale;
    const float total = WaveSum(first ? scale * static_cast<float>(sum) : 0.0F);
    if (lane == 0)
      sums[g] = total;
    return;
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
    sum += __shfl_xor(sum, step, 32);
  if (lane == 0)
    sums[g] = static_cast<float>(sum);
}

/// The matrices of one launch. Their groups of kRowGroup rows are numbered
/// through, in order.
struct Parts {
  struct Part {
    const uint4* codes;
    const std::uint16_t* scale;
    const std::uint16_t* offset;
    float* y;
    int rows;
  };
  Part at[kMaxProjections];
};
/// One group of rows of one matrix.
struct PartRows {
  const uint4* codes;           ///< [cols / 256][tall][8]
  const std::uint16_t* scale;   ///< [cols / 256][tall]
  const std::uint16_t* offset;  ///< [cols / 256][tall]
  float* y;                     ///< of the matrix
  int rows;                     ///< of the matrix
  int first;                    ///< the group's first row
  int tall;                     ///< its rows
};
__device__ __forceinline__ PartRows FindRows(const Parts& parts, int group,
                                             int cols) {
  constexpr int kTall = static_cast<int>(kRowGroup);
  int part = 0;
  while (group >= (parts.at[part].rows + kTall - 1) / kTall) {
    group -= (parts.at[part].rows + kTall - 1) / kTall;
    ++part;
  }
  const Parts::Part& p = parts.at[part];
  const int first = group * kTall;
  const std::size_t skip = std::size_t(first) * (cols / 256);
  return {.codes = p.codes + skip * 8,
          .scale = p.scale + skip,
          .offset = p.offset + skip,
          .y = p.y,
          .rows = p.rows,
          .first = first,
          .tall = min(kTall, p.rows - first)};
}

/// False for matrices one launch does not take.
inline bool Collect(std::span<const Projection> projections, Parts* parts,
                    std::uint32_t* groups) {
  if (projections.empty() || projections.size() > kMaxProjections)
    return false;
  *parts = {};
  *groups = 0;
  for (std::size_t i = 0; i < projections.size(); ++i) {
    const DeviceMatrix& w = projections[i].w;
    if (w.rows == 0 || w.cols == 0 || w.cols % kGroup != 0 ||
        w.cols != projections[0].w.cols)
      return false;
    parts->at[i] = {.codes = reinterpret_cast<const uint4*>(w.codes),
                    .scale = w.scale,
                    .offset = w.offset,
                    .y = projections[i].y,
                    .rows = static_cast<int>(w.rows)};
    *groups += (w.rows + kRowGroup - 1) / kRowGroup;
  }
  return true;
}

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DEVICE_HIP_HPP_
