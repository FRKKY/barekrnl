#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_ATTEND_HIP_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_ATTEND_HIP_HPP_

// Attention of 16 queries over the key tiles of a KvView, by one wave.
#include "crates/glimmer/hip/device.hip.hpp"
#include "crates/glimmer/hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

using v8f = float __attribute__((ext_vector_type(8)));
using v8u = std::uint32_t __attribute__((ext_vector_type(8)));
using v16h = _Float16 __attribute__((ext_vector_type(16)));

constexpr std::uint32_t kSlices = kHeadDim / 16;
constexpr std::uint32_t kTileValues = kKeyTile * kHeadDim;

__device__ __forceinline__ v16h Load(const std::uint16_t* at) {
  const auto* source = reinterpret_cast<const uint4*>(at);
  const uint4 parts[2] = {source[0], source[1]};
  v16h out;
  __builtin_memcpy(&out, parts, sizeof(out));
  return out;
}

/// Running softmax of 16 queries of one KV head: lane `sub`
/// (twice per wave) holds query head `sub`, and element l of values[d] is
/// component 16 d + 2 l + half.
struct State {
  float top;
  float sum;
  v8f values[kSlices];
};

/// Attends positions [from, to) of KV head `kv` and those only; `q` is the
/// lane's query.
__device__ __forceinline__ State Attend(const KvView& cache,
                                        std::uint32_t kv_heads,
                                        const std::uint16_t* q,
                                        std::uint32_t kv, std::uint32_t from,
                                        std::uint32_t to) {
  const std::uint32_t lane = threadIdx.x % kLanes;
  const std::uint32_t sub = lane % 16;
  const std::uint32_t half = lane / 16;
  State st;
  st.top = -INFINITY;
  st.sum = 0.0F;
  v16h query[kSlices];
#pragma unroll
  for (std::uint32_t d = 0; d < kSlices; ++d) {
    st.values[d] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    query[d] = Load(q + d * 16);
  }
  for (std::uint32_t tile = from / kKeyTile; tile * kKeyTile < to; ++tile) {
    const std::size_t base =
        (std::size_t{tile % cache.ring_tiles} * kv_heads + kv) * kTileValues;
    const std::uint16_t* k = cache.k + base + sub * kHeadDim;
    const std::uint16_t* v = cache.v + base + sub * kKeyTile;
    v8f score{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t d = 0; d < kSlices; ++d)
      score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Load(k + d * 16),
                                                         query[d], score);
    // Element l is the score of key 2 l + half for head `sub`.
    float top = st.top;
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const std::uint32_t key = tile * kKeyTile + 2 * l + half;
      if (key < from || key >= to)
        score[l] = -INFINITY;
      top = fmaxf(top, score[l]);
    }
    top = fmaxf(top, __shfl_xor(top, 16, 32));
    const float decay = __builtin_amdgcn_exp2f(st.top - top);
    st.top = top;
    _Float16 mine[8];
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t l = 0; l < 8; ++l) {
      const float p = __builtin_amdgcn_exp2f(score[l] - top);
      sum += p;
      mine[l] = static_cast<_Float16>(p);
    }
    sum += __shfl_xor(sum, 16, 32);
    st.sum = fmaf(st.sum, decay, sum);
    v16h weights;
#pragma unroll
    for (std::uint32_t n = 0; n < 4; ++n) {
      std::uint32_t own;
      __builtin_memcpy(&own, &mine[2 * n], 4);
      const auto other =
          static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(own), 16, 32));
      const std::uint32_t even = half == 0 ? own : other;
      const std::uint32_t odd = half == 0 ? other : own;
      const std::uint32_t words[2] = {(even & 0xFFFFU) | (odd << 16),
                                      (even >> 16) | (odd & 0xFFFF0000U)};
      _Float16 four[4];
      __builtin_memcpy(four, words, 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 4; ++i)
        weights[4 * n + i] = four[i];
    }
    const std::uint32_t first = tile * kKeyTile;
    if (first >= from && first + kKeyTile <= to) {
#pragma unroll
      for (std::uint32_t d = 0; d < kSlices; ++d)
        st.values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            Load(v + d * 16 * kKeyTile), weights, st.values[d] * decay);
    } else {
      // Excluded values must not reach the matrix core: a zero weight times a
      // negative value adds -0, which changes the last bit of its sums.
      v8u keep;
#pragma unroll
      for (std::uint32_t n = 0; n < 8; ++n) {
        const std::uint32_t key = first + 2 * n;
        keep[n] = (key >= from && key < to ? 0xFFFFU : 0U) |
                  (key + 1 >= from && key + 1 < to ? 0xFFFF0000U : 0U);
      }
#pragma unroll
      for (std::uint32_t d = 0; d < kSlices; ++d) {
        const v16h kept = __builtin_bit_cast(
            v16h, __builtin_bit_cast(v8u, Load(v + d * 16 * kKeyTile)) & keep);
        st.values[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            kept, weights, st.values[d] * decay);
      }
    }
  }
  return st;
}

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_ATTEND_HIP_HPP_
