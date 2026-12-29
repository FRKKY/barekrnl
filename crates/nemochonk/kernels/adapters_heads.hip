// Flat launchers for hip/nemochonk_draft_head.hip, nemochonk_head_screen.hip,
// nemochonk_prefetch.hip and nemochonk_sparse_gemv.hip (adapters.hpp).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "crates/nemochonk/hip/nemochonk_draft_head.hpp"
#include "crates/nemochonk/hip/nemochonk_head_screen.hpp"
#include "crates/nemochonk/hip/nemochonk_mega_batch.hpp"
#include "crates/nemochonk/hip/nemochonk_prefetch.hpp"
#include "crates/nemochonk/hip/nemochonk_sparse_gemv.hpp"
#include "crates/nemochonk/kernels/adapters.hpp"

namespace gufo::models::nemochonk::flat {
namespace {

/// Every value fits the kernels' `int`.
bool Fit(std::initializer_list<std::size_t> values) {
  for (const std::size_t v : values)
    if (v > static_cast<std::size_t>(INT_MAX))
      return false;
  return true;
}

int I(std::size_t v) {
  return static_cast<int>(v);
}

hipk::Q8Matrix Q8(const void* qs, const void* d, std::uint32_t n,
                  std::uint32_t k, std::uint32_t ldq) {
  return {.qs = static_cast<const std::int8_t*>(qs),
          .d = static_cast<const __half*>(d),
          .n = I(n),
          .k = I(k),
          .ldq = I(ldq)};
}

/// hipk::MapIds, with an index outside [0, m) taken as 0.
__global__ __launch_bounds__(64) void MapBoundIdsKernel(
    const std::int32_t* __restrict__ table, std::uint32_t m,
    std::int32_t* __restrict__ idx, int k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k) {
    const std::uint32_t v = static_cast<std::uint32_t>(idx[i]);
    idx[i] = table[v < m ? v : 0u];
  }
}

}  // namespace

bool ColumnEnergy(const void* qs, const void* d, std::uint32_t n,
                  std::uint32_t k, std::uint32_t ldq, float* energy,
                  hipStream_t stream) {
  if (n == 0 || k == 0 || k % 32 != 0 || !Fit({n, k, ldq}))
    return false;
  hipk::ColumnEnergy(stream, Q8(qs, d, n, k, ldq), energy);
  return true;
}

bool BuildSignMatrix(const void* qs, const void* d, std::uint32_t n,
                     std::uint32_t k, std::uint32_t ldq,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale, hipStream_t stream) {
  static_assert(hipk::kSignDims == 1536);
  if (n == 0 || k < hipk::kSignDims || k % 32 != 0 || !Fit({n, k, ldq}))
    return false;
  hipk::BuildSignMatrix(stream, Q8(qs, d, n, k, ldq), dims, bits, scale);
  return true;
}

bool SignScoresChunkTop(const std::uint32_t* bits, const float* scale,
                        const std::int32_t* dims, std::uint32_t n,
                        const float* x, std::uint32_t per_chunk,
                        std::int32_t* ids, hipStream_t stream) {
  if (n == 0 || per_chunk == 0 || per_chunk > 2048 ||
      !Fit({std::size_t{n} + 2047}))
    return false;
  const hipk::SignMatrix w{
      .bits = bits, .scale = scale, .dims = dims, .n = I(n)};
  hipk::SignScoresChunkTop(stream, w, x, I(per_chunk), ids);
  return true;
}

bool GatherGemvQ8(const void* qs, const void* d, std::uint32_t k,
                  std::uint32_t ldq, const std::int32_t* rows, std::uint32_t m,
                  const float* x, float* y, hipStream_t stream) {
  if (m == 0 || k == 0 || k % 32 != 0 || !Fit({k, ldq, m}))
    return false;
  hipk::GatherGemvQ8(stream, Q8(qs, d, 0, k, ldq), rows, I(m), x, y);
  return true;
}

bool ShortlistPick(const float* logits, const std::int32_t* ids,
                   std::uint32_t m, std::int32_t* token, float* prob,
                   hipStream_t stream) {
  if (m == 0 || !Fit({m}))
    return false;
  hipk::ShortlistPick(stream, logits, ids, I(m), token, prob);
  return true;
}

bool SignScoresChunkTopLanes(const std::uint32_t* bits, const float* scale,
                             const std::int32_t* dims, std::uint32_t n,
                             const float* x, std::uint32_t ldx,
                             std::uint32_t lanes, std::uint32_t per_chunk,
                             std::int32_t* ids, hipStream_t stream) {
  if (n == 0 || n % 2 != 0 || per_chunk == 0 || per_chunk > 2048 ||
      lanes == 0 || lanes > hipk::kSignMaxLanes ||
      !Fit({std::size_t{n} + 2047, ldx}))
    return false;
  const hipk::SignMatrix w{
      .bits = bits, .scale = scale, .dims = dims, .n = I(n)};
  hipk::SignScoresChunkTopLanes(stream, w, x, I(ldx), I(lanes), I(per_chunk),
                                ids, I((n + 2047) / 2048 * per_chunk));
  return true;
}

bool GatherGemvQ8Lanes(const void* qs, const void* d, std::uint32_t k,
                       std::uint32_t ldq, const std::int32_t* rows,
                       std::uint32_t m, const float* x, std::uint32_t ldx,
                       std::uint32_t lanes, float* y, hipStream_t stream) {
  if (m == 0 || k == 0 || k % 32 != 0 || lanes == 0 || lanes > 16 ||
      !Fit({k, ldq, ldx, std::size_t{m} * lanes}))
    return false;
  hipk::GatherGemvQ8Lanes(stream, Q8(qs, d, 0, k, ldq), rows, I(m), x, I(ldx),
                          I(lanes), y);
  return true;
}

bool MapIds(const std::int32_t* table, std::uint32_t m, std::int32_t* idx,
            std::uint32_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || !Fit({std::size_t{k} + 63}))
    return false;
  MapBoundIdsKernel<<<(k + 63) / 64, 64, 0, stream>>>(table, m, idx, I(k));
  return true;
}

bool BuildScreen(const void* qs8, const void* d8, std::uint32_t n,
                 std::uint32_t k, std::uint32_t ldq, std::uint32_t* sketch,
                 float* slack, hipStream_t stream) {
  if (n == 0 || n % 256 != 0 || k != 3072 || !Fit({n, ldq}))
    return false;
  const hipk::ScreenMatrix screen =
      hipk::BuildScreen(stream, Q8(qs8, d8, n, k, ldq), sketch);
  if (screen.first == nullptr)
    return false;
  const float host[4] = {screen.slack.x, screen.slack.y, screen.slack.z,
                         screen.slack.w};
  return hipMemcpy(slack, host, sizeof(host), hipMemcpyHostToDevice) ==
         hipSuccess;
}

bool ScreenHead(const void* qs8, const void* d8, std::uint32_t n,
                std::uint32_t k, std::uint32_t ldq, const std::uint32_t* sketch,
                float slack0, float slack1, float slack2, float slack3,
                const float* x, std::uint32_t ldx, float* logits,
                std::uint32_t ldy, std::uint32_t rows, void* scratch,
                float margin, hipStream_t stream) {
  // The candidate codes are row * n + column.
  if (n == 0 || n % 256 != 0 || k != 3072 || rows == 0 || rows > 8 ||
      !Fit({std::size_t{n} * 8, ldq, ldx, ldy}))
    return false;
  // BuildScreen's layout: both sign planes of every row, then the scales.
  const std::size_t words = std::size_t{n} * (k / 32);
  const hipk::ScreenMatrix screen{
      .first = reinterpret_cast<const uint4*>(sketch),
      .second = sketch + words,
      .scales = reinterpret_cast<const float2*>(sketch + 2 * words),
      .slack = make_float4(slack0, slack1, slack2, slack3),
      .n = I(n),
      .k = I(k)};
  hipk::ScreenHead(stream, Q8(qs8, d8, n, k, ldq), screen, x, I(ldx), logits,
                   I(ldy), I(rows), scratch, margin);
  return true;
}

bool BuildColQ8(const void* qs8, const void* d8, std::uint32_t n,
                std::uint32_t k, std::uint32_t ldq, void* qs, void* d,
                hipStream_t stream) {
  if (n == 0 || n % 4 != 0 || k == 0 || k % 512 != 0 || !Fit({n, k, ldq}))
    return false;
  hipk::BuildColQ8(stream, Q8(qs8, d8, n, k, ldq),
                   static_cast<std::int8_t*>(qs), static_cast<__half*>(d));
  return true;
}

bool ColGemvQ8(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
               const float* x, std::uint32_t ldx, float* y, std::uint32_t ldy,
               std::uint32_t rows, float* scratch, hipStream_t stream) {
  if (n == 0 || n % 4 != 0 || k == 0 || k % 512 != 0 || rows == 0 ||
      rows > static_cast<std::uint32_t>(hipk::kColGemvTokens) ||
      !Fit({n, k, ldx, ldy}))
    return false;
  const hipk::ColQ8Matrix w{.qs = static_cast<const std::int8_t*>(qs),
                            .d = static_cast<const __half*>(d),
                            .n = I(n),
                            .k = I(k)};
  hipk::ColGemvQ8(stream, w, x, I(ldx), y, I(ldy), I(rows), scratch);
  return true;
}

bool Prefetch(const void* a, std::size_t a_bytes, const void* b,
              std::size_t b_bytes, hipStream_t stream) {
  if (a == nullptr)
    return false;
  hipk::PrefetchRanges ranges{.data = {a, b}, .bytes = {a_bytes, b_bytes}};
  ranges.n = b != nullptr ? 2 : 1;
  hipk::Prefetch(stream, ranges);
  return true;
}

}  // namespace gufo::models::nemochonk::flat
