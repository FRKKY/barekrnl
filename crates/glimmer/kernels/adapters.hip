#include "crates/glimmer/kernels/adapters.hpp"

#include <cstddef>
#include <vector>

#include "crates/glimmer/hip/draft_layers.hpp"
#include "crates/glimmer/hip/layers.hpp"
#include "crates/glimmer/hip/packed_gemm.hpp"

namespace gufo::models::muse_glimmer::flat {
namespace {

using Bits = std::uint16_t;

/// A width of whole weight groups.
bool Grouped(std::uint32_t rows, std::uint32_t cols) {
  return rows != 0 && cols != 0 && cols % 256 == 0;
}
bool Normed(std::uint32_t rows, std::uint32_t cols) {
  return Grouped(rows, cols) && cols <= rocm::kMaxNormColumns;
}
/// Rows at consecutive positions that a ring of `tiles` tiles holds at once.
bool Held(std::uint32_t tiles, std::uint32_t rows, std::uint32_t first) {
  return tiles != 0 && rows != 0 && first <= UINT32_MAX - rows &&
         rows <= std::uint64_t{tiles} * rocm::kKeyTile;
}
/// The kernels only read a view's keys and values during attention.
template<class T>
T* Mutable(const void* p) {
  return static_cast<T*>(const_cast<void*>(p));
}

}  // namespace

bool Quantize(const float* x, std::uint32_t* codes, float* sums, float* scale, float* blocks,
              std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  if (!Grouped(rows, cols))
    return false;
  rocm::QuantizeActivationRows(
      x, {.codes = codes, .sums = sums, .scale = scale, .blocks = blocks}, rows,
      cols, stream);
  return true;
}

bool Project(const std::uint32_t* const* codes, const void* const* scale,
             const void* const* offset, const std::uint32_t* m,
             float* const* y, std::uint32_t count, const std::uint32_t* x_codes,
             const float* x_sums, const float* x_scale, const float* x_blocks, std::uint32_t rows,
             std::uint32_t cols, hipStream_t stream) {
  if (count == 0 || count > rocm::kMaxProjections || !Grouped(rows, cols))
    return false;
  rocm::DeviceMatrix w[rocm::kMaxProjections];
  std::vector<rocm::Projection> all;
  all.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    w[i] = {.rows = m[i],
            .cols = cols,
            .codes = codes[i],
            .scale = static_cast<const Bits*>(scale[i]),
            .offset = static_cast<const Bits*>(offset[i])};
    all.push_back({w[i], y[i]});
  }
  // The kernels only read the activations.
  const rocm::DeviceActivations x{.codes = const_cast<std::uint32_t*>(x_codes),
                                  .sums = const_cast<float*>(x_sums),
                                  .scale = const_cast<float*>(x_scale),
                                  .blocks = const_cast<float*>(x_blocks)};
  return rows <= rocm::kMaxGemvRows
             ? rocm::LaunchPackedGemv(all, x, rows, stream)
             : rocm::LaunchPackedGemm(all, x, rows, stream);
}

bool Embed(const std::uint32_t* codes, const void* scale, const void* offset,
           const std::int32_t* tokens, float* x, std::uint32_t rows,
           std::uint32_t cols, float eps, bool normalize, hipStream_t stream) {
  if (!Normed(rows, cols))
    return false;
  // The kernel does not read the table's row count.
  rocm::EmbedTokens({.rows = 0,
                     .cols = cols,
                     .codes = codes,
                     .scale = static_cast<const Bits*>(scale),
                     .offset = static_cast<const Bits*>(offset)},
                    tokens, x, rows, eps, stream, normalize);
  return true;
}

bool AddNorm(float* x, const float* add, const float* add_gain, float add_eps,
             const float* gain, float eps, std::uint32_t* codes, float* sums,
             float* scale, float* blocks, std::uint32_t rows, std::uint32_t cols,
             hipStream_t stream) {
  if (!Normed(rows, cols) || (add == nullptr) != (add_gain == nullptr))
    return false;
  rocm::AddNormQuantize({.x = x,
                         .add = add,
                         .add_gain = add_gain,
                         .add_eps = add_eps,
                         .gain = gain,
                         .eps = eps,
                         .out = {.codes = codes,
                                 .sums = sums,
                                 .scale = scale,
                                 .blocks = blocks},
                         .rows = rows,
                         .cols = cols},
                        stream);
  return true;
}

bool SwiGlu(const float* gate, const float* up, std::uint32_t* codes,
            float* sums, float* scale, float* blocks, std::uint32_t rows, std::uint32_t cols,
            hipStream_t stream) {
  if (!Grouped(rows, cols))
    return false;
  rocm::SwiGluQuantize(gate, up,
                       {.codes = codes,
                        .sums = sums,
                        .scale = scale,
                        .blocks = blocks},
                       rows, cols, stream);
  return true;
}

bool CapLogits(float* logits, std::uint32_t rows, std::uint32_t cols,
               float multiplier, float cap, hipStream_t stream) {
  if (rows == 0 || cols == 0)
    return false;
  rocm::CapLogits(logits, std::size_t{rows} * cols, multiplier, cap, stream);
  return true;
}

bool Argmax(const float* logits, std::int32_t* best, std::uint32_t rows,
            std::uint32_t cols, hipStream_t stream) {
  if (rows == 0 || cols == 0)
    return false;
  rocm::ArgmaxRows(logits, best, rows, cols, stream);
  return true;
}

bool PrepareHalf(const float* q, const float* k, const float* v, void* q_out,
                 void* k_cache, void* v_cache, std::uint32_t tiles,
                 std::uint32_t rows, std::uint32_t heads,
                 std::uint32_t kv_heads, std::uint32_t first_position,
                 float eps, float qk_scale, const float* q_gain,
                 const float* k_gain, const void* turns, hipStream_t stream) {
  if (!Held(tiles, rows, first_position) || kv_heads == 0 ||
      (q == nullptr) != (heads == 0) || (q_out == nullptr) != (heads == 0))
    return false;
  rocm::PrepareAttention({.q = q,
                          .k = k,
                          .v = v,
                          .q_out = static_cast<Bits*>(q_out),
                          .cache = {.k = static_cast<Bits*>(k_cache),
                                    .v = static_cast<Bits*>(v_cache),
                                    .ring_tiles = tiles},
                          .rows = rows,
                          .heads = heads,
                          .kv_heads = kv_heads,
                          .first_position = first_position,
                          .eps = eps,
                          .qk_scale = qk_scale,
                          .q_gain = q_gain,
                          .k_gain = k_gain,
                          .turns = static_cast<const double*>(turns),
                          .int4_kv = false},
                         stream);
  return true;
}

bool PreparePacked(const float* q, const float* k, const float* v, void* q_out,
                   std::uint32_t* k_cache, std::uint32_t* v_cache,
                   std::uint32_t* k_meta, std::uint32_t* v_meta,
                   std::uint32_t tiles, std::uint32_t rows,
                   std::uint32_t heads, std::uint32_t kv_heads,
                   std::uint32_t first_position, float eps, float qk_scale,
                   hipStream_t stream) {
  if (!Held(tiles, rows, first_position) || heads == 0 || kv_heads == 0)
    return false;
  rocm::PrepareAttention({.q = q,
                          .k = k,
                          .v = v,
                          .q_out = static_cast<Bits*>(q_out),
                          .cache = {.k = reinterpret_cast<Bits*>(k_cache),
                                    .v = reinterpret_cast<Bits*>(v_cache),
                                    .ring_tiles = tiles,
                                    .k_meta = k_meta,
                                    .v_meta = v_meta,
                                    .packed = true},
                          .rows = rows,
                          .heads = heads,
                          .kv_heads = kv_heads,
                          .first_position = first_position,
                          .eps = eps,
                          .qk_scale = qk_scale,
                          .q_gain = nullptr,
                          .k_gain = nullptr,
                          .turns = nullptr,
                          .int4_kv = true},
                         stream);
  return true;
}

bool AttendWindow(const void* q, const float* gate, const void* k_cache,
                  const void* v_cache, std::uint32_t tiles, float* out,
                  float* partials, std::uint32_t rows, std::uint32_t kv_heads,
                  std::uint32_t first_position, std::uint32_t window,
                  hipStream_t stream) {
  if (!Held(tiles, rows, first_position) || kv_heads == 0 || window == 0)
    return false;
  rocm::Attention({.q = static_cast<const Bits*>(q),
                   .gate = gate,
                   .cache = {.k = Mutable<Bits>(k_cache),
                             .v = Mutable<Bits>(v_cache),
                             .ring_tiles = tiles},
                   .out = out,
                   .partials = partials,
                   .rows = rows,
                   .kv_heads = kv_heads,
                   .first_position = first_position,
                   .window = window,
                   .segments = rocm::kSlidingSegments},
                  stream);
  return true;
}

bool AttendAll(const void* q, const float* gate, const std::uint32_t* k_cache,
               const std::uint32_t* v_cache, const std::uint32_t* k_meta,
               const std::uint32_t* v_meta, std::uint32_t tiles, float* out,
               float* partials, std::uint32_t rows, std::uint32_t kv_heads,
               std::uint32_t first_position, hipStream_t stream) {
  // Every position so far must still be in the cache.
  if (!Held(tiles, rows, first_position) || kv_heads == 0 ||
      std::uint64_t{first_position} + rows >
          std::uint64_t{tiles} * rocm::kKeyTile)
    return false;
  rocm::Attention({.q = static_cast<const Bits*>(q),
                   .gate = gate,
                   .cache = {.k = Mutable<Bits>(k_cache),
                             .v = Mutable<Bits>(v_cache),
                             .ring_tiles = tiles,
                             .k_meta = Mutable<std::uint32_t>(k_meta),
                             .v_meta = Mutable<std::uint32_t>(v_meta),
                             .packed = true},
                   .out = out,
                   .partials = partials,
                   .rows = rows,
                   .kv_heads = kv_heads,
                   .first_position = first_position,
                   .window = 0,
                   .segments = rocm::kGlobalSegments},
                  stream);
  return true;
}

bool AddRows(float* y, const float* x, std::uint32_t rows, std::uint32_t cols,
             hipStream_t stream) {
  if (rows == 0 || cols == 0)
    return false;
  rocm::AddRows(y, x, std::size_t{rows} * cols, stream);
  return true;
}

bool NormRows(float* x, const float* gain, float eps, float* out,
              std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  if (rows == 0 || cols == 0)
    return false;
  rocm::ResidualNorm(x, nullptr, gain, eps, out, rows, cols, stream);
  return true;
}

bool MultiplyBrain(const void* matrix, std::uint32_t m, const float* x,
                   float* y, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream) {
  if (m == 0 || rows == 0 || cols == 0 || cols % rocm::kBrainUnit != 0)
    return false;
  rocm::MultiplyBrain(static_cast<const Bits*>(matrix), m, x, y, rows, cols,
                      stream);
  return true;
}

bool ConvolveIn(const void* base, const float* dynamic, const float* x,
                std::uint32_t* codes, float* sums, float* scale,
                std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  if (!Normed(rows, cols))
    return false;
  rocm::ConvolveQuantize({.base = static_cast<const Bits*>(base)}, dynamic, x,
                         {.codes = codes, .sums = sums, .scale = scale}, rows,
                         cols, stream);
  return true;
}

bool ConvolveOut(const void* base, const float* dynamic, const float* in,
                 float* x, const float* gain, float eps, float* out,
                 std::uint32_t rows, std::uint32_t cols, hipStream_t stream) {
  if (!Normed(rows, cols))
    return false;
  rocm::ConvolveResidualNorm({.base = static_cast<const Bits*>(base)}, dynamic,
                             in, x, gain, eps, out, rows, cols, stream);
  return true;
}

bool AttendBlock(const void* q, const void* k_cache, const void* v_cache,
                 std::uint32_t tiles, float* out, std::uint32_t kv_heads,
                 std::uint32_t position, std::uint32_t window,
                 hipStream_t stream) {
  if (!Held(tiles, rocm::kDraftBlock, position) || kv_heads == 0 ||
      window == 0)
    return false;
  rocm::BlockAttention({.q = static_cast<const Bits*>(q),
                        .cache = {.k = Mutable<Bits>(k_cache),
                                  .v = Mutable<Bits>(v_cache),
                                  .ring_tiles = tiles},
                        .out = out,
                        .kv_heads = kv_heads,
                        .position = position,
                        .window = window},
                       stream);
  return true;
}

bool TopCandidates(const float* logits, std::int32_t* best, std::uint32_t rows,
                   std::uint32_t cols, hipStream_t stream) {
  if (rows == 0 || cols < rocm::kCandidates)
    return false;
  rocm::TopCandidates(logits, best, rows, cols, stream);
  return true;
}

bool ScoreCandidates(const float* logits, const std::int32_t* candidates,
                     const float* condition, const void* predecessor,
                     const void* successor, const std::int32_t* anchors,
                     float* scores, std::uint32_t blocks, std::uint32_t vocab,
                     std::uint32_t rank, hipStream_t stream) {
  if (blocks == 0 || vocab == 0 || rank == 0)
    return false;
  rocm::ScoreCandidates({.logits = logits,
                         .candidates = candidates,
                         .condition = condition,
                         .predecessor = static_cast<const Bits*>(predecessor),
                         .successor = static_cast<const Bits*>(successor),
                         .anchors = anchors,
                         .scores = scores,
                         .vocab = vocab,
                         .rank = rank},
                        blocks * (rocm::kDraftBlock - 1), stream);
  return true;
}

}  // namespace gufo::models::muse_glimmer::flat
