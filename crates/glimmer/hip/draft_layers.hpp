#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFT_LAYERS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFT_LAYERS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "crates/glimmer/hip/layers.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// A convolution pair around a sublayer, in device memory.
struct DeviceConv {
  const std::uint16_t* base{nullptr};        ///< bf16 [2][2][cols]
  const std::uint16_t* projection{nullptr};  ///< For MultiplyBrain.
};

// Kernels only the drafter uses. A block is kDraftBlock consecutive rows.
inline constexpr std::uint32_t kDraftBlock = 16;
inline constexpr std::uint32_t kDraftShare = 4;  ///< Query heads per KV head.
inline constexpr std::uint32_t kConvGroup = 16;
/// Taps of the two-row convolutions: a row and the one before it.
inline constexpr std::uint32_t kConvTaps = 2;
inline constexpr std::uint32_t kCandidates = 16;

/// y[i] += x[i].
void AddRows(float* y, const float* x, std::size_t count, hipStream_t stream);

/// x[r] += add[r] (skipped when `add` is null), then out[r] = rms(x[r]) * gain.
void ResidualNorm(float* x, const float* add, const float* gain, float eps,
                  float* out, std::uint32_t rows, std::uint32_t cols,
                  hipStream_t stream);

/// Columns of a bfloat16 matrix that stay together when its rows are grouped.
inline constexpr std::uint32_t kBrainUnit = 64;

/// y [rows][m] = x M^T, with x rounded to bfloat16, for a bfloat16 M [m][cols]
/// stored by GroupRows in units of kBrainUnit columns.
void MultiplyBrain(const std::uint16_t* matrix, std::uint32_t m, const float* x,
                   float* y, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream);

/// One side of a DraftConv over whole blocks. `dynamic` is the projection's
/// output, [rows][2][2][cols / kConvGroup].
void Convolve(const DeviceConv& conv, std::uint32_t side, const float* dynamic,
              const float* x, float* y, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream);

/// Side 0 of a DraftConv fused with QuantizeActivationRows.
void ConvolveQuantize(const DeviceConv& conv, const float* dynamic,
                      const float* x, const DeviceActivations& out,
                      std::uint32_t rows, std::uint32_t cols,
                      hipStream_t stream);

/// Side 1 of a DraftConv added to `x`, then out[r] = rms(x[r]) * gain.
void ConvolveResidualNorm(const DeviceConv& conv, const float* dynamic,
                          const float* in, float* x, const float* gain,
                          float eps, float* out, std::uint32_t rows,
                          std::uint32_t cols, hipStream_t stream);

/// Attention of one block at `position`: every row sees the block and the
/// context in the window of its first row.
struct BlockAttentionArgs {
  const std::uint16_t* q;  ///< [kDraftBlock][heads][128]
  KvView cache;
  float* out;  ///< [kDraftBlock][heads * 128]
  std::uint32_t kv_heads;
  std::uint32_t position;
  std::uint32_t window;
};
void BlockAttention(const BlockAttentionArgs& args, hipStream_t stream);

/// The indices of the kCandidates largest values of each row, best first and
/// the lowest index first among equals. Optional `scratch` (at least
/// rows * 4 * kCandidates * 8 bytes) enables split-row reduction.
void TopCandidates(const float* logits, std::int32_t* best, std::uint32_t rows,
                   std::uint32_t cols, hipStream_t stream,
                   void* scratch = nullptr);

/// scores [rows][kCandidates][kCandidates]: each candidate's logit plus its
/// transition from each candidate of the row before, or from anchors[block]
/// in a block's first row. Blocks have kDraftBlock - 1 rows here.
struct SelectorArgs {
  const float* logits;             ///< [rows][vocab]
  const std::int32_t* candidates;  ///< [rows][kCandidates]
  const float* condition;          ///< [rows][rank]
  const std::uint16_t* predecessor;
  const std::uint16_t* successor;
  const std::int32_t* anchors;
  float* scores;
  std::uint32_t vocab;
  std::uint32_t rank;
};
void ScoreCandidates(const SelectorArgs& args, std::uint32_t rows,
                     hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_DRAFT_LAYERS_HPP_
