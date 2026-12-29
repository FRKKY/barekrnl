#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMV_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::models::muse_glimmer::rocm {

/// Rows of a DeviceMatrix that are stored together.
inline constexpr std::uint32_t kRowGroup = 128;

/// A packed INT4 matrix in device memory: the file's values (PackedMatrix),
/// with columns 0 .. 255 of kRowGroup rows one after the other, then columns
/// 256 .. 511 of the same rows, and so on; the last group has the rows that
/// are left. A block of either product then reads one stream instead of one
/// per row. The codes are 16-byte aligned.
struct DeviceMatrix {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  const std::uint32_t* codes{nullptr};   ///< 32 words per 256 columns
  const std::uint16_t* scale{nullptr};   ///< one fp16 per 256 columns
  const std::uint16_t* offset{nullptr};  ///< one fp16 per 256 columns
};
/// Copies `rows` rows of a file's array, [rows][units] elements of
/// `unit_bytes`, one per 256 columns, into that order. `from` starts at a
/// multiple of kRowGroup rows.
void GroupRows(const std::uint8_t* from, std::uint8_t* to, std::size_t rows,
               std::size_t units, std::size_t unit_bytes);

/// A matrix to multiply by and where its result goes.
struct Projection {
  const DeviceMatrix& w;
  float* y;  ///< [activation rows][w.rows]
};
/// Most matrices one launch takes.
inline constexpr std::uint32_t kMaxProjections = 4;

/// Activation rows on the trained per-token INT8 grid. The codes of columns
/// 8j .. 8j+7 are two words: the four even columns, then the four odd ones,
/// matching the nibbles of a weight word.
struct DeviceActivations {
  std::uint32_t* codes{nullptr};  ///< [rows][cols / 4]
  float* sums{nullptr};           ///< [rows][cols / 256], sum of each group
  float* scale{nullptr};          ///< [rows]
  /// Fine rounding, when non-null: [rows][cols / 32], one scale per 32
  /// columns. `sums` are then of code times that scale, and `scale` is 1.
  float* blocks{nullptr};
};

/// Most activation rows LaunchPackedGemv takes.
inline constexpr std::uint32_t kMaxGemvRows = 16;

/// Quantizes x [rows][cols] as QuantizeActivations (reference.hpp) does.
/// `cols` is a multiple of 256.
void QuantizeActivationRows(const float* x, const DeviceActivations& out,
                            std::uint32_t rows, std::uint32_t cols,
                            hipStream_t stream);

/// y = x W^T for 1 to kMaxGemvRows activation rows and matrices of equal
/// width. Products are exact integers and every row adds in the same order, so
/// a row's result does not depend on the others or on their number. The time
/// hardly does either: it goes into reading the weights. Returns false without
/// launching for unsupported shapes.
[[nodiscard]] bool LaunchPackedGemv(std::span<const Projection> projections,
                                    const DeviceActivations& x,
                                    std::uint32_t rows, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMV_HPP_
