#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>

namespace gufo::models::muse_glimmer::rocm {

/// The GGML storage types of a GGUF file's matrices that the kernels read.
/// Blocks are as ggml defines them; GgmlRowBytes gives the size of a row.
enum class GgmlKind : std::uint8_t {
  kF32,
  kF16,
  kBF16,
  kQ4_0,
  kQ8_0,
  kIQ4_NL,
  kIQ3_S,
  kQ4_K,
  kQ5_K,
  kQ6_K,
  kIQ4_XS,
  /// kQ4_K whose blocks each have one scale and one minimum for all of their
  /// 256 columns, as exports of Meta's INT4 weights do. Only for ProjectGgml.
  kQ4_KUniform,
};

/// Bytes of a row of `cols` values; `cols` is a multiple of 256.
[[nodiscard]] std::size_t GgmlRowBytes(GgmlKind kind, std::uint32_t cols);

/// A matrix of a GGUF file in device memory. For `ProjectGgml`, 256-column
/// units of kRowGroup rows are stored together (`GroupRows`), so a block reads
/// one contiguous stream; for `EmbedGgml`, rows are in file order.
/// For Q4_K and Q5_K uploaded for `ProjectGgml`, `meta` holds the 16-byte
/// headers in GroupRows order and `data` holds the remaining 128- or 160-byte
/// quantized payloads in GroupRows order (zero extra memory). For kQ4_KUniform,
/// `meta` holds two FP32 values per block instead of the header: its scale and
/// its negated minimum, which FP32 represents exactly.
struct DeviceGgml {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  GgmlKind kind{GgmlKind::kF32};
  const std::uint8_t* data{nullptr};
  const std::uint8_t* meta{nullptr};
};

/// Splits [rows][units] blocks of `unit_bytes` into GroupRows-ordered headers
/// (`hdr_bytes` each) and payloads (`unit_bytes - hdr_bytes` each).
void GroupSplitRows(const std::uint8_t* from, std::uint8_t* to_payload,
                    std::uint8_t* to_header, std::size_t rows,
                    std::size_t units, std::size_t unit_bytes,
                    std::size_t hdr_bytes);

/// Whether every kQ4_K block of [rows][units] has one scale and one minimum.
[[nodiscard]] bool UniformQ4K(const std::uint8_t* blocks, std::size_t rows,
                              std::size_t units);
/// GroupSplitRows for kQ4_KUniform.
void GroupUniformRows(const std::uint8_t* from, std::uint8_t* to_payload,
                      float* to_scale_min, std::size_t rows, std::size_t units);

/// One GGUF matrix to multiply by and where its result goes.
struct GgmlProjection {
  DeviceGgml w;
  float* y;  ///< [activation rows][w.rows]
};

/// Per-32-element symmetric INT8 (Q8_1) activations shared by GGML INT8-WMMA
/// kernels.
struct Q8Activations {
  std::uint32_t* codes{nullptr};  ///< [rows][cols / 4]
  float* scales{nullptr};         ///< [rows][cols / 32]
  float* sums{nullptr};           ///< [rows][cols / 32]
};

/// Whether ProjectGgml reads the INT8 activations for this format, not `x`.
[[nodiscard]] bool ReadsQ8(GgmlKind kind);

/// y = x W^T for `rows` rows of FP32 activations x [rows][w.cols], giving
/// y [rows][w.rows]. Up to 2 * kMaxGemvRows rows use one WMMA pass over the
/// weights and up to twice as many two, longer batches a 128x128 tiled WMMA
/// prefill GEMM. A row has the same bits in every batch. When `prequantized` is
/// non-null, INT8-WMMA kernels reuse it instead of running QuantizeQ8_1Kernel.
void ProjectGgml(std::span<const GgmlProjection> projections, const float* x,
                 std::uint32_t rows, hipStream_t stream,
                 const Q8Activations* prequantized = nullptr);

inline void ProjectGgml(std::initializer_list<GgmlProjection> projections,
                        const float* x, std::uint32_t rows, hipStream_t stream,
                        const Q8Activations* prequantized = nullptr) {
  ProjectGgml(std::span(projections.begin(), projections.size()), x, rows,
              stream, prequantized);
}

inline void ProjectGgml(const DeviceGgml& w, const float* x, float* y,
                        std::uint32_t rows, hipStream_t stream,
                        const Q8Activations* prequantized = nullptr) {
  const GgmlProjection one{.w = w, .y = y};
  ProjectGgml(std::span(&one, 1), x, rows, stream, prequantized);
}

/// x[r] = rms(row tokens[r] of `table`) when `normalize`, else the row
/// itself. `tokens` is device-accessible. `table` is in file (row-major) order
/// and at most 8,192 wide.
void EmbedGgml(const DeviceGgml& table, const std::int32_t* tokens, float* x,
               std::uint32_t rows, float eps, hipStream_t stream,
               bool normalize = true);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_GGML_GEMV_HPP_
