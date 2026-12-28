// Flat launchers for vision/nemochonk_vision_encoder.hip (adapters.hpp).
// This unit includes the kernels, which have internal linkage, and launches
// them with the grids of Gufo's VisionEncoder::Encode.
#include <cstddef>
#include <cstdint>

#include "crates/nemochonk/kernels/adapters.hpp"
#include "crates/nemochonk/vision/nemochonk_vision_encoder.hip"

namespace gufo::models::nemochonk::flat {
namespace {

namespace v = ::gufo::models::nemochonk::vision;

/// Patches per side of the largest image.
constexpr std::uint32_t kMaxSide = v::kMaxImageSize / v::kPatchSize;

bool Grid(std::uint32_t cols, std::uint32_t rows) {
  return cols != 0 && rows != 0 && cols <= kMaxSide && rows <= kMaxSide;
}

/// At most the patches of the largest image.
bool Rows(std::uint32_t rows) {
  return rows != 0 && rows <= kMaxSide * kMaxSide;
}

/// Whole query tiles that hold `count` patches.
bool Padded(std::uint32_t count, std::uint32_t padded) {
  return padded >= count && padded % v::kAttnQueries == 0 &&
         padded <= kMaxSide * kMaxSide + v::kAttnQueries;
}

const v::Bf16* In(const void* x) {
  return static_cast<const v::Bf16*>(x);
}
v::Bf16* Out(void* x) {
  return static_cast<v::Bf16*>(x);
}

/// Blocks of kThreads threads over `n` values.
unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + v::kThreads - 1) / v::kThreads);
}

}  // namespace

bool VisionPatchify(const float* chw, std::uint32_t cols, std::uint32_t rows,
                    void* patches, hipStream_t stream) {
  if (!Grid(cols, rows))
    return false;
  const unsigned count = cols * rows;
  v::Patchify<<<Blocks(std::size_t{count} * v::kPatchDim), v::kThreads, 0,
                stream>>>(chw, Out(patches), cols * v::kPatchSize,
                          rows * v::kPatchSize, cols, count);
  return true;
}

bool VisionRmsNorm(const void* x, const float* w, void* out, std::uint32_t rows,
                   hipStream_t stream) {
  if (!Rows(rows))
    return false;
  v::RmsNorm<<<rows, v::kThreads, 0, stream>>>(In(x), w, Out(out), v::kHidden);
  return true;
}

bool VisionQkvRope(const void* qkv, const float* rope_rows,
                   const float* rope_cols, std::uint32_t cols,
                   std::uint32_t rows, std::uint32_t padded, void* q, void* k,
                   void* vt, hipStream_t stream) {
  if (!Grid(cols, rows) || !Padded(cols * rows, padded))
    return false;
  const unsigned count = cols * rows;
  v::QkvRope<<<Blocks(std::size_t{count} * (v::kHidden / 2)), v::kThreads, 0,
               stream>>>(In(qkv), reinterpret_cast<const float2*>(rope_rows),
                         reinterpret_cast<const float2*>(rope_cols), Out(q),
                         Out(k), Out(vt), count, padded, cols);
  return true;
}

bool VisionAttention(const void* q, const void* k, const void* vt, void* out,
                     std::uint32_t count, std::uint32_t padded,
                     hipStream_t stream) {
  if (!Rows(count) || !Padded(count, padded))
    return false;
  v::Attention<<<dim3(padded / v::kAttnQueries, v::kHeads), 32 * v::kAttnWaves,
                 0, stream>>>(In(q), In(k), In(vt), Out(out), count, padded);
  return true;
}

bool VisionAddRmsNorm(void* x, const void* r, const float* w, void* out,
                      std::uint32_t rows, hipStream_t stream) {
  if (!Rows(rows))
    return false;
  v::AddRmsNorm<<<rows, v::kThreads, 0, stream>>>(Out(x), In(r), w, Out(out),
                                                  v::kHidden);
  return true;
}

bool VisionAddRmsNormInPlace(void* x, void* r, const float* w,
                             std::uint32_t rows, hipStream_t stream) {
  return VisionAddRmsNorm(x, r, w, r, rows, stream);
}

bool VisionSiluMul(const void* gu, void* out, std::uint32_t rows,
                   hipStream_t stream) {
  if (!Rows(rows))
    return false;
  v::SiluMul<<<Blocks(std::size_t{rows} * v::kFfn), v::kThreads, 0, stream>>>(
      In(gu), Out(out), rows);
  return true;
}

bool VisionMerge(const void* x, std::uint32_t cols, std::uint32_t rows,
                 void* out, hipStream_t stream) {
  if (!Grid(cols, rows) || cols % v::kSpatialMerge != 0 ||
      rows % v::kSpatialMerge != 0)
    return false;
  const unsigned merged_w = cols / v::kSpatialMerge;
  const unsigned merged = merged_w * (rows / v::kSpatialMerge);
  v::Merge<<<Blocks(std::size_t{merged} * v::kMergeDim), v::kThreads, 0,
             stream>>>(In(x), Out(out), cols, merged_w, merged);
  return true;
}

bool VisionGeluTanh(void* x, std::size_t n, hipStream_t stream) {
  if (n == 0 || n > UINT32_MAX)
    return false;
  v::GeluTanh<<<Blocks(n), v::kThreads, 0, stream>>>(Out(x), n);
  return true;
}

bool VisionWiden(const void* x, float* out, std::size_t n, hipStream_t stream) {
  if (n == 0 || n > UINT32_MAX)
    return false;
  v::Widen<<<Blocks(n), v::kThreads, 0, stream>>>(In(x), out, n);
  return true;
}

}  // namespace gufo::models::nemochonk::flat
