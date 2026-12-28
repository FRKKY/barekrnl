// Flat launchers for hip/nemochonk_prefill.hip (adapters.hpp). This unit
// includes Gufo's file unchanged: the launch half of Mxfp4ScaleRange needs
// its kernel, which has internal linkage.
#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "crates/nemochonk/hip/nemochonk_prefill.hip"
#include "crates/nemochonk/kernels/adapters.hpp"

namespace gufo::models::nemochonk::flat {
namespace {

// The model's fixed geometry (nemochonk_config.hpp).
constexpr std::uint32_t kGdpChannels = 16896;
constexpr std::uint32_t kGdpNormChannels = 12288;
constexpr std::uint32_t kExpertFf = 4096;
constexpr std::uint32_t kLatent = 768;
constexpr std::uint32_t kTopKeys = 2048;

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

/// The GEMM's shapes: whole 64-value K steps, and row offsets its kernel
/// forms in 32 bits.
bool GemmFits(std::uint32_t n, std::uint32_t k, std::uint32_t ldq,
              std::uint32_t ldx, std::uint32_t ldy, std::uint32_t rows) {
  return n > 0 && k > 0 && k % 64 == 0 && ldx % 4 == 0 && rows > 0 &&
         Fit({n, k, ldq, ldx, ldy, rows}) &&
         std::size_t{n} * ldq <= UINT32_MAX &&
         std::size_t{rows} * ldx <= UINT32_MAX;
}

/// The epilogues of GemmQ8 (hipk::Epilogue).
bool EpilogueOf(std::uint32_t value, hipk::Epilogue& epilogue) {
  if (value > static_cast<std::uint32_t>(hipk::Epilogue::kRelu2))
    return false;
  epilogue = static_cast<hipk::Epilogue>(value);
  return true;
}

hipk::ActPrecision Precision(bool fold) {
  return fold ? hipk::ActPrecision::kF16Fold : hipk::ActPrecision::kF16;
}

/// Rows one grouping covers: MoeDownGemm reuses MoeUpGemm's.
bool MoeFits(std::uint32_t rows) {
  return rows > 0 && rows <= static_cast<std::uint32_t>(hipk::kMoePassTokens);
}

}  // namespace

bool GemmQ8(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
            std::uint32_t ldq, const float* x, std::uint32_t ldx, float* y,
            std::uint32_t ldy, std::uint32_t rows, std::uint32_t epilogue,
            hipStream_t stream) {
  hipk::Epilogue ep;
  if (!GemmFits(n, k, ldq, ldx, ldy, rows) || !EpilogueOf(epilogue, ep))
    return false;
  hipk::GemmQ8(stream, Q8(qs, d, n, k, ldq), x, I(ldx), y, I(ldy), I(rows), ep,
               hipk::ActPrecision::kF16);
  return true;
}

bool GemmQ8F16x(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
                std::uint32_t ldq, const void* x, std::uint32_t ldx, float* y,
                std::uint32_t ldy, std::uint32_t rows, std::uint32_t epilogue,
                hipStream_t stream) {
  hipk::Epilogue ep;
  if (!GemmFits(n, k, ldq, ldx, ldy, rows) || !EpilogueOf(epilogue, ep))
    return false;
  hipk::GemmQ8(stream, Q8(qs, d, n, k, ldq), static_cast<const _Float16*>(x),
               I(ldx), y, I(ldy), I(rows), ep);
  return true;
}

bool GemmQ8F16y(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
                std::uint32_t ldq, const float* x, std::uint32_t ldx, void* y,
                std::uint32_t ldy, std::uint32_t rows, hipStream_t stream) {
  if (!GemmFits(n, k, ldq, ldx, ldy, rows))
    return false;
  hipk::GemmQ8(stream, Q8(qs, d, n, k, ldq), x, I(ldx),
               static_cast<_Float16*>(y), I(ldy), I(rows));
  return true;
}

bool GemmQ8F16xy(const void* qs, const void* d, std::uint32_t n,
                 std::uint32_t k, std::uint32_t ldq, const void* x,
                 std::uint32_t ldx, void* y, std::uint32_t ldy,
                 std::uint32_t rows, std::uint32_t epilogue,
                 hipStream_t stream) {
  hipk::Epilogue ep;
  if (!GemmFits(n, k, ldq, ldx, ldy, rows) || !EpilogueOf(epilogue, ep) ||
      ep == hipk::Epilogue::kAdd)
    return false;
  hipk::GemmQ8(stream, Q8(qs, d, n, k, ldq), static_cast<const _Float16*>(x),
               I(ldx), static_cast<_Float16*>(y), I(ldy), I(rows), ep);
  return true;
}

bool GemmQ8GdpConv(const void* qs, const void* d, std::uint32_t n,
                   std::uint32_t k, std::uint32_t ldq, const float* x,
                   const void* x16, std::uint32_t ldx, float* proj,
                   std::uint32_t ldp, const float* conv_w, float* hist,
                   float* conv_out, std::uint32_t rows,
                   const std::uint32_t* capture_rows, float* const* dst,
                   std::uint32_t captures, hipStream_t stream) {
  if (!GemmFits(n, k, ldq, ldx, ldp, rows) || n < kGdpChannels ||
      (x != nullptr) == (x16 != nullptr) ||
      captures > static_cast<std::uint32_t>(hipk::RowCaptures::kMax))
    return false;
  hipk::RowCaptures cap;
  cap.n = I(captures);
  for (std::uint32_t c = 0; c < captures; ++c) {
    if (capture_rows[c] >= rows ||
        (c > 0 && capture_rows[c] <= capture_rows[c - 1]))
      return false;
    cap.rows[c] = I(capture_rows[c]);
    cap.dst[c] = dst[c];
  }
  const hipk::Q8Matrix w = Q8(qs, d, n, k, ldq);
  const hipk::RowCaptures* caps = captures > 0 ? &cap : nullptr;
  if (x16 != nullptr)
    hipk::GemmQ8GdpConv(stream, w, static_cast<const _Float16*>(x16), I(ldx),
                        proj, I(ldp), conv_w, hist, conv_out, I(kGdpChannels),
                        I(kGdpNormChannels), I(rows), caps);
  else
    hipk::GemmQ8GdpConv(stream, w, x, I(ldx), proj, I(ldp), conv_w, hist,
                        conv_out, I(kGdpChannels), I(kGdpNormChannels), I(rows),
                        caps);
  return true;
}

bool MoeUpGemm(const void* qs, const void* e, bool packed, const void* latent,
               const std::int32_t* ids, void* h, std::uint32_t rows,
               std::int32_t* scratch, bool fold, hipStream_t stream) {
  if (!MoeFits(rows))
    return false;
  hipk::Mxfp4Experts up;
  up.qs = static_cast<const std::uint8_t*>(qs);
  up.e = static_cast<const std::uint8_t*>(e);
  up.e2 = packed ? static_cast<const uint2*>(e) : nullptr;
  up.n = I(kExpertFf);
  up.k = I(kLatent);
  up.pairs = false;
  hipk::MoeUpGemm(stream, up, static_cast<const _Float16*>(latent), ids,
                  static_cast<float*>(h), I(rows), scratch, Precision(fold));
  return true;
}

bool MoeDownGemm(const void* qs, const void* e, const void* h,
                 const std::int32_t* ids, const float* weights, float* yslot,
                 float* out, std::uint32_t rows, const std::int32_t* scratch,
                 bool fold, hipStream_t stream) {
  if (!MoeFits(rows))
    return false;
  hipk::Mxfp4Experts down;
  down.qs = static_cast<const std::uint8_t*>(qs);
  down.e = static_cast<const std::uint8_t*>(e);
  down.n = I(kLatent);
  down.k = I(kExpertFf);
  down.pairs = true;
  // One pass (MoeFits) at kF16 or kF16Fold only reads the grouping.
  hipk::MoeDownGemm(stream, down, static_cast<const float*>(h), ids, weights,
                    yslot, out, I(rows), const_cast<std::int32_t*>(scratch),
                    Precision(fold));
  return true;
}

// hipk::Mxfp4ScaleRange up to its read of the range.
bool Mxfp4ScaleRange(const void* qs, const void* e, std::uint32_t experts,
                     std::uint32_t n, std::uint32_t k, bool pairs,
                     std::int32_t* range, hipStream_t stream) {
  if (experts == 0 || n == 0 || k == 0 || k % 128 != 0 || !Fit({experts, n, k}))
    return false;
  const int bpr = I(k / 32);
  const std::size_t blocks =
      std::size_t{experts} * n * static_cast<std::size_t>(bpr);
  hipk::E8m0RangeKernel<<<1024, 256, 0, stream>>>(
      static_cast<const uint4*>(qs), static_cast<const std::uint8_t*>(e),
      blocks, bpr, I(n), pairs, range);
  return true;
}

bool AttentionPrefillDense(const float* q, std::uint32_t ldq,
                           const void* k_cache, const void* v_cache,
                           std::uint32_t pos0, std::uint32_t rows, float* out,
                           std::uint32_t ldo, hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{pos0} + rows + 63, ldq, ldo}))
    return false;
  hipk::AttentionPrefill(stream, q, I(ldq), static_cast<const __half*>(k_cache),
                         static_cast<const __half*>(v_cache), I(pos0), I(rows),
                         nullptr, nullptr, I(kTopKeys), out,
                         hipk::ActPrecision::kF16, I(ldo));
  return true;
}

bool AttentionPrefillSparse(const float* q, std::uint32_t ldq,
                            const void* k_cache, const void* v_cache,
                            std::uint32_t pos0, std::uint32_t rows,
                            const std::int32_t* sel, const std::int32_t* count,
                            float* out, std::uint32_t ldo, hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{pos0} + rows, ldq, ldo}))
    return false;
  hipk::AttentionPrefill(stream, q, I(ldq), static_cast<const __half*>(k_cache),
                         static_cast<const __half*>(v_cache), I(pos0), I(rows),
                         sel, count, I(kTopKeys), out, hipk::ActPrecision::kF16,
                         I(ldo));
  return true;
}

}  // namespace gufo::models::nemochonk::flat
