// Flat launchers for hip/nemochonk_kernels.hip (adapters.hpp). This unit
// includes Gufo's file unchanged: the launch halves of TryPackMxfp4E2 and of
// the filtered top-k need its kernels, which have internal linkage.
#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "crates/nemochonk/hip/nemochonk_kernels.hip"
#include "crates/nemochonk/hip/nemochonk_mega_batch.hpp"
#include "crates/nemochonk/kernels/adapters.hpp"

namespace gufo::models::nemochonk::flat {
namespace {

// The model's fixed geometry (nemochonk_config.hpp).
constexpr std::uint32_t kEmbd = 3072;
constexpr std::uint32_t kGdpChannels = 16896;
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

/// The epilogues of GemvQ8 (hipk::Epilogue).
bool EpilogueOf(std::uint32_t value, hipk::Epilogue& epilogue) {
  if (value > static_cast<std::uint32_t>(hipk::Epilogue::kRelu2))
    return false;
  epilogue = static_cast<hipk::Epilogue>(value);
  return true;
}

/// The output of a hyper-connection read or norm: F32 or binary16.
bool OneOutput(const float* out, const void* out16) {
  return (out != nullptr) != (out16 != nullptr);
}
float* Output(float* out, void* out16) {
  return out16 != nullptr ? static_cast<float*>(out16) : out;
}
bool SecondRead(const float* r2, const float* norm2, const float* out2) {
  return (r2 != nullptr) == (norm2 != nullptr) &&
         (r2 != nullptr) == (out2 != nullptr);
}
bool HcFits(std::uint32_t rows, std::uint32_t ldo, std::uint32_t ldu) {
  return rows > 0 && ldo >= kEmbd && ldu >= kEmbd &&
         Fit({std::size_t{rows} * kEmbd, ldo, ldu});
}

/// Rows of a verification tree: row 3 branches off row 0 or 1.
bool TreeFits(std::uint32_t tree_mode, std::uint32_t rows) {
  return tree_mode == 0 || (tree_mode <= 2 && rows == 4);
}

bool CapturesOf(const std::uint32_t* rows, float* const* dst,
                std::uint32_t captures, std::uint32_t pass_rows,
                hipk::RowCaptures& cap) {
  if (captures > static_cast<std::uint32_t>(hipk::RowCaptures::kMax))
    return false;
  cap.n = I(captures);
  for (std::uint32_t c = 0; c < captures; ++c) {
    if (rows[c] >= pass_rows || (c > 0 && rows[c] <= rows[c - 1]))
      return false;
    cap.rows[c] = I(rows[c]);
    cap.dst[c] = dst[c];
  }
  return true;
}

hipk::Mxfp4Experts UpExperts(const void* qs, const void* e, bool packed) {
  hipk::Mxfp4Experts up;
  up.qs = static_cast<const std::uint8_t*>(qs);
  up.e = static_cast<const std::uint8_t*>(e);
  up.e2 = packed ? static_cast<const uint2*>(e) : nullptr;
  up.n = I(kExpertFf);
  up.k = I(kLatent);
  up.pairs = false;
  return up;
}

/// The candidate buffers of a filtered top-k in `scratch`: a header of
/// kFilterHeader words (lb[1024], split_count, overflow in the last word),
/// then the sample scores, which the candidates overwrite.
constexpr std::size_t kFilterHeader = 16384;
struct Filter {
  int sample, tiles, p0_tiles, per_split;
  std::uint32_t *lb, *split_count, *overflow;
  float* sample_scores;
  uint2* cand;
};
bool FilterOf(std::uint32_t pos0, std::uint32_t rows, int sample, int splits,
              float* scratch, std::size_t scratch_floats, Filter& f) {
  if (scratch == nullptr ||
      scratch_floats <= kFilterHeader + std::size_t{rows} * 4096)
    return false;
  f.p0_tiles = (I(pos0) & ~15) / 16;
  f.sample = sample;
  f.tiles = sample / 16;
  if (f.p0_tiles <= f.tiles)
    return false;
  const std::size_t body = scratch_floats - kFilterHeader;
  if (std::size_t{rows} * static_cast<std::size_t>(sample) > body)
    return false;
  const std::size_t per_split =
      (body / 2) / (std::size_t{rows} * static_cast<std::size_t>(splits));
  if (per_split < 512 || !Fit({per_split}))
    return false;
  f.per_split = I(per_split);
  auto* header = reinterpret_cast<std::uint32_t*>(scratch);
  f.lb = header;
  f.split_count = header + 1024;
  f.overflow = header + kFilterHeader - 1;
  f.sample_scores = scratch + kFilterHeader;
  f.cand = reinterpret_cast<uint2*>(scratch + kFilterHeader);
  return true;
}

}  // namespace

bool CopyRegions(const float* const* src, float* const* dst,
                 const std::uint32_t* floats, std::uint32_t count,
                 hipStream_t stream) {
  if (count == 0 || count > static_cast<std::uint32_t>(hipk::CopyList::kMax))
    return false;
  hipk::CopyList list;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (floats[i] % 4 != 0)
      return false;
    list.src[i] = src[i];
    list.dst[i] = dst[i];
    list.floats[i] = floats[i];
  }
  list.n = I(count);
  hipk::CopyRegions(stream, list);
  return true;
}

bool GemvQ8(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
            std::uint32_t ldq, const float* x, std::uint32_t ldx, float* y,
            std::uint32_t ldy, std::uint32_t rows, std::uint32_t epilogue,
            hipStream_t stream) {
  hipk::Epilogue ep;
  if (n == 0 || k == 0 || k % 32 != 0 || rows == 0 ||
      !Fit({n, k, ldq, ldx, ldy, rows}) || !EpilogueOf(epilogue, ep))
    return false;
  hipk::GemvQ8(stream, Q8(qs, d, n, k, ldq), x, I(ldx), y, I(ldy), I(rows), ep);
  return true;
}

bool GemvDense(const float* w, std::uint32_t n, std::uint32_t k, const float* x,
               std::uint32_t ldx, float* y, std::uint32_t ldy,
               std::uint32_t rows, hipStream_t stream) {
  if (n == 0 || k == 0 || k % 8 != 0 || rows == 0 ||
      !Fit({n, k, ldx, ldy, rows}))
    return false;
  const hipk::DenseMatrix m{.data = w, .bf16 = false, .n = I(n), .k = I(k)};
  hipk::GemvDense(stream, m, x, I(ldx), y, I(ldy), I(rows));
  return true;
}

bool GemvDenseBf16(const void* w, std::uint32_t n, std::uint32_t k,
                   const float* x, std::uint32_t ldx, float* y,
                   std::uint32_t ldy, std::uint32_t rows, hipStream_t stream) {
  if (n == 0 || k == 0 || k % 8 != 0 || rows == 0 ||
      !Fit({n, k, ldx, ldy, rows}))
    return false;
  const hipk::DenseMatrix m{.data = w, .bf16 = true, .n = I(n), .k = I(k)};
  hipk::GemvDense(stream, m, x, I(ldx), y, I(ldy), I(rows));
  return true;
}

bool GemmBf16Split(const void* w, std::uint32_t n, std::uint32_t k,
                   const float* x, std::uint32_t ldx, float* y,
                   std::uint32_t ldy, std::uint32_t rows, hipStream_t stream) {
  if (n == 0 || k == 0 || k % 64 != 0 || rows == 0 ||
      !Fit({n, k, ldx, ldy, rows}))
    return false;
  const hipk::DenseMatrix m{.data = w, .bf16 = true, .n = I(n), .k = I(k)};
  hipk::GemmBf16Split(stream, m, x, I(ldx), y, I(ldy), I(rows));
  return true;
}

bool EmbedQ8(const void* qs, const void* d, std::uint32_t k, std::uint32_t ldq,
             const std::int32_t* ids, std::uint32_t rows, float* streams,
             std::uint32_t copies, hipStream_t stream) {
  if (k == 0 || k % 32 != 0 || rows == 0 || copies == 0 ||
      !Fit({k, ldq, rows, copies}))
    return false;
  hipk::EmbedQ8(stream, Q8(qs, d, 0, k, ldq), ids, I(rows), streams, I(copies));
  return true;
}

bool HcRead(const float* streams, std::uint32_t rows, const float* r,
            const float* norm, float* out, void* out16, const float* r2,
            const float* norm2, float* out2, float eps, std::uint32_t ldo,
            hipStream_t stream) {
  if (!HcFits(rows, ldo, kEmbd) || !OneOutput(out, out16) ||
      !SecondRead(r2, norm2, out2))
    return false;
  hipk::HcRead(stream, streams, I(rows), r, norm, Output(out, out16), r2, norm2,
               out2, eps, I(ldo), out16 != nullptr);
  return true;
}

bool HcWrite(float* streams, std::uint32_t rows, const float* mix,
             const float* w, const float* update, std::uint32_t ldu,
             hipStream_t stream) {
  if (!HcFits(rows, kEmbd, ldu))
    return false;
  hipk::HcWrite(stream, streams, I(rows), mix, w, update, I(ldu));
  return true;
}

bool HcWriteRead(float* streams, std::uint32_t rows, const float* mix,
                 const float* w, const float* update, const float* r,
                 const float* norm, float* out, void* out16, const float* r2,
                 const float* norm2, float* out2, float eps, std::uint32_t ldo,
                 std::uint32_t ldu, hipStream_t stream) {
  if (!HcFits(rows, ldo, ldu) || !OneOutput(out, out16) ||
      !SecondRead(r2, norm2, out2))
    return false;
  hipk::HcWriteRead(stream, streams, I(rows), mix, w, update, r, norm,
                    Output(out, out16), r2, norm2, out2, eps, I(ldo), I(ldu),
                    out16 != nullptr);
  return true;
}

bool HcWriteReadDeferred(const float* streams, std::uint32_t rows,
                         const float* mix, const float* w, const float* update,
                         const float* r, const float* norm, float* out,
                         void* out16, float eps, std::uint32_t ldo,
                         std::uint32_t ldu, hipStream_t stream) {
  if (!HcFits(rows, ldo, ldu) || !OneOutput(out, out16))
    return false;
  // The deferred write is not stored: the streams are only read.
  hipk::HcWriteReadDeferred(stream, const_cast<float*>(streams), I(rows), mix,
                            w, update, r, norm, Output(out, out16), eps, I(ldo),
                            I(ldu), out16 != nullptr);
  return true;
}

bool HcWrite2Read(float* streams, std::uint32_t rows, const float* mix0,
                  const float* w0, const float* update0, const float* mix,
                  const float* w, const float* update, const float* r,
                  const float* norm, float* out, void* out16, const float* r2,
                  const float* norm2, float* out2, float eps, std::uint32_t ldo,
                  std::uint32_t ldu, hipStream_t stream) {
  if (!HcFits(rows, ldo, ldu) || !OneOutput(out, out16) ||
      !SecondRead(r2, norm2, out2))
    return false;
  hipk::HcWrite2Read(stream, streams, I(rows), mix0, w0, update0, mix, w,
                     update, r, norm, Output(out, out16), r2, norm2, out2, eps,
                     I(ldo), I(ldu), out16 != nullptr);
  return true;
}

bool RmsNorm(const float* x, std::uint32_t ldx, const float* w, float* out,
             void* out16, std::uint32_t ldo, std::uint32_t dim,
             std::uint32_t rows, float eps, hipStream_t stream) {
  if (rows == 0 || dim == 0 || !Fit({ldx, ldo, dim, rows}) ||
      !OneOutput(out, out16))
    return false;
  hipk::RmsNorm(stream, x, I(ldx), w, Output(out, out16), I(ldo), I(dim),
                I(rows), eps, out16 != nullptr);
  return true;
}

bool LayerNorm(const float* x, std::uint32_t ldx, const float* w,
               const float* b, float* out, std::uint32_t ldo, std::uint32_t dim,
               std::uint32_t rows, float eps, hipStream_t stream) {
  if (rows == 0 || dim == 0 || !Fit({ldx, ldo, dim, rows}))
    return false;
  hipk::LayerNorm(stream, x, I(ldx), w, b, out, I(ldo), I(dim), I(rows), eps);
  return true;
}

bool Add(const float* a, const float* b, float* out, std::size_t n,
         hipStream_t stream) {
  if (n == 0 || !Fit({n}))
    return false;
  hipk::Add(stream, a, b, out, n);
  return true;
}

bool GdpDecodeFused(const float* proj, std::uint32_t ld_proj, float* hist,
                    const float* w, float* conv, std::uint32_t rows,
                    std::uint32_t tree_mode, const float* a,
                    const float* dt_bias, float* beta, float* g, float* state,
                    float* out, std::uint32_t ldo, const float* norm, float eps,
                    std::uint32_t* sync, float* delta, hipStream_t stream) {
  static_assert(hipk::kGdpSyncWords == 26);
  // The projection row: conv channels, gate, alpha, beta.
  constexpr int kGate = 16896, kAlpha = 18432, kBeta = 18456;
  if (rows == 0 || rows > 16 || !Fit({ld_proj, ldo}) ||
      !TreeFits(tree_mode, rows) || (tree_mode != 0 && delta == nullptr))
    return false;
  return hipk::GdpDecodeFused(stream, proj, I(ld_proj), hist, w, conv,
                              I(kGdpChannels), I(rows), I(tree_mode), kAlpha,
                              kBeta, a, dt_bias, beta, g, state, out, I(ldo),
                              proj + kGate, I(ld_proj), norm, eps, sync,
                              hipk::GdpReplay{}, delta);
}

bool GdpBatchMega(const void* qs, const void* d, std::uint32_t k,
                  std::uint32_t ldq, const float* x, std::uint32_t ldx,
                  float* proj, float* const* hist, float* const* state,
                  const std::uint32_t* lane_rows, std::uint32_t lanes,
                  std::uint32_t rows, const float* w, float* conv,
                  const float* a, const float* dt_bias, float* beta, float* g,
                  float* out, std::uint32_t ldo, const float* norm, float eps,
                  std::uint32_t* sync, float* delta, hipStream_t stream) {
  // The projection row: conv channels, gate, alpha, beta.
  constexpr std::uint32_t kProj = 18528;
  constexpr int kGate = 16896, kAlpha = 18432, kBeta = 18456;
  if (lanes == 0 || lanes > hipk::kBatchMaxLanes || rows == 0 || rows > 16 ||
      !Fit({k, ldq, ldx, ldo}) ||
      hipk::GdpBatchSyncBytes() != 59 * sizeof(std::uint32_t))
    return false;
  hipk::GdpBatchArgs args;
  std::uint32_t next = 0;
  for (std::uint32_t l = 0; l < lanes; ++l) {
    if (lane_rows[l] == 0 || lane_rows[l] > rows - next)
      return false;
    args.lane[l].hist = hist[l];
    args.lane[l].state = state[l];
    args.lane[l].row0 = I(next);
    args.lane[l].rows = I(lane_rows[l]);
    next += lane_rows[l];
  }
  if (next != rows)
    return false;
  args.rows = I(rows);
  args.nlanes = I(lanes);
  args.proj_w = Q8(qs, d, kProj, k, ldq);
  args.x = x;
  args.ldx = I(ldx);
  args.proj = proj;
  args.ld_proj = I(kProj);
  args.conv_w = w;
  args.conv = conv;
  args.alpha_off = kAlpha;
  args.beta_off = kBeta;
  args.a = a;
  args.dt_bias = dt_bias;
  args.beta = beta;
  args.g = g;
  args.out = out;
  args.ldo = I(ldo);
  args.gate = proj + kGate;
  args.ld_gate = I(kProj);
  args.norm = norm;
  args.eps = eps;
  args.delta = delta;
  args.sync = sync;
  return hipk::GdpBatchMega(stream, args);
}

bool GdpSettle(float* const* state, float* const* hist, std::uint32_t count,
               const float* log, std::uint32_t row0, std::uint32_t n,
               std::uint32_t path, hipStream_t stream) {
  constexpr std::size_t kRows = 16;
  if (count == 0 || count > hipk::GdpSettleList::kMax || n == 0 || n > 8)
    return false;
  for (std::uint32_t i = 0; i < n; ++i)
    if (std::size_t{row0} + ((path >> (4 * i)) & 15u) >= kRows)
      return false;
  // The kernel only reads the log.
  float* p = const_cast<float*>(log);
  hipk::GdpSettleList list;
  list.replay.log.proj = p + row0 * hipk::kGdpLogProj;
  p += kRows * hipk::kGdpLogProj;
  list.replay.log.conv = p + row0 * hipk::kGdpLogConv;
  p += kRows * hipk::kGdpLogConv;
  list.replay.log.delta = p + row0 * hipk::kGdpLogDelta;
  p += kRows * hipk::kGdpLogDelta;
  list.replay.log.g = p + row0 * hipk::kGdpLogG;
  list.replay.n = I(n);
  list.replay.path = path;
  list.log_stride = kRows * (hipk::kGdpLogProj + hipk::kGdpLogConv +
                             hipk::kGdpLogDelta + hipk::kGdpLogG);
  static_assert(kRows * (hipk::kGdpLogProj + hipk::kGdpLogConv +
                         hipk::kGdpLogDelta + hipk::kGdpLogG) ==
                640896);
  for (std::uint32_t i = 0; i < count; ++i) {
    list.state[i] = state[i];
    list.hist[i] = hist[i];
  }
  list.n = I(count);
  hipk::GdpSettle(stream, list);
  return true;
}

bool GdpConv(const float* x, std::uint32_t ldx, float* hist, const float* w,
             float* out, std::uint32_t rows, hipStream_t stream) {
  if (rows == 0 || !Fit({ldx, rows}))
    return false;
  hipk::GdpConv(stream, x, I(ldx), hist, w, out, I(kGdpChannels), I(rows));
  return true;
}

bool GdpConvCapture(const float* x, std::uint32_t ldx, const float* hist,
                    const std::uint32_t* capture_rows, float* const* dst,
                    std::uint32_t captures, std::uint32_t rows,
                    hipStream_t stream) {
  hipk::RowCaptures cap;
  if (captures == 0 || !Fit({ldx, rows}) ||
      !CapturesOf(capture_rows, dst, captures, rows, cap))
    return false;
  hipk::GdpConvCapture(stream, x, I(ldx), hist, I(kGdpChannels), cap);
  return true;
}

bool GdpPrep(const float* proj, std::uint32_t ld_proj, std::uint32_t alpha_off,
             std::uint32_t beta_off, const float* a, const float* dt_bias,
             float* beta, float* g, std::uint32_t rows, hipStream_t stream) {
  if (rows == 0 || !Fit({ld_proj, alpha_off, beta_off, rows}))
    return false;
  hipk::GdpPrep(stream, proj, I(ld_proj), I(alpha_off), I(beta_off), a, dt_bias,
                beta, g, I(rows));
  return true;
}

bool GdpRecur(float* state, const float* conv_out, const float* beta,
              const float* g, float* out, std::uint32_t rows,
              std::uint32_t ldo, hipStream_t stream) {
  if (rows == 0 || !Fit({ldo, rows}))
    return false;
  hipk::GdpRecur(stream, state, conv_out, beta, g, out, I(rows), I(ldo));
  return true;
}

bool GdpRecurPrefill(float* state, const float* conv_out, const float* beta,
                     const float* g, float* out, std::uint32_t rows,
                     std::uint32_t ldo, hipStream_t stream) {
  if (rows == 0 || !Fit({ldo, rows}))
    return false;
  hipk::GdpRecurPrefill(stream, state, conv_out, beta, g, out, I(rows), I(ldo));
  return true;
}

bool GdpRecurCaptured(float* state, const float* conv_out, const float* beta,
                      const float* g, float* out, std::uint32_t rows,
                      std::uint32_t ldo, const std::uint32_t* capture_rows,
                      float* const* dst, std::uint32_t captures,
                      hipStream_t stream) {
  hipk::RowCaptures cap;
  if (rows == 0 || captures == 0 || !Fit({ldo, rows}) ||
      !CapturesOf(capture_rows, dst, captures, rows, cap))
    return false;
  hipk::GdpRecurPrefill(stream, state, conv_out, beta, g, out, I(rows), I(ldo),
                        &cap);
  return true;
}

bool GdpGateNorm(float* o, const float* gate, std::uint32_t ld_gate,
                 const float* norm, std::uint32_t rows, float eps,
                 std::uint32_t ldo, hipStream_t stream) {
  if (rows == 0 || !Fit({ld_gate, ldo, rows}))
    return false;
  hipk::GdpGateNorm(stream, o, gate, I(ld_gate), norm, I(rows), eps, I(ldo));
  return true;
}

bool GdpGateNormF16(const float* o, const float* gate, std::uint32_t ld_gate,
                    const float* norm, std::uint32_t rows, float eps,
                    std::uint32_t ldo, void* out16, hipStream_t stream) {
  if (rows == 0 || !Fit({ld_gate, ldo, rows}))
    return false;
  // With out16, `o` is only read.
  hipk::GdpGateNorm(stream, const_cast<float*>(o), gate, I(ld_gate), norm,
                    I(rows), eps, I(ldo), static_cast<_Float16*>(out16));
  return true;
}

bool StoreF16Rows(const float* x, std::uint32_t ldx, void* cache,
                  std::uint32_t dim, std::uint32_t pos0, std::uint32_t rows,
                  hipStream_t stream) {
  if (rows == 0 || dim == 0 ||
      !Fit({ldx, std::size_t{rows} * dim, std::size_t{pos0} + rows}))
    return false;
  hipk::StoreF16Rows(stream, x, I(ldx), static_cast<__half*>(cache), I(dim),
                     I(pos0), I(rows));
  return true;
}

bool IndexerScores(const float* q, const float* w, float w_scale,
                   const void* keys, std::uint32_t pos0, std::uint32_t rows,
                   float* score, std::uint32_t ld, std::uint32_t tree_mode,
                   hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{pos0} + rows + 511, ld}) ||
      !TreeFits(tree_mode, rows))
    return false;
  hipk::IndexerScores(stream, q, w, w_scale, static_cast<const __half*>(keys),
                      I(std::size_t{pos0} + rows), I(pos0), I(rows), score,
                      I(ld), I(tree_mode));
  return true;
}

bool IndexerScoresMma(const float* q, const float* w, float w_scale,
                      const void* keys, std::uint32_t pos0, std::uint32_t rows,
                      float* score, std::uint32_t ld, hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{pos0} + rows + 511, ld}))
    return false;
  hipk::IndexerScoresMma(
      stream, q, w, w_scale, static_cast<const __half*>(keys),
      I(std::size_t{pos0} + rows), I(pos0), I(rows), score, I(ld));
  return true;
}

bool TopK(const float* score, std::uint32_t ld, std::uint32_t pos0,
          std::uint32_t rows, std::int32_t* sel, std::int32_t* count,
          float* scratch, hipStream_t stream) {
  static_assert(sizeof(hipk::TopKSplitScratch) ==
                kTopKScratchFloats * sizeof(float));
  if (rows == 0 || !Fit({std::size_t{pos0} + rows, ld}))
    return false;
  hipk::TopK(stream, score, I(ld), I(pos0), I(rows), I(kTopKeys), sel, count,
             scratch);
  return true;
}

// hipk::IndexerTopKFiltered up to its read of the overflow word.
bool IndexerTopKFiltered(const float* q, const float* w, float w_scale,
                         const void* keys, std::uint32_t pos0,
                         std::uint32_t rows, float* scratch,
                         std::size_t scratch_floats, std::int32_t* sel,
                         std::int32_t* count, hipStream_t stream) {
  using namespace hipk;
  if (rows == 0 || rows > 1024 ||
      std::size_t{rows} * kFilterSplits > kFilterHeader - 1025 ||
      pos0 < 32768 || !Fit({std::size_t{pos0} + rows + 511}))
    return false;
  int sample = 16384;
  if (pos0 >= 655360)
    sample = 40960;
  else if (pos0 >= 393216)
    sample = 32768;
  else if (pos0 >= 196608)
    sample = 24576;
  Filter f;
  if (!FilterOf(pos0, rows, sample, kFilterSplits, scratch, scratch_floats, f))
    return false;
  const auto* cache = static_cast<const __half*>(keys);
  const int nt = I(rows), n_kv = I(std::size_t{pos0} + rows);
  const int k = I(kTopKeys);
  IndexerScoreMmaSampleKernel<<<dim3(Blocks(rows, kIdxTileTokens),
                                     f.tiles / (kIdxTileKeys / 16)),
                                256, 0, stream>>>(
      q, w, w_scale, cache, f.p0_tiles, f.tiles, nt, f.sample_scores, f.sample);
  TopKThresholdKernel<<<rows, kTopKThreads, 0, stream>>>(
      f.sample_scores, f.sample, f.sample, k, f.lb, f.split_count, f.overflow);
  IndexerScoreMmaFilterKernel<<<
      dim3(Blocks(rows, kIdxTileTokens), kFilterSplits), 256, 0, stream>>>(
      q, w, w_scale, cache, n_kv, I(pos0), nt, f.lb, f.cand, f.per_split,
      f.split_count, f.overflow);
  TopKCandKernel<kFilterSplits><<<rows, kTopKThreads, 0, stream>>>(
      f.cand, f.per_split, f.split_count, f.overflow, k, sel, count);
  return true;
}

// hipk::IndexerTopKDecodeFiltered up to its read of the overflow word.
bool IndexerTopKDecodeFiltered(const float* q, const float* w, float w_scale,
                               const void* keys, std::uint32_t pos0,
                               std::uint32_t rows, float* scratch,
                               std::size_t scratch_floats, std::int32_t* sel,
                               std::int32_t* count, std::uint32_t tree_mode,
                               hipStream_t stream) {
  using namespace hipk;
  if (rows == 0 || rows > 8 || pos0 < 32768 ||
      !Fit({std::size_t{pos0} + rows + 511}) || !TreeFits(tree_mode, rows))
    return false;
  int sample = 16384;
  if (pos0 >= 524288)
    sample = 32768;
  else if (pos0 >= 196608)
    sample = 24576;
  Filter f;
  if (!FilterOf(pos0, rows, sample, kDecodeFilterSplits, scratch,
                scratch_floats, f))
    return false;
  const auto* cache = static_cast<const __half*>(keys);
  const int nt = I(rows), n_kv = I(std::size_t{pos0} + rows);
  const int k = I(kTopKeys);
  IndexerScoreDecodeSampleKernel<<<dim3(1, f.tiles / (kIdxTileKeys / 16)), 256,
                                   0, stream>>>(
      q, w, w_scale, cache, f.p0_tiles, f.tiles, nt, f.sample_scores, f.sample);
  TopKThresholdKernel<<<rows, kTopKThreads, 0, stream>>>(
      f.sample_scores, f.sample, f.sample, k, f.lb, f.split_count, f.overflow);
  IndexerScoreDecodeMmaFilterKernel<<<dim3(1, kDecodeFilterSplits), 256, 0,
                                      stream>>>(
      q, w, w_scale, cache, n_kv, I(pos0), nt, f.lb, f.cand, f.per_split,
      f.split_count, f.overflow, I(tree_mode));
  TopKCandKernel<kDecodeFilterSplits><<<rows, kTopKThreads, 0, stream>>>(
      f.cand, f.per_split, f.split_count, f.overflow, k, sel, count);
  return true;
}

bool AttentionDense(const float* q, std::uint32_t ldq, const void* k_cache,
                    const void* v_cache, std::uint32_t pos0, std::uint32_t rows,
                    float* out, std::uint32_t ldo, float* scratch,
                    std::uint32_t tree_mode, hipStream_t stream) {
  // AttentionKernel keeps the scores of at most 2048 keys.
  if (rows == 0 || std::size_t{pos0} + rows > kTopKeys || !Fit({ldq, ldo}) ||
      !TreeFits(tree_mode, rows))
    return false;
  hipk::Attention(stream, q, I(ldq), static_cast<const __half*>(k_cache),
                  static_cast<const __half*>(v_cache), I(pos0), I(rows),
                  nullptr, nullptr, I(kTopKeys), out, I(ldo), scratch,
                  I(tree_mode));
  return true;
}

bool AttentionSparse(const float* q, std::uint32_t ldq, const void* k_cache,
                     const void* v_cache, std::uint32_t pos0,
                     std::uint32_t rows, const std::int32_t* sel,
                     const std::int32_t* count, float* out, std::uint32_t ldo,
                     float* scratch, std::uint32_t tree_mode,
                     hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{pos0} + rows, ldq, ldo}) ||
      !TreeFits(tree_mode, rows))
    return false;
  hipk::Attention(stream, q, I(ldq), static_cast<const __half*>(k_cache),
                  static_cast<const __half*>(v_cache), I(pos0), I(rows), sel,
                  count, I(kTopKeys), out, I(ldo), scratch, I(tree_mode));
  return true;
}

bool RouterSelect(const float* logits, const float* bias, float scale,
                  std::int32_t* ids, float* weights, std::uint32_t rows,
                  hipStream_t stream) {
  if (rows == 0 || !Fit({rows}))
    return false;
  hipk::RouterSelect(stream, logits, bias, scale, ids, weights, I(rows));
  return true;
}

bool MoeUp(const void* qs, const void* e, bool packed, const float* latent,
           const std::int32_t* ids, float* h, std::uint32_t rows,
           hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{rows} * 10}))
    return false;
  hipk::MoeUp(stream, UpExperts(qs, e, packed), latent, ids, h, I(rows));
  return true;
}

bool MoeDown(const void* qs, const void* e, const float* h,
             const std::int32_t* ids, const float* weights, float* yslot,
             const float* norm_w, float* latn, std::uint32_t ldo, float eps,
             std::uint32_t rows, hipStream_t stream) {
  if (rows == 0 || !Fit({std::size_t{rows} * 10, ldo}))
    return false;
  hipk::Mxfp4Experts down;
  down.qs = static_cast<const std::uint8_t*>(qs);
  down.e = static_cast<const std::uint8_t*>(e);
  down.n = I(kLatent);
  down.k = I(kExpertFf);
  down.pairs = true;
  hipk::MoeDown(stream, down, h, ids, weights, yslot, norm_w, latn, I(ldo), eps,
                I(rows));
  return true;
}

bool ArgmaxRows(const float* x, std::uint32_t ld, std::uint32_t n,
                std::uint32_t rows, std::int32_t* out, float* prob,
                hipStream_t stream) {
  if (n == 0 || rows == 0 ||
      rows > static_cast<std::uint32_t>(hipk::kArgMaxRows) || !Fit({ld, n}))
    return false;
  hipk::ArgmaxRows(stream, x, I(ld), I(n), I(rows), out, prob);
  return true;
}

bool TopRow(const float* x, std::uint32_t n, std::uint32_t k, std::int32_t* ids,
            float* vals, hipStream_t stream) {
  if (n == 0 || k == 0 || k > 64 || !Fit({n}))
    return false;
  hipk::TopRow(stream, x, I(n), I(k), ids, vals);
  return true;
}

bool RepackQ8(const void* raw, void* qs, void* d, std::size_t n,
              std::uint32_t k, std::uint32_t ldq, hipStream_t stream) {
  if (n == 0 || k == 0 || k % 32 != 0 || !Fit({n, k, ldq}))
    return false;
  hipk::RepackQ8(stream, raw, static_cast<std::int8_t*>(qs),
                 static_cast<__half*>(d), n * (k / 32), I(k), I(ldq));
  return true;
}

bool RepackMxfp4(const void* raw, void* qs, void* e, std::uint32_t experts,
                 std::uint32_t n, std::uint32_t k, hipStream_t stream) {
  if (experts == 0 || n == 0 || k == 0 || k % 128 != 0 || !Fit({experts, n, k}))
    return false;
  hipk::RepackMxfp4(stream, raw, static_cast<std::uint8_t*>(qs),
                    static_cast<std::uint8_t*>(e),
                    std::size_t{experts} * n * (k / 32), I(n), I(k));
  return true;
}

bool RepackMxfp4Pairs(const void* raw, void* qs, void* e, std::uint32_t experts,
                      std::uint32_t n, std::uint32_t k, hipStream_t stream) {
  if (experts == 0 || n == 0 || n % 128 != 0 || k == 0 || k % 128 != 0 ||
      !Fit({experts, n, k}))
    return false;
  hipk::RepackMxfp4Pairs(stream, raw, static_cast<std::uint8_t*>(qs),
                         static_cast<std::uint8_t*>(e),
                         std::size_t{experts} * n * (k / 32), I(n), I(k));
  return true;
}

bool PackMxfp4E2(const void* qs, const void* e, std::uint32_t experts,
                 std::uint32_t n, std::uint32_t* out, std::int32_t* ok,
                 hipStream_t stream) {
  if (experts == 0 || n == 0 || !Fit({experts, n}))
    return false;
  const std::size_t total_rows = std::size_t{experts} * n;
  hipk::PackMxfp4E2Kernel<<<hipk::Blocks(total_rows, 256), 256, 0, stream>>>(
      static_cast<const uint4*>(qs), static_cast<const std::uint8_t*>(e),
      total_rows, I(n), reinterpret_cast<uint2*>(out), ok);
  return true;
}

bool ToBf16(const float* x, void* y, std::size_t n, std::int32_t* inexact,
            hipStream_t stream) {
  if (n == 0 || n / 256 >= INT_MAX)
    return false;
  hipk::ToBf16(stream, x, static_cast<std::uint16_t*>(y), n, inexact);
  return true;
}

}  // namespace gufo::models::nemochonk::flat
