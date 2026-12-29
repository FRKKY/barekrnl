// Flat launchers for the Mistral 5 (NemoChonk Nano) kernels
// (crates/nemochonk/hip): the matrix, copy-list and capture structs
// of the kernel headers built from flat pointers and scalars that launch.toml
// can describe. Each adapter refuses (returns false, launching nothing) a
// geometry the kernels do not handle.
//
// adapters_kernels.hip and adapters_prefill.hip include Gufo's
// nemochonk_kernels.hip and nemochonk_prefill.hip and add the launch halves of
// the functions that wait for the device inside (PackMxfp4E2,
// Mxfp4ScaleRange, IndexerTopKFiltered, IndexerTopKDecodeFiltered): the
// caller reads the results back. adapters_vision.hip includes the image
// encoder's kernels.
//
// Q8 matrices: qs int8 rows of ldq bytes, d binary16 scales [n][k / 32].
// Rows of binary16 activations count their strides in halves.
#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::flat {

// --- adapters_kernels.hip: hip/nemochonk_kernels.hpp -------------------------

/// CopyRegions of `count` regions of floats[i] floats (a multiple of 4).
bool CopyRegions(const float* const* src, float* const* dst,
                 const std::uint32_t* floats, std::uint32_t count,
                 hipStream_t stream);

bool GemvQ8(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
            std::uint32_t ldq, const float* x, std::uint32_t ldx, float* y,
            std::uint32_t ldy, std::uint32_t rows, std::uint32_t epilogue,
            hipStream_t stream);
bool GemvDense(const float* w, std::uint32_t n, std::uint32_t k, const float* x,
               std::uint32_t ldx, float* y, std::uint32_t ldy,
               std::uint32_t rows, hipStream_t stream);
bool GemvDenseBf16(const void* w, std::uint32_t n, std::uint32_t k,
                   const float* x, std::uint32_t ldx, float* y,
                   std::uint32_t ldy, std::uint32_t rows, hipStream_t stream);
bool GemmBf16Split(const void* w, std::uint32_t n, std::uint32_t k,
                   const float* x, std::uint32_t ldx, float* y,
                   std::uint32_t ldy, std::uint32_t rows, hipStream_t stream);

bool EmbedQ8(const void* qs, const void* d, std::uint32_t k, std::uint32_t ldq,
             const std::int32_t* ids, std::uint32_t rows, float* streams,
             std::uint32_t copies, hipStream_t stream);

/// The hyper-connection calls read into `out` (F32) or `out16` (binary16),
/// exactly one of them given; the second read (r2, norm2, out2) is given
/// whole or not at all.
bool HcRead(const float* streams, std::uint32_t rows, const float* r,
            const float* norm, float* out, void* out16, const float* r2,
            const float* norm2, float* out2, float eps, std::uint32_t ldo,
            hipStream_t stream);
bool HcWrite(float* streams, std::uint32_t rows, const float* mix,
             const float* w, const float* update, std::uint32_t ldu,
             hipStream_t stream);
bool HcWriteRead(float* streams, std::uint32_t rows, const float* mix,
                 const float* w, const float* update, const float* r,
                 const float* norm, float* out, void* out16, const float* r2,
                 const float* norm2, float* out2, float eps, std::uint32_t ldo,
                 std::uint32_t ldu, hipStream_t stream);
bool HcWriteReadDeferred(const float* streams, std::uint32_t rows,
                         const float* mix, const float* w, const float* update,
                         const float* r, const float* norm, float* out,
                         void* out16, float eps, std::uint32_t ldo,
                         std::uint32_t ldu, hipStream_t stream);
bool HcWrite2Read(float* streams, std::uint32_t rows, const float* mix0,
                  const float* w0, const float* update0, const float* mix,
                  const float* w, const float* update, const float* r,
                  const float* norm, float* out, void* out16, const float* r2,
                  const float* norm2, float* out2, float eps, std::uint32_t ldo,
                  std::uint32_t ldu, hipStream_t stream);

bool RmsNorm(const float* x, std::uint32_t ldx, const float* w, float* out,
             void* out16, std::uint32_t ldo, std::uint32_t dim,
             std::uint32_t rows, float eps, hipStream_t stream);
bool LayerNorm(const float* x, std::uint32_t ldx, const float* w,
               const float* b, float* out, std::uint32_t ldo, std::uint32_t dim,
               std::uint32_t rows, float eps, hipStream_t stream);
bool Add(const float* a, const float* b, float* out, std::size_t n,
         hipStream_t stream);

/// GdpDecodeFused: conv, prep, recurrence and gated norm of one session's
/// rows. With `delta` (a verification) hist and state stay as they are and
/// proj, conv, g and delta are the rows' log for GdpSettle. `sync` is 26
/// zeroed words, which the launch leaves zeroed.
bool GdpDecodeFused(const float* proj, std::uint32_t ld_proj, float* hist,
                    const float* w, float* conv, std::uint32_t rows,
                    std::uint32_t tree_mode, const float* a,
                    const float* dt_bias, float* beta, float* g, float* state,
                    float* out, std::uint32_t ldo, const float* norm, float eps,
                    std::uint32_t* sync, float* delta, hipStream_t stream);
/// GdpBatchMega: the projection of all rows and GdpDecodeFused of every
/// session in one launch. Session l has the next lane_rows[l] rows. Chains
/// only; false for shapes the kernel leaves to separate launches. `sync` is
/// 59 zeroed words, which the launch leaves zeroed.
bool GdpBatchMega(const void* qs, const void* d, std::uint32_t k,
                  std::uint32_t ldq, const float* x, std::uint32_t ldx,
                  float* proj, float* const* hist, float* const* state,
                  const std::uint32_t* lane_rows, std::uint32_t lanes,
                  std::uint32_t rows, const float* w, float* conv,
                  const float* a, const float* dt_bias, float* beta, float* g,
                  float* out, std::uint32_t ldo, const float* norm, float eps,
                  std::uint32_t* sync, float* delta, hipStream_t stream);
/// Applies n logged rows, row0 + nibble i of `path`, to every block's state
/// and history. A block's log is 16 rows of proj, of conv, of delta, of g.
bool GdpSettle(float* const* state, float* const* hist, std::uint32_t count,
               const float* log, std::uint32_t row0, std::uint32_t n,
               std::uint32_t path, hipStream_t stream);
/// GdpConv of the 16896 channels.
bool GdpConv(const float* x, std::uint32_t ldx, float* hist, const float* w,
             float* out, std::uint32_t rows, hipStream_t stream);
/// GdpConvCapture after the ascending rows capture_rows[0 .. captures).
bool GdpConvCapture(const float* x, std::uint32_t ldx, const float* hist,
                    const std::uint32_t* capture_rows, float* const* dst,
                    std::uint32_t captures, std::uint32_t rows,
                    hipStream_t stream);
bool GdpPrep(const float* proj, std::uint32_t ld_proj, std::uint32_t alpha_off,
             std::uint32_t beta_off, const float* a, const float* dt_bias,
             float* beta, float* g, std::uint32_t rows, hipStream_t stream);
bool GdpRecur(float* state, const float* conv_out, const float* beta,
              const float* g, float* out, std::uint32_t rows,
              std::uint32_t ldo, hipStream_t stream);
/// The same values for prompt passes (GdpRecurPrefill).
bool GdpRecurPrefill(float* state, const float* conv_out, const float* beta,
                     const float* g, float* out, std::uint32_t rows,
                     std::uint32_t ldo, hipStream_t stream);
bool GdpRecurCaptured(float* state, const float* conv_out, const float* beta,
                      const float* g, float* out, std::uint32_t rows,
                      std::uint32_t ldo, const std::uint32_t* capture_rows,
                      float* const* dst, std::uint32_t captures,
                      hipStream_t stream);
bool GdpGateNorm(float* o, const float* gate, std::uint32_t ld_gate,
                 const float* norm, std::uint32_t rows, float eps,
                 std::uint32_t ldo, hipStream_t stream);
bool GdpGateNormF16(const float* o, const float* gate, std::uint32_t ld_gate,
                    const float* norm, std::uint32_t rows, float eps,
                    std::uint32_t ldo, void* out16, hipStream_t stream);

bool StoreF16Rows(const float* x, std::uint32_t ldx, void* cache,
                  std::uint32_t dim, std::uint32_t pos0, std::uint32_t rows,
                  hipStream_t stream);

bool IndexerScores(const float* q, const float* w, float w_scale,
                   const void* keys, std::uint32_t pos0, std::uint32_t rows,
                   float* score, std::uint32_t ld, std::uint32_t tree_mode,
                   hipStream_t stream);
bool IndexerScoresMma(const float* q, const float* w, float w_scale,
                      const void* keys, std::uint32_t pos0, std::uint32_t rows,
                      float* score, std::uint32_t ld, hipStream_t stream);
/// Floats of TopK's `scratch` per row (TopKScratchBytes).
inline constexpr std::size_t kTopKScratchFloats = 143368;
bool TopK(const float* score, std::uint32_t ld, std::uint32_t pos0,
          std::uint32_t rows, std::int32_t* sel, std::int32_t* count,
          float* scratch, hipStream_t stream);
/// The launches of IndexerTopKFiltered / IndexerTopKDecodeFiltered. True:
/// they are queued, and `sel` and `count` hold the result unless the u32 at
/// scratch[16383] is nonzero once they ran (a candidate list overflowed: the
/// caller takes the dense path). The decode call cannot overflow when its
/// lists hold all keys of a split; the caller works that out.
bool IndexerTopKFiltered(const float* q, const float* w, float w_scale,
                         const void* keys, std::uint32_t pos0,
                         std::uint32_t rows, float* scratch,
                         std::size_t scratch_floats, std::int32_t* sel,
                         std::int32_t* count, hipStream_t stream);
bool IndexerTopKDecodeFiltered(const float* q, const float* w, float w_scale,
                               const void* keys, std::uint32_t pos0,
                               std::uint32_t rows, float* scratch,
                               std::size_t scratch_floats, std::int32_t* sel,
                               std::int32_t* count, std::uint32_t tree_mode,
                               hipStream_t stream);

/// Attention over keys 0..pos0 + t of the F16 caches (AttentionSparse: over
/// sel[t][0 .. count[t])); `scratch` as Attention takes it.
bool AttentionDense(const float* q, std::uint32_t ldq, const void* k_cache,
                    const void* v_cache, std::uint32_t pos0, std::uint32_t rows,
                    float* out, std::uint32_t ldo, float* scratch,
                    std::uint32_t tree_mode, hipStream_t stream);
bool AttentionSparse(const float* q, std::uint32_t ldq, const void* k_cache,
                     const void* v_cache, std::uint32_t pos0,
                     std::uint32_t rows, const std::int32_t* sel,
                     const std::int32_t* count, float* out, std::uint32_t ldo,
                     float* scratch, std::uint32_t tree_mode,
                     hipStream_t stream);

bool RouterSelect(const float* logits, const float* bias, float scale,
                  std::int32_t* ids, float* weights, std::uint32_t rows,
                  hipStream_t stream);
/// MoeUp over the chunk-major experts [e][4096][768]; `packed`: `e` starts
/// with PackMxfp4E2's exponents.
bool MoeUp(const void* qs, const void* e, bool packed, const float* latent,
           const std::int32_t* ids, float* h, std::uint32_t rows,
           hipStream_t stream);
/// MoeDown over the paired experts [e][768][4096].
bool MoeDown(const void* qs, const void* e, const float* h,
             const std::int32_t* ids, const float* weights, float* yslot,
             const float* norm_w, float* latn, std::uint32_t ldo, float eps,
             std::uint32_t rows, hipStream_t stream);

bool ArgmaxRows(const float* x, std::uint32_t ld, std::uint32_t n,
                std::uint32_t rows, std::int32_t* out, float* prob,
                hipStream_t stream);
bool TopRow(const float* x, std::uint32_t n, std::uint32_t k, std::int32_t* ids,
            float* vals, hipStream_t stream);

bool RepackQ8(const void* raw, void* qs, void* d, std::size_t n,
              std::uint32_t k, std::uint32_t ldq, hipStream_t stream);
bool RepackMxfp4(const void* raw, void* qs, void* e, std::uint32_t experts,
                 std::uint32_t n, std::uint32_t k, hipStream_t stream);
bool RepackMxfp4Pairs(const void* raw, void* qs, void* e, std::uint32_t experts,
                      std::uint32_t n, std::uint32_t k, hipStream_t stream);
/// TryPackMxfp4E2's launch over experts of n rows of 768 values: the packed
/// exponents to `out` ([experts][n] pairs of words); `ok`, 1 before the
/// launch, is 0 after it when a row does not fit. The caller copies `out` to
/// the front of `e`.
bool PackMxfp4E2(const void* qs, const void* e, std::uint32_t experts,
                 std::uint32_t n, std::uint32_t* out, std::int32_t* ok,
                 hipStream_t stream);
bool ToBf16(const float* x, void* y, std::size_t n, std::int32_t* inexact,
            hipStream_t stream);

// --- adapters_prefill.hip: hip/nemochonk_prefill.hpp -------------------------

/// GemmQ8 at kF16: F32 or binary16 (`F16x`) x, F32 or binary16 (`F16y`) y.
bool GemmQ8(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
            std::uint32_t ldq, const float* x, std::uint32_t ldx, float* y,
            std::uint32_t ldy, std::uint32_t rows, std::uint32_t epilogue,
            hipStream_t stream);
bool GemmQ8F16x(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
                std::uint32_t ldq, const void* x, std::uint32_t ldx, float* y,
                std::uint32_t ldy, std::uint32_t rows, std::uint32_t epilogue,
                hipStream_t stream);
bool GemmQ8F16y(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
                std::uint32_t ldq, const float* x, std::uint32_t ldx, void* y,
                std::uint32_t ldy, std::uint32_t rows, hipStream_t stream);
bool GemmQ8F16xy(const void* qs, const void* d, std::uint32_t n,
                 std::uint32_t k, std::uint32_t ldq, const void* x,
                 std::uint32_t ldx, void* y, std::uint32_t ldy,
                 std::uint32_t rows, std::uint32_t epilogue,
                 hipStream_t stream);
/// GemmQ8GdpConv of the 16896 conv channels (12288 normed) on x (F32) or x16
/// (binary16), exactly one of them given.
bool GemmQ8GdpConv(const void* qs, const void* d, std::uint32_t n,
                   std::uint32_t k, std::uint32_t ldq, const float* x,
                   const void* x16, std::uint32_t ldx, float* proj,
                   std::uint32_t ldp, const float* conv_w, float* hist,
                   float* conv_out, std::uint32_t rows,
                   const std::uint32_t* capture_rows, float* const* dst,
                   std::uint32_t captures, hipStream_t stream);

/// MoeUpGemm of up to 32768 rows on the binary16 latent, h as binary16 in
/// bucket order; `fold`: kF16Fold.
bool MoeUpGemm(const void* qs, const void* e, bool packed, const void* latent,
               const std::int32_t* ids, void* h, std::uint32_t rows,
               std::int32_t* scratch, bool fold, hipStream_t stream);
/// MoeDownGemm on the h and scratch MoeUpGemm left for the same ids.
bool MoeDownGemm(const void* qs, const void* e, const void* h,
                 const std::int32_t* ids, const float* weights, float* yslot,
                 float* out, std::uint32_t rows, const std::int32_t* scratch,
                 bool fold, hipStream_t stream);
/// Mxfp4ScaleRange's launch; `range` holds {255, 0, 255, 0, -255} before it
/// and {lo, hi, lo_all, hi_all, fold_excess} after.
bool Mxfp4ScaleRange(const void* qs, const void* e, std::uint32_t experts,
                     std::uint32_t n, std::uint32_t k, bool pairs,
                     std::int32_t* range, hipStream_t stream);

/// AttentionPrefill at kF16.
bool AttentionPrefillDense(const float* q, std::uint32_t ldq,
                           const void* k_cache, const void* v_cache,
                           std::uint32_t pos0, std::uint32_t rows, float* out,
                           std::uint32_t ldo, hipStream_t stream);
bool AttentionPrefillSparse(const float* q, std::uint32_t ldq,
                            const void* k_cache, const void* v_cache,
                            std::uint32_t pos0, std::uint32_t rows,
                            const std::int32_t* sel, const std::int32_t* count,
                            float* out, std::uint32_t ldo, hipStream_t stream);

// --- adapters_heads.hip: hip/nemochonk_{draft_head,head_screen,sparse_gemv}
// ---

bool ColumnEnergy(const void* qs, const void* d, std::uint32_t n,
                  std::uint32_t k, std::uint32_t ldq, float* energy,
                  hipStream_t stream);
/// The signs of the kSignDims columns `dims`.
bool BuildSignMatrix(const void* qs, const void* d, std::uint32_t n,
                     std::uint32_t k, std::uint32_t ldq,
                     const std::int32_t* dims, std::uint32_t* bits,
                     float* scale, hipStream_t stream);
/// SignScoresChunkTop over the 3072-wide sign matrix.
bool SignScoresChunkTop(const std::uint32_t* bits, const float* scale,
                        const std::int32_t* dims, std::uint32_t n,
                        const float* x,
                        std::uint32_t per_chunk, std::int32_t* ids,
                        hipStream_t stream);
bool GatherGemvQ8(const void* qs, const void* d, std::uint32_t k,
                  std::uint32_t ldq, const std::int32_t* rows, std::uint32_t m,
                  const float* x, float* y, hipStream_t stream);
bool ShortlistPick(const float* logits, const std::int32_t* ids,
                   std::uint32_t m, std::int32_t* token, float* prob,
                   hipStream_t stream);
/// SignScoresChunkTop and GatherGemvQ8 for `lanes` rows, x + l ldx of row l;
/// its ids and logits follow those of the row before.
bool SignScoresChunkTopLanes(const std::uint32_t* bits, const float* scale,
                             const std::int32_t* dims, std::uint32_t n,
                             const float* x, std::uint32_t ldx,
                             std::uint32_t lanes, std::uint32_t per_chunk,
                             std::int32_t* ids, hipStream_t stream);
bool GatherGemvQ8Lanes(const void* qs, const void* d, std::uint32_t k,
                       std::uint32_t ldq, const std::int32_t* rows,
                       std::uint32_t m, const float* x, std::uint32_t ldx,
                       std::uint32_t lanes, float* y, hipStream_t stream);
/// MapIds; an index outside [0, m) (TopRow's 0x7FFFFFFF for a row with fewer
/// than k non-NaN values) maps as 0.
bool MapIds(const std::int32_t* table, std::uint32_t m, std::int32_t* idx,
            std::uint32_t k, hipStream_t stream);

/// BuildScreen into `sketch`, and its four slacks to the device's `slack`;
/// waits. False when the head has no usable sketch.
bool BuildScreen(const void* qs8, const void* d8, std::uint32_t n,
                 std::uint32_t k, std::uint32_t ldq, std::uint32_t* sketch,
                 float* slack, hipStream_t stream);
bool ScreenHead(const void* qs8, const void* d8, std::uint32_t n,
                std::uint32_t k, std::uint32_t ldq, const std::uint32_t* sketch,
                float slack0, float slack1, float slack2, float slack3,
                const float* x, std::uint32_t ldx, float* logits,
                std::uint32_t ldy, std::uint32_t rows, void* scratch,
                float margin, hipStream_t stream);

bool BuildColQ8(const void* qs8, const void* d8, std::uint32_t n,
                std::uint32_t k, std::uint32_t ldq, void* qs, void* d,
                hipStream_t stream);
bool ColGemvQ8(const void* qs, const void* d, std::uint32_t n, std::uint32_t k,
               const float* x, std::uint32_t ldx, float* y, std::uint32_t ldy,
               std::uint32_t rows, float* scratch, hipStream_t stream);

// --- adapters_vision.hip: vision/nemochonk_vision_encoder.hip ----------------
//
// The image encoder's activations and matrices are BF16 rows. `cols` x `rows`
// is the patch grid, at most 110 a side; `padded` is its patch count rounded
// up to whole query tiles of 128.

/// Patches of the planar F32 image [3][rows * 14][cols * 14].
bool VisionPatchify(const float* chw, std::uint32_t cols, std::uint32_t rows,
                    void* patches, hipStream_t stream);
bool VisionRmsNorm(const void* x, const float* w, void* out, std::uint32_t rows,
                   hipStream_t stream);
/// `rope_rows` and `rope_cols` hold 32 (cos, sin) pairs a position.
bool VisionQkvRope(const void* qkv, const float* rope_rows,
                   const float* rope_cols, std::uint32_t cols,
                   std::uint32_t rows, std::uint32_t padded, void* q, void* k,
                   void* vt, hipStream_t stream);
bool VisionAttention(const void* q, const void* k, const void* vt, void* out,
                     std::uint32_t count, std::uint32_t padded,
                     hipStream_t stream);
bool VisionAddRmsNorm(void* x, const void* r, const float* w, void* out,
                      std::uint32_t rows, hipStream_t stream);
/// VisionAddRmsNorm with `out` = `r`.
bool VisionAddRmsNormInPlace(void* x, void* r, const float* w,
                             std::uint32_t rows, hipStream_t stream);
bool VisionSiluMul(const void* gu, void* out, std::uint32_t rows,
                   hipStream_t stream);
bool VisionMerge(const void* x, std::uint32_t cols, std::uint32_t rows,
                 void* out, hipStream_t stream);
bool VisionGeluTanh(void* x, std::size_t n, hipStream_t stream);
bool VisionWiden(const void* x, float* out, std::size_t n, hipStream_t stream);

// --- adapters_heads.hip: hip/nemochonk_prefetch.hpp ----------------------------

/// Reads `a`, then `b` (none if null), so the next launch finds them cached.
bool Prefetch(const void* a, std::size_t a_bytes, const void* b,
              std::size_t b_bytes, hipStream_t stream);

}  // namespace gufo::models::nemochonk::flat
