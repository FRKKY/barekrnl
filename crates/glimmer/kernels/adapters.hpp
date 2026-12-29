#ifndef BAREKRNL_GLIMMER_KERNELS_ADAPTERS_HPP_
#define BAREKRNL_GLIMMER_KERNELS_ADAPTERS_HPP_

// The kernels of crates/glimmer/hip with flat arguments, for launch.toml.
// Every function returns false, with nothing launched, for a shape the
// kernels do not take.
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::muse_glimmer::flat {

/// QuantizeActivationRows.
bool Quantize(const float* x, std::uint32_t* codes, float* sums, float* scale, float* blocks,
              std::uint32_t rows, std::uint32_t cols, hipStream_t stream);
/// Project: `count` matrices of m[i] rows by the same activation rows.
bool Project(const std::uint32_t* const* codes, const void* const* scale,
             const void* const* offset, const std::uint32_t* m,
             float* const* y, std::uint32_t count, const std::uint32_t* x_codes,
             const float* x_sums, const float* x_scale, const float* x_blocks, std::uint32_t rows,
             std::uint32_t cols, hipStream_t stream);
/// EmbedTokens; `table` is the number of rows of the table.
bool Embed(const std::uint32_t* codes, const void* scale, const void* offset,
           const std::int32_t* tokens, float* x, std::uint32_t rows,
           std::uint32_t cols, float eps, bool normalize, hipStream_t stream);
/// AddNormQuantize to INT8 activations; `add` and `add_gain` come together.
bool AddNorm(float* x, const float* add, const float* add_gain, float add_eps,
             const float* gain, float eps, std::uint32_t* codes, float* sums,
             float* scale, float* blocks, std::uint32_t rows, std::uint32_t cols,
             hipStream_t stream);
/// SwiGluQuantize.
bool SwiGlu(const float* gate, const float* up, std::uint32_t* codes,
            float* sums, float* scale, float* blocks, std::uint32_t rows, std::uint32_t cols,
            hipStream_t stream);
bool CapLogits(float* logits, std::uint32_t rows, std::uint32_t cols,
               float multiplier, float cap, hipStream_t stream);
bool Argmax(const float* logits, std::int32_t* best, std::uint32_t rows,
            std::uint32_t cols, hipStream_t stream);

/// PrepareAttention into binary16 keys and values, a ring of `tiles` tiles.
/// `q` and `q_out` come together; `turns` is 64 doubles, or null.
bool PrepareHalf(const float* q, const float* k, const float* v, void* q_out,
                 void* k_cache, void* v_cache, std::uint32_t tiles,
                 std::uint32_t rows, std::uint32_t heads,
                 std::uint32_t kv_heads, std::uint32_t first_position,
                 float eps, float qk_scale, const float* q_gain,
                 const float* k_gain, const void* turns, hipStream_t stream);
/// PrepareAttention into packed INT4 keys and values without rotation.
bool PreparePacked(const float* q, const float* k, const float* v, void* q_out,
                   std::uint32_t* k_cache, std::uint32_t* v_cache,
                   std::uint32_t* k_meta, std::uint32_t* v_meta,
                   std::uint32_t tiles, std::uint32_t rows,
                   std::uint32_t heads, std::uint32_t kv_heads,
                   std::uint32_t first_position, float eps, float qk_scale,
                   hipStream_t stream);

/// Attention over a window of binary16 keys (kSlidingSegments).
bool AttendWindow(const void* q, const float* gate, const void* k_cache,
                  const void* v_cache, std::uint32_t tiles, float* out,
                  float* partials, std::uint32_t rows, std::uint32_t kv_heads,
                  std::uint32_t first_position, std::uint32_t window,
                  hipStream_t stream);
/// Attention over all packed keys so far (kGlobalSegments).
bool AttendAll(const void* q, const float* gate, const std::uint32_t* k_cache,
               const std::uint32_t* v_cache, const std::uint32_t* k_meta,
               const std::uint32_t* v_meta, std::uint32_t tiles, float* out,
               float* partials, std::uint32_t rows, std::uint32_t kv_heads,
               std::uint32_t first_position, hipStream_t stream);

// The drafter. Its rows are blocks of 16; a convolution's base is bfloat16
// [2][2][cols] and its `dynamic` input [rows][2][2][cols / 16].

/// AddRows: y += x.
bool AddRows(float* y, const float* x, std::uint32_t rows, std::uint32_t cols,
             hipStream_t stream);
/// ResidualNorm without an addend: out = rms(x) * gain.
bool NormRows(float* x, const float* gain, float eps, float* out,
              std::uint32_t rows, std::uint32_t cols, hipStream_t stream);
/// MultiplyBrain: y = x M^T for a bfloat16 M of m rows, grouped by 64 columns.
bool MultiplyBrain(const void* matrix, std::uint32_t m, const float* x,
                   float* y, std::uint32_t rows, std::uint32_t cols,
                   hipStream_t stream);
/// ConvolveQuantize: the convolution before a sublayer, as INT8 activations.
bool ConvolveIn(const void* base, const float* dynamic, const float* x,
                std::uint32_t* codes, float* sums, float* scale,
                std::uint32_t rows, std::uint32_t cols, hipStream_t stream);
/// ConvolveResidualNorm: the one after it, added to x, then normed to out.
bool ConvolveOut(const void* base, const float* dynamic, const float* in,
                 float* x, const float* gain, float eps, float* out,
                 std::uint32_t rows, std::uint32_t cols, hipStream_t stream);
/// BlockAttention of the 16 rows at `position`; 4 query heads share a KV head.
bool AttendBlock(const void* q, const void* k_cache, const void* v_cache,
                 std::uint32_t tiles, float* out, std::uint32_t kv_heads,
                 std::uint32_t position, std::uint32_t window,
                 hipStream_t stream);
/// TopCandidates: each row's 16 best tokens, best first.
bool TopCandidates(const float* logits, std::int32_t* best, std::uint32_t rows,
                   std::uint32_t cols, hipStream_t stream);
/// ScoreCandidates for `blocks` blocks of 15 rows.
bool ScoreCandidates(const float* logits, const std::int32_t* candidates,
                     const float* condition, const void* predecessor,
                     const void* successor, const std::int32_t* anchors,
                     float* scores, std::uint32_t blocks, std::uint32_t vocab,
                     std::uint32_t rank, hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::flat

#endif  // BAREKRNL_GLIMMER_KERNELS_ADAPTERS_HPP_
