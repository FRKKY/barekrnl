#ifndef BAREKRNL_GLIMMER_KERNELS_ADAPTERS_HPP_
#define BAREKRNL_GLIMMER_KERNELS_ADAPTERS_HPP_

// The kernels of crates/glimmer/hip with flat arguments, for launch.toml.
// Every function returns false, with nothing launched, for a shape the
// kernels do not take.
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::models::muse_glimmer::flat {

/// QuantizeActivationRows.
bool Quantize(const float* x, std::uint32_t* codes, float* sums, float* scale,
              std::uint32_t rows, std::uint32_t cols, hipStream_t stream);
/// Project: `count` matrices of m[i] rows by the same activation rows.
bool Project(const std::uint32_t* const* codes, const void* const* scale,
             const void* const* offset, const std::uint32_t* m,
             float* const* y, std::uint32_t count, const std::uint32_t* x_codes,
             const float* x_sums, const float* x_scale, std::uint32_t rows,
             std::uint32_t cols, hipStream_t stream);
/// EmbedTokens; `table` is the number of rows of the table.
bool Embed(const std::uint32_t* codes, const void* scale, const void* offset,
           const std::int32_t* tokens, float* x, std::uint32_t rows,
           std::uint32_t cols, float eps, bool normalize, hipStream_t stream);
/// AddNormQuantize to INT8 activations; `add` and `add_gain` come together.
bool AddNorm(float* x, const float* add, const float* add_gain, float add_eps,
             const float* gain, float eps, std::uint32_t* codes, float* sums,
             float* scale, std::uint32_t rows, std::uint32_t cols,
             hipStream_t stream);
/// SwiGluQuantize.
bool SwiGlu(const float* gate, const float* up, std::uint32_t* codes,
            float* sums, float* scale, std::uint32_t rows, std::uint32_t cols,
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

}  // namespace gufo::models::muse_glimmer::flat

#endif  // BAREKRNL_GLIMMER_KERNELS_ADAPTERS_HPP_
