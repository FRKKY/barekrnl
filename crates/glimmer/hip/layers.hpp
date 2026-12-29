#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_LAYERS_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_LAYERS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "crates/glimmer/hip/ggml_gemv.hpp"
#include "crates/glimmer/hip/packed_gemv.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// Every kernel here computes a row from that row alone, in a fixed order, so
/// a row does not depend on the batch it runs in.

/// Widest row EmbedTokens and AddNormQuantize take.
inline constexpr std::uint32_t kMaxNormColumns = 8192;

/// A packed INT4 matrix in device memory in the file's order (PackedMatrix).
struct DeviceTable {
  std::uint32_t rows{0};
  std::uint32_t cols{0};
  const std::uint32_t* codes{nullptr};   ///< [rows][cols / 8]
  const std::uint16_t* scale{nullptr};   ///< fp16 [rows][cols / 256]
  const std::uint16_t* offset{nullptr};  ///< fp16 [rows][cols / 256]
};
/// x[r] = rms(embedding row of tokens[r]), or the row itself. `tokens` is
/// device-accessible.
void EmbedTokens(const DeviceTable& embedding, const std::int32_t* tokens,
                 float* x, std::uint32_t rows, float eps, hipStream_t stream,
                 bool normalize = true);

/// x[r] += rms(add[r]) * add_gain (skipped when `add` is null), then
/// out[r] = QuantizeActivations(rms(x[r]) * gain).
struct AddNormArgs {
  float* x;
  const float* add;
  const float* add_gain;
  float add_eps;
  const float* gain;
  float eps;
  DeviceActivations out;
  std::uint32_t rows;
  std::uint32_t cols;
  /// When non-null, the normalized rows [rows][cols] go here as FP32 and
  /// `out` is not written.
  float* out_float{nullptr};
  /// When non-null alongside `out_float`, also writes per-32-element Q8_1
  /// activations in the same pass.
  Q8Activations out_q8{};
};
void AddNormQuantize(const AddNormArgs& args, hipStream_t stream);

/// out[i] = silu(gate[i]) * up[i] for `count` values; `out` may be `gate`.
void SwiGluFloat(const float* gate, const float* up, float* out,
                 std::size_t count, hipStream_t stream);

/// Fused SwiGLU + per-32-element Q8_1 quantization (and optional FP32 output).
void SwiGluQ8(const float* gate, const float* up, float* out_float,
              Q8Activations out_q8, std::uint32_t rows, std::uint32_t cols,
              hipStream_t stream);

/// out[r] = QuantizeActivations(silu(gate[r]) * up[r]).
void SwiGluQuantize(const float* gate, const float* up,
                    const DeviceActivations& out, std::uint32_t rows,
                    std::uint32_t cols, hipStream_t stream);

/// logits = cap * tanh(logits * multiplier / cap).
void CapLogits(float* logits, std::size_t count, float multiplier, float cap,
               hipStream_t stream);

/// best[r] = the index of the largest value of logits[r], the lowest one among
/// equals.
void ArgmaxRows(const float* logits, std::int32_t* best, std::uint32_t rows,
                std::uint32_t cols, hipStream_t stream);

// Attention. Heads have 128 components, and 16 query heads share a KV head,
// so one token's queries of one KV head are a 16 x 16 matrix-core operand.
inline constexpr std::uint32_t kHeadDim = 128;
inline constexpr std::uint32_t kShare = 16;
/// Keys are stored in tiles of 16 positions. Unpacked (binary16), with
/// tile = (position / 16) % ring_tiles:
///   k[tile][kv_head][position % 16][dim], v[tile][kv_head][dim][position % 16]
/// Packed (global layers, 4-bit groups of 32):
///   k, v (as uint32_t): [tile][kv_head][slot][group][4] (8 nibbles per word)
///   k_meta, v_meta:     [tile][kv_head][slot][group] (low16=scale, high16=off)
inline constexpr std::uint32_t kKeyTile = 16;
inline constexpr std::uint32_t kKvGroup = 32;
inline constexpr std::uint32_t kKvGroups = kHeadDim / kKvGroup;

/// One session's keys and values of one layer. Every slot must hold finite
/// values, written or not.
struct KvView {
  std::uint16_t* k{nullptr};
  std::uint16_t* v{nullptr};
  std::uint32_t ring_tiles{0};
  std::uint32_t* k_meta{nullptr};
  std::uint32_t* v_meta{nullptr};
  bool packed{false};
};

/// Normalizes, scales and rotates the projected rows at consecutive
/// positions. Queries (none with `heads` zero) go to `q_out` [rows][heads][128]
/// as binary16, carrying the attention scale in log2 units; keys and values go
/// to the cache.
struct PrepareArgs {
  const float* q;
  const float* k;
  const float* v;
  std::uint16_t* q_out;
  KvView cache;
  std::uint32_t rows;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t first_position;
  float eps;
  float qk_scale;
  const float* q_gain;  ///< [128] after the norm, or null
  const float* k_gain;
  /// [64] turns per position of each rotary pair; null leaves keys and
  /// queries unrotated.
  const double* turns;
  bool int4_kv;  ///< Trained INT4 rounding of keys and values.
  /// Rotary pairs are components (2i, 2i + 1) of a head, not (i, i + 64).
  bool interleaved_rope{false};
};
void PrepareAttention(const PrepareArgs& args, hipStream_t stream);

/// How keys are split into partials: `near` positions each before position
/// `near_keys`, a multiple of it, and `far` each from there on. `near` and
/// `far` are multiples of 16. A key's partial depends on its position alone,
/// so it is the same for every row and batch that reads it.
struct KeySegments {
  std::uint32_t near;
  std::uint32_t far;
  std::uint32_t near_keys;

  [[nodiscard]] constexpr std::uint32_t Of(std::uint32_t position) const {
    return position < near_keys
               ? position / near
               : near_keys / near + (position - near_keys) / far;
  }
  [[nodiscard]] constexpr std::uint32_t Start(std::uint32_t segment) const {
    const std::uint32_t split = near_keys / near;
    return segment <= split ? segment * near
                            : near_keys + (segment - split) * far;
  }
};
/// Short segments give a short context enough waves. Past 8,192 keys there are
/// enough, and merging more partials costs more than it gains (E14).
inline constexpr KeySegments kGlobalSegments{256, 1024, 8192};
/// A window stays short at any position.
inline constexpr KeySegments kSlidingSegments{256, 256, 0};

/// out[r] [heads * 128] = attention of query row r over the positions
/// (p - window, p] of the cache (all up to p with window 0), times
/// sigmoid(gate[r]).
struct AttentionArgs {
  const std::uint16_t* q;
  const float* gate;
  KvView cache;
  float* out;
  float* partials;  ///< AttentionPartialFloats, for up to kMaxGemvRows rows
  std::uint32_t rows;
  std::uint32_t kv_heads;
  std::uint32_t first_position;
  std::uint32_t window;
  /// Must not change between calls whose rows should agree.
  KeySegments segments;
  /// When non-null (for up to kMaxGemvRows rows and 2 KV heads), MergeKernel
  /// fuses QuantizeActivationRows directly into `out_act` instead of writing
  /// FP32 `out`.
  DeviceActivations out_act{};
};
/// Up to kMaxGemvRows rows split their keys into partials, and a row's result
/// does not depend on the batch. Longer batches take one pass per row.
void Attention(const AttentionArgs& args, hipStream_t stream);
/// Enough for rows that read at most `max_keys` keys, at positions below it or,
/// with a window, anywhere.
[[nodiscard]] std::size_t AttentionPartialFloats(std::uint32_t kv_heads,
                                                 std::uint32_t max_keys,
                                                 const KeySegments& segments);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_LAYERS_HPP_
