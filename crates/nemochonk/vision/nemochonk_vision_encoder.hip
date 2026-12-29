// Kernels of NemoChonk Nano's Pixtral vision encoder.
//
// rusty-gufo: Gufo v0.44.0's file up to its host part, the kernels verbatim.
// The host driver (VisionEncoder::Impl), its helpers and the includes only it
// needed are Rust (crates/nemochonk/src/vision);
// kernels/adapters_vision.hip includes this file once and launches the
// kernels with the driver's grids.
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "crates/nemochonk/vision/nemochonk_vision_image.hpp"

namespace gufo::models::nemochonk::vision {
namespace {

using Bf16 = hip_bfloat16;

constexpr unsigned kHidden = 2048;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = kHidden / kHeads;  // 128
constexpr unsigned kFfn = 6144;
constexpr unsigned kPatchDim = 3 * kPatchSize * kPatchSize;  // 588
constexpr unsigned kMergeDim = kHidden * kSpatialMerge * kSpatialMerge;
/// Rotary pairs of a head: the first half follow the patch row, the second
/// its column.
constexpr unsigned kPairs = kHeadDim / 2;
constexpr float kEps = 1e-5F;
constexpr unsigned kThreads = 256;

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}
__device__ __forceinline__ float F(Bf16 x) {
  return static_cast<float>(x);
}

/// Sum over the block (kThreads threads).
__device__ float BlockSum(float v, float* scratch) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_xor(v, o, 32);
  const unsigned wave = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  if (lane == 0)
    scratch[wave] = v;
  __syncthreads();
  float s = 0.0F;
  for (unsigned w = 0; w < kThreads / 32; ++w)
    s += scratch[w];
  __syncthreads();
  return s;
}

/// pack_image_patches: patch (r, c) of the image holds its 14x14 pixels in
/// the conv weight's (channel, row, column) order, as BF16 (`.to(dtype)`).
__global__ void Patchify(const float* chw, Bf16* patches, unsigned width,
                         unsigned height, unsigned grid_w, unsigned count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * kPatchDim)
    return;
  const unsigned patch = static_cast<unsigned>(i / kPatchDim);
  const unsigned e = static_cast<unsigned>(i % kPatchDim);
  const unsigned ch = e / (kPatchSize * kPatchSize);
  const unsigned py = e / kPatchSize % kPatchSize;
  const unsigned px = e % kPatchSize;
  const unsigned y = patch / grid_w * kPatchSize + py;
  const unsigned x = patch % grid_w * kPatchSize + px;
  patches[i] = Bf16(chw[(std::size_t{ch} * height + y) * width + x]);
}

/// vLLM's RMSNorm (rms_norm kernel): x * rsqrt(mean(x^2) + eps) in FP32,
/// rounded to BF16, times the BF16 weight (rounded).
__global__ void RmsNorm(const Bf16* x, const float* w, Bf16* out,
                        unsigned width) {
  __shared__ float scratch[kThreads / 32];
  const Bf16* row = x + std::size_t{blockIdx.x} * width;
  float s = 0.0F;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float v = F(row[j]);
    s += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(s, scratch) / static_cast<float>(width) + kEps);
  Bf16* o = out + std::size_t{blockIdx.x} * width;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    o[j] = Bf16(Round(F(row[j]) * scale) * w[j]);
}

/// The fused wqkv output [count][3 * 2048] split into head-major q, k
/// [head][padded][128] and transposed v [head][128][padded], q and k rotated
/// (apply_rotary_emb_vit: complex pairs (2j, 2j + 1) times freqs_cis of the
/// patch's (row, column), in FP32, rounded to BF16).
__global__ void QkvRope(const Bf16* qkv, const float2* rope_rows,
                        const float2* rope_cols, Bf16* q, Bf16* k, Bf16* vt,
                        unsigned count, unsigned padded, unsigned grid_w) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * (kHidden / 2))
    return;
  const unsigned token = static_cast<unsigned>(i / (kHidden / 2));
  const unsigned pair_all = static_cast<unsigned>(i % (kHidden / 2));
  const unsigned head = pair_all / kPairs;
  const unsigned pair = pair_all % kPairs;
  const unsigned r = token / grid_w;
  const unsigned c = token % grid_w;
  // freqs_cis[r, c]: the row frequencies first, then the column ones.
  const float2 cs = pair < kPairs / 2
                        ? rope_rows[r * (kPairs / 2) + pair]
                        : rope_cols[c * (kPairs / 2) + (pair - kPairs / 2)];
  const Bf16* row = qkv + std::size_t{token} * 3 * kHidden;
  const unsigned d = head * kHeadDim + 2 * pair;
  const float q0 = F(row[d]), q1 = F(row[d + 1]);
  const float k0 = F(row[kHidden + d]), k1 = F(row[kHidden + d + 1]);
  const std::size_t t =
      (std::size_t{head} * padded + token) * kHeadDim + 2 * pair;
  q[t] = Bf16(q0 * cs.x - q1 * cs.y);
  q[t + 1] = Bf16(q0 * cs.y + q1 * cs.x);
  k[t] = Bf16(k0 * cs.x - k1 * cs.y);
  k[t + 1] = Bf16(k0 * cs.y + k1 * cs.x);
  const std::size_t v0 = (std::size_t{head} * kHeadDim + 2 * pair) * padded;
  vt[v0 + token] = row[2 * kHidden + d];
  vt[v0 + padded + token] = row[2 * kHidden + d + 1];
}

using Bf16x16 = __attribute__((__vector_size__(16 * sizeof(short)))) short;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;
constexpr unsigned kDimSteps = kHeadDim / 16;
constexpr unsigned kAttnWaves = 8;
constexpr unsigned kAttnQueries = 16 * kAttnWaves;
constexpr unsigned kKeyTile = 32;

__device__ __forceinline__ Bf16x16 LoadBf16x16(const Bf16* p) {
  union {
    Bf16x16 h;
    uint4 u[2];
  } v;
  v.u[0] = *reinterpret_cast<const uint4*>(p);
  v.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return v.h;
}

__device__ __forceinline__ unsigned Bf16Bits(float x) {
  const unsigned bits = __float_as_uint(x);
  const unsigned rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
  return x != x ? (bits >> 16) | 0x40U : rounded;
}

/// Bidirectional attention over one image's patches with an online softmax
/// (as the encoder's flash attention): each wave owns 16 queries of one head
/// and walks 32-key tiles staged in LDS by the block (64-key tiles spill).
/// The 1/sqrt(128) scale folds into the exp2 argument's FMA. BF16 scores on the
/// matrix cores, FP32 softmax, BF16 probabilities times V in FP32, BF16 out.
/// The wave computes S^T = K Q^T and O^T = V^T P^T (wave32
/// v_wmma_f32_16x16x16_bf16: A holds row L%16 and 16 contiguous k, B column
/// L%16 and 16 contiguous k, accumulator element i is row 2i + L/16, column
/// L%16), so lane L keeps query L%16's softmax state; the half-waves swap
/// their probabilities for the B operand. Keys past `count` are masked; the
/// padded rows of k and columns of vt must be finite.
__global__ void __launch_bounds__(32 * kAttnWaves)
    Attention(const Bf16* q, const Bf16* k, const Bf16* vt, Bf16* out,
              unsigned count, unsigned padded) {
  constexpr float kLog2e = 1.4426950408889634F;
  const float c = kLog2e / sqrtf(static_cast<float>(kHeadDim));
  constexpr unsigned kBlocks = kKeyTile / 16;
  constexpr unsigned kKPitch = kHeadDim + 8;
  constexpr unsigned kVPitch = kKeyTile + 8;
  __shared__ __align__(16) Bf16 k_lds[kKeyTile][kKPitch];
  __shared__ __align__(16) Bf16 v_lds[kHeadDim][kVPitch];
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const unsigned head = blockIdx.y;
  const unsigned q0 = (blockIdx.x * kAttnWaves + wave) * 16;
  const unsigned row = lane % 16;
  const unsigned half = lane / 16;
  const Bf16* qh = q + std::size_t{head} * padded * kHeadDim;
  const Bf16* kh = k + std::size_t{head} * padded * kHeadDim;
  const Bf16* vh = vt + std::size_t{head} * kHeadDim * padded;
  Bf16x16 query[kDimSteps];
#pragma unroll
  for (unsigned s = 0; s < kDimSteps; ++s)
    query[s] = LoadBf16x16(qh + std::size_t{q0 + row} * kHeadDim + s * 16);
  Float8 acc[kDimSteps] = {};
  float m = -INFINITY, l = 0.0F;
  for (unsigned key0 = 0; key0 < count; key0 += kKeyTile) {
    __syncthreads();
    for (unsigned i = threadIdx.x; i < kKeyTile * kHeadDim / 8;
         i += 32 * kAttnWaves) {
      const unsigned kr = i / (kHeadDim / 8);
      const unsigned kc = i % (kHeadDim / 8) * 8;
      *reinterpret_cast<uint4*>(&k_lds[kr][kc]) =
          *reinterpret_cast<const uint4*>(kh +
                                          std::size_t{key0 + kr} * kHeadDim +
                                          kc);
      const unsigned vr = i / (kKeyTile / 8);
      const unsigned vc = i % (kKeyTile / 8) * 8;
      *reinterpret_cast<uint4*>(&v_lds[vr][vc]) =
          *reinterpret_cast<const uint4*>(vh + std::size_t{vr} * padded +
                                          key0 + vc);
    }
    __syncthreads();
    Float8 score[kBlocks] = {};
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned s = 0; s < kDimSteps; ++s)
        score[b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadBf16x16(&k_lds[b * 16 + row][s * 16]), query[s], score[b]);
    }
    float maximum = -INFINITY;
    const bool tail = key0 + kKeyTile > count;
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        if (tail && key0 + b * 16 + 2 * i + half >= count)
          score[b][i] = -INFINITY;
        maximum = fmaxf(maximum, score[b][i]);
      }
    }
    // Unscaled: the scale is positive, so the maximum is the same key's.
    maximum = fmaxf(maximum, __shfl_xor(maximum, 16, 32));
    const float next = fmaxf(m, maximum);
    const float alpha = exp2f((m - next) * c);
    const float shift = next * c;
    float sum = 0.0F;
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
      unsigned mine[4];
#pragma unroll
      for (unsigned t = 0; t < 4; ++t) {
        const float p0 = exp2f(fmaf(score[b][2 * t], c, -shift));
        const float p1 = exp2f(fmaf(score[b][2 * t + 1], c, -shift));
        sum += p0;
        sum += p1;
        mine[t] = Bf16Bits(p0) | Bf16Bits(p1) << 16;
      }
      union {
        Bf16x16 h;
        unsigned u[8];
      } probs;
#pragma unroll
      for (unsigned t = 0; t < 4; ++t) {
        const unsigned other = __builtin_amdgcn_permlanex16(
            mine[t], mine[t], 0x76543210, 0xfedcba98, false, false);
        const unsigned even = half == 0 ? mine[t] : other;
        const unsigned odd = half == 0 ? other : mine[t];
        probs.u[2 * t] = __builtin_amdgcn_perm(odd, even, 0x05040100);
        probs.u[2 * t + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302);
      }
#pragma unroll
      for (unsigned d = 0; d < kDimSteps; ++d) {
        if (b == 0) {
#pragma unroll
          for (unsigned i = 0; i < 8; ++i)
            acc[d][i] *= alpha;
        }
        acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            LoadBf16x16(&v_lds[d * 16 + row][b * 16]), probs.h, acc[d]);
      }
    }
    sum += __shfl_xor(sum, 16, 32);
    l = l * alpha + sum;
    m = next;
  }
  const unsigned token = q0 + row;
  if (token >= count)
    return;
  const float inv = 1.0F / l;
  Bf16* const o = out + std::size_t{token} * kHidden + head * kHeadDim;
#pragma unroll
  for (unsigned c = 0; c < kDimSteps; ++c) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
      o[c * 16 + 2 * i + half] = Bf16(acc[c][i] * inv);
  }
}

/// The block's residual h = x + r (BF16), then RmsNorm of h into `out`, as
/// the two separate kernels compute them. `out` may be `r`: each thread
/// reads its elements of r before it writes them.
__global__ void AddRmsNorm(Bf16* x, const Bf16* r, const float* w, Bf16* out,
                           unsigned width) {
  __shared__ float scratch[kThreads / 32];
  Bf16* row = x + std::size_t{blockIdx.x} * width;
  const Bf16* res = r + std::size_t{blockIdx.x} * width;
  float s = 0.0F;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const Bf16 h = Bf16(F(row[j]) + F(res[j]));
    row[j] = h;
    const float v = F(h);
    s += v * v;
  }
  const float scale =
      rsqrtf(BlockSum(s, scratch) / static_cast<float>(width) + kEps);
  Bf16* o = out + std::size_t{blockIdx.x} * width;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    o[j] = Bf16(Round(F(row[j]) * scale) * w[j]);
}

/// SiluAndMul of the fused gate/up output [count][2 * 6144]: silu(g) * u in
/// FP32, rounded once.
__global__ void SiluMul(const Bf16* gu, Bf16* out, unsigned count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{count} * kFfn)
    return;
  const std::size_t t = i / kFfn;
  const std::size_t j = i % kFfn;
  const float g = F(gu[t * 2 * kFfn + j]);
  const float u = F(gu[t * 2 * kFfn + kFfn + j]);
  out[i] = Bf16(g / (1.0F + expf(-g)) * u);
}

/// _merge_patches_by_index: merged token (bi, bj) holds channel d of patch
/// (2 bi + i, 2 bj + j) at column 4 d + 2 i + j (F.unfold's order).
__global__ void Merge(const Bf16* x, Bf16* out, unsigned grid_w,
                      unsigned merged_w, unsigned merged) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= std::size_t{merged} * kMergeDim)
    return;
  const unsigned token = static_cast<unsigned>(i / kMergeDim);
  const unsigned col = static_cast<unsigned>(i % kMergeDim);
  const unsigned d = col / 4;
  const unsigned tap = col % 4;
  const unsigned y = token / merged_w * 2 + tap / 2;
  const unsigned x0 = token % merged_w * 2 + tap % 2;
  out[i] = x[(std::size_t{y} * grid_w + x0) * kHidden + d];
}

/// nn.GELU(approximate="tanh") of a BF16 tensor (computed in FP32).
__global__ void GeluTanh(Bf16* x, std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float v = F(x[i]);
  const float inner = 0.7978845608028654F * (v + 0.044715F * v * v * v);
  x[i] = Bf16(0.5F * v * (1.0F + tanhf(inner)));
}

__global__ void Widen(const Bf16* x, float* out, std::size_t n) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = F(x[i]);
}

}  // namespace
}  // namespace gufo::models::nemochonk::vision
