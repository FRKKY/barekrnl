#pragma once
// AMD instructions the kernels use, as plain code. A wave is an NVIDIA warp:
// 32 threads in both.
#include <hip/hip_bf16.h>
#include <cstdint>
#include <stdexcept>
using hip_bfloat16 = __nv_bfloat16;
#define BK __device__ __forceinline__
BK unsigned bk_byte(unsigned a, unsigned b, unsigned s) {
  if (s >= 13) return 0xFFu;
  if (s == 12) return 0u;
  if (s >= 8) return (((s & 2 ? a : b) >> (s & 1 ? 31 : 15)) & 1u) ? 0xFFu : 0u;
  return ((s < 4 ? b : a) >> (8 * (s & 3))) & 0xFFu;
}
BK unsigned bk_perm(unsigned a, unsigned b, unsigned s) {
  unsigned r = 0;
  for (int i = 0; i < 4; ++i) r |= bk_byte(a, b, (s >> (8 * i)) & 0xFFu) << (8 * i);
  return r;
}
BK unsigned bk_alignbyte(unsigned a, unsigned b, unsigned s) {
  return static_cast<unsigned>(((static_cast<std::uint64_t>(a) << 32) | b) >> (8 * (s & 3)));
}
BK int bk_lane() { return threadIdx.x & 31; }
BK int bk_readfirstlane(int v) {
  return __shfl_sync(__activemask(), v, __ffs(__activemask()) - 1);
}
BK int bk_readlane(int v, int l) { return __shfl_sync(__activemask(), v, l); }
BK unsigned bk_ballot(bool p) { return __ballot_sync(__activemask(), p); }
BK int bk_row_xmask(int v, int ctrl) { return __shfl_xor_sync(0xFFFFFFFFu, v, ctrl & 15); }
BK int bk_permlane16(int v, unsigned lo, unsigned hi, int flip) {
  const int l = bk_lane(), i = l & 15;
  const unsigned s = i < 8 ? lo >> (4 * i) : hi >> (4 * (i - 8));
  return __shfl_sync(0xFFFFFFFFu, v, ((l & 16) ^ flip) | (s & 15));
}
#define __builtin_amdgcn_perm bk_perm
#define __builtin_amdgcn_alignbyte bk_alignbyte
#define __builtin_amdgcn_readfirstlane bk_readfirstlane
#define __builtin_amdgcn_readlane bk_readlane
#define __builtin_amdgcn_ballot_w32 bk_ballot
#define __builtin_amdgcn_update_dpp(old, v, ctrl, r, b, bc) bk_row_xmask(v, ctrl)
#define __builtin_amdgcn_permlane16(o, v, lo, hi, f, b) bk_permlane16(v, lo, hi, 0)
#define __builtin_amdgcn_permlanex16(o, v, lo, hi, f, b) bk_permlane16(v, lo, hi, 16)
#define __builtin_amdgcn_s_sleep(n) ((void)0)
#define __builtin_amdgcn_sched_barrier(n) ((void)0)
#define __builtin_amdgcn_exp2f(x) exp2f(x)
#define __builtin_amdgcn_rcpf(x) (1.0f / (x))
// D[i][j] = C[i][j] + sum_k A[i][k] B[k][j]. Lanes 0-15 compute the even rows
// i, lanes 16-31 the odd ones, each half from its own copies of A and B: A's
// row i is lane i's of the half, B's column j is lane j's, and element (i, j)
// is component i / 2 of the half's lane j.
// Two components travel in one exchange, and a lane asks only for its own rows.
struct BkRow { unsigned pair[8]; };
struct BkF16 { BK float operator()(unsigned v) const { return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<unsigned short>(v))); } };
struct BkBf16 { BK float operator()(unsigned v) const { return __builtin_bit_cast(float, v << 16); } };
template <class Float, class V16, class V8>
BK V8 bk_wmma(V16 a, V16 b, V8 c) {
  const Float to_float;
  const int l = bk_lane(), row = (l & 16) | (l >> 4);
  const BkRow x = __builtin_bit_cast(BkRow, a), y = __builtin_bit_cast(BkRow, b);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const unsigned v = __shfl_sync(0xFFFFFFFFu, x.pair[k], row + 2 * e);
      s = fmaf(to_float(v & 0xFFFFu), to_float(y.pair[k] & 0xFFFFu), s);
      s = fmaf(to_float(v >> 16), to_float(y.pair[k] >> 16), s);
    }
    c[e] += s;
  }
  return c;
}
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c) bk_wmma<BkF16>(a, b, c)
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c) bk_wmma<BkBf16>(a, b, c)
// The same product of bytes, A unsigned and B signed, the one form the kernels
// use. Four components travel in one exchange.
struct BkBytes { unsigned word[4]; };
// A function, not a macro with arguments: callers pass braced lists.
template <class V4, class V8>
BK V8 bk_wmma_iu8(bool signed_a, V4 a, bool signed_b, V4 b, V8 c, bool clamp) {
  if (signed_a || !signed_b || clamp) __trap();
  const int l = bk_lane(), row = (l & 16) | (l >> 4);
  const BkBytes x = __builtin_bit_cast(BkBytes, a), y = __builtin_bit_cast(BkBytes, b);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    int s = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const unsigned v = __shfl_sync(0xFFFFFFFFu, x.word[k], row + 2 * e);
#pragma unroll
      for (int i = 0; i < 32; i += 8)
        s += static_cast<int>((v >> i) & 0xFFu) * static_cast<signed char>((y.word[k] >> i) & 0xFFu);
    }
    c[e] += s;
  }
  return c;
}
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 bk_wmma_iu8
#define __builtin_amdgcn_wave_barrier() __syncwarp()
/// x of lane l ^ n.
BK float bk_xor(float x, int n) { return __shfl_xor_sync(0xFFFFFFFFu, x, n); }
#define __HIP_MEMORY_SCOPE_AGENT 3
template <class T>
BK T bk_atomic_load(const T* p, int order) { T v; __atomic_load(const_cast<T*>(p), &v, __ATOMIC_ACQUIRE); return v; }
#define __hip_atomic_load(p, order, scope) bk_atomic_load(p, order)
#define __hip_atomic_store(p, v, order, scope) __atomic_store_n(p, v, order)
#define __hip_atomic_fetch_add(p, v, order, scope) __atomic_fetch_add(p, v, order)
// The exchanges without a mask are gone since sm_70.
template <class T> BK T bk_shfl(T v, int l, int w = 32) { return __shfl_sync(__activemask(), v, l, w); }
template <class T> BK T bk_shfl_xor(T v, int n, int w = 32) { return __shfl_xor_sync(__activemask(), v, n, w); }
template <class T> BK T bk_shfl_up(T v, int n, int w = 32) { return __shfl_up_sync(__activemask(), v, n, w); }
template <class T> BK T bk_shfl_down(T v, int n, int w = 32) { return __shfl_down_sync(__activemask(), v, n, w); }
#define __shfl bk_shfl
#define __shfl_xor bk_shfl_xor
#define __shfl_up bk_shfl_up
#define __shfl_down bk_shfl_down
#define __ballot(p) __ballot_sync(__activemask(), p)
#define __any(p) __any_sync(__activemask(), p)
#define __all(p) __all_sync(__activemask(), p)
// Shared memory beyond NVIDIA's 48 KiB a block lives in device memory: a place
// for each warp a core can hold, the block's by its first warp.
constexpr unsigned kBkCores = 192, kBkWarps = 64, kBkBytes = 65536;
static __device__ __align__(16) unsigned char bk_places[kBkCores * kBkWarps][kBkBytes];
template <class T> BK T& bk_big() {
  static_assert(sizeof(T) <= kBkBytes);
  __shared__ unsigned place;
  if (threadIdx.x == 0)
    place = __nvvm_read_ptx_sreg_smid() * kBkWarps + __nvvm_read_ptx_sreg_warpid();
  __syncthreads();
  if (place >= kBkCores * kBkWarps) __trap();
  return *reinterpret_cast<T*>(bk_places[place]);
}
