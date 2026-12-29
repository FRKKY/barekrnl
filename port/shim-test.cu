// The stand-ins of bk_shim.hpp against what the AMD instructions do.
#include <cstdio>
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v16s = short __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
__global__ void Test(int* bad) {
  const int l = threadIdx.x & 31;
  v16h a, b; v8f c = {};
  for (int k = 0; k < 16; ++k) { a[k] = l + k; b[k] = 3 * l - 2 * k; }  // the halves differ
  c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
  for (int e = 0; e < 8; ++e) {
    const int half = l & 16, i = 2 * e + (l >> 4) + half, j = l; float s = 0;
    for (int k = 0; k < 16; ++k) s += float((i + k) * (3 * j - 2 * k));
    if (c[e] != s) atomicAdd(bad, 1);
  }
  // The same numbers as BF16, which holds them exactly.
  v16s p, r; v8f d = {};
  for (int k = 0; k < 16; ++k) {
    p[k] = static_cast<short>(__builtin_bit_cast(unsigned, float(l + k)) >> 16);
    r[k] = static_cast<short>(__builtin_bit_cast(unsigned, float(3 * l - 2 * k)) >> 16);
  }
  d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p, r, d);
  for (int e = 0; e < 8; ++e)
    if (d[e] != c[e]) atomicAdd(bad, 1);
  // Bytes: A to 255 unsigned, B negative too.
  using v4i = int __attribute__((ext_vector_type(4)));
  using v8i = int __attribute__((ext_vector_type(8)));
  v4i u = {}, w = {}; v8i t = {5, 5, 5, 5, 5, 5, 5, 5};
  for (int k = 0; k < 16; ++k) {
    u[k / 4] |= static_cast<int>(static_cast<unsigned>(255 - 5 * l - k) << (8 * (k % 4)));
    w[k / 4] |= static_cast<int>(static_cast<unsigned>((3 * l - 7 * k) & 0xFF) << (8 * (k % 4)));
  }
  t = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, u, true, w, t, false);
  for (int e = 0; e < 8; ++e) {
    const int i = 2 * e + (l >> 4) + (l & 16); int s = 5;
    for (int k = 0; k < 16; ++k) s += (255 - 5 * i - k) * (3 * l - 7 * k);
    if (t[e] != s) atomicAdd(bad, 1);
  }
  if (__builtin_amdgcn_perm(0x77665544u, 0x33221100u, 0x0C070401u) != 0x00774411u) atomicAdd(bad + 1, 1);
  if (__builtin_amdgcn_permlanex16(0, l, 0x76543210, 0xfedcba98, false, false) != (l ^ 16)) atomicAdd(bad + 2, 1);
  if (__builtin_amdgcn_alignbyte(0x77665544u, 0x33221100u, 1u) != 0x44332211u) atomicAdd(bad + 1, 1);
  if (bk_xor(static_cast<float>(l), 2) != static_cast<float>(l ^ 2)) atomicAdd(bad + 3, 1);
  if (__builtin_amdgcn_readfirstlane(l + 7) != 7 || __builtin_amdgcn_readlane(l, 9) != 9 ||
      __builtin_amdgcn_ballot_w32(l % 3 == 0) != 0x49249249u) atomicAdd(bad + 4, 1);
  // Each block has its own large buffer.
  auto& big = bk_big<int[4096]>();
  big[threadIdx.x] = static_cast<int>(blockIdx.x * 1000 + threadIdx.x);
  __syncthreads();
  if (big[threadIdx.x ^ 1] != static_cast<int>(blockIdx.x * 1000 + (threadIdx.x ^ 1))) atomicAdd(bad + 5, 1);
  if (__builtin_amdgcn_update_dpp(0, l, 0x164, 15, 15, false) != (l ^ 4)) atomicAdd(bad + 3, 1);
}
int main() {
  int *bad = nullptr, out[6] = {};
  if (hipMalloc(&bad, sizeof(out)) != hipSuccess || hipMemset(bad, 0, sizeof(out)) != hipSuccess) return 2;
  Test<<<512, 64>>>(bad);
  if (hipMemcpy(out, bad, sizeof(out), hipMemcpyDeviceToHost) != hipSuccess) return 2;
  printf("matrix %d bytes %d permlane %d lanes %d wave %d buffers %d\n", out[0], out[1], out[2], out[3], out[4], out[5]);
  for (int n : out)
    if (n) return 1;
}
