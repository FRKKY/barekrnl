// C ABI over the snapshot copy kernel of Gufo v0.34.0
// (src/core/hip/snapshot_copy.hip; the kernel is copied verbatim, the host
// side is in src/runtime/hip/src/cache_backing.rs).
//
// The kernel copies between device memory and registered host pages through
// their device alias, faster than hipMemcpyAsync's copy engine on gfx1151.
// Callers (TransferStream) pass only 16-byte aligned ends of at least 4096
// bytes that lie inside one registration and one device allocation; the
// kernel touches exactly [0, bytes) of both.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace {
__global__ void CopyAlignedSnapshot(unsigned char* destination,
                                    const unsigned char* source,
                                    std::size_t bytes) {
  const auto thread = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const auto stride = std::size_t{gridDim.x} * blockDim.x;
  for (auto i = thread; i < bytes / sizeof(uint4); i += stride)
    reinterpret_cast<uint4*>(destination)[i] =
        reinterpret_cast<const uint4*>(source)[i];
  for (auto i = bytes / sizeof(uint4) * sizeof(uint4) + thread; i < bytes;
       i += stride)
    destination[i] = source[i];
}
}  // namespace

extern "C" {

// Launches the copy on `stream` with Gufo's geometry: up to 160 blocks of
// 256 threads, one block per 4 KiB.
hipError_t gufo_hip_copy_aligned_snapshot(void* destination, const void* source,
                                          std::size_t bytes,
                                          hipStream_t stream) {
  const auto blocks =
      static_cast<unsigned>(std::min<std::size_t>(160, (bytes - 1) / 4096 + 1));
  hipLaunchKernelGGL(CopyAlignedSnapshot, dim3(blocks), dim3(256), 0, stream,
                     static_cast<unsigned char*>(destination),
                     static_cast<const unsigned char*>(source), bytes);
  return hipGetLastError();
}

}  // extern "C"
