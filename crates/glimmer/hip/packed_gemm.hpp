#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMM_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMM_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <initializer_list>
#include <span>

#include "crates/glimmer/hip/packed_gemv.hpp"

namespace gufo::models::muse_glimmer::rocm {

/// y = x W^T for prefill batches and matrices of equal width. A row
/// gets the same bits as from LaunchPackedGemv. `sweep` is the number of
/// 128-token tiles a block of weight rows serves before the next block; it does
/// not change the result. Returns false without launching for unsupported
/// shapes.
[[nodiscard]] bool LaunchPackedGemm(std::span<const Projection> projections,
                                    const DeviceActivations& x,
                                    std::uint32_t rows, hipStream_t stream,
                                    std::uint32_t sweep = 2);

/// y = x W^T for matrices of equal width, with the kernel for the number of
/// rows. Throws for unsupported shapes.
void Project(std::initializer_list<Projection> projections,
             const DeviceActivations& x, std::uint32_t rows,
             hipStream_t stream);

}  // namespace gufo::models::muse_glimmer::rocm

#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_PACKED_GEMM_HPP_
