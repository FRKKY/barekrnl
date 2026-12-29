#ifndef GUFO_MODELS_MUSE_GLIMMER_HIP_BLOCK_ROUND_HPP_
#define GUFO_MODELS_MUSE_GLIMMER_HIP_BLOCK_ROUND_HPP_

// The fine rounding rule: every 32 activations have their own scale, amax / 127
// in FP32. Also compiled for the host by the test in src/engine.rs.
#include <math.h>

#if defined(__HIP__) || defined(__CUDACC__)  // the NVIDIA test build is CUDA
#define GUFO_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define GUFO_HOST_DEVICE inline
#endif

namespace gufo::models::muse_glimmer::rocm {

GUFO_HOST_DEVICE float BlockStep(float top) {
  return fmaxf(top / 127.0F, 0x1p-24F);
}
GUFO_HOST_DEVICE int ActivationCode(float value, float step) {
  return static_cast<int>(fminf(fmaxf(rintf(value / step), -127.0F), 127.0F));
}

}  // namespace gufo::models::muse_glimmer::rocm

#undef GUFO_HOST_DEVICE
#endif  // GUFO_MODELS_MUSE_GLIMMER_HIP_BLOCK_ROUND_HPP_
