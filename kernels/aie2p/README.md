# XDNA 2 / AIE2P Offline Kernel Templates (Apache-2.0)

Offline compilation via `Xilinx/mlir-aie` (IRON, Apache-2.0 WITH LLVM-exception):
- Target: `npu2` (Strix Halo 4x8 AIE2P tile array, 32 compute columns).
- Supported micro-kernels:
  1. `bf16_gemm_32x256.aie`: Tiled BF16 GEMM keeping weights in AIE tile scratchpad.
  2. `w4a16_gemm_32x256.aie`: Group-32 INT4 weights + BF16 activations (zero NPU-side double buffering).
- Loaded at runtime via direct `/dev/accel/accel0` `DRM_IOCTL_AMDXDNA_CREATE_BO` + `DRM_IOCTL_AMDXDNA_EXEC_CMD` with DMA-BUF zero-copy fd sharing (`crates/amd/src/xdna.rs`).
- Strictly excludes proprietary `.aiebu` binaries and AGPLv3 runtimes.
