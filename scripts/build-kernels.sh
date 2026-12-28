#!/usr/bin/env bash
# Compile every HIP kernel for gfx1151 and fail on register spills.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
HIPCC="${HIPCC:-$ROCM_ROOT/bin/hipcc}"
LLVM_OBJDUMP="${LLVM_OBJDUMP:-$ROCM_ROOT/llvm/bin/llvm-objdump}"

mkdir -p build/hsaco
for src in kernels/hip/*.hip; do
  out="build/hsaco/$(basename "$src" .hip).hsaco"
  "$HIPCC" -O3 --genco --offload-arch=gfx1151 -I kernels/hip "$src" -o "$out"
  echo "compiled $out"
done
python3 scripts/check-hsaco-spill.py build/hsaco/ --llvm-objdump "$LLVM_OBJDUMP"
