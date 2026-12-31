#!/bin/bash
# prefix.sh PREFIX CUDA DEPS: a directory that stands in for ROCm on NVIDIA.
set -euo pipefail
P=$1; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$P"/{bin,lib,include/hip,include/rocm-core}
ln -sfn "$2" "$P/cuda"; ln -sfn "$3" "$P/deps"; cp -r "$HERE" "$P/port"
cp "$HERE/hipcc" "$P/bin/hipcc"
cp "$3/HIP/include/hip/hip_version.h" "$P/include/hip/"
printf '#define ROCM_VERSION_MAJOR 10\n#define ROCM_VERSION_MINOR 1\n#define ROCM_VERSION_PATCH 0\n' > "$P/include/rocm-core/rocm_version.h"
python3 "$HERE/runtime.py" "$P/runtime.cu" "$P/names"
"$P/bin/hipcc" -std=c++20 -O2 -fPIC -c "$P/runtime.cu" -o "$P/runtime.o"
objcopy --redefine-syms="$P/names" "$P/runtime.o"
C=$2/lib; [ -e "$C/libcudart.so" ] || C=$2/lib64
g++ -shared -o "$P/lib/libbkhip.so" "$P/runtime.o" -L"$C" -L"$C/stubs" -lcudart -lcuda -Wl,-soname,libbkhip.so
cp -L "$C/libcudart.so.12" "$P/lib/"
ln -sf libcudart.so.12 "$P/lib/libcudart.so"
STUB=$(find "$2/" -name 'libcuda.so' | head -1); mkdir -p "$P/stubs"; cp "$STUB" "$P/stubs/"
# Kernel objects also call the CUDA runtime themselves.
echo "INPUT($P/lib/libbkhip.so $P/lib/libcudart.so $P/stubs/libcuda.so)" > "$P/lib/libamdhip64.so"
for l in hipblas hipblaslt rocblas; do echo | gcc -shared -x c - -o "$P/lib/lib$l.so" -Wl,-soname,lib$l.so; done
