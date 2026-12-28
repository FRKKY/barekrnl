#!/bin/bash
# build.sh OUT: the NVIDIA test build, on GitHub or Colab, from this checkout.
# It replaces the kernels in the checkout with their translation.
set -euo pipefail
OUT=$1
cd "$(dirname "$0")/.."
SUDO=; [ "$(id -u)" = 0 ] || SUDO=sudo
CUDA=~/cuda DEPS=~/deps ROCM=~/rocm
mkdir -p "$CUDA" "$DEPS" "$OUT/lib"

get() {
  curl -fsSL --retry 5 -o "$DEPS/a.tar.xz" "https://developer.download.nvidia.com/compute/cuda/redist/$1"
  echo "$2  $DEPS/a.tar.xz" | sha256sum -c -
  tar -xJf "$DEPS/a.tar.xz" --strip-components=1 -C "$CUDA"
}
while read -r path sha; do get "$path" "$sha"; done < port/cuda.txt
source_at() { # directory, repository, commit
  git init -q "$DEPS/$1"
  git -C "$DEPS/$1" fetch -q --depth 1 "https://github.com/ROCm/$2.git" "$3"
  git -C "$DEPS/$1" checkout -q FETCH_HEAD
}
source_at hipother hipother a318b6d73a513139e1d68c48c398ad5edf886499
source_at HIP HIP b63ffd7dc093c3fbd1371a0ccdc07ef9b4cad629
printf '#pragma once\n#define HIP_VERSION_MAJOR 7\n#define HIP_VERSION_MINOR 16\n#define HIP_VERSION_PATCH 0\n#define HIP_VERSION 71600000\n' \
  > "$DEPS/HIP/include/hip/hip_version.h"
if ! command -v clang++-20 > /dev/null; then
  curl -fsSL -o "$DEPS/llvm.sh" https://apt.llvm.org/llvm.sh
  $SUDO bash "$DEPS/llvm.sh" 20 > "$DEPS/llvm.log" 2>&1 || { tail "$DEPS/llvm.log"; exit 1; }
fi
if ! command -v rustup > /dev/null; then
  curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
  . ~/.cargo/env
fi
rustup toolchain install stable --profile minimal

port/prefix.sh "$ROCM" "$CUDA" "$DEPS"
"$ROCM/bin/hipcc" -std=c++20 -O2 port/shim-test.cu -o "$OUT/shim-test" -L"$ROCM/lib" -lcudart -Wl,-rpath,'$ORIGIN/lib'
"$ROCM/bin/hipcc" -std=c++20 -O2 port/probe/create.cu -o "$OUT/create-probe" -L"$ROCM/lib" -lcudart -L"$ROCM/stubs" -lcuda -Wl,-rpath,'$ORIGIN/lib'
rm -rf nvidia && python3 port/translate.py nvidia && cp -r nvidia/crates . && rm -r nvidia
export ROCM_PATH=$ROCM
cargo +stable build --locked --release -p barekrnl-nemochonk -p barekrnl-serve -p barekrnl-score
cargo +stable test --locked --release -p barekrnl-nemochonk-kernels --features gpu --no-run 2>&1 | tee probes.log
cp target/release/{nemochonk,accuracy,barekrnl-serve,barekrnl-score,barekrnl-replay} "$OUT/"
cp "$(grep -oE 'target/[^)]*extents-[0-9a-f]+' probes.log | tail -1)" "$OUT/kernel-probes"
cp "$ROCM"/lib/*.so* "$OUT/lib/"
# Only the linker reads these two; the first is a script, not a library.
rm -f "$OUT/lib/libamdhip64.so" "$OUT/lib/libcudart.so"
git rev-parse HEAD > "$OUT/REVISION"
