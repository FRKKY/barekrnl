#!/usr/bin/env bash
set -euo pipefail

TARGET_HOST="${TARGET_HOST:-${BOSGAME_HOST:-user@target-host}}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-~/barekrnl}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROCM_ROOT="${ROCM_ROOT:-/opt/rocm}"
HIPCC="${HIPCC:-${ROCM_ROOT}/bin/hipcc}"
LLVM_OBJDUMP="${LLVM_OBJDUMP:-${ROCM_ROOT}/llvm/bin/llvm-objdump}"
ROCM_LIB="${ROCM_LIB:-${ROCM_ROOT}/lib}"

SSH_OPTS=(-i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=5)

sync_up() {
  rsync -az --delete \
    --exclude 'target/' \
    --exclude 'build/' \
    --exclude '.git/' \
    -e "ssh -i $SSH_KEY -o BatchMode=yes" \
    "$ROOT_DIR/" "$TARGET_HOST:$REMOTE_DIR/"
}

check_gtt_headroom() {
  local req_mib="${1:-4096}"
  ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "python3 -c '
used = int(open(\"/sys/class/drm/card0/device/mem_info_gtt_used\").read())
total = int(open(\"/sys/class/drm/card0/device/mem_info_gtt_total\").read())
free_mib = (total - used) // (1024 * 1024)
print(f\"GPU GTT: used={used//(1024**2)} MiB / total={total//(1024**2)} MiB (free={free_mib} MiB)\")
if free_mib < $req_mib:
    raise SystemExit(f\"ERROR: spare GTT {free_mib} MiB < required {$req_mib} MiB\")
'"
}

cmd="${1:-sync}"
shift || true

case "$cmd" in
  sync)
    sync_up
    ;;
  build-kernels)
    sync_up
    ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "
      set -euo pipefail
      cd $REMOTE_DIR
      mkdir -p build/hsaco
      for src in kernels/hip/*.hip; do
        [ -f \"\$src\" ] || continue
        base=\$(basename \"\$src\" .hip)
        $HIPCC -O3 --genco --offload-arch=gfx1151 -I kernels/hip \"\$src\" -o \"build/hsaco/\${base}.hsaco\"
        echo \"Compiled build/hsaco/\${base}.hsaco\"
      done
      python3 scripts/check-hsaco-spill.py build/hsaco/ --llvm-objdump $LLVM_OBJDUMP
    "
    ;;
  build)
    sync_up
    ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "
      set -euo pipefail
      export PATH=\"\$HOME/.cargo/bin:/usr/local/bin:\$PATH\"
      cd $REMOTE_DIR
      cargo build --release
      strip target/release/barekrnl
      ls -lh target/release/barekrnl
    "
    ;;
  probe-xdna)
    sync_up
    ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "
      set -euo pipefail
      export PATH=\"\$HOME/.cargo/bin:/usr/local/bin:\$PATH\"
      cd $REMOTE_DIR
      cargo run --release --bin barekrnl -- probe-xdna
    "
    ;;
  run)
    local max_gtt="${MAX_GTT_MIB:-4096}"
    check_gtt_headroom "$max_gtt"
    sync_up
    ssh "${SSH_OPTS[@]}" "$TARGET_HOST" "
      set -euo pipefail
      export PATH=\"\$HOME/.cargo/bin:/usr/local/bin:\$PATH\"
      export BAREKRNL_HIP_LIB_DIR=\"$ROCM_LIB\"
      export LD_LIBRARY_PATH=\"$ROCM_LIB:\${LD_LIBRARY_PATH:-}\"
      cd $REMOTE_DIR
      cargo run --release --bin barekrnl -- $*
    "
    ;;
  *)
    echo "Usage: $0 {sync|build-kernels|build|probe-xdna|run <args...>}" >&2
    exit 2
    ;;
esac
