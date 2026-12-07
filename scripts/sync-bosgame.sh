#!/usr/bin/env bash
set -euo pipefail

BOSGAME_HOST="${BOSGAME_HOST:-frkky@100.98.166.12}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/bosgame_m5}"
REMOTE_DIR="${REMOTE_DIR:-~/barekrnl}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HIPCC="${HIPCC:-/var/lib/kisport/crucible/toolchain/therock-10.1.0/bin/hipcc}"
LLVM_OBJDUMP="${LLVM_OBJDUMP:-/var/lib/kisport/crucible/toolchain/therock-10.1.0/llvm/bin/llvm-objdump}"
ROCM_LIB="${ROCM_LIB:-/var/lib/kisport/crucible/toolchain/therock-10.1.0/lib}"

SSH_OPTS=(-i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=5)

sync_up() {
  rsync -az --delete \
    --exclude 'target/' \
    --exclude 'build/' \
    --exclude '.git/' \
    -e "ssh -i $SSH_KEY -o BatchMode=yes" \
    "$ROOT_DIR/" "$BOSGAME_HOST:$REMOTE_DIR/"
}

check_gtt_headroom() {
  local req_mib="${1:-4096}"
  ssh "${SSH_OPTS[@]}" "$BOSGAME_HOST" "python3 -c '
used = int(open(\"/sys/class/drm/card0/device/mem_info_gtt_used\").read())
total = int(open(\"/sys/class/drm/card0/device/mem_info_gtt_total\").read())
free_mib = (total - used) // (1024 * 1024)
print(f\"Bosgame GTT: used={used//(1024**2)} MiB / total={total//(1024**2)} MiB (free={free_mib} MiB)\")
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
    ssh "${SSH_OPTS[@]}" "$BOSGAME_HOST" "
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
    ssh "${SSH_OPTS[@]}" "$BOSGAME_HOST" "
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
    ssh "${SSH_OPTS[@]}" "$BOSGAME_HOST" "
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
    ssh "${SSH_OPTS[@]}" "$BOSGAME_HOST" "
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
