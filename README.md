# barekrnl

Pure-Rust + AMDGPU HIP (`gfx1151` / Strix Halo) LLM inference engine with native OpenAI-compatible HTTP/SSE serving, speculative decoding (`MTP`, `DFlash2`, suffix lookup), plug-and-play adapters (`LoRA`, `WARMIND`, `GGUF` control vectors, hot-swap `PLE`, `halofx-loop`), and 27-layer GPU Vision + Video (`M-RoPE`).

- **[Milestones & Verified Requirements Slab](MILESTONES.md)** (`9/14` active gates verified live on Bosgame M5; benchmarks vs Crucible `v0.42.13`)
- **[Roadmap (`M7` & Remaining Stretch Targets)](ROADMAP.md)**

## Build & Verify

```bash
# Build kernels (requires ROCm / hipcc targeting gfx1151)
HIPCC=/opt/rocm/bin/hipcc ./scripts/sync-bosgame.sh build-kernels

# Build engine & run unit suite
cargo build --release --bin barekrnl
cargo test --lib
```

## Serve

```bash
BAREKRNL_HIP_LIB_DIR=/opt/rocm/lib \
  ./target/release/barekrnl serve \
  --model /path/to/qwen4-35b-exl3-505 \
  --model-id Qwen4-35B-A3B \
  --bind 127.0.0.1:8081 \
  --max-num-seqs 4 \
  --addons-dir /path/to/addons
```
