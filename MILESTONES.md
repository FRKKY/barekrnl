# `barekrnl` Milestones & Requirements Slab (`9/14` Verified Live)

Target hardware: **AMD Radeon 8060S (`gfx1151`, 40 CUs, 32c Zen 5, 128 GiB UMA)**  
Target checkpoint: **`Qwen4-35B-A3B` EXL3 5.05bpw** (`context=1048576`, `DFlash2` + `halofx-loop` addons)

---

## Completed Release Milestones (`M1–M6` + `Phase 8G`)

- **M1:** Core EXL3 `gfx1151` Wave32 GEMV/GEMM kernels, zero-spill HSACO verification (`scripts/check-hsaco-spill.py`), GDN/QSA/MoE/4-HC forward pass.
- **M2 (`51f129c`):** Batched cohort MTP, stochastic/grammar Leviathan MTP, async state resets, zero-delay SSE, fast small-batch prefill.
- **M3 (`be73feb`):** Dynamic 512K->1M QSA KV scaling, hipBLASLt MTP sync, 4-head indexer LDS fix.
- **M4 (`b32f158`):** Plug-and-play addons (`WARMIND` subspace steering, GGUF control vectors, PEFT/GGUF LoRA, hot-swap PLE).
- **M5 (`4119b72`):** Native GPU `DFlash2` speculative drafter and `halofx-loop` looping adapter, zero-regression combined addon parity (`13/13` H2H rows >= Base).
- **M6 (`0e6ca1b`):** Native 27-layer GPU Vision + Video tower, 3D interleaved M-RoPE, SSRF-guarded OpenAI multimodal API.
- **Phase 8G (`plug_calib.rs`, `uma_ple_ring.rs`, `TD_MALL_256`):**
  - Double-buffered CPU/DMA `UmaPleRing` overlapped with GPU compute.
  - Lossless BF16 GDN state + role-split `gdn_verify`.
  - Dynamic `AdaptiveDrafterRouter` (`DFlash2` + `q2`-MTP + `SSD`) and plug-time micro-calibrator (`plug_calib.rs`, schema `v14`).
  - Unified `QuantBackend` (`EXL3`, `GGUF Q4_K/Q6_K/Q8_0/F16/BF16`, `SafeTensors FP8/BF16/F16`, `NVFP4/MXFP4`).
  - `CH=8192 + TD_MALL_256` prefill scheduling + vectorized `uint4` 16B `moe_hc_inject_acc_hf16_k` (47 VGPRs, 0B spill).

---

## Head-to-Head vs Crucible `v0.42.13` (`Qwen4-35B-A3B` EXL3 5.05bpw)

| Workload | `barekrnl` Best Measured | Live Crucible `v0.42.13` | Stretch Gate | Status |
| :--- | :--- | :--- | :--- | :--- |
| `SOLO_CODE_128_NOTHINK` | **88.20 e2e / 93.87** (`G13A`) | 75.46 | `> 87` | **PASS** |
| `SOLO_THINK_128` | **117.23 e2e** (`G13A`) | 42.97 | `> 95` | **PASS** |
| `CONC_4` | **156.45 agg / 39.84 mean** (`G16A`), **152.06 / 38.52** (`G18_FINAL`) | 104.67 / 26.53 | `> 148 / >= 38` | **PASS** |
| `PF4K` (~4.8K prompt) | **3281.04 tok/s** (`G11B`), **3254.41 / 39.0ms warm** (`G18_FINAL`) | 2318.83 / 170.8ms | `> 3200 / < 50ms` | **PASS** |
| `SOLO_PROSE_128_NOTHINK` | **80.80 SSE / 76.19 NS** (`G14`, `G15B`) | 38.02 (`142.4ms` ttft) | `> 82` | Beats Crucible 2.13x; **1.2 tok/s short** |
| `CONC_2` | **109.50 agg / 55.65 mean** (`G5C`) | 66.16 / 33.27 | `> 118 / >= 60` | Beats Crucible 1.65x; **miss** |
| `PF16K` (~19.2K prompt) | **3591.29 tok/s cold / 46.01ms warm** (`G18_FINAL`) | 2139.32 / 101.5ms | `> 3700 / < 85ms` | Beats Crucible 1.68x; **109 tok/s short** |

---

## Requirements Slab Audit (`9/14 [x]`, `5/14 [~]`, `R8` Dropped)

| ID | Requirement | Status | Verified Live Evidence |
| :--- | :--- | :--- | :--- |
| **R1** | No idle / underutilized hardware | `[x]` | `cpu_threads=32, gpu_cus=40, dma_copy_stream=true, decode_ring_steps=617+`, `xdna_npu` honest `-ENODEV` |
| **R2** | Minimal barebone pure-Rust engine | `[x]` | Zero Python runtime, 19 direct workspace deps, pure Rust + HIP HSACOs |
| **R3** | Parallel instead of serial | `[x]` | `UmaPleRing` overlap, 2-kernel `HC_W2`, `DenseRingGroup.max_k2`, packed `CONC_4` (`156.45` peak) |
| **R4** | Model-, decoder-, and quant-agnostic | `[x]` | `QuantBackend` (`EXL3`, `GGUF Q4_K/Q6_K/Q8_0/BF16`, `FP8`, `MXFP4`) w/ `gfx1151` GPU parity + `38/38` lib tests |
| **R5** | Drafter-agnostic (`MTP`, `DFlash2`, `lookup`) without regressions | `[~]` | `SOLO_THINK=117.23`, `SOLO_CODE=88.20`; post-`conc2` `DFlash2` `Q2_HEAD` / `plen<=32` regression isolated & reverted to `Q4_HEAD` + `plen<=64` pending consolidated clean re-verify |
| **R6** | Zero hardcoded magic numbers / plug-time calib | `[x]` | `plug_calib.rs` (`schema_version=14`), cached per `(gpu, model_sig)` (`prefill_chunk_cap=8192`, `conc2_mtp_k=2`) |
| **R7** | Plug-and-play HF addons without regressions | `[x]` | `13/13` Combined Addons H2H >= Base (`+dflash2 +halofx-loop +lpf-peft +warmind`) |
| **R8** | `Edge0-145B-NVFP4` | `[-]` | Dropped by operator |
| **R9** | Beat Crucible `v0.42.13` across every H2H row + stretch targets | `[~]` | 4/7 stretch gates cleared (`SOLO_CODE`, `SOLO_THINK`, `CONC_4`, `PF4K`); open: `SOLO_PROSE > 82`, `CONC_2 > 118 / >=60`, `PF16K > 3700` |
| **R10** | Multi-session parity vs single-session | `[~]` | `CONC_4=156.45`; `CONC_2` best `109.50/55.65`; `run_prefill_cohort_batch` (`plen<=32`) greedy mismatch reverted (`plen<=64`); batch prefill now opt-in (`BAREKRNL_BATCH_PREFILL=1`), default-off concurrent output is exact vs solo (2026-12-09), awaiting M7.1 fix |
| **R11** | Full native `Qwen4-35B-A3B` capabilities | `[x]` | `1M` native ctx, `thinking_budget`, `logprobs`/`top_logprobs`, 27L Vision OCR + 4-frame Video M-RoPE, SSRF 400 |
| **R12** | Fast loading & lossless accuracy | `[x]` | `0B` spill across all HSACOs, `0` warnings, `PF4K parity=True/True`, `PF16K parity=True` |
| **R13** | Structural gaps before tuning | `[~]` | Phases 1–4 shipped; open M7 structural gaps in [ROADMAP.md](ROADMAP.md) |
| **R14** | Minimize benchmarking & live Hermes soak | `[~]` | `HERMES_SOAK_PASS 12/12` in 11.19s + `38/38` lib tests; final clean-load M7 sign-off pending |
| **R15** | Multi-agent GPU coordination & scope discipline | `[x]` | `flock /tmp/bosgame-gpu.lock`, systemd hold protocol, clean Crucible/prod cutover |
