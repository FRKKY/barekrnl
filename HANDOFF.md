# `barekrnl` Optimization Handoff — Bosgame M5 (`gfx1151`) -> Wave 4

Status: **Waves 1–3C verified & synced.** Beat `Crucible v0.40.0` on warm radix resume (`5.05x`), **still behind isolated `Crucible v0.40.0` on `16K` cold prefill (`-391 to -495 ms`) and code spec decode (`-16.5 to -17.7 tok/s`)**. Start Wave 4 directly from this file — zero rediscovery needed.

> **Hard scope rule**: NEVER modify `/control/workspace/KISDIVPORT`, `/etc/systemd/system/`, or `/etc/default/grub`. Only edit `/control/console-home/projects/barekrnl/` and sync to `frkky@100.98.166.12:~/barekrnl/`.

---

## 1. Honest Scoreboard (Bosgame M5 `gfx1151`, `GTT_MB=17`, Cool Silicon)

- **Hardware**: AMD Radeon 8060S (`gfx1151`), 20 WGPs / 40 CUs @ 2.90 GHz, Wave32, 32 MiB MALL, `240.83 GB/s` LPDDR5X (`WMMA_F16=54.51 TFLOPS`, `WMMA_IU8=55.00 TOPS [1.0x]`, `WMMA_IU4=110.30 TOPS [2.02x]`).
- **Model**: `/var/lib/kisport/models/exl3-405` (`Qwen3.5-122B`, `hidden=2560`, `48L`, `512` experts, `top_k=10`, `moe_inter=640`, `shared_inter=640`, `vocab=248,320`, `107.271 GB`).
- **Binary state**: Local `/control/console-home/projects/barekrnl` synced to `frkky@100.98.166.12:~/barekrnl/` (not a git repo); zero-warning `6.3M` release binary; `14/14` HSACOs `scratch_insts=0`.

| Workload | Baseline | Current Best (`Wave 3C`) | Crucible `v0.40.0` Reference | Remaining Gap |
| --- | --- | --- | --- | --- |
| `16K` Cold Prefill (`--radix-warm`) | `8,081.53 ms` | **`7,644.28–7,748.64 ms` (`2,114–2,143 tok/s`)** | **`7,253.50 ms` (`2,252.29 tok/s`)** | **`-391 to -495 ms`** |
| `16K` Warm Radix Resume | `446.28 ms` | **`415.89 ms` (`39,395.43 tok/s`)** | `2,098.54 ms` (`7,743.98 wall_tps`) | **Winning (`5.05x`)** |
| Code Spec (`64 tok`, Rust quicksort) | `49.74` / `54.00 tok/s` (`k=5`) | **`64.64 tok/s`** default / **`65.82 tok/s`** `--adaptive` (`mean_acc_tok=3.32`) | **`82.36 tok/s`** (isolated) / `16.83` (shared `:8080`) | **`-16.5 to -17.7 tok/s`** (`~9.5 ms/round`) |
| Code Spec (`128 tok`, Rust quicksort) | `45.85 tok/s` (`k=5`) | **`53.95 tok/s`** default / **`54.70 tok/s`** `--adaptive` | `18.90 tok/s` (shared `:8080`) | — |
| Prose Spec (`128 tok`, OoO CPUs) | `49.22 tok/s` (`k=5`) | **`50.68 tok/s`** default (`50.19` `--adaptive`) | `22.92 tok/s` (shared `:8080`, `decoders/pass=2.84`) / `58.60 tok/s` (uncontended long) | — |
| `M=1` Decode (`64 tok`) | `38.12 tok/s` | **`37.72 tok/s`** default / **`38.76 tok/s`** `--adaptive` / `40.29` `+hc_q4` | — | `219 GB/s` BW ceiling |

---

## 2. Hard Verification Gates (Every Shipped Change Must Pass ALL)

1. **Zero scratch spill (`14/14` HSACOs)**: `llvm-objdump --disassemble --mcpu=gfx1151 build/hsaco/*.hsaco | grep -cE "scratch_load|scratch_store"` == `0`.
2. **GPU unit parity**: `cargo test -p barekrnl-amd --test amd_gpu_test -- --test-threads=1` -> **`10 passed; 0 failed`** (`--test-threads=1` avoids multi-thread ROCm/hipBLASLt contention).
3. **Batch parity**: `./target/release/barekrnl verify-qwen4 --model /var/lib/kisport/models/exl3-405 --check-batch-parity` -> **`kld=0.000000e0`**, `max_abs_err=0.0`, `next_match=true`.
4. **`len=512` prefill parity**: `--check-prefill-parity --prefill-len 512` -> **`KLD < 2e-3`** (currently `1.54e-3`), `pf_top=264 == ser_top=264`.
5. **`16K` radix parity**: `--radix-warm --prefill-len 16384` -> **`cold_top=3841 == warm_top=3841`**.
6. **Exact greedy spec output**: `"Write a fast Rust quicksort:"` (`64 tok`) -> `GEN_IDS=[25212, 6381, 11, 16168, 286, 11, 321, 48575, 13, 271, 248068, ...]`.

---

## 3. Bosgame GPU Isolation, Thermal, and Profiling Protocol

`kisport-llm-mux.service` (`RestartSec=1s`) and `kisport-hermes-operator.service` (`RestartSec=2s`) auto-respawn `kisport-crucible.service` within 2s of `stop`, colliding 99 GB + 63 GB GTT on 124 GB RAM (`OOM`). ALWAYS mask `--runtime` first and use `-x barekrnl` (NEVER `pkill -f`, which kills your own `ssh bash -c` wrapper):

```bash
cleanup() {
  rm -rf /tmp/barekrnl_* || true
  pkill -9 -x barekrnl || true
  sudo systemctl unmask --runtime kisport-crucible.service || true
  sudo systemctl start kisport-crucible.service kisport-llm-mux.service || true
  curl --retry 45 --retry-delay 2 --retry-all-errors --fail --silent http://127.0.0.1:8080/health >/dev/null
}
trap cleanup EXIT

curl --retry 45 --retry-delay 2 --retry-all-errors --fail --silent http://127.0.0.1:8080/health >/dev/null || true
sudo systemctl mask --runtime kisport-crucible.service
sudo systemctl stop kisport-llm-mux.service kisport-crucible.service || true
pkill -9 -x barekrnl || true
sleep 2

gtt_mb=$(( $(cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -n1 || echo 0) / 1048576 ))
mem_avail_kb=$(awk "/MemAvailable/ {print \$2}" /proc/meminfo)
[ "$gtt_mb" -lt 1024 ] && [ "$mem_avail_kb" -gt 94371840 ]
```

- **STAPM Thermal Cliff (`120W -> 95W`)**: Back-to-back `16K` cold runs trigger ~120W -> ~95W throttling after ~2 minutes (`7.65s -> 9.67s`). Always run `16K` cold **FIRST** while silicon is cool (`pre_uW ~ 26W`) and log `cat /sys/class/hwmon/hwmon*/power1_average`.
- **HIP Compiler & Profiler (`therock-10.1.0`)**:
  - Compile HSACO: `/var/lib/kisport/crucible/toolchain/therock-10.1.0/bin/hipcc --genco -O3 --offload-arch=gfx1151 -std=c++17 <src.hip> -o build/hsaco/<name>.hsaco`
  - Trace: `/var/lib/kisport/crucible/toolchain/therock-10.1.0/bin/rocprofv3 --kernel-trace --output-format csv -d /tmp/barekrnl_prof -- <cmd>` (use `csv` or `rocpd`; `sqlite` is invalid). Note: tracing prefill with QSA `aux_stream` event interposition can stall in `queue_interposition.cpp:470`.

---

## 4. Exact `rocprofv3` Bottleneck Profile

### Speculative Decode (`64 tok` `CONF_DEF`, `~960 ms` active GPU across 19 rounds = `50.5 ms/round`)
Measured `verify_gpu_ms(M)` curve: `M=2: 33.4 ms`, `M=3: 36.2 ms`, `M=4: 39.8 ms`, `M=5: 45.9 ms` (`+6.1 ms` cliff), `M=6: 50.1 ms`; `commit_gpu_ms`: `0.24 ms` (all accepted) / `1.65 ms` (partial).

| Kernel(s) | Measured Total | Per-Round | Bandwidth / Gap Analysis |
| --- | --- | --- | --- |
| `moe_sg_decode_m_f32` (`1,038x`) | `385.89 ms` | **`20.3 ms`** | `~207+ GB/s` across `top_k=10, inter=640` active experts — near LPDDR5X limit |
| `exl3_ring_flow_m{4,6,8}_f` (`1,999x`) | `153.25 + 68.48 + 48.24 = 269.97 ms` | **`14.2 ms`** | Dense GDN/QSA + `248K` `lm_head`; ~`10.6 ms` BW floor (**`~3.6 ms/round` overhead** from `LdsStreamRing` barriers) |
| `hc_up_mix_q8` + `hc_down_inject_q8` | `63.06 + 56.73 = 119.79 ms` | **`6.0 ms`** | `~194` tiny Q8 launches/round vs `~1.2 ms` BW floor (**`~4.8 ms/round` overhead**) |
| `gdn_step_verify_m_f32` + `gdn_step_commit_k_f32` | `28.81 + 17.37 = 46.18 ms` | **`2.4 ms`** | Crucible uses `CRUCIBLE_GDN_VERIFY=2` |
| `gemv_f16_m/m8` + `moe_route/group/prep` + `front8_m` + `qsa` | `27.17 + 24.15 + 15.12 + 12.30 = 78.74 ms` | **`4.1 ms`** | Includes `exl3_wmma_m16_f32` (`29.66 ms` whenever `M > 8`; now avoided by `max_k=7`) |
| `gemv_q2_128_lmhead_f32` (`60x`) | `11.49 ms` | **`0.6 ms`** | **`0.19 ms/call`** (down `4.7x` from `53.78 ms`) |

### `16K` Cold Prefill (`7,644–7,748 ms` clean / `8,177 ms` traced, `task-11310`)
- Routed MoE FP16 (`exl3_wmma_moe_{down,up_swiglu,gate}_192_k4_k` + `moe_prep_xh_row_tok_f16_k` `586 ms` + `hc_inject` `347 ms`): **`3,922 ms` (`~48%`)**.
- Dense IU4 `gemm_iu4_128x128x64_g128_wht128_k` (`127x`): **`1,496 ms`**.
- `fa2_wmma_qsa_gqa12_t16_f32` (`12x`): **`569 ms`**; `gdn_scan_prefill_f16io_f32` (`36x`): **`486 ms`**; `hc_up_mix_fb_d64_v3_k` (`96x`): **`348 ms`**; `moe_shared_swiglu_f16_k`: `191 ms`.

---

## 5. High-Leverage Wave 4 Targets (Where the Remaining Speedup Is)

### Decode (`65 -> 85+ tok/s`, Need `-9.5 ms/round` or Higher `mean_acc_tok`)
1. **Eliminate HC Mixer `4.8 ms/round` Overhead**: `119.8 ms` (`5x` BW floor) is from `~194` tiny Q8 launches/round. Implement Crucible's `CRUCIBLE_HC_MIX_HI` (FP16 high-half mix) + `CRUCIBLE_HC_WMMA=2` or fuse HC down+up / reduce Q8 dequant stalls across `hc_down_inject_q8_m` + `hc_up_mix_q8_packed_m`.
2. **Replace `LdsStreamRing` in `exl3_ring_flow_m*` (`-3.6 ms/round`)**: `exl3_ring_flow_m4/m6/m8` still synchronizes consumer waves via `LdsStreamRing<3,2,8>::wait_ready/release` atomics per `seq`. Port `sg_unit`-style barrier-free pipelined loads (`raw_buffer_load_b128` + `ds`/register double-buffer, matching `M=1`'s `219 GB/s`) AND remove the `M=4 -> M=5` `+6.1 ms` cliff.
3. **Eliminate `gdn_step_commit_k_f32` (`-1.5 to -2.4 ms/round`)**: Mirror Crucible's `CRUCIBLE_GDN_VERIFY=2` so verified tokens swap cleanly in-place without replaying `gdn_step_commit_k_f32` (`17.4 ms`).
4. **Lift Effective `mean_acc_tok` (`3.32 -> 4.2+`) without Losing BW**: Crucible's `crucible_turn` got **`20/56` (`36%`) zero-cost lookup rounds** (`draft_lookup_pos_accepted=[20, 19, 16, 14, 13]`) plus `CRUCIBLE_DRAFT_CHAIN=hc8,lead` + `CRUCIBLE_TWIN=1`. Upgrade `ssd_l3` suffix/n-gram lookup + MTP overlap, OR investigate **tree/branch verification** inside the same MoE expert set (`K=10` active experts overlap heavily across 2-branch siblings, increasing accepted tokens per DRAM sweep!), OR calibrated per-layer `adaptive` expert pruning (`k_min < 10`) that keeps MTP alignment intact.

### Prefill (`7,644 ms -> < 7,253 ms` and Beyond)
1. **Fix `BAREKRNL_MOE_MALL_BATCH` (`HSA_STATUS_ERROR_MEMORY_FAULT`, `-500 to -800 ms`)**: `moe_prep_xh_slice_f16_k` (`crates/bin/src/qwen4_prefill.rs:2935`, `kernels/hip/exl3_wmma_prefill.hip:9716`) currently faults at `batch=16/24`. Fixing the slice buffer offset/bounds keeps `moe_xh_g`/`u`/`moe_gate_tmp` resident in the 32 MiB MALL and kills `586 ms` `moe_prep` DRAM scatter + DRAM re-reads — enough on its own to beat Crucible's `7,253.50 ms`.
2. **`192`-Row `WMMA_IU4` MoE / Pre-Repacked `IU4` Experts (`-800 to -1,400 ms`)**: `128_td_iu4` lost (`8,134 ms`) only because `M_TILE=128` read weights `1.5x` more often than `192_k4_k`. Either build a `192`-row `WMMA_IU4` MoE kernel or asynchronously repack expert weights into IU4/group-packed tiles to unlock `110.30 TOPS` on the `3,922 ms` MoE phase.
3. **Non-GEMM Speedups**: Vectorize/fuse `fa2_wmma_qsa_gqa12_t16_f32` (`569 ms`), `gdn_scan_prefill_f16io_f32` (`486 ms`), `hc_up_mix_fb_d64_v3_k` (`348 ms`), and `moe_hc_inject` (`347 ms`).

---

## 6. Graveyard of Failed Experiments (DO NOT REPEAT)

- `BAREKRNL_ROUTER_Q8=1`: craters MTP acceptance (`mean_acc_tok 3.32 -> 1.70`, `64.79 -> 38.37 tok/s`).
- `BAREKRNL_ADAPTIVE_HC_Q4=1` in spec decode: drops `mean_acc_tok` to `1.97`, `44.54 tok/s`, and diverges `GEN_IDS` (only helps `M=1`: `40.29 tok/s`).
- `BAREKRNL_MOE_TD_IU4=1` (`128_td_iu4`): `8,133.96 ms` (`+489 ms` slower than FP16 `192_k4_k` due to `1.5x` tiles).
- `BAREKRNL_IU4_64X128=1`: `7,849.71 ms` (`+205 ms` slower due to `2x` B weight reads).
- `BAREKRNL_IU4_G128=1`: failed `len=512` parity (`KLD=1.12e-2`).
- `BAREKRNL_GDN_WMMA16=1`: failed `len=512` parity (`KLD=5.52e-3`).
- `BAREKRNL_FA2_T8=1` (`8,278 ms`), `BAREKRNL_GDN_F32QK=1` (`7,835 ms`), `BAREKRNL_HC_D256=1` (`8,728 ms`), `BAREKRNL_MOE_ATOMIC=1` (`8,632 ms`), `BAREKRNL_MOE_192_WHT=1` (`9,444 ms`): all slower.
- `shared_gate/up/down` in IU4: degraded `len=512` KLD `3x–7x`; keep FP16 on `aux_stream`.
- `atomicAdd` HC inject inside `gemm_iu4`: non-deterministic (`pf12 != 0`).
- `m_toks == 9` (`draft_k >= 8`): triggers `exl3_wmma_m16_f32` (`29.66 ms` cliff); keep default `MAX_K=7`.

---

## 7. Key Files & Symbols

- Speculative decode & MTP: [qwen4_spec.rs](file:///control/console-home/projects/barekrnl/crates/bin/src/qwen4_spec.rs) (`BatchedVerifyState`, `verify_and_commit_greedy`, `sync_mtp_batch`, `mtp_draft_chain`, `continue_speculative_from_state_inner`), [main.rs](file:///control/console-home/projects/barekrnl/crates/bin/src/main.rs).
- Decode & Verify HIP kernels: [exl3_gemv.hip](file:///control/console-home/projects/barekrnl/kernels/hip/exl3_gemv.hip) (`ring_compute_m_k`, `exl3_ring_flow_m{4,6,8}_f`, `sg_unit_k4`, `moe_sg_decode_m_f32`), [qwen4_ops.hip](file:///control/console-home/projects/barekrnl/kernels/hip/qwen4_ops.hip) (`argmax_top2_{partial,final}_f32`, `hc_down_inject_q8_m_core`, `hc_up_mix_packed_m_core`, `gemv_q2_128_lmhead_f32`, `gdn_step_verify_m_core`).
- Prefill & Registration: [qwen4_prefill.rs](file:///control/console-home/projects/barekrnl/crates/bin/src/qwen4_prefill.rs) (`aux_stream` overlap, `KEEP_KV_IDX`, `BAREKRNL_MOE_MALL_BATCH` at line 2935), [exl3_wmma_prefill.hip](file:///control/console-home/projects/barekrnl/kernels/hip/exl3_wmma_prefill.hip) (`gemm_iu4_128x128x64_impl`, `moe_prep_xh_slice_f16_k`, `exl3_wmma_moe_*_192_k4_k`), [gpu_runner.rs](file:///control/console-home/projects/barekrnl/crates/amd/src/gpu_runner.rs).
- Full campaign log & benchmarks: [barekrnl_final_report.md](file:///control/console-home/.gemini/antigravity-cli/brain/2725c84b-4cc0-4900-8d08-6859400525ac/barekrnl_final_report.md).

---

## 8. Copy-Paste Starter Prompt for New Session

```text
Read /control/console-home/projects/barekrnl/HANDOFF.md and continue Wave 4 optimization on Bosgame M5 (frkky@100.98.166.12:~/barekrnl/) to beat live Crucible v0.40.0 on both 16K cold prefill (<7,253.50 ms) and code/prose speculative decode (>82.36 tok/s) while keeping all hard gates green (0B spill across 14/14 HSACOs, 10/10 amd_gpu_test --test-threads=1, kld=0.0 batch parity, KLD<2e-3 len=512 prefill parity, exact GEN_IDS). Start directly with:
1. Decode (-8 to -10 ms/round): (a) eliminate HC mixer ~4.8 ms/round dispatch/dequant overhead, (b) replace atomic LdsStreamRing in exl3_ring_flow_m* with barrier-free pipelined reads (-3.6 ms/round), (c) eliminate gdn_step_commit_k_f32 in-place/swap + lift accepted tokens via ssd_l3 lookup / tree-branch verify.
2. Prefill (-450+ ms): debug and fix BAREKRNL_MOE_MALL_BATCH HSA_STATUS_ERROR_MEMORY_FAULT in moe_prep_xh_slice_f16_k + unlock 192-row WMMA_IU4 MoE or non-GEMM fusion.
Use the exact Bosgame mask --runtime isolation & restore protocol in HANDOFF.md, keep 16K cold runs first on cool silicon, and NEVER modify /control/workspace/KISDIVPORT, /etc/systemd/system/, or /etc/default/grub.
```
