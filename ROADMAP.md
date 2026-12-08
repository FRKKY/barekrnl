# `barekrnl` Roadmap — Milestone `M7` (Stretch Ceilings & Multi-Session Parity)

All core production capabilities (`M1–M6`, `1M` context, `DFlash2` + `halofx-loop` addons, Vision/Video M-RoPE, `38/38` lib tests, `0B` spill) are live. **Milestone M7** tracks the remaining 5 items from the Requirements Slab (`R5`, `R9`, `R10`, `R13`, `R14`).

## M7.1 — Drafter Parity & `Q2_HEAD` State Isolation (`R5`, `R10`)
- Isolate why `run_prefill_cohort_batch` on `plen 24..32` (`PARITY_conc2`) diverged greedily from single-session prefill (`PARITY_solo_vs_conc: False`) and why subsequent solo non-thinking requests dropped `DFlash2` acceptance (`acc = 1.07`) when `Q2_HEAD` was active.
- Re-enable `run_prefill_cohort_batch` across `plen 24..64` with full greedy bit-exact parity (`True/True/True`) and zero state leakage into solo `DFlash2`.

## M7.2 — `SOLO_PROSE > 82 tok/s` (`R5`, `R9`, `R13`)
- Profile `verify(M=4)` (`~27.4ms/step`: `moe_sg_decode`, `gdn_verify`, `qsa_decode`, `hc_w2`) using `BAREKRNL_VERIFY_STAGE_PROF=1`.
- Shave `2–3ms/step` off `verify(M=4)` (current best: `80.80 SSE` / `76.19 NS` at `K=3`, need `> 82` across both streaming and non-streaming).

## M7.3 — `CONC_2 > 118 agg / >= 60 mean` (`R9`, `R10`, `R13`)
- Eliminate the `~105ms` serial second prefill latency (`ttft 214ms -> ~109ms`) via verified parity-safe batched cohort prefill (`M7.1`).
- Reduce `verify(M=4..6)` step time by `2–3ms` (`~90ms` savings over 256 tokens) so `CONC_2` closes the remaining `~195ms` wall gap from `109.50 agg / 55.65 mean` to `> 118 / >= 60`.

## M7.4 — `PF16K > 3700 tok/s` Cold Prefill (`R9`, `R13`)
- Current best: `3591.29 tok/s` (`5344.59ms` total wall; ~`160ms` above the `3700 tok/s` threshold after vectorizing `moe_hc_inject_acc_hf16_k`).
- Target remaining GPU hotspots measured via `BAREKRNL_PF_STAGE_PROF=1`:
  - `hc_attn + hc_moe` (`~800ms`): 2D L2 tile swizzle / `M_TILE=128` on `hc_up_mix_fb_d64_v3_k` (`k=32`, non-temporal `load_nt`/`store_nt` preserved).
  - `gdn_scan` (`444ms`) & `qsa_fa2` (`519ms`) & `moe_gemm` (`1685ms`) occupancy/scheduling improvements (`~100–150ms` combined).

## M7.5 — Final Consolidated H2H & Hermes Soak Sign-off (`R14`)
- Run single clean-load consolidated verification (H2H + addons + Vision/Video + multi-format parity + 12-request mixed Hermes soak) proving `14/14` active slab gates `[x]`.
