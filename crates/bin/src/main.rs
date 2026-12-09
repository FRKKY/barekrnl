use barekrnl::engine::{GenerationRequest, InferenceEngine};
use barekrnl::qwen4_cohort::CohortScheduler;
use barekrnl::scheduler::BatchScheduler;
use barekrnl::server::{AppState, Qwen4AppState, build_qwen4_router, build_router, default_kv_policy};
use barekrnl_amd::{HipDevBuf, HipRuntime, probe_xdna};
use barekrnl_core::cpu_oracle::kl_divergence;
use barekrnl_core::formats::exl3::{
    Exl3Codebook, exl3_matvec_cpu, load_exl3_group_fast, read_safetensor_bytes, repack_exl3_col_major,
};
use barekrnl_core::traits::{KvDTypePolicy, QuantFormat};
use barekrnl_decode::SamplingParams;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "barekrnl", version, about = "Barebone model-, decoder-, and harness-agnostic AMD Rust inference engine")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start OpenAI (/v1/chat/completions) + Anthropic (/v1/messages) HTTP/SSE server
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        model_id: Option<String>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        bind: String,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        allow_hotswap: bool,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        no_hip: bool,
        #[arg(long)]
        spec: Option<String>,
        #[arg(long, default_value_t = 16)]
        max_num_seqs: usize,
        #[arg(long, default_value_t = 4096)]
        max_batched_tokens: usize,
        #[arg(long)]
        adaptive: bool,
        #[arg(long = "addon")]
        addons: Vec<String>,
        #[arg(long = "addons-dir")]
        addons_dir: Option<PathBuf>,
        #[arg(long = "draft-model")]
        draft_model: Option<PathBuf>,
        #[arg(long = "no-vision")]
        no_vision: bool,
    },
    /// Run live GPU roofline bandwidth & end-to-end tok/s benchmark
    Bench {
        #[arg(long)]
        model: Option<PathBuf>,
        #[arg(long, default_value_t = 8192)]
        rows: usize,
        #[arg(long, default_value_t = 4096)]
        cols: usize,
        #[arg(long, default_value_t = 40)]
        iters: usize,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long)]
        spec: Option<String>,
        #[arg(long)]
        adaptive: bool,
    },
    /// Verify GPU vs FP32 CPU oracle KLD, RAM ratio, and speculative parity
    Verify {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        dump_layer_stats: bool,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        spec: Option<String>,
    },
    /// Non-destructive /dev/accel/accel0 (XDNA 2) probe
    ProbeXdna,
    /// Write the safetensors sidecar of small tensors for a Qwen4 GGUF body; optionally compare it to a reference model dir
    GgufSidecar {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        verify: Option<PathBuf>,
    },
    /// Verify & benchmark EXL3 CPU oracle + gfx1151 Wave32 kernel against real EXL3 checkpoint tensors
    VerifyExl3 {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prefix: Option<String>,
        #[arg(long, default_value_t = 40)]
        iters: usize,
    },
    /// Load full Qwen4Exp EXL3 checkpoint on GPU and verify greedy token generation
    VerifyQwen4 {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "Write a fast Rust quicksort:")]
        prompt: String,
        #[arg(long, default_value_t = 16)]
        max_tokens: usize,
        #[arg(long)]
        ids: Option<String>,
        #[arg(long)]
        adaptive: bool,
        #[arg(long)]
        speculative: bool,
        #[arg(long, default_value = "auto")]
        spec_mode: String,
        #[arg(long, default_value_t = 8)]
        draft_k: usize,
        #[arg(long)]
        check_batch_parity: bool,
        #[arg(long)]
        prefill_len: Option<usize>,
        #[arg(long)]
        check_prefill_parity: bool,
        #[arg(long)]
        check_cohort_prefill_parity: bool,
        #[arg(long)]
        radix_warm: bool,
        #[arg(long)]
        gate_all: bool,
        #[arg(long = "addon")]
        addons: Vec<String>,
        #[arg(long = "addons-dir")]
        addons_dir: Option<PathBuf>,
        #[arg(long = "draft-model")]
        draft_model: Option<PathBuf>,
        #[arg(long = "check-vision")]
        check_vision: Option<PathBuf>,
    },
    /// Sweep per-layer adaptive routing thresholds (tau / k_min / gdn_f16 / hc_q4) for KLD < 5e-4
    Calibrate {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long)]
        hc_q4: bool,
    },
}

fn read_available_ram_mib() -> Option<usize> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

fn auto_size_ctx_for_budget(
    bytes_per_tok: usize,
    indexer_compress_ratio: usize,
    max_position_embeddings: usize,
    streams: usize,
    avail_mib: Option<usize>,
) -> usize {
    let bytes_per_tok = bytes_per_tok.max(1);
    let cr = indexer_compress_ratio.max(1);
    // `qsa_select_positions_m_core` holds an 8192-word (262,144-block) LDS bitmask, scaling sparse context to 1,048,576 (1M) for cr=4.
    let safe_max_ctx = (8192usize * 32 * cr).min(max_position_embeddings);
    let fallback_ctx = if streams <= 1 {
        262_144
    } else if streams <= 4 {
        131_072
    } else {
        65_536
    };
    let default_ctx = match avail_mib {
        Some(avail) => {
            // Slots boot at 32K KV and scale QSA buffers dynamically on demand (resetting on completion),
            // so size max_context for 1 active ultra-long sequence cleanly fitting within 40% free RAM.
            let kv_budget_bytes = (avail * 2 / 5).saturating_mul(1024 * 1024);
            let base_kv_bytes = streams.saturating_sub(1) * 32_768 * bytes_per_tok;
            let long_slot_bytes = kv_budget_bytes.saturating_sub(base_kv_bytes);
            let raw_toks = long_slot_bytes / bytes_per_tok;
            let quantized = if raw_toks >= 1_048_576 {
                1_048_576
            } else if raw_toks >= 524_288 {
                524_288
            } else if raw_toks >= 262_144 {
                262_144
            } else {
                (raw_toks / 4096) * 4096
            };
            quantized.max(32_768)
        }
        None => fallback_ctx,
    };
    std::env::var("BAREKRNL_MAX_CONTEXT")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_ctx)
        .min(safe_max_ctx)
}

fn auto_size_qwen4_serve(
    q4: &barekrnl_amd::qwen4_model::Qwen4GpuModel,
    streams: usize,
    avail_mib: Option<usize>,
) -> (usize, usize, usize) {
    let n_qsa = q4
        .layers
        .iter()
        .filter(|l| matches!(l.attn, barekrnl_amd::qwen4_model::Qwen4AttnWeights::Qsa { .. }))
        .count()
        .max(1);
    let qsa_elem_bytes = if std::env::var_os("BAREKRNL_QSA_KV_F32").is_some() {
        4usize
    } else {
        2usize
    };
    let cr = q4.cfg.indexer_compress_ratio.max(1);
    let bytes_per_tok = (n_qsa
        * (2 * q4.cfg.num_key_value_heads * q4.cfg.head_dim * qsa_elem_bytes
            + q4.cfg.indexer_head_dim * 4
            + (q4.cfg.indexer_head_dim * 4) / cr))
        .max(1);
    let max_ctx = auto_size_ctx_for_budget(
        bytes_per_tok,
        cr,
        q4.cfg.max_position_embeddings,
        streams,
        avail_mib,
    );
    let default_cache_mib = avail_mib.map_or(2048, |a| (a / 4).clamp(512, 16384));
    let prefix_cache_mib = std::env::var("BAREKRNL_PREFIX_CACHE_MIB")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_cache_mib);
    (max_ctx, prefix_cache_mib, bytes_per_tok)
}

/// Worst-case KV MiB: every long stream at `max_ctx`, every other stream at the 32K base.
/// Counts the trunk QSA KV and indexer only; MTP and loop-pass KV come on top.
fn worst_case_kv_mib(bytes_per_tok: usize, max_ctx: usize, streams: usize, long_streams: usize) -> usize {
    let long = long_streams.min(streams);
    let toks = long * max_ctx + (streams - long) * max_ctx.min(32_768);
    toks.saturating_mul(bytes_per_tok) / (1024 * 1024)
}

/// Refuses to start when worst-case KV plus the prefix cache would eat into
/// `BAREKRNL_HOST_RESERVE_MIB` (default 0: report only). Better a failed start than an OOM kill
/// mid-request on a box that shares its RAM with other services.
fn check_memory_fit(kv_mib: usize, prefix_cache_mib: usize, reserve_mib: usize, avail_mib: Option<usize>) -> Result<(), String> {
    let need = kv_mib + prefix_cache_mib + reserve_mib;
    match avail_mib {
        Some(avail) if reserve_mib > 0 && need > avail => Err(format!(
            "memory fit: worst-case KV {kv_mib} MiB + prefix cache {prefix_cache_mib} MiB + host reserve {reserve_mib} MiB = {need} MiB exceeds available {avail} MiB; lower BAREKRNL_MAX_CONTEXT, BAREKRNL_LONG_STREAMS or BAREKRNL_PREFIX_CACHE_MIB"
        )),
        _ => Ok(()),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::GgufSidecar { gguf, out, verify } => {
            let (n, n_big) = barekrnl_core::formats::gguf_sidecar::write_sidecar(&gguf, &out)?;
            println!("wrote {n} tensors to {}", out.join(barekrnl_core::formats::gguf_sidecar::SIDECAR_NAME).display());
            println!("indexed {n_big} large linears in {}", out.join(barekrnl_core::formats::gguf_sidecar::BIG_INDEX).display());
            if let Some(r) = verify {
                for line in barekrnl_core::formats::gguf_sidecar::verify_sidecar(&out, &r)? {
                    println!("{line}");
                }
                for line in barekrnl_core::formats::gguf_sidecar::verify_big(&out, &r)? {
                    println!("{line}");
                }
            }
        }
        Cmd::ProbeXdna => {
            let report = probe_xdna();
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Cmd::VerifyExl3 { model, prefix, iters } => {
            let grp = load_exl3_group_fast(&model, prefix.as_deref())?;
            let sh = &grp.trellis_packed.shape;
            if sh.len() != 3 || sh[2] % 8 != 0 {
                return Err(format!("unexpected EXL3 trellis shape {sh:?}").into());
            }
            let in_dim = sh[0] * 16;
            let out_dim = sh[1] * 16;
            let k2 = sh[2] / 8;
            let tr_bytes = read_safetensor_bytes(&grp.trellis_packed)?;
            let suh_bytes = grp.suh.as_ref().map(read_safetensor_bytes).transpose()?;
            let svh_bytes = grp.svh.as_ref().map(read_safetensor_bytes).transpose()?;
            let mul1_bytes = grp.mul1.as_ref().map(read_safetensor_bytes).transpose()?;
            let mcg_bytes = grp.mcg.as_ref().map(read_safetensor_bytes).transpose()?;
            let cb = Exl3Codebook::from_markers(mul1_bytes.as_deref(), mcg_bytes.as_deref())?;

            let x: Vec<f32> = (0..in_dim).map(|i| (((i % 97) as f32) - 48.0) * 0.015625).collect();
            let mut cpu_out = vec![0.0f32; out_dim];
            exl3_matvec_cpu(
                &tr_bytes,
                suh_bytes.as_deref(),
                svh_bytes.as_deref(),
                in_dim,
                out_dim,
                k2,
                cb,
                &x,
                &mut cpu_out,
            )?;

            let rt = HipRuntime::init(None)?;
            let tr_col = repack_exl3_col_major(&tr_bytes, in_dim, out_dim, k2)?;
            let tr_dev = HipDevBuf::alloc(rt.api.clone(), tr_col.len())?;
            tr_dev.upload(&tr_col)?;
            let suh_dev = if let Some(ref b) = suh_bytes {
                let d = HipDevBuf::alloc(rt.api.clone(), b.len())?;
                d.upload(b)?;
                Some(d)
            } else {
                None
            };
            let svh_dev = if let Some(ref b) = svh_bytes {
                let d = HipDevBuf::alloc(rt.api.clone(), b.len())?;
                d.upload(b)?;
                Some(d)
            } else {
                None
            };

            let split_k = rt.choose_exl3_split_k(in_dim, out_dim);
            let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
            let x_dev = HipDevBuf::alloc(rt.api.clone(), x_bytes.len())?;
            x_dev.upload(&x_bytes)?;
            let xh_dev = HipDevBuf::alloc(rt.api.clone(), in_dim * 2)?;
            let part_dev = HipDevBuf::alloc(rt.api.clone(), split_k * out_dim * 4)?;
            let out_dev = HipDevBuf::alloc(rt.api.clone(), out_dim * 4)?;

            rt.launch_exl3_matvec(
                tr_dev.ptr,
                suh_dev.as_ref().map(|d| d.ptr).unwrap_or(0),
                svh_dev.as_ref().map(|d| d.ptr).unwrap_or(0),
                x_dev.ptr,
                xh_dev.ptr,
                part_dev.ptr,
                out_dev.ptr,
                in_dim as i32,
                out_dim as i32,
                k2 as i32,
                cb as i32,
                split_k as i32,
                rt.stream,
            )?;
            rt.sync_stream_fast()?;
            let mut gpu_raw = vec![0u8; out_dim * 4];
            out_dev.download(&mut gpu_raw)?;
            let gpu_out: Vec<f32> = gpu_raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let max_abs_err = cpu_out
                .iter()
                .zip(&gpu_out)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!(
                "EXL3 tensor={} shape=({in_dim}x{out_dim}, K={:.1}, cb={cb:?}, split_k={split_k}): max_abs_err={max_abs_err:.6e}",
                grp.prefix,
                (k2 as f32) * 0.5
            );
            if max_abs_err >= 1e-3 {
                return Err(format!("EXL3 GPU vs CPU oracle max_abs_err {max_abs_err} >= 1e-3").into());
            }

            let (gbs, eff, graph_us, sk_used) = rt.benchmark_exl3_m1(
                tr_dev.ptr,
                suh_dev.as_ref().map(|d| d.ptr).unwrap_or(0),
                svh_dev.as_ref().map(|d| d.ptr).unwrap_or(0),
                in_dim,
                out_dim,
                k2,
                cb as i32,
                iters,
            )?;
            println!(
                "Roofline M=1 EXL3 ({in_dim}x{out_dim}, K={:.1}, split_k={sk_used}): {gbs:.2} GB/s ({eff:.1}% of 215 GB/s), HIP Graph launch={graph_us:.2} us",
                (k2 as f32) * 0.5
            );
        }
        Cmd::VerifyQwen4 {
            model,
            prompt,
            max_tokens,
            ids,
            adaptive,
            speculative,
            spec_mode,
            draft_k,
            check_batch_parity,
            prefill_len,
            check_prefill_parity,
            check_cohort_prefill_parity,
            radix_warm,
            gate_all,
            addons,
            addons_dir,
            draft_model,
            check_vision,
        } => {
            let rt = HipRuntime::init(None)?;
            let acfg = barekrnl::qwen4_runner::AdaptiveConfig::from_flag(adaptive);
            let hc_q4 = std::env::var_os("BAREKRNL_NO_HC_Q4").is_none()
                && (std::env::var_os("BAREKRNL_HC_Q4").is_some()
                    || (acfg.enabled && std::env::var_os("BAREKRNL_ADAPTIVE_HC_Q4").is_some()));
            let has_dflash = draft_model.is_some() || addons_contain_dflash(&addons, addons_dir.as_ref());
            let load_mtp = speculative && !has_dflash && spec_mode != "ssd" && spec_mode != "dflash";
            let q4 = std::sync::Arc::new(barekrnl_amd::qwen4_model::Qwen4GpuModel::load_with_options(
                &model,
                rt.clone(),
                barekrnl_amd::qwen4_model::Qwen4LoadOptions { hc_q4, load_mtp },
            )?);
            if let Some(vis_path) = check_vision {
                let tower = barekrnl_amd::qwen4_vision::Qwen4VisionTower::load(&model, rt.clone(), &q4.cfg)?
                    .ok_or("model config has no vision_config")?;
                let raw_img = std::fs::read(&vis_path)?;
                let enc = tower.encode_image_bytes(&raw_img)?;
                let mut sum_sq = 0.0f64;
                let mut min_v = f32::INFINITY;
                let mut max_v = f32::NEG_INFINITY;
                for &v in &enc.embeds_f32 {
                    if !v.is_finite() {
                        return Err("vision output contains NaN/Inf".into());
                    }
                    sum_sq += (v as f64) * (v as f64);
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
                let raw_f32 = unsafe {
                    std::slice::from_raw_parts(
                        enc.embeds_f32.as_ptr() as *const u8,
                        enc.embeds_f32.len() * 4,
                    )
                };
                std::fs::write("/tmp/barekrnl_vis_out.f32", raw_f32)?;
                println!(
                    "VISION_CHECK grid={:?} merged_tokens={} elems={} l2={:.4} min={min_v:.4} max={max_v:.4} out=/tmp/barekrnl_vis_out.f32",
                    enc.grid_thw,
                    enc.merged_tokens(tower.cfg.spatial_merge_size),
                    enc.embeds_f32.len(),
                    sum_sq.sqrt()
                );
                return Ok(());
            }
            let tok = barekrnl_decode::Tokenizer::from_hf_tokenizer_json(&model.join("tokenizer.json"))?;
            let prompt_ids: Vec<u32> = if let Some(raw) = ids {
                raw.split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<u32>())
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                tok.encode(&prompt, true)
            };
            let expand_len = prefill_len
                .unwrap_or(if check_prefill_parity { 512 } else if radix_warm { 16384 } else { prompt_ids.len() })
                .max(prompt_ids.len());
            let mut sess = barekrnl::qwen4_runner::Qwen4Session::new_with_adaptive(
                rt,
                q4,
                expand_len + max_tokens + 64,
                acfg,
            )?;
            if let Some(plan) = load_startup_addons(&addons, addons_dir.as_ref(), draft_model.as_deref(), &model, &mut sess)? {
                sess.set_active_addons(plan)?;
            }
            let make_tokens = |n: usize| -> Vec<u32> {
                if prompt_ids.len() >= n {
                    prompt_ids[..n].to_vec()
                } else {
                    prompt_ids.iter().copied().cycle().take(n).collect()
                }
            };
            if check_batch_parity {
                sess.verify_batch_vs_serial_parity(&prompt_ids)?;
                sess.reset_state()?;
            }
            if check_prefill_parity {
                let pf_toks = make_tokens(prefill_len.unwrap_or(512));
                sess.verify_prefill_vs_serial_parity(&pf_toks)?;
                sess.reset_state()?;
            }
            if std::env::var_os("BAREKRNL_CPP_SWEEP").is_some() { sess.debug_cpp_sweep(&prompt_ids)?; return Ok(()); } // DEBUG-CPP
            if check_cohort_prefill_parity {
                // 4 slots must fit the 256-token batch cap: 4*l + 36 <= 256.
                let l = prefill_len.unwrap_or(48).clamp(24, 55);
                let same: Vec<Vec<u32>> = (0..4).map(|_| make_tokens(l)).collect();
                let mixed: Vec<Vec<u32>> = (0..4).map(|i| make_tokens(l + 8 * i).split_off(2 * i)).collect();
                let mut errs = Vec::new();
                for (label, set) in [("same", &same[..2]), ("same", &same[..]), ("mixed", &mixed[..2]), ("mixed", &mixed[..])] {
                    if let Err(e) = sess.verify_cohort_batch_prefill_parity(label, set) {
                        errs.push(e);
                    }
                }
                if !errs.is_empty() {
                    return Err(errs.join("; ").into());
                }
            }
            if gate_all {
                let (out_short, ttft_short, dec_short) = if speculative {
                    sess.benchmark_speculative(&prompt_ids, max_tokens, &spec_mode, draft_k)?
                } else {
                    sess.benchmark_greedy(&prompt_ids, max_tokens)?
                };
                println!(
                    "GATE_SHORT_SPEC tokens={} ttft={ttft_short:.2} dec_tok_s={dec_short:.2} preview={:?}",
                    out_short.len(),
                    tok.decode(&out_short)
                );
                sess.reset_state()?;
                let n_pf = prefill_len.unwrap_or(4096);
                let pf_toks = make_tokens(n_pf);
                if std::env::var_os("BAREKRNL_NO_PF_WARMUP").is_none() {
                    sess.warmup_prefill_workspace(n_pf.min(16384))?;
                }
                let (out_pf, _, pf_ms, dec_pf) = sess.generate_with_prefill(
                    &pf_toks,
                    max_tokens,
                    None,
                    if speculative { Some(spec_mode.as_str()) } else { None },
                    |_| true,
                )?;
                let pf_tps = (n_pf as f64) * 1e3 / pf_ms.max(1e-6);
                println!(
                    "GATE_PF_{n_pf} pf_ms={pf_ms:.2} pf_tok_s={pf_tps:.2} dec_tok_s={dec_pf:.2} tokens={} preview={:?}",
                    out_pf.len(),
                    tok.decode(&out_pf)
                );
            } else if radix_warm {
                let n_pf = prefill_len.unwrap_or(16384);
                let pf_toks = make_tokens(n_pf);
                if std::env::var_os("BAREKRNL_NO_PF_WARMUP").is_none() {
                    sess.warmup_prefill_workspace(n_pf.min(16384))?;
                }
                let mut cache = barekrnl::qwen4_prefill::HybridRadixCache::new(8);
                let (cold_top, cold_cached, cold_ms) = sess.prefill_chunked(&pf_toks, Some(&mut cache))?;
                let cold_tps = (n_pf as f64) * 1e3 / cold_ms.max(1e-6);
                let (warm_top, warm_cached, warm_ms) = sess.prefill_chunked(&pf_toks, Some(&mut cache))?;
                let warm_tps = (n_pf as f64) * 1e3 / warm_ms.max(1e-6);
                println!(
                    "PREFILL_RADIX_WARM len={n_pf} adaptive={}: cold_ms={cold_ms:.2} cold_tps={cold_tps:.2} cold_cached={cold_cached} cold_top={cold_top} warm_ms={warm_ms:.2} warm_tps={warm_tps:.2} warm_cached={warm_cached} warm_top={warm_top}",
                    adaptive
                );
                if cold_top != warm_top {
                    return Err(format!("Radix warm top-1 mismatch: cold={cold_top} warm={warm_top}").into());
                }
                if std::env::var_os("BAREKRNL_RADIX_COLD2").is_some() {
                    sess.reset_state()?;
                    let (cold2_top, _, cold2_ms) = sess.prefill_chunked(&pf_toks, None)?;
                    println!("PREFILL_COLD2 len={n_pf}: cold2_ms={cold2_ms:.2} cold2_top={cold2_top}");
                }
            } else if let Some(n_pf) = prefill_len {
                let pf_toks = make_tokens(n_pf);
                if std::env::var_os("BAREKRNL_NO_PF_WARMUP").is_none() {
                    sess.warmup_prefill_workspace(n_pf.min(16384))?;
                }
                let (out_tokens, _, pf_ms, dec_tok_s) = sess.generate_with_prefill(
                    &pf_toks,
                    max_tokens,
                    None,
                    if speculative { Some(spec_mode.as_str()) } else { None },
                    |_| true,
                )?;
                let pf_tps = (n_pf as f64) * 1e3 / pf_ms.max(1e-6);
                let decoded = tok.decode(&out_tokens);
                println!("PREFILL len={n_pf} adaptive={adaptive}: pf_ms={pf_ms:.2} pf_tok_s={pf_tps:.2} dec_tok_s={dec_tok_s:.2}");
                println!("GEN_IDS={out_tokens:?}");
                println!("GEN_TEXT={decoded:?}");
            } else {
                let (out_tokens, ttft_ms, dec_tok_s) = if speculative {
                    sess.benchmark_speculative(&prompt_ids, max_tokens, &spec_mode, draft_k)?
                } else {
                    sess.benchmark_greedy(&prompt_ids, max_tokens)?
                };
                let decoded = tok.decode(&out_tokens);
                println!("PROMPT_IDS={prompt_ids:?}");
                println!("GEN_IDS={out_tokens:?}");
                println!("GEN_TEXT={decoded:?}");
                if speculative {
                    println!("TTFT_MS={ttft_ms:.2} SPEC_DECODE_TOK_S={dec_tok_s:.2}");
                } else {
                    println!("TTFT_MS={ttft_ms:.2} SERIAL_DECODE_TOK_S={dec_tok_s:.2}");
                }
            }
        }
        Cmd::Calibrate {
            model,
            prompt,
            hc_q4,
        } => {
            barekrnl::calibrate::run_calibrate(&model, &prompt, hc_q4)?;
        }
        Cmd::Bench {
            model,
            rows,
            cols,
            iters,
            max_tokens,
            spec,
            adaptive: _,
        } => {
            if let Ok(rt) = HipRuntime::init(None) {
                println!(
                    "GPU: {} (CUs={}, wave={}, hipblaslt={})",
                    rt.isa.gcn_arch_name,
                    rt.isa.cu_count,
                    rt.isa.wave_size,
                    rt.api.has_hipblaslt()
                );
                for (label, fmt) in [
                    ("Q4_K", QuantFormat::Q4_K),
                    ("Q8_0", QuantFormat::Q8_0),
                    ("BF16", QuantFormat::BF16),
                ] {
                    match rt.benchmark_m1_roofline(fmt, rows, cols, iters) {
                        Ok((gbs, eff, graph_us)) => {
                            println!(
                                "Roofline M=1 {label} ({rows}x{cols}): {gbs:.2} GB/s ({eff:.1}% of 215 GB/s), HIP Graph launch={graph_us:.2} us"
                            );
                        }
                        Err(e) => eprintln!("Bench {label} error: {e}"),
                    }
                }
            } else {
                println!("HIP GPU unavailable; running CPU benchmark");
            }
            if let Some(mp) = model {
                let eng = InferenceEngine::load(&mp, None, true, KvDTypePolicy::AutoQ8Above16K, false)?;
                let m = eng.model.current();
                println!(
                    "Loaded {} ({:?}) RAM/file ratio = {:.3}x",
                    m.model_id,
                    m.loaded.format_kind,
                    m.loaded.ram_to_file_ratio()
                );
                let prompt_tokens = m.tokenizer.encode("Write a fast Rust quicksort:", true);
                let req = GenerationRequest {
                    prompt_tokens,
                    max_tokens,
                    sampling: SamplingParams::default(),
                    stop_sequences: Vec::new(),
                    enable_thinking: false,
                    json_schema: None,
                    logprobs: false,
                    top_logprobs: 0,
                    dump_layer_stats: false,
                    spec_kind: spec,
                };
                let out = eng.generate(&req, |_| true)?;
                println!(
                    "E2E: prompt={} gen={} ttft={:.2} ms total={:.2} ms decode={:.2} tok/s spec={}/{}",
                    out.prompt_tokens,
                    out.completion_tokens,
                    out.ttft_ms,
                    out.total_ms,
                    out.decode_tok_s,
                    out.spec_accepted,
                    out.spec_proposed
                );
            }
        }
        Cmd::Verify {
            model,
            dump_layer_stats,
            strict,
            spec,
        } => {
            let kv_pol = if strict {
                KvDTypePolicy::StrictBF16
            } else {
                KvDTypePolicy::AutoQ8Above16K
            };
            let eng_cpu = InferenceEngine::load(&model, None, false, KvDTypePolicy::StrictBF16, true)?;
            let eng_gpu = InferenceEngine::load(&model, None, true, kv_pol, true)?;

            let m_cpu = eng_cpu.model.current();
            let m_gpu = eng_gpu.model.current();
            println!(
                "Loaded {}: arch={} layers={} hidden={} RAM/file={:.3}x gpu={}",
                m_gpu.model_id,
                m_gpu.loaded.plan.config.architecture,
                m_gpu.loaded.plan.layers.len(),
                m_gpu.loaded.plan.config.hidden_size,
                m_gpu.loaded.ram_to_file_ratio(),
                m_gpu.hip.as_ref().map(|h| h.isa.gcn_arch_name.as_str()).unwrap_or("none")
            );

            let prompt = m_cpu.tokenizer.encode("Hello", true);
            let mut s_cpu = barekrnl::engine::ModelKvSession::new(m_cpu.loaded.plan.layers.len());
            let mut s_gpu = barekrnl::engine::ModelKvSession::new(m_gpu.loaded.plan.layers.len());
            let mut stats_cpu = Vec::new();
            let mut stats_gpu = Vec::new();
            let (l_cpu, _) = eng_cpu.forward_token_loaded(
                &m_cpu,
                prompt[0],
                0,
                &mut s_cpu,
                if dump_layer_stats { Some(&mut stats_cpu) } else { None },
            )?;
            let (l_gpu, _) = eng_gpu.forward_token_loaded(
                &m_gpu,
                prompt[0],
                0,
                &mut s_gpu,
                if dump_layer_stats { Some(&mut stats_gpu) } else { None },
            )?;
            let kld = kl_divergence(&l_cpu, &l_gpu);
            println!("Oracle KLD(CPU_FP32 || GPU) = {kld:.6e}");
            if dump_layer_stats {
                for (c, g) in stats_cpu.iter().zip(&stats_gpu) {
                    println!(
                        "  layer {:02} [{}]: cpu_l2={:.5} gpu_l2={:.5} diff={:.3e}",
                        c.layer_idx,
                        c.op,
                        c.l2,
                        g.l2,
                        (c.l2 - g.l2).abs()
                    );
                }
            }
            if kld >= 1e-4 {
                return Err(format!("KLD {kld} >= 1e-4 threshold").into());
            }

            if let Some(sk) = spec {
                let base_req = GenerationRequest {
                    prompt_tokens: prompt.clone(),
                    max_tokens: 8,
                    sampling: SamplingParams::default(),
                    stop_sequences: Vec::new(),
                    enable_thinking: false,
                    json_schema: None,
                    logprobs: false,
                    top_logprobs: 0,
                    dump_layer_stats: false,
                    spec_kind: None,
                };
                let mut spec_req = base_req.clone();
                spec_req.spec_kind = Some(sk.clone());
                let out_base = eng_gpu.generate(&base_req, |_| true)?;
                let out_spec = eng_gpu.generate(&spec_req, |_| true)?;
                let ids_base: Vec<u32> = out_base.tokens.iter().map(|t| t.token_id).collect();
                let ids_spec: Vec<u32> = out_spec.tokens.iter().map(|t| t.token_id).collect();
                println!("Greedy parity ({sk}): base={ids_base:?} spec={ids_spec:?}");
                if ids_base != ids_spec {
                    return Err("Speculative greedy parity mismatch!".into());
                }
            }
        }
        Cmd::Serve {
            model,
            model_id,
            bind,
            api_key,
            allow_hotswap,
            strict,
            no_hip,
            spec,
            max_num_seqs,
            max_batched_tokens,
            adaptive,
            addons,
            addons_dir,
            draft_model,
            no_vision,
        } => {
            let is_strata = !no_hip && barekrnl_core::formats::strata::is_strata_pack(&model);
            let is_qwen4 = !no_hip
                && !is_strata
                && model.is_dir()
                && model.join("config.json").exists()
                && std::fs::read_to_string(model.join("config.json"))
                    .map(|s| s.contains("qwen4") || s.contains("Qwen4"))
                    .unwrap_or(false);
            let app = if is_strata {
                let rt = HipRuntime::init(None)?;
                let gpu_arch = rt.isa.gcn_arch_name.clone();
                let e0 = std::sync::Arc::new(barekrnl::edge0_runner::Edge0Model::load(rt, &model)?);
                let tok_dir = e0.pack.tokenizer_dir.clone();
                let tok = std::sync::Arc::new(if tok_dir.join("vocab.json").exists() {
                    barekrnl_decode::Tokenizer::from_gpt2_dir(&tok_dir)?
                } else {
                    barekrnl_decode::Tokenizer::from_hf_tokenizer_json(&tok_dir.join("tokenizer.json"))?
                });
                let templates = std::sync::Arc::new(barekrnl_decode::ChatTemplateEngine::from_model_dir(&tok_dir)?);
                let max_ctx = std::env::var("BAREKRNL_MAX_CONTEXT")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(if max_num_seqs <= 1 { 8192 } else { 4096 })
                    .min(e0.cfg.max_position_embeddings);
                let sess = barekrnl::edge0_runner::Edge0Session::new(e0.clone(), max_ctx)?;
                let mid = model_id.unwrap_or_else(|| {
                    if !e0.pack.meta.model_name.is_empty() {
                        e0.pack.meta.model_name.clone()
                    } else {
                        model.file_name().and_then(|n| n.to_str()).unwrap_or("edge0").to_string()
                    }
                });
                let cohort = CohortScheduler::spawn_edge0(sess, tok.clone(), max_num_seqs.clamp(1, 8));
                let ple_ring_stats = cohort.ple_ring_stats();
                let cpu_threads = ple_ring_stats.cpu_threads;
                let xdna_report = probe_xdna();
                build_qwen4_router(Qwen4AppState {
                    model_id: mid,
                    tokenizer: tok,
                    templates,
                    cohort,
                    model: None,
                    vision: None,
                    api_key,
                    max_context: max_ctx,
                    gpu_arch,
                    gpu_cus: 0,
                    cpu_threads,
                    xdna_report,
                    ple_ring_stats,
                    plug_calib: None,
                })
            } else if is_qwen4 {
                let rt = HipRuntime::init(None)?;
                let acfg = barekrnl::qwen4_runner::AdaptiveConfig::from_flag(adaptive || !strict);
                let has_dflash = draft_model.is_some() || addons_contain_dflash(&addons, addons_dir.as_ref());
                let load_mtp = spec.as_deref().is_none_or(|s| {
                    s == "auto" || s == "mtp" || (s != "ssd" && s != "dflash" && !has_dflash)
                });
                let q4 = std::sync::Arc::new(barekrnl_amd::qwen4_model::Qwen4GpuModel::load_with_options(
                    &model,
                    rt.clone(),
                    barekrnl_amd::qwen4_model::Qwen4LoadOptions { hc_q4: false, load_mtp },
                )?);
                let tok = std::sync::Arc::new(barekrnl_decode::Tokenizer::from_hf_tokenizer_json(&model.join("tokenizer.json"))?);
                let templates = std::sync::Arc::new(barekrnl_decode::ChatTemplateEngine::from_model_dir(&model)?);
                let streams = max_num_seqs.clamp(1, 8);
                let avail_mib = read_available_ram_mib();
                let (max_ctx, prefix_cache_mib, bytes_per_tok) = auto_size_qwen4_serve(&q4, streams, avail_mib);
                let long_streams = barekrnl::qwen4_cohort::long_streams_from_env(streams);
                let kv_mib = worst_case_kv_mib(bytes_per_tok, max_ctx, streams, long_streams);
                let reserve_mib = std::env::var("BAREKRNL_HOST_RESERVE_MIB")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                eprintln!(
                    "[barekrnl] auto-sized max_ctx={max_ctx} streams={streams} long_streams={long_streams} worst_case_kv_mib={kv_mib} prefix_cache_mib={prefix_cache_mib} host_reserve_mib={reserve_mib} (avail_ram_mib={})",
                    avail_mib.map_or_else(|| "unknown".into(), |v| v.to_string())
                );
                check_memory_fit(kv_mib, prefix_cache_mib, reserve_mib, avail_mib)?;
                let gpu_arch = rt.isa.gcn_arch_name.clone();
                let gpu_cus = rt.isa.cu_count;
                let vision = if !no_vision {
                    barekrnl_amd::qwen4_vision::Qwen4VisionTower::load(&model, rt.clone(), &q4.cfg)?
                        .map(std::sync::Arc::new)
                } else {
                    None
                };
                let mut sess = barekrnl::qwen4_runner::Qwen4Session::new_with_adaptive(rt, q4.clone(), max_ctx, acfg)?;
                let _ = load_startup_addons(&addons, addons_dir.as_ref(), draft_model.as_deref(), &model, &mut sess)?;
                sess.state_key = barekrnl::state_spill::config_fingerprint(
                    &[Some(model.as_path()), addons_dir.as_deref(), draft_model.as_deref()],
                    &format!("{addons:?} max_ctx={max_ctx}"),
                );
                sess.ensure_spec_state()?;
                sess.ensure_prefill_workspace(512)?;
                let plug_calib = Some(sess.plug_calib.clone());
                let mid = model_id.unwrap_or_else(|| {
                    model.file_name().and_then(|n| n.to_str()).unwrap_or("qwen4").to_string()
                });
                let cohort = CohortScheduler::spawn_with_cache_budget(
                    sess,
                    tok.clone(),
                    spec.or_else(|| Some("auto".into())),
                    streams,
                    prefix_cache_mib,
                );
                let ple_ring_stats = cohort.ple_ring_stats();
                let cpu_threads = ple_ring_stats.cpu_threads;
                let xdna_report = probe_xdna();
                build_qwen4_router(Qwen4AppState {
                    model_id: mid,
                    tokenizer: tok,
                    templates,
                    cohort,
                    model: Some(q4),
                    vision,
                    api_key,
                    max_context: max_ctx,
                    gpu_arch,
                    gpu_cus,
                    cpu_threads,
                    xdna_report,
                    ple_ring_stats,
                    plug_calib,
                })
            } else {
                let eng = InferenceEngine::load(&model, model_id, !no_hip, default_kv_policy(strict), true)?;
                let sched = BatchScheduler::new(eng, max_num_seqs, max_batched_tokens);
                build_router(AppState {
                    sched,
                    api_key,
                    allow_hotswap,
                    spec_kind: spec,
                })
            };
            let listener = tokio::net::TcpListener::bind(&bind).await?;
            eprintln!("barekrnl listening on http://{bind}");
            barekrnl::sd::notify("READY=1");
            if let Some(period) = barekrnl::sd::watchdog_period() {
                // ponytail: proves the async runtime is alive, not the GPU worker; feed it from
                // the worker loop if a hung kernel ever needs to trip the watchdog.
                tokio::spawn(async move {
                    let mut tick = tokio::time::interval(period);
                    loop {
                        tick.tick().await;
                        barekrnl::sd::notify("WATCHDOG=1");
                    }
                });
            }
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    use tokio::signal::unix::{SignalKind, signal};
                    match signal(SignalKind::terminate()) {
                        Ok(mut term) => tokio::select! {
                            _ = tokio::signal::ctrl_c() => {}
                            _ = term.recv() => {}
                        },
                        Err(_) => {
                            let _ = tokio::signal::ctrl_c().await;
                        }
                    }
                    barekrnl::sd::notify("STOPPING=1");
                    eprintln!("barekrnl draining active requests...");
                })
                .await?;
            // Dropping the app released the scheduler's sender, so the GPU worker thread is now
            // tearing down its HIP session. Returning from main would run the HIP runtime's exit
            // handlers underneath it (observed: SIGSEGV in `qwen4-cohort-gpu` on every SIGTERM).
            // ponytail: skip teardown and let the kernel reclaim; join the worker instead once
            // shutdown has state to persist.
            use std::io::Write;
            let _ = std::io::stderr().flush();
            let _ = std::io::stdout().flush();
            // Safety: `_exit` is async-signal-safe and takes no pointers.
            unsafe { libc::_exit(0) };
        }
    }
    Ok(())
}

fn addons_contain_dflash(specs_raw: &[String], addons_dir: Option<&PathBuf>) -> bool {
    use barekrnl_amd::qwen4_dflash::is_dflash2_dir;
    if let Some(dir) = addons_dir
        && let Ok(rd) = std::fs::read_dir(dir)
        && rd.flatten().any(|e| is_dflash2_dir(&e.path()))
    {
        return true;
    }
    for raw in specs_raw {
        for part in raw.split(',') {
            let p = std::path::Path::new(part.trim());
            if is_dflash2_dir(p) {
                return true;
            }
        }
    }
    false
}

fn load_startup_addons(
    specs_raw: &[String],
    addons_dir: Option<&PathBuf>,
    draft_model: Option<&std::path::Path>,
    model_dir: &std::path::Path,
    sess: &mut barekrnl::qwen4_runner::Qwen4Session,
) -> Result<Option<barekrnl_amd::qwen4_addons::ActiveAddonPlan>, Box<dyn std::error::Error>> {
    use barekrnl_amd::qwen4_addons::{AddonKind, AddonSpec, LoadedOutcome, RequestAddonOverrides};
    use barekrnl_amd::qwen4_dflash::{DFlash2Model, is_dflash2_dir};

    let mut dflash_dir: Option<PathBuf> = draft_model.map(|p| p.to_path_buf());
    let init_ple = model_dir.join("ngram_embedding.safetensors");
    let plan = {
        let mut reg = sess.addons.write().map_err(|_| "addons rwlock poisoned")?;
        if init_ple.is_file() {
            reg.set_initial_ple(&init_ple);
        }
        if let Some(dir) = addons_dir {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .collect();
            entries.sort();
            for p in entries {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname.starts_with('.') {
                    continue;
                }
                if is_dflash2_dir(&p) {
                    if dflash_dir.is_none() {
                        dflash_dir = Some(p);
                    }
                    continue;
                }
                if p.is_dir() || fname.ends_with(".gguf") || fname.ends_with(".safetensors") || fname.ends_with(".f32") {
                    let spec = AddonSpec {
                        kind: AddonKind::Auto,
                        name: None,
                        mode: None,
                        layer_range: None,
                        default_scale: None,
                        path: p,
                    };
                    if let LoadedOutcome::Ple { table, .. } = reg.load_spec(&spec)? {
                        sess.model.set_ple_table(Some(table));
                    }
                }
            }
        }
        for raw in specs_raw {
            let p_direct = PathBuf::from(raw.trim());
            if is_dflash2_dir(&p_direct) {
                if dflash_dir.is_none() {
                    dflash_dir = Some(p_direct);
                }
                continue;
            }
            for spec in AddonSpec::parse_list(raw)? {
                match reg.load_spec(&spec)? {
                    LoadedOutcome::Ple { table, .. } => {
                        sess.model.set_ple_table(Some(table));
                    }
                    LoadedOutcome::Steering(n) => {
                        eprintln!("[barekrnl] loaded steering addon `{n}`");
                    }
                    LoadedOutcome::Lora(n) => {
                        eprintln!("[barekrnl] loaded LoRA addon `{n}`");
                    }
                    LoadedOutcome::Loop(n) => {
                        eprintln!("[barekrnl] loaded Loop adapter `{n}`");
                    }
                }
            }
        }
        let snap = reg.snapshot();
        if !snap.steering.is_empty() || !snap.loras.is_empty() || !snap.loops.is_empty() {
            eprintln!(
                "[barekrnl] active addon registry: {} steering, {} loras, {} loops, ple={}",
                snap.steering.len(),
                snap.loras.len(),
                snap.loops.len(),
                snap.ple.is_some()
            );
        }
        reg.resolve_request_plan(&RequestAddonOverrides::default())?
    };
    if let Some(df_path) = dflash_dir {
        let df_model = std::sync::Arc::new(DFlash2Model::load(sess.rt.api.clone(), &df_path)?);
        eprintln!(
            "[barekrnl] loaded DFlash2 drafter `{}` (layers={}, block={}, tap={})",
            df_path.display(),
            df_model.cfg.num_hidden_layers,
            df_model.cfg.block_size,
            df_model.tap_mode.as_str()
        );
        sess.attach_dflash2(df_model)?;
    }
    Ok(Some(plan))
}

#[cfg(test)]
mod tests {
    use super::{auto_size_ctx_for_budget, check_memory_fit, worst_case_kv_mib};

    #[test]
    fn auto_size_ctx_unlocks_512k_on_bosgame_headroom() {
        // 10 QSA layers * (2*2*256*2 + 128*4 + 128*4/4) = 26,880 bytes/tok.
        let bytes_per_tok = 26_880;
        let max_pos = 1_048_576;
        // ~95 GiB free after model load with 8 streams -> the full 1M sparse context.
        assert_eq!(auto_size_ctx_for_budget(bytes_per_tok, 4, max_pos, 8, Some(95_000)), 1_048_576);
        // ~60 GiB free -> 524K.
        assert_eq!(auto_size_ctx_for_budget(bytes_per_tok, 4, max_pos, 8, Some(60_000)), 524_288);
        // ~40 GiB free -> at least 262K context.
        assert_eq!(auto_size_ctx_for_budget(bytes_per_tok, 4, max_pos, 8, Some(40_000)), 262_144);
        // Low-memory host -> safely clamps to >= 32K.
        assert_eq!(auto_size_ctx_for_budget(bytes_per_tok, 4, max_pos, 8, Some(16_000)), 32_768);
    }

    #[test]
    fn memory_fit_counts_long_and_short_streams() {
        // Production shape: 4 x 262144 + 4 x 32768 tokens at 26,880 bytes/tok.
        assert_eq!(worst_case_kv_mib(26_880, 262_144, 8, 4), 30_240);
        assert_eq!(worst_case_kv_mib(26_880, 262_144, 8, 8), 53_760);
        assert_eq!(worst_case_kv_mib(26_880, 262_144, 8, 99), 53_760);
        assert!(check_memory_fit(30_240, 32_768, 16_384, Some(106_497)).is_ok());
        assert!(check_memory_fit(53_760, 32_768, 16_384, Some(90_000)).is_err());
        // No reserve configured, or RAM unreadable: report only.
        assert!(check_memory_fit(53_760, 32_768, 0, Some(1)).is_ok());
        assert!(check_memory_fit(53_760, 32_768, 16_384, None).is_ok());
    }
}
