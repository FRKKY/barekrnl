use crate::qwen4_runner::{AdaptiveConfig, Qwen4Session};
use barekrnl_amd::HipRuntime;
use barekrnl_amd::qwen4_model::{Qwen4GpuModel, Qwen4LoadOptions};
use barekrnl_core::cpu_oracle::kl_divergence;
use barekrnl_decode::Tokenizer;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn eval_config(
    sess: &mut Qwen4Session,
    prompt_ids: &[u32],
    decode_steps: usize,
    cfg: AdaptiveConfig,
) -> Result<(Vec<f32>, Vec<u32>, f64), String> {
    sess.reset_state()?;
    sess.set_adaptive(cfg);
    let mut last = (0u32, 0.0f32);
    for &t in prompt_ids {
        last = sess.forward_token_fast(t)?;
    }
    let logits = sess.download_last_logits()?;
    let mut toks = Vec::with_capacity(decode_steps);
    toks.push(last.0);
    let mut cur = last.0;
    // Warm up HIP Graph capture for this AdaptiveConfig before timing decode_steps.
    cur = sess.forward_token_fast(cur)?.0;
    toks.push(cur);
    let t0 = Instant::now();
    for _ in 2..decode_steps {
        cur = sess.forward_token_fast(cur)?.0;
        toks.push(cur);
    }
    let dt = t0.elapsed().as_secs_f64();
    let tok_s = if dt > 0.0 {
        ((decode_steps.saturating_sub(2)) as f64) / dt
    } else {
        0.0
    };
    Ok((logits, toks, tok_s))
}

pub fn run_calibrate(model_dir: &Path, prompt: &str, hc_q4: bool) -> Result<(), String> {
    let rt = HipRuntime::init(None)?;
    let model = Arc::new(Qwen4GpuModel::load_with_options(
        model_dir,
        rt.clone(),
        Qwen4LoadOptions { hc_q4, load_mtp: false },
    )?);
    let tok = Tokenizer::from_hf_tokenizer_json(&model_dir.join("tokenizer.json"))?;
    let prompt_ids = tok.encode(prompt, true);
    let decode_steps = 18usize;
    let base_f32 = AdaptiveConfig {
        gdn_bf16: false,
        ..AdaptiveConfig::default()
    };
    let mut sess = Qwen4Session::new_with_adaptive(
        rt,
        model,
        prompt_ids.len() + decode_steps + 64,
        base_f32,
    )?;

    let (ref_logits, ref_toks, ref_tok_s) =
        eval_config(&mut sess, &prompt_ids, decode_steps, base_f32)?;
    println!("CALIBRATE_BASELINE (hc_q4={hc_q4}): tok_s={ref_tok_s:.2} top1={}", ref_toks[0]);

    let candidates = [
        AdaptiveConfig { enabled: true, tau: 0.000, k_min: 10, gdn_f16: true, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.010, k_min: 8, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.020, k_min: 8, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.020, k_min: 7, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.030, k_min: 7, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.030, k_min: 6, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.045, k_min: 6, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.060, k_min: 5, gdn_f16: false, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.010, k_min: 8, gdn_f16: true, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.020, k_min: 7, gdn_f16: true, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.030, k_min: 6, gdn_f16: true, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.045, k_min: 6, gdn_f16: true, gdn_bf16: false },
        AdaptiveConfig { enabled: true, tau: 0.060, k_min: 5, gdn_f16: true, gdn_bf16: false },
    ];
    let mut best: Option<(AdaptiveConfig, f32, f64, usize)> = None;
    for cfg in candidates {
        let (logits, toks, tok_s) = eval_config(&mut sess, &prompt_ids, decode_steps, cfg)?;
        let kld = kl_divergence(&ref_logits, &logits);
        let matches = ref_toks.iter().zip(&toks).filter(|(a, b)| a == b).count();
        println!(
            "CALIBRATE_CANDIDATE: tau={:.3} k_min={} gdn_f16={} hc_q4={hc_q4} kld={kld:.6e} greedy={matches}/{decode_steps} tok_s={tok_s:.2}",
            cfg.tau, cfg.k_min, cfg.gdn_f16
        );
        if kld < 5e-4 && best.is_none_or(|b| tok_s > b.2) {
            best = Some((cfg, kld, tok_s, matches));
        }
    }
    if let Some((cfg, kld, tok_s, matches)) = best {
        println!(
            "CALIBRATE_BEST (KLD<5e-4): tau={:.3} k_min={} gdn_f16={} hc_q4={hc_q4} kld={kld:.6e} greedy={matches}/{decode_steps} tok_s={tok_s:.2}",
            cfg.tau, cfg.k_min, cfg.gdn_f16
        );
    } else {
        println!("CALIBRATE_BEST: no candidate passed KLD < 5e-4");
    }
    Ok(())
}
