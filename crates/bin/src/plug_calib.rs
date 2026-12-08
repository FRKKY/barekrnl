use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub fn read_available_ram_mib() -> Option<usize> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

pub const SCHEMA_VERSION: u32 = 14;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlugCalibration {
    #[serde(default)]
    pub schema_version: u32,
    pub gpu_arch: String,
    pub gpu_cus: u32,
    pub cpu_threads: usize,
    pub model_sig: String,
    pub prefill_chunk_cap: usize,
    pub fast_prefill_min_b: usize,
    pub max_draft_k: usize,
    #[serde(default)]
    pub thinking_draft_k: usize,
    pub conc2_mtp_k: usize,
    pub conc4_mtp_k: usize,
    pub draft_bucket_prior: [f32; 8],
    #[serde(default)]
    pub from_cache: bool,
}

impl PlugCalibration {
    pub fn build_model_sig(
        arch: &str,
        hidden_size: usize,
        num_layers: usize,
        num_experts: usize,
        moe_inter: usize,
        ek2: i32,
        dk2: i32,
        vocab_size: usize,
    ) -> String {
        let arch_s: String = arch
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        format!(
            "{arch_s}_{hidden_size}x{num_layers}_e{num_experts}x{moe_inter}_k{ek2}_{dk2}_v{vocab_size}"
        )
    }

    pub fn derive(
        gpu_arch: &str,
        gpu_cus: u32,
        cpu_threads: usize,
        has_hipblaslt: bool,
        avail_mib: Option<usize>,
        model_sig: String,
        vocab_size: usize,
        verify_ms: &[f32; 9],
        mtp_ms: f32,
    ) -> Self {
        let cu = gpu_cus.max(1);
        let avail = avail_mib.unwrap_or(32_768);
        let prefill_chunk_cap = if avail >= 24_576 && cu >= 32 {
            8_192
        } else if avail >= 12_288 && cu >= 16 {
            8_192
        } else {
            4_096
        };
        let fast_prefill_min_b = if has_hipblaslt { 24 } else { 32 };

        let vocab_log = (vocab_size.max(1024) as f32).ln();
        let temp_scale = (12.0 / vocab_log).clamp(0.45, 1.0);
        const CENTERS: [f32; 8] = [0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0, 14.0];
        let mut draft_bucket_prior = [0.5f32; 8];
        for (i, &c) in CENTERS.iter().enumerate() {
            // Smooth calibrated acceptance prior calibrated per vocabulary log-entropy.
            let logit = (c - 2.3) * 0.42 * temp_scale + 0.15;
            draft_bucket_prior[i] = (1.0 / (1.0 + (-logit).exp())).clamp(0.25, 0.99);
        }

        let p_conc2 = draft_bucket_prior[4].max(0.72);
        let mut conc2_mtp_k = 1usize;
        let mut best_c2_tps = 0.0f32;
        for k in 1..=2usize {
            let m = 2 * (k + 1);
            let cost = verify_ms[m].max(1.0) + 1.20 * mtp_ms * (k as f32);
            let mut exp_acc = 1.0f32;
            let mut pow = p_conc2;
            for _ in 0..k {
                exp_acc += pow;
                pow *= p_conc2;
            }
            let tps = exp_acc / cost;
            if tps > best_c2_tps {
                best_c2_tps = tps;
                conc2_mtp_k = k;
            }
        }
        let conc4_mtp_k = 1usize;

        let best_k_for_p = |p: f32| -> usize {
            let mut best_k = 5usize;
            let mut best_tps = 0.0f32;
            for k in 2..=7usize {
                let m = k + 1;
                let cost = verify_ms[m].max(1.0) + mtp_ms * (k as f32);
                let mut exp_acc = 1.0f32;
                let mut pow = p;
                for _ in 0..k {
                    exp_acc += pow;
                    pow *= p;
                }
                let tps = exp_acc / cost;
                if tps > best_tps {
                    best_tps = tps;
                    best_k = k;
                }
            }
            best_k
        };
        let p_avg = draft_bucket_prior[3].max(0.60);
        let p_think = draft_bucket_prior[5].max(0.84);
        let best_k = best_k_for_p(p_avg);
        let thinking_draft_k = best_k_for_p(p_think).max(best_k);

        Self {
            schema_version: SCHEMA_VERSION,
            gpu_arch: gpu_arch.to_string(),
            gpu_cus,
            cpu_threads: cpu_threads.max(1),
            model_sig,
            prefill_chunk_cap,
            fast_prefill_min_b,
            max_draft_k: best_k,
            thinking_draft_k,
            conc2_mtp_k,
            conc4_mtp_k,
            draft_bucket_prior,
            from_cache: false,
        }
    }

    pub fn cache_path(gpu_arch: &str, model_sig: &str) -> Option<PathBuf> {
        let base = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))?;
        let gpu_s: String = gpu_arch
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        Some(
            base.join("barekrnl")
                .join(format!("plug_calib_{gpu_s}_{model_sig}.json")),
        )
    }

    pub fn load_or_calibrate(
        gpu_arch: &str,
        gpu_cus: u32,
        cpu_threads: usize,
        has_hipblaslt: bool,
        avail_mib: Option<usize>,
        model_sig: String,
        vocab_size: usize,
        verify_ms: &[f32; 9],
        mtp_ms: f32,
    ) -> Self {
        let path = Self::cache_path(gpu_arch, &model_sig);
        if let Some(ref p) = path
            && let Ok(raw) = std::fs::read_to_string(p)
            && let Ok(mut cached) = serde_json::from_str::<Self>(&raw)
            && cached.schema_version == SCHEMA_VERSION
            && cached.thinking_draft_k >= 2
            && cached.gpu_arch == gpu_arch
            && cached.gpu_cus == gpu_cus
            && cached.cpu_threads == cpu_threads.max(1)
            && cached.model_sig == model_sig
        {
            cached.from_cache = true;
            return cached;
        }
        let cal = Self::derive(
            gpu_arch,
            gpu_cus,
            cpu_threads,
            has_hipblaslt,
            avail_mib,
            model_sig,
            vocab_size,
            verify_ms,
            mtp_ms,
        );
        if let Some(ref p) = path
            && let Some(parent) = p.parent()
            && std::fs::create_dir_all(parent).is_ok()
            && let Ok(json) = serde_json::to_string_pretty(&cal)
        {
            let tmp = p.with_extension("tmp");
            if std::fs::write(&tmp, &json).is_ok() {
                let _ = std::fs::rename(&tmp, p);
            }
        }
        cal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_bosgame_values_and_roundtrips_json() {
        let vms = [0.0f32, 26.0, 33.4, 36.2, 39.8, 45.9, 50.1, 52.8, 55.5];
        let cal = PlugCalibration::derive(
            "gfx1151",
            40,
            32,
            true,
            Some(93_000),
            "qwen4_35b_test".to_string(),
            248_320,
            &vms,
            0.9,
        );
        assert_eq!(cal.schema_version, SCHEMA_VERSION);
        assert_eq!(cal.prefill_chunk_cap, 8_192);
        assert_eq!(cal.fast_prefill_min_b, 24);
        assert_eq!(cal.conc2_mtp_k, 2);
        assert!((2..=7).contains(&cal.max_draft_k));
        assert!((4..=7).contains(&cal.thinking_draft_k));
        assert!(cal.draft_bucket_prior[7] > cal.draft_bucket_prior[0]);

        let raw = serde_json::to_string(&cal).unwrap();
        let parsed: PlugCalibration = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed.conc2_mtp_k, cal.conc2_mtp_k);
        assert_eq!(parsed.prefill_chunk_cap, cal.prefill_chunk_cap);
    }

    #[test]
    fn scales_down_on_low_ram_or_high_m6_ratio() {
        let mut vms = [0.0f32, 20.0, 26.0, 30.0, 34.0, 44.0, 52.0, 58.0, 65.0];
        let cal = PlugCalibration::derive(
            "gfx1100",
            12,
            8,
            false,
            Some(6_000),
            "small_test".to_string(),
            32_000,
            &vms,
            0.5,
        );
        assert_eq!(cal.prefill_chunk_cap, 4_096);
        assert_eq!(cal.fast_prefill_min_b, 32);
        assert_eq!(cal.conc2_mtp_k, 1);
        vms[6] = 35.0;
        let cal2 = PlugCalibration::derive(
            "gfx1100",
            12,
            8,
            true,
            Some(16_000),
            "small_test".to_string(),
            32_000,
            &vms,
            0.5,
        );
        assert!(cal2.conc2_mtp_k >= 2);
    }
}
