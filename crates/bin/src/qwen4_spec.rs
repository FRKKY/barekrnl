use crate::qwen4_runner::{AttnState, DenseRingGroup, GdnStateMode, QsaLayerState, Qwen4Session};
use barekrnl_amd::hip_ffi::{
    HipEvent, HipGraphExec, HipStream, HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_STREAM_NON_BLOCKING,
};
use barekrnl_amd::hip_graph::GraphKey;
use barekrnl_amd::qwen4_addons::LoraTarget;
use barekrnl_amd::qwen4_model::{GpuExl3Weight, Qwen4AttnWeights, Qwen4Layer};
use barekrnl_amd::{
    Exl3GemvItem, Exl3LinJob, GpuPptSteerer, HipDevBuf, HipRuntime, MoeBatchJobMeta, SgExpertBases, SgLinJob,
};
use barekrnl_core::mem::uma::UmaSlab;
use barekrnl_core::traits::UnifiedBuffer;
use barekrnl_decode::spec::{SsdL3Drafter, philox4x32_10, u32_to_uniform01};
use barekrnl_decode::{
    GrammarSession, SamplingParams, canonical_probs_sparse, canonical_sample,
    sample_from_sparse_probs,
};
use std::os::raw::c_void;
use std::sync::Arc;
use std::time::Instant;

pub const VERIFY_MAX_M: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
struct LookaheadStateHost {
    base: u64,
    total: u64,
    window: u64,
    progress: u64,
    fetched: u64,
    next: u32,
    active: u32,
    hold: u32,
    pad: u32,
}

static MTP_Q2_TAIL_THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GdnConvCommitDesc {
    pub(crate) conv_hist_active: u64,
    pub(crate) raw_qkv_m: u64,
    pub(crate) c_dim: i32,
    pub(crate) pad: i32,
}

pub(crate) struct DraftPlan {
    pub(crate) tokens: Vec<u32>,
    pub(crate) branch_b_start: usize,
    pub(crate) margin_buckets: Vec<u8>,
}

#[inline]
fn draft_margin_bucket(margin: f32) -> u8 {
    const EDGES: [f32; 7] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
    let mut b = 0u8;
    for &e in &EDGES {
        if margin >= e {
            b += 1;
        } else {
            break;
        }
    }
    b
}

#[derive(Clone, Copy)]
pub(crate) struct DraftCosts {
    pub(crate) verify_ms: [f32; 9],
    pub(crate) mtp_ms: f32,
}

impl DraftCosts {
    pub(crate) fn from_model_scale(cfg: &barekrnl_amd::qwen4_model::Qwen4TextConfig, model: &barekrnl_amd::qwen4_model::Qwen4GpuModel) -> Self {
        let base_ver = [0.0f32, 26.0, 33.4, 36.2, 39.8, 45.9, 50.1, 52.8, 55.5];
        let ek2 = model.layers.first().map_or(8, |l| l.moe.experts_gate.k2) as f32;
        let dk2 = model.layers.first().map_or(12, |l| match &l.attn {
            Qwen4AttnWeights::Gdn { in_proj_qkv, .. } => in_proj_qkv.k2,
            Qwen4AttnWeights::Qsa { q_proj, .. } => q_proj.k2,
        }) as f32;
        let d = cfg.hidden_size as f32;
        let inter = cfg.moe_intermediate_size as f32;
        let per_layer_score = (d * d * dk2.max(4.0) / 16.0)
            + (cfg.num_experts_per_tok as f32) * (d * inter * 3.0 * ek2.max(4.0) / 16.0);
        let active_score = (cfg.num_hidden_layers as f32) * per_layer_score;
        let base_score = 48.0 * ((2560.0 * 2560.0 * 12.0 / 16.0) + 8.0 * (2560.0 * 1024.0 * 3.0 * 8.0 / 16.0));
        let scale = (active_score / base_score).clamp(0.15, 4.0);
        let mut verify_ms = [0.0f32; 9];
        for i in 1..=8 {
            verify_ms[i] = base_ver[i] * scale;
        }
        Self {
            verify_ms,
            mtp_ms: (0.90 * scale).clamp(0.20, 3.0),
        }
    }

    #[inline]
    fn step_ms(&self, drafts: usize) -> f32 {
        self.verify_ms[(drafts + 1).clamp(1, 8)] + self.mtp_ms * (drafts as f32)
    }

    #[inline]
    pub(crate) fn observe_verify(&mut self, proposed: usize, step_verify_ms: f32) {
        let m_used = proposed + 1;
        if (1..=8).contains(&m_used) && step_verify_ms.is_finite() && step_verify_ms > 0.0 {
            let prev = self.verify_ms[m_used];
            self.verify_ms[m_used] = 0.85 * prev + 0.15 * step_verify_ms;
        }
    }

    fn load_from_path(path: &std::path::Path) -> Option<Self> {
        let raw = std::fs::read_to_string(path).ok()?;
        let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
        let arr = val.get("verify_ms")?.as_array()?;
        if arr.len() != 9 {
            return None;
        }
        let mut verify_ms = [0.0f32; 9];
        for (i, v) in arr.iter().enumerate() {
            verify_ms[i] = v.as_f64()? as f32;
        }
        if verify_ms[1] <= 0.0 || !verify_ms[1].is_finite() {
            return None;
        }
        let mtp_ms = val.get("mtp_ms")?.as_f64()? as f32;
        if mtp_ms <= 0.0 || !mtp_ms.is_finite() {
            return None;
        }
        Some(Self { verify_ms, mtp_ms })
    }

    fn save_to_path(&self, path: &std::path::Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let payload = serde_json::json!({
            "verify_ms": self.verify_ms,
            "mtp_ms": self.mtp_ms,
        });
        std::fs::write(path, serde_json::to_string_pretty(&payload)?)
    }
}

fn model_cost_cache_path(
    arch: &str,
    cfg: &barekrnl_amd::qwen4_model::Qwen4TextConfig,
    model: &barekrnl_amd::qwen4_model::Qwen4GpuModel,
) -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))?;
    let arch_sanitized: String = arch
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let ek2 = model.layers.first().map_or(0, |l| l.moe.experts_gate.k2);
    let dk2 = model.layers.first().map_or(0, |l| match &l.attn {
        Qwen4AttnWeights::Gdn { in_proj_qkv, .. } => in_proj_qkv.k2,
        Qwen4AttnWeights::Qsa { q_proj, .. } => q_proj.k2,
    });
    Some(dir.join("barekrnl").join(format!(
        "draft_costs_{}_{}x{}_e{}x{}_k{}_{}.json",
        arch_sanitized,
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.num_experts,
        cfg.moe_intermediate_size,
        ek2,
        dk2,
    )))
}

pub(crate) struct DraftCalibration {
    prior: [f32; 8],
    hits: [f32; 8],
    trials: [f32; 8],
    weight: f32,
    decay: f32,
    all_hits: f32,
    all_trials: f32,
}

impl DraftCalibration {
    pub(crate) fn with_prior(prior: [f32; 8]) -> Self {
        Self {
            prior,
            hits: [0.0; 8],
            trials: [0.0; 8],
            weight: 8.0,
            decay: 0.98,
            all_hits: 0.0,
            all_trials: 0.0,
        }
    }

    #[inline]
    fn p(&self, b: u8) -> f32 {
        let idx = (b as usize).min(7);
        ((self.hits[idx] + self.weight * self.prior[idx]) / (self.trials[idx] + self.weight))
            .clamp(0.02, 0.995)
    }

    #[inline]
    fn mean(&self) -> f32 {
        ((self.all_hits + self.weight * 0.75) / (self.all_trials + self.weight))
            .clamp(0.02, 0.995)
    }

    pub(crate) fn observe(&mut self, buckets: &[u8], proposed: usize, accepted: usize) {
        let limit = proposed.min(accepted + 1).min(buckets.len());
        for (k, &b) in buckets.iter().enumerate().take(limit) {
            let idx = (b as usize).min(7);
            let hit = if k < accepted { 1.0f32 } else { 0.0f32 };
            self.hits[idx] = self.hits[idx] * self.decay + hit;
            self.trials[idx] = self.trials[idx] * self.decay + 1.0;
            self.all_hits = self.all_hits * self.decay + hit;
            self.all_trials = self.all_trials * self.decay + 1.0;
        }
    }
}

struct DraftValue {
    q: f32,
    e: f32,
    drafts: usize,
}

impl Default for DraftValue {
    fn default() -> Self {
        Self {
            q: 1.0,
            e: 1.0,
            drafts: 0,
        }
    }
}

impl DraftValue {
    #[inline]
    fn try_next(&self, c: &DraftCosts, p_next: f32) -> bool {
        self.q * p_next * c.step_ms(self.drafts)
            > self.e * (c.step_ms(self.drafts + 1) - c.step_ms(self.drafts))
    }

    #[inline]
    fn keep(&self, c: &DraftCosts, p: f32) -> bool {
        let extra =
            c.verify_ms[(self.drafts + 2).min(8)] - c.verify_ms[(self.drafts + 1).min(8)];
        self.q * p * c.step_ms(self.drafts) > self.e * extra
    }

    #[inline]
    fn add(&mut self, p: f32) {
        self.q *= p;
        self.e += self.q;
        self.drafts += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn hc_frag_scratch_bytes(hc_lowrank: usize, hc_count: usize) -> usize {
    let max_rows = hc_lowrank + hc_count;
    let max_pad_rows = max_rows.div_ceil(16).div_ceil(3) * 48;
    let part_bytes = (16 * 8 * max_pad_rows * 4 + 255) & !255;
    let thi_bytes = (8 * hc_lowrank * 2 + 255) & !255;
    (part_bytes + 4096 + 2 * thi_bytes).max(256 * 1024)
}

#[allow(clippy::too_many_arguments)]
fn launch_hc_frag_split_gen(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    hc: &barekrnl_amd::qwen4_model::GpuHcMixer,
    frag: &HipDevBuf,
    u_frag_buf: &HipDevBuf,
    h_in_ptr: u64,
    x_out_ptr: u64,
    d: usize,
    l: usize,
    eps: f32,
    m_toks: usize,
    hc_t0: &mut Option<Instant>,
    hc_down_prof: &std::sync::atomic::AtomicU64,
    hc_up_prof: &std::sync::atomic::AtomicU64,
    stream: HipStream,
) -> Result<(), String> {
    let use_hi_only = std::env::var_os("BAREKRNL_NO_HC_MIX_HI").is_none();
    let k_ngr = hc.fn_q8.rows.div_ceil(16).div_ceil(3);
    let k_pad_rows = k_ngr * 48;
    let k_ld = d / 4 + 16;
    let l_tiles = l / 16;
    let part_bytes = ((16 * 8 * k_pad_rows * 4 + 255) & !255) as u64;
    let thi_bytes = ((8 * l * 2 + 255) & !255) as u64;
    let sc_base = sp.hc_w2_scratch.ptr;
    let mut f_frag = frag.ptr;
    let mut f_sc = hc.fn_q8.scales_f16.ptr;
    let mut hp = h_in_ptr;
    let mut sc_part = sc_base;
    let mut sc_pss = sc_base + part_bytes;
    let mut num_rows = hc.fn_q8.rows as i32;
    let mut mi = m_toks as i32;
    let mut di = d as i32;
    let mut li = l as i32;
    let mut dn_args = [
        &mut f_frag as *mut _ as *mut c_void,
        &mut f_sc as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void,
        &mut sc_part as *mut _ as *mut c_void,
        &mut sc_pss as *mut _ as *mut c_void,
        &mut num_rows as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
    ];
    let bw_cfg = if std::env::var_os("BAREKRNL_NO_HC_BW").is_none() {
        match (d, l) {
            (2560, 320) => Some((
                "hc_down_bw_m8_f32",
                112u32,
                656usize,
                2usize,
                "hc_mid_bw_m8_f32",
                "hc_up_bw_m8_f32",
                80u32,
                256u32,
                20usize,
                false,
            )),
            (2048, 256) => Some((
                "hc_down_bw_d2048_m8_f32",
                80u32,
                528usize,
                1usize,
                "hc_mid_bw_d2048_m8_f32",
                "hc_up_bw_d2048_m8_f32",
                128u32,
                128u32,
                16usize,
                true,
            )),
            _ => None,
        }
    } else {
        None
    };

    if let Some((dn_k, dn_grid, bw_k_ld, dn_hi_mult, mid_k, up_k, up_grid, up_bx, bw_l_steps, hi_only_bw)) = bw_cfg {
        let mut dn_args = [
            &mut f_frag as *mut _ as *mut c_void,
            &mut f_sc as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut sc_part as *mut _ as *mut c_void,
            &mut sc_pss as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            dn_k,
            (dn_grid, 1, 1),
            (128, 1, 1),
            (dn_hi_mult * m_toks * bw_k_ld * 2) as u32,
            stream,
            &mut dn_args,
        )?;
        if let Some(t0) = hc_t0.take() {
            session.rt.sync_stream_fast()?;
            hc_down_prof.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            *hc_t0 = Some(Instant::now());
        }
        let mut ip = sp.hc_inj_m.ptr;
        let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
        let mut eps_v = eps;
        let mut u_frag = u_frag_buf.ptr;
        let mut u_sc = hc.up_q8.scales_f16.ptr;
        let mut nf = hc.norm_f16.ptr;
        let mut xo = x_out_ptr;
        let mut sc_inv = sc_pss + 1536;
        let mut sc_thi = sc_inv + 256;
        let mut sc_tlo = if hi_only_bw { 0 } else { sc_thi + thi_bytes };
        let mut mid_args = [
            &mut sc_part as *mut _ as *mut c_void,
            &mut sc_pss as *mut _ as *mut c_void,
            &mut sc_inv as *mut _ as *mut c_void,
            &mut sc_thi as *mut _ as *mut c_void,
            &mut sc_tlo as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps_v as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            mid_k,
            (40, 1, 1),
            (64, 1, 1),
            0,
            stream,
            &mut mid_args,
        )?;
        if let Some(t0) = hc_t0.take() {
            session.rt.sync_stream_fast()?;
            HC_MID_PROF_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            *hc_t0 = Some(Instant::now());
        }
        let mut up_args = [
            &mut u_frag as *mut _ as *mut c_void,
            &mut u_sc as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut sc_inv as *mut _ as *mut c_void,
            &mut sc_thi as *mut _ as *mut c_void,
            &mut sc_tlo as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let up_lds = if hi_only_bw {
            m_toks * (bw_l_steps * 32 + 4 * 17 * 4)
        } else {
            m_toks * (2 * bw_l_steps * 32 + 4 * 33 * 4)
        };
        session.rt.launch_kernel(
            up_k,
            (up_grid, 1, 1),
            (up_bx, 1, 1),
            up_lds as u32,
            stream,
            &mut up_args,
        )?;
        if let Some(t0) = hc_t0.take() {
            session.rt.sync_stream_fast()?;
            hc_up_prof.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return Ok(());
    }

    session.rt.launch_kernel(
        if use_hi_only {
            "hc_down_frag_wmma_hi_gen_m8_f32"
        } else {
            "hc_down_frag_wmma_gen_m8_f32"
        },
        ((k_ngr * 16) as u32, 1, 1),
        (128, 1, 1),
        ((if use_hi_only { 1 } else { 2 }) * m_toks * k_ld * 2) as u32,
        stream,
        &mut dn_args,
    )?;
    if let Some(t0) = hc_t0.take() {
        session.rt.sync_stream_fast()?;
        hc_down_prof.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        *hc_t0 = Some(Instant::now());
    }

    let mut ip = sp.hc_inj_m.ptr;
    let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
    let mut eps_v = eps;
    let mut u_frag = u_frag_buf.ptr;
    let mut u_sc = hc.up_q8.scales_f16.ptr;
    let mut nf = hc.norm_f16.ptr;
    let mut xo = x_out_ptr;
    let use_mid_fuse = d == 2560 && l == 320 && std::env::var_os("BAREKRNL_HC_MID_FUSE").is_some();
    if !use_mid_fuse {
        let mut sc_inv = sc_pss + 1536;
        let mut sc_thi = sc_inv + 256;
        let mut sc_tlo = sc_thi + thi_bytes;
        let mut mid_args = [
            &mut sc_part as *mut _ as *mut c_void,
            &mut sc_pss as *mut _ as *mut c_void,
            &mut sc_inv as *mut _ as *mut c_void,
            &mut sc_thi as *mut _ as *mut c_void,
            &mut sc_tlo as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps_v as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "hc_mid_frag_gen_m8_f32",
            (4, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut mid_args,
        )?;

        let mut up_args = [
            &mut u_frag as *mut _ as *mut c_void,
            &mut u_sc as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut sc_inv as *mut _ as *mut c_void,
            &mut sc_thi as *mut _ as *mut c_void,
            &mut sc_tlo as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            if use_hi_only {
                "hc_up_frag_wmma_hi_gen_m8_f32"
            } else {
                "hc_up_frag_wmma_gen_m8_f32"
            },
            ((d / 16) as u32, 1, 1),
            (256, 1, 1),
            (m_toks * ((if use_hi_only { 1 } else { 2 }) * l_tiles * 32 + 8 * 17 * 4)) as u32,
            stream,
            &mut up_args,
        )?;
    } else {
        let mut mid_up_args = [
            &mut u_frag as *mut _ as *mut c_void,
            &mut u_sc as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut sc_part as *mut _ as *mut c_void,
            &mut sc_pss as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps_v as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "hc_mid_up_frag_wmma_m8_f32",
            (160, 1, 1),
            (256, 1, 1),
            (m_toks * (2 * 20 * 32 + 8 * 17 * 4)) as u32,
            stream,
            &mut mid_up_args,
        )?;
    }
    if let Some(t0) = hc_t0.take() {
        session.rt.sync_stream_fast()?;
        hc_up_prof.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

pub(crate) fn launch_exl3_wmma_m16(
    rt: &HipRuntime,
    w: &GpuExl3Weight,
    xh_f16_ptr: u64,
    y_out_ptr: u64,
    hc_h_ptr: u64,
    hc_inj_ptr: u64,
    m_toks: usize,
    hc_streams: usize,
    stream: HipStream,
) -> Result<(), String> {
    let mut trp = w.trellis.ptr;
    let mut xhp = xh_f16_ptr;
    let mut svp = w.svh.as_ref().map_or(0u64, |b| b.ptr);
    let mut yp = y_out_ptr;
    let mut hcp = hc_h_ptr;
    let mut hcip = hc_inj_ptr;
    let mut mi = m_toks as i32;
    let mut idi = w.in_dim as i32;
    let mut odi = w.out_dim as i32;
    let mut k2i = w.k2 as i32;
    let mut cbi = w.cb_id;
    let mut mode = if w.is_front4x8 {
        2i32
    } else if w.is_front {
        1i32
    } else {
        0i32
    };
    let mut sk = w.split_k as i32;
    let mut hcs = hc_streams as i32;
    let mut args = [
        &mut trp as *mut _ as *mut c_void,
        &mut xhp as *mut _ as *mut c_void,
        &mut svp as *mut _ as *mut c_void,
        &mut yp as *mut _ as *mut c_void,
        &mut hcp as *mut _ as *mut c_void,
        &mut hcip as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void,
        &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void,
        &mut mode as *mut _ as *mut c_void,
        &mut sk as *mut _ as *mut c_void,
        &mut hcs as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "exl3_wmma_m16_f32",
        ((w.out_dim / 128) as u32, 1, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

fn build_batch_ring_group(
    rt: &Arc<barekrnl_amd::HipRuntime>,
    specs: &[(&GpuExl3Weight, u64, u64, u64)], // (weight, x_m, y_m, xh_m)
    hc_target: Option<(u64, u64, usize)>,
    part_m: &HipDevBuf,
    done_m: &HipDevBuf,
) -> Result<Option<DenseRingGroup>, String> {
    if specs.is_empty() {
        return Ok(None);
    }
    let mut jobs = Vec::with_capacity(specs.len());
    let mut items = Vec::new();
    let mut max_xs_words = 0usize;
    let mut part_off = 0usize;
    let mut done_off = 0usize;
    for (j, &(w, x_dev, y_dev, xh_dev)) in specs.iter().enumerate() {
        if !w.is_front4x8 || w.ggml != 0 {
            return Ok(None);
        }
        let sk = w.split_k.max(1);
        let (part, done) = if sk > 1 {
            let pb = VERIFY_MAX_M * sk * w.out_dim * 4;
            let db = VERIFY_MAX_M * (w.out_dim / 128).max(1) * 4;
            if part_off + pb > part_m.bytes || done_off + db > done_m.bytes {
                return Err("batch ring scratch overflow".into());
            }
            let p = part_m.ptr + part_off as u64;
            let dn = done_m.ptr + done_off as u64;
            part_off += pb;
            done_off += db;
            (p, dn)
        } else {
            (0u64, 0u64)
        };
        let (hc_h, hc_inj, hc_streams) =
            hc_target.map_or((0u64, 0u64, 0i32), |(h, inj, s)| (h, inj, s as i32));
        jobs.push(Exl3LinJob {
            tiles: w.trellis.ptr,
            x: x_dev,
            suh: w.suh.as_ref().map_or(0, |b| b.ptr),
            svh: w.svh.as_ref().map_or(0, |b| b.ptr),
            y: y_dev,
            part,
            done,
            hc_h,
            hc_inj,
            z_gate: xh_dev,
            in_dim: w.in_dim as i32,
            out_dim: w.out_dim as i32,
            k2: w.k2 as i32,
            cb_id: w.cb_id,
            split_k: sk as i32,
            hc_streams,
        });
        max_xs_words = max_xs_words.max((w.in_dim / 2) / sk);
        let b_groups = (w.out_dim / 16) / 8;
        for s in 0..sk {
            for g in 0..b_groups {
                items.push(Exl3GemvItem {
                    job: j as u32,
                    s: s as u32,
                    b0: (g * 8) as u32,
                    nb: 8,
                });
            }
        }
    }
    let jobs_dev = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(jobs.as_slice()))?;
    let items_dev = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(items.as_slice()))?;
    jobs_dev.upload(unsafe {
        std::slice::from_raw_parts(
            jobs.as_ptr() as *const u8,
            std::mem::size_of_val(jobs.as_slice()),
        )
    })?;
    items_dev.upload(unsafe {
        std::slice::from_raw_parts(
            items.as_ptr() as *const u8,
            std::mem::size_of_val(items.as_slice()),
        )
    })?;
    let max_k2 = jobs.iter().map(|j| j.k2).max().unwrap_or(0);
    let n_items = items.len() as i32;
    let grid_x = (items.len() as u32).clamp(1, ring_grid_max(rt.isa.cu_count));
    Ok(Some(DenseRingGroup {
        jobs_dev,
        items_dev,
        n_items,
        xs_words: max_xs_words as i32,
        max_k2,
        grid_x,
    }))
}

fn ring_grid_max(cu_count: u32) -> u32 {
    static MAX: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("BAREKRNL_RING_GRID_MAX")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|v| v.max(1))
            .unwrap_or_else(|| (cu_count * 2).max(16))
    })
}

fn moe_sg_grid(cu_count: u32, m_toks: usize) -> u32 {
    if let Some(v) = std::env::var("BAREKRNL_MOE_SG_GRID")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
    {
        return v.clamp(1, (cu_count * 4).max(160));
    }
    let cu = cu_count.max(1);
    if m_toks <= 6 {
        cu * 2
    } else {
        cu * 3
    }
}

pub(crate) fn front8_split_k() -> i32 {
    static SK: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *SK.get_or_init(|| {
        std::env::var("BAREKRNL_FRONT8_SPLITK")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .map(|v| v.clamp(1, 4))
            .unwrap_or(4)
    })
}

fn ssd_min_match() -> usize {
    static MM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MM.get_or_init(|| {
        std::env::var("BAREKRNL_SSD_MIN_MATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.max(1))
            .unwrap_or(2)
    })
}

fn graph_stats_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BAREKRNL_GRAPH_STATS").is_some())
}

fn verify_stage_prof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BAREKRNL_VERIFY_STAGE_PROF").is_some())
}

/// Graph-cache kind for a verify batch. The six flag bits (adaptive 4, verify 8, MTP overlap 16,
/// DFlash taps 32) sit below the base kind so no flag aliases a base-kind bit: with the old
/// `0xB0 | flags` byte, 16 and 32 were already set in `0xB0`, so a graph captured without the
/// DFlash tap kernels was replayed for steps that needed them.
#[inline]
pub(crate) fn verify_graph_kind(tree_mode: bool, flags: u8) -> u16 {
    (if tree_mode { 0xD000 } else { 0xB000 }) | u16::from(flags)
}

#[cfg(test)]
#[test]
fn verify_graph_kind_is_injective() {
    let mut seen = std::collections::HashSet::new();
    for tree in [false, true] {
        for flags in 0u8..64 {
            assert!(seen.insert(verify_graph_kind(tree, flags)));
        }
    }
}

fn dflash_prof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BAREKRNL_DFLASH_PROF").is_some())
}

static DFLASH_PROF_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

static GRAPH_VERIFY_CAPTURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GRAPH_VERIFY_CAPTURE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GRAPH_MTP_CAPTURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static GRAPH_MTP_CAPTURE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HC_PROF_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HC_DOWN_PROF_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HC_MID_PROF_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HC_UP_PROF_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn no_w32_split8_qsa() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("BAREKRNL_NO_W32_SPLIT8_QSA").is_some())
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GdnCohortSlotDesc {
    pub(crate) raw_qkv_m: u64,
    pub(crate) x_m: u64,
    pub(crate) conv_hist_active: u64,
    pub(crate) cur_z_m: u64,
    pub(crate) state_active: u64,
    pub(crate) state_fork: u64,
    pub(crate) pending_bank_base: u64,
    pub(crate) out_m: u64,
    pub(crate) step_meta_opt: u64,
    pub(crate) pos0_arg: i32,
    pub(crate) m_arg: i32,
    pub(crate) pad: [i32; 2],
}

pub(crate) struct BatchedVerifyState {
    pub(crate) tokens_m_uma: UmaSlab,
    pub(crate) h_m: HipDevBuf,
    pub(crate) hc_h_f16_m: HipDevBuf,
    pub(crate) hc_down_m: HipDevBuf,
    pub(crate) hc_ss_m: HipDevBuf,
    pub(crate) hc_inj_m: HipDevBuf,
    pub(crate) hc_t_f16_m: HipDevBuf,
    pub(crate) hc_inv_m: HipDevBuf,
    pub(crate) hc_ctl_m: HipDevBuf,
    pub(crate) hc_w2_scratch: HipDevBuf,
    pub(crate) x_m: HipDevBuf,
    pub(crate) _y_m: HipDevBuf,

    pub(crate) ple_hist_trial: HipDevBuf,
    pub(crate) ple_e_m_uma: UmaSlab,
    pub(crate) ple_k_m: HipDevBuf,
    pub(crate) ple_v_m: HipDevBuf,
    pub(crate) ple_u_m: HipDevBuf,
    pub(crate) ple_n_m: HipDevBuf,

    pub(crate) xh_qkv_m: HipDevBuf,
    pub(crate) xh_z_m: HipDevBuf,
    pub(crate) xh_q_m: HipDevBuf,
    pub(crate) xh_k_m: HipDevBuf,
    pub(crate) xh_v_m: HipDevBuf,
    pub(crate) xh_idx_m: HipDevBuf,
    pub(crate) xh_out_m: HipDevBuf,
    pub(crate) xh_lm_m: HipDevBuf,

    pub(crate) qkv_raw_m_layers: Vec<HipDevBuf>,
    pub(crate) qkv_conv_m_layers: Vec<HipDevBuf>,
    pub(crate) ab_part_m_layers: Vec<HipDevBuf>,
    pub(crate) qkv_bank_stride: usize,
    pub(crate) ab_bank_stride: usize,
    pub(crate) gdn_states_trial: Vec<HipDevBuf>,
    pub(crate) gdn_pending_fused_layers: Vec<HipDevBuf>,

    pub(crate) z_m: HipDevBuf,
    pub(crate) q_proj_m: HipDevBuf,
    pub(crate) q_split_m: HipDevBuf,
    pub(crate) q_gate_m: HipDevBuf,
    pub(crate) k_raw_m: HipDevBuf,
    pub(crate) v_raw_m: HipDevBuf,
    pub(crate) idx_qk_m: HipDevBuf,
    pub(crate) idx_q_m: HipDevBuf,
    pub(crate) attn_out_m: HipDevBuf,
    pub(crate) logits_m: HipDevBuf,
    pub(crate) argmax_part_vals_m: HipDevBuf,
    pub(crate) argmax_part_ids_m: HipDevBuf,
    pub(crate) mtp_argmax_part_v2: HipDevBuf,
    pub(crate) mtp_argmax_part_i2: HipDevBuf,

    pub(crate) _ring_part_m: HipDevBuf,
    pub(crate) _ring_done_m: HipDevBuf,
    pub(crate) layer_ring_in_m: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_qkv_m: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_z_m: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_out_m: Vec<Option<DenseRingGroup>>,
    pub(crate) async_head_x_m: HipDevBuf,
    pub(crate) _async_head_part_m: HipDevBuf,
    pub(crate) _async_head_done_m: HipDevBuf,
    pub(crate) async_head_ring_m: Option<DenseRingGroup>,
    pub(crate) mtp_h_work_m: HipDevBuf,
    pub(crate) ev_head_in: HipEvent,
    pub(crate) ev_head_done: HipEvent,
    pub(crate) lm_head_ring_m: Option<DenseRingGroup>,

    pub(crate) router_logits_m: HipDevBuf,
    pub(crate) expert_ids_m: HipDevBuf,
    pub(crate) expert_weights_m: HipDevBuf,
    pub(crate) shared_weight_m: HipDevBuf,
    pub(crate) active_k_m: HipDevBuf,
    pub(crate) moe_metas_m: HipDevBuf,
    pub(crate) moe_tok_slot_map: HipDevBuf,
    pub(crate) moe_counts_m: HipDevBuf,
    pub(crate) sg_gu_m: HipDevBuf,
    pub(crate) sg_dn_m: HipDevBuf,
    pub(crate) sg_ctl_m: HipDevBuf,
    pub(crate) moe_xh_m: HipDevBuf,
    pub(crate) moe_up_xh_m: HipDevBuf,
    pub(crate) moe_mid_xh_m: HipDevBuf,
    pub(crate) moe_gate_part_m: HipDevBuf,
    pub(crate) moe_up_part_m: HipDevBuf,
    pub(crate) moe_down_part_m: HipDevBuf,

    pub(crate) batch_meta_uma: UmaSlab, // [pos0, m_toks, pending_gdn_n, ...]
    pub(crate) cohort_meta_uma: UmaSlab, // per-slot 8x i32 meta for graphed cohort decode
    pub(crate) cohort_gdn_descs_uma: UmaSlab, // per-(gdn_layer, slot) GdnCohortSlotDesc
    pub(crate) draft_tokens_uma: UmaSlab,
    pub(crate) acc_tokens_uma: UmaSlab,
    pub(crate) acc_len_uma: UmaSlab,
    pub(crate) qsa_scores_scratch: HipDevBuf,
    pub(crate) qsa_split_scratch: HipDevBuf,
    pub(crate) qsa_kv_f16: bool,
    pub(crate) gdn_conv_commit_descs: HipDevBuf,
    pub(crate) mtp_warmed_pos: usize,
    pub(crate) state_bank: usize, // unused for GDN/PLE (single bank), kept for ABI/reset
    pub(crate) gdn_io_bank: usize, // 0 or 1 ping-pong for qkv_conv_m_layers / ab_part_m_layers
    pub(crate) pending_gdn_n: usize,
    pub(crate) pending_gdn_start: usize,
    pub(crate) pending_gdn_slot_off: usize,
    pub(crate) pending_gdn_fused: bool,
    pub(crate) last_batch_fused_gdn: bool,

    // Optional native MTP drafter state (1 QSA + MoE layer)
    pub(crate) mtp_qsa_state: Option<QsaLayerState>,
    pub(crate) mtp_ring_in: Option<DenseRingGroup>,
    pub(crate) mtp_ring_out: Option<DenseRingGroup>,
    pub(crate) mtp_sg_bases: Option<HipDevBuf>,
    pub(crate) mtp_e_norm: Option<HipDevBuf>,
    pub(crate) mtp_h_norm: Option<HipDevBuf>,
    pub(crate) mtp_xh_emb: Option<HipDevBuf>,
    pub(crate) mtp_xh_hid: Option<HipDevBuf>,
    pub(crate) mtp_e_proj: Option<HipDevBuf>,
    pub(crate) mtp_h_proj: Option<HipDevBuf>,
    pub(crate) mtp_front8_part: Option<HipDevBuf>,
    pub(crate) mtp_h_trunk_last: HipDevBuf,
    pub(crate) mtp_h_feed_buf: HipDevBuf,
    pub(crate) mtp_pending_h_buf: HipDevBuf,
    pub(crate) mtp_pending_tokens: Vec<u32>,
    pub(crate) mtp_pending_base_pos: usize,
    pub(crate) mtp_meta_uma: UmaSlab, // [mtp_pos, tok_id]
    pub(crate) mtp_sync_tokens_uma: UmaSlab,
    pub(crate) mtp_pos: usize,
    pub(crate) mtp_lm_q2_data: Option<HipDevBuf>,
    pub(crate) mtp_lm_q2_sc: Option<HipDevBuf>,
    pub(crate) dflash_lm_q4_data: Option<HipDevBuf>,
    pub(crate) dflash_lm_q4_sc: Option<HipDevBuf>,
    pub(crate) mtp_rescore_top8: HipDevBuf,
    pub(crate) dflash_aux_m: HipDevBuf,
    pub(crate) dflash_batch2_ws: Option<barekrnl_amd::qwen4_dflash::DFlashBatchWorkspace>,
    pub(crate) lookahead_rt: Arc<HipRuntime>,
    pub(crate) lookahead_state: Option<HipDevBuf>,
    pub(crate) lookahead_stream: Option<HipStream>,
    pub(crate) lookahead_ready_ev: Option<HipEvent>,
    pub(crate) lookahead_done_ev: Option<HipEvent>,
    pub(crate) lookahead_epoch: std::cell::Cell<u32>,
    pub(crate) draft_costs: DraftCosts,
    pub(crate) draft_costs_cache_path: Option<std::path::PathBuf>,
    pub(crate) draft_costs_calibrated: bool,
}

impl BatchedVerifyState {
    pub(crate) fn alloc(session: &Qwen4Session) -> Result<Self, String> {
        let rt = &session.rt;
        let model = &session.model;
        let cfg = &model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let qk_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        let v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let qkv_dim = 2 * qk_dim + v_dim;
        let q_out_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_out_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let moe_inter = cfg.moe_intermediate_size;
        let top_k = cfg.num_experts_per_tok;

        let m = VERIFY_MAX_M;
        let h_m = HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?;
        let hc_h_f16_m = HipDevBuf::alloc(rt.api.clone(), m * w_dim * 2)?;
        let hc_down_m = HipDevBuf::alloc(rt.api.clone(), m * (cfg.hc_lowrank + s) * s * 4)?;
        let hc_ss_m = HipDevBuf::alloc(rt.api.clone(), m * s * 4)?;
        let hc_inj_m = HipDevBuf::alloc(rt.api.clone(), m * s * 4)?;
        let hc_t_f16_m = HipDevBuf::alloc(rt.api.clone(), m * cfg.hc_lowrank * 2)?;
        let hc_inv_m = HipDevBuf::alloc(rt.api.clone(), m * s * 4)?;
        let hc_ctl_m = HipDevBuf::alloc(rt.api.clone(), 16 * 4)?;
        hc_ctl_m.zero()?;
        let hc_w2_scratch = HipDevBuf::alloc(
            rt.api.clone(),
            hc_frag_scratch_bytes(cfg.hc_lowrank, cfg.hc_count),
        )?;
        hc_w2_scratch.zero()?;
        let x_m = HipDevBuf::alloc(rt.api.clone(), m * d * 4)?;
        let y_m = HipDevBuf::alloc(rt.api.clone(), m * d * 4)?;

        let ple_hist_trial = HipDevBuf::alloc(rt.api.clone(), session.ple_hist.bytes)?;
        let ple_e_m_uma = rt.alloc_mapped_uma_slab((m * d * 4).max(256))?;
        let ple_k_m = HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?;
        let ple_v_m = HipDevBuf::alloc(rt.api.clone(), m * d * 4)?;
        let ple_u_m = HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?;
        let ple_n_m = HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?;

        let xh_qkv_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;
        let xh_z_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;
        let xh_q_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;
        let xh_k_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;
        let xh_v_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;
        let xh_idx_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;
        let xh_out_m = HipDevBuf::alloc(rt.api.clone(), m * v_dim.max(q_out_dim) * 2)?;
        let xh_lm_m = HipDevBuf::alloc(rt.api.clone(), m * d * 2)?;

        let qkv_bank_stride = m * qkv_dim;
        let ab_bank_stride = m * 8 * 2 * cfg.linear_num_value_heads;
        let mut qkv_raw_m_layers = Vec::new();
        let mut qkv_conv_m_layers = Vec::new();
        let mut ab_part_m_layers = Vec::new();
        let mut gdn_states_trial = Vec::new();
        let mut gdn_pending_fused_layers = Vec::new();
        for st in &session.attn_states {
            if let AttnState::Gdn(g) = st {
                qkv_raw_m_layers.push(HipDevBuf::alloc(rt.api.clone(), qkv_bank_stride * 4)?);
                qkv_conv_m_layers.push(HipDevBuf::alloc(rt.api.clone(), 2 * qkv_bank_stride * 4)?);
                ab_part_m_layers.push(HipDevBuf::alloc(
                    rt.api.clone(),
                    2 * ab_bank_stride * 4,
                )?);
                gdn_states_trial.push(HipDevBuf::alloc(rt.api.clone(), g.state.bytes)?);
                gdn_pending_fused_layers.push(HipDevBuf::alloc(
                    rt.api.clone(),
                    2 * 8 * cfg.linear_num_value_heads * 260 * 4,
                )?);
            }
        }

        let z_m = HipDevBuf::alloc(rt.api.clone(), m * v_dim * 4)?;
        let q_proj_m = HipDevBuf::alloc(rt.api.clone(), m * q_out_dim * 2 * 4)?;
        let q_split_m = HipDevBuf::alloc(rt.api.clone(), m * q_out_dim * 4)?;
        let q_gate_m = HipDevBuf::alloc(rt.api.clone(), m * q_out_dim * 4)?;
        let k_raw_m = HipDevBuf::alloc(rt.api.clone(), m * kv_out_dim * 4)?;
        let v_raw_m = HipDevBuf::alloc(rt.api.clone(), m * kv_out_dim * 4)?;
        let idx_qk_m = HipDevBuf::alloc(rt.api.clone(), m * idx_qk_dim * 4)?;
        let idx_q_m = HipDevBuf::alloc(rt.api.clone(), m * idx_q_dim * 4)?;
        let attn_out_m = HipDevBuf::alloc(rt.api.clone(), m * v_dim.max(q_out_dim) * 4)?;
        let logits_m = HipDevBuf::alloc(rt.api.clone(), m * cfg.vocab_size * 4)?;
        let argmax_part_vals_m = HipDevBuf::alloc(rt.api.clone(), m * 128 * 4)?;
        let argmax_part_ids_m = HipDevBuf::alloc(rt.api.clone(), m * 128 * 4)?;
        let mtp_argmax_part_v2 = HipDevBuf::alloc(rt.api.clone(), 128 * 4)?;
        let mtp_argmax_part_i2 = HipDevBuf::alloc(rt.api.clone(), 128 * 4)?;

        let ring_part_m = HipDevBuf::alloc(
            rt.api.clone(),
            m * 8 * (q_out_dim * 2 + 2 * kv_out_dim + idx_qk_dim + cfg.vocab_size).max(16384) * 4,
        )?;
        let ring_done_m = HipDevBuf::alloc(rt.api.clone(), m * 4096 * 4)?;
        ring_done_m.zero()?;

        let mut layer_ring_in_m = Vec::with_capacity(model.layers.len());
        let mut layer_ring_qkv_m = Vec::with_capacity(model.layers.len());
        let mut layer_ring_z_m = Vec::with_capacity(model.layers.len());
        let mut layer_ring_out_m = Vec::with_capacity(model.layers.len());
        let mut gdn_idx = 0usize;
        for layer in &model.layers {
            match &layer.attn {
                Qwen4AttnWeights::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                    ..
                } => {
                    layer_ring_in_m.push(build_batch_ring_group(
                        rt,
                        &[
                            (
                                in_proj_qkv,
                                x_m.ptr,
                                qkv_raw_m_layers[gdn_idx].ptr,
                                xh_qkv_m.ptr,
                            ),
                            (in_proj_z, x_m.ptr, z_m.ptr, xh_z_m.ptr),
                        ],
                        None,
                        &ring_part_m,
                        &ring_done_m,
                    )?);
                    layer_ring_qkv_m.push(build_batch_ring_group(
                        rt,
                        &[(
                            in_proj_qkv,
                            x_m.ptr,
                            qkv_raw_m_layers[gdn_idx].ptr,
                            xh_qkv_m.ptr,
                        )],
                        None,
                        &ring_part_m,
                        &ring_done_m,
                    )?);
                    layer_ring_z_m.push(build_batch_ring_group(
                        rt,
                        &[(in_proj_z, x_m.ptr, z_m.ptr, xh_z_m.ptr)],
                        None,
                        &ring_part_m,
                        &ring_done_m,
                    )?);
                    layer_ring_out_m.push(build_batch_ring_group(
                        rt,
                        &[(out_proj, attn_out_m.ptr, y_m.ptr, xh_out_m.ptr)],
                        Some((h_m.ptr, hc_inj_m.ptr, s)),
                        &ring_part_m,
                        &ring_done_m,
                    )?);
                    gdn_idx += 1;
                }
                Qwen4AttnWeights::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    indexer_qk_proj,
                    o_proj,
                    ..
                } => {
                    layer_ring_in_m.push(build_batch_ring_group(
                        rt,
                        &[
                            (q_proj, x_m.ptr, q_proj_m.ptr, xh_q_m.ptr),
                            (k_proj, x_m.ptr, k_raw_m.ptr, xh_k_m.ptr),
                            (v_proj, x_m.ptr, v_raw_m.ptr, xh_v_m.ptr),
                            (indexer_qk_proj, x_m.ptr, idx_qk_m.ptr, xh_idx_m.ptr),
                        ],
                        None,
                        &ring_part_m,
                        &ring_done_m,
                    )?);
                    layer_ring_qkv_m.push(None);
                    layer_ring_z_m.push(None);
                    layer_ring_out_m.push(build_batch_ring_group(
                        rt,
                        &[(o_proj, attn_out_m.ptr, y_m.ptr, xh_out_m.ptr)],
                        Some((h_m.ptr, hc_inj_m.ptr, s)),
                        &ring_part_m,
                        &ring_done_m,
                    )?);
                }
            }
        }
        let async_head_x_m = HipDevBuf::alloc(rt.api.clone(), m * d * 4)?;
        let async_head_part_m = HipDevBuf::alloc(
            rt.api.clone(),
            if model.lm_head.split_k > 1 {
                m * 8 * cfg.vocab_size.max(16384) * 4
            } else {
                4096
            },
        )?;
        let async_head_done_m = HipDevBuf::alloc(
            rt.api.clone(),
            if model.lm_head.split_k > 1 { m * 4096 * 4 } else { 4096 },
        )?;
        async_head_done_m.zero()?;
        let async_head_ring_m = build_batch_ring_group(
            rt,
            &[(&model.lm_head, async_head_x_m.ptr, logits_m.ptr, xh_lm_m.ptr)],
            None,
            &async_head_part_m,
            &async_head_done_m,
        )?;
        let mtp_h_work_m = HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?;
        let ev_head_in = rt.create_event()?;
        let ev_head_done = match rt.create_event() {
            Ok(ev) => ev,
            Err(e) => {
                unsafe {
                    rt.destroy_event(ev_head_in);
                }
                return Err(e);
            }
        };
        let lm_head_ring_m = build_batch_ring_group(
            rt,
            &[(&model.lm_head, x_m.ptr, logits_m.ptr, xh_lm_m.ptr)],
            None,
            &ring_part_m,
            &ring_done_m,
        )?;

        let max_jobs = m * top_k + 4;
        let max_job_rows = max_jobs * 8;
        let router_logits_m = HipDevBuf::alloc(rt.api.clone(), m * 4 * (cfg.num_experts + 1) * 4)?;
        let expert_ids_m = HipDevBuf::alloc(rt.api.clone(), m * top_k * 4)?;
        let expert_weights_m = HipDevBuf::alloc(rt.api.clone(), m * top_k * 4)?;
        let shared_weight_m = HipDevBuf::alloc(rt.api.clone(), m * 4)?;
        let active_k_m = HipDevBuf::alloc(rt.api.clone(), m * 4)?;
        let moe_metas_m = HipDevBuf::alloc(
            rt.api.clone(),
            max_jobs * std::mem::size_of::<MoeBatchJobMeta>(),
        )?;
        let moe_tok_slot_map = HipDevBuf::alloc(rt.api.clone(), m * (top_k + 1) * 4)?;
        let moe_counts_m = HipDevBuf::alloc(rt.api.clone(), 16)?;
        let sg_gu_m = HipDevBuf::alloc(
            rt.api.clone(),
            2 * max_jobs * std::mem::size_of::<SgLinJob>(),
        )?;
        let sg_dn_m = HipDevBuf::alloc(rt.api.clone(), max_jobs * std::mem::size_of::<SgLinJob>())?;
        let sg_ctl_m = HipDevBuf::alloc(rt.api.clone(), (2 + 16 * max_jobs) * 4)?;
        sg_ctl_m.zero()?;
        let moe_xh_m = HipDevBuf::alloc(rt.api.clone(), max_job_rows * d * 2)?;
        let moe_up_xh_m = HipDevBuf::alloc(rt.api.clone(), max_job_rows * d * 2)?;
        let moe_mid_xh_m = HipDevBuf::alloc(rt.api.clone(), max_job_rows * moe_inter * 2)?;
        let moe_gate_part_m = HipDevBuf::alloc(rt.api.clone(), max_job_rows * moe_inter * 4)?;
        let moe_up_part_m = HipDevBuf::alloc(rt.api.clone(), max_job_rows * moe_inter * 4)?;
        let moe_down_part_m = HipDevBuf::alloc(rt.api.clone(), max_job_rows * d * 4)?;

        let acc_tokens_uma = rt.alloc_mapped_uma_slab((m + 1) * 4)?;
        let acc_len_uma = rt.alloc_mapped_uma_slab(16)?;

        let (
            mtp_qsa_state,
            mtp_ring_in,
            mtp_ring_out,
            mtp_sg_bases,
            mtp_e_norm,
            mtp_h_norm,
            mtp_xh_emb,
            mtp_xh_hid,
            mtp_e_proj,
            mtp_h_proj,
            mtp_front8_part,
        ) = if let Some(ref mtp) = model.mtp {
            let qst = QsaLayerState::alloc(
                rt,
                cfg,
                session.kv_init_cap,
                session.qsa_kv_f16,
                m,
            )?;
            let (rin, rout) = match &mtp.layer.attn {
                Qwen4AttnWeights::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    indexer_qk_proj,
                    o_proj,
                    ..
                } => (
                    build_batch_ring_group(
                        rt,
                        &[
                            (q_proj, x_m.ptr, q_proj_m.ptr, xh_q_m.ptr),
                            (k_proj, x_m.ptr, k_raw_m.ptr, xh_k_m.ptr),
                            (v_proj, x_m.ptr, v_raw_m.ptr, xh_v_m.ptr),
                            (indexer_qk_proj, x_m.ptr, idx_qk_m.ptr, xh_idx_m.ptr),
                        ],
                        None,
                        &ring_part_m,
                        &ring_done_m,
                    )?,
                    build_batch_ring_group(
                        rt,
                        &[(o_proj, attn_out_m.ptr, y_m.ptr, xh_out_m.ptr)],
                        Some((h_m.ptr, hc_inj_m.ptr, s)),
                        &ring_part_m,
                        &ring_done_m,
                    )?,
                ),
                _ => (None, None),
            };
            let moe = &mtp.layer.moe;
            let bases = SgExpertBases {
                g_tr: moe.experts_gate.trellis.ptr,
                g_suh: moe.experts_gate.suh.ptr,
                g_svh: moe.experts_gate.svh.ptr,
                g_tr_stride: moe.experts_gate.trellis_stride_bytes as u64,
                g_suh_stride: moe.experts_gate.suh_stride_bytes as u64,
                g_svh_stride: moe.experts_gate.svh_stride_bytes as u64,
                u_tr: moe.experts_up.trellis.ptr,
                u_suh: moe.experts_up.suh.ptr,
                u_svh: moe.experts_up.svh.ptr,
                u_tr_stride: moe.experts_up.trellis_stride_bytes as u64,
                u_suh_stride: moe.experts_up.suh_stride_bytes as u64,
                u_svh_stride: moe.experts_up.svh_stride_bytes as u64,
                d_tr: moe.experts_down.trellis.ptr,
                d_suh: moe.experts_down.suh.ptr,
                d_svh: moe.experts_down.svh.ptr,
                d_tr_stride: moe.experts_down.trellis_stride_bytes as u64,
                d_suh_stride: moe.experts_down.suh_stride_bytes as u64,
                d_svh_stride: moe.experts_down.svh_stride_bytes as u64,
                top_k: top_k as i32,
                pad: 0,
            };
            let b_dev = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of::<SgExpertBases>())?;
            b_dev.upload(unsafe {
                std::slice::from_raw_parts(
                    &bases as *const _ as *const u8,
                    std::mem::size_of::<SgExpertBases>(),
                )
            })?;
            (
                Some(qst),
                rin,
                rout,
                Some(b_dev),
                Some(HipDevBuf::alloc(rt.api.clone(), m * d * 4)?),
                Some(HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?),
                Some(HipDevBuf::alloc(rt.api.clone(), m * d * 2)?),
                Some(HipDevBuf::alloc(rt.api.clone(), m * s * d * 2)?),
                Some(HipDevBuf::alloc(rt.api.clone(), m * d * 4)?),
                Some(HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?),
                Some(HipDevBuf::alloc(rt.api.clone(), 4 * m * w_dim * 4)?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None, None)
        };

        let (mtp_lm_q2_data, mtp_lm_q2_sc) =
            if std::env::var_os("BAREKRNL_MTP_NO_Q2_HEAD").is_none()
                && model.lm_head.ggml == 0
                && model.lm_head.in_dim.is_multiple_of(128)
                && model.lm_head.out_dim.is_multiple_of(128)
            {
            let lm = &model.lm_head;
            let q2 = HipDevBuf::alloc(rt.api.clone(), lm.out_dim * (lm.in_dim / 16) * 4)?;
            let sc = HipDevBuf::alloc(rt.api.clone(), lm.out_dim * (lm.in_dim / 128) * 2)?;
            let mut tr = lm.trellis.ptr;
            let mut sv = lm.svh.as_ref().map_or(0, |b| b.ptr);
            let mut dq = q2.ptr;
            let mut ds = sc.ptr;
            let mut id = lm.in_dim as i32;
            let mut od = lm.out_dim as i32;
            let mut k2 = lm.k2 as i32;
            let mut cbi = lm.cb_id;
            let mut mode = if lm.is_front4x8 {
                2i32
            } else if lm.is_front {
                1i32
            } else {
                0i32
            };
            let mut sk = lm.split_k.max(1) as i32;
            let mut args = [
                &mut tr as *mut _ as *mut c_void,
                &mut sv as *mut _ as *mut c_void,
                &mut dq as *mut _ as *mut c_void,
                &mut ds as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut k2 as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut mode as *mut _ as *mut c_void,
                &mut sk as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "exl3_lm_head_to_q2_128_k",
                ((lm.out_dim / 128) as u32, (lm.in_dim / 128) as u32, 1),
                (256, 1, 1),
                0,
                rt.stream,
                &mut args,
            )?;
            rt.sync_stream_fast()?;
            (Some(q2), Some(sc))
        } else {
            (None, None)
        };

        let (dflash_lm_q4_data, dflash_lm_q4_sc) =
            if session.dflash_model.is_some()
                && model.lm_head.ggml == 0
                && std::env::var_os("BAREKRNL_NO_DFLASH_Q4_HEAD").is_none()
                && model.lm_head.in_dim.is_multiple_of(128)
                && model.lm_head.out_dim.is_multiple_of(128)
            {
                let lm = &model.lm_head;
                let q4 = HipDevBuf::alloc(rt.api.clone(), lm.out_dim * (lm.in_dim / 2))?;
                let sc = HipDevBuf::alloc(rt.api.clone(), lm.out_dim * (lm.in_dim / 64) * 2)?;
                let mut tr = lm.trellis.ptr;
                let mut sv = lm.svh.as_ref().map_or(0, |b| b.ptr);
                let mut dq = q4.ptr;
                let mut ds = sc.ptr;
                let mut id = lm.in_dim as i32;
                let mut od = lm.out_dim as i32;
                let mut k2 = lm.k2 as i32;
                let mut cbi = lm.cb_id;
                let mut mode = if lm.is_front4x8 {
                    2i32
                } else if lm.is_front {
                    1i32
                } else {
                    0i32
                };
                let mut sk = lm.split_k.max(1) as i32;
                let mut args = [
                    &mut tr as *mut _ as *mut c_void,
                    &mut sv as *mut _ as *mut c_void,
                    &mut dq as *mut _ as *mut c_void,
                    &mut ds as *mut _ as *mut c_void,
                    &mut id as *mut _ as *mut c_void,
                    &mut od as *mut _ as *mut c_void,
                    &mut k2 as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut mode as *mut _ as *mut c_void,
                    &mut sk as *mut _ as *mut c_void,
                ];
                rt.launch_kernel(
                    "exl3_lm_head_to_q4_64_k",
                    ((lm.out_dim / 128) as u32, (lm.in_dim / 128) as u32, 1),
                    (256, 1, 1),
                    0,
                    rt.stream,
                    &mut args,
                )?;
                rt.sync_stream_fast()?;
                (Some(q4), Some(sc))
            } else {
                (None, None)
            };

        let (lookahead_state, lookahead_stream, lookahead_ready_ev, lookahead_done_ev) =
            if model.static_bytes > 0
                && model.arena.svm_identity_verified()
                && std::env::var_os("BAREKRNL_LOOKAHEAD").is_some()
                && std::env::var_os("BAREKRNL_NO_LOOKAHEAD").is_none()
            {
                let la_buf = HipDevBuf::alloc(
                    rt.api.clone(),
                    std::mem::size_of::<LookaheadStateHost>(),
                )?;
                let host_state = LookaheadStateHost {
                    base: model.static_base,
                    total: model.static_bytes as u64,
                    window: 0,
                    progress: 0,
                    fetched: 0,
                    next: 0,
                    active: 0,
                    hold: 0,
                    pad: 0,
                };
                la_buf.upload(unsafe {
                    std::slice::from_raw_parts(
                        &host_state as *const _ as *const u8,
                        std::mem::size_of::<LookaheadStateHost>(),
                    )
                })?;
                let mut s_arg = la_buf.ptr;
                let mut init_args = [&mut s_arg as *mut _ as *mut c_void];
                rt.launch_kernel(
                    "lookahead_init_k",
                    (1, 1, 1),
                    (1, 1, 1),
                    0,
                    rt.stream,
                    &mut init_args,
                )?;
                rt.sync_stream_fast()?;
                let mut la_stream: HipStream = std::ptr::null_mut();
                rt.api.check(
                    unsafe {
                        (rt.api.hip_stream_create_with_priority)(
                            &mut la_stream,
                            HIP_STREAM_NON_BLOCKING,
                            0,
                        )
                    },
                    "hipStreamCreateWithPriority(lookahead)",
                )?;
                let ready_ev = match rt.create_event() {
                    Ok(ev) => ev,
                    Err(e) => {
                        unsafe {
                            (rt.api.hip_stream_destroy)(la_stream);
                        }
                        return Err(e);
                    }
                };
                let done_ev = match rt.create_event() {
                    Ok(ev) => ev,
                    Err(e) => {
                        unsafe {
                            rt.destroy_event(ready_ev);
                            (rt.api.hip_stream_destroy)(la_stream);
                        }
                        return Err(e);
                    }
                };
                (Some(la_buf), Some(la_stream), Some(ready_ev), Some(done_ev))
            } else {
                (None, None, None, None)
            };

        let dflash_batch2_ws = if let Some(ref df_model) = session.dflash_model {
            Some(barekrnl_amd::qwen4_dflash::DFlashBatchWorkspace::alloc(rt, df_model)?)
        } else {
            None
        };
        Ok(Self {
            tokens_m_uma: rt.alloc_mapped_uma_slab(256)?,
            h_m,
            hc_h_f16_m,
            hc_down_m,
            hc_ss_m,
            hc_inj_m,
            hc_t_f16_m,
            hc_inv_m,
            hc_ctl_m,
            hc_w2_scratch,
            x_m,
            _y_m: y_m,
            ple_hist_trial,
            ple_e_m_uma,
            ple_k_m,
            ple_v_m,
            ple_u_m,
            ple_n_m,
            xh_qkv_m,
            xh_z_m,
            xh_q_m,
            xh_k_m,
            xh_v_m,
            xh_idx_m,
            xh_out_m,
            xh_lm_m,
            qkv_raw_m_layers,
            qkv_conv_m_layers,
            ab_part_m_layers,
            qkv_bank_stride,
            ab_bank_stride,
            gdn_states_trial,
            gdn_pending_fused_layers,
            z_m,
            q_proj_m,
            q_split_m,
            q_gate_m,
            k_raw_m,
            v_raw_m,
            idx_qk_m,
            idx_q_m,
            attn_out_m,
            logits_m,
            argmax_part_vals_m,
            argmax_part_ids_m,
            mtp_argmax_part_v2,
            mtp_argmax_part_i2,
            _ring_part_m: ring_part_m,
            _ring_done_m: ring_done_m,
            layer_ring_in_m,
            layer_ring_qkv_m,
            layer_ring_z_m,
            layer_ring_out_m,
            async_head_x_m,
            _async_head_part_m: async_head_part_m,
            _async_head_done_m: async_head_done_m,
            async_head_ring_m,
            mtp_h_work_m,
            ev_head_in,
            ev_head_done,
            lm_head_ring_m,
            router_logits_m,
            expert_ids_m,
            expert_weights_m,
            shared_weight_m,
            active_k_m,
            moe_metas_m,
            moe_tok_slot_map,
            moe_counts_m,
            sg_gu_m,
            sg_dn_m,
            sg_ctl_m,
            moe_xh_m,
            moe_up_xh_m,
            moe_mid_xh_m,
            moe_gate_part_m,
            moe_up_part_m,
            moe_down_part_m,
            batch_meta_uma: rt.alloc_mapped_uma_slab(256)?,
            cohort_meta_uma: rt.alloc_mapped_uma_slab(crate::qwen4_cohort::MAX_COHORT_SESSIONS * 32)?,
            cohort_gdn_descs_uma: rt.alloc_mapped_uma_slab(
                model.layers.len().max(1)
                    * crate::qwen4_cohort::MAX_COHORT_SESSIONS
                    * std::mem::size_of::<GdnCohortSlotDesc>(),
            )?,
            draft_tokens_uma: rt.alloc_mapped_uma_slab(256)?,
            acc_tokens_uma,
            acc_len_uma,
            qsa_scores_scratch: HipDevBuf::alloc(
                rt.api.clone(),
                m * session.kv_init_cap.div_ceil(cfg.indexer_compress_ratio.max(1)) * 4,
            )?,
            qsa_split_scratch: HipDevBuf::alloc(
                rt.api.clone(),
                m * cfg.num_attention_heads * 8 * (cfg.head_dim + 2) * 4,
            )?,
            qsa_kv_f16: session.qsa_kv_f16,
            gdn_conv_commit_descs: HipDevBuf::alloc_mapped_uma(
                rt.api.clone(),
                2 * crate::qwen4_cohort::MAX_COHORT_SESSIONS * model.layers.len().max(1) * 24,
            )?,
            mtp_warmed_pos: usize::MAX,
            state_bank: 0,
            gdn_io_bank: 0,
            pending_gdn_n: 0,
            pending_gdn_start: 0,
            pending_gdn_slot_off: 0,
            pending_gdn_fused: false,
            last_batch_fused_gdn: false,
            mtp_qsa_state,
            mtp_ring_in,
            mtp_ring_out,
            mtp_sg_bases,
            mtp_e_norm,
            mtp_h_norm,
            mtp_xh_emb,
            mtp_xh_hid,
            mtp_e_proj,
            mtp_h_proj,
            mtp_front8_part,
            mtp_h_trunk_last: HipDevBuf::alloc(rt.api.clone(), w_dim * 4)?,
            mtp_h_feed_buf: HipDevBuf::alloc(rt.api.clone(), (m + 1) * w_dim * 4)?,
            mtp_pending_h_buf: HipDevBuf::alloc(rt.api.clone(), m * w_dim * 4)?,
            mtp_pending_tokens: Vec::with_capacity(m),
            mtp_pending_base_pos: 0,
            mtp_meta_uma: rt.alloc_mapped_uma_slab(256)?,
            mtp_sync_tokens_uma: rt.alloc_mapped_uma_slab(crate::qwen4_prefill::PREFILL_CHUNK_CAP * 4)?,
            mtp_pos: 0,
            mtp_lm_q2_data,
            mtp_lm_q2_sc,
            dflash_lm_q4_data,
            dflash_lm_q4_sc,
            mtp_rescore_top8: HipDevBuf::alloc(rt.api.clone(), 8 * std::mem::size_of::<i32>())?,
            dflash_aux_m: HipDevBuf::alloc(rt.api.clone(), m * 8 * d * 4)?,
            dflash_batch2_ws,
            lookahead_rt: rt.clone(),
            lookahead_state,
            lookahead_stream,
            lookahead_ready_ev,
            lookahead_done_ev,
            lookahead_epoch: std::cell::Cell::new(0),
            draft_costs_cache_path: model_cost_cache_path(&rt.isa.gcn_arch_name, cfg, model),
            draft_costs_calibrated: model_cost_cache_path(&rt.isa.gcn_arch_name, cfg, model)
                .as_deref()
                .and_then(DraftCosts::load_from_path)
                .is_some(),
            draft_costs: model_cost_cache_path(&rt.isa.gcn_arch_name, cfg, model)
                .as_deref()
                .and_then(DraftCosts::load_from_path)
                .unwrap_or_else(|| DraftCosts::from_model_scale(cfg, model)),
        })
    }

    pub(crate) fn reset_caches_on(&mut self, stream: HipStream) -> Result<(), String> {
        if let (Some(buf), Some(st)) = (&self.lookahead_state, self.lookahead_stream) {
            let mut s_arg = buf.ptr;
            let mut stop_args = [&mut s_arg as *mut _ as *mut c_void];
            self.lookahead_rt.launch_kernel(
                "lookahead_stop_k",
                (1, 1, 1),
                (1, 1, 1),
                0,
                self.lookahead_rt.stream,
                &mut stop_args,
            )?;
            self.lookahead_rt.api.check(
                unsafe { (self.lookahead_rt.api.hip_stream_synchronize)(st) },
                "hipStreamSynchronize(lookahead)",
            )?;
        }
        self.state_bank = 0;
        self.gdn_io_bank = 0;
        self.pending_gdn_n = 0;
        self.pending_gdn_start = 0;
        self.pending_gdn_slot_off = 0;
        self.pending_gdn_fused = false;
        self.last_batch_fused_gdn = false;
        self.mtp_pending_tokens.clear();
        self.mtp_pending_base_pos = 0;
        self.mtp_pos = 0;
        self.mtp_warmed_pos = usize::MAX;
        self.mtp_h_trunk_last.zero_async(stream)?;
        self.mtp_h_feed_buf.zero_async(stream)?;
        self.mtp_pending_h_buf.zero_async(stream)?;
        self.ple_hist_trial.zero_async(stream)?;
        if let Some(ref q) = self.mtp_qsa_state {
            // k_cache/v_cache/idx_k_raw/idx_k_pool are strictly written at 0..=pos before read.
            q.sel_lens.zero_async(stream)?;
        }
        Ok(())
    }
}

impl Drop for BatchedVerifyState {
    fn drop(&mut self) {
        if let Some(ref buf) = self.lookahead_state {
            let mut s_arg = buf.ptr;
            let mut stop_args = [&mut s_arg as *mut _ as *mut c_void];
            let _ = self.lookahead_rt.launch_kernel(
                "lookahead_stop_k",
                (1, 1, 1),
                (1, 1, 1),
                0,
                self.lookahead_rt.stream,
                &mut stop_args,
            );
            if let Some(st) = self.lookahead_stream {
                if !st.is_null() {
                    unsafe {
                        (self.lookahead_rt.api.hip_stream_synchronize)(st);
                    }
                }
            }
            let mut null_arg: u64 = 0;
            let mut clear_args = [&mut null_arg as *mut _ as *mut c_void];
            let _ = self.lookahead_rt.launch_kernel(
                "lookahead_init_k",
                (1, 1, 1),
                (1, 1, 1),
                0,
                self.lookahead_rt.stream,
                &mut clear_args,
            );
            unsafe {
                (self.lookahead_rt.api.hip_stream_synchronize)(self.lookahead_rt.stream);
            }
        }
        unsafe {
            self.lookahead_rt.destroy_event(self.ev_head_in);
            self.lookahead_rt.destroy_event(self.ev_head_done);
        }
        if let Some(ev) = self.lookahead_ready_ev.take() {
            unsafe {
                self.lookahead_rt.destroy_event(ev);
            }
        }
        if let Some(ev) = self.lookahead_done_ev.take() {
            unsafe {
                self.lookahead_rt.destroy_event(ev);
            }
        }
        if let Some(st) = self.lookahead_stream.take() {
            if !st.is_null() {
                unsafe {
                    (self.lookahead_rt.api.hip_stream_destroy)(st);
                }
            }
        }
    }
}

pub(crate) fn run_hc_read_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    hc: &barekrnl_amd::qwen4_model::GpuHcMixer,
    x_out_ptr: u64,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    run_hc_read_m_from(session, sp, hc, sp.h_m.ptr, x_out_ptr, m_toks, stream)
}

fn run_hc_read_m_from(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    hc: &barekrnl_amd::qwen4_model::GpuHcMixer,
    h_in_ptr: u64,
    x_out_ptr: u64,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let d = cfg.hidden_size;
    let s = cfg.hc_count;
    let l = cfg.hc_lowrank;

    let hc_prof = verify_stage_prof_enabled()
        && HC_PROF_ACTIVE.load(std::sync::atomic::Ordering::Relaxed);
    let mut hc_t0 = if hc_prof {
        session.rt.sync_stream_fast()?;
        Some(Instant::now())
    } else {
        None
    };

    if d == 2048
        && l == 256
        && s == 4
        && (1..=8).contains(&m_toks)
        && hc.fn_q8.rows <= 272
        && !hc.is_q4
        && hc.is_packed_up
        && let Some(ref frag) = hc.fn_q8_frag
        && let Some(ref u_frag_buf) = hc.up_q8_frag
        && std::env::var_os("BAREKRNL_NO_HC_Q8_VALU").is_none()
    {
        let (dots_k, mix_k) = match m_toks {
            1 => ("hc_q8_dots_d2048_l256_r1_f32", "hc_q8_mix_d2048_l256_r1_f32"),
            2 => ("hc_q8_dots_d2048_l256_r2_f32", "hc_q8_mix_d2048_l256_r2_f32"),
            3 => ("hc_q8_dots_d2048_l256_r3_f32", "hc_q8_mix_d2048_l256_r3_f32"),
            4 => ("hc_q8_dots_d2048_l256_r4_f32", "hc_q8_mix_d2048_l256_r4_f32"),
            _ => ("hc_q8_dots_d2048_l256_r8_f32", "hc_q8_mix_d2048_l256_r8_f32"),
        };
        let mut f_frag = frag.ptr;
        let mut f_sc = hc.fn_q8.scales_f16.ptr;
        let mut hp = h_in_ptr;
        let mut scp = sp.hc_w2_scratch.ptr;
        let mut num_rows = hc.fn_q8.rows as i32;
        let mut mi = m_toks as i32;
        let mut dots_args = [
            &mut f_frag as *mut _ as *mut c_void,
            &mut f_sc as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            dots_k,
            (hc.fn_q8.rows.div_ceil(16) as u32, 16, 1),
            (128, 1, 1),
            0,
            stream,
            &mut dots_args,
        )?;
        let mut u_frag = u_frag_buf.ptr;
        let mut u_sc = hc.up_q8.scales_f16.ptr;
        let mut nf = hc.norm_f16.ptr;
        let mut xo = x_out_ptr;
        let mut io = sp.hc_inj_m.ptr;
        let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
        let mut eps = cfg.rms_norm_eps;
        let mut mix_args = [
            &mut u_frag as *mut _ as *mut c_void,
            &mut u_sc as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut io as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            mix_k,
            ((d / 16) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut mix_args,
        )?;
        if let Some(t0) = hc_t0 {
            session.rt.sync_stream_fast()?;
            HC_DOWN_PROF_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return Ok(());
    }

    let w2_cfg = match (d, l) {
        (2560, 320) => Some(("hc_w2_down_mid_q8_m8_f32", "hc_w2_up_q8_m8_f32", 656usize)),
        (2048, 256) => Some(("hc_w2_down_mid_q8_m8_d2048_l256_f32", "hc_w2_up_q8_m8_d2048_l256_f32", 528usize)),
        _ => None,
    };
    if let Some((w2_down_mid, w2_up, k_ld)) = w2_cfg
        && let Some(ref frag) = hc.fn_q8_frag
        && let Some(ref u_frag_buf) = hc.up_q8_frag
        && hc.is_packed_up
        && !hc.is_q4
        && (1..=8).contains(&m_toks)
        && s == 4
        && hc.fn_q8.rows <= 336
        && std::env::var_os("BAREKRNL_NO_HC_W2").is_none()
    {
        let mut f_frag = frag.ptr;
        let mut f_sc = hc.fn_q8.scales_f16.ptr;
        let mut u_frag = u_frag_buf.ptr;
        let mut u_sc = hc.up_q8.scales_f16.ptr;
        let mut nf = hc.norm_f16.ptr;
        let mut hp = h_in_ptr;
        let mut xo = x_out_ptr;
        let mut io = sp.hc_inj_m.ptr;
        let mut scp = sp.hc_w2_scratch.ptr;
        let mut num_rows = hc.fn_q8.rows as i32;
        let mut di = d as i32;
        let mut li = l as i32;
        let mut si = s as i32;
        let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
        let mut eps = cfg.rms_norm_eps;
        let mut mi = m_toks as i32;
        let mut w2_args = [
            &mut f_frag as *mut _ as *mut c_void,
            &mut f_sc as *mut _ as *mut c_void,
            &mut u_frag as *mut _ as *mut c_void,
            &mut u_sc as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut io as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            w2_down_mid,
            (48, 1, 1),
            (256, 1, 1),
            (2 * m_toks * k_ld * 2) as u32,
            stream,
            &mut w2_args,
        )?;
        let up_smem = ((2 * m_toks * (l / 16) * 32) + (8 * m_toks * 17 * 4)) as u32;
        session.rt.launch_kernel(
            w2_up,
            ((d / 16) as u32, 1, 1),
            (256, 1, 1),
            up_smem,
            stream,
            &mut w2_args,
        )?;
        if let Some(t0) = hc_t0 {
            session.rt.sync_stream_fast()?;
            HC_DOWN_PROF_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return Ok(());
    }
    if let Some(ref frag) = hc.fn_q8_frag
        && let Some(ref u_frag_buf) = hc.up_q8_frag
        && hc.is_packed_up
        && !hc.is_q4
        && (1..=8).contains(&m_toks)
        && d.is_multiple_of(256)
        && d <= 4096
        && s == 4
        && l.is_multiple_of(64)
        && l <= 512
        && hc.fn_q8.rows <= l + 16
        && std::env::var_os("BAREKRNL_NO_HC_FRAG_SPLIT").is_none()
    {
        return launch_hc_frag_split_gen(
            session,
            sp,
            hc,
            frag,
            u_frag_buf,
            h_in_ptr,
            x_out_ptr,
            d,
            l,
            cfg.rms_norm_eps,
            m_toks,
            &mut hc_t0,
            &HC_DOWN_PROF_NS,
            &HC_UP_PROF_NS,
            stream,
        );
    }

    let use_hc_wmma = !hc.is_q4
        && m_toks <= 8
        && s <= 4
        && d.is_multiple_of(32)
        && l.is_multiple_of(32)
        && hc.is_packed_up
        && std::env::var_os("BAREKRNL_HC_WMMA").is_some();
    let use_hc_up_wmma = !hc.is_q4
        && (2..=8).contains(&m_toks)
        && s <= 4
        && d.is_multiple_of(32)
        && l.is_multiple_of(32)
        && hc.is_packed_up
        && (use_hc_wmma || std::env::var_os("BAREKRNL_HC_UP_WMMA").is_some());

    let mut fu = hc.fn_q8.data_i8.ptr;
    let mut fs = hc.fn_q8.scales_f16.ptr;
    let mut hp = h_in_ptr;
    let mut dp = sp.hc_down_m.ptr;
    let mut ssp = sp.hc_ss_m.ptr;
    let mut num_rows = hc.fn_q8.rows as i32;
    let mut di = d as i32;
    let mut si = s as i32;
    let mut mi = m_toks as i32;

    if !hc.is_q4
        && hc.is_packed_up
        && m_toks <= 8
        && s <= 4
        && d.is_multiple_of(512)
        && l <= 384
        && std::env::var_os("BAREKRNL_HC_FUSED").is_some()
        && std::env::var_os("BAREKRNL_HC_WMMA").is_none()
        && std::env::var_os("BAREKRNL_HC_UP_WMMA").is_none()
        && std::env::var_os("BAREKRNL_HC_DOWN_F16X").is_none()
        && std::env::var_os("BAREKRNL_HC_DOWN_LDS").is_none()
    {
        let mut uu = hc.up_q8.data_i8.ptr;
        let mut us = hc.up_q8.scales_f16.ptr;
        let mut nf = hc.norm_f16.ptr;
        let mut invp = sp.hc_inv_m.ptr;
        let mut tf16p = sp.hc_t_f16_m.ptr;
        let mut xo = x_out_ptr;
        let mut io = sp.hc_inj_m.ptr;
        let mut ctlp = sp.hc_ctl_m.ptr;
        let mut li = l as i32;
        let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
        let mut eps = cfg.rms_norm_eps;
        let mut fused_args = [
            &mut fu as *mut _ as *mut c_void,
            &mut fs as *mut _ as *mut c_void,
            &mut uu as *mut _ as *mut c_void,
            &mut us as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut invp as *mut _ as *mut c_void,
            &mut tf16p as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut io as *mut _ as *mut c_void,
            &mut ctlp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let fused_k = match m_toks {
            1..=4 => "hc_fused_q8_m4_f32",
            5..=6 => "hc_fused_q8_m6_f32",
            _ => "hc_fused_q8_m8_f32",
        };
        session.rt.launch_kernel(
            fused_k,
            ((d / 32) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut fused_args,
        )?;
        if let Some(t0) = hc_t0 {
            session.rt.sync_stream_fast()?;
            HC_DOWN_PROF_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return Ok(());
    }
    if let Some(ref frag) = hc.fn_q8_frag
        && let Some(ref u_frag_buf) = hc.up_q8_frag
        && hc.is_packed_up
        && !hc.is_q4
        && (1..=8).contains(&m_toks)
        && d.is_multiple_of(256)
        && d <= 4096
        && s == 4
        && l.is_multiple_of(64)
        && l <= 512
        && hc.fn_q8.rows <= l + 16
        && std::env::var_os("BAREKRNL_NO_HC_FRAG_SPLIT").is_none()
    {
        return launch_hc_frag_split_gen(
            session,
            sp,
            hc,
            frag,
            u_frag_buf,
            h_in_ptr,
            x_out_ptr,
            d,
            l,
            cfg.rms_norm_eps,
            m_toks,
            &mut hc_t0,
            &HC_DOWN_PROF_NS,
            &HC_UP_PROF_NS,
            stream,
        );
    }
    if use_hc_wmma {
        let mut d_args = [
            &mut fu as *mut _ as *mut c_void,
            &mut fs as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let gx = (hc.fn_q8.rows as u32).div_ceil(16) * (s as u32) + (s as u32);
        session.rt.launch_kernel(
            "hc_down_inject_q8_wmma_m8_f32",
            (gx, 1, 1),
            (32, 1, 1),
            0,
            stream,
            &mut d_args,
        )?;
    } else if !hc.is_q4
        && m_toks <= 8
        && std::env::var_os("BAREKRNL_HC_DOWN_LDS").is_some()
        && std::env::var_os("BAREKRNL_HC_DOWN_V1").is_none()
        && std::env::var_os("BAREKRNL_HC_DOWN_F16X").is_none()
    {
        let mut d_args = [
            &mut fu as *mut _ as *mut c_void,
            &mut fs as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let gx = (hc.fn_q8.rows as u32).div_ceil(8) * (s as u32) + 1;
        let hc_k = match m_toks {
            1..=4 => "hc_down_inject_q8_lds_m4_f32",
            5..=6 => "hc_down_inject_q8_lds_m6_f32",
            _ => "hc_down_inject_q8_lds_m8_f32",
        };
        session.rt.launch_kernel(
            hc_k,
            (gx, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut d_args,
        )?;
    } else if !hc.is_q4 && m_toks <= 8 && std::env::var_os("BAREKRNL_HC_DOWN_F16X").is_some() {
        let mut hf16p = sp.hc_h_f16_m.ptr;
        let mut pack_args = [
            &mut hp as *mut _ as *mut c_void,
            &mut hf16p as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "hc_pack_h_f16_ss_m_f32",
            (m_toks as u32, 1, 1),
            ((s * 32) as u32, 1, 1),
            0,
            stream,
            &mut pack_args,
        )?;
        let gx = (((s * hc.fn_q8.rows.div_ceil(2)).div_ceil(8)) as u32).min(80);
        let mut f16_args = [
            &mut fu as *mut _ as *mut c_void,
            &mut fs as *mut _ as *mut c_void,
            &mut hf16p as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let f16x_k = match m_toks {
            1..=4 => "hc_down_inject_q8_f16x_m4_f32",
            5..=6 => "hc_down_inject_q8_f16x_m6_f32",
            _ => "hc_down_inject_q8_f16x_m8_f32",
        };
        session.rt.launch_kernel(
            f16x_k,
            (gx, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut f16_args,
        )?;
    } else {
        let mut d_args = [
            &mut fu as *mut _ as *mut c_void,
            &mut fs as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut num_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let gx = if hc.is_q4 {
            ((hc.fn_q8.rows * s + s) as u32).div_ceil(8)
        } else {
            ((s * hc.fn_q8.rows).div_ceil(8) + 1) as u32
        };
        let hc_k = match (hc.is_q4, m_toks) {
            (true, 1..=4) => "hc_down_inject_q4_m_f32",
            (true, 5..=6) => "hc_down_inject_q4_m6_f32",
            (true, _) => "hc_down_inject_q4_m8_f32",
            (false, 1..=4) => "hc_down_inject_q8_m_f32",
            (false, 5..=6) => "hc_down_inject_q8_m6_f32",
            (false, _) => "hc_down_inject_q8_m8_f32",
        };
        session.rt.launch_kernel(
            hc_k,
            (gx, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut d_args,
        )?;
    }
    if let Some(ref mut t0) = hc_t0 {
        session.rt.sync_stream_fast()?;
        HC_DOWN_PROF_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        *t0 = Instant::now();
    }

    let mut uu = hc.up_q8.data_i8.ptr;
    let mut us = hc.up_q8.scales_f16.ptr;
    let mut nf = hc.norm_f16.ptr;
    let mut xo = x_out_ptr;
    let mut io = sp.hc_inj_m.ptr;
    let mut li = l as i32;
    let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
    let mut eps = cfg.rms_norm_eps;
    let mut mi = m_toks as i32;
    let mut u_args = [
        &mut uu as *mut _ as *mut c_void,
        &mut us as *mut _ as *mut c_void,
        &mut nf as *mut _ as *mut c_void,
        &mut dp as *mut _ as *mut c_void,
        &mut ssp as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void,
        &mut xo as *mut _ as *mut c_void,
        &mut io as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void,
        &mut hi as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
        &mut mi as *mut _ as *mut c_void,
    ];
    let use_d16 = !use_hc_up_wmma
        && !hc.is_q4
        && m_toks <= 8
        && s <= 4
        && d.is_multiple_of(32)
        && std::env::var_os("BAREKRNL_HC_UP_D16").is_some();
    let up_k = if use_hc_up_wmma {
        "hc_up_mix_q8_packed_wmma_m8_f32"
    } else if use_d16 {
        match m_toks {
            1..=4 => "hc_up_mix_q8_packed_d16_m4_f32",
            5..=6 => "hc_up_mix_q8_packed_d16_m6_f32",
            _ => "hc_up_mix_q8_packed_d16_m8_f32",
        }
    } else {
        match (hc.is_q4, m_toks) {
            (true, 1..=4) => "hc_up_mix_q4_packed_m4_f32",
            (true, 5..=6) => "hc_up_mix_q4_packed_m6_f32",
            (true, 7..=8) => "hc_up_mix_q4_packed_m8_f32",
            (true, _) => "hc_up_mix_q4_packed_m_f32",
            (false, 1..=4) => "hc_up_mix_q8_packed_m4_f32",
            (false, 5..=6) => "hc_up_mix_q8_packed_m6_f32",
            (false, 7..=8) => "hc_up_mix_q8_packed_m8_f32",
            (false, _) => "hc_up_mix_q8_packed_m_f32",
        }
    };
    let (up_gx, up_bx) = if use_hc_up_wmma || use_d16 {
        ((d as u32) / 16, (s as u32) * 32)
    } else {
        ((d as u32) / 32, (s as u32) * 64)
    };
    session.rt.launch_kernel(
        up_k,
        (up_gx, 1, 1),
        (up_bx, 1, 1),
        0,
        stream,
        &mut u_args,
    )?;
    if let Some(t0) = hc_t0 {
        session.rt.sync_stream_fast()?;
        HC_UP_PROF_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
const STAGE_NAMES: [&str; 13] = [
    "between_steps_embed", "hc_attn", "gdn_in", "gdn_core", "gdn_out", "qsa", "moe_hc_route", "moe_shared",
    "moe_gate_up", "moe_down", "moe_inject", "layer_tail", "final_hc_lm_head",
];
static STAGE_NS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];
static STAGE_LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
static STAGE_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Diagnostic: with `BAREKRNL_COHORT_STAGE_PROF` set, drain `stream` and charge the wall time since
/// the previous mark to `stage`. Needs `BAREKRNL_NO_COHORT_GRAPH`; prints a per-step average every 128 steps.
pub(crate) fn stage_mark(session: &Qwen4Session, stream: HipStream, stage: usize, m_toks: usize) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("BAREKRNL_COHORT_STAGE_PROF").is_some()) {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    unsafe { (session.rt.api.hip_stream_synchronize)(stream) };
    let now = Instant::now();
    let mut last = STAGE_LAST.lock().unwrap();
    if let Some(t) = *last {
        STAGE_NS[stage].fetch_add((now - t).as_nanos() as u64, Relaxed);
    }
    *last = Some(now);
    if stage == 12 && STAGE_STEPS.fetch_add(1, Relaxed) % 128 == 127 {
        let line: Vec<String> = STAGE_NAMES
            .iter()
            .zip(&STAGE_NS)
            .map(|(n, v)| format!("{n}={:.2}", v.swap(0, Relaxed) as f64 / 128.0e6))
            .collect();
        eprintln!("COHORT_STAGE_MS m={m_toks} {}", line.join(" "));
    }
}

/// Raw GGUF dense linear over M rows: f32 `x_m [M][in]` -> f32 `y_m [M][out]`, no Hadamard rotation.
pub(crate) fn launch_gguf_gemm_m(
    rt: &HipRuntime,
    w: &GpuExl3Weight,
    x_m: u64,
    y_m: u64,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let (fmt, row_stride) = match w.ggml {
        8 => ("q8_0", w.in_dim.div_ceil(32) * 34),
        14 => ("q6_k", w.in_dim.div_ceil(256) * 210),
        30 => ("bf16", w.in_dim * 2),
        other => return Err(format!("GGUF batched linear: unsupported ggml type {other}")),
    };
    let mut wp = w.trellis.ptr;
    let mut od = w.out_dim as i32;
    let mut id = w.in_dim as i32;
    let mut rsb = row_stride as i32;
    let mut off = 0usize;
    while off < m_toks {
        let chunk = (m_toks - off).min(8);
        let mut xp = x_m + (off * w.in_dim * 4) as u64;
        let mut yp = y_m + (off * w.out_dim * 4) as u64;
        let mut mi = chunk as i32;
        let mut args = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut rsb as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        // Smallest compiled batch width that holds the chunk.
        let kname = format!("tile_gemm_m{}_{fmt}_f32", chunk.next_power_of_two());
        rt.launch_kernel(&kname, ((w.out_dim as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, stream, &mut args)?;
        off += chunk;
    }
    Ok(())
}

/// `h_m[m][s][..] += hc_inj_m[m][s] * y_m[m][..]`: the residual write the EXL3 epilogue fuses.
pub(crate) fn launch_gguf_hc_inject_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    y_m: u64,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let (mut yp, mut hp, mut ip) = (y_m, sp.h_m.ptr, sp.hc_inj_m.ptr);
    let (mut d, mut s, mut m) = (cfg.hidden_size as i32, cfg.hc_count as i32, m_toks as i32);
    let mut args = [
        &mut yp as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void,
        &mut ip as *mut _ as *mut c_void,
        &mut d as *mut _ as *mut c_void,
        &mut s as *mut _ as *mut c_void,
        &mut m as *mut _ as *mut c_void,
    ];
    session.rt.launch_kernel(
        "gguf_hc_inject_m_k",
        ((cfg.hidden_size as u32).div_ceil(256), m_toks as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

/// GGUF output projection for M rows: `w` on raw f32 `x_m`, then the residual write into `h_m`.
/// Uses `moe_down_part_m` as scratch (free between MoE layers).
pub(crate) fn run_gguf_out_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    w: &GpuExl3Weight,
    x_m: u64,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    if w.out_dim != session.model.cfg.hidden_size {
        return Err("GGUF output projection must write hidden_size".into());
    }
    launch_gguf_gemm_m(&session.rt, w, x_m, sp.moe_down_part_m.ptr, m_toks, stream)?;
    launch_gguf_hc_inject_m(session, sp, sp.moe_down_part_m.ptr, m_toks, stream)
}

/// GGUF MoE for M rows after routing: shared expert through raw gemm, routed experts through the
/// two fused GGUF kernels with one grid layer per row, then the residual write.
fn run_moe_gguf_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    moe: &barekrnl_amd::qwen4_model::Qwen4MoeWeights,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let d = cfg.hidden_size;
    let si = cfg.shared_expert_intermediate_size;
    let rt = &session.rt;
    // Scratch: shared gate/up in moe_up_part_m, routed mid in moe_gate_part_m, shared down and the
    // combined output in moe_down_part_m.
    let sh_gate = sp.moe_up_part_m.ptr;
    let sh_up = sh_gate + (m_toks * si * 4) as u64;
    let sh_down = sp.moe_down_part_m.ptr;
    let out = sh_down + (m_toks * d * 4) as u64;
    launch_gguf_gemm_m(rt, &moe.shared_gate_proj, sp.x_m.ptr, sh_gate, m_toks, stream)?;
    launch_gguf_gemm_m(rt, &moe.shared_up_proj, sp.x_m.ptr, sh_up, m_toks, stream)?;
    rt.launch_swiglu_f32(sh_gate, sh_up, sh_gate, (m_toks * si) as i32, stream)?;
    launch_gguf_gemm_m(rt, &moe.shared_down_proj, sh_gate, sh_down, m_toks, stream)?;
    stage_mark(session, stream, 7, m_toks);

    let (eg, eu, ed) = (&moe.experts_gate, &moe.experts_up, &moe.experts_down);
    let sfx = match (eg.ggml, eu.ggml, ed.ggml) {
        (14, 14, 14) => "q6_k",
        (8, 8, 8) => "q8_0",
        other => return Err(format!("GGUF MoE: unsupported expert ggml types {other:?}")),
    };
    if eg.trellis_stride_bytes != eu.trellis_stride_bytes || eg.out_dim != eu.out_dim || ed.in_dim != eg.out_dim {
        return Err("GGUF MoE: gate/up/down expert shapes disagree".into());
    }
    let mut wg = eg.trellis.ptr;
    let mut wu = eu.trellis.ptr;
    let mut wd = ed.trellis.ptr;
    let mut eid = sp.expert_ids_m.ptr;
    let mut ewt = sp.expert_weights_m.ptr;
    let mut swt = sp.shared_weight_m.ptr;
    let mut xp = sp.x_m.ptr;
    let mut mid = sp.moe_gate_part_m.ptr;
    let mut sdo = sh_down;
    let mut mo = out;
    let mut inter = eg.out_dim as i32;
    let mut di = eg.in_dim as i32;
    let mut tk = cfg.num_experts_per_tok as i32;
    let mut gu_row = (eg.trellis_stride_bytes / eg.out_dim) as i32;
    let mut gu_stride = eg.trellis_stride_bytes as u64;
    let mut dn_row = (ed.trellis_stride_bytes / ed.out_dim) as i32;
    let mut dn_stride = ed.trellis_stride_bytes as u64;
    let mut gu_args = [
        &mut wg as *mut _ as *mut c_void,
        &mut wu as *mut _ as *mut c_void,
        &mut eid as *mut _ as *mut c_void,
        &mut xp as *mut _ as *mut c_void,
        &mut mid as *mut _ as *mut c_void,
        &mut inter as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut gu_row as *mut _ as *mut c_void,
        &mut gu_stride as *mut _ as *mut c_void,
        &mut tk as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        &format!("moe_gguf_gate_up_{sfx}_f32"),
        ((inter as u32).div_ceil(8), tk as u32, m_toks as u32),
        (256, 1, 1),
        0,
        stream,
        &mut gu_args,
    )?;
    stage_mark(session, stream, 8, m_toks);
    let mut dn_args = [
        &mut wd as *mut _ as *mut c_void,
        &mut eid as *mut _ as *mut c_void,
        &mut ewt as *mut _ as *mut c_void,
        &mut mid as *mut _ as *mut c_void,
        &mut sdo as *mut _ as *mut c_void,
        &mut swt as *mut _ as *mut c_void,
        &mut mo as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut inter as *mut _ as *mut c_void,
        &mut dn_row as *mut _ as *mut c_void,
        &mut dn_stride as *mut _ as *mut c_void,
        &mut tk as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        &format!("moe_gguf_down_combine_{sfx}_f32"),
        ((di as u32).div_ceil(8), 1, m_toks as u32),
        (256, 1, 1),
        0,
        stream,
        &mut dn_args,
    )?;
    stage_mark(session, stream, 9, m_toks);
    launch_gguf_hc_inject_m(session, sp, out, m_toks, stream)?;
    stage_mark(session, stream, 10, m_toks);
    Ok(())
}

pub(crate) fn run_qsa_proj_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    q_proj: &GpuExl3Weight,
    k_proj: &GpuExl3Weight,
    v_proj: &GpuExl3Weight,
    indexer_qk_proj: &GpuExl3Weight,
    ring_in: &Option<DenseRingGroup>,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let d = cfg.hidden_size;
    if q_proj.ggml != 0 {
        for (w, y) in [
            (q_proj, sp.q_proj_m.ptr),
            (k_proj, sp.k_raw_m.ptr),
            (v_proj, sp.v_raw_m.ptr),
            (indexer_qk_proj, sp.idx_qk_m.ptr),
        ] {
            launch_gguf_gemm_m(&session.rt, w, sp.x_m.ptr, y, m_toks, stream)?;
        }
        return Ok(());
    }
    let slots = [
        (q_proj.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_q_m.ptr),
        (k_proj.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_k_m.ptr),
        (v_proj.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_v_m.ptr),
        (
            indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_idx_m.ptr,
        ),
    ];
    session
        .rt
        .launch_hadamard128_in_m(sp.x_m.ptr, 0, &slots, d as i32, m_toks, stream)?;
    if ((9..=16).contains(&m_toks) || ring_in.is_none())
        && q_proj.out_dim.is_multiple_of(128)
        && k_proj.out_dim.is_multiple_of(128)
        && v_proj.out_dim.is_multiple_of(128)
        && indexer_qk_proj.out_dim.is_multiple_of(128)
    {
        launch_exl3_wmma_m16(&session.rt, q_proj, sp.xh_q_m.ptr, sp.q_proj_m.ptr, 0, 0, m_toks, 0, stream)?;
        launch_exl3_wmma_m16(&session.rt, k_proj, sp.xh_k_m.ptr, sp.k_raw_m.ptr, 0, 0, m_toks, 0, stream)?;
        launch_exl3_wmma_m16(&session.rt, v_proj, sp.xh_v_m.ptr, sp.v_raw_m.ptr, 0, 0, m_toks, 0, stream)?;
        launch_exl3_wmma_m16(
            &session.rt,
            indexer_qk_proj,
            sp.xh_idx_m.ptr,
            sp.idx_qk_m.ptr,
            0,
            0,
            m_toks,
            0,
            stream,
        )
    } else {
        let rg_in = ring_in.as_ref().ok_or("missing batch QSA ring_in")?;
        session.rt.launch_exl3_ring_flow_m_k2(
            rg_in.jobs_dev.ptr,
            rg_in.items_dev.ptr,
            rg_in.n_items,
            m_toks as i32,
            rg_in.grid_x,
            rg_in.max_k2,
            stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_qsa_slot_kv_attend_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    q_norm_bf16: u64,
    k_norm_bf16: u64,
    indexer_q_norm_bf16: u64,
    indexer_k_norm_bf16: u64,
    qsa_state: &QsaLayerState,
    pos0: usize,
    rope_delta: i32,
    meta_ptr_opt: Option<u64>,
    slot_row: usize,
    m_toks: usize,
    kv_only: bool,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let rot_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as i32;
    let rope_theta = cfg.rope_parameters.rope_theta;
    let cr = cfg.indexer_compress_ratio;
    let n_q = cfg.num_attention_heads;
    let n_kv = cfg.num_key_value_heads;
    let idx_h = cfg.indexer_n_heads;
    let hd = cfg.head_dim;
    let idx_hd = cfg.indexer_head_dim;
    let prep_gx = (n_q + n_kv + idx_h + 1) as u32;

    let mut qp = sp.q_proj_m.ptr + (slot_row * n_q * 2 * hd * 4) as u64;
    let mut kr = sp.k_raw_m.ptr + (slot_row * n_kv * hd * 4) as u64;
    let mut vr = sp.v_raw_m.ptr + (slot_row * n_kv * hd * 4) as u64;
    let mut iqk = sp.idx_qk_m.ptr + (slot_row * (idx_h + 1) * idx_hd * 4) as u64;
    let mut qn = q_norm_bf16;
    let mut kn = k_norm_bf16;
    let mut iqn = indexer_q_norm_bf16;
    let mut ikn = indexer_k_norm_bf16;
    let mut qo = sp.q_split_m.ptr + (slot_row * n_q * hd * 4) as u64;
    let mut go = sp.q_gate_m.ptr + (slot_row * n_q * hd * 4) as u64;
    let mut iqo = sp.idx_q_m.ptr + (slot_row * idx_h * idx_hd * 4) as u64;
    let mut kc = qsa_state.k_cache.ptr;
    let mut vc = qsa_state.v_cache.ptr;
    let mut ikrc = qsa_state.idx_k_raw.ptr;
    let mut ikpc = qsa_state.idx_k_pool.ptr;
    let mut nqi = n_q as i32;
    let mut nkvi = n_kv as i32;
    let mut hdi = hd as i32;
    let mut ihi = idx_h as i32;
    let mut ihdi = idx_hd as i32;
    let mut rdi = rot_dim;
    let mut rth = rope_theta;
    let mut p0i = pos0 as i32;
    let mut cri = cr as i32;
    let mut eps = cfg.rms_norm_eps;
    let mut rope_delta_i = rope_delta;
    let mut p_args = [
        &mut qp as *mut _ as *mut c_void,
        &mut kr as *mut _ as *mut c_void,
        &mut vr as *mut _ as *mut c_void,
        &mut iqk as *mut _ as *mut c_void,
        &mut qn as *mut _ as *mut c_void,
        &mut kn as *mut _ as *mut c_void,
        &mut iqn as *mut _ as *mut c_void,
        &mut ikn as *mut _ as *mut c_void,
        &mut qo as *mut _ as *mut c_void,
        &mut go as *mut _ as *mut c_void,
        &mut iqo as *mut _ as *mut c_void,
        &mut kc as *mut _ as *mut c_void,
        &mut vc as *mut _ as *mut c_void,
        &mut ikrc as *mut _ as *mut c_void,
        &mut ikpc as *mut _ as *mut c_void,
        &mut nqi as *mut _ as *mut c_void,
        &mut nkvi as *mut _ as *mut c_void,
        &mut hdi as *mut _ as *mut c_void,
        &mut ihi as *mut _ as *mut c_void,
        &mut ihdi as *mut _ as *mut c_void,
        &mut rdi as *mut _ as *mut c_void,
        &mut rth as *mut _ as *mut c_void,
        &mut p0i as *mut _ as *mut c_void,
        &mut cri as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
        &mut rope_delta_i as *mut _ as *mut c_void,
    ];
    let mut sp_ptr = qsa_state.sel_positions.ptr;
    let mut slens_ptr = qsa_state.sel_lens.ptr;
    let mut gs_ptr = sp.qsa_scores_scratch.ptr;
    let mut max_b_budget = (cfg.indexer_budget / cr) as i32;
    let mut max_b_stride = qsa_state.capacity.div_ceil(cr.max(1)) as i32;
    let mut sel_stride_i = (cfg.indexer_budget + cr + 8) as i32;
    let mut ao = sp.attn_out_m.ptr + (slot_row * n_q * hd * 4) as u64;
    let mut sl = 0i32;
    let mut fa = 0i32;

    if let Some(mut mptr) = meta_ptr_opt {
        let mut p_args_meta = [
            &mut qp as *mut _ as *mut c_void,
            &mut kr as *mut _ as *mut c_void,
            &mut vr as *mut _ as *mut c_void,
            &mut iqk as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void,
            &mut kn as *mut _ as *mut c_void,
            &mut iqn as *mut _ as *mut c_void,
            &mut ikn as *mut _ as *mut c_void,
            &mut qo as *mut _ as *mut c_void,
            &mut go as *mut _ as *mut c_void,
            &mut iqo as *mut _ as *mut c_void,
            &mut kc as *mut _ as *mut c_void,
            &mut vc as *mut _ as *mut c_void,
            &mut ikrc as *mut _ as *mut c_void,
            &mut ikpc as *mut _ as *mut c_void,
            &mut nqi as *mut _ as *mut c_void,
            &mut nkvi as *mut _ as *mut c_void,
            &mut hdi as *mut _ as *mut c_void,
            &mut ihi as *mut _ as *mut c_void,
            &mut ihdi as *mut _ as *mut c_void,
            &mut rdi as *mut _ as *mut c_void,
            &mut rth as *mut _ as *mut c_void,
            &mut mptr as *mut _ as *mut c_void,
            &mut cri as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        let prep_k = if sp.qsa_kv_f16 {
            "qsa_prep_cache_m_meta_f16kv_f32"
        } else {
            "qsa_prep_cache_m_meta_f32"
        };
        session.rt.launch_kernel(
            prep_k,
            (prep_gx, m_toks as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut p_args_meta,
        )?;
        if kv_only {
            return Ok(());
        }
        if pos0 < 512
            && cfg.indexer_budget >= 512 + 16
            && std::env::var_os("BAREKRNL_NO_SKIP_QSA_SELECT").is_none()
        {
            slens_ptr = 0u64;
            fa = 1i32;
        } else {
            let mut meta_pos_idx = 0i32;
            let mut sel_args_meta = [
                &mut iqo as *mut _ as *mut c_void,
                &mut ikpc as *mut _ as *mut c_void,
                &mut gs_ptr as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut slens_ptr as *mut _ as *mut c_void,
                &mut mptr as *mut _ as *mut c_void,
                &mut meta_pos_idx as *mut _ as *mut c_void,
                &mut ihi as *mut _ as *mut c_void,
                &mut ihdi as *mut _ as *mut c_void,
                &mut cri as *mut _ as *mut c_void,
                &mut max_b_budget as *mut _ as *mut c_void,
                &mut max_b_stride as *mut _ as *mut c_void,
                &mut sel_stride_i as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "qsa_select_positions_m_meta_f32",
                (m_toks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut sel_args_meta,
            )?;
        }
        if sp.qsa_kv_f16 && pos0 >= 512 {
            let mut nsp = 8i32;
            let mut part_ptr = sp.qsa_split_scratch.ptr;
            let mut split_args_meta = [
                &mut qo as *mut _ as *mut c_void,
                &mut kc as *mut _ as *mut c_void,
                &mut vc as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut part_ptr as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void,
                &mut nkvi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut mptr as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
                &mut fa as *mut _ as *mut c_void,
                &mut slens_ptr as *mut _ as *mut c_void,
                &mut sel_stride_i as *mut _ as *mut c_void,
                &mut nsp as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "qsa_attend_split_f16kv_m_meta_f32",
                ((n_kv * 8) as u32, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut split_args_meta,
            )?;
            let mut red_args = [
                &mut part_ptr as *mut _ as *mut c_void,
                &mut go as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut nsp as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "qsa_attend_split_reduce_m_f32",
                (n_q as u32, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut red_args,
            )?;
        } else {
            let mut a_args_meta = [
                &mut qo as *mut _ as *mut c_void,
                &mut go as *mut _ as *mut c_void,
                &mut kc as *mut _ as *mut c_void,
                &mut vc as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void,
                &mut nkvi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut mptr as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
                &mut fa as *mut _ as *mut c_void,
                &mut slens_ptr as *mut _ as *mut c_void,
                &mut sel_stride_i as *mut _ as *mut c_void,
            ];
            let attn_k = if sp.qsa_kv_f16 {
                if no_w32_split8_qsa() {
                    "qsa_attend_verify_m_meta_legacy_f16kv_f32"
                } else {
                    "qsa_attend_verify_m_meta_f16kv_f32"
                }
            } else {
                "qsa_attend_verify_m_meta_f32"
            };
            session.rt.launch_kernel(
                attn_k,
                (n_q as u32, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut a_args_meta,
            )?;
        }
    } else {
        let prep_k = if sp.qsa_kv_f16 {
            "qsa_prep_cache_m_f16kv_f32"
        } else {
            "qsa_prep_cache_m_f32"
        };
        session.rt.launch_kernel(
            prep_k,
            (prep_gx, m_toks as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut p_args,
        )?;
        if kv_only {
            return Ok(());
        }
        if pos0 + m_toks <= cfg.indexer_budget
            && std::env::var_os("BAREKRNL_NO_SKIP_QSA_SELECT").is_none()
        {
            slens_ptr = 0u64;
            fa = 1i32;
        } else {
            let mut sel_args = [
                &mut iqo as *mut _ as *mut c_void,
                &mut ikpc as *mut _ as *mut c_void,
                &mut gs_ptr as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut slens_ptr as *mut _ as *mut c_void,
                &mut p0i as *mut _ as *mut c_void,
                &mut ihi as *mut _ as *mut c_void,
                &mut ihdi as *mut _ as *mut c_void,
                &mut cri as *mut _ as *mut c_void,
                &mut max_b_budget as *mut _ as *mut c_void,
                &mut max_b_stride as *mut _ as *mut c_void,
                &mut sel_stride_i as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "qsa_select_positions_m_f32",
                (m_toks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut sel_args,
            )?;
        }
        if sp.qsa_kv_f16 && pos0 >= 512 {
            let mut nsp = 8i32;
            let mut part_ptr = sp.qsa_split_scratch.ptr;
            let mut split_args = [
                &mut qo as *mut _ as *mut c_void,
                &mut kc as *mut _ as *mut c_void,
                &mut vc as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut part_ptr as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void,
                &mut nkvi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut p0i as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
                &mut fa as *mut _ as *mut c_void,
                &mut slens_ptr as *mut _ as *mut c_void,
                &mut sel_stride_i as *mut _ as *mut c_void,
                &mut nsp as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "qsa_attend_split_f16kv_m_f32",
                ((n_kv * 8) as u32, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut split_args,
            )?;
            let mut red_args = [
                &mut part_ptr as *mut _ as *mut c_void,
                &mut go as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut nsp as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "qsa_attend_split_reduce_m_f32",
                (n_q as u32, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut red_args,
            )?;
        } else {
            let mut a_args = [
                &mut qo as *mut _ as *mut c_void,
                &mut go as *mut _ as *mut c_void,
                &mut kc as *mut _ as *mut c_void,
                &mut vc as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void,
                &mut nkvi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut p0i as *mut _ as *mut c_void,
                &mut sl as *mut _ as *mut c_void,
                &mut fa as *mut _ as *mut c_void,
                &mut slens_ptr as *mut _ as *mut c_void,
                &mut sel_stride_i as *mut _ as *mut c_void,
            ];
            let attn_k = if sp.qsa_kv_f16 {
                if no_w32_split8_qsa() {
                    "qsa_attend_verify_m_legacy_f16kv_f32"
                } else {
                    "qsa_attend_verify_m_f16kv_f32"
                }
            } else {
                "qsa_attend_verify_m_f32"
            };
            session.rt.launch_kernel(
                attn_k,
                (n_q as u32, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut a_args,
            )?;
        }
    }
    Ok(())
}

pub(crate) fn run_qsa_out_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    o_proj: &GpuExl3Weight,
    ring_out: &Option<DenseRingGroup>,
    m_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let n_q = cfg.num_attention_heads;
    if o_proj.ggml != 0 {
        return run_gguf_out_m(session, sp, o_proj, sp.attn_out_m.ptr, m_toks, stream);
    }
    let o_slots = [(o_proj.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_out_m.ptr)];
    session.rt.launch_hadamard128_in_m(
        sp.attn_out_m.ptr,
        0,
        &o_slots,
        (n_q * cfg.head_dim) as i32,
        m_toks,
        stream,
    )?;
    if ((9..=16).contains(&m_toks) || ring_out.is_none()) && o_proj.out_dim.is_multiple_of(128) {
        launch_exl3_wmma_m16(
            &session.rt,
            o_proj,
            sp.xh_out_m.ptr,
            0,
            sp.h_m.ptr,
            sp.hc_inj_m.ptr,
            m_toks,
            cfg.hc_count,
            stream,
        )
    } else {
        let rg_out = ring_out.as_ref().ok_or("missing batch QSA ring_out")?;
        session.rt.launch_exl3_ring_flow_m_k2(
            rg_out.jobs_dev.ptr,
            rg_out.items_dev.ptr,
            rg_out.n_items,
            m_toks as i32,
            rg_out.grid_x,
            rg_out.max_k2,
            stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_qsa_layer_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    q_proj: &GpuExl3Weight,
    k_proj: &GpuExl3Weight,
    v_proj: &GpuExl3Weight,
    indexer_qk_proj: &GpuExl3Weight,
    o_proj: &GpuExl3Weight,
    q_norm_bf16: u64,
    k_norm_bf16: u64,
    indexer_q_norm_bf16: u64,
    indexer_k_norm_bf16: u64,
    qsa_state: &QsaLayerState,
    ring_in: &Option<DenseRingGroup>,
    ring_out: &Option<DenseRingGroup>,
    pos0: usize,
    rope_delta: i32,
    meta_ptr_opt: Option<u64>,
    m_toks: usize,
    kv_only: bool,
    stream: HipStream,
) -> Result<(), String> {
    run_qsa_proj_m(
        session, sp, q_proj, k_proj, v_proj, indexer_qk_proj, ring_in, m_toks, stream,
    )?;
    run_qsa_slot_kv_attend_m(
        session,
        sp,
        q_norm_bf16,
        k_norm_bf16,
        indexer_q_norm_bf16,
        indexer_k_norm_bf16,
        qsa_state,
        pos0,
        rope_delta,
        meta_ptr_opt,
        0,
        m_toks,
        kv_only,
        stream,
    )?;
    if kv_only {
        return Ok(());
    }
    run_qsa_out_m(session, sp, o_proj, ring_out, m_toks, stream)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_moe_layer_m(
    session: &Qwen4Session,
    sp: &BatchedVerifyState,
    layer: &Qwen4Layer,
    bases_ptr: u64,
    adaptive_enabled: bool,
    is_mtp: bool,
    m_toks: usize,
    prof_after_hc_ev: Option<HipEvent>,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let d = cfg.hidden_size;
    let s = cfg.hc_count;
    let top_k = cfg.num_experts_per_tok;
    let inter = cfg.moe_intermediate_size;
    let moe = &layer.moe;
    let gguf = moe.experts_gate.ggml != 0;
    // The GGUF expert kernels always evaluate all top_k slots.
    let adaptive_enabled = adaptive_enabled && !gguf;

    run_hc_read_m(session, sp, &layer.moe_hc, sp.x_m.ptr, m_toks, stream)?;
    if let Some(ev) = prof_after_hc_ev {
        session.rt.record_event(ev, stream)?;
    }

    let mut xm = sp.x_m.ptr;
    let mut rlp = sp.router_logits_m.ptr;
    let mut r_rows = (cfg.num_experts + 1) as i32;
    let mut di = d as i32;
    let mut mi = m_toks as i32;
    if std::env::var_os("BAREKRNL_ROUTER_Q8").is_some() {
        let mut rq8_w = moe.router_q8.data_i8.ptr;
        let mut rq8_sc = moe.router_q8.scales_f16.ptr;
        let mut rq_args = [
            &mut rq8_w as *mut _ as *mut c_void,
            &mut rq8_sc as *mut _ as *mut c_void,
            &mut xm as *mut _ as *mut c_void,
            &mut rlp as *mut _ as *mut c_void,
            &mut r_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let gemv_k = if m_toks > 4 {
            "gemv_q8_64_m8_part_f32"
        } else {
            "gemv_q8_64_m_part_f32"
        };
        session.rt.launch_kernel(
            gemv_k,
            (((cfg.num_experts + 1) as u32).div_ceil(8), 4, 1),
            (256, 1, 1),
            0,
            stream,
            &mut rq_args,
        )?;
    } else {
        let mut wf16 = moe.router_f16.ptr;
        let mut rq_args = [
            &mut wf16 as *mut _ as *mut c_void,
            &mut xm as *mut _ as *mut c_void,
            &mut rlp as *mut _ as *mut c_void,
            &mut r_rows as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        let gemv_k = if m_toks > 4 {
            "gemv_f16_m8_part_f32"
        } else {
            "gemv_f16_m_part_f32"
        };
        session.rt.launch_kernel(
            gemv_k,
            (((cfg.num_experts + 1) as u32).div_ceil(16), 4, 1),
            (256, 1, 1),
            0,
            stream,
            &mut rq_args,
        )?;
    }

    let mut eid = sp.expert_ids_m.ptr;
    let mut ewt = sp.expert_weights_m.ptr;
    let mut swt = sp.shared_weight_m.ptr;
    let mut akm = sp.active_k_m.ptr;
    let mut nex = cfg.num_experts as i32;
    let mut tk = top_k as i32;
    let mtp_kmin = if is_mtp {
        Some(
            std::env::var("BAREKRNL_MTP_KMIN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(4),
        )
    } else {
        None
    };
    let mut k_min = if let Some(mk) = mtp_kmin {
        mk.clamp(1, top_k) as i32
    } else if adaptive_enabled && session.adaptive.enabled {
        session.adaptive.k_min.min(top_k) as i32
    } else {
        top_k as i32
    };
    let mut rsk = 4i32;
    let mut tau = if let Some(mk) = mtp_kmin {
        if mk < top_k { 0.05f32 } else { 0.0f32 }
    } else if adaptive_enabled && session.adaptive.enabled {
        session.adaptive.tau
    } else {
        0.0f32
    };
    let ak_opt = if mtp_kmin.is_some_and(|mk| mk < top_k) || (adaptive_enabled && session.adaptive.enabled) {
        sp.active_k_m.ptr
    } else {
        0
    };
    if m_toks <= 8 && cfg.num_experts <= 512 && top_k <= 16 {
        session.rt.launch_moe_route_and_group_m(
            rlp,
            eid,
            ewt,
            swt,
            akm,
            sp.moe_metas_m.ptr,
            sp.moe_tok_slot_map.ptr,
            sp.moe_counts_m.ptr,
            m_toks as i32,
            cfg.num_experts as i32,
            top_k as i32,
            k_min,
            rsk,
            tau,
            i32::from(ak_opt != 0),
            stream,
        )?;
    } else {
        let mut rt_args = [
            &mut rlp as *mut _ as *mut c_void,
            &mut eid as *mut _ as *mut c_void,
            &mut ewt as *mut _ as *mut c_void,
            &mut swt as *mut _ as *mut c_void,
            &mut akm as *mut _ as *mut c_void,
            &mut nex as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut k_min as *mut _ as *mut c_void,
            &mut rsk as *mut _ as *mut c_void,
            &mut tau as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "moe_route_topk_m_f32",
            (m_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut rt_args,
        )?;

        session.rt.launch_moe_group_experts_m(
            sp.expert_ids_m.ptr,
            ak_opt,
            m_toks as i32,
            top_k as i32,
            cfg.num_experts as i32,
            sp.moe_metas_m.ptr,
            sp.moe_tok_slot_map.ptr,
            sp.moe_counts_m.ptr,
            stream,
        )?;
    }

    if gguf {
        stage_mark(session, stream, 6, m_toks);
        return run_moe_gguf_m(session, sp, moe, m_toks, stream);
    }

    let max_jobs = (m_toks * top_k + m_toks.div_ceil(4)) as u32;
    session.rt.launch_moe_sg_xh_and_prep_m(
        sp.x_m.ptr,
        sp.moe_metas_m.ptr,
        sp.moe_counts_m.ptr,
        sp.sg_gu_m.ptr,
        sp.sg_dn_m.ptr,
        bases_ptr,
        moe.shared_gate_proj.trellis.ptr,
        moe.shared_gate_proj.suh.as_ref().map_or(0, |b| b.ptr),
        moe.shared_gate_proj.svh.as_ref().map_or(0, |b| b.ptr),
        moe.shared_up_proj.trellis.ptr,
        moe.shared_up_proj.suh.as_ref().map_or(0, |b| b.ptr),
        moe.shared_up_proj.svh.as_ref().map_or(0, |b| b.ptr),
        moe.shared_down_proj.trellis.ptr,
        moe.shared_down_proj.suh.as_ref().map_or(0, |b| b.ptr),
        moe.shared_down_proj.svh.as_ref().map_or(0, |b| b.ptr),
        sp.moe_xh_m.ptr,
        sp.moe_up_xh_m.ptr,
        sp.moe_mid_xh_m.ptr,
        sp.moe_gate_part_m.ptr,
        sp.moe_up_part_m.ptr,
        sp.moe_down_part_m.ptr,
        d as i32,
        inter as i32,
        moe.experts_gate.k2 as i32,
        moe.shared_gate_proj.k2 as i32,
        max_jobs,
        stream,
    )?;

    session.rt.launch_moe_sg_decode_m_k2(
        sp.sg_gu_m.ptr,
        sp.sg_dn_m.ptr,
        sp.sg_ctl_m.ptr,
        sp.moe_counts_m.ptr,
        m_toks,
        moe.experts_gate.k2 as i32,
        moe.shared_gate_proj.k2 as i32,
        moe_sg_grid(session.rt.isa.cu_count, m_toks),
        stream,
    )?;

    let mut dp = sp.moe_down_part_m.ptr;
    let mut dsv = moe.experts_down.svh.ptr;
    let mut sh_svh = moe.shared_down_proj.svh.as_ref().map_or(0, |b| b.ptr);
    let mut hm = sp.h_m.ptr;
    let mut hci = sp.hc_inj_m.ptr;
    let mut ak_p = ak_opt;
    let mut tsm = sp.moe_tok_slot_map.ptr;
    let mut sc = s as i32;
    let mut dsv_stride_u16 = moe.experts_down.svh_stride_bytes / 2;
    let mut mdc_args = [
        &mut dp as *mut _ as *mut c_void,
        &mut eid as *mut _ as *mut c_void,
        &mut ewt as *mut _ as *mut c_void,
        &mut dsv as *mut _ as *mut c_void,
        &mut sh_svh as *mut _ as *mut c_void,
        &mut swt as *mut _ as *mut c_void,
        &mut hm as *mut _ as *mut c_void,
        &mut hci as *mut _ as *mut c_void,
        &mut ak_p as *mut _ as *mut c_void,
        &mut tsm as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut sc as *mut _ as *mut c_void,
        &mut tk as *mut _ as *mut c_void,
        &mut dsv_stride_u16 as *mut _ as *mut c_void,
    ];
    session.rt.launch_kernel(
        "moe_down_combine_hc_write_m_f32",
        ((d as u32) / 128, m_toks as u32, 1),
        (((top_k + 1) * 32) as u32, 1, 1),
        0,
        stream,
        &mut mdc_args,
    )
}

type LayerTrace<'a> = (&'a mut Vec<(String, Vec<f32>)>, usize);

impl Qwen4Session {
    pub fn ensure_spec_state(&mut self) -> Result<(), String> {
        if self.spec.is_none() {
            let st = BatchedVerifyState::alloc(self)?;
            self.spec = Some(st);
        }
        Ok(())
    }

    pub fn download_batch_logits(&mut self, m_idx: usize) -> Result<Vec<f32>, String> {
        let sp = self.spec.as_ref().ok_or("spec state not initialized")?;
        let v = self.model.cfg.vocab_size;
        let mut raw = vec![0u8; v * 4];
        self.rt.sync_stream_fast()?;
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy)(
                    raw.as_mut_ptr() as *mut c_void,
                    (sp.logits_m.ptr + (m_idx * v * 4) as u64) as *const c_void,
                    v * 4,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "download_batch_logits",
        )?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    pub(crate) fn flush_pending_gdn_commit(&mut self) -> Result<(), String> {
        let Qwen4Session {
            spec: Some(sp),
            model,
            attn_states,
            adaptive,
            rt,
            ..
        } = self
        else {
            return Ok(());
        };
        let pn = sp.pending_gdn_n;
        if pn == 0 {
            return Ok(());
        }
        let pn_start = sp.pending_gdn_start;
        let prev_bank = sp.gdn_io_bank ^ 1;
        let cur_bank = sp.gdn_io_bank;
        let is_fused = sp.pending_gdn_fused;
        let gdn_mode = adaptive.gdn_mode();
        let use_rolesplit = gdn_mode == GdnStateMode::Bf16
            && std::env::var_os("BAREKRNL_GDN_NO_ROLESPLIT").is_none();
        let cfg = &model.cfg;
        let mut hidden_i = cfg.hidden_size as i32;
        let mut khi = cfg.linear_num_key_heads as i32;
        let mut vhi = cfg.linear_num_value_heads as i32;
        let mut ab_sk = 8i32;
        let mut eps = cfg.rms_norm_eps;
        let stream = rt.stream;

        let mut gdn_idx = 0usize;
        for l in 0..model.layers.len() {
            if let (
                Qwen4AttnWeights::Gdn {
                    in_proj_qkv,
                    in_proj_ab_f16,
                    conv1d_bf16,
                    a_log_bf16,
                    dt_bias_bf16,
                    norm_bf16,
                    ..
                },
                AttnState::Gdn(st),
            ) = (&model.layers[l].attn, &attn_states[l])
            {
                if is_fused {
                    let (kname, gdn_bx) = match gdn_mode {
                        GdnStateMode::Bf16 if use_rolesplit => ("gdn_verify_rolesplit_bf16_f32", 256u32),
                        GdnStateMode::Bf16 => ("gdn_verify_fused_m_bf16state_f32", 128u32),
                        GdnStateMode::F16 => ("gdn_verify_fused_m_f16state_f32", 128u32),
                        GdnStateMode::F32 => ("gdn_verify_fused_m_f32", 128u32),
                    };
                    let mut rq = 0u64;
                    let mut xm = 0u64;
                    let mut abw = in_proj_ab_f16.ptr;
                    let mut ch = st.conv_hist.ptr;
                    let mut cw = conv1d_bf16.ptr;
                    let mut zp = 0u64;
                    let mut osuh = 0u64;
                    let mut al = a_log_bf16.ptr;
                    let mut dtb = dt_bias_bf16.ptr;
                    let mut nw = norm_bf16.ptr;
                    let mut s_act = st.state.ptr;
                    let mut s_fork = 0u64;
                    let mut pend_buf = sp.gdn_pending_fused_layers[gdn_idx].ptr
                        + (sp.pending_gdn_slot_off * cfg.linear_num_value_heads * 260 * 4) as u64;
                    let mut xhout = 0u64;
                    let mut mptr = 0u64;
                    let mut pos0_i = 0i32;
                    let mut pni = pn as i32;
                    let mut pn_si = pn_start as i32;
                    let mut cbi = cur_bank as i32;
                    let mut bs_i = 0i32;
                    let mut m_zero = 0i32;
                    let mut f_args = [
                        &mut rq as *mut _ as *mut c_void,
                        &mut xm as *mut _ as *mut c_void,
                        &mut abw as *mut _ as *mut c_void,
                        &mut ch as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut zp as *mut _ as *mut c_void,
                        &mut osuh as *mut _ as *mut c_void,
                        &mut al as *mut _ as *mut c_void,
                        &mut dtb as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void,
                        &mut s_act as *mut _ as *mut c_void,
                        &mut s_fork as *mut _ as *mut c_void,
                        &mut pend_buf as *mut _ as *mut c_void,
                        &mut xhout as *mut _ as *mut c_void,
                        &mut mptr as *mut _ as *mut c_void,
                        &mut hidden_i as *mut _ as *mut c_void,
                        &mut khi as *mut _ as *mut c_void,
                        &mut vhi as *mut _ as *mut c_void,
                        &mut pos0_i as *mut _ as *mut c_void,
                        &mut pni as *mut _ as *mut c_void,
                        &mut pn_si as *mut _ as *mut c_void,
                        &mut cbi as *mut _ as *mut c_void,
                        &mut bs_i as *mut _ as *mut c_void,
                        &mut m_zero as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ];
                    rt.launch_kernel(
                        kname,
                        (cfg.linear_num_value_heads as u32, 1, 1),
                        (gdn_bx, 1, 1),
                        0,
                        stream,
                        &mut f_args,
                    )?;
                } else {
                    let cq_base = sp.qkv_conv_m_layers[gdn_idx].ptr + (prev_bank * sp.qkv_bank_stride * 4) as u64;
                    let abp_base = sp.ab_part_m_layers[gdn_idx].ptr + (prev_bank * sp.ab_bank_stride * 4) as u64;
                    let kname = match gdn_mode {
                        GdnStateMode::Bf16 => "gdn_step_commit_k_bf16state_f32",
                        GdnStateMode::F16 => "gdn_step_commit_k_f16state_f32",
                        GdnStateMode::F32 => "gdn_step_commit_k_f32",
                    };
                    let slices: [(u64, u64, usize); 2] = if pn_start > 0 && pn > 1 {
                        let q_off = (pn_start * in_proj_qkv.out_dim * 4) as u64;
                        let ab_off = (pn_start * 8 * 2 * cfg.linear_num_value_heads * 4) as u64;
                        [(cq_base, abp_base, 1), (cq_base + q_off, abp_base + ab_off, pn - 1)]
                    } else {
                        [(cq_base, abp_base, pn), (0, 0, 0)]
                    };
                    for &(mut cq, mut abp, seg_n) in &slices {
                        if seg_n == 0 {
                            continue;
                        }
                        let mut al = a_log_bf16.ptr;
                        let mut dtb = dt_bias_bf16.ptr;
                        let mut nw = norm_bf16.ptr;
                        let mut s_act = st.state.ptr;
                        let mut pni = seg_n as i32;
                        let mut c_args = [
                            &mut cq as *mut _ as *mut c_void,
                            &mut abp as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut dtb as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut s_act as *mut _ as *mut c_void,
                            &mut khi as *mut _ as *mut c_void,
                            &mut vhi as *mut _ as *mut c_void,
                            &mut ab_sk as *mut _ as *mut c_void,
                            &mut pni as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        rt.launch_kernel(
                            kname,
                            (cfg.linear_num_value_heads as u32, 1, 1),
                            (512, 1, 1),
                            0,
                            stream,
                            &mut c_args,
                        )?;
                    }
                }
                gdn_idx += 1;
            }
        }
        sp.pending_gdn_n = 0;
        sp.pending_gdn_start = 0;
        sp.pending_gdn_slot_off = 0;
        sp.pending_gdn_fused = false;
        Ok(())
    }

    pub(crate) fn sync_spec_bank0_if_needed(&mut self) -> Result<(), String> {
        self.flush_pending_gdn_commit()
    }

    /// Pre-capture prefill, M=1..=8 verify, MTP, and greedy tree HIP graphs before HTTP bind.
    pub fn warmup_graphs(&mut self) -> Result<(), String> {
        self.model.wait_all_experts_ready()?;
        if self.model.is_gguf() {
            return Ok(()); // serial kernels only: no batched/spec graphs to warm
        }
        self.ensure_spec_state()?;
        for n in [16usize, 24, 32] {
            let warm_toks: Vec<u32> = (1u32..=(n as u32)).collect();
            let _ = self.prefill_chunked(&warm_toks, None)?;
            self.reset_state()?;
        }
        let embed_ptr = self.model.embed_tokens_bf16.ptr;
        let x_m_ptr = self.spec.as_ref().map_or(0, |sp| sp.x_m.ptr);
        if let (Some(df_model), Some(df_st)) = (self.dflash_model.as_ref(), self.dflash_state.as_mut()) {
            df_st.warmup_plans(&self.rt, df_model, embed_ptr, x_m_ptr, self.rt.stream)?;
        }
        let warm_lg: Vec<u32> = (1u32..=72).collect();
        let _ = self.prefill_chunked(&warm_lg, None)?;
        let warm_both_overlap = |sess: &mut Self| -> Result<(), String> {
            let _ = sess.warmup_spec_graphs(VERIFY_MAX_M);
            let saved_mtp = sess.spec.as_ref().map(|s| s.mtp_warmed_pos);
            if let Some(ref mut sp) = sess.spec {
                sp.mtp_warmed_pos = usize::MAX;
            }
            let _ = sess.warmup_spec_graphs(VERIFY_MAX_M);
            if let (Some(ref mut sp), Some(prev)) = (sess.spec.as_mut(), saved_mtp) {
                sp.mtp_warmed_pos = prev;
            }
            Ok(())
        };
        warm_both_overlap(self)?;
        if let Some(saved) = self.dflash_state.as_ref().map(|s| s.ctx_len) {
            if let Some(ref mut df_st) = self.dflash_state {
                df_st.ctx_len = 0;
            }
            warm_both_overlap(self)?;
            if let Some(ref mut df_st) = self.dflash_state {
                df_st.ctx_len = saved;
            }
        }
        self.calibrate_draft_costs_if_needed(&warm_lg)?;
        let _ = self.verify_and_commit_greedy_tree(
            4,
            &DraftPlan {
                tokens: vec![5, 6, 7],
                branch_b_start: 0,
                margin_buckets: Vec::new(),
            },
        )?;
        let _ = self.verify_and_commit_greedy_tree(
            5,
            &DraftPlan {
                tokens: Vec::new(),
                branch_b_start: 0,
                margin_buckets: Vec::new(),
            },
        )?;
        self.flush_pending_gdn_commit()?;
        self.reset_state()
    }

    fn calibrate_draft_costs_if_needed(&mut self, warm_toks: &[u32]) -> Result<(), String> {
        let should_cal = {
            let Some(ref sp) = self.spec else {
                return Ok(());
            };
            !sp.draft_costs_calibrated
                && std::env::var_os("BAREKRNL_SKIP_COST_CAL").is_none()
                && std::env::var_os("BAREKRNL_NO_GRAPH_WARMUP").is_none()
                && std::env::var_os("BAREKRNL_NO_VERIFY_GRAPH").is_none()
                && !verify_stage_prof_enabled()
                && self.model.is_all_experts_ready()
        };
        if !should_cal {
            return Ok(());
        }
        let mut v = self.spec.as_ref().unwrap().draft_costs.verify_ms;
        for &m in &[1usize, 2, 4, 6, 8] {
            if m <= warm_toks.len() && self.pos + m <= self.max_seq {
                let _ = self.forward_verify_batch(&warm_toks[..m])?;
                let t0 = Instant::now();
                let _ = self.forward_verify_batch(&warm_toks[..m])?;
                v[m] = t0.elapsed().as_secs_f32() * 1e3;
            }
        }
        v[3] = 0.5 * (v[2] + v[4]);
        v[5] = 0.5 * (v[4] + v[6]);
        v[7] = 0.5 * (v[6] + v[8]);

        let mut mtp_ms = self.spec.as_ref().unwrap().draft_costs.mtp_ms;
        if self.model.mtp.is_some() && self.pos > 0 {
            let (bucket, kind_flag, exec_opt) = {
                let sp = self.spec.as_ref().unwrap();
                let use_q2 = sp.mtp_lm_q2_data.is_some() && sp.mtp_lm_q2_sc.is_some();
                let use_full_exl3 = std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_some();
                let cfg = &self.model.cfg;
                let eval_vocab = if use_q2 && !use_full_exl3 {
                    65536usize.min(cfg.vocab_size)
                } else {
                    cfg.vocab_size
                };
                let kind_flag = if use_q2 && !use_full_exl3 {
                    if eval_vocab < cfg.vocab_size { 4u8 } else { 3u8 }
                } else {
                    0u8
                };
                let bucket = sp.h_m.ptr as usize;
                let exec_opt = {
                    let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                    cache.get(&GraphKey {
                        batch_tokens: 1,
                        proposal_kind: 0xC0 | u16::from(kind_flag),
                        kv_seq_bucket: bucket,
                    })
                };
                (bucket, kind_flag, exec_opt)
            };
            let _ = (bucket, kind_flag);
            if let Some(exec) = exec_opt {
                let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.launch(exec, self.rt.stream)?;
                self.rt.sync_stream_fast()?;
                let t0 = Instant::now();
                cache.launch(exec, self.rt.stream)?;
                self.rt.sync_stream_fast()?;
                mtp_ms = (t0.elapsed().as_secs_f32() * 1e3).clamp(0.10, 5.0);
            }
        }

        let cache_path = {
            let sp = self.spec.as_mut().unwrap();
            sp.draft_costs = DraftCosts { verify_ms: v, mtp_ms };
            sp.draft_costs_calibrated = true;
            sp.draft_costs_cache_path.clone()
        };
        if let Some(ref p) = cache_path {
            if let Err(e) = self.spec.as_ref().unwrap().draft_costs.save_to_path(p) {
                eprintln!("[barekrnl] warning: failed saving DraftCosts cache to {}: {e}", p.display());
            } else {
                eprintln!(
                    "[barekrnl] calibrated DraftCosts verify_ms=[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}] mtp_ms={:.2} -> {}",
                    v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], mtp_ms, p.display()
                );
            }
        }
        Ok(())
    }

    pub(crate) fn invalidate_spec_graphs(&self) {
        let Some(ref sp) = self.spec else {
            return;
        };
        let Ok(mut cache) = self.rt.graphs.lock() else {
            return;
        };
        let bucket = sp.h_m.ptr as usize;
        for m_toks in 1..=VERIFY_MAX_M {
            for flags in 0u8..64 {
                for tree_mode in [false, true] {
                    cache.invalidate(GraphKey {
                        batch_tokens: m_toks,
                        proposal_kind: verify_graph_kind(tree_mode, flags),
                        kv_seq_bucket: bucket,
                    });
                }
            }
        }
        for flags in 0u8..16 {
            cache.invalidate(GraphKey {
                batch_tokens: 1,
                proposal_kind: 0xC0 | u16::from(flags),
                kv_seq_bucket: bucket,
            });
        }
    }

    fn write_batch_uma_inputs(
        &self,
        tokens: &[u32],
        pos0: usize,
        branch_b_start: usize,
    ) -> Result<(), String> {
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let m_toks = tokens.len();

        let tok_slice = unsafe {
            std::slice::from_raw_parts_mut(sp.tokens_m_uma.host_ptr() as *mut i32, m_toks)
        };
        for (dst, &src) in tok_slice.iter_mut().zip(tokens.iter()) {
            *dst = src as i32;
        }

        let meta_slice =
            unsafe { std::slice::from_raw_parts_mut(sp.batch_meta_uma.host_ptr() as *mut i32, 7) };
        meta_slice[0] = pos0 as i32;
        meta_slice[1] = m_toks as i32;
        meta_slice[2] = sp.pending_gdn_n as i32;
        meta_slice[3] = (sp.gdn_io_bank & 1) as i32;
        meta_slice[4] = branch_b_start as i32;
        meta_slice[5] = sp.pending_gdn_start as i32;
        meta_slice[6] = self.rope_pos_delta;

        if let Some(ptbl) = self.model.ple_table() {
            self.uma_ple_ring_stats.record_decode_step();
            let eos = cfg.eos_token_id;
            let ple_host = unsafe {
                std::slice::from_raw_parts_mut(sp.ple_e_m_uma.host_ptr() as *mut f32, m_toks * d)
            };
            let hist_at = |abs_p: isize| -> u32 {
                if abs_p < 0 {
                    eos
                } else {
                    self.token_history.get(abs_p as usize).copied().unwrap_or(eos)
                }
            };
            let tok_at = |abs_p: isize, local_m: usize| -> u32 {
                if abs_p < 0 {
                    eos
                } else {
                    let up = abs_p as usize;
                    if up >= pos0 {
                        tokens[up - pos0]
                    } else if local_m == 0 || up < self.token_history.len() {
                        hist_at(abs_p)
                    } else {
                        eos
                    }
                }
            };
            for (m, &u0) in tokens.iter().enumerate() {
                let (prev1, prev2, allow_p1, allow_p2) = if branch_b_start > 0 && m >= branch_b_start {
                    let lm = 1 + (m - branch_b_start);
                    let p1 = if lm == 1 { tokens[0] } else { tokens[m - 1] };
                    let p2 = if lm == 1 {
                        hist_at(pos0 as isize - 1)
                    } else if lm == 2 {
                        tokens[0]
                    } else {
                        tokens[m - 2]
                    };
                    (p1, p2, true, (pos0 + lm) >= 2)
                } else {
                    let p_i = (pos0 + m) as isize;
                    (tok_at(p_i - 1, m), tok_at(p_i - 2, m), p_i != 0, p_i >= 2)
                };
                let u1 = if !allow_p1 || prev1 == eos { eos } else { prev1 };
                let u2 = if !allow_p2 || u1 == eos || prev2 == eos {
                    eos
                } else {
                    prev2
                };
                ptbl.gather_token(u0, u1, u2, &mut ple_host[m * d..(m + 1) * d])?;
            }
        }
        Ok(())
    }

    /// Execute `M` tokens `[pos0 .. pos0 + M - 1]` (`M <= 16`) leaving GDN/PLE state untouched until `commit_verify_batch`.
    pub fn forward_verify_batch(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.forward_verify_batch_mode(tokens, false, 0, None)
    }

    fn forward_verify_batch_inner(
        &mut self,
        tokens: &[u32],
        trace: Option<LayerTrace<'_>>,
    ) -> Result<(), String> {
        self.forward_verify_batch_mode(tokens, false, 0, trace)
    }

    fn forward_verify_batch_mode(
        &mut self,
        tokens: &[u32],
        with_verify: bool,
        branch_b_start: usize,
        trace: Option<LayerTrace<'_>>,
    ) -> Result<(), String> {
        let m_toks = tokens.len();
        if m_toks == 0 || m_toks > VERIFY_MAX_M {
            return Err(format!("invalid batch size {m_toks} (1..={VERIFY_MAX_M})"));
        }
        if !self.model.is_all_experts_ready() {
            let _ = self.model.wait_all_experts_ready()?;
        }
        self.ensure_spec_state()?;
        let pos0 = self.pos;
        if pos0 + m_toks > self.max_seq {
            return Err(format!(
                "pos {} exceeds max_seq {}",
                pos0 + m_toks,
                self.max_seq
            ));
        }
        self.ensure_kv_capacity(pos0 + m_toks)?;

        self.rt.sync_stream_fast()?;
        let will_use_fused_gdn = m_toks <= 8
            && std::env::var_os("BAREKRNL_GDN_UNFUSED").is_none()
            && std::env::var_os("BAREKRNL_NO_GDN_FUSED").is_none();
        {
            let sp_ref = self.spec.as_ref().unwrap();
            if sp_ref.pending_gdn_n > 0
                && (sp_ref.pending_gdn_fused != will_use_fused_gdn
                    || sp_ref.pending_gdn_slot_off != 0)
            {
                self.flush_pending_gdn_commit()?;
            }
        }
        self.spec.as_mut().unwrap().last_batch_fused_gdn = will_use_fused_gdn;
        self.write_batch_uma_inputs(tokens, pos0, branch_b_start)?;

        let bank = self.spec.as_ref().unwrap().gdn_io_bank & 1;
        let tree_mode = branch_b_start > 0;

        let la_cfg = if self.model.is_all_experts_ready()
            && std::env::var_os("BAREKRNL_LOOKAHEAD").is_some()
            && std::env::var_os("BAREKRNL_NO_LOOKAHEAD").is_none()
        {
            let sp = self.spec.as_ref().unwrap();
            match (
                sp.lookahead_state.as_ref(),
                sp.lookahead_stream,
                sp.lookahead_ready_ev,
                sp.lookahead_done_ev,
            ) {
                (Some(buf), Some(la_stream), Some(ready_ev), Some(done_ev)) => {
                    let blocks = std::env::var("BAREKRNL_LOOKAHEAD_BLOCKS")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(4);
                    if blocks > 0 {
                        let mib = std::env::var("BAREKRNL_LOOKAHEAD_MIB")
                            .ok()
                            .and_then(|v| v.parse::<u64>().ok())
                            .unwrap_or(24);
                        Some((buf.ptr, la_stream, ready_ev, done_ev, &sp.lookahead_epoch, blocks, mib << 20))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        let la_dbg = std::env::var_os("BAREKRNL_LA_DEBUG").is_some();
        let start_lookahead = |rt: &HipRuntime, cfg_opt: Option<(u64, HipStream, HipEvent, HipEvent, &std::cell::Cell<u32>, u32, u64)>, tag: &str| -> Result<(), String> {
            if let Some((state_ptr, la_stream, ready_ev, done_ev, epoch_cell, blocks, mut window_bytes)) = cfg_opt {
                let prev_epoch = epoch_cell.get();
                if prev_epoch > 0 {
                    rt.stream_wait_event(rt.stream, done_ev)?;
                }
                let mut epoch = prev_epoch.wrapping_add(1).max(1);
                epoch_cell.set(epoch);
                if la_dbg {
                    eprintln!("LA_DBG: before_start tag={tag} m_toks={m_toks} pos0={pos0} blocks={blocks} epoch={epoch}");
                }
                let mut s_arg = state_ptr;
                let mut reset_args = [
                    &mut s_arg as *mut _ as *mut c_void,
                    &mut window_bytes as *mut _ as *mut c_void,
                    &mut epoch as *mut _ as *mut c_void,
                ];
                rt.launch_kernel(
                    "lookahead_reset_k",
                    (1, 1, 1),
                    (1, 1, 1),
                    0,
                    rt.stream,
                    &mut reset_args,
                )?;
                rt.record_event(ready_ev, rt.stream)?;
                rt.stream_wait_event(la_stream, ready_ev)?;
                let mut hold_args = [
                    &mut s_arg as *mut _ as *mut c_void,
                    &mut epoch as *mut _ as *mut c_void,
                ];
                rt.launch_kernel(
                    "lookahead_hold_k",
                    (blocks, 1, 1),
                    (256, 1, 1),
                    0,
                    la_stream,
                    &mut hold_args,
                )?;
                rt.record_event(done_ev, la_stream)?;
                if la_dbg {
                    eprintln!("LA_DBG: before_launch tag={tag} m_toks={m_toks} pos0={pos0} epoch={epoch}");
                }
            }
            Ok(())
        };

        let res = if std::env::var_os("BAREKRNL_NO_VERIFY_GRAPH").is_none()
            && !verify_stage_prof_enabled()
            && trace.is_none()
            && self.model.is_all_experts_ready()
        {
            let sp = self.spec.as_ref().unwrap();
            let overlap_mtp = self.can_overlap_mtp(m_toks, with_verify, tree_mode);
            let dflash_flag = if self.dflash_ready() { 32u8 } else { 0u8 };
            let flags = if self.adaptive.enabled { 4u8 } else { 0u8 }
                | if with_verify { 8u8 } else { 0u8 }
                | if overlap_mtp { 16u8 } else { 0u8 }
                | dflash_flag
                | if self.active_addons.lora_active.is_empty() { 0u8 } else { 1u8 };
            let key = GraphKey {
                batch_tokens: m_toks,
                proposal_kind: verify_graph_kind(tree_mode, flags),
                kv_seq_bucket: sp.h_m.ptr as usize,
            };
            let meta_dev = sp.batch_meta_uma.dev_ptr();
            let mut captured = false;
            let cg0 = if graph_stats_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            let exec = {
                let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.get_or_capture(key, self.rt.stream, |st| {
                    captured = true;
                    self.enqueue_verify_batch_on(
                        m_toks,
                        bank,
                        with_verify,
                        tree_mode,
                        pos0,
                        Some(meta_dev),
                        st,
                        None,
                    )
                })?
            };
            if let (true, Some(t0)) = (captured, cg0) {
                GRAPH_VERIFY_CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                GRAPH_VERIFY_CAPTURE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            start_lookahead(&self.rt, la_cfg, "graph")?;
            let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            cache.launch(exec, self.rt.stream)
        } else {
            start_lookahead(&self.rt, la_cfg, "eager")?;
            self.enqueue_verify_batch_on(
                m_toks,
                bank,
                with_verify,
                tree_mode,
                pos0,
                None,
                self.rt.stream,
                trace,
            )
        };

        if let Some((state_ptr, la_stream, ..)) = la_cfg {
            let mut s_arg = state_ptr;
            let mut stop_args = [&mut s_arg as *mut _ as *mut c_void];
            let stop_res = self.rt.launch_kernel(
                "lookahead_stop_k",
                (1, 1, 1),
                (1, 1, 1),
                0,
                self.rt.stream,
                &mut stop_args,
            );
            let sync_res = if la_dbg || std::env::var_os("BAREKRNL_LA_SYNC_STOP").is_some() {
                self.rt.api.check(
                    unsafe { (self.rt.api.hip_stream_synchronize)(la_stream) },
                    "la_sync_stop",
                )
            } else {
                Ok(())
            };
            if la_dbg {
                let mut st_host = LookaheadStateHost {
                    base: 0,
                    total: 0,
                    window: 0,
                    progress: 0,
                    fetched: 0,
                    next: 0,
                    active: 0,
                    hold: 0,
                    pad: 0,
                };
                if sync_res.is_ok() {
                    if let Some(ref buf) = self.spec.as_ref().unwrap().lookahead_state {
                        let _ = buf.download(unsafe {
                            std::slice::from_raw_parts_mut(
                                &mut st_host as *mut _ as *mut u8,
                                std::mem::size_of::<LookaheadStateHost>(),
                            )
                        });
                    }
                }
                let prog_mib = st_host.progress as f64 / 1048576.0;
                let fetch_mib = st_host.fetched as f64 / 1048576.0;
                let tot_mib = st_host.total as f64 / 1048576.0;
                eprintln!(
                    "LA_DBG: after_stop m_toks={m_toks} pos0={pos0} res_ok={} stop_ok={} sync_ok={} prog_mib={prog_mib:.1}/{tot_mib:.1} fetch_mib={fetch_mib:.1} next={} active={} hold={}",
                    res.is_ok(),
                    stop_res.is_ok(),
                    sync_res.is_ok(),
                    st_host.next,
                    st_host.active,
                    st_host.hold,
                );
            }
            res.and(stop_res).and(sync_res)
        } else {
            res
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_verify_batch_on(
        &self,
        m_toks: usize,
        bank: usize,
        with_verify: bool,
        tree_mode: bool,
        pos0: usize,
        meta_ptr_opt: Option<u64>,
        stream: HipStream,
        mut trace: Option<LayerTrace<'_>>,
    ) -> Result<(), String> {
        static PROF_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let prof_active = verify_stage_prof_enabled()
            && m_toks >= 4
            && PROF_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3;
        HC_PROF_ACTIVE.store(prof_active, std::sync::atomic::Ordering::Relaxed);
        if prof_active {
            HC_DOWN_PROF_NS.store(0, std::sync::atomic::Ordering::Relaxed);
            HC_MID_PROF_NS.store(0, std::sync::atomic::Ordering::Relaxed);
            HC_UP_PROF_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        }

        struct GpuProf {
            rt: Arc<HipRuntime>,
            events: Vec<HipEvent>,
            spans: Vec<(usize, usize, usize)>,
            last_idx: usize,
        }
        impl GpuProf {
            fn new(rt: Arc<HipRuntime>, stream: HipStream) -> Result<Self, String> {
                let ev0 = rt.create_event()?;
                rt.record_event(ev0, stream)?;
                Ok(Self {
                    rt,
                    events: vec![ev0],
                    spans: Vec::with_capacity(512),
                    last_idx: 0,
                })
            }
            fn new_event(&mut self) -> Result<usize, String> {
                let ev = self.rt.create_event()?;
                self.events.push(ev);
                Ok(self.events.len() - 1)
            }
            fn mark(&mut self, stream: HipStream, bucket: usize) -> Result<(), String> {
                let idx = self.new_event()?;
                let ev = self.events[idx];
                self.rt.record_event(ev, stream)?;
                self.spans.push((bucket, self.last_idx, idx));
                self.last_idx = idx;
                Ok(())
            }
        }
        impl Drop for GpuProf {
            fn drop(&mut self) {
                for &ev in &self.events {
                    unsafe {
                        self.rt.destroy_event(ev);
                    }
                }
            }
        }

        let mut gpu_prof = if prof_active {
            Some(GpuProf::new(self.rt.clone(), stream)?)
        } else {
            None
        };
        let prof_mark = |prof: &mut Option<GpuProf>, bucket: usize| -> Result<(), String> {
            if let Some(p) = prof.as_mut() {
                p.mark(stream, bucket)?;
            }
            Ok(())
        };

        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let gemv_k = if m_toks > 4 {
            "gemv_f16_m8_part_f32"
        } else {
            "gemv_f16_m_part_f32"
        };

        let mut emb_p = self.model.embed_tokens_bf16.ptr;
        let mut t_p = sp.tokens_m_uma.dev_ptr();
        let mut hm_p = sp.h_m.ptr;
        let mut di = d as i32;
        let mut si = s as i32;
        let mut emb_args = [
            &mut emb_p as *mut _ as *mut c_void,
            &mut t_p as *mut _ as *mut c_void,
            &mut hm_p as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "embed_tokens_m_f32",
            ((d as u32).div_ceil(256), s as u32, m_toks as u32),
            (256, 1, 1),
            0,
            stream,
            &mut emb_args,
        )?;
        let dump_hm = |hm_ptr: u64, pm: usize| -> Result<Vec<f32>, String> {
            self.rt.sync_stream_fast()?;
            let sd = s * d;
            let mut raw = vec![0u8; sd * 4];
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy)(
                        raw.as_mut_ptr() as *mut c_void,
                        (hm_ptr + (pm * sd * 4) as u64) as *const c_void,
                        sd * 4,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "dump h_m trace",
            )?;
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect())
        };
        if let Some((ref mut tr, pm)) = trace {
            tr.push(("embed".into(), dump_hm(sp.h_m.ptr, pm)?));
        }

        let ple_target_layer = cfg.ple_layer_ids.first().map(|id| id.saturating_sub(1));
        let mut gdn_idx = 0usize;

        for l in 0..self.model.layers.len() {
            let layer = &self.model.layers[l];
            if ple_target_layer == Some(l)
                && let Some(ref pw) = self.model.ple_weights
            {
                let mut kp_w = pw.key_proj_f16.ptr;
                let mut ep = sp.ple_e_m_uma.dev_ptr();
                let mut kp_out = sp.ple_k_m.ptr;
                let mut w_dim_i = (s * d) as i32;
                let mut mi = m_toks as i32;
                let mut pk_args = [
                    &mut kp_w as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                    &mut kp_out as *mut _ as *mut c_void,
                    &mut w_dim_i as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    gemv_k,
                    (((s * d) as u32).div_ceil(16), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut pk_args,
                )?;
                let mut vp_w = pw.value_proj_f16.ptr;
                let mut vp_out = sp.ple_v_m.ptr;
                let mut pv_args = [
                    &mut vp_w as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                    &mut vp_out as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    gemv_k,
                    ((d as u32).div_ceil(16), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut pv_args,
                )?;

                let mut nk = pw.norm_key_f16.ptr;
                let mut nq = pw.norm_query_f16.ptr;
                let mut nc = pw.norm_conv_f16.ptr;
                let mut um = sp.ple_u_m.ptr;
                let mut nm = sp.ple_n_m.ptr;
                let mut eps = cfg.rms_norm_eps;
                let mut ps_args = [
                    &mut kp_out as *mut _ as *mut c_void,
                    &mut vp_out as *mut _ as *mut c_void,
                    &mut hm_p as *mut _ as *mut c_void,
                    &mut nk as *mut _ as *mut c_void,
                    &mut nq as *mut _ as *mut c_void,
                    &mut nc as *mut _ as *mut c_void,
                    &mut um as *mut _ as *mut c_void,
                    &mut nm as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "ple_score_u_m_f32",
                    (s as u32, m_toks as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut ps_args,
                )?;

                let (mut ph_act, mut ph_tr) = (self.ple_hist.ptr, sp.ple_hist_trial.ptr);
                let mut cw = pw.conv1d_f16.ptr;
                if let Some(mut mptr) = meta_ptr_opt {
                    let mut pc_args = [
                        &mut hm_p as *mut _ as *mut c_void,
                        &mut um as *mut _ as *mut c_void,
                        &mut nm as *mut _ as *mut c_void,
                        &mut ph_act as *mut _ as *mut c_void,
                        &mut ph_tr as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut w_dim_i as *mut _ as *mut c_void,
                        &mut mptr as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "ple_conv_apply_m_meta_f32",
                        ((w_dim_i as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pc_args,
                    )?;
                } else {
                    let mut p0i = pos0 as i32;
                    let mut pc_args = [
                        &mut hm_p as *mut _ as *mut c_void,
                        &mut um as *mut _ as *mut c_void,
                        &mut nm as *mut _ as *mut c_void,
                        &mut ph_act as *mut _ as *mut c_void,
                        &mut ph_tr as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut w_dim_i as *mut _ as *mut c_void,
                        &mut p0i as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "ple_conv_apply_m_f32",
                        ((w_dim_i as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pc_args,
                    )?;
                }
                if let Some((ref mut tr, pm)) = trace {
                    tr.push((format!("l{l}_ple"), dump_hm(sp.h_m.ptr, pm)?));
                }
            }
            if l == 0 {
                prof_mark(&mut gpu_prof, 0)?;
            }

            run_hc_read_m(self, sp, &layer.attn_hc, sp.x_m.ptr, m_toks, stream)?;
            prof_mark(&mut gpu_prof, 1)?;
            if self.dflash_ready()
                && let Some(ref df_model) = self.dflash_model
                && let Some(tap_idx) = df_model.tap_mode.match_tap(&df_model.cfg.target_layer_ids, l, false)
            {
                let (mut xp, mut ap, mut mi, mut di, mut kt_i, mut ti_i) = (
                    sp.x_m.ptr,
                    sp.dflash_aux_m.ptr,
                    m_toks as i32,
                    d as i32,
                    df_model.cfg.target_layer_ids.len() as i32,
                    tap_idx as i32,
                );
                let mut t_args = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut kt_i as *mut _ as *mut c_void,
                    &mut ti_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "dflash_tap_copy_f32",
                    (m_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut t_args,
                )?;
            }

            match (&layer.attn, &self.attn_states[l]) {
                (
                    Qwen4AttnWeights::Gdn {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_ab_f16,
                        conv1d_bf16,
                        a_log_bf16,
                        dt_bias_bf16,
                        norm_bf16,
                        out_proj,
                    },
                    AttnState::Gdn(st),
                ) => {
                    let k_heads = cfg.linear_num_key_heads;
                    let v_heads = cfg.linear_num_value_heads;
                    let v_dim = v_heads * cfg.linear_value_head_dim;
                    let slots = [
                        (in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_qkv_m.ptr),
                        (in_proj_z.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_z_m.ptr),
                    ];
                    let gguf_gdn = in_proj_qkv.ggml != 0;
                    if gguf_gdn {
                        if m_toks > 8 {
                            return Err("GGUF batched verify supports at most 8 tokens".into());
                        }
                        launch_gguf_gemm_m(&self.rt, in_proj_qkv, sp.x_m.ptr, sp.qkv_raw_m_layers[gdn_idx].ptr, m_toks, stream)?;
                        launch_gguf_gemm_m(&self.rt, in_proj_z, sp.x_m.ptr, sp.z_m.ptr, m_toks, stream)?;
                    } else {
                        self.rt.launch_hadamard128_in_m(sp.x_m.ptr, 0, &slots, d as i32, m_toks, stream)?;
                    }
                    let use_wmma16 = (9..=16).contains(&m_toks)
                        && in_proj_qkv.out_dim.is_multiple_of(128)
                        && in_proj_z.out_dim.is_multiple_of(128);
                    let use_dual_q = !use_wmma16
                        && !self.rt.aux_stream.is_null()
                        && std::env::var_os("BAREKRNL_SPEC_NO_DUAL_QUEUE").is_none()
                        && sp.layer_ring_qkv_m[l].is_some()
                        && sp.layer_ring_z_m[l].is_some();
                    if gguf_gdn {
                    } else if ((9..=16).contains(&m_toks) || sp.layer_ring_in_m[l].is_none())
                        && in_proj_qkv.out_dim.is_multiple_of(128)
                        && in_proj_z.out_dim.is_multiple_of(128)
                    {
                        launch_exl3_wmma_m16(
                            &self.rt,
                            in_proj_qkv,
                            sp.xh_qkv_m.ptr,
                            sp.qkv_raw_m_layers[gdn_idx].ptr,
                            0,
                            0,
                            m_toks,
                            0,
                            stream,
                        )?;
                        launch_exl3_wmma_m16(
                            &self.rt,
                            in_proj_z,
                            sp.xh_z_m.ptr,
                            sp.z_m.ptr,
                            0,
                            0,
                            m_toks,
                            0,
                            stream,
                        )?;
                    } else if use_dual_q {
                        let rg_qkv = sp.layer_ring_qkv_m[l].as_ref().unwrap();
                        self.rt.launch_exl3_ring_flow_m_k2(
                            rg_qkv.jobs_dev.ptr,
                            rg_qkv.items_dev.ptr,
                            rg_qkv.n_items,
                            m_toks as i32,
                            rg_qkv.grid_x,
                            rg_qkv.max_k2,
                            stream,
                        )?;
                        self.rt.record_event(self.ev_qkv, stream)?;
                        self.rt.stream_wait_event(self.rt.aux_stream, self.ev_qkv)?;
                    } else {
                        let rg_in = sp.layer_ring_in_m[l]
                            .as_ref()
                            .ok_or("missing batch GDN ring_in")?;
                        self.rt.launch_exl3_ring_flow_m_k2(
                            rg_in.jobs_dev.ptr,
                            rg_in.items_dev.ptr,
                            rg_in.n_items,
                            m_toks as i32,
                            rg_in.grid_x,
                            rg_in.max_k2,
                            stream,
                        )?;
                    }
                    let gdn_stream = if use_dual_q { self.rt.aux_stream } else { stream };
                    let cur_bank = bank & 1;
                    let mut mi = m_toks as i32;
                    let use_fused_gdn = gguf_gdn || m_toks <= 8
                        && std::env::var_os("BAREKRNL_GDN_UNFUSED").is_none()
                        && std::env::var_os("BAREKRNL_NO_GDN_FUSED").is_none();
                    if use_fused_gdn {
                        prof_mark(&mut gpu_prof, 2)?;
                        let use_rolesplit = self.adaptive.gdn_mode() == GdnStateMode::Bf16
                            && std::env::var_os("BAREKRNL_GDN_NO_ROLESPLIT").is_none();
                        let (gdn_fused_k, gdn_fused_bx) = match self.adaptive.gdn_mode() {
                            GdnStateMode::Bf16 if use_rolesplit => ("gdn_verify_rolesplit_bf16_f32", 256u32),
                            GdnStateMode::Bf16 => ("gdn_verify_fused_m_bf16state_f32", 128u32),
                            GdnStateMode::F16 => ("gdn_verify_fused_m_f16state_f32", 128u32),
                            GdnStateMode::F32 => ("gdn_verify_fused_m_f32", 128u32),
                        };
                        let mut rq = sp.qkv_raw_m_layers[gdn_idx].ptr;
                        let mut xm = sp.x_m.ptr;
                        let mut abw = in_proj_ab_f16.ptr;
                        let mut ch = st.conv_hist.ptr;
                        let mut cw = conv1d_bf16.ptr;
                        let mut zp = if use_dual_q { 0u64 } else { sp.z_m.ptr };
                        let mut osuh = out_proj.suh.as_ref().map_or(0u64, |b| b.ptr);
                        let mut al = a_log_bf16.ptr;
                        let mut dtb = dt_bias_bf16.ptr;
                        let mut nw = norm_bf16.ptr;
                        let mut s_act = st.state.ptr;
                        let mut s_fork = sp.gdn_states_trial[gdn_idx].ptr;
                        let mut pend_buf = sp.gdn_pending_fused_layers[gdn_idx].ptr
                        + (sp.pending_gdn_slot_off * cfg.linear_num_value_heads * 260 * 4) as u64;
                        let mut gdn_out = if use_dual_q { sp.attn_out_m.ptr } else { sp.xh_out_m.ptr };
                        let mut mptr_arg = meta_ptr_opt.unwrap_or(0);
                        let mut hidden_i = cfg.hidden_size as i32;
                        let mut khi = k_heads as i32;
                        let mut vhi = v_heads as i32;
                        let mut pos0_i = pos0 as i32;
                        let mut pni = sp.pending_gdn_n as i32;
                        let mut pn_si = sp.pending_gdn_start as i32;
                        let mut cbi = cur_bank as i32;
                        let mut bs_i = 0i32;
                        let mut eps = cfg.rms_norm_eps;
                        let mut f_args = [
                            &mut rq as *mut _ as *mut c_void,
                            &mut xm as *mut _ as *mut c_void,
                            &mut abw as *mut _ as *mut c_void,
                            &mut ch as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void,
                            &mut zp as *mut _ as *mut c_void,
                            &mut osuh as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut dtb as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut s_act as *mut _ as *mut c_void,
                            &mut s_fork as *mut _ as *mut c_void,
                            &mut pend_buf as *mut _ as *mut c_void,
                            &mut gdn_out as *mut _ as *mut c_void,
                            &mut mptr_arg as *mut _ as *mut c_void,
                            &mut hidden_i as *mut _ as *mut c_void,
                            &mut khi as *mut _ as *mut c_void,
                            &mut vhi as *mut _ as *mut c_void,
                            &mut pos0_i as *mut _ as *mut c_void,
                            &mut pni as *mut _ as *mut c_void,
                            &mut pn_si as *mut _ as *mut c_void,
                            &mut cbi as *mut _ as *mut c_void,
                            &mut bs_i as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            gdn_fused_k,
                            (v_heads as u32, 1, 1),
                            (gdn_fused_bx, 1, 1),
                            0,
                            gdn_stream,
                            &mut f_args,
                        )?;
                        if use_dual_q {
                            self.rt.record_event(self.ev_gdn, self.rt.aux_stream)?;
                            let rg_z = sp.layer_ring_z_m[l].as_ref().unwrap();
                            self.rt.launch_exl3_ring_flow_m_k2(
                                rg_z.jobs_dev.ptr,
                                rg_z.items_dev.ptr,
                                rg_z.n_items,
                                m_toks as i32,
                                rg_z.grid_x,
                                rg_z.max_k2,
                                stream,
                            )?;
                            self.rt.stream_wait_event(stream, self.ev_gdn)?;
                        }
                        prof_mark(&mut gpu_prof, 3)?;
                    } else {
                        let mut wa = in_proj_ab_f16.ptr;
                        let mut xm = sp.x_m.ptr;
                        let ab_base = sp.ab_part_m_layers[gdn_idx].ptr;
                        let mut ab_rows = (2 * v_heads) as i32;
                        if let Some(mut mptr) = meta_ptr_opt {
                            let mut abp_base = ab_base;
                            let mut ab_stride_i = sp.ab_bank_stride as i32;
                            let mut ab_args = [
                                &mut wa as *mut _ as *mut c_void,
                                &mut xm as *mut _ as *mut c_void,
                                &mut abp_base as *mut _ as *mut c_void,
                                &mut ab_rows as *mut _ as *mut c_void,
                                &mut di as *mut _ as *mut c_void,
                                &mut mi as *mut _ as *mut c_void,
                                &mut mptr as *mut _ as *mut c_void,
                                &mut ab_stride_i as *mut _ as *mut c_void,
                            ];
                            let gemv_bank_k = if m_toks > 4 {
                                "gemv_f16_m8_part_bank_f32"
                            } else {
                                "gemv_f16_m_part_bank_f32"
                            };
                            self.rt.launch_kernel(
                                gemv_bank_k,
                                (((2 * v_heads) as u32).div_ceil(16), 8, 1),
                                (256, 1, 1),
                                0,
                                gdn_stream,
                                &mut ab_args,
                            )?;
                        } else {
                            let mut abp = ab_base + (cur_bank * sp.ab_bank_stride * 4) as u64;
                            let mut ab_args = [
                                &mut wa as *mut _ as *mut c_void,
                                &mut xm as *mut _ as *mut c_void,
                                &mut abp as *mut _ as *mut c_void,
                                &mut ab_rows as *mut _ as *mut c_void,
                                &mut di as *mut _ as *mut c_void,
                                &mut mi as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                gemv_k,
                                (((2 * v_heads) as u32).div_ceil(16), 8, 1),
                                (256, 1, 1),
                                0,
                                gdn_stream,
                                &mut ab_args,
                            )?;
                        }

                        let mut rq = sp.qkv_raw_m_layers[gdn_idx].ptr;
                        let qkv_base = sp.qkv_conv_m_layers[gdn_idx].ptr;
                        let mut ch = st.conv_hist.ptr;
                        let mut cw = conv1d_bf16.ptr;
                        let mut cdim = in_proj_qkv.out_dim as i32;
                        if let Some(mut mptr) = meta_ptr_opt {
                            let mut cq_base = qkv_base;
                            let mut qkv_stride_i = sp.qkv_bank_stride as i32;
                            let mut c_args = [
                                &mut rq as *mut _ as *mut c_void,
                                &mut cq_base as *mut _ as *mut c_void,
                                &mut ch as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void,
                                &mut cdim as *mut _ as *mut c_void,
                                &mut mptr as *mut _ as *mut c_void,
                                &mut qkv_stride_i as *mut _ as *mut c_void,
                                &mut mi as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_conv_silu_m_meta_bank_f32",
                                ((in_proj_qkv.out_dim as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                0,
                                gdn_stream,
                                &mut c_args,
                            )?;
                        } else {
                            let mut cq = qkv_base + (cur_bank * sp.qkv_bank_stride * 4) as u64;
                            let mut p0i = pos0 as i32;
                            let mut c_args = [
                                &mut rq as *mut _ as *mut c_void,
                                &mut cq as *mut _ as *mut c_void,
                                &mut ch as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void,
                                &mut cdim as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut mi as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_conv_silu_m_f32",
                                ((in_proj_qkv.out_dim as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                0,
                                gdn_stream,
                                &mut c_args,
                            )?;
                        }
                        if prof_active {
                            if use_dual_q {
                                self.rt.record_event(self.ev_gdn, self.rt.aux_stream)?;
                                self.rt.stream_wait_event(stream, self.ev_gdn)?;
                            }
                            prof_mark(&mut gpu_prof, 2)?;
                        }

                        let mut zp = if use_dual_q { 0u64 } else { sp.z_m.ptr };
                        let mut al = a_log_bf16.ptr;
                        let mut dtb = dt_bias_bf16.ptr;
                        let mut nw = norm_bf16.ptr;
                        let mut s_act = st.state.ptr;
                        let mut s_fork = sp.gdn_states_trial[gdn_idx].ptr;
                        let mut cq_base = qkv_base;
                        let mut abp_base = ab_base;
                        let mut aout = sp.attn_out_m.ptr;
                        let mut mptr_arg = meta_ptr_opt.unwrap_or(0);
                        let mut khi = k_heads as i32;
                        let mut vhi = v_heads as i32;
                        let mut ab_sk = 8i32;
                        let mut qkv_stride_i = sp.qkv_bank_stride as i32;
                        let mut ab_stride_i = sp.ab_bank_stride as i32;
                        let mut pni = sp.pending_gdn_n as i32;
                        let mut cbi = cur_bank as i32;
                        let mut eps = cfg.rms_norm_eps;
                        let mut g_args = [
                            &mut cq_base as *mut _ as *mut c_void,
                            &mut abp_base as *mut _ as *mut c_void,
                            &mut zp as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut dtb as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut s_act as *mut _ as *mut c_void,
                            &mut s_fork as *mut _ as *mut c_void,
                            &mut aout as *mut _ as *mut c_void,
                            &mut mptr_arg as *mut _ as *mut c_void,
                            &mut khi as *mut _ as *mut c_void,
                            &mut vhi as *mut _ as *mut c_void,
                            &mut ab_sk as *mut _ as *mut c_void,
                            &mut qkv_stride_i as *mut _ as *mut c_void,
                            &mut ab_stride_i as *mut _ as *mut c_void,
                            &mut pni as *mut _ as *mut c_void,
                            &mut cbi as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        let gdn_k = match self.adaptive.gdn_mode() {
                            GdnStateMode::Bf16 => "gdn_step_verify_deferred_m_bf16state_f32",
                            GdnStateMode::F16 => "gdn_step_verify_deferred_m_f16state_f32",
                            GdnStateMode::F32 => "gdn_step_verify_deferred_m_f32",
                        };
                        self.rt.launch_kernel(
                            gdn_k,
                            (v_heads as u32, 1, 1),
                            (512, 1, 1),
                            0,
                            gdn_stream,
                            &mut g_args,
                        )?;
                        if use_dual_q {
                            self.rt.record_event(self.ev_gdn, self.rt.aux_stream)?;
                            let rg_z = sp.layer_ring_z_m[l].as_ref().unwrap();
                            self.rt.launch_exl3_ring_flow_m_k2(
                                rg_z.jobs_dev.ptr,
                                rg_z.items_dev.ptr,
                                rg_z.n_items,
                                m_toks as i32,
                                rg_z.grid_x,
                                rg_z.max_k2,
                                stream,
                            )?;
                            self.rt.stream_wait_event(stream, self.ev_gdn)?;
                        }
                        prof_mark(&mut gpu_prof, 3)?;
                    }
                    if use_dual_q || !use_fused_gdn {
                        let o_slots = [(out_proj.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_out_m.ptr)];
                        self.rt.launch_hadamard128_in_m(
                            sp.attn_out_m.ptr,
                            if use_dual_q { sp.z_m.ptr } else { 0 },
                            &o_slots,
                            v_dim as i32,
                            m_toks,
                            stream,
                        )?;
                    }
                    if gguf_gdn {
                        // The fused GDN kernel leaves the gated output Hadamard-rotated in f16; undo it.
                        if !out_proj.in_dim.is_multiple_of(128) {
                            return Err("GGUF GDN out_proj input must be a multiple of 128".into());
                        }
                        let (mut xh, mut ao) = (sp.xh_out_m.ptr, sp.attn_out_m.ptr);
                        let (mut vd, mut mi) = (out_proj.in_dim as i32, m_toks as i32);
                        let mut uw_args = [
                            &mut xh as *mut _ as *mut c_void,
                            &mut ao as *mut _ as *mut c_void,
                            &mut vd as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "gguf_unwht128_f16_m_k",
                            ((out_proj.in_dim / 128) as u32, m_toks as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut uw_args,
                        )?;
                        run_gguf_out_m(self, sp, out_proj, sp.attn_out_m.ptr, m_toks, stream)?;
                    } else if ((9..=16).contains(&m_toks) || sp.layer_ring_out_m[l].is_none())
                        && out_proj.out_dim.is_multiple_of(128)
                    {
                        launch_exl3_wmma_m16(
                            &self.rt,
                            out_proj,
                            sp.xh_out_m.ptr,
                            0,
                            sp.h_m.ptr,
                            sp.hc_inj_m.ptr,
                            m_toks,
                            cfg.hc_count,
                            stream,
                        )?;
                    } else {
                        let rg_out = sp.layer_ring_out_m[l]
                            .as_ref()
                            .ok_or("missing batch GDN ring_out")?;
                        self.rt.launch_exl3_ring_flow_m_k2(
                            rg_out.jobs_dev.ptr,
                            rg_out.items_dev.ptr,
                            rg_out.n_items,
                            m_toks as i32,
                            rg_out.grid_x,
                            rg_out.max_k2,
                            stream,
                        )?;
                    }
                    gdn_idx += 1;
                    prof_mark(&mut gpu_prof, 4)?;
                }
                (
                    Qwen4AttnWeights::Qsa {
                        q_proj,
                        k_proj,
                        v_proj,
                        indexer_qk_proj,
                        o_proj,
                        q_norm_bf16,
                        k_norm_bf16,
                        indexer_q_norm_bf16,
                        indexer_k_norm_bf16,
                    },
                    AttnState::Qsa(st),
                ) => {
                    run_qsa_layer_m(
                        self,
                        sp,
                        q_proj,
                        k_proj,
                        v_proj,
                        indexer_qk_proj,
                        o_proj,
                        q_norm_bf16.ptr,
                        k_norm_bf16.ptr,
                        indexer_q_norm_bf16.ptr,
                        indexer_k_norm_bf16.ptr,
                        st,
                        &sp.layer_ring_in_m[l],
                        &sp.layer_ring_out_m[l],
                        pos0,
                        self.rope_pos_delta,
                        meta_ptr_opt,
                        m_toks,
                        false,
                        stream,
                    )?;
                    prof_mark(&mut gpu_prof, 5)?;
                }
                _ => return Err("attention layer/state mismatch".into()),
            }
            if let Some((ref mut tr, pm)) = trace {
                tr.push((format!("l{l}_attn"), dump_hm(sp.h_m.ptr, pm)?));
            }

            let prof_hc_idx = if let Some(ref mut p) = gpu_prof {
                Some(p.new_event()?)
            } else {
                None
            };
            let prof_hc_ev = prof_hc_idx.map(|idx| gpu_prof.as_ref().unwrap().events[idx]);
            run_moe_layer_m(
                self,
                sp,
                layer,
                self.sg_bases_layers[l].ptr,
                true,
                false,
                m_toks,
                prof_hc_ev,
                stream,
            )?;
            if let (Some(p), Some(hc_idx)) = (gpu_prof.as_mut(), prof_hc_idx) {
                let prev = p.last_idx;
                p.spans.push((6, prev, hc_idx));
                let moe_idx = p.new_event()?;
                let moe_ev = p.events[moe_idx];
                self.rt.record_event(moe_ev, stream)?;
                p.spans.push((7, hc_idx, moe_idx));
                p.last_idx = moe_idx;
            }
            if let Some((ref mut tr, pm)) = trace {
                tr.push((format!("l{l}_moe"), dump_hm(sp.h_m.ptr, pm)?));
            }
            if self.dflash_ready()
                && let Some(ref df_model) = self.dflash_model
                && let Some(tap_idx) = df_model.tap_mode.match_tap(&df_model.cfg.target_layer_ids, l, true)
            {
                let (mut h32, mut h16, mut ap, mut mi, mut si, mut di, mut mp_i, mut kt_i, mut ti_i) = (
                    sp.h_m.ptr,
                    0u64,
                    sp.dflash_aux_m.ptr,
                    m_toks as i32,
                    s as i32,
                    d as i32,
                    m_toks as i32,
                    df_model.cfg.target_layer_ids.len() as i32,
                    tap_idx as i32,
                );
                let mut m_args = [
                    &mut h32 as *mut _ as *mut c_void,
                    &mut h16 as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut mp_i as *mut _ as *mut c_void,
                    &mut kt_i as *mut _ as *mut c_void,
                    &mut ti_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "dflash_tap_hc_mean_f32",
                    (m_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut m_args,
                )?;
            }
        }

        run_hc_read_m(self, sp, &self.model.final_hc, sp.x_m.ptr, m_toks, stream)?;
        let overlap_mtp = self.can_overlap_mtp(m_toks, with_verify, tree_mode);
        if overlap_mtp {
            let aux_stream = self.rt.aux_stream;
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        sp.async_head_x_m.ptr as *mut c_void,
                        sp.x_m.ptr as *const c_void,
                        m_toks * d * 4,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "copy async_head_x_m",
            )?;
            self.rt.record_event(sp.ev_head_in, stream)?;
            self.rt.stream_wait_event(aux_stream, sp.ev_head_in)?;

            let lm_slots = [(
                self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
                sp.xh_lm_m.ptr,
            )];
            self.rt.launch_hadamard128_in_m(
                sp.async_head_x_m.ptr,
                0,
                &lm_slots,
                d as i32,
                m_toks,
                aux_stream,
            )?;
            if ((9..=16).contains(&m_toks) || sp.async_head_ring_m.is_none())
                && self.model.lm_head.out_dim.is_multiple_of(128)
            {
                launch_exl3_wmma_m16(
                    &self.rt,
                    &self.model.lm_head,
                    sp.xh_lm_m.ptr,
                    sp.logits_m.ptr,
                    0,
                    0,
                    m_toks,
                    0,
                    aux_stream,
                )?;
            } else {
                let rg_lm = sp
                    .async_head_ring_m
                    .as_ref()
                    .ok_or("missing async_head_ring_m")?;
                self.rt.launch_exl3_ring_flow_m_k2(
                    rg_lm.jobs_dev.ptr,
                    rg_lm.items_dev.ptr,
                    rg_lm.n_items,
                    m_toks as i32,
                    rg_lm.grid_x,
                    rg_lm.max_k2,
                    aux_stream,
                )?;
            }
            self.apply_lora_on(None, LoraTarget::LmHead, 0, sp.async_head_x_m.ptr, sp.logits_m.ptr, 0, m_toks, aux_stream)?;
            let mut lp = sp.logits_m.ptr;
            let mut pvp = sp.argmax_part_vals_m.ptr;
            let mut pip = sp.argmax_part_ids_m.ptr;
            let mut vs = cfg.vocab_size as i32;
            let mut ap_args = [
                &mut lp as *mut _ as *mut c_void,
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_partial_m_f32",
                (128, m_toks as u32, 1),
                (256, 1, 1),
                0,
                aux_stream,
                &mut ap_args,
            )?;
            let mut dt = sp.draft_tokens_uma.dev_ptr();
            let mut oa = sp.acc_tokens_uma.dev_ptr();
            let mut ol = sp.acc_len_uma.dev_ptr();
            let mut kl = (m_toks.saturating_sub(1)) as i32;
            let mut vf_args = [
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut dt as *mut _ as *mut c_void,
                &mut oa as *mut _ as *mut c_void,
                &mut ol as *mut _ as *mut c_void,
                &mut kl as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "verify_greedy_from_argmax_m",
                (1, 1, 1),
                (128, 1, 1),
                0,
                aux_stream,
                &mut vf_args,
            )?;
            self.rt.record_event(sp.ev_head_done, aux_stream)?;

            let mtp = self.model.mtp.as_ref().ok_or("MTP weights not loaded")?;
            let chunk_n = m_toks - 1;
            let w_dim = s * d;
            let e_norm = sp.mtp_e_norm.as_ref().unwrap().ptr;
            let h_norm = sp.mtp_h_norm.as_ref().unwrap().ptr;
            let xh_emb = sp.mtp_xh_emb.as_ref().unwrap().ptr;
            let xh_hid = sp.mtp_xh_hid.as_ref().unwrap().ptr;
            let e_proj = sp.mtp_e_proj.as_ref().unwrap().ptr;
            let h_proj = sp.mtp_h_proj.as_ref().unwrap().ptr;
            let mut emb_p = self.model.embed_tokens_bf16.ptr;
            let mut t_p = sp.tokens_m_uma.dev_ptr() + 4;
            let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
            let mut hin_p = sp.h_m.ptr;
            let mut nh_p = mtp.pre_fc_norm_hidden_f16.ptr;
            let mut eno = e_norm;
            let mut hno = h_norm;
            let mut di = d as i32;
            let mut wi = w_dim as i32;
            let mut eps = cfg.rms_norm_eps;
            let mut fn_args = [
                &mut emb_p as *mut _ as *mut c_void,
                &mut t_p as *mut _ as *mut c_void,
                &mut ne_p as *mut _ as *mut c_void,
                &mut hin_p as *mut _ as *mut c_void,
                &mut nh_p as *mut _ as *mut c_void,
                &mut eno as *mut _ as *mut c_void,
                &mut hno as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "mtp_fuse_norm_m_f32",
                (2, chunk_n as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut fn_args,
            )?;
            if mtp.fc_embedding.ggml != 0 {
                launch_gguf_gemm_m(&self.rt, &mtp.fc_embedding, e_norm, e_proj, chunk_n, stream)?;
                launch_gguf_gemm_m(&self.rt, &mtp.fc_hidden, h_norm, h_proj, chunk_n * s, stream)?;
            } else {
                self.rt.launch_hadamard128_in_m(
                    e_norm,
                    0,
                    &[(mtp.fc_embedding.suh.as_ref().map_or(0, |b| b.ptr), xh_emb)],
                    d as i32,
                    chunk_n,
                    stream,
                )?;
                self.rt.launch_hadamard128_in_m(
                    h_norm,
                    0,
                    &[(mtp.fc_hidden.suh.as_ref().map_or(0, |b| b.ptr), xh_hid)],
                    d as i32,
                    chunk_n * s,
                    stream,
                )?;
                let f8_part = sp.mtp_front8_part.as_ref().map_or(0, |b| b.ptr);
                let sk = front8_split_k();
                self.rt.launch_exl3_gemm_front8_splitk(
                    mtp.fc_embedding.trellis.ptr,
                    xh_emb,
                    mtp.fc_embedding.svh.as_ref().map_or(0, |b| b.ptr),
                    f8_part,
                    e_proj,
                    d as i32,
                    d as i32,
                    mtp.fc_embedding.k2 as i32,
                    chunk_n as i32,
                    sk,
                    stream,
                )?;
                self.rt.launch_exl3_gemm_front8_splitk(
                    mtp.fc_hidden.trellis.ptr,
                    xh_hid,
                    mtp.fc_hidden.svh.as_ref().map_or(0, |b| b.ptr),
                    f8_part,
                    h_proj,
                    d as i32,
                    d as i32,
                    mtp.fc_hidden.k2 as i32,
                    (chunk_n * s) as i32,
                    sk,
                    stream,
                )?;
            }
            let mut hm = sp.mtp_h_work_m.ptr;
            let mut hp = h_proj;
            let mut ep = e_proj;
            let mut mi = chunk_n as i32;
            let mut add_args = [
                &mut hm as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "mtp_add_stream_embed_m_f32",
                (((chunk_n * w_dim) as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut add_args,
            )?;
            run_hc_read_m_from(
                self,
                sp,
                &mtp.layer.attn_hc,
                sp.mtp_h_work_m.ptr,
                sp.x_m.ptr,
                chunk_n,
                stream,
            )?;
            let Qwen4AttnWeights::Qsa {
                q_proj,
                k_proj,
                v_proj,
                indexer_qk_proj,
                o_proj,
                q_norm_bf16,
                k_norm_bf16,
                indexer_q_norm_bf16,
                indexer_k_norm_bf16,
            } = &mtp.layer.attn
            else {
                return Err("MTP layer must be QSA".into());
            };
            let qst = sp.mtp_qsa_state.as_ref().unwrap();
            run_qsa_layer_m(
                self,
                sp,
                q_proj,
                k_proj,
                v_proj,
                indexer_qk_proj,
                o_proj,
                q_norm_bf16.ptr,
                k_norm_bf16.ptr,
                indexer_q_norm_bf16.ptr,
                indexer_k_norm_bf16.ptr,
                qst,
                &sp.mtp_ring_in,
                &sp.mtp_ring_out,
                pos0,
                0,
                meta_ptr_opt,
                chunk_n,
                true,
                stream,
            )?;
            self.rt.stream_wait_event(stream, sp.ev_head_done)?;
            return Ok(());
        }
        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        if self.model.lm_head.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &self.model.lm_head, sp.x_m.ptr, sp.logits_m.ptr, m_toks, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, m_toks, stream)?;
        }
        if self.model.lm_head.ggml != 0 {
        } else if ((9..=16).contains(&m_toks) || sp.lm_head_ring_m.is_none())
            && self.model.lm_head.out_dim.is_multiple_of(128)
        {
            launch_exl3_wmma_m16(
                &self.rt,
                &self.model.lm_head,
                sp.xh_lm_m.ptr,
                sp.logits_m.ptr,
                0,
                0,
                m_toks,
                0,
                stream,
            )?;
        } else {
            let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.jobs_dev.ptr,
                rg_lm.items_dev.ptr,
                rg_lm.n_items,
                m_toks as i32,
                rg_lm.grid_x,
                rg_lm.max_k2,
                stream,
            )?;
        }
        self.apply_lora_on(None, LoraTarget::LmHead, 0, sp.x_m.ptr, sp.logits_m.ptr, 0, m_toks, stream)?;
        prof_mark(&mut gpu_prof, 8)?;
        if let Some(p) = gpu_prof.take() {
            self.rt.sync_stream_fast()?;
            let mut totals_ms = [0.0f64; 9];
            for &(bucket, i0, i1) in &p.spans {
                let mut elapsed_ms = 0.0f32;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_event_elapsed_time)(
                            &mut elapsed_ms,
                            p.events[i0],
                            p.events[i1],
                        )
                    },
                    "hip_event_elapsed_time(stage_prof)",
                )?;
                totals_ms[bucket] += elapsed_ms as f64;
            }
            let ms_gdn = totals_ms[2] + totals_ms[3] + totals_ms[4];
            let sum_ms = totals_ms[0]
                + totals_ms[1]
                + ms_gdn
                + totals_ms[5]
                + totals_ms[6]
                + totals_ms[7]
                + totals_ms[8];
            eprintln!(
                "VERIFY_STAGE_PROF: m={} ple={:.2} hc_attn={:.2} gdn={:.2} qsa={:.2} hc_moe={:.2} moe={:.2} lm_head={:.2} sum={:.2}",
                m_toks,
                totals_ms[0],
                totals_ms[1],
                ms_gdn,
                totals_ms[5],
                totals_ms[6],
                totals_ms[7],
                totals_ms[8],
                sum_ms,
            );
            let hc_dn_ms = HC_DOWN_PROF_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            let hc_mid_ms = HC_MID_PROF_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            let hc_up_ms = HC_UP_PROF_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            HC_PROF_ACTIVE.store(false, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "VERIFY_SUB_PROF: hc_down={:.2} hc_mid={:.2} hc_up={:.2} gdn_qkv={:.2} gdn_z_step={:.2} gdn_out={:.2}",
                hc_dn_ms,
                hc_mid_ms,
                hc_up_ms,
                totals_ms[2],
                totals_ms[3],
                totals_ms[4],
            );
        }

        if with_verify {
            let mut lp = sp.logits_m.ptr;
            let mut pvp = sp.argmax_part_vals_m.ptr;
            let mut pip = sp.argmax_part_ids_m.ptr;
            let mut vs = cfg.vocab_size as i32;
            let mut ap_args = [
                &mut lp as *mut _ as *mut c_void,
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_partial_m_f32",
                (128, m_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ap_args,
            )?;

            if tree_mode {
                let mut oa = sp.acc_tokens_uma.dev_ptr();
                let mut mi = m_toks as i32;
                let mut am_args = [
                    &mut pvp as *mut _ as *mut c_void,
                    &mut pip as *mut _ as *mut c_void,
                    &mut oa as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "argmax_m_from_partial_f32",
                    (m_toks as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut am_args,
                )?;
            } else {
                let mut dt = sp.draft_tokens_uma.dev_ptr();
                let mut oa = sp.acc_tokens_uma.dev_ptr();
                let mut ol = sp.acc_len_uma.dev_ptr();
                let mut kl = (m_toks.saturating_sub(1)) as i32;
                let mut vf_args = [
                    &mut pvp as *mut _ as *mut c_void,
                    &mut pip as *mut _ as *mut c_void,
                    &mut dt as *mut _ as *mut c_void,
                    &mut oa as *mut _ as *mut c_void,
                    &mut ol as *mut _ as *mut c_void,
                    &mut kl as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "verify_greedy_from_argmax_m",
                    (1, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut vf_args,
                )?;
            }
        }
        Ok(())
    }

    /// Commit `n_acc` tokens (`1 <= n_acc <= m_toks`) from the most recent `forward_verify_batch`.
    pub fn commit_verify_batch(
        &mut self,
        batch_tokens: &[u32],
        n_acc: usize,
    ) -> Result<(), String> {
        self.commit_verify_batch_mode(batch_tokens, n_acc, 0, false)
    }

    fn commit_verify_batch_mode(
        &mut self,
        batch_tokens: &[u32],
        n_acc: usize,
        branch_b_start: usize,
        branch_b_won: bool,
    ) -> Result<(), String> {
        let m_toks = batch_tokens.len();
        if n_acc == 0 || n_acc > m_toks {
            return Err(format!("invalid n_acc={n_acc} for m_toks={m_toks}"));
        }
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let pos0 = self.pos;
        let stream = self.rt.stream;
        let active_branch_start = if branch_b_won && n_acc >= 2 {
            branch_b_start
        } else {
            0
        };
        let last_h_idx = if active_branch_start > 0 {
            active_branch_start + (n_acc - 2)
        } else {
            n_acc - 1
        };

        let sp = self.spec.as_mut().ok_or("spec state missing")?;

        // Save last accepted trunk H for native MTP chaining.
        let h_last_off = (last_h_idx * s * d * 4) as u64;
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    sp.mtp_h_trunk_last.ptr as *mut c_void,
                    (sp.h_m.ptr + h_last_off) as *const c_void,
                    s * d * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy mtp_h_trunk_last",
        )?;

        if active_branch_start > 0 && n_acc >= 3 {
            // Compact Branch B hidden states right after token 0 so `sync_mtp_batch` reads contiguously.
            let row_bytes = s * d * 4;
            for k in 0..(n_acc - 2) {
                let dst = sp.h_m.ptr + ((1 + k) * row_bytes) as u64;
                let src = sp.h_m.ptr + ((active_branch_start + k) * row_bytes) as u64;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            dst as *mut c_void,
                            src as *const c_void,
                            row_bytes,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "compact branch_b h_m",
                )?;
            }
        }

        if !cfg.ple_layer_ids.is_empty() && self.model.ple_weights.is_some() {
            let mut ph = self.ple_hist.ptr;
            let mut nm = sp.ple_n_m.ptr;
            let mut wi = (s * d) as i32;
            let mut p0i = pos0 as i32;
            let mut nai = n_acc as i32;
            if active_branch_start > 0 {
                let mut bsi = active_branch_start as i32;
                let mut args = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut nm as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void,
                    &mut p0i as *mut _ as *mut c_void,
                    &mut nai as *mut _ as *mut c_void,
                    &mut bsi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "ple_hist_commit_branch_f32",
                    ((wi as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            } else {
                let mut args = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut nm as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void,
                    &mut p0i as *mut _ as *mut c_void,
                    &mut nai as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "ple_hist_commit_k_f32",
                    ((wi as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }

        let mut gdn_idx = 0usize;
        let mut max_c_dim = 0usize;
        let desc_host = sp
            .gdn_conv_commit_descs
            .host_ptr
            .ok_or("gdn_conv_commit_descs missing host_ptr")?
            as *mut GdnConvCommitDesc;
        let desc_cap = sp.gdn_conv_commit_descs.bytes / std::mem::size_of::<GdnConvCommitDesc>();
        let mut conv_commit_descs = Vec::with_capacity(self.model.layers.len());
        let kv_row_bytes = cfg.num_key_value_heads * cfg.head_dim * if self.qsa_kv_f16 { 2 } else { 4 };
        let idx_row_bytes = cfg.indexer_head_dim * 4;
        for l in 0..self.model.layers.len() {
            match (&self.model.layers[l].attn, &mut self.attn_states[l]) {
                (
                    Qwen4AttnWeights::Gdn { in_proj_qkv, .. },
                    AttnState::Gdn(st),
                ) => {
                    conv_commit_descs.push(GdnConvCommitDesc {
                        conv_hist_active: st.conv_hist.ptr,
                        raw_qkv_m: sp.qkv_raw_m_layers[gdn_idx].ptr,
                        c_dim: in_proj_qkv.out_dim as i32,
                        pad: 0,
                    });
                    max_c_dim = max_c_dim.max(in_proj_qkv.out_dim);
                    gdn_idx += 1;
                }
                (Qwen4AttnWeights::Qsa { .. }, AttnState::Qsa(qst)) if active_branch_start > 0 => {
                    for r in 0..(n_acc - 1) {
                        let src_row = pos0 + active_branch_start + r;
                        let dst_row = pos0 + 1 + r;
                        for (buf_ptr, rbytes, label) in [
                            (qst.k_cache.ptr, kv_row_bytes, "shift branch_b qsa k"),
                            (qst.v_cache.ptr, kv_row_bytes, "shift branch_b qsa v"),
                            (qst.idx_k_raw.ptr, idx_row_bytes, "shift branch_b qsa idx_k"),
                        ] {
                            self.rt.api.check(
                                unsafe {
                                    (self.rt.api.hip_memcpy_async)(
                                        (buf_ptr + (dst_row * rbytes) as u64) as *mut c_void,
                                        (buf_ptr + (src_row * rbytes) as u64) as *const c_void,
                                        rbytes,
                                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        stream,
                                    )
                                },
                                label,
                            )?;
                        }
                    }
                }
                _ => {}
            }
        }
        if !conv_commit_descs.is_empty() {
            if conv_commit_descs.len() > desc_cap {
                return Err(format!(
                    "conv_commit_descs {} > cap {desc_cap}",
                    conv_commit_descs.len()
                ));
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    conv_commit_descs.as_ptr(),
                    desc_host,
                    conv_commit_descs.len(),
                );
            }
            self.rt.launch_gdn_conv_commit_all(
                sp.gdn_conv_commit_descs.ptr,
                conv_commit_descs.len() as i32,
                max_c_dim,
                pos0 as i32,
                n_acc as i32,
                active_branch_start as i32,
                stream,
            )?;
        }

        sp.gdn_io_bank ^= 1;
        sp.pending_gdn_n = n_acc;
        sp.pending_gdn_start = active_branch_start;
        sp.pending_gdn_slot_off = 0;
        sp.pending_gdn_fused = sp.last_batch_fused_gdn;
        self.resident_tokens.truncate(pos0);
        if active_branch_start > 0 {
            self.token_history.push(batch_tokens[0]);
            self.token_history
                .extend_from_slice(&batch_tokens[active_branch_start..active_branch_start + n_acc - 1]);
            self.resident_tokens.push(batch_tokens[0]);
            self.resident_tokens
                .extend_from_slice(&batch_tokens[active_branch_start..active_branch_start + n_acc - 1]);
        } else {
            self.token_history
                .extend_from_slice(&batch_tokens[..n_acc]);
            self.resident_tokens
                .extend_from_slice(&batch_tokens[..n_acc]);
        }
        self.pos += n_acc;
        Ok(())
    }

    /// Run `forward_verify_batch([anchor, drafts...])`, verify losslessly on GPU, commit accepted states,
    /// and return `accepted[0..acc_len]` (`1 <= acc_len <= K + 1`).
    pub fn verify_and_commit_greedy(
        &mut self,
        anchor_tok: u32,
        drafts: &[u32],
    ) -> Result<Vec<u32>, String> {
        let plan = DraftPlan {
            tokens: drafts.to_vec(),
            branch_b_start: 0,
            margin_buckets: Vec::new(),
        };
        let (acc, _, _) = self.verify_and_commit_greedy_tree(anchor_tok, &plan)?;
        Ok(acc)
    }

    /// Widest batched verify: the GGUF branches ride the fused m<=8 kernels only.
    pub(crate) fn verify_max_m(&self) -> usize {
        if self.model.is_gguf() { 8 } else { VERIFY_MAX_M }
    }

    fn can_overlap_mtp(&self, m_toks: usize, with_verify: bool, tree_mode: bool) -> bool {
        // ponytail: GGUF verify keeps the lm_head on the main stream; port the async head if it measurably pays.
        !self.model.is_gguf()
            && !verify_stage_prof_enabled()
            && with_verify
            && !tree_mode
            && !self.dflash_ready()
            && self.model.mtp.is_some()
            && (2..=VERIFY_MAX_M).contains(&m_toks)
            && !self.rt.aux_stream.is_null()
            && std::env::var_os("BAREKRNL_NO_ASYNC_HEAD").is_none()
    }

    pub(crate) fn dflash_draft_block(
        &mut self,
        anchor_tok: u32,
        max_d: usize,
        temperature: f32,
        seed: u64,
        step_counter: u64,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), String> {
        if max_d == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        self.ensure_spec_state()?;
        let df_model = self
            .dflash_model
            .as_ref()
            .ok_or_else(|| "DFlash2 model not attached".to_string())?;
        let df_st = self
            .dflash_state
            .as_mut()
            .ok_or_else(|| "DFlash2 state not initialized".to_string())?;
        let sp = self.spec.as_ref().unwrap();
        let d = self.model.cfg.hidden_size;
        let b_prop = (df_model.cfg.block_size - 1).min(VERIFY_MAX_M);
        let n_eval = max_d.clamp(1, b_prop);
        let stream = self.rt.stream;
        let df_prof = dflash_prof_enabled();
        let t_all = if df_prof {
            self.rt.sync_stream_fast()?;
            Some(Instant::now())
        } else {
            None
        };

        df_st.draft_block_hidden(
            &self.rt,
            df_model,
            self.model.embed_tokens_bf16.ptr,
            anchor_tok,
            n_eval + 1,
            sp.x_m.ptr,
            stream,
        )?;
        let (body_ms, t_after_body) = if let Some(t0) = t_all {
            self.rt.sync_stream_fast()?;
            (t0.elapsed().as_secs_f64() * 1e3, Some(Instant::now()))
        } else {
            (0.0, None)
        };

        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        self.rt
            .launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, n_eval, stream)?;
        let (had_ms, t_after_had) = if let Some(t0) = t_after_body {
            self.rt.sync_stream_fast()?;
            (t0.elapsed().as_secs_f64() * 1e3, Some(Instant::now()))
        } else {
            (0.0, None)
        };
        let lm_tag: &'static str;
        let use_q2_head = sp.mtp_lm_q2_data.is_some()
            && sp.mtp_lm_q2_sc.is_some()
            && n_eval <= 8
            && std::env::var_os("BAREKRNL_DFLASH_Q2_HEAD").is_some();
        let eval_vocab = if use_q2_head && std::env::var_os("BAREKRNL_DFLASH_65K_VOCAB").is_some() {
            65536usize.min(self.model.cfg.vocab_size)
        } else {
            self.model.cfg.vocab_size
        };
        if use_q2_head {
            lm_tag = "q2";
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = eval_vocab as i32;
            let mut cols_i = d as i32;
            let mut mi = n_eval as i32;
            let mut q2_args = [
                &mut q2p as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut xhp as *mut _ as *mut c_void,
                &mut lp as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_q2_128_lmhead_m_f32",
                ((eval_vocab as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut q2_args,
            )?;
        } else if sp.dflash_lm_q4_data.is_some()
            && sp.dflash_lm_q4_sc.is_some()
            && n_eval <= 8
        {
            lm_tag = "q4";
            let mut q4p = sp.dflash_lm_q4_data.as_ref().unwrap().ptr;
            let mut scp = sp.dflash_lm_q4_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = self.model.cfg.vocab_size as i32;
            let mut cols_i = d as i32;
            let fixed_k = match n_eval {
                1 => Some("gemv_q4_64_f16in_m1_f32"),
                2 => Some("gemv_q4_64_f16in_m2_f32"),
                3 => Some("gemv_q4_64_f16in_m3_f32"),
                4 => Some("gemv_q4_64_f16in_m4_f32"),
                5 => Some("gemv_q4_64_f16in_m5_f32"),
                6 => Some("gemv_q4_64_f16in_m6_f32"),
                7 => Some("gemv_q4_64_f16in_m7_f32"),
                _ => None,
            };
            if let Some(kname) = fixed_k {
                let mut q4_args_6 = [
                    &mut q4p as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut xhp as *mut _ as *mut c_void,
                    &mut lp as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    kname,
                    ((self.model.cfg.vocab_size as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut q4_args_6,
                )?;
            } else {
                let mut mi = n_eval as i32;
                let mut q4_args = [
                    &mut q4p as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut xhp as *mut _ as *mut c_void,
                    &mut lp as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "gemv_q4_64_f16in_m8_f32",
                    ((self.model.cfg.vocab_size as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut q4_args,
                )?;
            }
        } else if ((9..=16).contains(&n_eval) || sp.lm_head_ring_m.is_none())
            && self.model.lm_head.out_dim.is_multiple_of(128)
        {
            lm_tag = "wmma";
            launch_exl3_wmma_m16(
                &self.rt,
                &self.model.lm_head,
                sp.xh_lm_m.ptr,
                sp.logits_m.ptr,
                0,
                0,
                n_eval,
                0,
                stream,
            )?;
        } else {
            lm_tag = "ring_m";
            let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.jobs_dev.ptr,
                rg_lm.items_dev.ptr,
                rg_lm.n_items,
                n_eval as i32,
                rg_lm.grid_x,
                rg_lm.max_k2,
                stream,
            )?;
        }
        let (lm_ms, t_after_lm) = if let Some(t0) = t_after_had {
            self.rt.sync_stream_fast()?;
            (t0.elapsed().as_secs_f64() * 1e3, Some(Instant::now()))
        } else {
            (0.0, None)
        };

        let rng_u = if temperature > 0.0 {
            let mut v = Vec::with_capacity(n_eval);
            for p in 0..n_eval {
                let r = philox4x32_10(
                    [step_counter as u32, p as u32, 0xDF1A_0001, n_eval as u32],
                    [seed as u32, (seed >> 32) as u32],
                );
                v.push(u32_to_uniform01(r[0]));
            }
            Some(v)
        } else {
            None
        };

        let (mut toks, mut q_probs) = df_st.select_candidates(
            &self.rt,
            df_model,
            sp.logits_m.ptr,
            anchor_tok,
            n_eval,
            eval_vocab,
            temperature,
            rng_u.as_deref(),
            stream,
        )?;
        if let Some(t0) = t_after_lm {
            self.rt.sync_stream_fast()?;
            let sel_ms = t0.elapsed().as_secs_f64() * 1e3;
            let total_ms = t_all.unwrap().elapsed().as_secs_f64() * 1e3;
            let call_id = DFLASH_PROF_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if call_id < 8 || call_id.is_multiple_of(16) {
                eprintln!(
                    "[DFLASH_PROF] call={} n_eval={} lm={} body_ms={:.3} had_ms={:.3} lm_ms={:.3} sel_ms={:.3} total_ms={:.3}",
                    call_id, n_eval, lm_tag, body_ms, had_ms, lm_ms, sel_ms, total_ms
                );
            }
        }
        let cap = max_d.min(toks.len());
        toks.truncate(cap);
        q_probs.truncate(cap);
        Ok((toks, q_probs))
    }

    pub(crate) fn dflash_commit_accepted(
        &mut self,
        accepted_len: usize,
        base_pos: usize,
    ) -> Result<(), String> {
        if accepted_len == 0 || self.active_addons.has_trunk_mods() {
            return Ok(());
        }
        let (Some(df_model), Some(df_st), Some(sp)) = (
            self.dflash_model.as_ref(),
            self.dflash_state.as_mut(),
            self.spec.as_ref(),
        ) else {
            return Ok(());
        };
        let stream = self.rt.stream;
        df_st.copy_aux_from_ptr(&self.rt, df_model, sp.dflash_aux_m.ptr, accepted_len, stream)?;
        df_st.ingest_target_context(&self.rt, df_model, accepted_len, base_pos, stream)
    }

    /// Run a single-token graphed `m=1` verify step for the final prefill token (`penult`)
    /// when DFlash2 is active, avoiding the ungraphed `B=1` prefill path while populating
    /// `dflash_aux_m`, ingesting into `dflash_state` (`ctx_len = pos + 1`), syncing `h_buf`,
    /// and committing GDN back to bank 0.
    pub(crate) fn prefill_last_token_with_dflash(
        &mut self,
        tok: u32,
        pos: usize,
    ) -> Result<u32, String> {
        let plan = DraftPlan {
            tokens: Vec::new(),
            branch_b_start: 0,
            margin_buckets: Vec::new(),
        };
        let (acc, _, _) = self.verify_and_commit_greedy_tree(tok, &plan)?;
        self.dflash_commit_accepted(1, pos)?;
        if let Some(ref sp) = self.spec {
            let w_dim = self.model.cfg.hc_count * self.model.cfg.hidden_size;
            let stream = self.rt.stream;
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        self.h_buf.ptr as *mut c_void,
                        sp.mtp_h_trunk_last.ptr as *const c_void,
                        w_dim * 4,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "prefill_last_token_with_dflash sync h_buf",
            )?;
        }
        self.flush_pending_gdn_commit()?;
        self.sync_spec_bank0_if_needed()?;
        Ok(*acc.first().ok_or("prefill_last_token_with_dflash: empty accepted")?)
    }

    pub(crate) fn verify_and_commit_greedy_tree(
        &mut self,
        anchor_tok: u32,
        plan: &DraftPlan,
    ) -> Result<(Vec<u32>, bool, bool), String> {
        static PROF_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let k_len = plan.tokens.len();
        let branch_b_start = plan.branch_b_start;
        let mut batch = Vec::with_capacity(k_len + 1);
        batch.push(anchor_tok);
        batch.extend_from_slice(&plan.tokens);

        self.ensure_spec_state()?;
        if !plan.tokens.is_empty() && branch_b_start == 0 {
            let sp = self.spec.as_ref().unwrap();
            let draft_slice = unsafe {
                std::slice::from_raw_parts_mut(sp.draft_tokens_uma.host_ptr() as *mut i32, k_len)
            };
            for (dst, &src) in draft_slice.iter_mut().zip(plan.tokens.iter()) {
                *dst = src as i32;
            }
        }

        let do_prof = std::env::var_os("BAREKRNL_SPEC_PROFILE").is_some()
            && PROF_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 5;
        let stream = self.rt.stream;
        let (ev0, ev1, ev2) = if do_prof {
            let e0 = self.rt.create_event()?;
            let e1 = self.rt.create_event()?;
            let e2 = self.rt.create_event()?;
            self.rt.record_event(e0, stream)?;
            (e0, e1, e2)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
        };

        let did_overlap_mtp = self.can_overlap_mtp(batch.len(), true, branch_b_start > 0);
        self.forward_verify_batch_mode(&batch, true, branch_b_start, None)?;
        if do_prof {
            self.rt.record_event(ev1, stream)?;
        }
        self.rt.sync_stream_fast()?;

        let (accepted, branch_b_won) = if branch_b_start > 0 {
            let sp = self.spec.as_ref().unwrap();
            let pred = unsafe {
                std::slice::from_raw_parts(sp.acc_tokens_uma.host_ptr() as *const u32, batch.len())
            };
            let y0 = pred[0];
            if branch_b_start > 1 && y0 == batch[1] {
                let mut acc = vec![y0];
                for idx in 1..branch_b_start {
                    let next_y = pred[idx];
                    acc.push(next_y);
                    if idx + 1 >= branch_b_start || next_y != batch[idx + 1] {
                        break;
                    }
                }
                (acc, false)
            } else if branch_b_start < batch.len() && y0 == batch[branch_b_start] {
                let mut acc = vec![y0];
                for idx in branch_b_start..batch.len() {
                    let next_y = pred[idx];
                    acc.push(next_y);
                    if idx + 1 >= batch.len() || next_y != batch[idx + 1] {
                        break;
                    }
                }
                (acc, true)
            } else {
                (vec![y0], false)
            }
        } else {
            let sp = self.spec.as_ref().unwrap();
            let acc_len = unsafe { *(sp.acc_len_uma.host_ptr() as *const i32) }
                .clamp(1, (k_len + 1) as i32) as usize;
            let acc_slice =
                unsafe { std::slice::from_raw_parts(sp.acc_tokens_uma.host_ptr() as *const u32, acc_len) };
            (acc_slice.to_vec(), false)
        };
        let acc_len = accepted.len();

        self.commit_verify_batch_mode(&batch, acc_len, branch_b_start, branch_b_won)?;
        if do_prof {
            self.rt.record_event(ev2, stream)?;
            self.rt.sync_stream_fast()?;
            let mut v_ms = 0.0f32;
            let mut c_ms = 0.0f32;
            self.rt.api.check(
                unsafe { (self.rt.api.hip_event_elapsed_time)(&mut v_ms, ev0, ev1) },
                "spec_prof verify elapsed",
            )?;
            self.rt.api.check(
                unsafe { (self.rt.api.hip_event_elapsed_time)(&mut c_ms, ev1, ev2) },
                "spec_prof commit elapsed",
            )?;
            unsafe {
                self.rt.destroy_event(ev0);
                self.rt.destroy_event(ev1);
                self.rt.destroy_event(ev2);
            }
            eprintln!(
                "SPEC_PROFILE: pos={} m_toks={} n_acc={} branch_b={} verify_gpu_ms={v_ms:.3} commit_gpu_ms={c_ms:.3}",
                self.pos - acc_len,
                batch.len(),
                acc_len,
                branch_b_won
            );
        }
        Ok((accepted, branch_b_won, did_overlap_mtp))
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_step_on(
        &self,
        h_in_ptr: u64,
        tok: u32,
        mtp_pos: usize,
        meta_ptr_opt: Option<u64>,
        need_logits: bool,
        eval_items: i32,
        eval_vocab: usize,
        copy_h_to_feed: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        self.enqueue_mtp_step_ex(
            h_in_ptr,
            tok,
            mtp_pos,
            meta_ptr_opt,
            need_logits,
            eval_items,
            eval_vocab,
            copy_h_to_feed,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_step_ex(
        &self,
        h_in_ptr: u64,
        tok: u32,
        mtp_pos: usize,
        meta_ptr_opt: Option<u64>,
        need_logits: bool,
        eval_items: i32,
        eval_vocab: usize,
        copy_h_to_feed: bool,
        force_full_exl3: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        let Some(ref mtp) = self.model.mtp else {
            return Err("MTP weights not loaded".into());
        };
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;

        let e_norm = sp.mtp_e_norm.as_ref().unwrap().ptr;
        let h_norm = sp.mtp_h_norm.as_ref().unwrap().ptr;
        let mut emb_p = self.model.embed_tokens_bf16.ptr;
        let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
        let mut hin_p = h_in_ptr;
        let mut nh_p = mtp.pre_fc_norm_hidden_f16.ptr;
        let mut eno = e_norm;
        let mut hno = h_norm;
        let mut di = d as i32;
        let mut wi = w_dim as i32;
        let mut eps = cfg.rms_norm_eps;
        if let Some(mut mptr) = meta_ptr_opt {
            let mut fn_args = [
                &mut emb_p as *mut _ as *mut c_void,
                &mut mptr as *mut _ as *mut c_void,
                &mut ne_p as *mut _ as *mut c_void,
                &mut hin_p as *mut _ as *mut c_void,
                &mut nh_p as *mut _ as *mut c_void,
                &mut eno as *mut _ as *mut c_void,
                &mut hno as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "mtp_fuse_norm_meta_f32",
                (2, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut fn_args,
            )?;
        } else {
            let mut tok_i = tok as i32;
            let mut fn_args = [
                &mut emb_p as *mut _ as *mut c_void,
                &mut tok_i as *mut _ as *mut c_void,
                &mut ne_p as *mut _ as *mut c_void,
                &mut hin_p as *mut _ as *mut c_void,
                &mut nh_p as *mut _ as *mut c_void,
                &mut eno as *mut _ as *mut c_void,
                &mut hno as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut wi as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "mtp_fuse_norm_f32",
                (2, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut fn_args,
            )?;
        }

        let xh_emb = sp.mtp_xh_emb.as_ref().unwrap().ptr;
        let xh_hid = sp.mtp_xh_hid.as_ref().unwrap().ptr;
        let e_proj = sp.mtp_e_proj.as_ref().unwrap().ptr;
        let h_proj = sp.mtp_h_proj.as_ref().unwrap().ptr;

        if mtp.fc_embedding.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &mtp.fc_embedding, e_norm, e_proj, 1, stream)?;
            launch_gguf_gemm_m(&self.rt, &mtp.fc_hidden, h_norm, h_proj, s, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(
                e_norm,
                0,
                &[(mtp.fc_embedding.suh.as_ref().map_or(0, |b| b.ptr), xh_emb)],
                d as i32,
                1,
                stream,
            )?;
            self.rt.launch_hadamard128_in_m(
                h_norm,
                0,
                &[(mtp.fc_hidden.suh.as_ref().map_or(0, |b| b.ptr), xh_hid)],
                d as i32,
                s,
                stream,
            )?;
            let f8_part = sp.mtp_front8_part.as_ref().map_or(0, |b| b.ptr);
            let sk = front8_split_k();
            self.rt.launch_exl3_gemm_front8_splitk(
                mtp.fc_embedding.trellis.ptr,
                xh_emb,
                mtp.fc_embedding.svh.as_ref().map_or(0, |b| b.ptr),
                f8_part,
                e_proj,
                d as i32,
                d as i32,
                mtp.fc_embedding.k2 as i32,
                1,
                sk,
                stream,
            )?;
            self.rt.launch_exl3_gemm_front8_splitk(
                mtp.fc_hidden.trellis.ptr,
                xh_hid,
                mtp.fc_hidden.svh.as_ref().map_or(0, |b| b.ptr),
                f8_part,
                h_proj,
                d as i32,
                d as i32,
                mtp.fc_hidden.k2 as i32,
                s as i32,
                sk,
                stream,
            )?;
        }

        let mut hm = sp.h_m.ptr;
        let mut hp = h_proj;
        let mut ep = e_proj;
        let mut add_args = [
            &mut hm as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "mtp_add_stream_embed_f32",
            ((w_dim as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut add_args,
        )?;

        run_hc_read_m(self, sp, &mtp.layer.attn_hc, sp.x_m.ptr, 1, stream)?;
        let Qwen4AttnWeights::Qsa {
            q_proj,
            k_proj,
            v_proj,
            indexer_qk_proj,
            o_proj,
            q_norm_bf16,
            k_norm_bf16,
            indexer_q_norm_bf16,
            indexer_k_norm_bf16,
        } = &mtp.layer.attn
        else {
            return Err("MTP layer must be QSA".into());
        };
        let qst = sp.mtp_qsa_state.as_ref().unwrap();
        run_qsa_layer_m(
            self,
            sp,
            q_proj,
            k_proj,
            v_proj,
            indexer_qk_proj,
            o_proj,
            q_norm_bf16.ptr,
            k_norm_bf16.ptr,
            indexer_q_norm_bf16.ptr,
            indexer_k_norm_bf16.ptr,
            qst,
            &sp.mtp_ring_in,
            &sp.mtp_ring_out,
            mtp_pos,
            0,
            meta_ptr_opt,
            1,
            false,
            stream,
        )?;
        run_moe_layer_m(
            self,
            sp,
            &mtp.layer,
            sp.mtp_sg_bases.as_ref().unwrap().ptr,
            true,
            true,
            1,
            None,
            stream,
        )?;

        if copy_h_to_feed {
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        sp.mtp_h_feed_buf.ptr as *mut c_void,
                        sp.h_m.ptr as *const c_void,
                        w_dim * 4,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "copy mtp h_m -> h_feed",
            )?;
        }

        if !need_logits {
            return Ok(());
        }

        run_hc_read_m(self, sp, &mtp.final_hc, sp.x_m.ptr, 1, stream)?;
        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        if self.model.lm_head.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &self.model.lm_head, sp.x_m.ptr, sp.logits_m.ptr, 1, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, 1, stream)?;
        }
        let use_q2_head = !force_full_exl3
            && sp.mtp_lm_q2_data.is_some()
            && sp.mtp_lm_q2_sc.is_some()
            && std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_none();
        if self.model.lm_head.ggml != 0 {
        } else if use_q2_head {
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = eval_vocab as i32;
            let mut cols_i = d as i32;
            let mut q2_args = [
                &mut q2p as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut xhp as *mut _ as *mut c_void,
                &mut lp as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_q2_128_lmhead_f32",
                ((eval_vocab as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut q2_args,
            )?;
            if std::env::var_os("BAREKRNL_MTP_RESCORE").is_some()
                && eval_vocab.is_multiple_of(128)
                && self.model.lm_head.in_dim.is_multiple_of(128)
                && self.model.lm_head.out_dim.is_multiple_of(128)
                && (eval_vocab / 128) <= 2048
            {
                let mut lp_r = sp.logits_m.ptr;
                let mut nblks_i = (eval_vocab / 128) as i32;
                let mut top8_p = sp.mtp_rescore_top8.ptr;
                let mut top8_args = [
                    &mut lp_r as *mut _ as *mut c_void,
                    &mut nblks_i as *mut _ as *mut c_void,
                    &mut top8_p as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "q2_block_top8_f32",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut top8_args,
                )?;
                let lm = &self.model.lm_head;
                let mut lm_tr = lm.trellis.ptr;
                let mut lm_svh = lm.svh.as_ref().map_or(0, |b| b.ptr);
                let mut xhp_r = sp.xh_lm_m.ptr;
                let mut top8_r = sp.mtp_rescore_top8.ptr;
                let mut lp_w = sp.logits_m.ptr;
                let mut in_di = lm.in_dim as i32;
                let mut out_di = lm.out_dim as i32;
                let mut k2_i = lm.k2 as i32;
                let mut cbi_i = lm.cb_id;
                let mut mode_i = if lm.is_front4x8 {
                    2i32
                } else if lm.is_front {
                    1i32
                } else {
                    0i32
                };
                let mut sk_i = lm.split_k.max(1) as i32;
                let mut rs_args = [
                    &mut lm_tr as *mut _ as *mut c_void,
                    &mut lm_svh as *mut _ as *mut c_void,
                    &mut xhp_r as *mut _ as *mut c_void,
                    &mut top8_r as *mut _ as *mut c_void,
                    &mut lp_w as *mut _ as *mut c_void,
                    &mut in_di as *mut _ as *mut c_void,
                    &mut out_di as *mut _ as *mut c_void,
                    &mut k2_i as *mut _ as *mut c_void,
                    &mut cbi_i as *mut _ as *mut c_void,
                    &mut mode_i as *mut _ as *mut c_void,
                    &mut sk_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "exl3_lm_head_rescore_top8_k",
                    (8, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut rs_args,
                )?;
            }
        } else {
            let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.jobs_dev.ptr,
                rg_lm.items_dev.ptr,
                eval_items,
                1,
                rg_lm.grid_x,
                rg_lm.max_k2,
                stream,
            )?;
        }

        let mut lp = sp.logits_m.ptr;
        let mut pvp = self.argmax_part_vals.ptr;
        let mut pip = self.argmax_part_ids.ptr;
        let mut pv2p = sp.mtp_argmax_part_v2.ptr;
        let mut pi2p = sp.mtp_argmax_part_i2.ptr;
        let mut vs = eval_vocab as i32;
        let mut ap_args = [
            &mut lp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut pv2p as *mut _ as *mut c_void,
            &mut pi2p as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "argmax_top2_partial_f32",
            (128, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ap_args,
        )?;
        let mut out_pair = self.argmax_out_uma.dev_ptr();
        let mut nparts = 128i32;
        let mut af_args = [
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut pv2p as *mut _ as *mut c_void,
            &mut pi2p as *mut _ as *mut c_void,
            &mut out_pair as *mut _ as *mut c_void,
            &mut nparts as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "argmax_top2_final_f32",
            (1, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut af_args,
        )
    }

    pub(crate) fn sync_mtp_batch(&mut self, h_src_ptr: u64, tokens: &[u32], base_pos: usize) -> Result<(), String> {
        self.sync_mtp_batch_into_qsa(None, h_src_ptr, tokens, base_pos)
    }

    pub(crate) fn sync_mtp_batch_into_qsa(
        &mut self,
        qsa_override: Option<&QsaLayerState>,
        h_src_ptr: u64,
        tokens: &[u32],
        base_pos: usize,
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.model.mtp.is_none() {
            return Err("MTP weights not loaded".into());
        }
        if qsa_override.is_none() {
            self.ensure_kv_capacity((base_pos + tokens.len()).min(self.max_seq))?;
        }
        let synced_prefix = if std::env::var_os("BAREKRNL_NO_MTP_PREFILL_SYNC").is_none() {
            self.sync_mtp_prefill_chunk(qsa_override, h_src_ptr, tokens, base_pos)?
        } else {
            0
        };
        if synced_prefix >= tokens.len() {
            return Ok(());
        }
        let h_src_ptr = h_src_ptr + (synced_prefix * self.model.cfg.hc_count * self.model.cfg.hidden_size * 4) as u64;
        let tokens = &tokens[synced_prefix..];
        let base_pos = base_pos + synced_prefix;
        let Some(ref mtp) = self.model.mtp else {
            return Err("MTP weights not loaded".into());
        };
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let stream = self.rt.stream;

        let super_cap = self.spec.as_ref().unwrap().mtp_sync_tokens_uma.len() / 4;
        let mut super_off = 0usize;
        while super_off < tokens.len() {
            if super_off > 0 {
                self.rt.sync_stream_fast()?;
            }
            let super_n = (tokens.len() - super_off).min(super_cap);
            let tok_slab = &self.spec.as_ref().unwrap().mtp_sync_tokens_uma;
            let tok_slice = unsafe {
                std::slice::from_raw_parts_mut(tok_slab.host_ptr() as *mut i32, super_n)
            };
            for (dst, &src) in tok_slice.iter_mut().zip(tokens[super_off..super_off + super_n].iter()) {
                *dst = src as i32;
            }
            let tok_dev_base = tok_slab.dev_ptr();

            let mut offset = 0usize;
            while offset < super_n {
                let chunk_n = (super_n - offset).min(self.verify_max_m());
                let global_off = super_off + offset;
                let sp = self.spec.as_ref().unwrap();
                let h_feed = sp.mtp_h_feed_buf.ptr;
                let src_chunk_ptr = h_src_ptr + (global_off * w_dim * 4) as u64;
                if src_chunk_ptr != h_feed {
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                h_feed as *mut c_void,
                                src_chunk_ptr as *const c_void,
                                chunk_n * w_dim * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "copy sync_mtp_batch h",
                    )?;
                }

                let e_norm = sp.mtp_e_norm.as_ref().unwrap().ptr;
                let h_norm = sp.mtp_h_norm.as_ref().unwrap().ptr;
                let xh_emb = sp.mtp_xh_emb.as_ref().unwrap().ptr;
                let xh_hid = sp.mtp_xh_hid.as_ref().unwrap().ptr;
                let e_proj = sp.mtp_e_proj.as_ref().unwrap().ptr;
                let h_proj = sp.mtp_h_proj.as_ref().unwrap().ptr;

                let mut emb_p = self.model.embed_tokens_bf16.ptr;
                let mut t_p = tok_dev_base + (offset * 4) as u64;
                let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
                let mut hin_p = h_feed;
                let mut nh_p = mtp.pre_fc_norm_hidden_f16.ptr;
                let mut eno = e_norm;
                let mut hno = h_norm;
                let mut di = d as i32;
                let mut wi = w_dim as i32;
                let mut eps = cfg.rms_norm_eps;
                let mut fn_args = [
                    &mut emb_p as *mut _ as *mut c_void,
                    &mut t_p as *mut _ as *mut c_void,
                    &mut ne_p as *mut _ as *mut c_void,
                    &mut hin_p as *mut _ as *mut c_void,
                    &mut nh_p as *mut _ as *mut c_void,
                    &mut eno as *mut _ as *mut c_void,
                    &mut hno as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "mtp_fuse_norm_m_f32",
                    (2, chunk_n as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut fn_args,
                )?;

                if mtp.fc_embedding.ggml != 0 {
                    launch_gguf_gemm_m(&self.rt, &mtp.fc_embedding, e_norm, e_proj, chunk_n, stream)?;
                    launch_gguf_gemm_m(&self.rt, &mtp.fc_hidden, h_norm, h_proj, chunk_n * s, stream)?;
                } else {
                    self.rt.launch_hadamard128_in_m(
                        e_norm,
                        0,
                        &[(mtp.fc_embedding.suh.as_ref().map_or(0, |b| b.ptr), xh_emb)],
                        d as i32,
                        chunk_n,
                        stream,
                    )?;
                    self.rt.launch_hadamard128_in_m(
                        h_norm,
                        0,
                        &[(mtp.fc_hidden.suh.as_ref().map_or(0, |b| b.ptr), xh_hid)],
                        d as i32,
                        chunk_n * s,
                        stream,
                    )?;
                    let f8_part = sp.mtp_front8_part.as_ref().map_or(0, |b| b.ptr);
                    let sk = front8_split_k();
                    self.rt.launch_exl3_gemm_front8_splitk(
                        mtp.fc_embedding.trellis.ptr,
                        xh_emb,
                        mtp.fc_embedding.svh.as_ref().map_or(0, |b| b.ptr),
                        f8_part,
                        e_proj,
                        d as i32,
                        d as i32,
                        mtp.fc_embedding.k2 as i32,
                        chunk_n as i32,
                        sk,
                        stream,
                    )?;
                    self.rt.launch_exl3_gemm_front8_splitk(
                        mtp.fc_hidden.trellis.ptr,
                        xh_hid,
                        mtp.fc_hidden.svh.as_ref().map_or(0, |b| b.ptr),
                        f8_part,
                        h_proj,
                        d as i32,
                        d as i32,
                        mtp.fc_hidden.k2 as i32,
                        (chunk_n * s) as i32,
                        sk,
                        stream,
                    )?;
                }

                let mut hm = sp.h_m.ptr;
                let mut hp = h_proj;
                let mut ep = e_proj;
                let mut mi = chunk_n as i32;
                let mut add_args = [
                    &mut hm as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "mtp_add_stream_embed_m_f32",
                    (((chunk_n * w_dim) as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut add_args,
                )?;

                run_hc_read_m(self, sp, &mtp.layer.attn_hc, sp.x_m.ptr, chunk_n, stream)?;
                let Qwen4AttnWeights::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    indexer_qk_proj,
                    o_proj,
                    q_norm_bf16,
                    k_norm_bf16,
                    indexer_q_norm_bf16,
                    indexer_k_norm_bf16,
                } = &mtp.layer.attn
                else {
                    return Err("MTP layer must be QSA".into());
                };
                let qst = qsa_override.unwrap_or_else(|| sp.mtp_qsa_state.as_ref().unwrap());
                run_qsa_layer_m(
                    self,
                    sp,
                    q_proj,
                    k_proj,
                    v_proj,
                    indexer_qk_proj,
                    o_proj,
                    q_norm_bf16.ptr,
                    k_norm_bf16.ptr,
                    indexer_q_norm_bf16.ptr,
                    indexer_k_norm_bf16.ptr,
                    qst,
                    &sp.mtp_ring_in,
                    &sp.mtp_ring_out,
                    base_pos + global_off,
                    0,
                    None,
                    chunk_n,
                    true,
                    stream,
                )?;
                offset += chunk_n;
            }
            super_off += super_n;
        }
        Ok(())
    }

    fn run_mtp_step_internal(
        &mut self,
        h_in_ptr: u64,
        tok: u32,
        mtp_pos: usize,
        need_logits: bool,
    ) -> Result<u32, String> {
        if self.model.mtp.is_none() {
            return Err("MTP weights not loaded".into());
        }
        self.ensure_kv_capacity((mtp_pos + 1).min(self.max_seq))?;
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let stream = self.rt.stream;
        let rg_lm = sp.lm_head_ring_m.as_ref();
        let ring_items = rg_lm.map_or(0, |r| r.n_items);
        let use_q2 = sp.mtp_lm_q2_data.is_some() && sp.mtp_lm_q2_sc.is_some();
        // Fast hot-vocab (0..32768 = 256 items) when Q2 head is disabled and BAREKRNL_MTP_FULL_VOCAB is unset.
        let use_hot = !use_q2
            && std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_none()
            && self.model.lm_head.split_k == 1
            && ring_items >= 256;
        let eval_items = if use_hot { 256 } else { ring_items };
        let eval_vocab = if use_hot { 32768usize } else { cfg.vocab_size };

        let can_graph = h_in_ptr == sp.mtp_h_feed_buf.ptr
            && self.model.is_all_experts_ready();

        if can_graph {
            self.rt.sync_stream_fast()?;
            let meta_slice = unsafe {
                std::slice::from_raw_parts_mut(sp.mtp_meta_uma.host_ptr() as *mut i32, 4)
            };
            meta_slice[0] = mtp_pos as i32;
            meta_slice[1] = tok as i32;
            let kind_flag = if !need_logits {
                2u8
            } else if use_q2 {
                3u8
            } else if use_hot {
                1u8
            } else {
                0u8
            };
            let key = GraphKey {
                batch_tokens: 1,
                proposal_kind: 0xC0 | u16::from(kind_flag),
                kv_seq_bucket: sp.h_m.ptr as usize,
            };
            let meta_dev = sp.mtp_meta_uma.dev_ptr();
            let exec = {
                let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.get_or_capture(key, stream, |st| {
                    self.enqueue_mtp_step_on(
                        h_in_ptr,
                        tok,
                        mtp_pos,
                        Some(meta_dev),
                        need_logits,
                        eval_items,
                        eval_vocab,
                        need_logits,
                        st,
                    )
                })?
            };
            let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            cache.launch(exec, stream)?;
        } else {
            let copy_feed = need_logits && h_in_ptr == sp.mtp_h_feed_buf.ptr;
            self.enqueue_mtp_step_on(
                h_in_ptr,
                tok,
                mtp_pos,
                None,
                need_logits,
                eval_items,
                eval_vocab,
                copy_feed,
                stream,
            )?;
        }

        if !need_logits {
            return Ok(0);
        }

        self.rt.sync_stream_fast()?;
        let res =
            unsafe { std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 2) };
        let mut best_id = res[0];
        let best_val = f32::from_bits(res[1]);
        if use_hot && best_val < 8.0 && ring_items > eval_items {
            let rg_lm = rg_lm.ok_or("missing lm_head_ring_m")?;
            let rem_items_ptr =
                rg_lm.items_dev.ptr + (eval_items as u64) * std::mem::size_of::<Exl3GemvItem>() as u64;
            let rem_n_items = ring_items - eval_items;
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.jobs_dev.ptr,
                rem_items_ptr,
                rem_n_items,
                1,
                rg_lm.grid_x.min(rem_n_items as u32),
                rg_lm.max_k2,
                stream,
            )?;
            let mut lp = self.spec.as_ref().unwrap().logits_m.ptr;
            let mut pvp = self.argmax_part_vals.ptr;
            let mut pip = self.argmax_part_ids.ptr;
            let mut full_vs = cfg.vocab_size as i32;
            let mut ap2 = [
                &mut lp as *mut _ as *mut c_void,
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut full_vs as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_partial_f32",
                (128, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ap2,
            )?;
            let mut out_pair = self.argmax_out_uma.dev_ptr();
            let mut nparts = 128i32;
            let mut af_args = [
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut out_pair as *mut _ as *mut c_void,
                &mut nparts as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_final_f32",
                (1, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut af_args,
            )?;
            self.rt.sync_stream_fast()?;
            best_id = unsafe { *(self.argmax_out_uma.host_ptr() as *const u32) };
        }
        Ok(best_id)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_eval_graph_step(
        &self,
        exec: HipGraphExec,
        stream: HipStream,
        use_q2: bool,
        use_full_exl3: bool,
        eval_vocab: usize,
        step_idx: usize,
        next_pos: usize,
    ) -> Result<(u32, f32, u32), String> {
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let meta_dev = sp.mtp_meta_uma.dev_ptr();
        let draft_dev = sp.draft_tokens_uma.dev_ptr();
        {
            let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            cache.launch(exec, stream)?;
        }
        let mut mp = meta_dev;
        let mut ap = self.argmax_out_uma.dev_ptr();
        let mut dp = draft_dev;
        let mut st_i = step_idx as i32;
        let mut np_i = next_pos as i32;
        let mut adv_args = [
            &mut mp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut st_i as *mut _ as *mut c_void,
            &mut np_i as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "mtp_advance_meta_f32",
            (1, 1, 1),
            (32, 1, 1),
            0,
            stream,
            &mut adv_args,
        )?;
        self.rt.sync_stream_fast()?;
        let res = unsafe {
            std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 5)
        };
        let mut tok = res[0];
        let best_val = f32::from_bits(res[1]);
        let mut margin = f32::from_bits(res[2]);
        let mut top2_id = res[4];
        let tail_thresh = *MTP_Q2_TAIL_THRESH.get_or_init(|| {
            std::env::var("BAREKRNL_MTP_Q2_TAIL_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(9.5)
        });
        if use_q2 && !use_full_exl3 && eval_vocab < cfg.vocab_size && best_val < tail_thresh {
            let tail_rows = cfg.vocab_size - eval_vocab;
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr + (eval_vocab * (d / 16) * 4) as u64;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr + (eval_vocab * (d / 128) * 2) as u64;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp_tail = sp.logits_m.ptr + (eval_vocab * 4) as u64;
            let mut rows_i = tail_rows as i32;
            let mut cols_i = d as i32;
            let mut q2_args = [
                &mut q2p as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut xhp as *mut _ as *mut c_void,
                &mut lp_tail as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_q2_128_lmhead_f32",
                ((tail_rows as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut q2_args,
            )?;
            let mut lp = sp.logits_m.ptr;
            let mut pvp = self.argmax_part_vals.ptr;
            let mut pip = self.argmax_part_ids.ptr;
            let mut pv2p = sp.mtp_argmax_part_v2.ptr;
            let mut pi2p = sp.mtp_argmax_part_i2.ptr;
            let mut full_vs = cfg.vocab_size as i32;
            let mut ap_args = [
                &mut lp as *mut _ as *mut c_void,
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut pv2p as *mut _ as *mut c_void,
                &mut pi2p as *mut _ as *mut c_void,
                &mut full_vs as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_top2_partial_f32",
                (128, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ap_args,
            )?;
            let mut out_pair = self.argmax_out_uma.dev_ptr();
            let mut nparts = 128i32;
            let mut af_args = [
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut pv2p as *mut _ as *mut c_void,
                &mut pi2p as *mut _ as *mut c_void,
                &mut out_pair as *mut _ as *mut c_void,
                &mut nparts as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_top2_final_f32",
                (1, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut af_args,
            )?;
            self.rt.launch_kernel(
                "mtp_advance_meta_f32",
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut adv_args,
            )?;
            self.rt.sync_stream_fast()?;
            let res2 = unsafe {
                std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 5)
            };
            tok = res2[0];
            margin = f32::from_bits(res2[2]);
            top2_id = res2[4];
        }
        Ok((tok, margin, top2_id))
    }

    pub(crate) fn flush_pending_mtp_sync(&mut self) -> Result<(), String> {
        let has_pending = self
            .spec
            .as_ref()
            .is_some_and(|sp| !sp.mtp_pending_tokens.is_empty());
        if !has_pending {
            return Ok(());
        }
        let (tokens, base_p, pend_h_ptr) = {
            let sp = self.spec.as_mut().unwrap();
            let toks = std::mem::take(&mut sp.mtp_pending_tokens);
            let bp = sp.mtp_pending_base_pos;
            sp.mtp_pending_base_pos = 0;
            (toks, bp, sp.mtp_pending_h_buf.ptr)
        };
        if self.model.mtp.is_some() && !tokens.is_empty() {
            self.sync_mtp_batch(pend_h_ptr, &tokens, base_p)?;
        }
        Ok(())
    }

    fn run_mtp_unified_step0(
        &mut self,
        next_tok: u32,
        use_q2: bool,
        use_full_exl3: bool,
        eval_vocab: usize,
        eval_items: i32,
    ) -> Result<(u32, f32, u32), String> {
        self.ensure_kv_capacity((self.pos + 1).min(self.max_seq))?;
        let Some(ref mtp) = self.model.mtp else {
            return Err("MTP weights not loaded".into());
        };
        let (pending_toks, base_pos) = {
            let sp = self.spec.as_mut().unwrap();
            let toks = std::mem::take(&mut sp.mtp_pending_tokens);
            let bp = sp.mtp_pending_base_pos;
            sp.mtp_pending_base_pos = 0;
            (toks, bp)
        };
        let n_sync = pending_toks.len();
        let r_tot = n_sync + 1;
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let stream = self.rt.stream;
        let sp = self.spec.as_ref().unwrap();

        self.rt.sync_stream_fast()?;
        let tok_slice = unsafe {
            std::slice::from_raw_parts_mut(sp.mtp_sync_tokens_uma.host_ptr() as *mut i32, r_tot)
        };
        for (dst, &src) in tok_slice.iter_mut().zip(pending_toks.iter()) {
            *dst = src as i32;
        }
        tok_slice[n_sync] = next_tok as i32;

        // Pack `mtp_h_trunk_last` right behind the `n_sync` pending H rows so `[0..r_tot]` is contiguous.
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    (sp.mtp_pending_h_buf.ptr + (n_sync * w_dim * 4) as u64) as *mut c_void,
                    sp.mtp_h_trunk_last.ptr as *const c_void,
                    w_dim * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "append trunk_last to mtp_pending_h_buf",
        )?;

        let e_norm = sp.mtp_e_norm.as_ref().unwrap().ptr;
        let h_norm = sp.mtp_h_norm.as_ref().unwrap().ptr;
        let xh_emb = sp.mtp_xh_emb.as_ref().unwrap().ptr;
        let xh_hid = sp.mtp_xh_hid.as_ref().unwrap().ptr;
        let e_proj = sp.mtp_e_proj.as_ref().unwrap().ptr;
        let h_proj = sp.mtp_h_proj.as_ref().unwrap().ptr;

        let mut emb_p = self.model.embed_tokens_bf16.ptr;
        let mut t_p = sp.mtp_sync_tokens_uma.dev_ptr();
        let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
        let mut hin_p = sp.mtp_pending_h_buf.ptr;
        let mut nh_p = mtp.pre_fc_norm_hidden_f16.ptr;
        let mut eno = e_norm;
        let mut hno = h_norm;
        let mut di = d as i32;
        let mut wi = w_dim as i32;
        let mut eps = cfg.rms_norm_eps;
        let mut fn_args = [
            &mut emb_p as *mut _ as *mut c_void,
            &mut t_p as *mut _ as *mut c_void,
            &mut ne_p as *mut _ as *mut c_void,
            &mut hin_p as *mut _ as *mut c_void,
            &mut nh_p as *mut _ as *mut c_void,
            &mut eno as *mut _ as *mut c_void,
            &mut hno as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "mtp_fuse_norm_m_f32",
            (2, r_tot as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut fn_args,
        )?;
        if mtp.fc_embedding.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &mtp.fc_embedding, e_norm, e_proj, r_tot, stream)?;
            launch_gguf_gemm_m(&self.rt, &mtp.fc_hidden, h_norm, h_proj, r_tot * s, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(
                e_norm,
                0,
                &[(mtp.fc_embedding.suh.as_ref().map_or(0, |b| b.ptr), xh_emb)],
                d as i32,
                r_tot,
                stream,
            )?;
            self.rt.launch_hadamard128_in_m(
                h_norm,
                0,
                &[(mtp.fc_hidden.suh.as_ref().map_or(0, |b| b.ptr), xh_hid)],
                d as i32,
                r_tot * s,
                stream,
            )?;
            let f8_part = sp.mtp_front8_part.as_ref().map_or(0, |b| b.ptr);
            let sk = front8_split_k();
            self.rt.launch_exl3_gemm_front8_splitk(
                mtp.fc_embedding.trellis.ptr,
                xh_emb,
                mtp.fc_embedding.svh.as_ref().map_or(0, |b| b.ptr),
                f8_part,
                e_proj,
                d as i32,
                d as i32,
                mtp.fc_embedding.k2 as i32,
                r_tot as i32,
                sk,
                stream,
            )?;
            self.rt.launch_exl3_gemm_front8_splitk(
                mtp.fc_hidden.trellis.ptr,
                xh_hid,
                mtp.fc_hidden.svh.as_ref().map_or(0, |b| b.ptr),
                f8_part,
                h_proj,
                d as i32,
                d as i32,
                mtp.fc_hidden.k2 as i32,
                (r_tot * s) as i32,
                sk,
                stream,
            )?;
        }

        let mut hm = sp.h_m.ptr;
        let mut hp = h_proj;
        let mut ep = e_proj;
        let mut mi = r_tot as i32;
        let mut add_args = [
            &mut hm as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "mtp_add_stream_embed_m_f32",
            (((r_tot * w_dim) as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut add_args,
        )?;

        run_hc_read_m(self, sp, &mtp.layer.attn_hc, sp.x_m.ptr, r_tot, stream)?;
        let Qwen4AttnWeights::Qsa {
            q_proj,
            k_proj,
            v_proj,
            indexer_qk_proj,
            o_proj,
            q_norm_bf16,
            k_norm_bf16,
            indexer_q_norm_bf16,
            indexer_k_norm_bf16,
        } = &mtp.layer.attn
        else {
            return Err("MTP layer must be QSA".into());
        };
        let qst = sp.mtp_qsa_state.as_ref().unwrap();
        run_qsa_layer_m(
            self,
            sp,
            q_proj,
            k_proj,
            v_proj,
            indexer_qk_proj,
            o_proj,
            q_norm_bf16.ptr,
            k_norm_bf16.ptr,
            indexer_q_norm_bf16.ptr,
            indexer_k_norm_bf16.ptr,
            qst,
            &sp.mtp_ring_in,
            &sp.mtp_ring_out,
            base_pos,
            0,
            None,
            r_tot,
            false,
            stream,
        )?;

        // MtpLastRowMoe: copy ONLY row `r_tot - 1` -> row 0, skip MoE on catch-up rows `0..n_sync-1`.
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    sp.h_m.ptr as *mut c_void,
                    (sp.h_m.ptr + ((r_tot - 1) * w_dim * 4) as u64) as *const c_void,
                    w_dim * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy mtp unified last row -> row 0",
        )?;
        run_moe_layer_m(
            self,
            sp,
            &mtp.layer,
            sp.mtp_sg_bases.as_ref().unwrap().ptr,
            true,
            true,
            1,
            None,
            stream,
        )?;
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    sp.mtp_h_feed_buf.ptr as *mut c_void,
                    sp.h_m.ptr as *const c_void,
                    w_dim * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy mtp unified h_m[0] -> h_feed",
        )?;

        run_hc_read_m(self, sp, &mtp.final_hc, sp.x_m.ptr, 1, stream)?;
        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        if self.model.lm_head.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &self.model.lm_head, sp.x_m.ptr, sp.logits_m.ptr, 1, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, 1, stream)?;
        }
        let use_q2_head = use_q2 && !use_full_exl3;
        if self.model.lm_head.ggml != 0 {
        } else if use_q2_head {
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = eval_vocab as i32;
            let mut cols_i = d as i32;
            let mut q2_args = [
                &mut q2p as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut xhp as *mut _ as *mut c_void,
                &mut lp as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_q2_128_lmhead_f32",
                ((eval_vocab as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut q2_args,
            )?;
            if std::env::var_os("BAREKRNL_MTP_RESCORE").is_some()
                && eval_vocab.is_multiple_of(128)
                && self.model.lm_head.in_dim.is_multiple_of(128)
                && self.model.lm_head.out_dim.is_multiple_of(128)
                && (eval_vocab / 128) <= 2048
            {
                let mut lp_r = sp.logits_m.ptr;
                let mut nblks_i = (eval_vocab / 128) as i32;
                let mut top8_p = sp.mtp_rescore_top8.ptr;
                let mut top8_args = [
                    &mut lp_r as *mut _ as *mut c_void,
                    &mut nblks_i as *mut _ as *mut c_void,
                    &mut top8_p as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "q2_block_top8_f32",
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut top8_args,
                )?;
                let lm = &self.model.lm_head;
                let mut lm_tr = lm.trellis.ptr;
                let mut lm_svh = lm.svh.as_ref().map_or(0, |b| b.ptr);
                let mut xhp_r = sp.xh_lm_m.ptr;
                let mut top8_r = sp.mtp_rescore_top8.ptr;
                let mut lp_w = sp.logits_m.ptr;
                let mut in_di = lm.in_dim as i32;
                let mut out_di = lm.out_dim as i32;
                let mut k2_i = lm.k2 as i32;
                let mut cbi_i = lm.cb_id;
                let mut mode_i = if lm.is_front4x8 {
                    2i32
                } else if lm.is_front {
                    1i32
                } else {
                    0i32
                };
                let mut sk_i = lm.split_k.max(1) as i32;
                let mut rs_args = [
                    &mut lm_tr as *mut _ as *mut c_void,
                    &mut lm_svh as *mut _ as *mut c_void,
                    &mut xhp_r as *mut _ as *mut c_void,
                    &mut top8_r as *mut _ as *mut c_void,
                    &mut lp_w as *mut _ as *mut c_void,
                    &mut in_di as *mut _ as *mut c_void,
                    &mut out_di as *mut _ as *mut c_void,
                    &mut k2_i as *mut _ as *mut c_void,
                    &mut cbi_i as *mut _ as *mut c_void,
                    &mut mode_i as *mut _ as *mut c_void,
                    &mut sk_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "exl3_lm_head_rescore_top8_k",
                    (8, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut rs_args,
                )?;
            }
        } else {
            let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.jobs_dev.ptr,
                rg_lm.items_dev.ptr,
                eval_items,
                1,
                rg_lm.grid_x,
                rg_lm.max_k2,
                stream,
            )?;
        }

        let mut lp = sp.logits_m.ptr;
        let mut pvp = self.argmax_part_vals.ptr;
        let mut pip = self.argmax_part_ids.ptr;
        let mut pv2p = sp.mtp_argmax_part_v2.ptr;
        let mut pi2p = sp.mtp_argmax_part_i2.ptr;
        let mut vs = eval_vocab as i32;
        let mut ap_args = [
            &mut lp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut pv2p as *mut _ as *mut c_void,
            &mut pi2p as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "argmax_top2_partial_f32",
            (128, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ap_args,
        )?;
        let mut out_pair = self.argmax_out_uma.dev_ptr();
        let mut nparts = 128i32;
        let mut af_args = [
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut pv2p as *mut _ as *mut c_void,
            &mut pi2p as *mut _ as *mut c_void,
            &mut out_pair as *mut _ as *mut c_void,
            &mut nparts as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "argmax_top2_final_f32",
            (1, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut af_args,
        )?;
        let meta_dev = sp.mtp_meta_uma.dev_ptr();
        let draft_dev = sp.draft_tokens_uma.dev_ptr();
        let mut mp = meta_dev;
        let mut ap = self.argmax_out_uma.dev_ptr();
        let mut dp = draft_dev;
        let mut st_i = 0i32;
        let mut np_i = self.pos as i32;
        let mut adv_args = [
            &mut mp as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut st_i as *mut _ as *mut c_void,
            &mut np_i as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "mtp_advance_meta_f32",
            (1, 1, 1),
            (32, 1, 1),
            0,
            stream,
            &mut adv_args,
        )?;
        self.rt.sync_stream_fast()?;
        let res = unsafe {
            std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 5)
        };
        let mut tok = res[0];
        let best_val = f32::from_bits(res[1]);
        let mut margin = f32::from_bits(res[2]);
        let mut top2_id = res[4];
        let tail_thresh = *MTP_Q2_TAIL_THRESH.get_or_init(|| {
            std::env::var("BAREKRNL_MTP_Q2_TAIL_THRESH")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(9.5)
        });
        if use_q2 && !use_full_exl3 && eval_vocab < cfg.vocab_size && best_val < tail_thresh {
            let tail_rows = cfg.vocab_size - eval_vocab;
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr + (eval_vocab * (d / 16) * 4) as u64;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr + (eval_vocab * (d / 128) * 2) as u64;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp_tail = sp.logits_m.ptr + (eval_vocab * 4) as u64;
            let mut rows_i = tail_rows as i32;
            let mut cols_i = d as i32;
            let mut q2_args = [
                &mut q2p as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut xhp as *mut _ as *mut c_void,
                &mut lp_tail as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_q2_128_lmhead_f32",
                ((tail_rows as u32).div_ceil(8), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut q2_args,
            )?;
            let mut full_vs = cfg.vocab_size as i32;
            let mut ap_full = [
                &mut lp as *mut _ as *mut c_void,
                &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void,
                &mut pv2p as *mut _ as *mut c_void,
                &mut pi2p as *mut _ as *mut c_void,
                &mut full_vs as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_top2_partial_f32",
                (128, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ap_full,
            )?;
            self.rt.launch_kernel(
                "argmax_top2_final_f32",
                (1, 1, 1),
                (128, 1, 1),
                0,
                stream,
                &mut af_args,
            )?;
            self.rt.launch_kernel(
                "mtp_advance_meta_f32",
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut adv_args,
            )?;
            self.rt.sync_stream_fast()?;
            let res2 = unsafe {
                std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 5)
            };
            tok = res2[0];
            margin = f32::from_bits(res2[2]);
            top2_id = res2[4];
        }
        Ok((tok, margin, top2_id))
    }

    pub(crate) fn mtp_draft_chain_tree(
        &mut self,
        next_tok: u32,
        k_steps: usize,
        draft_cal: &DraftCalibration,
    ) -> Result<DraftPlan, String> {
        if self.model.mtp.is_none() || k_steps == 0 || self.pos == 0 {
            return Ok(DraftPlan {
                tokens: Vec::new(),
                branch_b_start: 0,
                margin_buckets: Vec::new(),
            });
        }
        let need_seq = (self.pos + k_steps).min(self.max_seq);
        self.ensure_kv_capacity(need_seq)?;
        let d = self.model.cfg.hidden_size;
        let s = self.model.cfg.hc_count;
        let vocab_size = self.model.cfg.vocab_size;
        let stream = self.rt.stream;
        let (h_last_ptr, h_feed_ptr, meta_host_ptr, use_q2, hm_bucket, meta_dev, draft_dev, draft_host_ptr) = {
            let sp = self.spec.as_ref().unwrap();
            (
                sp.mtp_h_trunk_last.ptr,
                sp.mtp_h_feed_buf.ptr,
                sp.mtp_meta_uma.host_ptr(),
                sp.mtp_lm_q2_data.is_some() && sp.mtp_lm_q2_sc.is_some(),
                sp.h_m.ptr as usize,
                sp.mtp_meta_uma.dev_ptr(),
                sp.draft_tokens_uma.dev_ptr(),
                sp.draft_tokens_uma.host_ptr(),
            )
        };
        let h_save_ptr = h_feed_ptr + (s * d * 4) as u64;
        let meta_slice = unsafe {
            std::slice::from_raw_parts_mut(meta_host_ptr as *mut i32, 4)
        };
        meta_slice[0] = (self.pos - 1) as i32;
        meta_slice[1] = next_tok as i32;

        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    h_feed_ptr as *mut c_void,
                    h_last_ptr as *const c_void,
                    s * d * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy mtp h_feed",
        )?;

        let use_full_exl3 = std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_some();
        let can_chain_nosync = (use_q2 || use_full_exl3)
            && self.model.is_all_experts_ready()
            && k_steps <= VERIFY_MAX_M;

        if can_chain_nosync {
            let eval_items = self
                .spec
                .as_ref()
                .unwrap()
                .lm_head_ring_m
                .as_ref()
                .ok_or("missing lm_head_ring_m")?
                .n_items;
            let q2_hot_vocab = if use_q2 && !use_full_exl3 {
                match std::env::var("BAREKRNL_MTP_Q2_HOT").ok().and_then(|v| v.parse::<usize>().ok()) {
                    Some(0) => vocab_size,
                    Some(n) => ((n.clamp(128, vocab_size)) / 128) * 128,
                    None => 65536usize.min(vocab_size),
                }
            } else {
                vocab_size
            };
            let eval_vocab = q2_hot_vocab;
            let kind_flag = if use_q2 && !use_full_exl3 {
                if eval_vocab < vocab_size { 4u8 } else { 3u8 }
            } else {
                0u8
            };
            let key = GraphKey {
                batch_tokens: 1,
                proposal_kind: 0xC0 | u16::from(kind_flag),
                kv_seq_bucket: hm_bucket,
            };
            let mut captured = false;
            let cg0 = if graph_stats_enabled() {
                Some(Instant::now())
            } else {
                None
            };
            let exec = {
                let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.get_or_capture(key, stream, |st| {
                    captured = true;
                    self.enqueue_mtp_step_on(
                        h_feed_ptr,
                        next_tok,
                        self.pos - 1,
                        Some(meta_dev),
                        true,
                        eval_items,
                        eval_vocab,
                        true,
                        st,
                    )
                })?
            };
            if let (true, Some(t0)) = (captured, cg0) {
                GRAPH_MTP_CAPTURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                GRAPH_MTP_CAPTURE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }

            let conf_mode = std::env::var_os("BAREKRNL_MTP_NO_CONF").is_none();
            if conf_mode {
                let tau: f32 = std::env::var("BAREKRNL_MTP_TAU")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.85);
                let tau_step: f32 = std::env::var("BAREKRNL_MTP_TAU_STEP")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.25);
                let min_k: usize = std::env::var("BAREKRNL_MTP_MIN_K")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(3)
                    .min(k_steps);
                let cum_p_thresh: Option<f32> = std::env::var("BAREKRNL_MTP_CUM_P")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok());
                let alpha: f32 = std::env::var("BAREKRNL_MTP_ALPHA")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(1.0);
                let tau_fork: f32 = std::env::var("BAREKRNL_TREE_TAU")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.0);

                let use_unified_step0 = {
                    let sp_ref = self.spec.as_ref().unwrap();
                    !sp_ref.mtp_pending_tokens.is_empty()
                        && std::env::var_os("BAREKRNL_NO_MTP_UNIFIED").is_none()
                        && sp_ref.mtp_pending_tokens.len() + 1 <= VERIFY_MAX_M
                        && sp_ref.mtp_pending_base_pos + sp_ref.mtp_pending_tokens.len()
                            == self.pos - 1
                };
                if !use_unified_step0 {
                    self.flush_pending_mtp_sync()?;
                }
                let (tok0, margin0, b1) = if use_unified_step0 {
                    self.run_mtp_unified_step0(
                        next_tok,
                        use_q2,
                        use_full_exl3,
                        eval_vocab,
                        eval_items,
                    )?
                } else {
                    self.mtp_eval_graph_step(
                        exec,
                        stream,
                        use_q2,
                        use_full_exl3,
                        eval_vocab,
                        0,
                        self.pos,
                    )?
                };
                let do_fork = tau_fork > 0.0
                    && margin0 < tau_fork
                    && k_steps >= 3
                    && b1 != tok0
                    && (b1 as usize) < vocab_size;

                if do_fork {
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                h_save_ptr as *mut c_void,
                                h_feed_ptr as *const c_void,
                                s * d * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "save mtp post-step0 h",
                    )?;
                    let compact_tree = k_steps <= 4;
                    let max_a = if compact_tree { 2usize.min(k_steps) } else { 4usize.min(k_steps) };
                    let mut a_drafts = Vec::with_capacity(max_a);
                    a_drafts.push(tok0);
                    for step in 1..max_a {
                        let (tok, margin, _) = self.mtp_eval_graph_step(
                            exec,
                            stream,
                            use_q2,
                            use_full_exl3,
                            eval_vocab,
                            step,
                            self.pos + step,
                        )?;
                        a_drafts.push(tok);
                        if margin < tau + (step as f32) * tau_step {
                            break;
                        }
                    }
                    let max_b = if compact_tree {
                        k_steps.saturating_sub(a_drafts.len()).min(2)
                    } else {
                        (7usize.saturating_sub(a_drafts.len())).min(k_steps).min(3)
                    };
                    if max_b == 0 {
                        return Ok(DraftPlan {
                            tokens: a_drafts,
                            branch_b_start: 0,
                            margin_buckets: Vec::new(),
                        });
                    }
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                h_feed_ptr as *mut c_void,
                                h_save_ptr as *const c_void,
                                s * d * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "restore mtp post-step0 h",
                    )?;
                    meta_slice[0] = self.pos as i32;
                    meta_slice[1] = b1 as i32;
                    let mut combined = a_drafts;
                    let b_start = 1 + combined.len();
                    combined.push(b1);
                    for b_step in 1..max_b {
                        let (tok, margin, _) = self.mtp_eval_graph_step(
                            exec,
                            stream,
                            use_q2,
                            use_full_exl3,
                            eval_vocab,
                            b_step,
                            self.pos + b_step,
                        )?;
                        combined.push(tok);
                        if margin < tau + (b_step as f32) * tau_step {
                            break;
                        }
                    }
                    return Ok(DraftPlan {
                        tokens: combined,
                        branch_b_start: b_start,
                        margin_buckets: Vec::new(),
                    });
                }

                let use_draft_value = std::env::var_os("BAREKRNL_DRAFT_VALUE").is_some()
                    && std::env::var_os("BAREKRNL_MTP_TAU").is_none()
                    && cum_p_thresh.is_none();
                if use_draft_value {
                    let prior_override: Option<f32> = std::env::var("BAREKRNL_DRAFT_PRIOR")
                        .ok()
                        .and_then(|s| s.parse::<f32>().ok());
                    let costs = self.spec.as_ref().unwrap().draft_costs;
                    let mut dv = DraftValue::default();
                    let mut drafts = Vec::with_capacity(k_steps);
                    let mut buckets = Vec::with_capacity(k_steps);
                    let b0 = draft_margin_bucket(margin0);
                    let p0 = draft_cal.p(b0);
                    if min_k >= 1 || dv.keep(&costs, p0) {
                        drafts.push(tok0);
                        buckets.push(b0);
                        dv.add(p0);
                    } else {
                        return Ok(DraftPlan {
                            tokens: drafts,
                            branch_b_start: 0,
                            margin_buckets: buckets,
                        });
                    }
                    for step in 1..k_steps.min(7) {
                        let p_next = prior_override.unwrap_or_else(|| draft_cal.mean());
                        if drafts.len() >= min_k && !dv.try_next(&costs, p_next) {
                            break;
                        }
                        let (tok, margin, _) = self.mtp_eval_graph_step(
                            exec,
                            stream,
                            use_q2,
                            use_full_exl3,
                            eval_vocab,
                            step,
                            self.pos + step,
                        )?;
                        let b = draft_margin_bucket(margin);
                        let p = draft_cal.p(b);
                        if drafts.len() < min_k || dv.keep(&costs, p) {
                            drafts.push(tok);
                            buckets.push(b);
                            dv.add(p);
                        } else {
                            break;
                        }
                    }
                    return Ok(DraftPlan {
                        tokens: drafts,
                        branch_b_start: 0,
                        margin_buckets: buckets,
                    });
                }

                let mut drafts = Vec::with_capacity(k_steps);
                let p0 = 1.0f32 / (1.0f32 + (-alpha * margin0).exp());
                let mut cum_p = p0;
                if min_k == 0 && cum_p_thresh.map_or(margin0 < tau, |cp| cum_p < cp) {
                    return Ok(DraftPlan {
                        tokens: drafts,
                        branch_b_start: 0,
                        margin_buckets: Vec::new(),
                    });
                }
                drafts.push(tok0);
                if drafts.len() < min_k
                    || !cum_p_thresh.map_or(margin0 < tau, |cp| cum_p < cp)
                {
                    for step in 1..k_steps {
                        let (tok, margin, _) = self.mtp_eval_graph_step(
                            exec,
                            stream,
                            use_q2,
                            use_full_exl3,
                            eval_vocab,
                            step,
                            self.pos + step,
                        )?;
                        cum_p *= 1.0f32 / (1.0f32 + (-alpha * margin).exp());
                        drafts.push(tok);
                        if drafts.len() >= min_k {
                            let stop = if let Some(cp) = cum_p_thresh {
                                cum_p < cp
                            } else {
                                margin < tau + (step as f32) * tau_step
                            };
                            if stop {
                                break;
                            }
                        }
                    }
                }
                return Ok(DraftPlan {
                    tokens: drafts,
                    branch_b_start: 0,
                    margin_buckets: Vec::new(),
                });
            }

            let use_unified_step0 = {
                let sp_ref = self.spec.as_ref().unwrap();
                !sp_ref.mtp_pending_tokens.is_empty()
                    && std::env::var_os("BAREKRNL_NO_MTP_UNIFIED").is_none()
                    && sp_ref.mtp_pending_tokens.len() + 1 <= VERIFY_MAX_M
                    && sp_ref.mtp_pending_base_pos + sp_ref.mtp_pending_tokens.len()
                        == self.pos - 1
            };
            if !use_unified_step0 {
                self.flush_pending_mtp_sync()?;
            }
            for step in 0..k_steps {
                if step == 0 && use_unified_step0 {
                    let _ = self.run_mtp_unified_step0(
                        next_tok,
                        use_q2,
                        use_full_exl3,
                        eval_vocab,
                        eval_items,
                    )?;
                    continue;
                }
                {
                    let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                    cache.launch(exec, stream)?;
                }
                let mut mp = meta_dev;
                let mut ap = self.argmax_out_uma.dev_ptr();
                let mut dp = draft_dev;
                let mut st_i = step as i32;
                let mut np_i = (self.pos + step) as i32;
                let mut adv_args = [
                    &mut mp as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut dp as *mut _ as *mut c_void,
                    &mut st_i as *mut _ as *mut c_void,
                    &mut np_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "mtp_advance_meta_f32",
                    (1, 1, 1),
                    (32, 1, 1),
                    0,
                    stream,
                    &mut adv_args,
                )?;
            }
            self.rt.sync_stream_fast()?;
            let draft_slice = unsafe {
                std::slice::from_raw_parts(draft_host_ptr as *const u32, k_steps)
            };
            return Ok(DraftPlan {
                tokens: draft_slice.to_vec(),
                branch_b_start: 0,
                margin_buckets: Vec::new(),
            });
        }

        self.flush_pending_mtp_sync()?;
        let mut drafts = Vec::with_capacity(k_steps);
        let mut cur_tok = next_tok;
        for step in 0..k_steps {
            let p = self.pos - 1 + step;
            let dt = self.run_mtp_step_internal(h_feed_ptr, cur_tok, p, true)?;
            drafts.push(dt);
            cur_tok = dt;
        }
        Ok(DraftPlan {
            tokens: drafts,
            branch_b_start: 0,
            margin_buckets: Vec::new(),
        })
    }

    /// Draft up to `k_steps` tokens using MTP with full sampling parameters (`temperature > 0`
    /// downloads exact MTP logits and records draft distributions `q_k` for lossless Leviathan
    /// verification; greedy requests reuse fast Q2 tree drafting).
    pub(crate) fn mtp_draft_chain_sampled(
        &mut self,
        next_tok: u32,
        k_steps: usize,
        sampling: &SamplingParams,
        history: &[u32],
        step_counter: u64,
        draft_cal: &DraftCalibration,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), String> {
        if self.model.mtp.is_none() || k_steps == 0 || self.pos == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let need_seq = (self.pos + k_steps).min(self.max_seq);
        self.ensure_kv_capacity(need_seq)?;
        if sampling.temperature <= 0.0 {
            let plan = self.mtp_draft_chain_tree(next_tok, k_steps, draft_cal)?;
            return Ok((plan.tokens, Vec::new()));
        }

        self.flush_pending_mtp_sync()?;
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let vocab_size = cfg.vocab_size;
        let stream = self.rt.stream;
        let (h_last_ptr, h_feed_ptr, eval_items, eval_vocab, use_q2, logits_ptr, logits_bytes) = {
            let sp = self.spec.as_ref().unwrap();
            let rg_lm = sp.lm_head_ring_m.as_ref();
            let use_q2 = sp.mtp_lm_q2_data.is_some()
                && sp.mtp_lm_q2_sc.is_some()
                && std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_none();
            let eval_vocab = if use_q2 { 65536usize.min(vocab_size) } else { vocab_size };
            (
                sp.mtp_h_trunk_last.ptr,
                sp.mtp_h_feed_buf.ptr,
                rg_lm.map_or(0, |r| r.n_items),
                eval_vocab,
                use_q2,
                sp.logits_m.ptr,
                eval_vocab * 4,
            )
        };
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    h_feed_ptr as *mut c_void,
                    h_last_ptr as *const c_void,
                    s * d * 4,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy mtp h_feed sampled",
        )?;

        let mut cur_hist: Vec<u32> = history.to_vec();
        let mut cur_tok = next_tok;
        let mut drafts = Vec::with_capacity(k_steps);
        let mut q_rows = Vec::with_capacity(k_steps);
        let mut logits_f32 = vec![0.0f32; eval_vocab];

        for step in 0..k_steps {
            let p = self.pos - 1 + step;
            self.enqueue_mtp_step_ex(
                h_feed_ptr,
                cur_tok,
                p,
                None,
                true,
                eval_items,
                eval_vocab,
                !use_q2,
                true,
                stream,
            )?;
            self.rt.sync_stream_fast()?;
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy)(
                        logits_f32.as_mut_ptr() as *mut c_void,
                        logits_ptr as *const c_void,
                        logits_bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "download sampled MTP logits",
            )?;
            let q_k = canonical_probs_sparse(&logits_f32, &cur_hist, sampling, None);
            let d_k = sample_from_sparse_probs(
                &q_k,
                sampling.seed,
                step_counter + step as u64,
                0xA1F0 + step as u32,
            );
            drafts.push(d_k);
            q_rows.push(q_k);
            cur_tok = d_k;
            cur_hist.push(d_k);
        }
        Ok((drafts, q_rows))
    }

    /// Verify `[anchor_tok, drafts...]` with exact canonical sampling (`temperature > 0` Leviathan
    /// residual rejection sampling and/or grammar bitmasks + penalties), commit accepted KV/GDN/PLE
    /// state, and return all accepted tokens `[tok_1, ...]` (`1 <= len <= drafts.len() + 1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_and_commit_sampled(
        &mut self,
        anchor_tok: u32,
        drafts: &[u32],
        draft_probs: &[Vec<(u32, f32)>],
        sampling: &SamplingParams,
        history: &[u32],
        grammar: &mut Option<GrammarSession>,
        step_counter: u64,
    ) -> Result<Vec<u32>, String> {
        let mut batch = Vec::with_capacity(drafts.len() + 1);
        batch.push(anchor_tok);
        batch.extend_from_slice(drafts);

        self.ensure_spec_state()?;
        self.forward_verify_batch_mode(&batch, false, 0, None)?;
        self.rt.sync_stream_fast()?;

        let vocab_size = self.model.cfg.vocab_size;
        let total_bytes = batch.len() * vocab_size * 4;
        let sp_logits_ptr = self.spec.as_ref().unwrap().logits_m.ptr;
        let mut all_logits = vec![0.0f32; batch.len() * vocab_size];
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy)(
                    all_logits.as_mut_ptr() as *mut c_void,
                    sp_logits_ptr as *const c_void,
                    total_bytes,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "download verify sampled logits",
        )?;

        let mut cur_hist: Vec<u32> = history.to_vec();
        let mut accepted: Vec<u32> = Vec::with_capacity(batch.len());

        if sampling.temperature <= 0.0 {
            for k in 0..batch.len() {
                let row = &all_logits[k * vocab_size..(k + 1) * vocab_size];
                let mask = grammar.as_mut().and_then(|g| g.next_mask().ok());
                let out = canonical_sample(
                    row,
                    &cur_hist,
                    sampling,
                    mask.as_ref(),
                    step_counter + k as u64,
                    0,
                );
                let t = out.token_id;
                let mut stopped = false;
                if let Some(g) = grammar.as_mut() {
                    let _ = g.commit_token(t);
                    stopped = g.is_stopped();
                }
                accepted.push(t);
                cur_hist.push(t);
                if stopped || k >= drafts.len() || t != drafts[k] {
                    break;
                }
            }
        } else {
            let mut all_accepted = true;
            for k in 0..drafts.len() {
                let row = &all_logits[k * vocab_size..(k + 1) * vocab_size];
                let mask = grammar.as_mut().and_then(|g| g.next_mask().ok());
                let d_tok = drafts[k];
                if k < draft_probs.len() && !draft_probs[k].is_empty() {
                    let p_k = canonical_probs_sparse(row, &cur_hist, sampling, mask.as_ref());
                    let q_k = &draft_probs[k];
                    let p_d = p_k.iter().find(|&&(t, _)| t == d_tok).map_or(0.0, |&(_, pr)| pr);
                    let q_d = q_k
                        .iter()
                        .find(|&&(t, _)| t == d_tok)
                        .map_or(0.0, |&(_, pr)| pr)
                        .max(1e-12);
                    let rng = philox4x32_10(
                        [(step_counter + k as u64) as u32, cur_hist.len() as u32, 0xCAFE_0002, k as u32],
                        [sampling.seed as u32, (sampling.seed >> 32) as u32],
                    );
                    let u = u32_to_uniform01(rng[0]);
                    if u <= (p_d / q_d).min(1.0) && p_d > 0.0 {
                        let mut stopped = false;
                        if let Some(g) = grammar.as_mut() {
                            let _ = g.commit_token(d_tok);
                            stopped = g.is_stopped();
                        }
                        accepted.push(d_tok);
                        cur_hist.push(d_tok);
                        if stopped {
                            all_accepted = false;
                            break;
                        }
                    } else {
                        let mut residual: Vec<(u32, f32)> = p_k
                            .iter()
                            .filter_map(|&(t, pv)| {
                                let qv = q_k.iter().find(|&&(qt, _)| qt == t).map_or(0.0, |&(_, qp)| qp);
                                let diff = (pv - qv).max(0.0);
                                (diff > 0.0).then_some((t, diff))
                            })
                            .collect();
                        let r_sum: f32 = residual.iter().map(|&(_, r)| r).sum();
                        let bonus = if r_sum > 1e-12 {
                            for (_, r) in &mut residual {
                                *r /= r_sum;
                            }
                            sample_from_sparse_probs(
                                &residual,
                                sampling.seed,
                                step_counter + k as u64,
                                0xB041 + k as u32,
                            )
                        } else {
                            sample_from_sparse_probs(
                                &p_k,
                                sampling.seed,
                                step_counter + k as u64,
                                0xB041 + k as u32,
                            )
                        };
                        if let Some(g) = grammar.as_mut() {
                            let _ = g.commit_token(bonus);
                        }
                        accepted.push(bonus);
                        all_accepted = false;
                        break;
                    }
                } else {
                    let out = canonical_sample(
                        row,
                        &cur_hist,
                        sampling,
                        mask.as_ref(),
                        step_counter + k as u64,
                        0,
                    );
                    let t = out.token_id;
                    let mut stopped = false;
                    if let Some(g) = grammar.as_mut() {
                        let _ = g.commit_token(t);
                        stopped = g.is_stopped();
                    }
                    accepted.push(t);
                    cur_hist.push(t);
                    if stopped || t != d_tok {
                        all_accepted = false;
                        break;
                    }
                }
            }
            if all_accepted {
                let b_k = drafts.len();
                let row = &all_logits[b_k * vocab_size..(b_k + 1) * vocab_size];
                let mask = grammar.as_mut().and_then(|g| g.next_mask().ok());
                let out = canonical_sample(
                    row,
                    &cur_hist,
                    sampling,
                    mask.as_ref(),
                    step_counter + drafts.len() as u64,
                    0,
                );
                let bonus = out.token_id;
                if let Some(g) = grammar.as_mut() {
                    let _ = g.commit_token(bonus);
                }
                accepted.push(bonus);
            }
        }

        self.commit_verify_batch(&batch, accepted.len())?;
        Ok(accepted)
    }

    pub fn verify_batch_vs_serial_parity(&mut self, prompt_tokens: &[u32]) -> Result<(), String> {
        let _ = self.model.wait_all_experts_ready()?;
        let n = prompt_tokens.len().min(512);
        if n < 2 {
            return Err("need at least 2 tokens for batch parity check".into());
        }
        let bisect = std::env::var_os("BAREKRNL_PARITY_BISECT").is_some();
        // Serial ground-truth checkpoints at every 16-token boundary and end (or every pos <= 16 if bisecting)
        self.reset_state()?;
        eprintln!("[parity] serial start n={n}");
        let mut serial_checkpoints: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut serial_first16: Vec<Vec<f32>> = Vec::new();
        for (idx, &t) in prompt_tokens[..n].iter().enumerate() {
            let _ = self.forward_token_fast(t)?;
            if bisect && idx < self.verify_max_m() {
                serial_first16.push(self.download_last_logits()?);
            }
            if (idx + 1) % self.verify_max_m() == 0 || idx + 1 == n {
                serial_checkpoints.push((idx + 1, self.download_last_logits()?));
            }
        }
        eprintln!("[parity] serial done n={n}");

        if bisect {
            let chunk0 = n.min(self.verify_max_m());
            self.reset_state()?;
            self.forward_verify_batch(&prompt_tokens[..chunk0])?;
            for (m, sl) in serial_first16.iter().enumerate().take(chunk0) {
                let bl = self.download_batch_logits(m)?;
                let (max_b, arg_b) = bl.iter().enumerate().fold((f32::NEG_INFINITY, 0usize), |acc, (i, &v)| {
                    if v > acc.0 { (v, i) } else { acc }
                });
                let (max_s, arg_s) = sl.iter().enumerate().fold((f32::NEG_INFINITY, 0usize), |acc, (i, &v)| {
                    if v > acc.0 { (v, i) } else { acc }
                });
                let err = sl.iter().zip(&bl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let m_s = max_s as f64;
                let m_b = max_b as f64;
                let lse_s = m_s + sl.iter().map(|&v| ((v as f64) - m_s).exp()).sum::<f64>().ln();
                let lse_b = m_b + bl.iter().map(|&v| ((v as f64) - m_b).exp()).sum::<f64>().ln();
                let mut kld = 0.0f64;
                for (&vs, &vb) in sl.iter().zip(&bl) {
                    let lps = (vs as f64) - lse_s;
                    let lpb = (vb as f64) - lse_b;
                    kld += lps.exp() * (lps - lpb);
                }
                eprintln!("  BISECT m={m:2}/{chunk0}: err={err:.4e} kld={kld:.4e} top1=({arg_s},{arg_b})");
            }
            for &probe_m in &[0usize, 4usize.min(chunk0 - 1), 14usize.min(chunk0 - 1)] {
                let s_tr = self.debug_serial_layer_h_trace(&prompt_tokens[..chunk0], probe_m)?;
                self.reset_state()?;
                let mut b_tr = Vec::new();
                self.forward_verify_batch_inner(&prompt_tokens[..chunk0], Some((&mut b_tr, probe_m)))?;
                eprintln!("  --- LAYER H JUMPS (probe_m={probe_m}/{chunk0}) ---");
                let mut prev = 0.0f32;
                let mut first_tag = "";
                for ((stag, sv), (btag, bv)) in s_tr.iter().zip(b_tr.iter()) {
                    let h_err = sv.iter().zip(bv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let jumped = (h_err - prev) > (prev * 0.4).max(2e-5);
                    if jumped || stag.starts_with("l47_") || stag == "embed" {
                        if first_tag.is_empty() && h_err > 1e-4 {
                            first_tag = " <--JUMP";
                        } else {
                            first_tag = "";
                        }
                        eprintln!("    {stag} vs {btag}: h_max_err={h_err:.4e} (prev={prev:.4e}){first_tag}");
                    }
                    prev = h_err;
                }
            }
        }

        self.reset_state()?;
        let mut p = 0usize;
        let mut ck_idx = 0usize;
        let mut worst_kld = 0.0f64;
        let mut worst_err = 0.0f32;
        while p < n {
            let chunk = (n - p).min(self.verify_max_m());
            let sub = &prompt_tokens[p..p + chunk];
            let tf0 = Instant::now();
            self.forward_verify_batch(sub)?;
            eprintln!("[parity] batch verify done chunk={chunk}");
            let fwd_ms = tf0.elapsed().as_secs_f64() * 1e3;
            let batch_logits = self.download_batch_logits(chunk - 1)?;
            let tc0 = Instant::now();
            self.commit_verify_batch(sub, chunk)?;
            eprintln!("[parity] batch commit done chunk={chunk}");
            let com_ms = tc0.elapsed().as_secs_f64() * 1e3;
            p += chunk;

            let (ck_pos, ref serial_logits) = serial_checkpoints[ck_idx];
            ck_idx += 1;
            let (max_b, arg_b) = batch_logits.iter().enumerate().fold((f32::NEG_INFINITY, 0usize), |acc, (i, &v)| {
                if v > acc.0 { (v, i) } else { acc }
            });
            let (max_s, arg_s) = serial_logits.iter().enumerate().fold((f32::NEG_INFINITY, 0usize), |acc, (i, &v)| {
                if v > acc.0 { (v, i) } else { acc }
            });
            let max_abs_err = serial_logits
                .iter()
                .zip(&batch_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let mut kld = 0.0f64;
            let m_s = max_s as f64;
            let m_b = max_b as f64;
            let sum_s: f64 = serial_logits.iter().map(|&v| ((v as f64) - m_s).exp()).sum();
            let sum_b: f64 = batch_logits.iter().map(|&v| ((v as f64) - m_b).exp()).sum();
            let lse_s = m_s + sum_s.ln();
            let lse_b = m_b + sum_b.ln();
            for (&vs, &vb) in serial_logits.iter().zip(&batch_logits) {
                let lp_s = (vs as f64) - lse_s;
                let lp_b = (vb as f64) - lse_b;
                kld += lp_s.exp() * (lp_s - lp_b);
            }
            worst_kld = worst_kld.max(kld);
            worst_err = worst_err.max(max_abs_err);
            eprintln!(
                "BATCH_PARITY (pos={ck_pos}, M={chunk}): max_abs_err={max_abs_err:.6e} kld={kld:.6e} serial_top1={arg_s}({max_s:.4}) batch_top1={arg_b}({max_b:.4}) next_match={} fwd_ms={fwd_ms:.2} com_ms={com_ms:.2}",
                arg_s == arg_b
            );
            if arg_s != arg_b || kld >= 1e-4 {
                return Err(format!(
                    "BATCH_PARITY FAILED at pos={ck_pos}: max_abs_err={max_abs_err:.6e} kld={kld:.6e} arg_s={arg_s} arg_b={arg_b}"
                ));
            }
        }
        self.flush_pending_mtp_sync()?;
        self.flush_pending_gdn_commit()?;
        let _ = (worst_kld, worst_err);
        Ok(())
    }

    /// End-to-end speculative greedy generation (`SSD-L3` + native `MTP` + `GpuPptSteerer`),
    /// mathematically guaranteed lossless against serial greedy decode.
    pub fn benchmark_speculative(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        spec_mode: &str,
        draft_k: usize,
    ) -> Result<(Vec<u32>, f64, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt".into());
        }
        if !self.model.is_all_experts_ready() {
            let _ = self.model.wait_all_experts_ready()?;
        }
        self.ensure_spec_state()?;
        if std::env::var_os("BAREKRNL_NO_WARMUP").is_none()
            && std::env::var_os("BAREKRNL_NO_GRAPH_WARMUP").is_none()
        {
            self.warmup_graphs()?;
        }
        let mut ssd = SsdL3Drafter::new();
        ssd.pin_to_ccd0();
        ssd.ingest(prompt_tokens);

        let mut ppt = GpuPptSteerer::discover(130.0);
        let t_pf0 = Instant::now();
        let mut p_idx = 0usize;
        let mut next_tok = 0u32;
        while p_idx < prompt_tokens.len() {
            let chunk = (prompt_tokens.len() - p_idx).min(self.verify_max_m());
            let sub = &prompt_tokens[p_idx..p_idx + chunk];
            self.forward_verify_batch(sub)?;
            let is_last_chunk = p_idx + chunk == prompt_tokens.len();
            if is_last_chunk {
                let logits0 = self.download_batch_logits(chunk - 1)?;
                next_tok = logits0
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
            }
            let (prev_h_last, h_feed_ptr, h_m_ptr) = {
                let sp_ref = self.spec.as_ref().unwrap();
                (
                    sp_ref.mtp_h_trunk_last.ptr,
                    sp_ref.mtp_h_feed_buf.ptr,
                    sp_ref.h_m.ptr,
                )
            };
            let cfg_s = self.model.cfg.hc_count;
            let cfg_d = self.model.cfg.hidden_size;
            let stream = self.rt.stream;
            let mtp_has_weights = self.model.mtp.is_some()
                && !(self.dflash_model.is_some() && !self.active_addons.has_trunk_mods());
            if mtp_has_weights {
                if p_idx > 0 {
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                h_feed_ptr as *mut c_void,
                                prev_h_last as *const c_void,
                                cfg_s * cfg_d * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "copy mtp chunk boundary h",
                    )?;
                }
                if chunk > 1 {
                    let dst_off = if p_idx > 0 { cfg_s * cfg_d * 4 } else { 0 };
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                (h_feed_ptr + dst_off as u64) as *mut c_void,
                                h_m_ptr as *const c_void,
                                (chunk - 1) * cfg_s * cfg_d * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "copy mtp prompt chunk h",
                    )?;
                }
            }
            // Commit trunk state (copies untouched sp.h_m[chunk - 1] -> mtp_h_trunk_last) BEFORE MTP runs.
            self.commit_verify_batch(sub, chunk)?;
            self.flush_pending_gdn_commit()?;
            if self.dflash_model.is_some() && !self.active_addons.has_trunk_mods() {
                self.dflash_commit_accepted(chunk, p_idx)?;
            }
            if mtp_has_weights {
                if p_idx > 0 {
                    self.sync_mtp_batch(h_feed_ptr, sub, p_idx - 1)?;
                } else if chunk > 1 {
                    self.sync_mtp_batch(h_feed_ptr, &sub[1..], p_idx)?;
                }
            }
            if p_idx + chunk < prompt_tokens.len() {
                self.rt.sync_stream_fast()?;
            }
            p_idx += chunk;
        }
        let ttft_ms = t_pf0.elapsed().as_secs_f64() * 1e3;
        let (out_tokens, tok_s) = self.continue_speculative_from_state_inner(
            &mut ssd,
            &mut ppt,
            next_tok,
            max_tokens,
            spec_mode,
            draft_k,
            |_| true,
        )?;
        Ok((out_tokens, ttft_ms, tok_s))
    }

    pub(crate) fn warmup_spec_graphs(&self, max_m: usize) -> Result<(), String> {
        if std::env::var_os("BAREKRNL_NO_GRAPH_WARMUP").is_some()
            || std::env::var_os("BAREKRNL_NO_VERIFY_GRAPH").is_some()
            || verify_stage_prof_enabled()
            || !self.model.is_all_experts_ready()
        {
            return Ok(());
        }
        let Some(ref sp) = self.spec else {
            return Ok(());
        };
        let cfg = &self.model.cfg;
        let meta_dev = sp.batch_meta_uma.dev_ptr();
        self.rt.sync_stream_fast()?;

        let m_hi = max_m.clamp(1, VERIFY_MAX_M.min(8));
        for m in 1..=m_hi {
            if self.pos + m > self.max_seq {
                break;
            }
            let overlap_m = self.can_overlap_mtp(m, true, false);
            let dflash_flag = if self.dflash_ready() { 32u8 } else { 0u8 };
            let flags_m = (if self.adaptive.enabled { 4u8 } else { 0u8 })
                | 8u8
                | if overlap_m { 16u8 } else { 0u8 }
                | dflash_flag
                | if self.active_addons.lora_active.is_empty() { 0u8 } else { 1u8 };
            let key = GraphKey {
                batch_tokens: m,
                proposal_kind: verify_graph_kind(false, flags_m),
                kv_seq_bucket: sp.h_m.ptr as usize,
            };
            let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            let _ = cache.get_or_capture(key, self.rt.stream, |st| {
                self.enqueue_verify_batch_on(
                    m,
                    0,
                    true,
                    false,
                    self.pos,
                    Some(meta_dev),
                    st,
                    None,
                )
            })?;
        }

        if self.model.mtp.is_some() && self.pos > 0 {
            if let Some(ref rg_lm) = sp.lm_head_ring_m {
                let use_q2 = sp.mtp_lm_q2_data.is_some() && sp.mtp_lm_q2_sc.is_some();
                let use_full_exl3 = std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_some();
                if use_q2 || use_full_exl3 {
                    let q2_hot_vocab = if use_q2 && !use_full_exl3 {
                        match std::env::var("BAREKRNL_MTP_Q2_HOT")
                            .ok()
                            .and_then(|v| v.parse::<usize>().ok())
                        {
                            Some(0) => cfg.vocab_size,
                            Some(n) => ((n.clamp(128, cfg.vocab_size)) / 128) * 128,
                            None => 65536usize.min(cfg.vocab_size),
                        }
                    } else {
                        cfg.vocab_size
                    };
                    let eval_vocab = q2_hot_vocab;
                    let kind_flag = if use_q2 && !use_full_exl3 {
                        if eval_vocab < cfg.vocab_size { 4u8 } else { 3u8 }
                    } else {
                        0u8
                    };
                    let key = GraphKey {
                        batch_tokens: 1,
                        proposal_kind: 0xC0 | u16::from(kind_flag),
                        kv_seq_bucket: sp.h_m.ptr as usize,
                    };
                    let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                    let _ = cache.get_or_capture(key, self.rt.stream, |st| {
                        self.enqueue_mtp_step_on(
                            sp.mtp_h_feed_buf.ptr,
                            0,
                            self.pos - 1,
                            Some(sp.mtp_meta_uma.dev_ptr()),
                            true,
                            rg_lm.n_items,
                            eval_vocab,
                            true,
                            st,
                        )
                    })?;
                }
            }
        }
        Ok(())
    }

    /// Continue speculative greedy decoding from an already-prefilled session state,
    /// starting by emitting `first_tok` (`max_tokens` includes `first_tok`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn continue_speculative_from_state_inner(
        &mut self,
        ssd: &mut SsdL3Drafter,
        ppt: &mut GpuPptSteerer,
        first_tok: u32,
        max_tokens: usize,
        spec_mode: &str,
        draft_k: usize,
        mut on_tok: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, f64), String> {
        self.ensure_spec_state()?;
        let mut out_tokens = Vec::with_capacity(max_tokens);
        if max_tokens == 0 {
            return Ok((out_tokens, 0.0));
        }
        let eos = self.model.cfg.eos_token_id;
        let mut next_tok = first_tok;
        out_tokens.push(next_tok);
        ssd.ingest(&[next_tok]);
        if !on_tok(next_tok) || next_tok == eos || out_tokens.len() >= max_tokens {
            self.flush_pending_gdn_commit()?;
            return Ok((out_tokens, 0.0));
        }

        self.warmup_spec_graphs((draft_k + 1).min(9))?;
        let t_dec0 = Instant::now();
        if graph_stats_enabled() {
            GRAPH_VERIFY_CAPTURES.store(0, std::sync::atomic::Ordering::Relaxed);
            GRAPH_VERIFY_CAPTURE_NS.store(0, std::sync::atomic::Ordering::Relaxed);
            GRAPH_MTP_CAPTURES.store(0, std::sync::atomic::Ordering::Relaxed);
            GRAPH_MTP_CAPTURE_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let conf_mode = std::env::var_os("BAREKRNL_MTP_NO_CONF").is_none();
        let max_mtp_env = std::env::var("BAREKRNL_MTP_MAX_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok());
        let max_mtp_cap = if let Some(explicit) = max_mtp_env {
            explicit.clamp(1, (VERIFY_MAX_M - 1).min(12))
        } else if conf_mode {
            draft_k.clamp(1, 5)
        } else {
            draft_k.clamp(1, 6)
        };
        let max_ssd_k = if conf_mode {
            draft_k.clamp(1, 7)
        } else {
            max_mtp_cap
        };
        let min_mtp_k = 2usize.min(max_mtp_cap);
        let mut cur_mtp_k = if conf_mode {
            max_mtp_cap.min(5.max(min_mtp_k))
        } else {
            max_mtp_cap
        };
        let mut total_proposed = 0usize;
        let mut total_accepted_drafts = 0usize;
        let mut verify_calls = 0usize;
        let mut draft_len_hist = [0usize; 13];
        let mut ema_accept = 0.7f32;
        let mut ssd_hits = 0usize;
        let mut mtp_calls = 0usize;
        let mut dflash_calls = 0usize;
        let mut dflash_accepted_toks = 0usize;
        let mut tree_forks = 0usize;
        let mut branch_b_wins = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut mtp_sync_ms = 0.0f64;
        let mut draft_cal = DraftCalibration::with_prior(self.plug_calib.draft_bucket_prior);

        'gen_loop: while out_tokens.len() < max_tokens {
            let rem = max_tokens - out_tokens.len();
            let max_ssd_d = max_ssd_k.min(rem.saturating_sub(1)).min(VERIFY_MAX_M - 1);
            let max_mtp_d = cur_mtp_k.min(rem.saturating_sub(1)).min(VERIFY_MAX_M - 1);
            let dflash_max_d = self
                .dflash_model
                .as_ref()
                .map_or(0, |m| m.cfg.block_size.saturating_sub(1))
                .min(rem.saturating_sub(1))
                .min(VERIFY_MAX_M - 1);
            let use_dflash_mode = (spec_mode == "dflash" || spec_mode == "auto") && self.dflash_ready();
            let td0 = Instant::now();
            let mut used_mtp = false;
            let mut used_dflash = false;
            let plan: DraftPlan = if rem <= 1 {
                DraftPlan {
                    tokens: Vec::new(),
                    branch_b_start: 0,
                    margin_buckets: Vec::new(),
                }
            } else if spec_mode == "ssd" {
                DraftPlan {
                    tokens: ssd.propose(max_ssd_d, 2, true),
                    branch_b_start: 0,
                    margin_buckets: Vec::new(),
                }
            } else if use_dflash_mode && dflash_max_d > 0 {
                let sam_df = if spec_mode == "auto" {
                    ssd.propose(max_ssd_d, 3, false)
                } else {
                    Vec::new()
                };
                if spec_mode == "auto" && sam_df.len() >= 6 {
                    ssd_hits += 1;
                    DraftPlan {
                        tokens: sam_df,
                        branch_b_start: 0,
                        margin_buckets: Vec::new(),
                    }
                } else {
                    used_dflash = true;
                    dflash_calls += 1;
                    let (dtoks, _) = self.dflash_draft_block(next_tok, dflash_max_d, 0.0, 42, 0)?;
                    DraftPlan {
                        tokens: dtoks,
                        branch_b_start: 0,
                        margin_buckets: Vec::new(),
                    }
                }
            } else if spec_mode == "mtp" {
                used_mtp = true;
                mtp_calls += 1;
                self.mtp_draft_chain_tree(next_tok, max_mtp_d, &draft_cal)?
            } else {
                // `auto` / `hybrid`: >=3-tok SSD-L3 first, else strong >=2-tok continuation (>=6 tok), else tree/chained MTP + SSD tail extension
                let sam3 = ssd.propose(max_ssd_d, 3, false);
                if sam3.len() >= 4 || (sam3.len() >= 2 && self.model.mtp.is_none()) {
                    ssd_hits += 1;
                    DraftPlan {
                        tokens: sam3,
                        branch_b_start: 0,
                        margin_buckets: Vec::new(),
                    }
                } else {
                    let sam2 = ssd.propose(max_ssd_d, 2, false);
                    if sam2.len() >= 6 {
                        ssd_hits += 1;
                        DraftPlan {
                            tokens: sam2,
                            branch_b_start: 0,
                            margin_buckets: Vec::new(),
                        }
                    } else if self.model.mtp.is_some() {
                        used_mtp = true;
                        mtp_calls += 1;
                        let mut p = self.mtp_draft_chain_tree(next_tok, max_mtp_d, &draft_cal)?;
                        if p.branch_b_start == 0 && p.tokens.len() < max_ssd_d {
                            let ext = ssd.propose_after(&p.tokens, max_ssd_d - p.tokens.len(), ssd_min_match());
                            if !ext.is_empty() {
                                ssd_hits += 1;
                                p.tokens.extend_from_slice(&ext);
                            }
                        }
                        p
                    } else {
                        DraftPlan {
                            tokens: ssd.propose(max_ssd_d, 2, true),
                            branch_b_start: 0,
                            margin_buckets: Vec::new(),
                        }
                    }
                }
            };
            let step_draft_ms = td0.elapsed().as_secs_f64() * 1e3;
            draft_ms += step_draft_ms;
            if !used_mtp {
                let ts0 = Instant::now();
                self.flush_pending_mtp_sync()?;
                mtp_sync_ms += ts0.elapsed().as_secs_f64() * 1e3;
            }

            let proposed = plan.tokens.len();
            if plan.branch_b_start > 0 {
                tree_forks += 1;
            }
            draft_len_hist[proposed.min(12)] += 1;
            let tv0 = Instant::now();
            let (accepted, b_won, did_overlap_mtp) = self.verify_and_commit_greedy_tree(next_tok, &plan)?;
            if b_won {
                branch_b_wins += 1;
            }
            let step_verify_ms = tv0.elapsed().as_secs_f64() * 1e3;
            verify_ms += step_verify_ms;
            if !verify_stage_prof_enabled()
                && let Some(ref mut sp) = self.spec
            {
                sp.draft_costs.observe_verify(proposed, step_verify_ms as f32);
            }
            let n_acc_drafts = accepted.len().saturating_sub(1);
            if !plan.margin_buckets.is_empty() {
                draft_cal.observe(&plan.margin_buckets, plan.margin_buckets.len(), n_acc_drafts);
            }
            total_proposed += proposed;
            total_accepted_drafts += n_acc_drafts;
            verify_calls += 1;
            if proposed > 0 && used_mtp {
                let rate = (n_acc_drafts as f32) / (proposed as f32);
                ema_accept = 0.25 * rate + 0.75 * ema_accept;
                let draft_cheap = step_draft_ms < 0.30 * step_verify_ms.max(1e-3);
                if n_acc_drafts == proposed && ema_accept > 0.72 && draft_cheap && cur_mtp_k < max_mtp_cap {
                    cur_mtp_k = (cur_mtp_k + 2).min(max_mtp_cap);
                } else if ema_accept >= 0.65 && draft_cheap && cur_mtp_k < max_mtp_cap {
                    cur_mtp_k += 1;
                } else if ema_accept < 0.45 && cur_mtp_k > min_mtp_k {
                    cur_mtp_k -= 1;
                }
            }

            if self.dflash_model.is_some()
                && !self.active_addons.has_trunk_mods()
                && self
                    .dflash_state
                    .as_ref()
                    .is_some_and(|st| st.ctx_len + accepted.len() == self.pos)
            {
                self.dflash_commit_accepted(accepted.len(), self.pos - accepted.len())?;
                if used_dflash {
                    dflash_accepted_toks += accepted.len();
                }
            } else if self.model.mtp.is_some() && accepted.len() >= 2 && !(did_overlap_mtp && !b_won) {
                let ts0 = Instant::now();
                let n_sync = accepted.len() - 1;
                let base_p = self.pos - accepted.len();
                let hm_ptr = self.spec.as_ref().unwrap().h_m.ptr;
                if std::env::var_os("BAREKRNL_NO_MTP_UNIFIED").is_none()
                    && n_sync + 1 <= VERIFY_MAX_M
                {
                    let w_dim = self.model.cfg.hc_count * self.model.cfg.hidden_size;
                    let pend_ptr = self.spec.as_ref().unwrap().mtp_pending_h_buf.ptr;
                    let stream = self.rt.stream;
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                pend_ptr as *mut c_void,
                                hm_ptr as *const c_void,
                                n_sync * w_dim * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "defer mtp_pending_h_buf",
                    )?;
                    let sp_mut = self.spec.as_mut().unwrap();
                    sp_mut.mtp_pending_tokens.clear();
                    sp_mut.mtp_pending_tokens.extend_from_slice(&accepted[..n_sync]);
                    sp_mut.mtp_pending_base_pos = base_p;
                } else {
                    self.sync_mtp_batch(hm_ptr, &accepted[..n_sync], base_p)?;
                }
                mtp_sync_ms += ts0.elapsed().as_secs_f64() * 1e3;
            }

            for &t in &accepted {
                out_tokens.push(t);
                ssd.ingest(&[t]);
                next_tok = t;
                if !on_tok(t) || t == eos || out_tokens.len() >= max_tokens {
                    break 'gen_loop;
                }
            }
        }
        self.flush_pending_mtp_sync()?;
        self.flush_pending_gdn_commit()?;
        out_tokens.truncate(max_tokens);
        let dec_s = t_dec0.elapsed().as_secs_f64();
        let gen_n = out_tokens.len().saturating_sub(1);
        let tok_s = if dec_s > 0.0 && gen_n > 0 {
            gen_n as f64 / dec_s
        } else {
            0.0
        };
        let watts = ppt.read_watts().unwrap_or(0.0);
        eprintln!(
            "SPEC_METRICS: mode={spec_mode} verify_calls={verify_calls} proposed={total_proposed} accepted_drafts={total_accepted_drafts} mean_acc_tok={:.2} ssd_hits={ssd_hits} mtp_calls={mtp_calls} dflash_calls={dflash_calls} dflash_al={:.2} tree_forks={tree_forks} branch_b_wins={branch_b_wins} ssd_mem_mib={:.2} gpu_w={watts:.1} draft_ms={draft_ms:.1} verify_ms={verify_ms:.1} mtp_sync_ms={mtp_sync_ms:.1} draft_len_hist={:?}",
            (gen_n as f64) / (verify_calls.max(1) as f64),
            if dflash_calls > 0 { dflash_accepted_toks as f64 / dflash_calls as f64 } else { 0.0 },
            (ssd.memory_bytes_estimate() as f64) / (1024.0 * 1024.0),
            &draft_len_hist[..=max_mtp_cap.max(max_ssd_k).min(12)],
        );
        if graph_stats_enabled() {
            let vc = GRAPH_VERIFY_CAPTURES.load(std::sync::atomic::Ordering::Relaxed);
            let vms = GRAPH_VERIFY_CAPTURE_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            let mc = GRAPH_MTP_CAPTURES.load(std::sync::atomic::Ordering::Relaxed);
            let mms = GRAPH_MTP_CAPTURE_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            eprintln!("GRAPH_STATS: verify_captures={vc} verify_capture_ms={vms:.1} mtp_captures={mc} mtp_capture_ms={mms:.1}");
        }
        Ok((out_tokens, tok_s))
    }

    /// Public helper called by `qwen4_prefill` after chunked prefill emits `first_tok`.
    pub fn continue_speculative_from_state(
        &mut self,
        prompt_tokens: &[u32],
        first_tok: u32,
        max_tokens: usize,
        spec_mode: &str,
        draft_k: usize,
        on_tok: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, f64), String> {
        let mut ssd = SsdL3Drafter::new();
        ssd.pin_to_ccd0();
        ssd.ingest(prompt_tokens);
        let mut ppt = GpuPptSteerer::discover(130.0);
        let warmed_mtp = self.spec.as_ref().is_some_and(|sp| sp.mtp_warmed_pos == self.pos);
        let eff_mode = if (spec_mode == "mtp" || (spec_mode == "auto" && self.model.mtp.is_some()))
            && !warmed_mtp
        {
            // MTP KV wasn't warmed during chunked prefill; use SSD-L3 seamlessly.
            "ssd"
        } else {
            spec_mode
        };
        self.continue_speculative_from_state_inner(&mut ssd, &mut ppt, first_tok, max_tokens, eff_mode, draft_k, on_tok)
    }
}
