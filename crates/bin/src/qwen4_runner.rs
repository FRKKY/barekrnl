use barekrnl_amd::hip_ffi::{HipEvent, HipStream};
use barekrnl_amd::hip_graph::GraphKey;
use barekrnl_amd::qwen4_addons::{
    ActiveAddonPlan, AddonRegistry, LoraTarget, SteeringHook,
};
use barekrnl_amd::qwen4_dflash::{DFlash2Model, DFlash2State};
use barekrnl_amd::qwen4_model::{
    GpuExl3Weight, GpuHcMixer, GpuPackedExperts, Qwen4AttnWeights, Qwen4GpuModel,
};
use barekrnl_amd::{Exl3GemvItem, Exl3LinJob, HipDevBuf, HipRuntime, SgExpertBases, SgLinJob};
use barekrnl_core::mem::uma::UmaSlab;
use barekrnl_core::traits::UnifiedBuffer;
use std::os::raw::c_void;
use std::sync::{Arc, RwLock};
use std::time::Instant;

pub(crate) struct GdnLayerState {
    pub(crate) conv_hist: HipDevBuf, // [3, qkv_dim] f32
    pub(crate) state: HipDevBuf,     // [v_heads, dk, dv] f32
}

pub(crate) struct QsaLayerState {
    pub(crate) k_cache: HipDevBuf,       // [capacity, kv_heads, hd]
    pub(crate) v_cache: HipDevBuf,       // [capacity, kv_heads, hd]
    pub(crate) idx_k_raw: HipDevBuf,     // [capacity, idx_hd] f32
    pub(crate) idx_k_pool: HipDevBuf,    // [capacity / compress_ratio, idx_hd] f32
    pub(crate) idx_scores: HipDevBuf,    // [capacity / compress_ratio] f32
    pub(crate) sel_positions: HipDevBuf, // [M, budget + compress_ratio + 8] i32
    pub(crate) sel_lens: HipDevBuf,      // [M] i32
    pub(crate) capacity: usize,
    pub(crate) qsa_kv_f16: bool,
    pub(crate) sel_rows: usize,
}

impl QsaLayerState {
    pub(crate) fn alloc(
        rt: &HipRuntime,
        cfg: &barekrnl_amd::qwen4_model::Qwen4TextConfig,
        capacity: usize,
        qsa_kv_f16: bool,
        sel_rows: usize,
    ) -> Result<Self, String> {
        let capacity = capacity.max(64);
        let kv_out_dim = cfg.num_key_value_heads * cfg.head_dim;
        let max_blocks = capacity.div_ceil(cfg.indexer_compress_ratio.max(1));
        let qsa_elem_bytes = if qsa_kv_f16 { 2 } else { 4 };
        let sel_lens = HipDevBuf::alloc(rt.api.clone(), sel_rows.max(1) * 4)?;
        sel_lens.zero()?;
        Ok(Self {
            k_cache: HipDevBuf::alloc(rt.api.clone(), capacity * kv_out_dim * qsa_elem_bytes)?,
            v_cache: HipDevBuf::alloc(rt.api.clone(), capacity * kv_out_dim * qsa_elem_bytes)?,
            idx_k_raw: HipDevBuf::alloc(rt.api.clone(), capacity * cfg.indexer_head_dim * 4)?,
            idx_k_pool: HipDevBuf::alloc(rt.api.clone(), max_blocks * cfg.indexer_head_dim * 4)?,
            idx_scores: HipDevBuf::alloc(rt.api.clone(), max_blocks * 4)?,
            sel_positions: HipDevBuf::alloc(
                rt.api.clone(),
                sel_rows.max(1) * (cfg.indexer_budget + cfg.indexer_compress_ratio + 8) * 4,
            )?,
            sel_lens,
            capacity,
            qsa_kv_f16,
            sel_rows: sel_rows.max(1),
        })
    }

    pub(crate) fn grow_to(
        &mut self,
        rt: &HipRuntime,
        cfg: &barekrnl_amd::qwen4_model::Qwen4TextConfig,
        needed_seq: usize,
        max_seq: usize,
        live_pos: usize,
        stream: HipStream,
    ) -> Result<bool, String> {
        let needed = needed_seq.min(max_seq);
        if needed <= self.capacity {
            return Ok(false);
        }
        let mut new_cap = self.capacity.max(32768);
        while new_cap < needed {
            let next = new_cap.saturating_mul(2);
            if next <= new_cap {
                new_cap = needed;
                break;
            }
            new_cap = next;
        }
        let new_cap = new_cap.min(max_seq.max(needed).next_multiple_of(4096)).max(needed);
        let new_state = Self::alloc(rt, cfg, new_cap, self.qsa_kv_f16, self.sel_rows)?;
        let live = live_pos.min(self.capacity);
        if live > 0 {
            let cr = cfg.indexer_compress_ratio.max(1);
            let kv_out_dim = cfg.num_key_value_heads * cfg.head_dim;
            let elem_bytes = if self.qsa_kv_f16 { 2 } else { 4 };
            let copy_d2d = |dst: u64, src: u64, bytes: usize| -> Result<(), String> {
                if bytes == 0 {
                    return Ok(());
                }
                rt.api.check(
                    unsafe {
                        (rt.api.hip_memcpy_async)(
                            dst as *mut c_void,
                            src as *const c_void,
                            bytes,
                            barekrnl_amd::hip_ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "qsa grow_to D2D",
                )
            };
            copy_d2d(new_state.k_cache.ptr, self.k_cache.ptr, live * kv_out_dim * elem_bytes)?;
            copy_d2d(new_state.v_cache.ptr, self.v_cache.ptr, live * kv_out_dim * elem_bytes)?;
            copy_d2d(
                new_state.idx_k_raw.ptr,
                self.idx_k_raw.ptr,
                live * cfg.indexer_head_dim * 4,
            )?;
            let pool_blocks = live / cr;
            copy_d2d(
                new_state.idx_k_pool.ptr,
                self.idx_k_pool.ptr,
                pool_blocks * cfg.indexer_head_dim * 4,
            )?;
            // Wait for D2D copies to finish before dropping old buffers.
            rt.sync_stream_fast()?;
        }
        *self = new_state;
        Ok(true)
    }

    pub(crate) fn shrink_to(
        &mut self,
        rt: &HipRuntime,
        cfg: &barekrnl_amd::qwen4_model::Qwen4TextConfig,
        target_cap: usize,
    ) -> Result<bool, String> {
        if self.capacity <= target_cap.max(65536) {
            return Ok(false);
        }
        rt.sync_stream_fast()?;
        *self = Self::alloc(rt, cfg, target_cap, self.qsa_kv_f16, self.sel_rows)?;
        Ok(true)
    }
}

pub(crate) enum AttnState {
    Gdn(GdnLayerState),
    Qsa(Box<QsaLayerState>),
}

pub(crate) struct DenseRingGroup {
    pub(crate) jobs_dev: HipDevBuf,
    pub(crate) items_dev: HipDevBuf,
    pub(crate) n_items: i32,
    pub(crate) xs_words: i32,
    pub(crate) max_k2: i32,
    pub(crate) grid_x: u32,
}

fn build_dense_ring_group(
    rt: &HipRuntime,
    specs: &[(&GpuExl3Weight, u64, u64)],
    hc_target: Option<(u64, u64, usize)>,
    z_gate: u64,
    ring_partial: &HipDevBuf,
    ring_done: &HipDevBuf,
) -> Result<Option<DenseRingGroup>, String> {
    if specs.is_empty() || !specs.iter().all(|(w, _, _)| w.is_front4x8) {
        return Ok(None);
    }
    let mut part_off = 0usize;
    let mut done_off = 0usize;
    let mut max_xs_words = 0usize;
    let mut jobs = Vec::with_capacity(specs.len());
    let mut items = Vec::new();

    for (j, &(w, x_dev, y_dev)) in specs.iter().enumerate() {
        let sk = w.split_k.max(1);
        let (part, done) = if sk > 1 {
            let pb = sk * w.out_dim * 4;
            let db = (w.out_dim / 128) * 4;
            if part_off + pb > ring_partial.bytes || done_off + db > ring_done.bytes {
                return Err("ring scratch overflow".into());
            }
            let p = ring_partial.ptr + part_off as u64;
            let dn = ring_done.ptr + done_off as u64;
            part_off += pb;
            done_off += db;
            (p, dn)
        } else {
            (0u64, 0u64)
        };
        let (hc_h, hc_inj, hc_streams) = hc_target.map_or((0u64, 0u64, 0i32), |(h, inj, s)| (h, inj, s as i32));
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
            z_gate,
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
    let jobs_bytes = unsafe {
        std::slice::from_raw_parts(jobs.as_ptr() as *const u8, std::mem::size_of_val(jobs.as_slice()))
    };
    let items_bytes = unsafe {
        std::slice::from_raw_parts(items.as_ptr() as *const u8, std::mem::size_of_val(items.as_slice()))
    };
    jobs_dev.upload(jobs_bytes)?;
    items_dev.upload(items_bytes)?;

    let max_k2 = jobs.iter().map(|j| j.k2).max().unwrap_or(0);
    let n_items = items.len() as i32;
    let grid_x = (items.len() as u32).clamp(1, rt.isa.cu_count.max(1));
    Ok(Some(DenseRingGroup {
        jobs_dev,
        items_dev,
        n_items,
        xs_words: max_xs_words as i32,
        max_k2,
        grid_x,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GdnStateMode {
    F32,
    F16,
    Bf16,
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveConfig {
    pub enabled: bool,
    pub tau: f32,
    pub k_min: usize,
    pub gdn_f16: bool,
    pub gdn_bf16: bool,
}

impl Default for AdaptiveConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            tau: 0.010,
            k_min: 8,
            gdn_f16: false,
            gdn_bf16: true,
        }
    }
}

impl AdaptiveConfig {
    pub fn default_adaptive() -> Self {
        Self {
            enabled: true,
            tau: 0.010,
            k_min: 8,
            gdn_f16: false,
            gdn_bf16: true,
        }
    }

    pub fn from_flag(enabled: bool) -> Self {
        let active = enabled || std::env::var_os("BAREKRNL_ADAPTIVE").is_some();
        let force_f16 = std::env::var_os("BAREKRNL_ADAPTIVE_GDN_F16").is_some();
        let force_f32 = std::env::var_os("BAREKRNL_GDN_F32").is_some()
            || std::env::var_os("BAREKRNL_NO_GDN_BF16").is_some();
        let mut cfg = Self {
            enabled: active,
            gdn_f16: force_f16,
            gdn_bf16: !force_f16 && !force_f32,
            ..Self::default()
        };
        if let Ok(v) = std::env::var("BAREKRNL_ADAPTIVE_TAU")
            && let Ok(parsed) = v.parse::<f32>()
        {
            cfg.tau = parsed;
        }
        if let Ok(v) = std::env::var("BAREKRNL_ADAPTIVE_KMIN")
            && let Ok(parsed) = v.parse::<usize>()
        {
            cfg.k_min = parsed.max(1);
        }
        cfg
    }

    #[inline]
    pub fn gdn_mode(&self) -> GdnStateMode {
        if self.gdn_f16 {
            GdnStateMode::F16
        } else if self.gdn_bf16 {
            GdnStateMode::Bf16
        } else {
            GdnStateMode::F32
        }
    }

    #[inline]
    pub fn gdn_elem_bytes(&self) -> usize {
        match self.gdn_mode() {
            GdnStateMode::F32 => 4,
            GdnStateMode::F16 | GdnStateMode::Bf16 => 2,
        }
    }
}

pub struct Qwen4Session {
    pub rt: Arc<HipRuntime>,
    pub model: Arc<Qwen4GpuModel>,
    pub model_graph: barekrnl_core::graph::ModelGraph,
    pub adaptive: AdaptiveConfig,
    pub(crate) qsa_kv_f16: bool,
    pub(crate) kv_init_cap: usize,
    /// Identity of the serving configuration for the disk state tier; 0 keeps the tier off.
    pub state_key: u64,
    pub max_seq: usize,
    pub pos: usize,
    pub(crate) rope_pos_delta: i32,
    pub token_history: Vec<u32>,
    pub(crate) resident_tokens: Vec<u32>,
    pub(crate) resident_addon_hash: u64,
    pub(crate) dense_graph_key: GraphKey,

    // Mapped UMA I/O buffers (zero H2D/D2H copy overhead across graph launches)
    pub(crate) step_meta_uma: UmaSlab,  // [token_id: i32, pos: i32]
    ple_e_uma: UmaSlab,                 // [D] f32
    pub(crate) argmax_out_uma: UmaSlab, // [best_id: u32, best_val_bits: u32]

    // Reusable per-token workspace
    pub(crate) h_buf: HipDevBuf, // [S, D] f32
    hc_down_buf: HipDevBuf, // [(L + S) * S] f32
    hc_ss_buf: HipDevBuf,   // [S] f32
    hc_inj_buf: HipDevBuf,  // [S] f32
    hc_w2_scratch: HipDevBuf,
    x_buf: HipDevBuf,       // [D] f32
    y_buf: HipDevBuf,       // [D] f32

    // PLE workspace
    pub(crate) ple_hist: HipDevBuf,  // [9, S * D] f32
    pub(crate) ple_k_buf: HipDevBuf, // [S * D] f32
    pub(crate) ple_v_buf: HipDevBuf, // [D] f32
    pub(crate) ple_u_buf: HipDevBuf, // [S * D] f32
    pub(crate) ple_n_buf: HipDevBuf, // [S * D] f32

    // Attention scratch
    qkv_raw_buf: HipDevBuf,
    qkv_conv_buf: HipDevBuf,
    z_buf: HipDevBuf,
    a_log_buf: HipDevBuf,
    b_log_buf: HipDevBuf,
    q_proj_buf: HipDevBuf,
    q_split_buf: HipDevBuf,
    q_gate_buf: HipDevBuf,
    k_raw_buf: HipDevBuf,
    v_raw_buf: HipDevBuf,
    idx_qk_buf: HipDevBuf,
    idx_q_buf: HipDevBuf,
    attn_out_buf: HipDevBuf,
    qsa_scores_scratch: HipDevBuf,

    // EXL3 dense scratch & front4x8 ring groups
    exl3_xh_f16: HipDevBuf,
    batch4_xh_f16: HipDevBuf,
    exl3_partial: HipDevBuf,
    ab_part_buf: HipDevBuf,
    _ring_partial: HipDevBuf,
    _ring_done: HipDevBuf,
    pub(crate) layer_ring_in: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_qkv: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_z: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_out: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_out_nohc: Vec<Option<DenseRingGroup>>,
    pub(crate) layer_ring_out_nohc_noz: Vec<Option<DenseRingGroup>>,
    pub(crate) lm_head_ring: Option<DenseRingGroup>,
    pub(crate) ev_qkv: HipEvent,
    pub(crate) ev_gdn: HipEvent,

    // MoE workspace (shared across layers)
    router_logits: HipDevBuf,
    shared_weight: HipDevBuf,
    expert_ids: HipDevBuf,
    expert_weights: HipDevBuf,
    active_k_buf: HipDevBuf,
    moe_xh_f16: HipDevBuf,
    moe_up_xh_f16: HipDevBuf,
    moe_gate_part: HipDevBuf,
    moe_up_part: HipDevBuf,
    moe_mid_xh_f16: HipDevBuf,
    moe_down_part: HipDevBuf,
    shared_gate_part: HipDevBuf,
    shared_up_part: HipDevBuf,
    shared_mid_xh_f16: HipDevBuf,
    shared_down_part: HipDevBuf,
    shared_gate_out: HipDevBuf,
    shared_up_out: HipDevBuf,
    shared_down_out: HipDevBuf,
    moe_out: HipDevBuf,
    sg_gu_layers: Vec<HipDevBuf>,
    sg_dn_layers: Vec<HipDevBuf>,
    pub(crate) sg_bases_layers: Vec<HipDevBuf>,
    sg_ctl: HipDevBuf,

    // Logits & GPU argmax
    pub(crate) logits_buf: HipDevBuf,
    pub(crate) argmax_part_vals: HipDevBuf,
    pub(crate) argmax_part_ids: HipDevBuf,
    host_logits: Vec<f32>,
    host_logits_raw: Vec<u8>,

    pub(crate) attn_states: Vec<AttnState>,
    pub(crate) loop_pass_states: Vec<Vec<AttnState>>,
    pub(crate) loop_pass_cur: std::cell::Cell<usize>,
    pub(crate) loop_start_cur: std::cell::Cell<usize>,
    pub(crate) loop_anchor_buf: Option<HipDevBuf>,
    pub(crate) loop_exit_buf: Option<HipDevBuf>,
    pub(crate) loop_taps_bufs: Vec<HipDevBuf>,
    pub(crate) spec: Option<crate::qwen4_spec::BatchedVerifyState>,
    pub(crate) dflash_model: Option<Arc<DFlash2Model>>,
    pub(crate) dflash_state: Option<DFlash2State>,
    pub(crate) prefill: Option<Box<crate::qwen4_prefill::PrefillWorkspace>>,
    pub addons: Arc<RwLock<AddonRegistry>>,
    pub active_addons: ActiveAddonPlan,
    pub(crate) lora_tmp_buf: HipDevBuf,
    /// `addon_hash` of the LoRA plan the captured verify graphs were built for (0 = none).
    /// Captured graphs bake LoRA pointers and scale, so a different LoRA plan must recapture.
    pub(crate) spec_lora_hash: u64,
    pub uma_ple_ring_stats: Arc<crate::uma_ple_ring::UmaPleRingStats>,
    pub plug_calib: crate::plug_calib::PlugCalibration,
}

impl Drop for Qwen4Session {
    fn drop(&mut self) {
        self.invalidate_spec_graphs();
        if let Ok(mut cache) = self.rt.graphs.lock() {
            cache.invalidate(self.dense_graph_key);
        }
        unsafe {
            self.rt.destroy_event(self.ev_qkv);
            self.rt.destroy_event(self.ev_gdn);
        }
    }
}

pub(crate) fn alloc_attn_states_range(
    rt: &Arc<HipRuntime>,
    model: &Qwen4GpuModel,
    start: usize,
    stop: usize,
    max_seq: usize,
    qsa_kv_f16: bool,
    gdn_elem_bytes: usize,
) -> Result<Vec<AttnState>, String> {
    let cfg = &model.cfg;
    let qk_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
    let v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    let qkv_dim = 2 * qk_dim + v_dim;
    let mut attn_states = Vec::with_capacity(stop - start);
    for layer in &model.layers[start..stop] {
        match &layer.attn {
            Qwen4AttnWeights::Gdn { .. } => {
                let conv_hist = HipDevBuf::alloc(rt.api.clone(), 3 * qkv_dim * 4)?;
                let state = HipDevBuf::alloc(
                    rt.api.clone(),
                    cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * gdn_elem_bytes,
                )?;
                conv_hist.zero()?;
                state.zero()?;
                attn_states.push(AttnState::Gdn(GdnLayerState { conv_hist, state }));
            }
            Qwen4AttnWeights::Qsa { .. } => {
                let st = QsaLayerState::alloc(rt, cfg, max_seq, qsa_kv_f16, 16)?;
                attn_states.push(AttnState::Qsa(Box::new(st)));
            }
        }
    }
    Ok(attn_states)
}

pub(crate) fn alloc_attn_states(
    rt: &Arc<HipRuntime>,
    model: &Qwen4GpuModel,
    max_seq: usize,
    qsa_kv_f16: bool,
    gdn_elem_bytes: usize,
) -> Result<Vec<AttnState>, String> {
    alloc_attn_states_range(rt, model, 0, model.layers.len(), max_seq, qsa_kv_f16, gdn_elem_bytes)
}

pub(crate) fn reset_attn_states_on(states: &[AttnState], stream: HipStream) -> Result<(), String> {
    for st in states {
        match st {
            AttnState::Gdn(g) => {
                g.conv_hist.zero_async(stream)?;
                g.state.zero_async(stream)?;
            }
            AttnState::Qsa(q) => {
                // k_cache/v_cache/idx_k_raw/idx_k_pool are strictly written at 0..=pos before read.
                q.sel_lens.zero_async(stream)?;
            }
        }
    }
    Ok(())
}

impl Qwen4Session {
    pub fn new(rt: Arc<HipRuntime>, model: Arc<Qwen4GpuModel>, max_seq: usize) -> Result<Self, String> {
        Self::new_with_adaptive(rt, model, max_seq, AdaptiveConfig::from_flag(false))
    }

    pub fn new_with_adaptive(
        rt: Arc<HipRuntime>,
        model: Arc<Qwen4GpuModel>,
        max_seq: usize,
        adaptive: AdaptiveConfig,
    ) -> Result<Self, String> {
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

        let max_in = d.max(v_dim).max(q_out_dim);
        let max_out = cfg.vocab_size.max(q_out_dim * 2).max(qkv_dim);
        let shared_inter = cfg.shared_expert_intermediate_size;
        let max_sk = 32usize;
        let moe_inter = cfg.moe_intermediate_size;
        let top_k = cfg.num_experts_per_tok;
        let qsa_kv_f16 = std::env::var_os("BAREKRNL_QSA_KV_F32").is_none();
        let kv_init_cap = max_seq.min(32768);
        let attn_states = alloc_attn_states(&rt, &model, kv_init_cap, qsa_kv_f16, adaptive.gdn_elem_bytes())?;

        let ple_hist = HipDevBuf::alloc(rt.api.clone(), 9 * w_dim * 4)?;
        ple_hist.zero()?;
        let h_buf = HipDevBuf::alloc(rt.api.clone(), w_dim * 4)?;
        let hc_inj_buf = HipDevBuf::alloc(rt.api.clone(), s * 4)?;
        let dense_graph_key = GraphKey {
            batch_tokens: 1,
            proposal_kind: 0xA4,
            kv_seq_bucket: (h_buf.ptr as usize) ^ (model.layers.len() << 4),
        };

        let x_buf = HipDevBuf::alloc(rt.api.clone(), d * 4)?;
        let y_buf = HipDevBuf::alloc(rt.api.clone(), d * 4)?;
        let qkv_raw_buf = HipDevBuf::alloc(rt.api.clone(), qkv_dim * 4)?;
        let z_buf = HipDevBuf::alloc(rt.api.clone(), v_dim * 4)?;
        let q_proj_buf = HipDevBuf::alloc(rt.api.clone(), q_out_dim * 2 * 4)?;
        let k_raw_buf = HipDevBuf::alloc(rt.api.clone(), kv_out_dim * 4)?;
        let v_raw_buf = HipDevBuf::alloc(rt.api.clone(), kv_out_dim * 4)?;
        let idx_qk_buf = HipDevBuf::alloc(rt.api.clone(), idx_qk_dim * 4)?;
        let attn_out_buf = HipDevBuf::alloc(rt.api.clone(), v_dim.max(q_out_dim) * 4)?;
        let logits_buf = HipDevBuf::alloc(rt.api.clone(), cfg.vocab_size * 4)?;

        let ring_partial = HipDevBuf::alloc(rt.api.clone(), 8 * (q_out_dim * 2 + 2 * kv_out_dim + idx_qk_dim + cfg.vocab_size).max(16384) * 4)?;
        let ring_done = HipDevBuf::alloc(rt.api.clone(), 16384 * 4)?;
        ring_done.zero()?;

        let use_dual_z_gate = cfg.linear_key_head_dim == 128
            && cfg.linear_value_head_dim == 128
            && !rt.aux_stream.is_null()
            && (std::env::var_os("BAREKRNL_NO_GDN_FUSED").is_none()
                || std::env::var_os("BAREKRNL_ENABLE_DUAL_GDN").is_some());
        let mut layer_ring_in = Vec::with_capacity(model.layers.len());
        let mut layer_ring_qkv = Vec::with_capacity(model.layers.len());
        let mut layer_ring_z = Vec::with_capacity(model.layers.len());
        let mut layer_ring_out = Vec::with_capacity(model.layers.len());
        let mut layer_ring_out_nohc = Vec::with_capacity(model.layers.len());
        let mut layer_ring_out_nohc_noz = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            match &layer.attn {
                Qwen4AttnWeights::Gdn { in_proj_qkv, in_proj_z, out_proj, .. } => {
                    if use_dual_z_gate {
                        layer_ring_in.push(None);
                        layer_ring_qkv.push(build_dense_ring_group(
                            &rt,
                            &[(in_proj_qkv, x_buf.ptr, qkv_raw_buf.ptr)],
                            None,
                            0,
                            &ring_partial,
                            &ring_done,
                        )?);
                        layer_ring_z.push(build_dense_ring_group(
                            &rt,
                            &[(in_proj_z, x_buf.ptr, z_buf.ptr)],
                            None,
                            0,
                            &ring_partial,
                            &ring_done,
                        )?);
                    } else {
                        layer_ring_in.push(build_dense_ring_group(
                            &rt,
                            &[
                                (in_proj_qkv, x_buf.ptr, qkv_raw_buf.ptr),
                                (in_proj_z, x_buf.ptr, z_buf.ptr),
                            ],
                            None,
                            0,
                            &ring_partial,
                            &ring_done,
                        )?);
                        layer_ring_qkv.push(None);
                        layer_ring_z.push(None);
                    }
                    layer_ring_out.push(build_dense_ring_group(
                        &rt,
                        &[(out_proj, attn_out_buf.ptr, y_buf.ptr)],
                        Some((h_buf.ptr, hc_inj_buf.ptr, s)),
                        if use_dual_z_gate { z_buf.ptr } else { 0 },
                        &ring_partial,
                        &ring_done,
                    )?);
                    layer_ring_out_nohc.push(build_dense_ring_group(
                        &rt,
                        &[(out_proj, attn_out_buf.ptr, y_buf.ptr)],
                        None,
                        if use_dual_z_gate { z_buf.ptr } else { 0 },
                        &ring_partial,
                        &ring_done,
                    )?);
                    layer_ring_out_nohc_noz.push(build_dense_ring_group(
                        &rt,
                        &[(out_proj, attn_out_buf.ptr, y_buf.ptr)],
                        None,
                        0,
                        &ring_partial,
                        &ring_done,
                    )?);
                }
                Qwen4AttnWeights::Qsa { q_proj, k_proj, v_proj, indexer_qk_proj, o_proj, .. } => {
                    layer_ring_in.push(build_dense_ring_group(
                        &rt,
                        &[
                            (q_proj, x_buf.ptr, q_proj_buf.ptr),
                            (k_proj, x_buf.ptr, k_raw_buf.ptr),
                            (v_proj, x_buf.ptr, v_raw_buf.ptr),
                            (indexer_qk_proj, x_buf.ptr, idx_qk_buf.ptr),
                        ],
                        None,
                        0,
                        &ring_partial,
                        &ring_done,
                    )?);
                    layer_ring_qkv.push(None);
                    layer_ring_z.push(None);
                    layer_ring_out.push(build_dense_ring_group(
                        &rt,
                        &[(o_proj, attn_out_buf.ptr, y_buf.ptr)],
                        Some((h_buf.ptr, hc_inj_buf.ptr, s)),
                        0,
                        &ring_partial,
                        &ring_done,
                    )?);
                    layer_ring_out_nohc.push(build_dense_ring_group(
                        &rt,
                        &[(o_proj, attn_out_buf.ptr, y_buf.ptr)],
                        None,
                        0,
                        &ring_partial,
                        &ring_done,
                    )?);
                    layer_ring_out_nohc_noz.push(None);
                }
            }
        }
        let lm_head_ring = build_dense_ring_group(
            &rt,
            &[(&model.lm_head, x_buf.ptr, logits_buf.ptr)],
            None,
            0,
            &ring_partial,
            &ring_done,
        )?;
        let ev_qkv = rt.create_event()?;
        let ev_gdn = rt.create_event()?;
        let moe_xh_f16 = HipDevBuf::alloc(rt.api.clone(), top_k * d * 2)?;
        let moe_up_xh_f16 = HipDevBuf::alloc(rt.api.clone(), top_k * d * 2)?;
        let moe_gate_part = HipDevBuf::alloc(rt.api.clone(), top_k * max_sk * moe_inter * 4)?;
        let moe_up_part = HipDevBuf::alloc(rt.api.clone(), top_k * max_sk * moe_inter * 4)?;
        let moe_mid_xh_f16 = HipDevBuf::alloc(rt.api.clone(), top_k * moe_inter * 2)?;
        let moe_down_part = HipDevBuf::alloc(rt.api.clone(), top_k * max_sk * d * 4)?;
        let shared_gate_part = HipDevBuf::alloc(rt.api.clone(), max_sk * shared_inter * 4)?;
        let shared_up_part = HipDevBuf::alloc(rt.api.clone(), max_sk * shared_inter * 4)?;
        let shared_mid_xh_f16 = HipDevBuf::alloc(rt.api.clone(), shared_inter * 2)?;
        let shared_down_part = HipDevBuf::alloc(rt.api.clone(), max_sk * d * 4)?;
        let batch4_xh_f16 = HipDevBuf::alloc(rt.api.clone(), 4 * d * 2)?;

        let mut sg_gu_layers = Vec::with_capacity(model.layers.len());
        let mut sg_dn_layers = Vec::with_capacity(model.layers.len());
        let mut sg_bases_layers = Vec::with_capacity(model.layers.len());
        let sg_ctl = HipDevBuf::alloc(rt.api.clone(), (2 + 16 * (top_k + 1) + d / 128 + 8) * 4)?;
        sg_ctl.zero()?;
        for layer in &model.layers {
            let moe = &layer.moe;
            let mut gu_init = Vec::with_capacity(2 * (top_k + 1));
            let mut dn_init = Vec::with_capacity(top_k + 1);
            for u in 0..top_k {
                gu_init.push(SgLinJob {
                    tiles: 0,
                    xh: moe_xh_f16.ptr + (u * d * 2) as u64,
                    suh: 0,
                    svh: 0,
                    partial: moe_gate_part.ptr + (u * moe_inter * 4) as u64,
                    in_dim: d as i32,
                    out_dim: moe_inter as i32,
                    k2: moe.experts_gate.k2 as i32,
                    rows: 1,
                });
                gu_init.push(SgLinJob {
                    tiles: 0,
                    xh: moe_up_xh_f16.ptr + (u * d * 2) as u64,
                    suh: 0,
                    svh: 0,
                    partial: moe_up_part.ptr + (u * moe_inter * 4) as u64,
                    in_dim: d as i32,
                    out_dim: moe_inter as i32,
                    k2: moe.experts_up.k2 as i32,
                    rows: 1,
                });
                dn_init.push(SgLinJob {
                    tiles: 0,
                    xh: moe_mid_xh_f16.ptr + (u * moe_inter * 2) as u64,
                    suh: 0,
                    svh: 0,
                    partial: moe_down_part.ptr + (u * d * 4) as u64,
                    in_dim: moe_inter as i32,
                    out_dim: d as i32,
                    k2: moe.experts_down.k2 as i32,
                    rows: 1,
                });
            }
            gu_init.push(SgLinJob {
                tiles: moe.shared_gate_proj.trellis.ptr,
                xh: batch4_xh_f16.ptr,
                suh: moe.shared_gate_proj.suh.as_ref().map_or(0, |b| b.ptr),
                svh: moe.shared_gate_proj.svh.as_ref().map_or(0, |b| b.ptr),
                partial: shared_gate_part.ptr,
                in_dim: d as i32,
                out_dim: shared_inter as i32,
                k2: moe.shared_gate_proj.k2 as i32,
                rows: 1,
            });
            gu_init.push(SgLinJob {
                tiles: moe.shared_up_proj.trellis.ptr,
                xh: batch4_xh_f16.ptr + (d * 2) as u64,
                suh: moe.shared_up_proj.suh.as_ref().map_or(0, |b| b.ptr),
                svh: moe.shared_up_proj.svh.as_ref().map_or(0, |b| b.ptr),
                partial: shared_up_part.ptr,
                in_dim: d as i32,
                out_dim: shared_inter as i32,
                k2: moe.shared_up_proj.k2 as i32,
                rows: 1,
            });
            dn_init.push(SgLinJob {
                tiles: moe.shared_down_proj.trellis.ptr,
                xh: shared_mid_xh_f16.ptr,
                suh: moe.shared_down_proj.suh.as_ref().map_or(0, |b| b.ptr),
                svh: moe.shared_down_proj.svh.as_ref().map_or(0, |b| b.ptr),
                partial: shared_down_part.ptr,
                in_dim: shared_inter as i32,
                out_dim: d as i32,
                k2: moe.shared_down_proj.k2 as i32,
                rows: 1,
            });
            let gu_buf = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(gu_init.as_slice()))?;
            let dn_buf = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of_val(dn_init.as_slice()))?;
            gu_buf.upload(unsafe {
                std::slice::from_raw_parts(gu_init.as_ptr() as *const u8, std::mem::size_of_val(gu_init.as_slice()))
            })?;
            dn_buf.upload(unsafe {
                std::slice::from_raw_parts(dn_init.as_ptr() as *const u8, std::mem::size_of_val(dn_init.as_slice()))
            })?;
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
            let b_buf = HipDevBuf::alloc(rt.api.clone(), std::mem::size_of::<SgExpertBases>())?;
            b_buf.upload(unsafe {
                std::slice::from_raw_parts(&bases as *const SgExpertBases as *const u8, std::mem::size_of::<SgExpertBases>())
            })?;
            sg_gu_layers.push(gu_buf);
            sg_dn_layers.push(dn_buf);
            sg_bases_layers.push(b_buf);
        }

        let model_graph = crate::graph_runner::build_qwen4_graph(cfg);
        let (mg_tot, mg_prim, mg_aux) = crate::graph_runner::queue_op_counts(&model_graph);
        if std::env::var_os("BAREKRNL_PROFILE").is_some() {
            println!("MODEL_GRAPH: family={} ops={mg_tot} primary={mg_prim} aux={mg_aux}", model_graph.model_family);
        }

        let active_k_buf = HipDevBuf::alloc(rt.api.clone(), 16)?;
        active_k_buf.zero()?;
        let hc_w2_scratch = HipDevBuf::alloc(
            rt.api.clone(),
            crate::qwen4_spec::hc_frag_scratch_bytes(cfg.hc_lowrank, cfg.hc_count),
        )?;
        hc_w2_scratch.zero()?;

        let addons = Arc::new(RwLock::new(AddonRegistry::new(rt.api.clone(), &model.cfg)));
        let lora_tmp_buf = HipDevBuf::alloc(rt.api.clone(), 512 * 256 * 4)?;
        let cpu_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let ek2 = model.layers.first().map_or(8, |l| l.moe.experts_gate.k2);
        let dk2 = model.layers.first().map_or(12, |l| match &l.attn {
            Qwen4AttnWeights::Gdn { in_proj_qkv, .. } => in_proj_qkv.k2,
            Qwen4AttnWeights::Qsa { q_proj, .. } => q_proj.k2,
        });
        let arch_name = "Qwen4Exp";
        let model_sig = crate::plug_calib::PlugCalibration::build_model_sig(
            arch_name,
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.moe_intermediate_size,
            ek2 as i32,
            dk2 as i32,
            cfg.vocab_size,
        );
        let dcosts = crate::qwen4_spec::DraftCosts::from_model_scale(cfg, &model);
        let plug_calib = crate::plug_calib::PlugCalibration::load_or_calibrate(
            &rt.isa.gcn_arch_name,
            rt.isa.cu_count,
            cpu_threads,
            rt.api.has_hipblaslt(),
            crate::plug_calib::read_available_ram_mib(),
            model_sig,
            cfg.vocab_size,
            &dcosts.verify_ms,
            dcosts.mtp_ms,
        );
        let uma_ple_ring_stats = Arc::new(crate::uma_ple_ring::UmaPleRingStats::new(cpu_threads));
        let mut sess = Self {
            model: model.clone(),
            model_graph,
            adaptive,
            qsa_kv_f16,
            kv_init_cap,
            state_key: 0,
            max_seq,
            pos: 0,
            rope_pos_delta: 0,
            token_history: Vec::with_capacity(kv_init_cap),
            resident_tokens: Vec::with_capacity(kv_init_cap),
            resident_addon_hash: 0,
            dense_graph_key,
            step_meta_uma: rt.alloc_mapped_uma_slab(256)?,
            ple_e_uma: rt.alloc_mapped_uma_slab(d * 4)?,
            argmax_out_uma: rt.alloc_mapped_uma_slab(256)?,
            h_buf,
            hc_down_buf: HipDevBuf::alloc(rt.api.clone(), (cfg.hc_lowrank + s) * s * 4)?,
            hc_ss_buf: HipDevBuf::alloc(rt.api.clone(), s * 4)?,
            hc_inj_buf,
            hc_w2_scratch,
            x_buf,
            y_buf,
            ple_hist,
            ple_k_buf: HipDevBuf::alloc(rt.api.clone(), w_dim * 4)?,
            ple_v_buf: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            ple_u_buf: HipDevBuf::alloc(rt.api.clone(), w_dim * 4)?,
            ple_n_buf: HipDevBuf::alloc(rt.api.clone(), w_dim * 4)?,
            qkv_raw_buf,
            qkv_conv_buf: HipDevBuf::alloc(rt.api.clone(), qkv_dim * 4)?,
            z_buf,
            a_log_buf: HipDevBuf::alloc(rt.api.clone(), cfg.linear_num_value_heads * 4)?,
            b_log_buf: HipDevBuf::alloc(rt.api.clone(), cfg.linear_num_value_heads * 4)?,
            q_proj_buf,
            q_split_buf: HipDevBuf::alloc(rt.api.clone(), q_out_dim * 4)?,
            q_gate_buf: HipDevBuf::alloc(rt.api.clone(), q_out_dim * 4)?,
            k_raw_buf,
            v_raw_buf,
            idx_qk_buf,
            idx_q_buf: HipDevBuf::alloc(rt.api.clone(), idx_q_dim * 4)?,
            attn_out_buf,
            qsa_scores_scratch: HipDevBuf::alloc(
                rt.api.clone(),
                kv_init_cap.div_ceil(cfg.indexer_compress_ratio.max(1)) * 4,
            )?,
            exl3_xh_f16: HipDevBuf::alloc(rt.api.clone(), max_in * 2)?,
            batch4_xh_f16,
            exl3_partial: HipDevBuf::alloc(rt.api.clone(), max_sk * max_out * 4)?,
            ab_part_buf: HipDevBuf::alloc(rt.api.clone(), 8 * 2 * cfg.linear_num_value_heads * 4)?,
            _ring_partial: ring_partial,
            _ring_done: ring_done,
            layer_ring_in,
            layer_ring_qkv,
            layer_ring_z,
            layer_ring_out,
            layer_ring_out_nohc,
            layer_ring_out_nohc_noz,
            lm_head_ring,
            ev_qkv,
            ev_gdn,
            router_logits: HipDevBuf::alloc(rt.api.clone(), 4 * (cfg.num_experts + 1) * 4)?,
            shared_weight: HipDevBuf::alloc(rt.api.clone(), 16)?,
            expert_ids: HipDevBuf::alloc(rt.api.clone(), top_k * 4)?,
            expert_weights: HipDevBuf::alloc(rt.api.clone(), top_k * 4)?,
            active_k_buf,
            moe_xh_f16,
            moe_up_xh_f16,
            moe_gate_part,
            moe_up_part,
            moe_mid_xh_f16,
            moe_down_part,
            shared_gate_part,
            shared_up_part,
            shared_mid_xh_f16,
            shared_down_part,
            shared_gate_out: HipDevBuf::alloc(rt.api.clone(), shared_inter * 4)?,
            shared_up_out: HipDevBuf::alloc(rt.api.clone(), shared_inter * 4)?,
            shared_down_out: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            moe_out: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            sg_gu_layers,
            sg_dn_layers,
            sg_bases_layers,
            sg_ctl,
            logits_buf,
            argmax_part_vals: HipDevBuf::alloc(rt.api.clone(), 128 * 4)?,
            argmax_part_ids: HipDevBuf::alloc(rt.api.clone(), 128 * 4)?,
            host_logits: vec![0.0f32; cfg.vocab_size],
            host_logits_raw: vec![0u8; cfg.vocab_size * 4],
            attn_states,
            loop_pass_states: Vec::new(),
            loop_pass_cur: std::cell::Cell::new(0),
            loop_start_cur: std::cell::Cell::new(0),
            loop_anchor_buf: None,
            loop_exit_buf: None,
            loop_taps_bufs: Vec::new(),
            spec: None,
            dflash_model: None,
            dflash_state: None,
            prefill: None,
            addons,
            active_addons: ActiveAddonPlan::default(),
            lora_tmp_buf,
            spec_lora_hash: 0,
            uma_ple_ring_stats,
            plug_calib,
            rt,
        };
        if max_seq >= 64 && std::env::var_os("BAREKRNL_NO_WARMUP").is_none() {
            sess.warmup_prefill_workspace(max_seq.min(crate::qwen4_prefill::PREFILL_CHUNK_CAP))?;
        }
        Ok(sess)
    }

    pub fn set_adaptive(&mut self, adaptive: AdaptiveConfig) {
        self.adaptive = adaptive;
        self.invalidate_spec_graphs();
        if let Ok(mut cache) = self.rt.graphs.lock() {
            cache.invalidate(self.dense_graph_key);
        }
    }

    pub fn set_addons_registry(&mut self, registry: Arc<RwLock<AddonRegistry>>) {
        self.addons = registry;
        self.invalidate_spec_graphs();
    }

    pub fn attach_dflash2(&mut self, model: Arc<DFlash2Model>) -> Result<(), String> {
        let state = DFlash2State::alloc(&self.rt, &model, 512)?;
        self.dflash_model = Some(model);
        self.dflash_state = Some(state);
        self.invalidate_spec_graphs();
        Ok(())
    }

    #[inline]
    pub fn dflash_ready(&self) -> bool {
        !self.active_addons.has_trunk_mods()
            && self.dflash_model.is_some()
            && self.dflash_state.as_ref().is_some_and(|st| st.ctx_len == self.pos)
    }

    #[inline]
    pub fn dflash_tap_needs_x(&self) -> bool {
        self.dflash_model
            .as_ref()
            .is_some_and(|m| !m.tap_mode.is_post_layer())
    }

    pub fn set_active_addons(&mut self, plan: ActiveAddonPlan) -> Result<(), String> {
        let need = 512usize.saturating_mul(plan.max_lora_rank.max(1)).saturating_mul(4);
        if need > self.lora_tmp_buf.bytes {
            self.lora_tmp_buf = HipDevBuf::alloc(self.rt.api.clone(), need)?;
            // Graphs captured with the old buffer pointer are stale.
            self.spec_lora_hash = 0;
            self.invalidate_spec_graphs();
        }
        if !plan.lora_active.is_empty() && plan.addon_hash != self.spec_lora_hash {
            // Verify graphs keyed with the LoRA bit were captured for another LoRA plan.
            if self.spec_lora_hash != 0 {
                self.invalidate_spec_graphs();
            }
            self.spec_lora_hash = plan.addon_hash;
        }
        self.active_addons = plan;
        Ok(())
    }

    #[inline]
    pub(crate) fn attn_state(&self, l: usize) -> &AttnState {
        let p = self.loop_pass_cur.get();
        if p == 0 {
            &self.attn_states[l]
        } else {
            &self.loop_pass_states[p - 1][l - self.loop_start_cur.get()]
        }
    }

    pub(crate) fn loop_geometry(&self) -> Option<(usize, usize, usize, usize, f32)> {
        let (lp_idx, passes, exit_str) = self.active_addons.loop_active?;
        let reg = self.addons.read().ok()?;
        let lp = reg.loop_adapter(lp_idx)?;
        Some((lp_idx, lp.start, lp.stop, passes, exit_str))
    }

    pub(crate) fn ensure_loop_workspace(&mut self, max_m: usize) -> Result<(), String> {
        let Some((_, start, stop, passes, _)) = self.loop_geometry() else {
            return Ok(());
        };
        let need_pass_slots = passes.saturating_sub(1);
        let mut cur_cap = self.kv_init_cap.max(self.pos.max(1));
        for st in &self.attn_states {
            if let AttnState::Qsa(q) = st {
                cur_cap = cur_cap.max(q.capacity);
            }
        }
        let expected_len = stop - start;
        if self.loop_pass_states.iter().any(|v| v.len() != expected_len) {
            self.loop_pass_states.clear();
        }
        let gdn_elem_bytes = self.adaptive.gdn_elem_bytes();
        while self.loop_pass_states.len() < need_pass_slots {
            self.loop_pass_states.push(alloc_attn_states_range(
                &self.rt,
                &self.model,
                start,
                stop,
                cur_cap,
                self.qsa_kv_f16,
                gdn_elem_bytes,
            )?);
        }
        let stream = self.rt.stream;
        let cfg = &self.model.cfg;
        for pass_vec in &mut self.loop_pass_states {
            for st in pass_vec {
                if let AttnState::Qsa(q) = st {
                    let _ = q.grow_to(&self.rt, cfg, cur_cap, self.max_seq, self.pos, stream)?;
                }
            }
        }
        let w_bytes = max_m.max(1) * cfg.hc_count * cfg.hidden_size * 4;
        if self.loop_anchor_buf.as_ref().is_none_or(|b| b.bytes < w_bytes) {
            self.loop_anchor_buf = Some(HipDevBuf::alloc(self.rt.api.clone(), w_bytes)?);
        }
        if self.loop_exit_buf.as_ref().is_none_or(|b| b.bytes < w_bytes) {
            self.loop_exit_buf = Some(HipDevBuf::alloc(self.rt.api.clone(), w_bytes)?);
        }
        let n_taps = (stop - start) / 4;
        if self.loop_taps_bufs.len() < n_taps || self.loop_taps_bufs.iter().any(|b| b.bytes < w_bytes) {
            self.loop_taps_bufs.clear();
            for _ in 0..n_taps {
                self.loop_taps_bufs.push(HipDevBuf::alloc(self.rt.api.clone(), w_bytes)?);
            }
        }
        Ok(())
    }

    pub(crate) fn copy_h_dtod(&self, dst: u64, src: u64, m: usize, stream: HipStream) -> Result<(), String> {
        let bytes = m * self.model.cfg.hc_count * self.model.cfg.hidden_size * 4;
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy_async)(
                    dst as *mut c_void,
                    src as *const c_void,
                    bytes,
                    barekrnl_amd::hip_ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy_h_dtod",
        )
    }

    pub(crate) fn run_loop_enter_on(
        &self,
        loop_idx: usize,
        h_ptr: u64,
        m: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        let reg = self.addons.read().map_err(|_| "addons rwlock poisoned")?;
        let lp = reg.loop_adapter(loop_idx).ok_or_else(|| "missing loop adapter")?;
        let anchor = self.loop_anchor_buf.as_ref().ok_or("missing loop_anchor_buf")?;
        let mut ap = anchor.ptr;
        let mut pp = h_ptr;
        let mut cp = lp.carry_tanh_gpu.ptr;
        let mut dp = lp.entry.down_srd_gpu.ptr;
        let mut up = lp.entry.up_srd_gpu.ptr;
        let mut op = h_ptr;
        let (mut mi, mut si, mut di, mut ri) = (
            m as i32,
            lp.streams as i32,
            lp.hidden_size as i32,
            lp.rank as i32,
        );
        let mut args = [
            &mut ap as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "loop_enter_f32",
            (m as u32, lp.streams as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    pub(crate) fn run_loop_mix_on(
        &self,
        loop_idx: usize,
        tap: usize,
        h_ptr: u64,
        m: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        let reg = self.addons.read().map_err(|_| "addons rwlock poisoned")?;
        let lp = reg.loop_adapter(loop_idx).ok_or_else(|| "missing loop adapter")?;
        let mx = lp.mixers.get(tap).ok_or_else(|| format!("missing loop mixer tap {tap}"))?;
        let prev_tap = self.loop_taps_bufs.get(tap).ok_or("missing loop_taps_buf")?;
        let mut hp = h_ptr;
        let mut ptp = prev_tap.ptr;
        let mut dp = mx.down_srd_gpu.ptr;
        let mut up = mx.up_srd_gpu.ptr;
        let (mut mi, mut si, mut di, mut ri) = (
            m as i32,
            lp.streams as i32,
            lp.hidden_size as i32,
            lp.rank as i32,
        );
        let mut args = [
            &mut hp as *mut _ as *mut c_void,
            &mut ptp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut mi as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "loop_mix_f32",
            (m as u32, lp.streams as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )?;
        self.copy_h_dtod(prev_tap.ptr, h_ptr, m, stream)
    }

    pub(crate) fn run_loop_blend_exit_on(
        &self,
        h_ptr: u64,
        m: usize,
        weight: f32,
        stream: HipStream,
    ) -> Result<(), String> {
        let stock = self.loop_exit_buf.as_ref().ok_or("missing loop_exit_buf")?;
        let total = (m * self.model.cfg.hc_count * self.model.cfg.hidden_size) as i32;
        let mut sp = stock.ptr;
        let mut hp = h_ptr;
        let mut wi = weight;
        let mut ti = total;
        let mut args = [
            &mut sp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "loop_blend_exit_f32",
            ((total as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    #[inline]
    pub(crate) fn has_attn_out_mod(&self, layer: usize) -> bool {
        if !self.active_addons.has_forward_mods() {
            return false;
        }
        self.addons
            .read()
            .map(|r| r.plan_has_attn_out_mod(&self.active_addons, layer))
            .unwrap_or(false)
    }

    #[inline]
    pub(crate) fn has_layer_target(&self, layer: usize, target: LoraTarget) -> bool {
        if self.active_addons.lora_active.is_empty() {
            return false;
        }
        self.addons
            .read()
            .map(|r| r.plan_has_layer_target(&self.active_addons, layer, target))
            .unwrap_or(false)
    }

    #[inline]
    pub(crate) fn has_gdn_pre_mod(&self, layer: usize) -> bool {
        self.has_layer_target(layer, LoraTarget::GdnQkv)
            || self.has_layer_target(layer, LoraTarget::GdnZ)
            || self.has_layer_target(layer, LoraTarget::GdnA)
            || self.has_layer_target(layer, LoraTarget::GdnB)
            || self.has_layer_target(layer, LoraTarget::GdnOut)
    }

    pub(crate) fn apply_steering_on(
        &self,
        layer: usize,
        hook: SteeringHook,
        hc_f32_msd: u64,
        hc_f16_smd: u64,
        m: usize,
        s: usize,
        m_pitch: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if m == 0 || s == 0 || self.active_addons.steering_active.is_empty() {
            return Ok(());
        }
        let reg = self.addons.read().map_err(|_| "addons rwlock poisoned")?;
        let d = self.model.cfg.hidden_size;
        for &(st_idx, req_scale) in &self.active_addons.steering_active {
            if req_scale == 0.0 {
                continue;
            }
            let Some(st) = reg.steering(st_idx) else {
                continue;
            };
            if st.hook != hook {
                continue;
            }
            let Some(Some(sl)) = st.layers.get(layer) else {
                continue;
            };
            let eff_scale = req_scale * sl.strength;
            if eff_scale == 0.0 {
                continue;
            }
            let mut basis_ptr = sl.basis_gpu.ptr;
            let mut es = eff_scale;
            let mut mode_i = st.mode as i32;
            let mut rank_i = sl.rank as i32;
            let mut m_i = m as i32;
            let mut s_i = s as i32;
            let mut d_i = d as i32;
            if hc_f32_msd != 0 {
                let mut h_ptr = hc_f32_msd;
                let mut args = [
                    &mut h_ptr as *mut _ as *mut c_void,
                    &mut basis_ptr as *mut _ as *mut c_void,
                    &mut es as *mut _ as *mut c_void,
                    &mut mode_i as *mut _ as *mut c_void,
                    &mut rank_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut s_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "steering_apply_hc_f32",
                    (m as u32, s as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            } else if hc_f16_smd != 0 {
                let mut h_ptr = hc_f16_smd;
                let mut mp_i = m_pitch as i32;
                let mut args = [
                    &mut h_ptr as *mut _ as *mut c_void,
                    &mut basis_ptr as *mut _ as *mut c_void,
                    &mut es as *mut _ as *mut c_void,
                    &mut mode_i as *mut _ as *mut c_void,
                    &mut rank_i as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut s_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut mp_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "steering_apply_hc_f16",
                    (m as u32, s as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn apply_lora_on(
        &self,
        layer: Option<usize>,
        target: LoraTarget,
        x_f16_opt: u64,
        x_f32_opt: u64,
        y_f32_opt: u64,
        y_f16_opt: u64,
        m: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        self.apply_lora_on_strided(layer, target, x_f16_opt, x_f32_opt, y_f32_opt, y_f16_opt, m, 0, 0, stream)
    }

    pub(crate) fn apply_lora_on_strided(
        &self,
        layer: Option<usize>,
        target: LoraTarget,
        x_f16_opt: u64,
        x_f32_opt: u64,
        y_f32_opt: u64,
        y_f16_opt: u64,
        m: usize,
        y_row_stride: usize,
        y_col_off: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if m == 0 || self.active_addons.lora_active.is_empty() {
            return Ok(());
        }
        let reg = self.addons.read().map_err(|_| "addons rwlock poisoned")?;
        for &(lora_idx, req_scale) in &self.active_addons.lora_active {
            if req_scale == 0.0 {
                continue;
            }
            let Some(lr) = reg.lora(lora_idx) else {
                continue;
            };
            let pair = match layer {
                None => {
                    if target == LoraTarget::LmHead {
                        lr.lm_head.as_ref()
                    } else {
                        None
                    }
                }
                Some(l) => lr.layer_pair(l, target),
            };
            let Some(pair) = pair else {
                continue;
            };
            let eff_scale = req_scale * pair.alpha_over_rank;
            if eff_scale == 0.0 || pair.rank == 0 {
                continue;
            }
            let tmp_need = m * pair.rank * 4;
            if tmp_need > self.lora_tmp_buf.bytes {
                return Err(format!(
                    "lora_tmp_buf too small: need {tmp_need} B, have {} B",
                    self.lora_tmp_buf.bytes
                ));
            }
            let mut xf16 = x_f16_opt;
            let mut xf32 = x_f32_opt;
            let mut ap = pair.a_f16_gpu.ptr;
            let mut tp = self.lora_tmp_buf.ptr;
            let mut m_i = m as i32;
            let mut k_i = pair.in_dim as i32;
            let mut r_i = pair.rank as i32;
            let mut a_args = [
                &mut xf16 as *mut _ as *mut c_void,
                &mut xf32 as *mut _ as *mut c_void,
                &mut ap as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut k_i as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "lora_a_f16_f32",
                (pair.rank as u32, m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut a_args,
            )?;

            let mut bp = pair.b_f16_gpu.ptr;
            let mut yf32 = y_f32_opt;
            let mut yf16 = y_f16_opt;
            let mut es = eff_scale;
            let mut n_i = pair.out_dim as i32;
            let mut yrs_i = y_row_stride as i32;
            let mut yco_i = y_col_off as i32;
            let mut b_args = [
                &mut tp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut yf32 as *mut _ as *mut c_void,
                &mut yf16 as *mut _ as *mut c_void,
                &mut es as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut n_i as *mut _ as *mut c_void,
                &mut r_i as *mut _ as *mut c_void,
                &mut yrs_i as *mut _ as *mut c_void,
                &mut yco_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "lora_b_add_f16_f32",
                ((pair.out_dim as u32).div_ceil(256), m as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut b_args,
            )?;
        }
        Ok(())
    }

    pub(crate) fn ensure_kv_capacity(&mut self, needed_seq: usize) -> Result<(), String> {
        if needed_seq > self.max_seq {
            return Err(format!(
                "requested seq {} exceeds max_seq {}",
                needed_seq, self.max_seq
            ));
        }
        let stream = self.rt.stream;
        let cfg = &self.model.cfg;
        let cr = cfg.indexer_compress_ratio.max(1);
        let mut grew = false;
        let mut max_cap = self.kv_init_cap;
        for st in &mut self.attn_states {
            if let AttnState::Qsa(q) = st {
                if q.grow_to(&self.rt, cfg, needed_seq, self.max_seq, self.pos, stream)? {
                    grew = true;
                }
                max_cap = max_cap.max(q.capacity);
            }
        }
        for pass_vec in &mut self.loop_pass_states {
            for st in pass_vec {
                if let AttnState::Qsa(q) = st {
                    if q.grow_to(&self.rt, cfg, needed_seq, self.max_seq, self.pos, stream)? {
                        grew = true;
                    }
                    max_cap = max_cap.max(q.capacity);
                }
            }
        }
        if let Some(ref mut sp) = self.spec {
            let mtp_pos = sp.mtp_pos;
            if let Some(ref mut mq) = sp.mtp_qsa_state {
                if mq.grow_to(&self.rt, cfg, needed_seq, self.max_seq, mtp_pos, stream)? {
                    grew = true;
                }
                max_cap = max_cap.max(mq.capacity);
            }
            let need_spec_scores = crate::qwen4_spec::VERIFY_MAX_M * max_cap.div_ceil(cr) * 4;
            if sp.qsa_scores_scratch.bytes < need_spec_scores {
                self.rt.sync_stream_fast()?;
                sp.qsa_scores_scratch = HipDevBuf::alloc(self.rt.api.clone(), need_spec_scores)?;
                grew = true;
            }
        }
        let need_sess_scores = max_cap.div_ceil(cr) * 4;
        if self.qsa_scores_scratch.bytes < need_sess_scores {
            self.rt.sync_stream_fast()?;
            self.qsa_scores_scratch = HipDevBuf::alloc(self.rt.api.clone(), need_sess_scores)?;
            grew = true;
        }
        if grew {
            self.invalidate_spec_graphs();
            if let Ok(mut cache) = self.rt.graphs.lock() {
                cache.invalidate(self.dense_graph_key);
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_scores_scratch_for_cap(&mut self, cap: usize) -> Result<(), String> {
        let cr = self.model.cfg.indexer_compress_ratio.max(1);
        let blocks = cap.div_ceil(cr);
        let mut resized = false;
        if self.qsa_scores_scratch.bytes < blocks * 4 {
            self.rt.sync_stream_fast()?;
            self.qsa_scores_scratch = HipDevBuf::alloc(self.rt.api.clone(), blocks * 4)?;
            resized = true;
        }
        if let Some(ref mut sp) = self.spec {
            let need_spec = crate::qwen4_spec::VERIFY_MAX_M * blocks * 4;
            if sp.qsa_scores_scratch.bytes < need_spec {
                self.rt.sync_stream_fast()?;
                sp.qsa_scores_scratch = HipDevBuf::alloc(self.rt.api.clone(), need_spec)?;
                resized = true;
            }
        }
        if resized {
            self.invalidate_spec_graphs();
            if let Ok(mut cache) = self.rt.graphs.lock() {
                cache.invalidate(self.dense_graph_key);
            }
        }
        Ok(())
    }

    pub fn reset_state(&mut self) -> Result<(), String> {
        let stream = self.rt.stream;
        self.rt.sync_stream_fast()?;
        self.pos = 0;
        self.rope_pos_delta = 0;
        self.token_history.clear();
        self.h_buf.zero_async(stream)?;
        self.ple_hist.zero_async(stream)?;
        reset_attn_states_on(&self.attn_states, stream)?;
        for pass_vec in &self.loop_pass_states {
            reset_attn_states_on(pass_vec, stream)?;
        }
        self.loop_pass_cur.set(0);
        if let Some(ref mut df_st) = self.dflash_state {
            df_st.reset();
        }
        if let Some(ref mut sp) = self.spec {
            sp.reset_caches_on(stream)?;
        }
        let target_cap = self.kv_init_cap;
        let cfg = &self.model.cfg;
        let mut shrank = false;
        for st in &mut self.attn_states {
            if let AttnState::Qsa(q) = st
                && q.shrink_to(&self.rt, cfg, target_cap)?
            {
                shrank = true;
            }
        }
        for pass_vec in &mut self.loop_pass_states {
            for st in pass_vec {
                if let AttnState::Qsa(q) = st
                    && q.shrink_to(&self.rt, cfg, target_cap)?
                {
                    shrank = true;
                }
            }
        }
        if let Some(ref mut sp) = self.spec
            && let Some(ref mut mq) = sp.mtp_qsa_state
            && mq.shrink_to(&self.rt, cfg, target_cap)?
        {
            shrank = true;
        }
        if shrank {
            let cr = cfg.indexer_compress_ratio.max(1);
            let blocks = target_cap.div_ceil(cr);
            if self.qsa_scores_scratch.bytes > blocks.max(65536) * 4 {
                self.qsa_scores_scratch = HipDevBuf::alloc(self.rt.api.clone(), blocks * 4)?;
            }
            if let Some(ref mut sp) = self.spec
                && sp.qsa_scores_scratch.bytes > crate::qwen4_spec::VERIFY_MAX_M * blocks.max(65536) * 4
            {
                sp.qsa_scores_scratch = HipDevBuf::alloc(
                    self.rt.api.clone(),
                    crate::qwen4_spec::VERIFY_MAX_M * blocks * 4,
                )?;
            }
            self.invalidate_spec_graphs();
            if let Ok(mut cache) = self.rt.graphs.lock() {
                cache.invalidate(self.dense_graph_key);
            }
        }
        Ok(())
    }

    pub fn download_last_logits(&self) -> Result<Vec<f32>, String> {
        let mut raw = vec![0u8; self.model.cfg.vocab_size * 4];
        self.logits_buf.download(&mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    }

    fn exl3_gemv_and_out_on(
        &self,
        w: &GpuExl3Weight,
        xh_dev: u64,
        part_dev: u64,
        out_dev: u64,
        run_out_wht: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        self.rt.launch_exl3_gemv_and_out_wht(
            w.trellis.ptr,
            xh_dev,
            part_dev,
            w.svh.as_ref().map(|b| b.ptr).unwrap_or(0),
            out_dev,
            w.in_dim as i32,
            w.out_dim as i32,
            w.k2 as i32,
            w.cb_id,
            w.split_k as i32,
            w.is_front,
            run_out_wht,
            stream,
        )
    }

    fn run_hadamard_in_batch_on(&self, x_dev: u64, slots: &[(u64, u64)], in_dim: usize, stream: HipStream) -> Result<(), String> {
        let count = slots.len();
        if count == 0 || count > 4 {
            return Err(format!("invalid batch hadamard count {count}"));
        }
        let mut xp = x_dev;
        let (mut s0, mut d0) = slots[0];
        let (mut s1, mut d1) = slots.get(1).copied().unwrap_or((0, 0));
        let (mut s2, mut d2) = slots.get(2).copied().unwrap_or((0, 0));
        let (mut s3, mut d3) = slots.get(3).copied().unwrap_or((0, 0));
        let mut ni = in_dim as i32;
        let mut args = [
            &mut xp as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut d0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut d1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut d2 as *mut _ as *mut c_void,
            &mut s3 as *mut _ as *mut c_void,
            &mut d3 as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "hadamard128_in_batch_f16",
            ((in_dim as u32) / 128, count as u32, 1),
            (32, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    /// Raw GGUF linear: f32 x -> f32 out straight from the quantized rows (no Hadamard rotation).
    fn gguf_linear_on(&self, w: &GpuExl3Weight, x_dev: u64, out_dev: u64, stream: HipStream) -> Result<(), String> {
        let fmt = match w.ggml {
            8 => barekrnl_core::traits::QuantFormat::Q8_0,
            14 => barekrnl_core::traits::QuantFormat::Q6_K,
            30 => barekrnl_core::traits::QuantFormat::BF16,
            other => return Err(format!("GGUF linear: unsupported ggml type {other}")),
        };
        self.rt.launch_gemv_m1(fmt, w.trellis.ptr, x_dev, out_dev, w.out_dim as i32, w.in_dim as i32, stream)
    }

    /// GGUF MoE: shared expert via raw gemv, routed experts via two fused kernels (gate/up SwiGLU, weighted down + combine).
    fn run_moe_gguf_on(&self, layer_idx: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let moe = &self.model.layers[layer_idx].moe;
        self.gguf_linear_on(&moe.shared_gate_proj, self.x_buf.ptr, self.shared_gate_out.ptr, stream)?;
        self.gguf_linear_on(&moe.shared_up_proj, self.x_buf.ptr, self.shared_up_out.ptr, stream)?;
        self.rt.launch_swiglu_f32(
            self.shared_gate_out.ptr,
            self.shared_up_out.ptr,
            self.shared_gate_out.ptr,
            cfg.shared_expert_intermediate_size as i32,
            stream,
        )?;
        self.gguf_linear_on(&moe.shared_down_proj, self.shared_gate_out.ptr, self.shared_down_out.ptr, stream)?;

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
        let mut eid = self.expert_ids.ptr;
        let mut ewt = self.expert_weights.ptr;
        let mut swt = self.shared_weight.ptr;
        let mut xp = self.x_buf.ptr;
        let mut mid = self.moe_gate_part.ptr;
        let mut sdo = self.shared_down_out.ptr;
        let mut mo = self.moe_out.ptr;
        let mut inter = eg.out_dim as i32;
        let mut d = eg.in_dim as i32;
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
            &mut d as *mut _ as *mut c_void,
            &mut gu_row as *mut _ as *mut c_void,
            &mut gu_stride as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            &format!("moe_gguf_gate_up_{sfx}_f32"),
            ((inter as u32).div_ceil(8), tk as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut gu_args,
        )?;
        let mut dn_args = [
            &mut wd as *mut _ as *mut c_void,
            &mut eid as *mut _ as *mut c_void,
            &mut ewt as *mut _ as *mut c_void,
            &mut mid as *mut _ as *mut c_void,
            &mut sdo as *mut _ as *mut c_void,
            &mut swt as *mut _ as *mut c_void,
            &mut mo as *mut _ as *mut c_void,
            &mut d as *mut _ as *mut c_void,
            &mut inter as *mut _ as *mut c_void,
            &mut dn_row as *mut _ as *mut c_void,
            &mut dn_stride as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            &format!("moe_gguf_down_combine_{sfx}_f32"),
            ((d as u32).div_ceil(8), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut dn_args,
        )
    }

    fn exl3_linear_on(&self, w: &GpuExl3Weight, x_dev: u64, out_dev: u64, stream: HipStream) -> Result<(), String> {
        if w.ggml != 0 {
            return self.gguf_linear_on(w, x_dev, out_dev, stream);
        }
        let suh = w.suh.as_ref().map(|b| b.ptr).unwrap_or(0);
        self.run_hadamard_in_batch_on(x_dev, &[(suh, self.exl3_xh_f16.ptr)], w.in_dim, stream)?;
        self.exl3_gemv_and_out_on(w, self.exl3_xh_f16.ptr, self.exl3_partial.ptr, out_dev, true, stream)
    }

    fn f16_linear_on(&self, w_ptr: u64, x_ptr: u64, out_ptr: u64, rows: usize, cols: usize, stream: HipStream) -> Result<(), String> {
        let mut wa = w_ptr;
        let mut xa = x_ptr;
        let mut oa = out_ptr;
        let mut r = rows as i32;
        let mut c = cols as i32;
        let mut args = [
            &mut wa as *mut _ as *mut c_void,
            &mut xa as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
        ];
        let gx = (rows as u32).div_ceil(16);
        self.rt.launch_kernel("gemv_m1_f16", (gx, 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    fn run_hc_read_body_on(&self, hc: &GpuHcMixer, x_out: u64, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let l = cfg.hc_lowrank;
        let m = hc.fn_q8.rows;
        if let Some(ref frag) = hc.fn_q8_frag
            && let Some(ref u_frag_buf) = hc.up_q8_frag
            && hc.is_packed_up
            && !hc.is_q4
            && d == 2560
            && s == 4
            && l == 320
            && m <= 336
            && std::env::var_os("BAREKRNL_NO_HC_W2").is_none()
        {
            let mut f_frag = frag.ptr;
            let mut f_sc = hc.fn_q8.scales_f16.ptr;
            let mut u_frag = u_frag_buf.ptr;
            let mut u_sc = hc.up_q8.scales_f16.ptr;
            let mut nf = hc.norm_f16.ptr;
            let mut hp = self.h_buf.ptr;
            let mut xo = x_out;
            let mut ip = self.hc_inj_buf.ptr;
            let mut scp = self.hc_w2_scratch.ptr;
            let mut num_rows = m as i32;
            let mut di = d as i32;
            let mut li = l as i32;
            let mut si = s as i32;
            let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
            let mut eps = cfg.rms_norm_eps;
            let mut mt_i = 1i32;
            let mut w2_args = [
                &mut f_frag as *mut _ as *mut c_void,
                &mut f_sc as *mut _ as *mut c_void,
                &mut u_frag as *mut _ as *mut c_void,
                &mut u_sc as *mut _ as *mut c_void,
                &mut nf as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut xo as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut num_rows as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut li as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut hi as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut mt_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "hc_w2_down_mid_q8_m8_f32",
                (48, 1, 1),
                (256, 1, 1),
                (2 * 656 * 2) as u32,
                stream,
                &mut w2_args,
            )?;
            let up_smem = ((2 * (l / 16) * 32) + (8 * 17 * 4)) as u32;
            return self.rt.launch_kernel(
                "hc_w2_up_q8_m8_f32",
                (160, 1, 1),
                (256, 1, 1),
                up_smem,
                stream,
                &mut w2_args,
            );
        }
        if let Some(ref frag) = hc.fn_q8_frag
            && let Some(ref u_frag_buf) = hc.up_q8_frag
            && hc.is_packed_up
            && !hc.is_q4
            && d.is_multiple_of(256)
            && d <= 4096
            && s == 4
            && l.is_multiple_of(64)
            && l <= 512
            && m <= l + 16
            && std::env::var_os("BAREKRNL_NO_HC_FRAG_SPLIT").is_none()
        {
            let bw_cfg = if std::env::var_os("BAREKRNL_NO_HC_BW").is_none() {
                match (d, l) {
                    (2560, 320) => Some(("hc_down_bw_m8_f32", 112u32, 656usize, 2usize, "hc_mid_bw_m8_f32", "hc_up_bw_m8_f32", 80u32, 256u32, 20usize, false)),
                    (2048, 256) => Some(("hc_down_bw_d2048_m8_f32", 80u32, 528usize, 1usize, "hc_mid_bw_d2048_m8_f32", "hc_up_bw_d2048_m8_f32", 128u32, 128u32, 16usize, true)),
                    _ => None,
                }
            } else {
                None
            };
            let k_ngr = m.div_ceil(16).div_ceil(3);
            let k_pad_rows = k_ngr * 48;
            let k_ld = d / 4 + 16;
            let l_tiles = l / 16;
            let part_bytes = ((16 * 8 * k_pad_rows * 4 + 255) & !255) as u64;
            let thi_bytes = ((8 * l * 2 + 255) & !255) as u64;
            let sc_base = self.hc_w2_scratch.ptr;
            let mut f_frag = frag.ptr;
            let mut f_sc = hc.fn_q8.scales_f16.ptr;
            let mut hp = self.h_buf.ptr;
            let mut sc_part = sc_base;
            let mut sc_pss = sc_base + part_bytes;
            let mut num_rows = m as i32;
            let mut mt_i = 1i32;
            let mut di = d as i32;
            let mut li = l as i32;
            if let Some((dn_k, dn_grid, bw_k_ld, dn_hi_mult, ..)) = bw_cfg {
                let mut dn_args = [
                    &mut f_frag as *mut _ as *mut c_void,
                    &mut f_sc as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
                    &mut sc_part as *mut _ as *mut c_void,
                    &mut sc_pss as *mut _ as *mut c_void,
                    &mut num_rows as *mut _ as *mut c_void,
                    &mut mt_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    dn_k,
                    (dn_grid, 1, 1),
                    (128, 1, 1),
                    (dn_hi_mult * bw_k_ld * 2) as u32,
                    stream,
                    &mut dn_args,
                )?;
            } else {
                let mut dn_args = [
                    &mut f_frag as *mut _ as *mut c_void,
                    &mut f_sc as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
                    &mut sc_part as *mut _ as *mut c_void,
                    &mut sc_pss as *mut _ as *mut c_void,
                    &mut num_rows as *mut _ as *mut c_void,
                    &mut mt_i as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut li as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "hc_down_frag_wmma_gen_m8_f32",
                    ((k_ngr * 16) as u32, 1, 1),
                    (128, 1, 1),
                    (2 * k_ld * 2) as u32,
                    stream,
                    &mut dn_args,
                )?;
            }

            let mut ip = self.hc_inj_buf.ptr;
            let mut hi: i32 = if hc.has_inject { 1 } else { 0 };
            let mut eps = cfg.rms_norm_eps;
            let mut u_frag = u_frag_buf.ptr;
            let mut u_sc = hc.up_q8.scales_f16.ptr;
            let mut nf = hc.norm_f16.ptr;
            let mut xo = x_out;
            let mut sc_inv = sc_pss + 1536;
            let mut sc_thi = sc_inv + 256;
            let mut sc_tlo = sc_thi + thi_bytes;
            if let Some((_, _, _, _, mid_k, up_k, up_grid, up_bx, bw_l_steps, hi_only_bw)) = bw_cfg {
                if hi_only_bw {
                    sc_tlo = 0;
                }
                let mut mid_args = [
                    &mut sc_part as *mut _ as *mut c_void,
                    &mut sc_pss as *mut _ as *mut c_void,
                    &mut sc_inv as *mut _ as *mut c_void,
                    &mut sc_thi as *mut _ as *mut c_void,
                    &mut sc_tlo as *mut _ as *mut c_void,
                    &mut ip as *mut _ as *mut c_void,
                    &mut num_rows as *mut _ as *mut c_void,
                    &mut hi as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                    &mut mt_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    mid_k,
                    (40, 1, 1),
                    (64, 1, 1),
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
                    &mut mt_i as *mut _ as *mut c_void,
                ];
                let up_lds = if hi_only_bw {
                    bw_l_steps * 32 + 4 * 17 * 4
                } else {
                    2 * bw_l_steps * 32 + 4 * 33 * 4
                };
                return self.rt.launch_kernel(
                    up_k,
                    (up_grid, 1, 1),
                    (up_bx, 1, 1),
                    up_lds as u32,
                    stream,
                    &mut up_args,
                );
            }
            let mut mid_args = [
                &mut sc_part as *mut _ as *mut c_void,
                &mut sc_pss as *mut _ as *mut c_void,
                &mut sc_inv as *mut _ as *mut c_void,
                &mut sc_thi as *mut _ as *mut c_void,
                &mut sc_tlo as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut num_rows as *mut _ as *mut c_void,
                &mut hi as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut mt_i as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut li as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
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
                &mut mt_i as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut li as *mut _ as *mut c_void,
            ];
            return self.rt.launch_kernel(
                "hc_up_frag_wmma_gen_m8_f32",
                ((d / 16) as u32, 1, 1),
                (256, 1, 1),
                (2 * l_tiles * 32 + 8 * 17 * 4) as u32,
                stream,
                &mut up_args,
            );
        }
        let mut fn_u8 = hc.fn_q8.data_i8.ptr;
        let mut fn_sc = hc.fn_q8.scales_f16.ptr;
        let use_hc_wmma = !hc.is_q4
            && s <= 4
            && d.is_multiple_of(32)
            && l.is_multiple_of(32)
            && hc.is_packed_up
            && std::env::var_os("BAREKRNL_HC_WMMA").is_some();
        let mut hp = self.h_buf.ptr;
        let mut dp = self.hc_down_buf.ptr;
        let mut ssp = self.hc_ss_buf.ptr;
        let mut mi = m as i32;
        let mut di = d as i32;
        let mut si = s as i32;
        let mut mt_i = 1i32;
        if use_hc_wmma {
            let mut d_args = [
                &mut fn_u8 as *mut _ as *mut c_void,
                &mut fn_sc as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut ssp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut mt_i as *mut _ as *mut c_void,
            ];
            let d_gx = (m as u32).div_ceil(16) * (s as u32) + (s as u32);
            self.rt.launch_kernel(
                "hc_down_inject_q8_wmma_m8_f32",
                (d_gx, 1, 1),
                (32, 1, 1),
                0,
                stream,
                &mut d_args,
            )?;
        } else {
            let mut d_args = [
                &mut fn_u8 as *mut _ as *mut c_void,
                &mut fn_sc as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut ssp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
            ];
            let d_gx = ((m * s + s) as u32).div_ceil(8);
            self.rt.launch_kernel(
                if hc.is_q4 { "hc_down_inject_q4_part_f32" } else { "hc_down_inject_q8_part_f32" },
                (d_gx, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut d_args,
            )?;
        }

        let mut u_i8 = hc.up_q8.data_i8.ptr;
        let mut u_sc = hc.up_q8.scales_f16.ptr;
        let mut nf = hc.norm_f16.ptr;
        let mut xo = x_out;
        let mut ip = self.hc_inj_buf.ptr;
        let mut li = l as i32;
        let mut has_inj: i32 = if hc.has_inject { 1 } else { 0 };
        let mut eps = cfg.rms_norm_eps;
        if use_hc_wmma {
            let mut u_args = [
                &mut u_i8 as *mut _ as *mut c_void,
                &mut u_sc as *mut _ as *mut c_void,
                &mut nf as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut ssp as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut xo as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut li as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut has_inj as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut mt_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "hc_up_mix_q8_packed_wmma_m8_f32",
                ((d as u32) / 16, 1, 1),
                ((s as u32) * 32, 1, 1),
                0,
                stream,
                &mut u_args,
            )
        } else {
            let mut u_args = [
                &mut u_i8 as *mut _ as *mut c_void,
                &mut u_sc as *mut _ as *mut c_void,
                &mut nf as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut ssp as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut xo as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut li as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut has_inj as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            if hc.is_q4 {
                self.rt.launch_kernel("hc_up_mix_q4_packed_f32", ((d as u32) / 32, 1, 1), ((s as u32) * 64, 1, 1), 0, stream, &mut u_args)
            } else if hc.is_packed_up {
                self.rt.launch_kernel("hc_up_mix_q8_packed_f32", ((d as u32) / 32, 1, 1), ((s as u32) * 64, 1, 1), 0, stream, &mut u_args)
            } else {
                self.rt.launch_kernel("hc_up_mix_q8_f32", ((d as u32).div_ceil(8), 1, 1), (256, 1, 1), 0, stream, &mut u_args)
            }
        }
    }

    fn run_hc_write_on(&self, y_dev: u64, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let mut hp = self.h_buf.ptr;
        let mut yp = y_dev;
        let mut ip = self.hc_inj_buf.ptr;
        let mut di = cfg.hidden_size as i32;
        let mut si = cfg.hc_count as i32;
        let mut args = [
            &mut hp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("hc_write_f32", ((cfg.hidden_size as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut args)
    }

    fn run_packed_experts_on(
        &self,
        exp: &GpuPackedExperts,
        xh_ptr: u64,
        out_partials_ptr: u64,
        stream: HipStream,
    ) -> Result<(), String> {
        let top_k = self.model.cfg.num_experts_per_tok as u32;
        let out_tiles = (exp.out_dim as u32) / 16;
        let gx = out_tiles.div_ceil(8);
        let gy = exp.split_k as u32;
        let gz = top_k;

        let mut tp = exp.trellis.ptr;
        let mut ep = self.expert_ids.ptr;
        let mut xp = xh_ptr;
        let mut pp = out_partials_ptr;
        let mut id = exp.in_dim as i32;
        let mut od = exp.out_dim as i32;
        let mut tr_stride_u32 = exp.trellis_stride_bytes / 4;

        if exp.cb_id == 0 && (exp.k2 == 8 || exp.k2 == 12) {
            let kname = match (exp.k2, exp.is_front) {
                (8, true) => "moe_exl3_f_gemv_k4_mul1",
                (12, true) => "moe_exl3_f_gemv_k6_mul1",
                (8, false) => "moe_exl3_gemv_k4_mul1",
                _ => "moe_exl3_gemv_k6_mul1",
            };
            let mut args = [
                &mut tp as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut tr_stride_u32 as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(kname, (gx, gy, gz), (256, 1, 1), 0, stream, &mut args)
        } else {
            let mut k2a = exp.k2 as i32;
            let mut cba = exp.cb_id;
            let mut args = [
                &mut tp as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut pp as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut k2a as *mut _ as *mut c_void,
                &mut cba as *mut _ as *mut c_void,
                &mut tr_stride_u32 as *mut _ as *mut c_void,
            ];
            let kname = if exp.is_front { "moe_exl3_f_gemv_generic" } else { "moe_exl3_gemv_generic" };
            self.rt.launch_kernel(kname, (gx, gy, gz), (256, 1, 1), 0, stream, &mut args)
        }
    }

    fn run_packed_gate_up_on(
        &self,
        eg: &GpuPackedExperts,
        eu: &GpuPackedExperts,
        stream: HipStream,
    ) -> Result<(), String> {
        let top_k = self.model.cfg.num_experts_per_tok;
        if eg.cb_id == 0
            && eg.k2 == 8
            && eu.cb_id == 0
            && eu.k2 == 8
            && eg.split_k == eu.split_k
            && eg.trellis_stride_bytes == eu.trellis_stride_bytes
            && eg.is_front == eu.is_front
        {
            let mut gtp = eg.trellis.ptr;
            let mut utp = eu.trellis.ptr;
            let mut ep = self.expert_ids.ptr;
            let mut xgp = self.moe_xh_f16.ptr;
            let mut xup = self.moe_up_xh_f16.ptr;
            let mut gp = self.moe_gate_part.ptr;
            let mut up = self.moe_up_part.ptr;
            let mut id = eg.in_dim as i32;
            let mut od = eg.out_dim as i32;
            let mut tki = top_k as i32;
            let mut tr_stride_u32 = eg.trellis_stride_bytes / 4;
            let mut args = [
                &mut gtp as *mut _ as *mut c_void,
                &mut utp as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
                &mut xgp as *mut _ as *mut c_void,
                &mut xup as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut tki as *mut _ as *mut c_void,
                &mut tr_stride_u32 as *mut _ as *mut c_void,
            ];
            let gx = ((eg.out_dim as u32) / 16).div_ceil(8);
            let kname = if eg.is_front { "moe_exl3_f_gate_up_k4_mul1" } else { "moe_exl3_gate_up_k4_mul1" };
            self.rt.launch_kernel(
                kname,
                (gx, eg.split_k as u32, (top_k * 2) as u32),
                (256, 1, 1),
                0,
                stream,
                &mut args,
            )
        } else {
            self.run_packed_experts_on(eg, self.moe_xh_f16.ptr, self.moe_gate_part.ptr, stream)?;
            self.run_packed_experts_on(eu, self.moe_up_xh_f16.ptr, self.moe_up_part.ptr, stream)
        }
    }

    fn run_moe_compute_on(&self, layer_idx: usize, stream: HipStream) -> Result<bool, String> {
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let top_k = cfg.num_experts_per_tok;
        let inter = cfg.moe_intermediate_size;
        let shared_inter = cfg.shared_expert_intermediate_size;
        let layer = &self.model.layers[layer_idx];
        let moe = &layer.moe;

        self.run_hc_read_body_on(&layer.moe_hc, self.x_buf.ptr, stream)?;

        let use_sg_moe = std::env::var_os("BAREKRNL_DISABLE_SG_MOE").is_none()
            && !moe.experts_gate.is_front
            && !moe.experts_up.is_front
            && !moe.experts_down.is_front
            && !moe.shared_gate_proj.is_front
            && !moe.shared_up_proj.is_front
            && !moe.shared_down_proj.is_front
            && moe.experts_gate.cb_id == 0
            && moe.experts_up.cb_id == 0
            && moe.experts_down.cb_id == 0
            && moe.shared_gate_proj.cb_id == 0
            && moe.shared_up_proj.cb_id == 0
            && moe.shared_down_proj.cb_id == 0
            && matches!(moe.experts_gate.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
            && matches!(moe.experts_up.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
            && matches!(moe.experts_down.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
            && matches!(moe.shared_gate_proj.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
            && matches!(moe.shared_up_proj.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
            && matches!(moe.shared_down_proj.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
            && inter == shared_inter
            && d.is_multiple_of(128)
            && inter.is_multiple_of(128)
            && top_k <= 11;

        let mut xp_r = self.x_buf.ptr;
        let mut rlp = self.router_logits.ptr;
        let mut router_rows = (cfg.num_experts + 1) as i32;
        let mut di_i = d as i32;
        let mut rsk: i32 = if std::env::var_os("BAREKRNL_ROUTER_Q8").is_none() {
            let mut wf16 = moe.router_f16.ptr;
            let mut rq_args = [
                &mut wf16 as *mut _ as *mut c_void,
                &mut xp_r as *mut _ as *mut c_void,
                &mut rlp as *mut _ as *mut c_void,
                &mut router_rows as *mut _ as *mut c_void,
                &mut di_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_f16_part_f32",
                (((cfg.num_experts + 1) as u32).div_ceil(16), 4, 1),
                (256, 1, 1),
                0,
                stream,
                &mut rq_args,
            )?;
            4
        } else {
            let mut rq8_w = moe.router_q8.data_i8.ptr;
            let mut rq8_sc = moe.router_q8.scales_f16.ptr;
            let mut rq_args = [
                &mut rq8_w as *mut _ as *mut c_void,
                &mut rq8_sc as *mut _ as *mut c_void,
                &mut xp_r as *mut _ as *mut c_void,
                &mut rlp as *mut _ as *mut c_void,
                &mut router_rows as *mut _ as *mut c_void,
                &mut di_i as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "gemv_q8_64_part_f32",
                (((cfg.num_experts + 1) as u32).div_ceil(8), 2, 1),
                (256, 1, 1),
                0,
                stream,
                &mut rq_args,
            )?;
            2
        };

        let mut nex = cfg.num_experts as i32;
        let mut sgl = 0u64;
        let mut eid = self.expert_ids.ptr;
        let mut ewt = self.expert_weights.ptr;
        let mut swt = self.shared_weight.ptr;
        let mut tk = top_k as i32;
        if self.adaptive.enabled && use_sg_moe {
            let mut ak_p = self.active_k_buf.ptr;
            let mut k_min = self.adaptive.k_min.min(top_k) as i32;
            let mut tau = self.adaptive.tau;
            let mut rt_args = [
                &mut rlp as *mut _ as *mut c_void,
                &mut sgl as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut ewt as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut ak_p as *mut _ as *mut c_void,
                &mut nex as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut k_min as *mut _ as *mut c_void,
                &mut rsk as *mut _ as *mut c_void,
                &mut tau as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("moe_route_topk_adaptive_f32", (1, 1, 1), (256, 1, 1), 0, stream, &mut rt_args)?;
        } else {
            let mut rt_args = [
                &mut rlp as *mut _ as *mut c_void,
                &mut sgl as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut ewt as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut nex as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut rsk as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("moe_route_topk_v2_f32", (1, 1, 1), (256, 1, 1), 0, stream, &mut rt_args)?;
        }

        // During Stage 2 background loading (cold startup before HipGraph capture), wait ONLY on the active
        // experts for this layer and prioritize predicted experts 4 layers ahead via CCD0 hint routers.
        if !self.model.is_all_experts_ready() {
            self.rt.sync_stream_fast()?;
            let mut eids_host = vec![0i32; top_k];
            let raw_eids = unsafe {
                std::slice::from_raw_parts_mut(eids_host.as_mut_ptr() as *mut u8, top_k * 4)
            };
            self.expert_ids.download(raw_eids)?;
            let mut x_host = vec![0f32; d];
            let raw_x = unsafe {
                std::slice::from_raw_parts_mut(x_host.as_mut_ptr() as *mut u8, d * 4)
            };
            self.x_buf.download(raw_x)?;
            self.model.prioritize_experts_ahead(layer_idx, &x_host);
            self.model.wait_experts_ready(layer_idx, &eids_host)?;
            self.model.record_expert_hits(layer_idx, &eids_host);
        }

        if moe.experts_gate.ggml != 0 {
            self.run_moe_gguf_on(layer_idx, stream)?;
            return Ok(false);
        }

        let mut xp = self.x_buf.ptr;
        let mut g_suhp = moe.experts_gate.suh.ptr;
        let mut u_suhp = moe.experts_up.suh.ptr;
        let mut mxh = self.moe_xh_f16.ptr;
        let mut muxh = self.moe_up_xh_f16.ptr;
        let mut g_suh_stride_u16 = moe.experts_gate.suh_stride_bytes / 2;
        let mut u_suh_stride_u16 = moe.experts_up.suh_stride_bytes / 2;
        let mut mhi_args = [
            &mut xp as *mut _ as *mut c_void,
            &mut eid as *mut _ as *mut c_void,
            &mut g_suhp as *mut _ as *mut c_void,
            &mut u_suhp as *mut _ as *mut c_void,
            &mut mxh as *mut _ as *mut c_void,
            &mut muxh as *mut _ as *mut c_void,
            &mut di_i as *mut _ as *mut c_void,
            &mut g_suh_stride_u16 as *mut _ as *mut c_void,
            &mut u_suh_stride_u16 as *mut _ as *mut c_void,
        ];

        if use_sg_moe {
            let xh0 = self.batch4_xh_f16.ptr;
            let xh1 = self.batch4_xh_f16.ptr + (d * 2) as u64;
            let s0 = moe.shared_gate_proj.suh.as_ref().map_or(0, |b| b.ptr);
            let s1 = moe.shared_up_proj.suh.as_ref().map_or(0, |b| b.ptr);
            self.rt.launch_moe_sg_xh_and_prep_r1(
                self.x_buf.ptr,
                eid,
                self.sg_gu_layers[layer_idx].ptr,
                self.sg_dn_layers[layer_idx].ptr,
                self.sg_bases_layers[layer_idx].ptr,
                self.moe_xh_f16.ptr,
                self.moe_up_xh_f16.ptr,
                s0,
                s1,
                xh0,
                xh1,
                d as i32,
                top_k as i32,
                stream,
            )?;

            let mut dp_ptr = self.moe_down_part.ptr;
            let mut dsv = moe.experts_down.svh.ptr;
            let mut sdp = self.shared_down_part.ptr;
            let mut sh_svh = moe.shared_down_proj.svh.as_ref().map_or(0, |b| b.ptr);
            let mut hp = self.h_buf.ptr;
            let mut hcinj = self.hc_inj_buf.ptr;
            let mut sc = cfg.hc_count as i32;
            let mut sk_down = 1i32;
            let mut sh_down_sk = 1i32;
            let mut dsv_stride_u16 = moe.experts_down.svh_stride_bytes / 2;
            let moe_sg_grid: u32 = std::env::var("BAREKRNL_MOE_SG_GRID")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| (self.rt.isa.cu_count * 2).max(1))
                .max(1);
            if self.adaptive.enabled {
                self.rt.launch_moe_sg_decode_r3_dyn(
                    self.sg_gu_layers[layer_idx].ptr,
                    self.sg_dn_layers[layer_idx].ptr,
                    self.sg_ctl.ptr,
                    self.active_k_buf.ptr,
                    top_k as i32,
                    1,
                    moe_sg_grid,
                    stream,
                )?;
                let mut ak_p = self.active_k_buf.ptr;
                let mut mdc_args = [
                    &mut dp_ptr as *mut _ as *mut c_void,
                    &mut eid as *mut _ as *mut c_void,
                    &mut ewt as *mut _ as *mut c_void,
                    &mut dsv as *mut _ as *mut c_void,
                    &mut sdp as *mut _ as *mut c_void,
                    &mut sh_svh as *mut _ as *mut c_void,
                    &mut swt as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
                    &mut hcinj as *mut _ as *mut c_void,
                    &mut ak_p as *mut _ as *mut c_void,
                    &mut di_i as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut sk_down as *mut _ as *mut c_void,
                    &mut sh_down_sk as *mut _ as *mut c_void,
                    &mut dsv_stride_u16 as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "moe_down_combine_hc_write_dyn_f32",
                    ((d as u32) / 128, 1, 1),
                    (((top_k + 1) * 32) as u32, 1, 1),
                    0,
                    stream,
                    &mut mdc_args,
                )?;
            } else {
                self.rt.launch_moe_sg_decode_r3(
                    self.sg_gu_layers[layer_idx].ptr,
                    self.sg_dn_layers[layer_idx].ptr,
                    self.sg_ctl.ptr,
                    top_k as i32,
                    1,
                    moe_sg_grid,
                    stream,
                )?;
                let mut mdc_args = [
                    &mut dp_ptr as *mut _ as *mut c_void,
                    &mut eid as *mut _ as *mut c_void,
                    &mut ewt as *mut _ as *mut c_void,
                    &mut dsv as *mut _ as *mut c_void,
                    &mut sdp as *mut _ as *mut c_void,
                    &mut sh_svh as *mut _ as *mut c_void,
                    &mut swt as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
                    &mut hcinj as *mut _ as *mut c_void,
                    &mut di_i as *mut _ as *mut c_void,
                    &mut sc as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut sk_down as *mut _ as *mut c_void,
                    &mut sh_down_sk as *mut _ as *mut c_void,
                    &mut dsv_stride_u16 as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "moe_down_combine_hc_write_f32",
                    ((d as u32) / 128, 1, 1),
                    (((top_k + 1) * 32) as u32, 1, 1),
                    0,
                    stream,
                    &mut mdc_args,
                )?;
            }
            return Ok(true);
        }

        self.rt.launch_kernel("moe_hadamard128_in_f16", ((d as u32 / 128).div_ceil(8), top_k as u32, 2), (256, 1, 1), 0, stream, &mut mhi_args)?;

        self.run_packed_gate_up_on(&moe.experts_gate, &moe.experts_up, stream)?;

        let has_shared_lora = self.has_layer_target(layer_idx, LoraTarget::SharedGate)
            || self.has_layer_target(layer_idx, LoraTarget::SharedUp)
            || self.has_layer_target(layer_idx, LoraTarget::SharedDown);
        let fast_shared = !has_shared_lora
            && moe.shared_gate_proj.is_front
            && moe.shared_up_proj.is_front
            && moe.shared_gate_proj.cb_id == 0
            && moe.shared_up_proj.cb_id == 0
            && moe.shared_gate_proj.k2 == 12
            && moe.shared_up_proj.k2 == 12
            && moe.shared_gate_proj.split_k == moe.shared_up_proj.split_k
            && top_k <= 11;

        if fast_shared {
            let xh0 = self.batch4_xh_f16.ptr;
            let xh1 = self.batch4_xh_f16.ptr + (d * 2) as u64;
            let s0 = moe.shared_gate_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0);
            let s1 = moe.shared_up_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0);
            self.run_hadamard_in_batch_on(self.x_buf.ptr, &[(s0, xh0), (s1, xh1)], d, stream)?;

            let mut tra = moe.shared_gate_proj.trellis.ptr;
            let mut trb = moe.shared_up_proj.trellis.ptr;
            let mut xha = xh0;
            let mut xhb = xh1;
            let mut pa = self.shared_gate_part.ptr;
            let mut pb = self.shared_up_part.ptr;
            let mut sid = d as i32;
            let mut sod = shared_inter as i32;
            let mut pair_args = [
                &mut tra as *mut _ as *mut c_void,
                &mut xha as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut trb as *mut _ as *mut c_void,
                &mut xhb as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut sid as *mut _ as *mut c_void,
                &mut sod as *mut _ as *mut c_void,
            ];
            let pair_gx = ((shared_inter as u32) / 16).div_ceil(8);
            self.rt.launch_kernel(
                "exl3_gemv_pair_f_k6_mul1",
                (pair_gx, moe.shared_gate_proj.split_k as u32, 2),
                (256, 1, 1),
                0,
                stream,
                &mut pair_args,
            )?;

            let mut gp = self.moe_gate_part.ptr;
            let mut up = self.moe_up_part.ptr;
            let mut gsv = moe.experts_gate.svh.ptr;
            let mut usv = moe.experts_up.svh.ptr;
            let mut dsuh = moe.experts_down.suh.ptr;
            let mut midxh = self.moe_mid_xh_f16.ptr;
            let mut inter_i = inter as i32;
            let mut sk_gate = moe.experts_gate.split_k as i32;
            let mut svh_stride_u16 = moe.experts_gate.svh_stride_bytes / 2;
            let mut dsuh_stride_u16 = moe.experts_down.suh_stride_bytes / 2;
            let mut msw_args = [
                &mut gp as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut gsv as *mut _ as *mut c_void,
                &mut usv as *mut _ as *mut c_void,
                &mut dsuh as *mut _ as *mut c_void,
                &mut midxh as *mut _ as *mut c_void,
                &mut inter_i as *mut _ as *mut c_void,
                &mut sk_gate as *mut _ as *mut c_void,
                &mut svh_stride_u16 as *mut _ as *mut c_void,
                &mut dsuh_stride_u16 as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("moe_swiglu_wht_f16", ((inter as u32 / 128).div_ceil(8), top_k as u32, 1), (256, 1, 1), 0, stream, &mut msw_args)?;

            let mut sg_svh = moe.shared_gate_proj.svh.as_ref().map(|b| b.ptr).unwrap_or(0);
            let mut su_svh = moe.shared_up_proj.svh.as_ref().map(|b| b.ptr).unwrap_or(0);
            let mut sd_suh = moe.shared_down_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0);
            let mut smid = self.shared_mid_xh_f16.ptr;
            let mut sh_sk = moe.shared_gate_proj.split_k as i32;
            let mut ssw_args = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut sg_svh as *mut _ as *mut c_void,
                &mut su_svh as *mut _ as *mut c_void,
                &mut sd_suh as *mut _ as *mut c_void,
                &mut smid as *mut _ as *mut c_void,
                &mut sod as *mut _ as *mut c_void,
                &mut sh_sk as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("moe_shared_swiglu_wht_f16", ((shared_inter as u32) / 128, 1, 1), (32, 1, 1), 0, stream, &mut ssw_args)?;

            self.run_packed_experts_on(&moe.experts_down, self.moe_mid_xh_f16.ptr, self.moe_down_part.ptr, stream)?;
            self.exl3_gemv_and_out_on(&moe.shared_down_proj, self.shared_mid_xh_f16.ptr, self.shared_down_part.ptr, self.shared_down_out.ptr, false, stream)?;

            let mut dp_ptr = self.moe_down_part.ptr;
            let mut dsv = moe.experts_down.svh.ptr;
            let mut sdp = self.shared_down_part.ptr;
            let mut sh_svh = moe.shared_down_proj.svh.as_ref().map(|b| b.ptr).unwrap_or(0);
            let mut mo = self.moe_out.ptr;
            let mut sk_down = moe.experts_down.split_k as i32;
            let mut sh_down_sk = moe.shared_down_proj.split_k as i32;
            let mut dsv_stride_u16 = moe.experts_down.svh_stride_bytes / 2;
            let mut mdc_args = [
                &mut dp_ptr as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut ewt as *mut _ as *mut c_void,
                &mut dsv as *mut _ as *mut c_void,
                &mut sdp as *mut _ as *mut c_void,
                &mut sh_svh as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut mo as *mut _ as *mut c_void,
                &mut di_i as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut sk_down as *mut _ as *mut c_void,
                &mut sh_down_sk as *mut _ as *mut c_void,
                &mut dsv_stride_u16 as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "moe_down_wht_combine_v2_f32",
                ((d as u32) / 128, 1, 1),
                (((top_k + 1) * 32) as u32, 1, 1),
                0,
                stream,
                &mut mdc_args,
            )?;
            Ok(false)
        } else {
            self.exl3_linear_on(&moe.shared_gate_proj, self.x_buf.ptr, self.shared_gate_out.ptr, stream)?;
            self.apply_lora_on(Some(layer_idx), LoraTarget::SharedGate, 0, self.x_buf.ptr, self.shared_gate_out.ptr, 0, 1, stream)?;
            self.exl3_linear_on(&moe.shared_up_proj, self.x_buf.ptr, self.shared_up_out.ptr, stream)?;
            self.apply_lora_on(Some(layer_idx), LoraTarget::SharedUp, 0, self.x_buf.ptr, self.shared_up_out.ptr, 0, 1, stream)?;
            self.rt.launch_swiglu_f32(
                self.shared_gate_out.ptr,
                self.shared_up_out.ptr,
                self.shared_gate_out.ptr,
                shared_inter as i32,
                stream,
            )?;
            self.exl3_linear_on(&moe.shared_down_proj, self.shared_gate_out.ptr, self.shared_down_out.ptr, stream)?;
            self.apply_lora_on(Some(layer_idx), LoraTarget::SharedDown, 0, self.shared_gate_out.ptr, self.shared_down_out.ptr, 0, 1, stream)?;

            let mut gp = self.moe_gate_part.ptr;
            let mut up = self.moe_up_part.ptr;
            let mut gsv = moe.experts_gate.svh.ptr;
            let mut usv = moe.experts_up.svh.ptr;
            let mut dsuh = moe.experts_down.suh.ptr;
            let mut midxh = self.moe_mid_xh_f16.ptr;
            let mut inter_i = inter as i32;
            let mut sk_gate = moe.experts_gate.split_k as i32;
            let mut svh_stride_u16 = moe.experts_gate.svh_stride_bytes / 2;
            let mut dsuh_stride_u16 = moe.experts_down.suh_stride_bytes / 2;
            let mut msw_args = [
                &mut gp as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut gsv as *mut _ as *mut c_void,
                &mut usv as *mut _ as *mut c_void,
                &mut dsuh as *mut _ as *mut c_void,
                &mut midxh as *mut _ as *mut c_void,
                &mut inter_i as *mut _ as *mut c_void,
                &mut sk_gate as *mut _ as *mut c_void,
                &mut svh_stride_u16 as *mut _ as *mut c_void,
                &mut dsuh_stride_u16 as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("moe_swiglu_wht_f16", ((inter as u32 / 128).div_ceil(8), top_k as u32, 1), (256, 1, 1), 0, stream, &mut msw_args)?;

            self.run_packed_experts_on(&moe.experts_down, self.moe_mid_xh_f16.ptr, self.moe_down_part.ptr, stream)?;

            let mut dp_ptr = self.moe_down_part.ptr;
            let mut dsv = moe.experts_down.svh.ptr;
            let mut sdo = self.shared_down_out.ptr;
            let mut mo = self.moe_out.ptr;
            let mut sk_down = moe.experts_down.split_k as i32;
            let mut dsv_stride_u16 = moe.experts_down.svh_stride_bytes / 2;
            let mut mdc_args = [
                &mut dp_ptr as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut ewt as *mut _ as *mut c_void,
                &mut dsv as *mut _ as *mut c_void,
                &mut sdo as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut mo as *mut _ as *mut c_void,
                &mut di_i as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut sk_down as *mut _ as *mut c_void,
                &mut dsv_stride_u16 as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("moe_down_wht_combine_f32", ((d as u32) / 128, 1, 1), (32, 1, 1), 0, stream, &mut mdc_args)?;
            Ok(false)
        }
    }

    fn run_embed_on(&self, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let mut meta_ptr = self.step_meta_uma.dev_ptr();
        let mut ep = self.model.embed_tokens_bf16.ptr;
        let mut hp = self.h_buf.ptr;
        let mut di = d as i32;
        let mut si = s as i32;
        let mut e_args = [
            &mut ep as *mut _ as *mut c_void,
            &mut meta_ptr as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("embed_tile_bf16_to_f32", ((d as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut e_args)
    }

    fn run_ple_if_target_on(&self, l: usize, stream: HipStream) -> Result<bool, String> {
        let Some(pw) = &self.model.ple_weights else {
            return Ok(false);
        };
        if pw.target_layer != l {
            return Ok(false);
        }
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let ple_e_dev = self.ple_e_uma.dev_ptr();
        self.f16_linear_on(pw.key_proj_f16.ptr, ple_e_dev, self.ple_k_buf.ptr, w_dim, d, stream)?;
        self.f16_linear_on(pw.value_proj_f16.ptr, ple_e_dev, self.ple_v_buf.ptr, d, d, stream)?;

        let mut pk = self.ple_k_buf.ptr;
        let mut pv = self.ple_v_buf.ptr;
        let mut hptr = self.h_buf.ptr;
        let mut nkp = pw.norm_key_f16.ptr;
        let mut nqp = pw.norm_query_f16.ptr;
        let mut ncp = pw.norm_conv_f16.ptr;
        let mut up = self.ple_u_buf.ptr;
        let mut np = self.ple_n_buf.ptr;
        let mut di = d as i32;
        let mut eps = cfg.rms_norm_eps;
        let mut psu_args = [
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut hptr as *mut _ as *mut c_void,
            &mut nkp as *mut _ as *mut c_void,
            &mut nqp as *mut _ as *mut c_void,
            &mut ncp as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("ple_score_u_f32", (s as u32, 1, 1), (256, 1, 1), 0, stream, &mut psu_args)?;

        let mut ph = self.ple_hist.ptr;
        let mut cw = pw.conv1d_f16.ptr;
        let mut wi = w_dim as i32;
        let mut meta_ptr = self.step_meta_uma.dev_ptr();
        let mut pca_args = [
            &mut hptr as *mut _ as *mut c_void,
            &mut up as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut cw as *mut _ as *mut c_void,
            &mut wi as *mut _ as *mut c_void,
            &mut meta_ptr as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("ple_conv_add_f32", ((w_dim as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut pca_args)?;
        Ok(true)
    }

    fn run_gdn_proj_on(&self, l: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let v_heads = cfg.linear_num_value_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let Qwen4AttnWeights::Gdn { in_proj_ab_f16, in_proj_qkv, in_proj_z, .. } = &self.model.layers[l].attn else {
            return Err("not gdn layer".into());
        };
        if let Some(rg) = &self.layer_ring_in[l] {
            self.rt.launch_exl3_ring_flow(rg.jobs_dev.ptr, rg.items_dev.ptr, rg.n_items, rg.xs_words, rg.grid_x, stream)?;
        } else if let (Some(rqkv), Some(rz)) = (&self.layer_ring_qkv[l], &self.layer_ring_z[l]) {
            self.rt.launch_exl3_ring_flow(rqkv.jobs_dev.ptr, rqkv.items_dev.ptr, rqkv.n_items, rqkv.xs_words, rqkv.grid_x, stream)?;
            self.rt.launch_exl3_ring_flow(rz.jobs_dev.ptr, rz.items_dev.ptr, rz.n_items, rz.xs_words, rz.grid_x, stream)?;
        } else if in_proj_qkv.ggml != 0 {
            self.gguf_linear_on(in_proj_qkv, self.x_buf.ptr, self.qkv_raw_buf.ptr, stream)?;
            self.gguf_linear_on(in_proj_z, self.x_buf.ptr, self.z_buf.ptr, stream)?;
        } else {
            let xh0 = self.batch4_xh_f16.ptr;
            let xh1 = self.batch4_xh_f16.ptr + (d * 2) as u64;
            let suh0 = in_proj_qkv.suh.as_ref().map(|b| b.ptr).unwrap_or(0);
            let suh1 = in_proj_z.suh.as_ref().map(|b| b.ptr).unwrap_or(0);
            self.run_hadamard_in_batch_on(self.x_buf.ptr, &[(suh0, xh0), (suh1, xh1)], d, stream)?;
            self.exl3_gemv_and_out_on(in_proj_qkv, xh0, self.exl3_partial.ptr, self.qkv_raw_buf.ptr, true, stream)?;
            self.exl3_gemv_and_out_on(in_proj_z, xh1, self.exl3_partial.ptr, self.z_buf.ptr, true, stream)?;
        }
        if dk == 128 && dv == 128 {
            let mut wa = in_proj_ab_f16.ptr;
            let mut xa = self.x_buf.ptr;
            let mut pa = self.ab_part_buf.ptr;
            let mut rows = (2 * v_heads) as i32;
            let mut cols = d as i32;
            let mut args = [
                &mut wa as *mut _ as *mut c_void,
                &mut xa as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut rows as *mut _ as *mut c_void,
                &mut cols as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("gemv_f16_part_f32", (((2 * v_heads) as u32).div_ceil(16), 8, 1), (256, 1, 1), 0, stream, &mut args)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnA, 0, self.x_buf.ptr, self.ab_part_buf.ptr, 0, 1, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnB, 0, self.x_buf.ptr, self.ab_part_buf.ptr + (v_heads * 4) as u64, 0, 1, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnQkv, 0, self.x_buf.ptr, self.qkv_raw_buf.ptr, 0, 1, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnZ, 0, self.x_buf.ptr, self.z_buf.ptr, 0, 1, stream)
        } else {
            let a_bytes = (v_heads * d * 2) as u64;
            self.f16_linear_on(in_proj_ab_f16.ptr, self.x_buf.ptr, self.a_log_buf.ptr, v_heads, d, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnA, 0, self.x_buf.ptr, self.a_log_buf.ptr, 0, 1, stream)?;
            self.f16_linear_on(in_proj_ab_f16.ptr + a_bytes, self.x_buf.ptr, self.b_log_buf.ptr, v_heads, d, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnB, 0, self.x_buf.ptr, self.b_log_buf.ptr, 0, 1, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnQkv, 0, self.x_buf.ptr, self.qkv_raw_buf.ptr, 0, 1, stream)?;
            self.apply_lora_on(Some(l), LoraTarget::GdnZ, 0, self.x_buf.ptr, self.z_buf.ptr, 0, 1, stream)
        }
    }

    fn run_gdn_rec_on(&self, l: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let v_heads = cfg.linear_num_value_heads;
        let k_heads = cfg.linear_num_key_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let (Qwen4AttnWeights::Gdn { a_log_bf16, dt_bias_bf16, conv1d_bf16, norm_bf16, in_proj_qkv, .. }, AttnState::Gdn(st)) =
            (&self.model.layers[l].attn, self.attn_state(l))
        else {
            return Err("not gdn layer".into());
        };
        let mut meta_ptr = self.step_meta_uma.dev_ptr();
        let mut rq = self.qkv_raw_buf.ptr;
        let mut cq = self.qkv_conv_buf.ptr;
        let mut ch = st.conv_hist.ptr;
        let mut cw = conv1d_bf16.ptr;
        let mut cdim = in_proj_qkv.out_dim as i32;
        let mut c_args = [
            &mut rq as *mut _ as *mut c_void,
            &mut cq as *mut _ as *mut c_void,
            &mut ch as *mut _ as *mut c_void,
            &mut cw as *mut _ as *mut c_void,
            &mut cdim as *mut _ as *mut c_void,
            &mut meta_ptr as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("gdn_conv_silu_f32", ((in_proj_qkv.out_dim as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, stream, &mut c_args)?;

        let mut zp = self.z_buf.ptr;
        let mut alp = a_log_bf16.ptr;
        let mut dtp = dt_bias_bf16.ptr;
        let mut np = norm_bf16.ptr;
        let mut sp = st.state.ptr;
        let mut op = self.attn_out_buf.ptr;
        let mut khi = k_heads as i32;
        let mut vhi = v_heads as i32;
        let mut eps = cfg.rms_norm_eps;
        if dk == 128 && dv == 128 {
            let mut abp = self.ab_part_buf.ptr;
            let mut ab_sk = 8i32;
            let mut g_args = [
                &mut cq as *mut _ as *mut c_void,
                &mut zp as *mut _ as *mut c_void,
                &mut abp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut np as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut khi as *mut _ as *mut c_void,
                &mut vhi as *mut _ as *mut c_void,
                &mut ab_sk as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            let kname = match self.adaptive.gdn_mode() {
                GdnStateMode::Bf16 => "gdn_step_full_v2_bf16state_f32",
                GdnStateMode::F16 => "gdn_step_full_v2_f16state_f32",
                GdnStateMode::F32 => "gdn_step_full_v2_f32",
            };
            self.rt.launch_kernel(kname, (v_heads as u32, 1, 1), (512, 1, 1), 0, stream, &mut g_args)
        } else {
            let mut ap = self.a_log_buf.ptr;
            let mut bp = self.b_log_buf.ptr;
            let mut dki = dk as i32;
            let mut dvi = dv as i32;
            let mut g_args = [
                &mut cq as *mut _ as *mut c_void,
                &mut zp as *mut _ as *mut c_void,
                &mut ap as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut np as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut khi as *mut _ as *mut c_void,
                &mut vhi as *mut _ as *mut c_void,
                &mut dki as *mut _ as *mut c_void,
                &mut dvi as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel("gdn_step_full_f32", (v_heads as u32, 1, 1), (128, 1, 1), 0, stream, &mut g_args)
        }
    }

    fn run_gdn_dual_queue_on(&self, l: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let v_heads = cfg.linear_num_value_heads;
        let k_heads = cfg.linear_num_key_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let has_gdn_pre_mod = self.has_gdn_pre_mod(l);
        let attn_out_mod = self.has_attn_out_mod(l);
        if !has_gdn_pre_mod
            && let (
                Some(rqkv),
            Some(rz),
            Some(rout),
            Qwen4AttnWeights::Gdn {
                a_log_bf16,
                dt_bias_bf16,
                conv1d_bf16,
                norm_bf16,
                in_proj_ab_f16,
                in_proj_qkv,
                ..
            },
            AttnState::Gdn(st),
        ) = (
            &self.layer_ring_qkv[l],
            &self.layer_ring_z[l],
            &self.layer_ring_out[l],
            &self.model.layers[l].attn,
            self.attn_state(l),
        ) && dk == 128
            && dv == 128
            && (std::env::var_os("BAREKRNL_NO_GDN_FUSED").is_none()
                || std::env::var_os("BAREKRNL_ENABLE_DUAL_GDN").is_some())
        {
            // Queue 1 (primary): in_proj_qkv (+ optional ab_part if unfused) -> signal ev_qkv
            self.rt.launch_exl3_ring_flow(
                rqkv.jobs_dev.ptr,
                rqkv.items_dev.ptr,
                rqkv.n_items,
                rqkv.xs_words,
                rqkv.grid_x,
                stream,
            )?;
            let use_fused = std::env::var_os("BAREKRNL_NO_GDN_FUSED").is_none();
            if !use_fused {
                let mut wa = in_proj_ab_f16.ptr;
                let mut xa = self.x_buf.ptr;
                let mut pa = self.ab_part_buf.ptr;
                let mut rows = (2 * v_heads) as i32;
                let mut cols = d as i32;
                let mut args = [
                    &mut wa as *mut _ as *mut c_void,
                    &mut xa as *mut _ as *mut c_void,
                    &mut pa as *mut _ as *mut c_void,
                    &mut rows as *mut _ as *mut c_void,
                    &mut cols as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "gemv_f16_part_f32",
                    (((2 * v_heads) as u32).div_ceil(16), 8, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut args,
                )?;
            }
            self.rt.record_event(self.ev_qkv, stream)?;

            // Queue 2 (aux_stream): wait ev_qkv -> GDN step (100% overlapped with in_proj_z!)
            let aux = self.rt.aux_stream;
            self.rt.stream_wait_event(aux, self.ev_qkv)?;
            if use_fused {
                let use_rolesplit = self.adaptive.gdn_mode() == GdnStateMode::Bf16
                    && std::env::var_os("BAREKRNL_GDN_NO_ROLESPLIT").is_none();
                let (gdn_fused_k, gdn_fused_bx) = match self.adaptive.gdn_mode() {
                    GdnStateMode::Bf16 if use_rolesplit => ("gdn_verify_rolesplit_bf16_f32", 256u32),
                    GdnStateMode::Bf16 => ("gdn_verify_fused_m_bf16state_f32", 128u32),
                    GdnStateMode::F16 => ("gdn_verify_fused_m_f16state_f32", 128u32),
                    GdnStateMode::F32 => ("gdn_verify_fused_m_f32", 128u32),
                };
                let mut rq = self.qkv_raw_buf.ptr;
                let mut xm = self.x_buf.ptr;
                let mut abw = in_proj_ab_f16.ptr;
                let mut ch = st.conv_hist.ptr;
                let mut cw = conv1d_bf16.ptr;
                let mut zp = 0u64;
                let mut osuh = 0u64;
                let mut al = a_log_bf16.ptr;
                let mut dtb = dt_bias_bf16.ptr;
                let mut nw = norm_bf16.ptr;
                let mut s_act = st.state.ptr;
                let mut s_fork = st.state.ptr;
                let mut pend_buf = 0u64;
                let mut gdn_out = self.attn_out_buf.ptr;
                let mut mptr_arg = self.step_meta_uma.dev_ptr() + 64;
                let mut hidden_i = d as i32;
                let mut khi = k_heads as i32;
                let mut vhi = v_heads as i32;
                let mut pos0_i = 0i32;
                let mut pni = 0i32;
                let mut pn_si = 0i32;
                let mut cbi = 0i32;
                let mut bs_i = 0i32;
                let mut mi = 1i32;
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
                    aux,
                    &mut f_args,
                )?;
                let mut cdim_i = in_proj_qkv.out_dim as i32;
                let mut mptr_pos = self.step_meta_uma.dev_ptr();
                let mut mpos_idx = 1i32;
                let mut cc_args = [
                    &mut ch as *mut _ as *mut c_void,
                    &mut rq as *mut _ as *mut c_void,
                    &mut cdim_i as *mut _ as *mut c_void,
                    &mut mptr_pos as *mut _ as *mut c_void,
                    &mut mpos_idx as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "gdn_conv_commit_meta_f32",
                    ((in_proj_qkv.out_dim as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    aux,
                    &mut cc_args,
                )?;
            } else {
                let mut meta_ptr = self.step_meta_uma.dev_ptr();
                let mut rq = self.qkv_raw_buf.ptr;
                let mut cq = self.qkv_conv_buf.ptr;
                let mut ch = st.conv_hist.ptr;
                let mut cw = conv1d_bf16.ptr;
                let mut cdim = in_proj_qkv.out_dim as i32;
                let mut c_args = [
                    &mut rq as *mut _ as *mut c_void,
                    &mut cq as *mut _ as *mut c_void,
                    &mut ch as *mut _ as *mut c_void,
                    &mut cw as *mut _ as *mut c_void,
                    &mut cdim as *mut _ as *mut c_void,
                    &mut meta_ptr as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "gdn_conv_silu_f32",
                    ((in_proj_qkv.out_dim as u32).div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    aux,
                    &mut c_args,
                )?;
                self.rt.launch_gdn_step_v2_nogate(
                    cq,
                    self.ab_part_buf.ptr,
                    a_log_bf16.ptr,
                    dt_bias_bf16.ptr,
                    norm_bf16.ptr,
                    st.state.ptr,
                    self.attn_out_buf.ptr,
                    k_heads as i32,
                    v_heads as i32,
                    8,
                    cfg.rms_norm_eps,
                    aux,
                )?;
            }
            self.rt.record_event(self.ev_gdn, aux)?;

            // Queue 1 (primary): in_proj_z (425 MB/step across 36 layers) runs in parallel with aux_stream!
            self.rt.launch_exl3_ring_flow(
                rz.jobs_dev.ptr,
                rz.items_dev.ptr,
                rz.n_items,
                rz.xs_words,
                rz.grid_x,
                stream,
            )?;

            // Join aux_stream before out_proj reads attn_out_buf * sigmoid(z_buf) + writes HC
            self.rt.stream_wait_event(stream, self.ev_gdn)?;
            if attn_out_mod {
                let out_rg = self.layer_ring_out_nohc[l].as_ref().unwrap_or(rout);
                self.rt.launch_exl3_ring_flow(
                    out_rg.jobs_dev.ptr,
                    out_rg.items_dev.ptr,
                    out_rg.n_items,
                    out_rg.xs_words,
                    out_rg.grid_x,
                    stream,
                )?;
                return self.apply_steering_on(l, SteeringHook::AttnOut, self.y_buf.ptr, 0, 1, 1, 1, stream);
            }
            return self.rt.launch_exl3_ring_flow(
                rout.jobs_dev.ptr,
                rout.items_dev.ptr,
                rout.n_items,
                rout.xs_words,
                rout.grid_x,
                stream,
            );
        }

        self.run_gdn_proj_on(l, stream)?;
        self.run_gdn_rec_on(l, stream)?;
        let Qwen4AttnWeights::Gdn { out_proj, .. } = &self.model.layers[l].attn else {
            return Err("not gdn layer".into());
        };
        if let Some(rg) = &self.layer_ring_out_nohc_noz[l] {
            self.rt.launch_exl3_ring_flow(rg.jobs_dev.ptr, rg.items_dev.ptr, rg.n_items, rg.xs_words, rg.grid_x, stream)?;
        } else {
            self.exl3_linear_on(out_proj, self.attn_out_buf.ptr, self.y_buf.ptr, stream)?;
        }
        self.apply_lora_on(Some(l), LoraTarget::GdnOut, 0, self.attn_out_buf.ptr, self.y_buf.ptr, 0, 1, stream)?;
        self.apply_steering_on(l, SteeringHook::AttnOut, self.y_buf.ptr, 0, 1, 1, 1, stream)
    }

    fn run_qsa_proj_on(&self, l: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let Qwen4AttnWeights::Qsa { q_proj, k_proj, v_proj, indexer_qk_proj, .. } = &self.model.layers[l].attn else {
            return Err("not qsa layer".into());
        };
        if let Some(rg) = &self.layer_ring_in[l] {
            self.rt.launch_exl3_ring_flow(rg.jobs_dev.ptr, rg.items_dev.ptr, rg.n_items, rg.xs_words, rg.grid_x, stream)?;
        } else if q_proj.ggml != 0 {
            self.gguf_linear_on(q_proj, self.x_buf.ptr, self.q_proj_buf.ptr, stream)?;
            self.gguf_linear_on(k_proj, self.x_buf.ptr, self.k_raw_buf.ptr, stream)?;
            self.gguf_linear_on(v_proj, self.x_buf.ptr, self.v_raw_buf.ptr, stream)?;
            self.gguf_linear_on(indexer_qk_proj, self.x_buf.ptr, self.idx_qk_buf.ptr, stream)?;
        } else {
            let stride = (d * 2) as u64;
            let slots = [
                (q_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0), self.batch4_xh_f16.ptr),
                (k_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0), self.batch4_xh_f16.ptr + stride),
                (v_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0), self.batch4_xh_f16.ptr + stride * 2),
                (indexer_qk_proj.suh.as_ref().map(|b| b.ptr).unwrap_or(0), self.batch4_xh_f16.ptr + stride * 3),
            ];
            self.run_hadamard_in_batch_on(self.x_buf.ptr, &slots, d, stream)?;
            self.exl3_gemv_and_out_on(q_proj, slots[0].1, self.exl3_partial.ptr, self.q_proj_buf.ptr, true, stream)?;
            self.exl3_gemv_and_out_on(k_proj, slots[1].1, self.exl3_partial.ptr, self.k_raw_buf.ptr, true, stream)?;
            self.exl3_gemv_and_out_on(v_proj, slots[2].1, self.exl3_partial.ptr, self.v_raw_buf.ptr, true, stream)?;
            self.exl3_gemv_and_out_on(indexer_qk_proj, slots[3].1, self.exl3_partial.ptr, self.idx_qk_buf.ptr, true, stream)?;
        }
        self.apply_lora_on(Some(l), LoraTarget::QsaQ, 0, self.x_buf.ptr, self.q_proj_buf.ptr, 0, 1, stream)?;
        self.apply_lora_on(Some(l), LoraTarget::QsaK, 0, self.x_buf.ptr, self.k_raw_buf.ptr, 0, 1, stream)?;
        self.apply_lora_on(Some(l), LoraTarget::QsaV, 0, self.x_buf.ptr, self.v_raw_buf.ptr, 0, 1, stream)
    }

    fn run_qsa_prep_on(&self, l: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let (Qwen4AttnWeights::Qsa { q_norm_bf16, k_norm_bf16, indexer_q_norm_bf16, indexer_k_norm_bf16, .. }, AttnState::Qsa(st)) =
            (&self.model.layers[l].attn, self.attn_state(l))
        else {
            return Err("not qsa layer".into());
        };
        let rot_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor).round() as i32;
        let rope_theta = cfg.rope_parameters.rope_theta;
        let cr = cfg.indexer_compress_ratio;
        let n_q = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let idx_h = cfg.indexer_n_heads;
        let prep_gx = (n_q + n_kv + idx_h + 1) as u32;
        let mut meta_ptr = self.step_meta_uma.dev_ptr();

        let mut qp = self.q_proj_buf.ptr;
        let mut kr = self.k_raw_buf.ptr;
        let mut vr = self.v_raw_buf.ptr;
        let mut iqk = self.idx_qk_buf.ptr;
        let mut qn = q_norm_bf16.ptr;
        let mut kn = k_norm_bf16.ptr;
        let mut iqn = indexer_q_norm_bf16.ptr;
        let mut ikn = indexer_k_norm_bf16.ptr;
        let mut qo = self.q_split_buf.ptr;
        let mut go = self.q_gate_buf.ptr;
        let mut iqo = self.idx_q_buf.ptr;
        let mut kc = st.k_cache.ptr;
        let mut vc = st.v_cache.ptr;
        let mut ikrc = st.idx_k_raw.ptr;
        let mut ikpc = st.idx_k_pool.ptr;
        let mut nqi = n_q as i32;
        let mut nkvi = n_kv as i32;
        let mut hdi = cfg.head_dim as i32;
        let mut ihi = idx_h as i32;
        let mut ihdi = cfg.indexer_head_dim as i32;
        let mut rdi = rot_dim;
        let mut rth = rope_theta;
        let mut cri = cr as i32;
        let mut eps = cfg.rms_norm_eps;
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
            &mut meta_ptr as *mut _ as *mut c_void,
            &mut cri as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        let k_name = if self.qsa_kv_f16 {
            "qsa_prep_cache_f16kv_f32"
        } else {
            "qsa_prep_cache_f32"
        };
        self.rt.launch_kernel(k_name, (prep_gx, 1, 1), (256, 1, 1), 0, stream, &mut p_args)
    }

    fn run_qsa_attend_on(&self, l: usize, sel_len: i32, full_attn: i32, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let AttnState::Qsa(st) = self.attn_state(l) else {
            return Err("not qsa layer".into());
        };
        let mut meta_ptr = self.step_meta_uma.dev_ptr();
        let cr = cfg.indexer_compress_ratio.max(1);
        let max_blocks = cfg.indexer_budget / cr;
        let max_blocks_stride = st.capacity.div_ceil(cr);
        let sel_stride = cfg.indexer_budget + cr + 8;
        let mut sel_lens_ptr = st.sel_lens.ptr;
        if full_attn != 0 && sel_len == 0 {
            let mut iqo = self.idx_q_buf.ptr;
            let mut ikpc = st.idx_k_pool.ptr;
            let mut gsc = self.qsa_scores_scratch.ptr;
            let mut sp_ptr = st.sel_positions.ptr;
            let mut mpos_idx = 1i32;
            let mut ihi = cfg.indexer_n_heads as i32;
            let mut ihdi = cfg.indexer_head_dim as i32;
            let mut cri = cr as i32;
            let mut mbb = max_blocks as i32;
            let mut mbs = max_blocks_stride as i32;
            let mut sstr = sel_stride as i32;
            let mut sel_args = [
                &mut iqo as *mut _ as *mut c_void,
                &mut ikpc as *mut _ as *mut c_void,
                &mut gsc as *mut _ as *mut c_void,
                &mut sp_ptr as *mut _ as *mut c_void,
                &mut sel_lens_ptr as *mut _ as *mut c_void,
                &mut meta_ptr as *mut _ as *mut c_void,
                &mut mpos_idx as *mut _ as *mut c_void,
                &mut ihi as *mut _ as *mut c_void,
                &mut ihdi as *mut _ as *mut c_void,
                &mut cri as *mut _ as *mut c_void,
                &mut mbb as *mut _ as *mut c_void,
                &mut mbs as *mut _ as *mut c_void,
                &mut sstr as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "qsa_select_positions_m_meta_f32",
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut sel_args,
            )?;
        }
        let mut qo = self.q_split_buf.ptr;
        let mut go = self.q_gate_buf.ptr;
        let mut kc = st.k_cache.ptr;
        let mut vc = st.v_cache.ptr;
        let mut sp_ptr = st.sel_positions.ptr;
        let mut ao = self.attn_out_buf.ptr;
        let mut nqi = cfg.num_attention_heads as i32;
        let mut nkvi = cfg.num_key_value_heads as i32;
        let mut hdi = cfg.head_dim as i32;
        let mut sl = sel_len;
        let mut fa = full_attn;
        let mut slp_arg = if full_attn != 0 && sel_len == 0 { sel_lens_ptr } else { 0u64 };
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
            &mut meta_ptr as *mut _ as *mut c_void,
            &mut sl as *mut _ as *mut c_void,
            &mut fa as *mut _ as *mut c_void,
            &mut slp_arg as *mut _ as *mut c_void,
        ];
        let k_name = if self.qsa_kv_f16 {
            "qsa_attend_gated_f16kv_f32"
        } else {
            "qsa_attend_gated_f32"
        };
        self.rt.launch_kernel(k_name, (cfg.num_attention_heads as u32, 1, 1), (256, 1, 1), 0, stream, &mut a_args)
    }

    fn run_attn_out_proj_on(&self, l: usize, w: &GpuExl3Weight, stream: HipStream) -> Result<(), String> {
        let rg_opt = if self.has_attn_out_mod(l) {
            &self.layer_ring_out_nohc[l]
        } else {
            &self.layer_ring_out[l]
        };
        if let Some(rg) = rg_opt {
            self.rt.launch_exl3_ring_flow(rg.jobs_dev.ptr, rg.items_dev.ptr, rg.n_items, rg.xs_words, rg.grid_x, stream)
        } else {
            self.exl3_linear_on(w, self.attn_out_buf.ptr, self.y_buf.ptr, stream)
        }
    }

    pub(crate) fn run_final_head_argmax_on(&self, stream: HipStream) -> Result<(), String> {
        self.run_hc_read_body_on(&self.model.final_hc, self.x_buf.ptr, stream)?;
        if let Some(rg) = &self.lm_head_ring {
            self.rt.launch_exl3_ring_flow(rg.jobs_dev.ptr, rg.items_dev.ptr, rg.n_items, rg.xs_words, rg.grid_x, stream)?;
        } else {
            self.exl3_linear_on(&self.model.lm_head, self.x_buf.ptr, self.logits_buf.ptr, stream)?;
        }
        self.apply_lora_on(None, LoraTarget::LmHead, 0, self.x_buf.ptr, self.logits_buf.ptr, 0, 1, stream)?;
        let mut lp = self.logits_buf.ptr;
        let mut pvp = self.argmax_part_vals.ptr;
        let mut pip = self.argmax_part_ids.ptr;
        let mut vs = self.model.cfg.vocab_size as i32;
        let mut ap_args = [
            &mut lp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("argmax_partial_f32", (128, 1, 1), (256, 1, 1), 0, stream, &mut ap_args)?;

        let mut out_pair = self.argmax_out_uma.dev_ptr();
        let mut nparts = 128i32;
        let mut af_args = [
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut out_pair as *mut _ as *mut c_void,
            &mut nparts as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel("argmax_final_f32", (1, 1, 1), (128, 1, 1), 0, stream, &mut af_args)
    }

    fn run_dense_layer_on(&self, l: usize, stream: HipStream) -> Result<(), String> {
        let layer = &self.model.layers[l];
        let _ = self.run_ple_if_target_on(l, stream)?;
        self.run_hc_read_body_on(&layer.attn_hc, self.x_buf.ptr, stream)?;

        match &layer.attn {
            Qwen4AttnWeights::Gdn { .. } => {
                self.run_gdn_dual_queue_on(l, stream)?;
            }
            Qwen4AttnWeights::Qsa { o_proj, .. } => {
                self.run_qsa_proj_on(l, stream)?;
                self.run_qsa_prep_on(l, stream)?;
                self.run_qsa_attend_on(l, 0, 1, stream)?;
                self.run_attn_out_proj_on(l, o_proj, stream)?;
                self.apply_lora_on(Some(l), LoraTarget::QsaO, 0, self.attn_out_buf.ptr, self.y_buf.ptr, 0, 1, stream)?;
                self.apply_steering_on(l, SteeringHook::AttnOut, self.y_buf.ptr, 0, 1, 1, 1, stream)?;
            }
        }
        if self.layer_ring_out[l].is_none()
            || self.has_attn_out_mod(l)
            || (matches!(layer.attn, Qwen4AttnWeights::Gdn { .. }) && self.has_gdn_pre_mod(l))
        {
            self.run_hc_write_on(self.y_buf.ptr, stream)?;
        }
        if !self.run_moe_compute_on(l, stream)? {
            self.run_hc_write_on(self.moe_out.ptr, stream)?;
        }
        self.apply_steering_on(
            l,
            SteeringHook::PostLayerHc,
            self.h_buf.ptr,
            0,
            1,
            self.model.cfg.hc_count,
            1,
            stream,
        )
    }

    fn enqueue_dense_step(&self, stream: HipStream) -> Result<(), String> {
        self.run_embed_on(stream)?;
        let n_layers = self.model.layers.len();
        if let Some((lp_idx, start, stop, passes, exit_str)) = self.loop_geometry() {
            self.loop_pass_cur.set(0);
            self.loop_start_cur.set(start);
            for l in 0..start {
                self.run_dense_layer_on(l, stream)?;
            }
            let anchor_ptr = self.loop_anchor_buf.as_ref().ok_or("missing loop_anchor_buf")?.ptr;
            self.copy_h_dtod(anchor_ptr, self.h_buf.ptr, 1, stream)?;
            for l in start..stop {
                self.run_dense_layer_on(l, stream)?;
                if (l - start) % 4 == 3 {
                    let tap = (l - start) / 4;
                    let tptr = self.loop_taps_bufs[tap].ptr;
                    self.copy_h_dtod(tptr, self.h_buf.ptr, 1, stream)?;
                }
            }
            let exit_ptr = self.loop_exit_buf.as_ref().ok_or("missing loop_exit_buf")?.ptr;
            self.copy_h_dtod(exit_ptr, self.h_buf.ptr, 1, stream)?;
            for p in 1..passes {
                self.run_loop_enter_on(lp_idx, self.h_buf.ptr, 1, stream)?;
                self.loop_pass_cur.set(p);
                let mut res = Ok(());
                for l in start..stop {
                    if let Err(e) = self.run_dense_layer_on(l, stream) {
                        res = Err(e);
                        break;
                    }
                    if (l - start) % 4 == 3 {
                        let tap = (l - start) / 4;
                        if let Err(e) = self.run_loop_mix_on(lp_idx, tap, self.h_buf.ptr, 1, stream) {
                            res = Err(e);
                            break;
                        }
                    }
                }
                self.loop_pass_cur.set(0);
                res?;
            }
            if (exit_str - 1.0).abs() > 1e-6 {
                self.run_loop_blend_exit_on(self.h_buf.ptr, 1, exit_str, stream)?;
            }
            for l in stop..n_layers {
                self.run_dense_layer_on(l, stream)?;
            }
        } else {
            for l in 0..n_layers {
                self.run_dense_layer_on(l, stream)?;
            }
        }
        self.run_final_head_argmax_on(stream)
    }

    fn write_step_meta_and_ple(&mut self, token: u32, pos: usize) {
        let meta = [token as i32, pos as i32, self.rope_pos_delta];
        unsafe {
            std::ptr::copy_nonoverlapping(
                meta.as_ptr(),
                self.step_meta_uma.host_ptr() as *mut i32,
                3,
            );
            let gdn_meta = [pos as i32, 1i32, 0i32, 0i32, 0i32, 0i32];
            std::ptr::copy_nonoverlapping(
                gdn_meta.as_ptr(),
                (self.step_meta_uma.host_ptr() as *mut i32).add(16),
                6,
            );
        }
        if let (Some(_), Some(ptbl)) = (&self.model.ple_weights, self.model.ple_table()) {
            let eos = self.model.cfg.eos_token_id;
            let u0 = token;
            let u1 = if pos == 0 || self.token_history[pos - 1] == eos {
                eos
            } else {
                self.token_history[pos - 1]
            };
            let u2 = if pos < 2
                || self.token_history[pos - 1] == eos
                || self.token_history[pos - 2] == eos
            {
                eos
            } else {
                self.token_history[pos - 2]
            };
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.ple_e_uma.host_ptr() as *mut f32,
                    self.model.cfg.hidden_size,
                )
            };
            let _ = ptbl.gather_token(u0, u1, u2, dst);
        }
    }

    fn run_sparse_layer_on(
        &self,
        l: usize,
        pos: usize,
        scores_host: &mut [f32],
        sel_pos_host: &mut [i32],
        stream: HipStream,
    ) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let cr = cfg.indexer_compress_ratio;
        let max_blocks = cfg.indexer_budget / cr;
        let layer = &self.model.layers[l];
        let _ = self.run_ple_if_target_on(l, stream)?;
        self.run_hc_read_body_on(&layer.attn_hc, self.x_buf.ptr, stream)?;

        match (&layer.attn, self.attn_state(l)) {
            (Qwen4AttnWeights::Gdn { .. }, _) => {
                self.run_gdn_dual_queue_on(l, stream)?;
            }
            (Qwen4AttnWeights::Qsa { o_proj, .. }, AttnState::Qsa(st)) => {
                self.run_qsa_proj_on(l, stream)?;
                self.run_qsa_prep_on(l, stream)?;

                let nb = (pos + 1) / cr;
                if nb > max_blocks {
                    let mut iqo = self.idx_q_buf.ptr;
                    let mut ikpc = st.idx_k_pool.ptr;
                    let mut scp = st.idx_scores.ptr;
                    let mut nbi = nb as i32;
                    let mut ihi = cfg.indexer_n_heads as i32;
                    let mut ihdi = cfg.indexer_head_dim as i32;
                    let mut sc_args = [
                        &mut iqo as *mut _ as *mut c_void,
                        &mut ikpc as *mut _ as *mut c_void,
                        &mut scp as *mut _ as *mut c_void,
                        &mut nbi as *mut _ as *mut c_void,
                        &mut ihi as *mut _ as *mut c_void,
                        &mut ihdi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel("qsa_score_blocks_f32", (nb as u32, 1, 1), (128, 1, 1), 0, stream, &mut sc_args)?;
                    self.rt.sync_stream_fast()?;
                    let raw_bytes: &mut [u8] = unsafe {
                        std::slice::from_raw_parts_mut(scores_host.as_mut_ptr() as *mut u8, nb * 4)
                    };
                    st.idx_scores.download(raw_bytes)?;
                    let mut ranked: Vec<(f32, usize)> = scores_host.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
                    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    ranked.truncate(max_blocks);
                    ranked.sort_by_key(|x| x.1);
                    let mut wpos = 0usize;
                    for (_, bid) in ranked {
                        for off in 0..cr {
                            sel_pos_host[wpos] = (bid * cr + off) as i32;
                            wpos += 1;
                        }
                    }
                    for tail in (nb * cr)..=pos {
                        sel_pos_host[wpos] = tail as i32;
                        wpos += 1;
                    }
                    let pos_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(sel_pos_host.as_ptr() as *const u8, wpos * 4)
                    };
                    st.sel_positions.upload(pos_bytes)?;
                    self.run_qsa_attend_on(l, wpos as i32, 0, stream)?;
                } else {
                    self.run_qsa_attend_on(l, 0, 1, stream)?;
                }
                self.run_attn_out_proj_on(l, o_proj, stream)?;
                self.apply_lora_on(Some(l), LoraTarget::QsaO, 0, self.attn_out_buf.ptr, self.y_buf.ptr, 0, 1, stream)?;
                self.apply_steering_on(l, SteeringHook::AttnOut, self.y_buf.ptr, 0, 1, 1, 1, stream)?;
            }
            _ => return Err("attention layer weights/state mismatch".into()),
        }
        if self.layer_ring_out[l].is_none()
            || self.has_attn_out_mod(l)
            || (matches!(layer.attn, Qwen4AttnWeights::Gdn { .. }) && self.has_gdn_pre_mod(l))
        {
            self.run_hc_write_on(self.y_buf.ptr, stream)?;
        }
        if !self.run_moe_compute_on(l, stream)? {
            self.run_hc_write_on(self.moe_out.ptr, stream)?;
        }
        self.apply_steering_on(
            l,
            SteeringHook::PostLayerHc,
            self.h_buf.ptr,
            0,
            1,
            self.model.cfg.hc_count,
            1,
            stream,
        )
    }

    fn eager_sparse_step(&self, pos: usize, stream: HipStream) -> Result<(), String> {
        let cfg = &self.model.cfg;
        let cr = cfg.indexer_compress_ratio;

        self.run_embed_on(stream)?;
        let mut scores_host = vec![0.0f32; (pos + 1) / cr];
        let mut sel_pos_host = vec![0i32; cfg.indexer_budget + cr + 4];
        let n_layers = self.model.layers.len();

        if let Some((lp_idx, start, stop, passes, exit_str)) = self.loop_geometry() {
            self.loop_pass_cur.set(0);
            self.loop_start_cur.set(start);
            for l in 0..start {
                self.run_sparse_layer_on(l, pos, &mut scores_host, &mut sel_pos_host, stream)?;
            }
            let anchor_ptr = self.loop_anchor_buf.as_ref().ok_or("missing loop_anchor_buf")?.ptr;
            self.copy_h_dtod(anchor_ptr, self.h_buf.ptr, 1, stream)?;
            for l in start..stop {
                self.run_sparse_layer_on(l, pos, &mut scores_host, &mut sel_pos_host, stream)?;
                if (l - start) % 4 == 3 {
                    let tap = (l - start) / 4;
                    let tptr = self.loop_taps_bufs[tap].ptr;
                    self.copy_h_dtod(tptr, self.h_buf.ptr, 1, stream)?;
                }
            }
            let exit_ptr = self.loop_exit_buf.as_ref().ok_or("missing loop_exit_buf")?.ptr;
            self.copy_h_dtod(exit_ptr, self.h_buf.ptr, 1, stream)?;
            for p in 1..passes {
                self.run_loop_enter_on(lp_idx, self.h_buf.ptr, 1, stream)?;
                self.loop_pass_cur.set(p);
                let mut res = Ok(());
                for l in start..stop {
                    if let Err(e) = self.run_sparse_layer_on(l, pos, &mut scores_host, &mut sel_pos_host, stream) {
                        res = Err(e);
                        break;
                    }
                    if (l - start) % 4 == 3 {
                        let tap = (l - start) / 4;
                        if let Err(e) = self.run_loop_mix_on(lp_idx, tap, self.h_buf.ptr, 1, stream) {
                            res = Err(e);
                            break;
                        }
                    }
                }
                self.loop_pass_cur.set(0);
                res?;
            }
            if (exit_str - 1.0).abs() > 1e-6 {
                self.run_loop_blend_exit_on(self.h_buf.ptr, 1, exit_str, stream)?;
            }
            for l in stop..n_layers {
                self.run_sparse_layer_on(l, pos, &mut scores_host, &mut sel_pos_host, stream)?;
            }
        } else {
            for l in 0..n_layers {
                self.run_sparse_layer_on(l, pos, &mut scores_host, &mut sel_pos_host, stream)?;
            }
        }
        self.run_final_head_argmax_on(stream)
    }

    /// Fast forward returning GPU-computed `(argmax_id, max_logit)` with full 48-layer HIP Graph replay.
    pub fn forward_token_fast(&mut self, token: u32) -> Result<(u32, f32), String> {
        let pos = self.pos;
        if pos >= self.max_seq {
            return Err(format!("pos {pos} >= max_seq {}", self.max_seq));
        }
        self.ensure_kv_capacity(pos + 1)?;
        self.ensure_loop_workspace(1)?;
        self.sync_spec_bank0_if_needed()?;
        if pos == 0 {
            self.resident_addon_hash = self.active_addons.addon_hash;
        }
        self.token_history.push(token);
        self.resident_tokens.truncate(pos);
        self.resident_tokens.push(token);
        self.write_step_meta_and_ple(token, pos);

        if self.model.is_all_experts_ready() {
            if self.active_addons.has_forward_mods() {
                self.enqueue_dense_step(self.rt.stream)?;
            } else {
                let exec = {
                    let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                    cache.get_or_capture(self.dense_graph_key, self.rt.stream, |st| self.enqueue_dense_step(st))?
                };
                let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.launch(exec, self.rt.stream)?;
            }
        } else {
            self.eager_sparse_step(pos, self.rt.stream)?;
        }

        self.rt.sync_stream_fast()?;
        let res = unsafe { std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 2) };
        self.pos += 1;
        Ok((res[0], f32::from_bits(res[1])))
    }

    pub fn forward_token(&mut self, token: u32) -> Result<&[f32], String> {
        let _ = self.forward_token_fast(token)?;
        self.logits_buf.download(&mut self.host_logits_raw)?;
        for (dst, chunk) in self.host_logits.iter_mut().zip(self.host_logits_raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(&self.host_logits)
    }

    pub(crate) fn debug_serial_layer_h_trace(
        &mut self,
        tokens: &[u32],
        probe_idx: usize,
    ) -> Result<Vec<(String, Vec<f32>)>, String> {
        self.reset_state()?;
        let mut out = Vec::new();
        let h_bytes = self.h_buf.bytes;
        let read_h = |h_buf: &HipDevBuf, rt: &Arc<HipRuntime>| -> Result<Vec<f32>, String> {
            rt.sync_stream_fast()?;
            let mut raw = vec![0u8; h_bytes];
            h_buf.download(&mut raw)?;
            Ok(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
        };
        for (idx, &t) in tokens.iter().enumerate() {
            if idx != probe_idx {
                let _ = self.forward_token_fast(t)?;
                continue;
            }
            let pos = self.pos;
            self.token_history.push(t);
            self.write_step_meta_and_ple(t, pos);
            let stream = self.rt.stream;
            self.run_embed_on(stream)?;
            out.push(("embed".into(), read_h(&self.h_buf, &self.rt)?));
            for l in 0..self.model.layers.len() {
                let layer = &self.model.layers[l];
                if self.run_ple_if_target_on(l, stream)? {
                    out.push((format!("l{l}_ple"), read_h(&self.h_buf, &self.rt)?));
                }
                self.run_hc_read_body_on(&layer.attn_hc, self.x_buf.ptr, stream)?;
                match &layer.attn {
                    Qwen4AttnWeights::Gdn { .. } => self.run_gdn_dual_queue_on(l, stream)?,
                    Qwen4AttnWeights::Qsa { o_proj, .. } => {
                        self.run_qsa_proj_on(l, stream)?;
                        self.run_qsa_prep_on(l, stream)?;
                        self.run_qsa_attend_on(l, 0, 1, stream)?;
                        self.run_attn_out_proj_on(l, o_proj, stream)?;
                    }
                }
                if self.layer_ring_out[l].is_none() {
                    self.run_hc_write_on(self.y_buf.ptr, stream)?;
                }
                out.push((format!("l{l}_attn"), read_h(&self.h_buf, &self.rt)?));
                if !self.run_moe_compute_on(l, stream)? {
                    self.run_hc_write_on(self.moe_out.ptr, stream)?;
                }
                if std::env::var_os("BAREKRNL_PF_DIAG").is_some() {
                    self.rt.sync_stream_fast()?;
                    let top_k = self.model.cfg.num_experts_per_tok;
                    let mut raw_e = vec![0u8; top_k * 4];
                    let mut raw_w = vec![0u8; top_k * 4];
                    self.expert_ids.download(&mut raw_e)?;
                    self.expert_weights.download(&mut raw_w)?;
                    let eids: Vec<i32> = raw_e.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
                    let ewts: Vec<f32> = raw_w.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    eprintln!("[pf-diag] L{l} SER eids={eids:?} wts={ewts:?}");
                }
                out.push((format!("l{l}_moe"), read_h(&self.h_buf, &self.rt)?));
            }
            self.pos += 1;
            break;
        }
        Ok(out)
    }

    /// Detailed per-stage GPU profiler using device-side HIP events (runs only when BAREKRNL_PROFILE=1).
    pub fn profile_one_step(&mut self, token: u32) -> Result<(), String> {
        let stream = self.rt.stream;
        let pos = self.pos;

        let t0 = Instant::now();
        self.token_history.push(token);
        self.write_step_meta_and_ple(token, pos);
        let ple_host_ms = t0.elapsed().as_secs_f64() * 1e3;

        let api = &self.rt.api;
        let mut events: Vec<(usize, barekrnl_amd::hip_ffi::HipEvent)> = Vec::with_capacity(512);
        let mut ev_start: barekrnl_amd::hip_ffi::HipEvent = std::ptr::null_mut();
        api.check(unsafe { (api.hip_event_create)(&mut ev_start) }, "hipEventCreate")?;

        let mut rec = |bucket: usize| -> Result<(), String> {
            let mut ev: barekrnl_amd::hip_ffi::HipEvent = std::ptr::null_mut();
            api.check(unsafe { (api.hip_event_create)(&mut ev) }, "hipEventCreate")?;
            api.check(unsafe { (api.hip_event_record)(ev, stream) }, "hipEventRecord")?;
            events.push((bucket, ev));
            Ok(())
        };

        // Buckets: 0=embed_ple, 1=hc, 2=gdn_proj, 3=gdn_rec, 4=qsa_proj, 5=qsa_attn, 6=moe, 7=lm_head
        self.rt.sync_stream_fast()?;
        api.check(unsafe { (api.hip_event_record)(ev_start, stream) }, "hipEventRecord")?;

        self.run_embed_on(stream)?;
        rec(0)?;

        for l in 0..self.model.layers.len() {
            let layer = &self.model.layers[l];
            if self.run_ple_if_target_on(l, stream)? {
                rec(0)?;
            }
            self.run_hc_read_body_on(&layer.attn_hc, self.x_buf.ptr, stream)?;
            rec(1)?;

            match &layer.attn {
                Qwen4AttnWeights::Gdn { .. } => {
                    self.run_gdn_dual_queue_on(l, stream)?;
                    rec(2)?;
                }
                Qwen4AttnWeights::Qsa { o_proj, .. } => {
                    self.run_qsa_proj_on(l, stream)?;
                    rec(4)?;
                    self.run_qsa_prep_on(l, stream)?;
                    self.run_qsa_attend_on(l, 0, 1, stream)?;
                    rec(5)?;
                    self.run_attn_out_proj_on(l, o_proj, stream)?;
                    rec(4)?;
                }
            }
            if self.layer_ring_out[l].is_none() {
                self.run_hc_write_on(self.y_buf.ptr, stream)?;
                rec(1)?;
            }

            let moe_fused_hc = self.run_moe_compute_on(l, stream)?;
            rec(6)?;

            if !moe_fused_hc {
                self.run_hc_write_on(self.moe_out.ptr, stream)?;
                rec(1)?;
            }
        }
        self.run_final_head_argmax_on(stream)?;
        rec(7)?;
        self.rt.sync_stream_fast()?;

        let mut sums = [0.0f64; 8];
        let mut prev = ev_start;
        for &(bucket, ev) in &events {
            let mut ms = 0.0f32;
            api.check(unsafe { (api.hip_event_elapsed_time)(&mut ms, prev, ev) }, "hipEventElapsedTime")?;
            sums[bucket] += ms as f64;
            prev = ev;
        }
        unsafe {
            (api.hip_event_destroy)(ev_start);
            for (_, ev) in events {
                (api.hip_event_destroy)(ev);
            }
        }
        self.pos += 1;

        let gpu_sum: f64 = sums.iter().sum();
        eprintln!(
            "PROFILE_MS: ple_host={ple_host_ms:.2} embed_ple={:.2} hc={:.2} gdn_proj={:.2} gdn_rec={:.2} qsa_proj={:.2} qsa_attn={:.2} moe_total={:.2} lm_head={:.2} gpu_sum={gpu_sum:.2}",
            sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], sums[6], sums[7]
        );
        Ok(())
    }

    fn dump_layers_step(&mut self, token: u32, dump_dir: &str) -> Result<(u32, f32), String> {
        let _ = std::fs::create_dir_all(dump_dir);
        let stream = self.rt.stream;
        let pos = self.pos;
        let w_dim = self.model.cfg.hc_count * self.model.cfg.hidden_size;
        let mut h_raw = vec![0u8; w_dim * 4];
        self.token_history.push(token);
        self.write_step_meta_and_ple(token, pos);

        self.run_embed_on(stream)?;
        self.rt.sync_stream_fast()?;
        self.h_buf.download(&mut h_raw)?;
        let _ = std::fs::write(format!("{dump_dir}/embed.bin"), &h_raw);

        for l in 0..self.model.layers.len() {
            let layer = &self.model.layers[l];
            let _ = self.run_ple_if_target_on(l, stream)?;
            if l == self.model.ple_weights.as_ref().map(|p| p.target_layer).unwrap_or(usize::MAX) {
                self.rt.sync_stream_fast()?;
                self.h_buf.download(&mut h_raw)?;
                let _ = std::fs::write(format!("{dump_dir}/after_ple_l{l:02}.bin"), &h_raw);
            }
            self.run_hc_read_body_on(&layer.attn_hc, self.x_buf.ptr, stream)?;
            match &layer.attn {
                Qwen4AttnWeights::Gdn { .. } => {
                    self.run_gdn_dual_queue_on(l, stream)?;
                }
                Qwen4AttnWeights::Qsa { o_proj, .. } => {
                    self.run_qsa_proj_on(l, stream)?;
                    self.run_qsa_prep_on(l, stream)?;
                    self.run_qsa_attend_on(l, 0, 1, stream)?;
                    self.run_attn_out_proj_on(l, o_proj, stream)?;
                    self.apply_lora_on(Some(l), LoraTarget::QsaO, 0, self.attn_out_buf.ptr, self.y_buf.ptr, 0, 1, stream)?;
                    self.apply_steering_on(l, SteeringHook::AttnOut, self.y_buf.ptr, 0, 1, 1, 1, stream)?;
                }
            }
            if self.layer_ring_out[l].is_none() || self.has_attn_out_mod(l) || (matches!(layer.attn, Qwen4AttnWeights::Gdn { .. }) && self.has_gdn_pre_mod(l)) {
                self.run_hc_write_on(self.y_buf.ptr, stream)?;
            }
            self.rt.sync_stream_fast()?;
            self.h_buf.download(&mut h_raw)?;
            let _ = std::fs::write(format!("{dump_dir}/after_attn_l{l:02}.bin"), &h_raw);

            if !self.run_moe_compute_on(l, stream)? {
                self.run_hc_write_on(self.moe_out.ptr, stream)?;
            }
            self.rt.sync_stream_fast()?;
            self.h_buf.download(&mut h_raw)?;
            let _ = std::fs::write(format!("{dump_dir}/layer_{l:02}.bin"), &h_raw);
        }
        self.run_final_head_argmax_on(stream)?;
        self.rt.sync_stream_fast()?;
        let res = unsafe { std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 2) };
        self.pos += 1;
        Ok((res[0], f32::from_bits(res[1])))
    }

    /// Serial step that appends the routed expert ids of every layer to `sink` (BAREKRNL_EXPERT_TRACE).
    fn expert_trace_step(&mut self, token: u32, sink: &mut Vec<u8>) -> Result<(u32, f32), String> {
        let stream = self.rt.stream;
        let pos = self.pos;
        let mut raw_e = vec![0u8; self.model.cfg.num_experts_per_tok * 4];
        self.token_history.push(token);
        self.write_step_meta_and_ple(token, pos);
        self.run_embed_on(stream)?;
        for l in 0..self.model.layers.len() {
            let layer = &self.model.layers[l];
            let _ = self.run_ple_if_target_on(l, stream)?;
            self.run_hc_read_body_on(&layer.attn_hc, self.x_buf.ptr, stream)?;
            match &layer.attn {
                Qwen4AttnWeights::Gdn { .. } => {
                    self.run_gdn_dual_queue_on(l, stream)?;
                }
                Qwen4AttnWeights::Qsa { o_proj, .. } => {
                    self.run_qsa_proj_on(l, stream)?;
                    self.run_qsa_prep_on(l, stream)?;
                    self.run_qsa_attend_on(l, 0, 1, stream)?;
                    self.run_attn_out_proj_on(l, o_proj, stream)?;
                    self.apply_lora_on(Some(l), LoraTarget::QsaO, 0, self.attn_out_buf.ptr, self.y_buf.ptr, 0, 1, stream)?;
                    self.apply_steering_on(l, SteeringHook::AttnOut, self.y_buf.ptr, 0, 1, 1, 1, stream)?;
                }
            }
            if self.layer_ring_out[l].is_none() || self.has_attn_out_mod(l) || (matches!(layer.attn, Qwen4AttnWeights::Gdn { .. }) && self.has_gdn_pre_mod(l)) {
                self.run_hc_write_on(self.y_buf.ptr, stream)?;
            }
            if !self.run_moe_compute_on(l, stream)? {
                self.run_hc_write_on(self.moe_out.ptr, stream)?;
            }
            self.rt.sync_stream_fast()?;
            self.expert_ids.download(&mut raw_e)?;
            sink.extend_from_slice(&raw_e);
        }
        self.run_final_head_argmax_on(stream)?;
        self.rt.sync_stream_fast()?;
        let res = unsafe { std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 2) };
        self.pos += 1;
        Ok((res[0], f32::from_bits(res[1])))
    }

    pub fn benchmark_greedy(&mut self, prompt_tokens: &[u32], max_tokens: usize) -> Result<(Vec<u32>, f64, f64), String> {
        if prompt_tokens.is_empty() {
            return Err("empty prompt".into());
        }
        let dump_dir = std::env::var("BAREKRNL_DUMP_LAYERS").ok();
        let t_prefill0 = Instant::now();
        let mut last = (0u32, 0.0f32);
        for (idx, &tok) in prompt_tokens.iter().enumerate() {
            if idx + 1 == prompt_tokens.len() && let Some(ref d) = dump_dir {
                last = self.dump_layers_step(tok, d)?;
            } else {
                last = self.forward_token_fast(tok)?;
            }
        }
        let ttft_ms = t_prefill0.elapsed().as_secs_f64() * 1e3;

        if let Ok(ref_path) = std::env::var("BAREKRNL_COMPARE_LOGITS") {
            let mut raw = vec![0u8; self.model.cfg.vocab_size * 4];
            self.logits_buf.download(&mut raw)?;
            if let Ok(ref_bytes) = std::fs::read(&ref_path) {
                let n = self.model.cfg.vocab_size.min(ref_bytes.len() / 4);
                let mut bare = Vec::with_capacity(n);
                let mut reff = Vec::with_capacity(n);
                let mut max_b = f32::NEG_INFINITY;
                let mut max_r = f32::NEG_INFINITY;
                let (mut top_b, mut top_r) = (0usize, 0usize);
                let mut max_abs = 0.0f32;
                for i in 0..n {
                    let vb = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
                    let vr = f32::from_le_bytes([ref_bytes[i * 4], ref_bytes[i * 4 + 1], ref_bytes[i * 4 + 2], ref_bytes[i * 4 + 3]]);
                    if vb > max_b { max_b = vb; top_b = i; }
                    if vr > max_r { max_r = vr; top_r = i; }
                    max_abs = max_abs.max((vb - vr).abs());
                    bare.push(vb);
                    reff.push(vr);
                }
                let sum_exp_b: f64 = bare.iter().map(|&v| ((v - max_b) as f64).exp()).sum();
                let sum_exp_r: f64 = reff.iter().map(|&v| ((v - max_r) as f64).exp()).sum();
                let log_zb = max_b as f64 + sum_exp_b.ln();
                let log_zr = max_r as f64 + sum_exp_r.ln();
                let mut kld = 0.0f64;
                for i in 0..n {
                    let lr = reff[i] as f64 - log_zr;
                    let lb = bare[i] as f64 - log_zb;
                    let pr = lr.exp();
                    if pr > 1e-12 {
                        kld += pr * (lr - lb);
                    }
                }
                eprintln!(
                    "LOGITS_CMP: kld={kld:.6e} max_abs={max_abs:.4} top1_bare={top_b}({max_b:.4}) top1_ref={top_r}({max_r:.4})"
                );
            }
        }

        // Ensure background Stage 2 loading completes cleanly before timing steady-state decode.
        let load_full_ms = self.model.wait_all_experts_ready()?;
        eprintln!(
            "LOAD_METRICS: load_ready_ms={:.2} load_full_ms={load_full_ms:.2} arena_slabs={}/{}",
            self.model.load_ready_ms,
            self.model.arena.registered_slabs(),
            self.model.arena.slab_count()
        );

        let mut out_tokens = Vec::with_capacity(max_tokens);
        let t_dec0 = Instant::now();
        let mut next_tok = last.0;
        out_tokens.push(next_tok);
        let xtrace = std::env::var("BAREKRNL_EXPERT_TRACE").ok();
        let mut xsink = Vec::new();
        for _ in 1..max_tokens {
            let (id, _) =
                if xtrace.is_some() { self.expert_trace_step(next_tok, &mut xsink)? } else { self.forward_token_fast(next_tok)? };
            next_tok = id;
            out_tokens.push(id);
        }
        if let Some(path) = xtrace {
            std::fs::write(&path, &xsink).map_err(|e| format!("write {path}: {e}"))?;
        }
        let dec_s = t_dec0.elapsed().as_secs_f64();
        let decode_tok_s = if dec_s > 0.0 && max_tokens > 1 {
            (max_tokens - 1) as f64 / dec_s
        } else {
            0.0
        };
        if std::env::var_os("BAREKRNL_PROFILE").is_some() {
            let _ = self.profile_one_step(next_tok);
        }
        Ok((out_tokens, ttft_ms, decode_tok_s))
    }
}
