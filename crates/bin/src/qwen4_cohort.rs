use crate::qwen4_prefill::{
    HybridRadixCache, MultimodalPrefillInput, PREFILL_CHUNK_CAP, RADIX_CKPT_STRIDE,
};
use crate::qwen4_runner::{
    AttnState, GdnStateMode, QsaLayerState, Qwen4Session, alloc_attn_states, reset_attn_states_on,
};
use crate::qwen4_spec::{
    DraftCalibration, DraftPlan, GdnCohortSlotDesc, VERIFY_MAX_M, launch_exl3_wmma_m16,
    launch_gguf_gemm_m, run_gguf_out_m, stage_mark, run_hc_read_m, run_moe_layer_m, run_qsa_out_m, run_qsa_proj_m,
    run_qsa_slot_kv_attend_m,
};
use barekrnl_amd::hip_ffi::{HIP_MEMCPY_DEVICE_TO_DEVICE, HipStream};
use barekrnl_amd::hip_graph::GraphKey;
use barekrnl_amd::HipDevBuf;
use barekrnl_amd::qwen4_addons::{ActiveAddonPlan, AddonRegistry, LoraTarget};
use barekrnl_amd::qwen4_dflash::DFlash2State;
use barekrnl_amd::qwen4_model::Qwen4AttnWeights;
use barekrnl_core::traits::UnifiedBuffer;
use barekrnl_decode::spec::SsdL3Drafter;
use barekrnl_decode::{
    GrammarEngine, GrammarSession, SamplingParams, Tokenizer, canonical_sample,
};
use std::collections::VecDeque;
use std::os::raw::c_void;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Instant;
use tokio::sync::mpsc as tokio_mpsc;

#[inline]
fn cohort_gdn_batch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BAREKRNL_NO_COHORT_GDN_BATCH").is_none())
}

pub const MAX_COHORT_SESSIONS: usize = 8;
const PREFILL_INTERLEAVE_CHUNK: usize = 256;

/// Isolated per-session KV + GDN + PLE + MTP + DFlash2 recurrent GPU buffers.
pub(crate) struct SessionSlot {
    pub(crate) attn_states: Vec<AttnState>,
    pub(crate) loop_pass_states: Vec<Vec<AttnState>>,
    pub(crate) ple_hist: HipDevBuf,
    pub(crate) pos: usize,
    pub(crate) rope_pos_delta: i32,
    pub(crate) token_history: Vec<u32>,
    pub(crate) resident_tokens: Vec<u32>,
    pub(crate) resident_addon_hash: u64,
    pub(crate) mtp_qsa_state: Option<QsaLayerState>,
    pub(crate) mtp_h_trunk_last: Option<HipDevBuf>,
    pub(crate) mtp_pos: usize,
    pub(crate) mtp_warmed_pos: usize,
    pub(crate) dflash_state: Option<barekrnl_amd::qwen4_dflash::DFlash2State>,
    pub(crate) pending_gdn_n: usize,
    pub(crate) pending_gdn_offset: usize,
    pub(crate) pending_gdn_bank: usize,
}

unsafe impl Send for SessionSlot {}

impl SessionSlot {
    pub(crate) fn alloc(sess: &Qwen4Session) -> Result<Self, String> {
        let cfg = &sess.model.cfg;
        let ple_bytes = 9 * cfg.hc_count * cfg.hidden_size * 4;
        let ple_hist = HipDevBuf::alloc(sess.rt.api.clone(), ple_bytes)?;
        ple_hist.zero()?;
        let attn_states = alloc_attn_states(
            &sess.rt,
            &sess.model,
            sess.kv_init_cap,
            sess.qsa_kv_f16,
            sess.adaptive.gdn_elem_bytes(),
        )?;
        let (mtp_qsa_state, mtp_h_trunk_last) = if sess.model.mtp.is_some() {
            let qst = QsaLayerState::alloc(
                &sess.rt,
                cfg,
                sess.kv_init_cap,
                sess.qsa_kv_f16,
                VERIFY_MAX_M,
            )?;
            let w_dim = cfg.hc_count * cfg.hidden_size;
            let hb = HipDevBuf::alloc(sess.rt.api.clone(), w_dim * 4)?;
            hb.zero()?;
            (Some(qst), Some(hb))
        } else {
            (None, None)
        };
        let dflash_state = if let Some(ref df_model) = sess.dflash_model {
            Some(barekrnl_amd::qwen4_dflash::DFlash2State::alloc(
                &sess.rt,
                df_model,
                512,
            )?)
        } else {
            None
        };
        Ok(Self {
            attn_states,
            loop_pass_states: Vec::new(),
            ple_hist,
            pos: 0,
            rope_pos_delta: 0,
            token_history: Vec::with_capacity(1024),
            resident_tokens: Vec::new(),
            resident_addon_hash: 0,
            mtp_qsa_state,
            mtp_h_trunk_last,
            mtp_pos: 0,
            mtp_warmed_pos: usize::MAX,
            dflash_state,
            pending_gdn_n: 0,
            pending_gdn_offset: 0,
            pending_gdn_bank: 0,
        })
    }

    pub(crate) fn reset(&mut self, stream: barekrnl_amd::hip_ffi::HipStream) -> Result<(), String> {
        self.pos = 0;
        self.rope_pos_delta = 0;
        self.token_history.clear();
        self.ple_hist.zero_async(stream)?;
        reset_attn_states_on(&self.attn_states, stream)?;
        for pass_vec in &self.loop_pass_states {
            reset_attn_states_on(pass_vec, stream)?;
        }
        self.mtp_pos = 0;
        self.mtp_warmed_pos = usize::MAX;
        if let Some(ref q) = self.mtp_qsa_state {
            // k_cache/v_cache/idx_k_* are written at 0..=pos before read.
            q.sel_lens.zero_async(stream)?;
        }
        if let Some(ref hb) = self.mtp_h_trunk_last {
            hb.zero_async(stream)?;
        }
        if let Some(ref mut df) = self.dflash_state {
            df.reset();
        }
        self.pending_gdn_n = 0;
        self.pending_gdn_offset = 0;
        self.pending_gdn_bank = 0;
        Ok(())
    }

    pub(crate) fn ensure_kv_capacity(
        &mut self,
        rt: &barekrnl_amd::HipRuntime,
        cfg: &barekrnl_amd::qwen4_model::Qwen4TextConfig,
        max_seq: usize,
        needed_seq: usize,
    ) -> Result<usize, String> {
        if needed_seq > max_seq {
            return Err(format!(
                "slot requested seq {needed_seq} exceeds max_seq {max_seq}"
            ));
        }
        let mut max_cap = 0usize;
        for st in &mut self.attn_states {
            if let AttnState::Qsa(q) = st {
                q.grow_to(rt, cfg, needed_seq, max_seq, self.pos, rt.stream)?;
                max_cap = max_cap.max(q.capacity);
            }
        }
        for pass_vec in &mut self.loop_pass_states {
            for st in pass_vec {
                if let AttnState::Qsa(q) = st {
                    q.grow_to(rt, cfg, needed_seq, max_seq, self.pos, rt.stream)?;
                    max_cap = max_cap.max(q.capacity);
                }
            }
        }
        if let Some(ref mut mq) = self.mtp_qsa_state {
            mq.grow_to(rt, cfg, needed_seq, max_seq, self.mtp_pos, rt.stream)?;
            max_cap = max_cap.max(mq.capacity);
        }
        Ok(max_cap)
    }

    pub(crate) fn shrink_to_init(&mut self, sess: &Qwen4Session) -> Result<(), String> {
        let target_cap = sess.kv_init_cap;
        let cfg = &sess.model.cfg;
        for st in &mut self.attn_states {
            if let AttnState::Qsa(q) = st {
                let _ = q.shrink_to(&sess.rt, cfg, target_cap)?;
            }
        }
        for pass_vec in &mut self.loop_pass_states {
            for st in pass_vec {
                if let AttnState::Qsa(q) = st {
                    let _ = q.shrink_to(&sess.rt, cfg, target_cap)?;
                }
            }
        }
        if let Some(ref mut mq) = self.mtp_qsa_state {
            let _ = mq.shrink_to(&sess.rt, cfg, target_cap)?;
        }
        Ok(())
    }

    pub(crate) fn swap_with_session(&mut self, sess: &mut Qwen4Session) {
        std::mem::swap(&mut self.attn_states, &mut sess.attn_states);
        std::mem::swap(&mut self.loop_pass_states, &mut sess.loop_pass_states);
        std::mem::swap(&mut self.ple_hist, &mut sess.ple_hist);
        std::mem::swap(&mut self.pos, &mut sess.pos);
        std::mem::swap(&mut self.rope_pos_delta, &mut sess.rope_pos_delta);
        std::mem::swap(&mut self.token_history, &mut sess.token_history);
        std::mem::swap(&mut self.resident_tokens, &mut sess.resident_tokens);
        std::mem::swap(&mut self.resident_addon_hash, &mut sess.resident_addon_hash);
        std::mem::swap(&mut self.dflash_state, &mut sess.dflash_state);
        sess.invalidate_spec_graphs();
        if let Ok(mut cache) = sess.rt.graphs.lock() {
            cache.invalidate(sess.dense_graph_key);
        }
        if let Some(ref mut sp) = sess.spec {
            std::mem::swap(&mut self.mtp_qsa_state, &mut sp.mtp_qsa_state);
            if let Some(ref mut hb) = self.mtp_h_trunk_last {
                std::mem::swap(hb, &mut sp.mtp_h_trunk_last);
            }
            std::mem::swap(&mut self.mtp_pos, &mut sp.mtp_pos);
            std::mem::swap(&mut self.mtp_warmed_pos, &mut sp.mtp_warmed_pos);
            std::mem::swap(&mut self.pending_gdn_n, &mut sp.pending_gdn_n);
            std::mem::swap(&mut self.pending_gdn_offset, &mut sp.pending_gdn_slot_off);
            let old_slot_bank = self.pending_gdn_bank;
            self.pending_gdn_bank = sp.gdn_io_bank ^ 1;
            if self.pending_gdn_n > 0 {
                sp.pending_gdn_fused = true;
                sp.gdn_io_bank = old_slot_bank ^ 1;
            }
            sp.state_bank = 0;
            sp.pending_gdn_start = 0;
            sp.mtp_pending_tokens.clear();
        }
        let max_cap = sess
            .attn_states
            .iter()
            .filter_map(|st| match st {
                AttnState::Qsa(q) => Some(q.capacity),
                _ => None,
            })
            .chain(
                sess.spec
                    .as_ref()
                    .and_then(|sp| sp.mtp_qsa_state.as_ref().map(|q| q.capacity)),
            )
            .max()
            .unwrap_or(sess.kv_init_cap);
        let _ = sess.ensure_scores_scratch_for_cap(max_cap);
    }
}

pub(crate) enum CohortStepOut {
    GreedyAccepted(Vec<Vec<u32>>),
    Logits(Vec<Vec<f32>>),
}

#[inline]
pub(crate) fn cohort_conv_desc_offset(cur_bank: usize, slot_idx: usize, n_layers: usize) -> usize {
    ((cur_bank & 1) * MAX_COHORT_SESSIONS + slot_idx) * n_layers
}

#[inline]
pub(crate) fn should_flush_cohort_pending(
    pending_n: usize,
    pending_off: usize,
    pending_bank: usize,
    prev_bank: usize,
    slot_off: usize,
    slot_m: usize,
    greedy_only: bool,
    extra_start_nonzero: bool,
) -> bool {
    pending_n > 0
        && (!greedy_only
            || slot_m <= 1
            || pending_off != slot_off
            || pending_bank != prev_bank
            || extra_start_nonzero)
}

impl Qwen4Session {
    pub(crate) fn flush_slot_pending_gdn_commit(
        &mut self,
        slot: Option<&mut SessionSlot>,
    ) -> Result<(), String> {
        let Some(sl) = slot else {
            return self.flush_pending_gdn_commit();
        };
        if sl.pending_gdn_n == 0 {
            return Ok(());
        }
        let Some(sp) = self.spec.as_ref() else {
            sl.pending_gdn_n = 0;
            sl.pending_gdn_offset = 0;
            return Ok(());
        };
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let k_heads = cfg.linear_num_key_heads;
        let v_heads = cfg.linear_num_value_heads;
        let gdn_mode = self.adaptive.gdn_mode();
        let use_rolesplit = gdn_mode == GdnStateMode::Bf16
            && std::env::var_os("BAREKRNL_GDN_NO_ROLESPLIT").is_none();
        let (gdn_fused_k, gdn_fused_bx) = match gdn_mode {
            GdnStateMode::Bf16 if use_rolesplit => ("gdn_verify_rolesplit_bf16_f32", 256u32),
            GdnStateMode::Bf16 => ("gdn_verify_fused_m_bf16state_f32", 128u32),
            GdnStateMode::F16 => ("gdn_verify_fused_m_f16state_f32", 128u32),
            GdnStateMode::F32 => ("gdn_verify_fused_m_f32", 128u32),
        };
        let stream = self.rt.stream;
        let mut di = d as i32;
        let mut khi = k_heads as i32;
        let mut vhi = v_heads as i32;
        let mut nai = sl.pending_gdn_n as i32;
        let mut cbi = (sl.pending_gdn_bank ^ 1) as i32;
        let mut zero_i = 0i32;
        let mut eps = cfg.rms_norm_eps;
        let mut cg_idx = 0usize;
        for l in 0..self.model.layers.len() {
            if let (
                Qwen4AttnWeights::Gdn {
                    in_proj_ab_f16,
                    conv1d_bf16,
                    a_log_bf16,
                    dt_bias_bf16,
                    norm_bf16,
                    ..
                },
                AttnState::Gdn(gst),
            ) = (&self.model.layers[l].attn, &sl.attn_states[l])
            {
                let mut rq0 = 0u64;
                let mut xm0 = 0u64;
                let mut wa = in_proj_ab_f16.ptr;
                let mut ch = gst.conv_hist.ptr;
                let mut cw = conv1d_bf16.ptr;
                let mut zp0 = 0u64;
                let mut osuh0 = 0u64;
                let mut al = a_log_bf16.ptr;
                let mut dtb = dt_bias_bf16.ptr;
                let mut nw = norm_bf16.ptr;
                let mut s_act = gst.state.ptr;
                let mut s_fork0 = 0u64;
                let mut pbank = sp.gdn_pending_fused_layers[cg_idx].ptr
                    + (sl.pending_gdn_offset * v_heads * 260 * 4) as u64;
                let mut aout0 = 0u64;
                let mut step_meta0 = 0u64;
                let mut cf_args = [
                    &mut rq0 as *mut _ as *mut c_void,
                    &mut xm0 as *mut _ as *mut c_void,
                    &mut wa as *mut _ as *mut c_void,
                    &mut ch as *mut _ as *mut c_void,
                    &mut cw as *mut _ as *mut c_void,
                    &mut zp0 as *mut _ as *mut c_void,
                    &mut osuh0 as *mut _ as *mut c_void,
                    &mut al as *mut _ as *mut c_void,
                    &mut dtb as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut s_act as *mut _ as *mut c_void,
                    &mut s_fork0 as *mut _ as *mut c_void,
                    &mut pbank as *mut _ as *mut c_void,
                    &mut aout0 as *mut _ as *mut c_void,
                    &mut step_meta0 as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut khi as *mut _ as *mut c_void,
                    &mut vhi as *mut _ as *mut c_void,
                    &mut zero_i as *mut _ as *mut c_void,
                    &mut nai as *mut _ as *mut c_void,
                    &mut zero_i as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut zero_i as *mut _ as *mut c_void,
                    &mut zero_i as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    gdn_fused_k,
                    (v_heads as u32, 1, 1),
                    (gdn_fused_bx, 1, 1),
                    0,
                    stream,
                    &mut cf_args,
                )?;
                cg_idx += 1;
            }
        }
        sl.pending_gdn_n = 0;
        sl.pending_gdn_offset = 0;
        Ok(())
    }
    /// Execute one batched decode step (`M = slots.len() <= 8`) sharing all dense/MoE/LM weight reads
    /// across independent active sessions while updating each slot's private GDN/QSA/PLE state in-place.
    /// `None` in `slots` refers to `self`'s primary state (Slot 0) without buffer pointer swaps.
    pub(crate) fn forward_cohort_step(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        tokens: &[u32],
        greedy_only: bool,
    ) -> Result<CohortStepOut, String> {
        let singles: Vec<[u32; 1]> = tokens.iter().map(|&t| [t]).collect();
        let slices: Vec<&[u32]> = singles.iter().map(|a| &a[..]).collect();
        self.forward_cohort_core(slots, &slices, greedy_only, None)
    }

    /// Execute one batched multi-session speculative verify+commit step (`sum(slot_tokens[i].len()) <= 8`).
    /// Each slot `i` passes `[anchor_tok, draft_0, ...]`; verified tokens commit into each slot's
    /// private QSA/GDN/PLE state without cross-slot interference.
    pub(crate) fn forward_cohort_spec_step(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        slot_tokens: &[&[u32]],
        mtp_drafted: Option<&[bool]>,
    ) -> Result<Vec<Vec<u32>>, String> {
        match self.forward_cohort_core(slots, slot_tokens, true, mtp_drafted)? {
            CohortStepOut::GreedyAccepted(acc) => Ok(acc),
            CohortStepOut::Logits(_) => Err("unreachable logits in greedy spec cohort".into()),
        }
    }

    /// Run `chunk_n` MTP prefill/sync tokens through dense MTP attention projections and scatter KV stores
    /// directly into each slot's `mtp_qsa_state`.
    pub(crate) fn sync_cohort_mtp_batch(
        &mut self,
        slots: &[Option<&mut SessionSlot>],
        segs: &[(usize, u64, Vec<u32>, usize)],
    ) -> Result<(), String> {
        if segs.is_empty() {
            return Ok(());
        }
        let Some(ref mtp) = self.model.mtp else {
            return Ok(());
        };
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let stream = self.rt.stream;
        let Qwen4AttnWeights::Qsa {
            q_proj,
            k_proj,
            v_proj,
            indexer_qk_proj,
            q_norm_bf16,
            k_norm_bf16,
            indexer_q_norm_bf16,
            indexer_k_norm_bf16,
            ..
        } = &mtp.layer.attn
        else {
            return Err("MTP layer must be QSA".into());
        };

        let mut flat_items: Vec<(usize, u64, &[u32], usize)> = Vec::new();
        for (slot_idx, h_ptr, toks, pos0) in segs {
            let mut off = 0usize;
            while off < toks.len() {
                let take = (toks.len() - off).min(self.verify_max_m());
                flat_items.push((
                    *slot_idx,
                    *h_ptr + (off * w_dim * 4) as u64,
                    &toks[off..off + take],
                    *pos0 + off,
                ));
                off += take;
            }
        }

        let mut i = 0usize;
        let mut chunk_idx = 0usize;
        while i < flat_items.len() {
            if chunk_idx > 0 {
                self.rt.sync_stream_fast()?;
            }
            let mut chunk_n = 0usize;
            let mut end = i;
            while end < flat_items.len() && chunk_n + flat_items[end].2.len() <= VERIFY_MAX_M {
                chunk_n += flat_items[end].2.len();
                end += 1;
            }
            let tok_slice = unsafe {
                std::slice::from_raw_parts_mut(sp.tokens_m_uma.host_ptr() as *mut i32, chunk_n)
            };
            let mut batch_slots: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(end - i);
            let mut row_off = 0usize;
            for &(slot_idx, h_src, stoks, pos0) in &flat_items[i..end] {
                let n = stoks.len();
                for (dst, &src) in tok_slice[row_off..row_off + n].iter_mut().zip(stoks.iter()) {
                    *dst = src as i32;
                }
                let h_dst = sp.mtp_h_feed_buf.ptr + (row_off * w_dim * 4) as u64;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            h_dst as *mut c_void,
                            h_src as *const c_void,
                            n * w_dim * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "gather cohort mtp_sync h",
                )?;
                batch_slots.push((slot_idx, row_off, n, pos0));
                row_off += n;
            }

            let e_norm = sp.mtp_e_norm.as_ref().unwrap().ptr;
            let h_norm = sp.mtp_h_norm.as_ref().unwrap().ptr;
            let xh_emb = sp.mtp_xh_emb.as_ref().unwrap().ptr;
            let xh_hid = sp.mtp_xh_hid.as_ref().unwrap().ptr;
            let e_proj = sp.mtp_e_proj.as_ref().unwrap().ptr;
            let h_proj = sp.mtp_h_proj.as_ref().unwrap().ptr;

            let mut emb_p = self.model.embed_tokens_bf16.ptr;
            let mut t_p = sp.tokens_m_uma.dev_ptr();
            let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
            let mut hin_p = sp.mtp_h_feed_buf.ptr;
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
                let sk = crate::qwen4_spec::front8_split_k();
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
            run_qsa_proj_m(
                self,
                sp,
                q_proj,
                k_proj,
                v_proj,
                indexer_qk_proj,
                &sp.mtp_ring_in,
                chunk_n,
                stream,
            )?;

            for &(slot_idx, row_off_i, seg_n, pos0) in &batch_slots {
                let qst = match slots[slot_idx].as_deref() {
                    Some(sl) => sl.mtp_qsa_state.as_ref().ok_or("slot missing mtp_qsa_state")?,
                    None => sp.mtp_qsa_state.as_ref().ok_or("session missing mtp_qsa_state")?,
                };
                run_qsa_slot_kv_attend_m(
                    self,
                    sp,
                    q_norm_bf16.ptr,
                    k_norm_bf16.ptr,
                    indexer_q_norm_bf16.ptr,
                    indexer_k_norm_bf16.ptr,
                    qst,
                    pos0,
                    0,
                    None,
                    row_off_i,
                    seg_n,
                    true,
                    stream,
                )?;
            }

            chunk_idx += 1;
            i = end;
        }
        Ok(())
    }

    fn enqueue_cohort_mtp_draft_step_on(
        &self,
        slots: &[Option<&mut SessionSlot>],
        step: usize,
        b_cnt: usize,
        eval_vocab: usize,
        use_q2_head: bool,
        use_meta: bool,
        stream: barekrnl_amd::hip_ffi::HipStream,
    ) -> Result<(), String> {
        let mtp = self.model.mtp.as_ref().unwrap();
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let rg_lm = sp.lm_head_ring_m.as_ref();

        if step == 0 {
            for (slot_idx, slot) in slots.iter().enumerate() {
                let h_src = match slot.as_deref() {
                    Some(sl) => sl
                        .mtp_h_trunk_last
                        .as_ref()
                        .ok_or("slot missing mtp_h_trunk_last")?
                        .ptr,
                    None => sp.mtp_h_trunk_last.ptr,
                };
                let h_dst = sp.mtp_h_feed_buf.ptr + (slot_idx * w_dim * 4) as u64;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            h_dst as *mut c_void,
                            h_src as *const c_void,
                            w_dim * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "gather cohort mtp_h_feed",
                )?;
            }
        } else {
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        sp.mtp_h_feed_buf.ptr as *mut c_void,
                        sp.h_m.ptr as *const c_void,
                        b_cnt * w_dim * 4,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "advance cohort mtp_h_feed",
            )?;
        }

        let e_norm = sp.mtp_e_norm.as_ref().unwrap().ptr;
        let h_norm = sp.mtp_h_norm.as_ref().unwrap().ptr;
        let xh_emb = sp.mtp_xh_emb.as_ref().unwrap().ptr;
        let xh_hid = sp.mtp_xh_hid.as_ref().unwrap().ptr;
        let e_proj = sp.mtp_e_proj.as_ref().unwrap().ptr;
        let h_proj = sp.mtp_h_proj.as_ref().unwrap().ptr;

        let mut emb_p = self.model.embed_tokens_bf16.ptr;
        let mut t_p = sp.tokens_m_uma.dev_ptr();
        let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
        let mut hin_p = sp.mtp_h_feed_buf.ptr;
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
            (2, b_cnt as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut fn_args,
        )?;

        if mtp.fc_embedding.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &mtp.fc_embedding, e_norm, e_proj, b_cnt, stream)?;
            launch_gguf_gemm_m(&self.rt, &mtp.fc_hidden, h_norm, h_proj, b_cnt * s, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(
                e_norm,
                0,
                &[(mtp.fc_embedding.suh.as_ref().map_or(0, |b| b.ptr), xh_emb)],
                d as i32,
                b_cnt,
                stream,
            )?;
            self.rt.launch_hadamard128_in_m(
                h_norm,
                0,
                &[(mtp.fc_hidden.suh.as_ref().map_or(0, |b| b.ptr), xh_hid)],
                d as i32,
                b_cnt * s,
                stream,
            )?;
            let f8_part = sp.mtp_front8_part.as_ref().map_or(0, |b| b.ptr);
            let sk = crate::qwen4_spec::front8_split_k();
            self.rt.launch_exl3_gemm_front8_splitk(
                mtp.fc_embedding.trellis.ptr,
                xh_emb,
                mtp.fc_embedding.svh.as_ref().map_or(0, |b| b.ptr),
                f8_part,
                e_proj,
                d as i32,
                d as i32,
                mtp.fc_embedding.k2 as i32,
                b_cnt as i32,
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
                (b_cnt * s) as i32,
                sk,
                stream,
            )?;
        }

        let mut hm = sp.h_m.ptr;
        let mut hp = h_proj;
        let mut ep = e_proj;
        let mut mi = b_cnt as i32;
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
            (((b_cnt * w_dim) as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut add_args,
        )?;

        run_hc_read_m(self, sp, &mtp.layer.attn_hc, sp.x_m.ptr, b_cnt, stream)?;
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
        run_qsa_proj_m(
            self,
            sp,
            q_proj,
            k_proj,
            v_proj,
            indexer_qk_proj,
            &sp.mtp_ring_in,
            b_cnt,
            stream,
        )?;
        for (slot_idx, slot) in slots.iter().enumerate() {
            let (qst, s_pos) = match slot.as_deref() {
                Some(sl) => (
                    sl.mtp_qsa_state.as_ref().ok_or("slot missing mtp_qsa_state")?,
                    sl.pos.saturating_sub(1) + step,
                ),
                None => (
                    sp.mtp_qsa_state.as_ref().ok_or("session missing mtp_qsa_state")?,
                    self.pos.saturating_sub(1) + step,
                ),
            };
            let meta_ptr_opt = if use_meta {
                Some(sp.cohort_meta_uma.dev_ptr() + (slot_idx * 32) as u64)
            } else {
                None
            };
            run_qsa_slot_kv_attend_m(
                self,
                sp,
                q_norm_bf16.ptr,
                k_norm_bf16.ptr,
                indexer_q_norm_bf16.ptr,
                indexer_k_norm_bf16.ptr,
                qst,
                s_pos,
                0,
                meta_ptr_opt,
                slot_idx,
                1,
                false,
                stream,
            )?;
        }
        run_qsa_out_m(self, sp, o_proj, &sp.mtp_ring_out, b_cnt, stream)?;
        run_moe_layer_m(
            self,
            sp,
            &mtp.layer,
            sp.mtp_sg_bases.as_ref().unwrap().ptr,
            true,
            true,
            b_cnt,
            None,
            stream,
        )?;
        run_hc_read_m(self, sp, &mtp.final_hc, sp.x_m.ptr, b_cnt, stream)?;
        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        if self.model.lm_head.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &self.model.lm_head, sp.x_m.ptr, sp.logits_m.ptr, b_cnt, stream)?;
        } else {
            self.rt.launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, b_cnt, stream)?;
        }
        if self.model.lm_head.ggml != 0 {
        } else if use_q2_head {
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = eval_vocab as i32;
            let mut cols_i = d as i32;
            let mut mi = b_cnt as i32;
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
        } else {
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.ok_or("missing lm_head_ring_m")?.jobs_dev.ptr,
                rg_lm.ok_or("missing lm_head_ring_m")?.items_dev.ptr,
                rg_lm.ok_or("missing lm_head_ring_m")?.n_items,
                b_cnt as i32,
                rg_lm.ok_or("missing lm_head_ring_m")?.grid_x,
                rg_lm.ok_or("missing lm_head_ring_m")?.max_k2,
                stream,
            )?;
        }

        let mut lp = sp.logits_m.ptr;
        let mut pvp = sp.argmax_part_vals_m.ptr;
        let mut pip = sp.argmax_part_ids_m.ptr;
        let mut vs = eval_vocab as i32;
        let mut ap_args = [
            &mut lp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "argmax_partial_m_f32",
            (128, b_cnt as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ap_args,
        )?;
        let mut oa = sp.acc_tokens_uma.dev_ptr();
        let mut mi_arg = b_cnt as i32;
        let mut am_args = [
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut mi_arg as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "argmax_m_from_partial_f32",
            (b_cnt as u32, 1, 1),
            (128, 1, 1),
            0,
            stream,
            &mut am_args,
        )
    }

    /// Batched multi-slot native MTP draft (`B = slots.len() <= 8`) running `k_steps` steps across
    /// active slots simultaneously with private per-slot `mtp_qsa_state`.
    pub(crate) fn forward_cohort_mtp_draft(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        last_tokens: &[u32],
        k_steps: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let b_cnt = slots.len();
        if b_cnt == 0 || b_cnt != last_tokens.len() || b_cnt > VERIFY_MAX_M || k_steps == 0 {
            return Ok(vec![Vec::new(); b_cnt]);
        }
        if self.model.mtp.is_none() {
            return Ok(vec![Vec::new(); b_cnt]);
        }
        self.model.wait_all_experts_ready()?;
        if slots.iter().any(|s| s.is_none()) {
            self.flush_pending_mtp_sync()?;
        }
        self.ensure_spec_state()?;
        let mut max_cap = self.kv_init_cap;
        for (slot, _tok) in slots.iter_mut().zip(last_tokens.iter()) {
            let need = match slot.as_deref() {
                Some(sl) => sl.pos + k_steps + 1,
                None => self.pos + k_steps + 1,
            }
            .min(self.max_seq);
            match slot {
                Some(sl) => {
                    let cap = sl.ensure_kv_capacity(&self.rt, &self.model.cfg, self.max_seq, need)?;
                    max_cap = max_cap.max(cap);
                }
                None => {
                    self.ensure_kv_capacity(need)?;
                }
            }
        }
        self.ensure_scores_scratch_for_cap(max_cap)?;
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let stream = self.rt.stream;
        let use_q2_head = sp.mtp_lm_q2_data.is_some()
            && sp.mtp_lm_q2_sc.is_some()
            && std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_none();
        let eval_vocab = if use_q2_head {
            65536usize.min(cfg.vocab_size)
        } else {
            cfg.vocab_size
        };
        let use_mtp_graph = self.model.is_all_experts_ready()
            && std::env::var_os("BAREKRNL_NO_COHORT_GRAPH").is_none();

        let mut out_drafts: Vec<Vec<u32>> = vec![Vec::with_capacity(k_steps); b_cnt];
        let mut cur_toks: Vec<u32> = last_tokens.to_vec();

        for step in 0..k_steps {
            let tok_slice = unsafe {
                std::slice::from_raw_parts_mut(sp.tokens_m_uma.host_ptr() as *mut i32, b_cnt)
            };
            for (dst, &src) in tok_slice.iter_mut().zip(cur_toks.iter()) {
                *dst = src as i32;
            }
            let cohort_meta_slice = unsafe {
                std::slice::from_raw_parts_mut(sp.cohort_meta_uma.host_ptr() as *mut i32, b_cnt * 8)
            };
            let mut h: u64 = 0xcbf29ce484222325;
            let mut mix = |v: u64| {
                h ^= v;
                h = h.wrapping_mul(0x100000001b3);
            };
            mix(b_cnt as u64);
            mix(eval_vocab as u64);
            mix(sp.mtp_h_feed_buf.ptr);
            for (slot_idx, slot) in slots.iter().enumerate() {
                let (s_pos, qst, h_src) = match slot.as_deref() {
                    Some(sl) => (
                        sl.pos.saturating_sub(1) + step,
                        sl.mtp_qsa_state.as_ref().ok_or("slot missing mtp_qsa_state")?,
                        sl.mtp_h_trunk_last.as_ref().ok_or("slot missing mtp_h_trunk_last")?.ptr,
                    ),
                    None => (
                        self.pos.saturating_sub(1) + step,
                        sp.mtp_qsa_state.as_ref().ok_or("session missing mtp_qsa_state")?,
                        sp.mtp_h_trunk_last.ptr,
                    ),
                };
                let base = slot_idx * 8;
                cohort_meta_slice[base..base + 8].fill(0);
                cohort_meta_slice[base] = s_pos as i32;
                cohort_meta_slice[base + 1] = 1;
                cohort_meta_slice[base + 6] = match slot.as_deref() {
                    Some(sl) => sl.rope_pos_delta,
                    None => self.rope_pos_delta,
                };
                mix(qst.k_cache.ptr);
                mix(qst.capacity as u64);
                mix(h_src);
                mix(u64::from(s_pos >= 512));
            }

            if use_mtp_graph {
                let key = GraphKey {
                    batch_tokens: b_cnt,
                    proposal_kind: 0xD8 | (u16::from(step > 0) << 1) | u16::from(use_q2_head),
                    kv_seq_bucket: h as usize,
                };
                let exec = {
                    let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                    cache.get_or_capture(key, stream, |st| {
                        self.enqueue_cohort_mtp_draft_step_on(
                            slots,
                            step,
                            b_cnt,
                            eval_vocab,
                            use_q2_head,
                            true,
                            st,
                        )
                    })?
                };
                let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.launch(exec, stream)?;
            } else {
                self.enqueue_cohort_mtp_draft_step_on(
                    slots,
                    step,
                    b_cnt,
                    eval_vocab,
                    use_q2_head,
                    false,
                    stream,
                )?;
            }
            self.rt.sync_stream_fast()?;
            let ids = unsafe {
                std::slice::from_raw_parts(sp.acc_tokens_uma.host_ptr() as *const u32, b_cnt)
            };
            for (i, &t) in ids.iter().enumerate() {
                cur_toks[i] = t;
                out_drafts[i].push(t);
            }
        }
        Ok(out_drafts)
    }

    /// Batched multi-slot DFlash2 draft (`B = slots.len() <= 4`, `B * k_steps <= VERIFY_MAX_M`):
    /// runs each slot's private 5-layer `DFlash2State::draft_block_hidden` graph into disjoint slices
    /// of `sp.h_m`, then executes ONE batched Hadamard + LM-head pass before per-slot candidate select.
    pub(crate) fn forward_cohort_dflash_draft(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        last_tokens: &[u32],
        k_steps: usize,
    ) -> Result<Vec<Vec<u32>>, String> {
        let b_cnt = slots.len();
        if b_cnt == 0 || b_cnt != last_tokens.len() || k_steps == 0 {
            return Ok(vec![Vec::new(); b_cnt]);
        }
        if self.dflash_model.is_none() || self.active_addons.has_trunk_mods() {
            return Ok(vec![Vec::new(); b_cnt]);
        }
        self.model.wait_all_experts_ready()?;
        self.ensure_spec_state()?;
        let df_model = self.dflash_model.as_ref().ok_or("missing dflash_model")?;
        let sp = self.spec.as_ref().ok_or("missing spec state for cohort dflash")?;
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let b_prop = df_model.cfg.block_size.saturating_sub(1).max(1);
        let n_eval = barekrnl_amd::qwen4_dflash::clamp_eval_rows(k_steps, b_prop);
        let total_eval = b_cnt * n_eval;
        if total_eval > VERIFY_MAX_M || b_cnt * b_prop > VERIFY_MAX_M * cfg.hc_count {
            return Err(format!(
                "cohort dflash eval overflow: slots={b_cnt} n_eval={n_eval} b_prop={b_prop}"
            ));
        }
        let stream = self.rt.stream;
        let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;

        let hm_ptr = sp.h_m.ptr;
        let xm_ptr = sp.x_m.ptr;
        let embed_ptr = self.model.embed_tokens_bf16.ptr;
        let used_batch2 = if b_cnt == 2
            && std::env::var_os("BAREKRNL_NO_COHORT_DF_BATCH").is_none()
            && let Some(ref ws) = sp.dflash_batch2_ws
        {
            let pred0 = hm_ptr;
            let pred1 = hm_ptr + (b_prop * d * 4) as u64;
            let (s0_part, s1_part) = slots.split_at_mut(1);
            let (st0, st1) = match (s0_part[0].as_deref_mut(), s1_part[0].as_deref_mut()) {
                (Some(sl0), Some(sl1)) => (
                    sl0.dflash_state.as_mut().ok_or("slot0 missing dflash_state")?,
                    sl1.dflash_state.as_mut().ok_or("slot1 missing dflash_state")?,
                ),
                (None, Some(sl1)) => (
                    self.dflash_state.as_mut().ok_or("session0 missing dflash_state")?,
                    sl1.dflash_state.as_mut().ok_or("slot1 missing dflash_state")?,
                ),
                (Some(sl0), None) => (
                    sl0.dflash_state.as_mut().ok_or("slot0 missing dflash_state")?,
                    self.dflash_state.as_mut().ok_or("session1 missing dflash_state")?,
                ),
                (None, None) => return Err("two None session slots in cohort dflash".into()),
            };
            barekrnl_amd::qwen4_dflash::DFlash2State::draft_block_hidden_pair(
                st0,
                st1,
                ws,
                &self.rt,
                df_model,
                embed_ptr,
                last_tokens[0],
                last_tokens[1],
                pred0,
                pred1,
                stream,
            )?;
            for (slot_idx, src_pred) in [pred0, pred1].into_iter().enumerate() {
                let xm_dst = xm_ptr + (slot_idx * n_eval * d * 4) as u64;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            xm_dst as *mut c_void,
                            src_pred as *const c_void,
                            n_eval * d * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "gather cohort dflash batch2 pred rows",
                )?;
            }
            true
        } else {
            false
        };
        if !used_batch2 {
            for (slot_idx, slot) in slots.iter_mut().enumerate() {
                let pred_slot_ptr = hm_ptr + (slot_idx * b_prop * d * 4) as u64;
                let df_st = match slot.as_deref_mut() {
                    Some(sl) => sl.dflash_state.as_mut().ok_or("slot missing dflash_state")?,
                    None => self.dflash_state.as_mut().ok_or("session missing dflash_state")?,
                };
                df_st.draft_block_hidden(
                    &self.rt,
                    df_model,
                    embed_ptr,
                    last_tokens[slot_idx],
                    n_eval + 1,
                    pred_slot_ptr,
                    stream,
                )?;
                let xm_dst = xm_ptr + (slot_idx * n_eval * d * 4) as u64;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            xm_dst as *mut c_void,
                            pred_slot_ptr as *const c_void,
                            n_eval * d * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "gather cohort dflash pred rows",
                )?;
            }
        }

        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        self.rt
            .launch_hadamard128_in_m(xm_ptr, 0, &lm_slots, d as i32, total_eval, stream)?;
        let use_q2_head = sp.mtp_lm_q2_data.is_some()
            && sp.mtp_lm_q2_sc.is_some()
            && total_eval <= 8
            && std::env::var_os("BAREKRNL_DFLASH_Q2_HEAD").is_some();
        let eval_vocab = if use_q2_head && std::env::var_os("BAREKRNL_DFLASH_65K_VOCAB").is_some() {
            65536usize.min(cfg.vocab_size)
        } else {
            cfg.vocab_size
        };
        if use_q2_head {
            let mut q2p = sp.mtp_lm_q2_data.as_ref().unwrap().ptr;
            let mut scp = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = eval_vocab as i32;
            let mut cols_i = d as i32;
            let mut mi = total_eval as i32;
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
            && total_eval <= 12
        {
            let mut q4p = sp.dflash_lm_q4_data.as_ref().unwrap().ptr;
            let mut scp = sp.dflash_lm_q4_sc.as_ref().unwrap().ptr;
            let mut xhp = sp.xh_lm_m.ptr;
            let mut lp = sp.logits_m.ptr;
            let mut rows_i = cfg.vocab_size as i32;
            let mut cols_i = d as i32;
            let direct_k = match total_eval {
                1 => Some(("gemv_q4_64_f16in_m1_f32", false)),
                2 => Some(("gemv_q4_64_f16in_m2_f32", false)),
                3 => Some(("gemv_q4_64_f16in_m3_f32", false)),
                4 => Some(("gemv_q4_64_f16in_m4_f32", false)),
                5 => Some(("gemv_q4_64_f16in_m5_f32", false)),
                6 => Some(("gemv_q4_64_f16in_m6_f32", false)),
                7 => Some(("gemv_q4_64_f16in_m7_f32", false)),
                8 => Some(("gemv_q4_64_f16in_m8_f32", true)),
                10 => Some(("gemv_q4_64_f16in_m10_f32", false)),
                12 => Some(("gemv_q4_64_f16in_m12_f32", false)),
                _ => None,
            };
            if let Some((kname, pass_m)) = direct_k {
                let mut mi = total_eval as i32;
                let mut args_7 = [
                    &mut q4p as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut xhp as *mut _ as *mut c_void,
                    &mut lp as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                    &mut mi as *mut _ as *mut c_void,
                ];
                let mut args_6 = [
                    &mut q4p as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut xhp as *mut _ as *mut c_void,
                    &mut lp as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    kname,
                    ((cfg.vocab_size as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    if pass_m { &mut args_7[..] } else { &mut args_6[..] },
                )?;
            } else {
                let mut off = 0usize;
                while off < total_eval {
                    let chunk = (total_eval - off).min(8);
                    let mut xhp_c = sp.xh_lm_m.ptr + (off * d * 2) as u64;
                    let mut lp_c = sp.logits_m.ptr + (off * cfg.vocab_size * 4) as u64;
                    let mut mi = chunk as i32;
                    let mut q4_args = [
                        &mut q4p as *mut _ as *mut c_void,
                        &mut scp as *mut _ as *mut c_void,
                        &mut xhp_c as *mut _ as *mut c_void,
                        &mut lp_c as *mut _ as *mut c_void,
                        &mut rows_i as *mut _ as *mut c_void,
                        &mut cols_i as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "gemv_q4_64_f16in_m8_f32",
                        ((cfg.vocab_size as u32).div_ceil(8), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut q4_args,
                    )?;
                    off += chunk;
                }
            }
        } else {
            self.rt.launch_exl3_ring_flow_m_k2(
                rg_lm.jobs_dev.ptr,
                rg_lm.items_dev.ptr,
                rg_lm.n_items,
                total_eval as i32,
                rg_lm.grid_x,
                rg_lm.max_k2,
                stream,
            )?;
        }

        let logits_base = sp.logits_m.ptr;
        let vocab_bytes = eval_vocab * 4;
        for (slot_idx, slot) in slots.iter_mut().enumerate() {
            let logits_slot_ptr = logits_base + (slot_idx * n_eval * vocab_bytes) as u64;
            let df_st = match slot.as_deref_mut() {
                Some(sl) => sl.dflash_state.as_mut().ok_or("slot missing dflash_state")?,
                None => self.dflash_state.as_mut().ok_or("session missing dflash_state")?,
            };
            df_st.enqueue_select_candidates(
                &self.rt,
                df_model,
                logits_slot_ptr,
                last_tokens[slot_idx],
                n_eval,
                eval_vocab,
                0.0,
                None,
                stream,
            )?;
        }
        self.rt.sync_stream_fast()?;
        let mut out_drafts = Vec::with_capacity(b_cnt);
        for (slot_idx, slot) in slots.iter().enumerate() {
            let df_st = match slot.as_deref() {
                Some(sl) => sl.dflash_state.as_ref().ok_or("slot missing dflash_state")?,
                None => self.dflash_state.as_ref().ok_or("session missing dflash_state")?,
            };
            let (mut drafted, _) = df_st.read_selected_candidates(df_model, n_eval, 0.0);
            let _ = last_tokens[slot_idx];
            drafted.truncate(k_steps);
            out_drafts.push(drafted);
        }
        Ok(out_drafts)
    }

    fn enqueue_cohort_forward_on(
        &self,
        slots: &[Option<&mut SessionSlot>],
        slot_tokens: &[&[u32]],
        slot_offsets: &[usize],
        m_toks: usize,
        greedy_only: bool,
        use_meta: bool,
        stream: HipStream,
    ) -> Result<(), String> {
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let mut di = d as i32;
        let mut si = s as i32;

        let mut emb_p = self.model.embed_tokens_bf16.ptr;
        let mut t_p = sp.tokens_m_uma.dev_ptr();
        let mut hm_p = sp.h_m.ptr;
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

        let ple_target_layer = cfg.ple_layer_ids.first().map(|id| id.saturating_sub(1));
        let mut gdn_idx = 0usize;
        let use_rolesplit = self.adaptive.gdn_mode() == GdnStateMode::Bf16
            && std::env::var_os("BAREKRNL_GDN_NO_ROLESPLIT").is_none();
        let (gdn_fused_k, gdn_fused_bx) = match self.adaptive.gdn_mode() {
            GdnStateMode::Bf16 if use_rolesplit => ("gdn_verify_rolesplit_bf16_f32", 256u32),
            GdnStateMode::Bf16 => ("gdn_verify_fused_m_bf16state_f32", 128u32),
            GdnStateMode::F16 => ("gdn_verify_fused_m_f16state_f32", 128u32),
            GdnStateMode::F32 => ("gdn_verify_fused_m_f32", 128u32),
        };

        for l in 0..self.model.layers.len() {
            let layer = &self.model.layers[l];
            if ple_target_layer == Some(l)
                && let Some(ref pw) = self.model.ple_weights
            {
                let mut kp_w = pw.key_proj_f16.ptr;
                let mut vp_w = pw.value_proj_f16.ptr;
                let mut w_dim_i = (s * d) as i32;
                let mut off = 0usize;
                while off < m_toks {
                    let chunk = (m_toks - off).min(8);
                    let chunk_gemv_k = if chunk > 4 {
                        "gemv_f16_m8_part_f32"
                    } else {
                        "gemv_f16_m_part_f32"
                    };
                    let mut ep = sp.ple_e_m_uma.dev_ptr() + (off * d * 4) as u64;
                    let mut kp_out = sp.ple_k_m.ptr + (off * s * d * 4) as u64;
                    let mut mi = chunk as i32;
                    let mut pk_args = [
                        &mut kp_w as *mut _ as *mut c_void,
                        &mut ep as *mut _ as *mut c_void,
                        &mut kp_out as *mut _ as *mut c_void,
                        &mut w_dim_i as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        chunk_gemv_k,
                        (((s * d) as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pk_args,
                    )?;
                    let mut vp_out = sp.ple_v_m.ptr + (off * d * 4) as u64;
                    let mut pv_args = [
                        &mut vp_w as *mut _ as *mut c_void,
                        &mut ep as *mut _ as *mut c_void,
                        &mut vp_out as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void,
                        &mut mi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        chunk_gemv_k,
                        ((d as u32).div_ceil(16), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pv_args,
                    )?;
                    off += chunk;
                }
                let mut kp_out = sp.ple_k_m.ptr;
                let mut vp_out = sp.ple_v_m.ptr;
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
                let cw = pw.conv1d_f16.ptr;
                let w_row_bytes = (s * d * 4) as u64;
                for (slot_idx, slot) in slots.iter().enumerate() {
                    let (ple_ptr, s_pos) = match slot.as_deref() {
                        Some(sl) => (sl.ple_hist.ptr, sl.pos),
                        None => (self.ple_hist.ptr, self.pos),
                    };
                    let off = slot_offsets[slot_idx];
                    let m_i = slot_tokens[slot_idx].len();
                    let mut h_slot = sp.h_m.ptr + (off as u64) * w_row_bytes;
                    let mut u_slot = sp.ple_u_m.ptr + (off as u64) * w_row_bytes;
                    let mut n_slot = sp.ple_n_m.ptr + (off as u64) * w_row_bytes;
                    let mut ph_act = ple_ptr;
                    let mut ph_tr = if m_i > 1 { sp.ple_hist_trial.ptr } else { ple_ptr };
                    let mut cw_arg = cw;
                    let mut mi_slot = m_i as i32;
                    if use_meta {
                        let mut mptr = sp.cohort_meta_uma.dev_ptr() + (slot_idx * 32) as u64;
                        let mut pc_args = [
                            &mut h_slot as *mut _ as *mut c_void,
                            &mut u_slot as *mut _ as *mut c_void,
                            &mut n_slot as *mut _ as *mut c_void,
                            &mut ph_act as *mut _ as *mut c_void,
                            &mut ph_tr as *mut _ as *mut c_void,
                            &mut cw_arg as *mut _ as *mut c_void,
                            &mut w_dim_i as *mut _ as *mut c_void,
                            &mut mptr as *mut _ as *mut c_void,
                            &mut mi_slot as *mut _ as *mut c_void,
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
                        let mut p0i = s_pos as i32;
                        let mut pc_args = [
                            &mut h_slot as *mut _ as *mut c_void,
                            &mut u_slot as *mut _ as *mut c_void,
                            &mut n_slot as *mut _ as *mut c_void,
                            &mut ph_act as *mut _ as *mut c_void,
                            &mut ph_tr as *mut _ as *mut c_void,
                            &mut cw_arg as *mut _ as *mut c_void,
                            &mut w_dim_i as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut mi_slot as *mut _ as *mut c_void,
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
                }
            }

            stage_mark(self, stream, if l == 0 { 0 } else { 11 }, m_toks);
            run_hc_read_m(self, sp, &layer.attn_hc, sp.x_m.ptr, m_toks, stream)?;
            stage_mark(self, stream, 1, m_toks);
            if self.dflash_model.is_some()
                && !self.active_addons.has_trunk_mods()
                && sp.dflash_aux_m.ptr != 0
                && let Some(ref df_model) = self.dflash_model
                && let Some(tap_idx) = df_model.tap_mode.match_tap(&df_model.cfg.target_layer_ids, l, false)
            {
                let (mut xp, mut ap, mut mi, mut di_t, mut kt_i, mut ti_i) = (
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
                    &mut di_t as *mut _ as *mut c_void,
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

            match &layer.attn {
                Qwen4AttnWeights::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_ab_f16,
                    conv1d_bf16,
                    a_log_bf16,
                    dt_bias_bf16,
                    norm_bf16,
                    out_proj,
                } => {
                    let k_heads = cfg.linear_num_key_heads;
                    let v_heads = cfg.linear_num_value_heads;
                    let v_dim = v_heads * cfg.linear_value_head_dim;
                    let qkv_dim = in_proj_qkv.out_dim;
                    let slots_in = [
                        (in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_qkv_m.ptr),
                        (in_proj_z.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_z_m.ptr),
                    ];
                    if in_proj_qkv.ggml != 0 {
                        launch_gguf_gemm_m(&self.rt, in_proj_qkv, sp.x_m.ptr, sp.qkv_raw_m_layers[gdn_idx].ptr, m_toks, stream)?;
                        launch_gguf_gemm_m(&self.rt, in_proj_z, sp.x_m.ptr, sp.z_m.ptr, m_toks, stream)?;
                        stage_mark(self, stream, 2, m_toks);
                    } else {
                    self.rt
                        .launch_hadamard128_in_m(sp.x_m.ptr, 0, &slots_in, d as i32, m_toks, stream)?;
                    if sp.layer_ring_in_m[l].is_none()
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
                    } else {
                        let rg_in = sp.layer_ring_in_m[l]
                            .as_ref()
                            .ok_or("missing cohort GDN ring_in")?;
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
                    }

                    let use_cohort_gdn_batch = use_meta
                        && slots.len() > 1
                        && gdn_fused_k == "gdn_verify_rolesplit_bf16_f32"
                        && cohort_gdn_batch_enabled();
                    if use_cohort_gdn_batch {
                        let desc_base_idx = gdn_idx * MAX_COHORT_SESSIONS;
                        let mut descs_ptr = sp.cohort_gdn_descs_uma.dev_ptr()
                            + (desc_base_idx * std::mem::size_of::<GdnCohortSlotDesc>()) as u64;
                        let mut wa = in_proj_ab_f16.ptr;
                        let mut cw = conv1d_bf16.ptr;
                        let mut out_suh = out_proj.suh.as_ref().map_or(0u64, |b| b.ptr);
                        let mut al = a_log_bf16.ptr;
                        let mut dtb = dt_bias_bf16.ptr;
                        let mut nw = norm_bf16.ptr;
                        let mut hidden_i = di;
                        let mut khi = k_heads as i32;
                        let mut vhi = v_heads as i32;
                        let mut n_slots_i = slots.len() as i32;
                        let mut eps = cfg.rms_norm_eps;
                        let mut batch_args = [
                            &mut descs_ptr as *mut _ as *mut c_void,
                            &mut wa as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void,
                            &mut out_suh as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut dtb as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut hidden_i as *mut _ as *mut c_void,
                            &mut khi as *mut _ as *mut c_void,
                            &mut vhi as *mut _ as *mut c_void,
                            &mut n_slots_i as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "gdn_verify_rolesplit_cohort_bf16_f32",
                            (v_heads as u32, slots.len() as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut batch_args,
                        )?;
                        for (slot_idx, slot) in slots.iter().enumerate() {
                            let m_i = slot_tokens[slot_idx].len();
                            if m_i != 1 {
                                continue;
                            }
                            let (ast, s_pos) = match slot.as_deref() {
                                Some(sl) => (&sl.attn_states[l], sl.pos),
                                None => (&self.attn_states[l], self.pos),
                            };
                            let AttnState::Gdn(gst) = ast else {
                                return Err("cohort GDN state mismatch".into());
                            };
                            let off = slot_offsets[slot_idx];
                            let mut rq = sp.qkv_raw_m_layers[gdn_idx].ptr + (off * qkv_dim * 4) as u64;
                            let mut ch = gst.conv_hist.ptr;
                            let mut cdim = qkv_dim as i32;
                            if use_meta {
                                let mut mptr = sp.cohort_meta_uma.dev_ptr() + (slot_idx * 32) as u64;
                                let mut meta_pos_idx = 0i32;
                                let mut cc_args = [
                                    &mut ch as *mut _ as *mut c_void,
                                    &mut rq as *mut _ as *mut c_void,
                                    &mut cdim as *mut _ as *mut c_void,
                                    &mut mptr as *mut _ as *mut c_void,
                                    &mut meta_pos_idx as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "gdn_conv_commit_meta_f32",
                                    ((qkv_dim as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut cc_args,
                                )?;
                            } else {
                                let mut p0i = s_pos as i32;
                                let mut mi_slot = m_i as i32;
                                let mut cc_args = [
                                    &mut ch as *mut _ as *mut c_void,
                                    &mut rq as *mut _ as *mut c_void,
                                    &mut cdim as *mut _ as *mut c_void,
                                    &mut p0i as *mut _ as *mut c_void,
                                    &mut mi_slot as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "gdn_conv_commit_k_f32",
                                    ((qkv_dim as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut cc_args,
                                )?;
                            }
                        }
                    } else {
                    for (slot_idx, slot) in slots.iter().enumerate() {
                        let (ast, s_pos) = match slot.as_deref() {
                            Some(sl) => (&sl.attn_states[l], sl.pos),
                            None => (&self.attn_states[l], self.pos),
                        };
                        let AttnState::Gdn(gst) = ast else {
                            return Err("cohort GDN state mismatch".into());
                        };
                        let off = slot_offsets[slot_idx];
                        let m_i = slot_tokens[slot_idx].len();
                        let slot_meta_dev = sp.cohort_meta_uma.dev_ptr() + (slot_idx * 32) as u64;
                        let mut rq = sp.qkv_raw_m_layers[gdn_idx].ptr + (off * qkv_dim * 4) as u64;
                        let mut x_slot = sp.x_m.ptr + (off * d * 4) as u64;
                        let mut wa = in_proj_ab_f16.ptr;
                        let mut ch = gst.conv_hist.ptr;
                        let mut cw = conv1d_bf16.ptr;
                        let mut zp = sp.z_m.ptr + (off * v_dim * 4) as u64;
                        let mut out_suh = out_proj.suh.as_ref().map_or(0u64, |b| b.ptr);
                        let mut al = a_log_bf16.ptr;
                        let mut dtb = dt_bias_bf16.ptr;
                        let mut nw = norm_bf16.ptr;
                        let mut s_act = gst.state.ptr;
                        let mut s_fork = if m_i > 1 {
                            sp.gdn_states_trial[gdn_idx].ptr
                        } else {
                            gst.state.ptr
                        };
                        let mut pbank = if m_i > 1 {
                            sp.gdn_pending_fused_layers[gdn_idx].ptr
                                + (off * v_heads * 260 * 4) as u64
                        } else {
                            0u64
                        };
                        let mut aout = sp.xh_out_m.ptr + (off * v_dim * 2) as u64;
                        let mut step_meta = if use_meta { slot_meta_dev } else { 0u64 };
                        let mut hidden_i = di;
                        let mut khi = k_heads as i32;
                        let mut vhi = v_heads as i32;
                        let mut p0i = s_pos as i32;
                        let mut zero_i = 0i32;
                        let mut mi_slot = m_i as i32;
                        let mut eps = cfg.rms_norm_eps;
                        let mut gf_args = [
                            &mut rq as *mut _ as *mut c_void,
                            &mut x_slot as *mut _ as *mut c_void,
                            &mut wa as *mut _ as *mut c_void,
                            &mut ch as *mut _ as *mut c_void,
                            &mut cw as *mut _ as *mut c_void,
                            &mut zp as *mut _ as *mut c_void,
                            &mut out_suh as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut dtb as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut s_act as *mut _ as *mut c_void,
                            &mut s_fork as *mut _ as *mut c_void,
                            &mut pbank as *mut _ as *mut c_void,
                            &mut aout as *mut _ as *mut c_void,
                            &mut step_meta as *mut _ as *mut c_void,
                            &mut hidden_i as *mut _ as *mut c_void,
                            &mut khi as *mut _ as *mut c_void,
                            &mut vhi as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut zero_i as *mut _ as *mut c_void,
                            &mut zero_i as *mut _ as *mut c_void,
                            &mut zero_i as *mut _ as *mut c_void,
                            &mut zero_i as *mut _ as *mut c_void,
                            &mut mi_slot as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            gdn_fused_k,
                            (v_heads as u32, 1, 1),
                            (gdn_fused_bx, 1, 1),
                            0,
                            stream,
                            &mut gf_args,
                        )?;
                        if m_i == 1 {
                            let mut cdim = qkv_dim as i32;
                            if use_meta {
                                let mut mptr = slot_meta_dev;
                                let mut meta_pos_idx = 0i32;
                                let mut cc_args = [
                                    &mut ch as *mut _ as *mut c_void,
                                    &mut rq as *mut _ as *mut c_void,
                                    &mut cdim as *mut _ as *mut c_void,
                                    &mut mptr as *mut _ as *mut c_void,
                                    &mut meta_pos_idx as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "gdn_conv_commit_meta_f32",
                                    ((qkv_dim as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut cc_args,
                                )?;
                            } else {
                                let mut cc_args = [
                                    &mut ch as *mut _ as *mut c_void,
                                    &mut rq as *mut _ as *mut c_void,
                                    &mut cdim as *mut _ as *mut c_void,
                                    &mut p0i as *mut _ as *mut c_void,
                                    &mut mi_slot as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "gdn_conv_commit_k_f32",
                                    ((qkv_dim as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut cc_args,
                                )?;
                            }
                        }
                    }
                    }

                    if out_proj.ggml != 0 {
                        stage_mark(self, stream, 3, m_toks);
                        // The fused GDN kernel leaves the gated output Hadamard-rotated in f16; undo it.
                        let (mut xh, mut ao) = (sp.xh_out_m.ptr, sp.attn_out_m.ptr);
                        let (mut vd, mut mi) = (out_proj.in_dim as i32, m_toks as i32);
                        let mut uw_args = [
                            &mut xh as *mut _ as *mut c_void,
                            &mut ao as *mut _ as *mut c_void,
                            &mut vd as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                        ];
                        if !out_proj.in_dim.is_multiple_of(128) {
                            return Err("GGUF GDN out_proj input must be a multiple of 128".into());
                        }
                        self.rt.launch_kernel(
                            "gguf_unwht128_f16_m_k",
                            ((out_proj.in_dim / 128) as u32, m_toks as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut uw_args,
                        )?;
                        run_gguf_out_m(self, sp, out_proj, sp.attn_out_m.ptr, m_toks, stream)?;
                        stage_mark(self, stream, 4, m_toks);
                    } else if sp.layer_ring_out_m[l].is_none()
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
                            s,
                            stream,
                        )?;
                    } else {
                        let rg_out = sp.layer_ring_out_m[l]
                            .as_ref()
                            .ok_or("missing cohort GDN ring_out")?;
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
                }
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
                } => {
                    run_qsa_proj_m(
                        self,
                        sp,
                        q_proj,
                        k_proj,
                        v_proj,
                        indexer_qk_proj,
                        &sp.layer_ring_in_m[l],
                        m_toks,
                        stream,
                    )?;
                    for (slot_idx, slot) in slots.iter().enumerate() {
                        let (ast, s_pos, s_delta) = match slot.as_deref() {
                            Some(sl) => (&sl.attn_states[l], sl.pos, sl.rope_pos_delta),
                            None => (&self.attn_states[l], self.pos, self.rope_pos_delta),
                        };
                        let AttnState::Qsa(qst) = ast else {
                            return Err("cohort QSA state mismatch".into());
                        };
                        let slot_meta_opt = if use_meta {
                            Some(sp.cohort_meta_uma.dev_ptr() + (slot_idx * 32) as u64)
                        } else {
                            None
                        };
                        run_qsa_slot_kv_attend_m(
                            self,
                            sp,
                            q_norm_bf16.ptr,
                            k_norm_bf16.ptr,
                            indexer_q_norm_bf16.ptr,
                            indexer_k_norm_bf16.ptr,
                            qst,
                            s_pos,
                            s_delta,
                            slot_meta_opt,
                            slot_offsets[slot_idx],
                            slot_tokens[slot_idx].len(),
                            false,
                            stream,
                        )?;
                    }
                    run_qsa_out_m(self, sp, o_proj, &sp.layer_ring_out_m[l], m_toks, stream)?;
                }
            }

            stage_mark(self, stream, 5, m_toks);
            run_moe_layer_m(
                self,
                sp,
                layer,
                self.sg_bases_layers[l].ptr,
                true,
                false,
                m_toks,
                None,
                stream,
            )?;

            if self.dflash_model.is_some()
                && !self.active_addons.has_trunk_mods()
                && sp.dflash_aux_m.ptr != 0
                && let Some(ref df_model) = self.dflash_model
                && let Some(tap_idx) = df_model.tap_mode.match_tap(&df_model.cfg.target_layer_ids, l, true)
            {
                let (mut h32, mut h16, mut ap, mut mi, mut si_t, mut di_t, mut mp_i, mut kt_i, mut ti_i) = (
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
                    &mut si_t as *mut _ as *mut c_void,
                    &mut di_t as *mut _ as *mut c_void,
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

        stage_mark(self, stream, 11, m_toks);
        run_hc_read_m(self, sp, &self.model.final_hc, sp.x_m.ptr, m_toks, stream)?;
        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        if self.model.lm_head.ggml != 0 {
            launch_gguf_gemm_m(&self.rt, &self.model.lm_head, sp.x_m.ptr, sp.logits_m.ptr, m_toks, stream)?;
            stage_mark(self, stream, 12, m_toks);
        } else {
        self.rt
            .launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, m_toks, stream)?;
        }
        if self.model.lm_head.ggml != 0 {
        } else if sp.lm_head_ring_m.is_none()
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
        if greedy_only {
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
        }
        Ok(())
    }

    fn populate_cohort_gdn_descs(
        &self,
        slots: &[Option<&mut SessionSlot>],
        slot_tokens: &[&[u32]],
        slot_offsets: &[usize],
        use_meta: bool,
    ) -> Result<(), String> {
        let sp = self.spec.as_ref().ok_or("missing spec state")?;
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let v_heads = cfg.linear_num_value_heads;
        let v_dim = v_heads * cfg.linear_value_head_dim;
        let mut gdn_idx = 0usize;
        for (l, layer) in self.model.layers.iter().enumerate() {
            let Qwen4AttnWeights::Gdn { in_proj_qkv, .. } = &layer.attn else {
                continue;
            };
            let qkv_dim = in_proj_qkv.out_dim;
            let desc_base_idx = gdn_idx * MAX_COHORT_SESSIONS;
            let descs_host = unsafe {
                std::slice::from_raw_parts_mut(
                    (sp.cohort_gdn_descs_uma.host_ptr() as *mut GdnCohortSlotDesc)
                        .add(desc_base_idx),
                    slots.len(),
                )
            };
            for (slot_idx, slot) in slots.iter().enumerate() {
                let (ast, s_pos) = match slot.as_deref() {
                    Some(sl) => (&sl.attn_states[l], sl.pos),
                    None => (&self.attn_states[l], self.pos),
                };
                let AttnState::Gdn(gst) = ast else {
                    return Err("cohort GDN state mismatch".into());
                };
                let off = slot_offsets[slot_idx];
                let m_i = slot_tokens[slot_idx].len();
                let slot_meta_dev = sp.cohort_meta_uma.dev_ptr() + (slot_idx * 32) as u64;
                descs_host[slot_idx] = GdnCohortSlotDesc {
                    raw_qkv_m: sp.qkv_raw_m_layers[gdn_idx].ptr + (off * qkv_dim * 4) as u64,
                    x_m: sp.x_m.ptr + (off * d * 4) as u64,
                    conv_hist_active: gst.conv_hist.ptr,
                    cur_z_m: sp.z_m.ptr + (off * v_dim * 4) as u64,
                    state_active: gst.state.ptr,
                    state_fork: if m_i > 1 { 0u64 } else { gst.state.ptr },
                    pending_bank_base: if m_i > 1 {
                        sp.gdn_pending_fused_layers[gdn_idx].ptr
                            + (off * v_heads * 260 * 4) as u64
                    } else {
                        0u64
                    },
                    out_m: sp.xh_out_m.ptr + (off * v_dim * 2) as u64,
                    step_meta_opt: if use_meta { slot_meta_dev } else { 0u64 },
                    pos0_arg: s_pos as i32,
                    m_arg: m_i as i32,
                    pad: [0i32; 2],
                };
            }
            gdn_idx += 1;
        }
        Ok(())
    }

    fn forward_cohort_core(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        slot_tokens: &[&[u32]],
        greedy_only: bool,
        mtp_drafted: Option<&[bool]>,
    ) -> Result<CohortStepOut, String> {
        if slots.is_empty() || slots.len() != slot_tokens.len() || slots.len() > MAX_COHORT_SESSIONS {
            return Err(format!(
                "invalid cohort slot count slots={} token_slices={}",
                slots.len(),
                slot_tokens.len()
            ));
        }
        let mut slot_offsets = Vec::with_capacity(slots.len());
        let mut flat_tokens = Vec::with_capacity(VERIFY_MAX_M);
        for &stoks in slot_tokens {
            if stoks.is_empty() {
                return Err("cohort slot_tokens slice cannot be empty".into());
            }
            slot_offsets.push(flat_tokens.len());
            flat_tokens.extend_from_slice(stoks);
        }
        let m_toks = flat_tokens.len();
        if m_toks == 0 || m_toks > VERIFY_MAX_M {
            return Err(format!("invalid cohort step total tokens m={m_toks}"));
        }
        if slots.iter().any(|s| s.is_none()) {
            self.flush_pending_mtp_sync()?;
        }
        self.model.wait_all_experts_ready()?;
        self.ensure_spec_state()?;
        let mut max_cap = self.kv_init_cap;
        for (slot, stoks) in slots.iter_mut().zip(slot_tokens.iter()) {
            let need = match slot.as_deref() {
                Some(sl) => sl.pos + stoks.len(),
                None => self.pos + stoks.len(),
            };
            match slot {
                Some(sl) => {
                    let cap = sl.ensure_kv_capacity(&self.rt, &self.model.cfg, self.max_seq, need)?;
                    max_cap = max_cap.max(cap);
                }
                None => {
                    self.ensure_kv_capacity(need)?;
                }
            }
        }
        self.ensure_scores_scratch_for_cap(max_cap)?;
        let use_deferred_gdn = greedy_only
            && self.model.is_all_experts_ready()
            && std::env::var_os("BAREKRNL_NO_COHORT_GRAPH").is_none()
            && std::env::var_os("BAREKRNL_NO_COHORT_DEFER_GDN").is_none();
        let cur_bank = self.spec.as_ref().unwrap().gdn_io_bank & 1;
        let prev_bank = cur_bank ^ 1;
        for slot_idx in 0..slots.len() {
            let (p_n, p_off, p_bank, start_nz) = match slots[slot_idx].as_deref() {
                Some(sl) => (sl.pending_gdn_n, sl.pending_gdn_offset, sl.pending_gdn_bank, false),
                None => {
                    let sp_ref = self.spec.as_ref().unwrap();
                    (
                        sp_ref.pending_gdn_n,
                        sp_ref.pending_gdn_slot_off,
                        sp_ref.gdn_io_bank ^ 1,
                        sp_ref.pending_gdn_start != 0,
                    )
                }
            };
            if p_n > 0
                && (!use_deferred_gdn
                    || should_flush_cohort_pending(
                        p_n,
                        p_off,
                        p_bank,
                        prev_bank,
                        slot_offsets[slot_idx],
                        slot_tokens[slot_idx].len(),
                        greedy_only,
                        start_nz,
                    ))
            {
                self.flush_slot_pending_gdn_commit(slots[slot_idx].as_deref_mut())?;
            }
        }
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let stream = self.rt.stream;

        let tok_slice =
            unsafe { std::slice::from_raw_parts_mut(sp.tokens_m_uma.host_ptr() as *mut i32, m_toks) };
        for (dst, &src) in tok_slice.iter_mut().zip(flat_tokens.iter()) {
            *dst = src as i32;
        }
        let cohort_meta_slice = unsafe {
            std::slice::from_raw_parts_mut(
                sp.cohort_meta_uma.host_ptr() as *mut i32,
                slots.len() * 8,
            )
        };
        for (slot_idx, slot) in slots.iter().enumerate() {
            let (s_pos, s_delta, pn_slot) = match slot.as_deref() {
                Some(sl) => (
                    sl.pos,
                    sl.rope_pos_delta,
                    if use_deferred_gdn { sl.pending_gdn_n } else { 0 },
                ),
                None => (
                    self.pos,
                    self.rope_pos_delta,
                    if use_deferred_gdn { sp.pending_gdn_n } else { 0 },
                ),
            };
            let base = slot_idx * 8;
            cohort_meta_slice[base] = s_pos as i32;
            cohort_meta_slice[base + 1] = slot_tokens[slot_idx].len() as i32;
            cohort_meta_slice[base + 2] = pn_slot as i32;
            cohort_meta_slice[base + 3] = cur_bank as i32;
            cohort_meta_slice[base + 4] = 0;
            cohort_meta_slice[base + 5] = 0;
            cohort_meta_slice[base + 6] = s_delta;
            cohort_meta_slice[base + 7] = 0;
        }

        if let Some(ptbl) = self.model.ple_table() {
            self.uma_ple_ring_stats.record_decode_step();
            let eos = cfg.eos_token_id;
            let ple_host = unsafe {
                std::slice::from_raw_parts_mut(sp.ple_e_m_uma.host_ptr() as *mut f32, m_toks * d)
            };
            let gather_slot = |stoks: &[u32], s_pos: usize, s_hist: &[u32], dst: &mut [f32]| -> Result<(), String> {
                let hlen = s_hist.len();
                for (lm, &u0) in stoks.iter().enumerate() {
                    let u1 = if lm >= 1 {
                        stoks[lm - 1]
                    } else if s_pos == 0 || hlen == 0 {
                        eos
                    } else {
                        s_hist[hlen - 1]
                    };
                    let u2 = if u1 == eos {
                        eos
                    } else if lm >= 2 {
                        stoks[lm - 2]
                    } else if lm == 1 {
                        if s_pos == 0 || hlen == 0 { eos } else { s_hist[hlen - 1] }
                    } else if s_pos < 2 || hlen < 2 {
                        eos
                    } else {
                        s_hist[hlen - 2]
                    };
                    ptbl.gather_token(u0, u1, u2, &mut dst[lm * d..(lm + 1) * d])?;
                }
                Ok(())
            };

            if slots.len() >= 2 && m_toks >= 32 {
                let mut rem = ple_host;
                let mut chunks: Vec<&mut [f32]> = Vec::with_capacity(slots.len());
                for stoks in slot_tokens {
                    let (head, tail) = rem.split_at_mut(stoks.len() * d);
                    chunks.push(head);
                    rem = tail;
                }
                let meta: Vec<(usize, &[u32], &[u32])> = slots
                    .iter()
                    .zip(slot_tokens.iter())
                    .map(|(sl, &stoks)| {
                        let (s_pos, s_hist) = match sl.as_deref() {
                            Some(slot) => (slot.pos, slot.token_history.as_slice()),
                            None => (self.pos, self.token_history.as_slice()),
                        };
                        (s_pos, s_hist, stoks)
                    })
                    .collect();
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(meta.len());
                    for ((s_pos, s_hist, stoks), dst) in meta.into_iter().zip(chunks.into_iter()) {
                        handles.push(scope.spawn(move || gather_slot(stoks, s_pos, s_hist, dst)));
                    }
                    for h in handles {
                        h.join().map_err(|_| "PLE gather thread panicked".to_string())??;
                    }
                    Ok::<(), String>(())
                })?;
            } else {
                let mut off_toks = 0usize;
                for (sl, &stoks) in slots.iter().zip(slot_tokens.iter()) {
                    let (s_pos, s_hist) = match sl.as_deref() {
                        Some(slot) => (slot.pos, slot.token_history.as_slice()),
                        None => (self.pos, self.token_history.as_slice()),
                    };
                    let n = stoks.len();
                    gather_slot(stoks, s_pos, s_hist, &mut ple_host[off_toks * d..(off_toks + n) * d])?;
                    off_toks += n;
                }
            }
        }

        let use_cohort_graph = greedy_only
            && self.model.is_all_experts_ready()
            && std::env::var_os("BAREKRNL_NO_COHORT_GRAPH").is_none();
        if use_cohort_graph && slots.len() > 1 && cohort_gdn_batch_enabled() {
            self.populate_cohort_gdn_descs(slots, slot_tokens, &slot_offsets, use_cohort_graph)?;
        }
        if use_cohort_graph {
            let mut h: u64 = 0xcbf29ce484222325;
            let mut mix = |v: u64| {
                h ^= v;
                h = h.wrapping_mul(0x100000001b3);
            };
            mix(slots.len() as u64);
            if !self.active_addons.lora_active.is_empty() {
                mix(self.active_addons.addon_hash);
                mix(self.lora_tmp_buf.ptr);
            }
            mix(sp.qsa_scores_scratch.ptr);
            mix(sp.qsa_split_scratch.ptr);
            for (slot_idx, slot) in slots.iter().enumerate() {
                let (s_pos, ple_ptr, attns) = match slot.as_deref() {
                    Some(sl) => (sl.pos, sl.ple_hist.ptr, sl.attn_states.as_slice()),
                    None => (self.pos, self.ple_hist.ptr, self.attn_states.as_slice()),
                };
                mix(slot_tokens[slot_idx].len() as u64);
                mix(u64::from(s_pos >= 512));
                mix(ple_ptr);
                for ast in attns {
                    match ast {
                        AttnState::Gdn(g) => {
                            mix(g.state.ptr);
                            mix(g.conv_hist.ptr);
                        }
                        AttnState::Qsa(q) => {
                            mix(q.k_cache.ptr);
                            mix(q.capacity as u64);
                        }
                    }
                }
            }
            let key = GraphKey {
                batch_tokens: m_toks,
                proposal_kind: 0xD0 | u16::from(self.adaptive.enabled),
                kv_seq_bucket: h as usize,
            };
            let exec = {
                let mut cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
                cache.get_or_capture(key, stream, |st| {
                    self.enqueue_cohort_forward_on(
                        slots,
                        slot_tokens,
                        &slot_offsets,
                        m_toks,
                        true,
                        true,
                        st,
                    )
                })?
            };
            let cache = self.rt.graphs.lock().map_err(|_| "graph mutex poisoned")?;
            cache.launch(exec, stream)?;
        } else {
            self.enqueue_cohort_forward_on(
                slots,
                slot_tokens,
                &slot_offsets,
                m_toks,
                greedy_only,
                false,
                stream,
            )?;
        }

        if greedy_only {
            self.rt.sync_stream_fast()?;
            let ids = unsafe {
                std::slice::from_raw_parts(sp.acc_tokens_uma.host_ptr() as *const u32, m_toks)
            };
            let mut di = d as i32;
            let use_rolesplit = self.adaptive.gdn_mode() == GdnStateMode::Bf16
                && std::env::var_os("BAREKRNL_GDN_NO_ROLESPLIT").is_none();
            let (gdn_fused_k, gdn_fused_bx) = match self.adaptive.gdn_mode() {
                GdnStateMode::Bf16 if use_rolesplit => ("gdn_verify_rolesplit_bf16_f32", 256u32),
                GdnStateMode::Bf16 => ("gdn_verify_fused_m_bf16state_f32", 128u32),
                GdnStateMode::F16 => ("gdn_verify_fused_m_f16state_f32", 128u32),
                GdnStateMode::F32 => ("gdn_verify_fused_m_f32", 128u32),
            };
            let mut out_accepted: Vec<Vec<u32>> = Vec::with_capacity(slots.len());
            let mut n_acc_per_slot: Vec<usize> = Vec::with_capacity(slots.len());
            for (i, &stoks) in slot_tokens.iter().enumerate() {
                let off = slot_offsets[i];
                let m_i = stoks.len();
                let mut acc = Vec::with_capacity(m_i);
                acc.push(ids[off]);
                for k in 0..(m_i - 1) {
                    if ids[off + k] == stoks[k + 1] {
                        acc.push(ids[off + k + 1]);
                    } else {
                        break;
                    }
                }
                n_acc_per_slot.push(acc.len());
                out_accepted.push(acc);
            }

            let mut need_commit_sync = false;
            let mut any_deferred = false;
            for (slot_idx, slot) in slots.iter().enumerate() {
                let m_i = slot_tokens[slot_idx].len();
                if m_i <= 1 {
                    continue;
                }
                let off = slot_offsets[slot_idx];
                let n_acc = n_acc_per_slot[slot_idx];
                let (ple_ptr, s_pos) = match slot.as_deref() {
                    Some(sl) => (sl.ple_hist.ptr, sl.pos),
                    None => (self.ple_hist.ptr, self.pos),
                };
                if !cfg.ple_layer_ids.is_empty() && self.model.ple_weights.is_some() {
                    let mut ph = ple_ptr;
                    let mut nm = sp.ple_n_m.ptr + (off * s * d * 4) as u64;
                    let mut wi = (s * d) as i32;
                    let mut p0i = s_pos as i32;
                    let mut nai = n_acc as i32;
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
                let mut cg_idx = 0usize;
                let mut conv_descs: Vec<crate::qwen4_spec::GdnConvCommitDesc> = Vec::with_capacity(self.model.layers.len());
                let mut max_c_dim = 0usize;
                for l in 0..self.model.layers.len() {
                    if let Qwen4AttnWeights::Gdn {
                        in_proj_qkv,
                        in_proj_ab_f16,
                        conv1d_bf16,
                        a_log_bf16,
                        dt_bias_bf16,
                        norm_bf16,
                        ..
                    } = &self.model.layers[l].attn
                    {
                        let ast = match slot.as_deref() {
                            Some(sl) => &sl.attn_states[l],
                            None => &self.attn_states[l],
                        };
                        let AttnState::Gdn(gst) = ast else {
                            return Err("cohort GDN commit state mismatch".into());
                        };
                        let k_heads = cfg.linear_num_key_heads;
                        let v_heads = cfg.linear_num_value_heads;
                        let qkv_dim = in_proj_qkv.out_dim;
                        let rq = sp.qkv_raw_m_layers[cg_idx].ptr + (off * qkv_dim * 4) as u64;
                        let mut ch = gst.conv_hist.ptr;
                        conv_descs.push(crate::qwen4_spec::GdnConvCommitDesc {
                            conv_hist_active: ch,
                            raw_qkv_m: rq,
                            c_dim: qkv_dim as i32,
                            pad: 0,
                        });
                        max_c_dim = max_c_dim.max(qkv_dim);
                        if !use_deferred_gdn {
                            need_commit_sync = true;
                            let mut rq0 = 0u64;
                            let mut xm0 = 0u64;
                            let mut wa = in_proj_ab_f16.ptr;
                            let mut cw = conv1d_bf16.ptr;
                            let mut zp0 = 0u64;
                            let mut osuh0 = 0u64;
                            let mut al = a_log_bf16.ptr;
                            let mut dtb = dt_bias_bf16.ptr;
                            let mut nw = norm_bf16.ptr;
                            let mut s_act = gst.state.ptr;
                            let mut s_fork0 = 0u64;
                            let mut pbank = sp.gdn_pending_fused_layers[cg_idx].ptr
                                + (off * v_heads * 260 * 4) as u64;
                            let mut aout0 = 0u64;
                            let mut step_meta0 = 0u64;
                            let mut khi = k_heads as i32;
                            let mut vhi = v_heads as i32;
                            let mut nai = n_acc as i32;
                            let mut zero_i = 0i32;
                            let mut cbi = (cur_bank ^ 1) as i32;
                            let mut eps = cfg.rms_norm_eps;
                            let mut cf_args = [
                                &mut rq0 as *mut _ as *mut c_void,
                                &mut xm0 as *mut _ as *mut c_void,
                                &mut wa as *mut _ as *mut c_void,
                                &mut ch as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void,
                                &mut zp0 as *mut _ as *mut c_void,
                                &mut osuh0 as *mut _ as *mut c_void,
                                &mut al as *mut _ as *mut c_void,
                                &mut dtb as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void,
                                &mut s_act as *mut _ as *mut c_void,
                                &mut s_fork0 as *mut _ as *mut c_void,
                                &mut pbank as *mut _ as *mut c_void,
                                &mut aout0 as *mut _ as *mut c_void,
                                &mut step_meta0 as *mut _ as *mut c_void,
                                &mut di as *mut _ as *mut c_void,
                                &mut khi as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut zero_i as *mut _ as *mut c_void,
                                &mut nai as *mut _ as *mut c_void,
                                &mut zero_i as *mut _ as *mut c_void,
                                &mut cbi as *mut _ as *mut c_void,
                                &mut zero_i as *mut _ as *mut c_void,
                                &mut zero_i as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                gdn_fused_k,
                                (v_heads as u32, 1, 1),
                                (gdn_fused_bx, 1, 1),
                                0,
                                stream,
                                &mut cf_args,
                            )?;
                        }
                        cg_idx += 1;
                    }
                }
                if !conv_descs.is_empty() {
                    let desc_off = cohort_conv_desc_offset(cur_bank, slot_idx, conv_descs.len());
                    let desc_base = sp
                        .gdn_conv_commit_descs
                        .host_ptr
                        .ok_or("gdn_conv_commit_descs missing host_ptr")?
                        as *mut crate::qwen4_spec::GdnConvCommitDesc;
                    let desc_host = unsafe { desc_base.add(desc_off) };
                    unsafe {
                        std::ptr::copy_nonoverlapping(conv_descs.as_ptr(), desc_host, conv_descs.len());
                    }
                    self.rt.launch_gdn_conv_commit_all(
                        sp.gdn_conv_commit_descs.ptr
                            + (desc_off * std::mem::size_of::<crate::qwen4_spec::GdnConvCommitDesc>()) as u64,
                        conv_descs.len() as i32,
                        max_c_dim,
                        s_pos as i32,
                        n_acc as i32,
                        0,
                        stream,
                    )?;
                }
                if use_deferred_gdn {
                    any_deferred = true;
                }
            }
            if use_deferred_gdn {
                for (slot_idx, slot) in slots.iter_mut().enumerate() {
                    let m_i = slot_tokens[slot_idx].len();
                    let n_acc = n_acc_per_slot[slot_idx];
                    let off = slot_offsets[slot_idx];
                    match slot.as_deref_mut() {
                        Some(sl) => {
                            if m_i > 1 {
                                sl.pending_gdn_n = n_acc;
                                sl.pending_gdn_offset = off;
                                sl.pending_gdn_bank = cur_bank;
                            } else {
                                sl.pending_gdn_n = 0;
                                sl.pending_gdn_offset = 0;
                            }
                        }
                        None => {
                            let sp_mut = self.spec.as_mut().unwrap();
                            if m_i > 1 {
                                sp_mut.pending_gdn_n = n_acc;
                                sp_mut.pending_gdn_start = 0;
                                sp_mut.pending_gdn_slot_off = off;
                                sp_mut.pending_gdn_fused = true;
                            } else {
                                sp_mut.pending_gdn_n = 0;
                                sp_mut.pending_gdn_start = 0;
                                sp_mut.pending_gdn_slot_off = 0;
                            }
                        }
                    }
                }
                if any_deferred {
                    self.spec.as_mut().unwrap().gdn_io_bank = cur_bank ^ 1;
                }
            } else {
                for slot in slots.iter_mut() {
                    match slot.as_deref_mut() {
                        Some(sl) => {
                            sl.pending_gdn_n = 0;
                            sl.pending_gdn_offset = 0;
                        }
                        None => {
                            let sp_mut = self.spec.as_mut().unwrap();
                            sp_mut.pending_gdn_n = 0;
                            sp_mut.pending_gdn_start = 0;
                            sp_mut.pending_gdn_slot_off = 0;
                        }
                    }
                }
                if need_commit_sync {
                    self.rt.sync_stream_fast()?;
                }
            }

            let all_slots_dflash_warm = !self.active_addons.has_trunk_mods()
                && self.dflash_model.is_some()
                && slots.iter().all(|slot| match slot.as_deref() {
                    Some(sl) => sl.dflash_state.as_ref().is_some_and(|st| st.ctx_len > 0),
                    None => self.dflash_state.as_ref().is_some_and(|st| st.ctx_len > 0),
                });
            let skip_mtp_for_dflash =
                all_slots_dflash_warm && !mtp_drafted.is_some_and(|f| f.iter().any(|&b| b));

            if let Some(df_model) = self.dflash_model.as_ref()
                && !self.active_addons.has_trunk_mods()
            {
                let dflash_aux_ptr = self.spec.as_ref().unwrap().dflash_aux_m.ptr;
                let k_taps = df_model.cfg.target_layer_ids.len();
                let rt_ref = &self.rt;
                let primary_pos = self.pos;
                let primary_df = &mut self.dflash_state;
                let mut paired_ingested = false;
                if skip_mtp_for_dflash
                    && std::env::var_os("BAREKRNL_NO_PAIR_INGEST").is_none()
                    && slots.len() == 2
                    && n_acc_per_slot[0] > 0
                    && n_acc_per_slot[1] > 0
                    && n_acc_per_slot[0] + n_acc_per_slot[1] <= 8
                {
                    let n0 = n_acc_per_slot[0];
                    let n1 = n_acc_per_slot[1];
                    let src0_ptr = dflash_aux_ptr + (slot_offsets[0] * k_taps * d * 4) as u64;
                    let src1_ptr = dflash_aux_ptr + (slot_offsets[1] * k_taps * d * 4) as u64;
                    let (head, tail) = slots.split_at_mut(1);
                    let pos0 = head[0].as_deref().map_or(primary_pos, |sl| sl.pos);
                    let pos1 = tail[0].as_deref().map_or(primary_pos, |sl| sl.pos);
                    let pair_dfs = match (head[0].as_deref_mut(), tail[0].as_deref_mut()) {
                        (Some(sl0), Some(sl1)) => (sl0.dflash_state.as_mut(), sl1.dflash_state.as_mut()),
                        (None, Some(sl1)) => (primary_df.as_mut(), sl1.dflash_state.as_mut()),
                        (Some(sl0), None) => (sl0.dflash_state.as_mut(), primary_df.as_mut()),
                        (None, None) => (None, None),
                    };
                    if let (Some(st0), Some(st1)) = pair_dfs
                        && st0.ctx_len > 0
                        && st0.ctx_len <= pos0
                        && st1.ctx_len > 0
                        && st1.ctx_len <= pos1
                    {
                        DFlash2State::ingest_target_context_pair(
                            rt_ref,
                            df_model,
                            st0,
                            src0_ptr,
                            n0,
                            pos0,
                            st1,
                            src1_ptr,
                            n1,
                            pos1,
                            stream,
                        )?;
                        paired_ingested = true;
                    }
                }
                if !paired_ingested {
                    for (slot_idx, slot) in slots.iter_mut().enumerate() {
                        let old_pos = match slot.as_deref() {
                            Some(sl) => sl.pos,
                            None => primary_pos,
                        };
                        let df_opt = match slot.as_deref_mut() {
                            Some(sl) => sl.dflash_state.as_mut(),
                            None => primary_df.as_mut(),
                        };
                        if let Some(df_st) = df_opt {
                            if skip_mtp_for_dflash {
                                if df_st.ctx_len > 0 && df_st.ctx_len <= old_pos {
                                    let off = slot_offsets[slot_idx];
                                    let n_acc = n_acc_per_slot[slot_idx];
                                    let src_ptr = dflash_aux_ptr + (off * k_taps * d * 4) as u64;
                                    df_st.copy_aux_from_ptr(rt_ref, df_model, src_ptr, n_acc, stream)?;
                                    df_st.ingest_target_context(rt_ref, df_model, n_acc, old_pos, stream)?;
                                }
                            } else if df_st.ctx_len > 0 {
                                df_st.reset();
                            }
                        }
                    }
                }
            }

            let no_conc_mtp_draft =
                slots.len() >= 2 && !mtp_drafted.is_some_and(|f| f.iter().any(|&b| b));
            if self.model.mtp.is_some() && !skip_mtp_for_dflash && !no_conc_mtp_draft {
                let row_bytes = s * d * 4;
                let hm_ptr = self.spec.as_ref().unwrap().h_m.ptr;
                let pending_h_ptr = self.spec.as_ref().unwrap().mtp_pending_h_buf.ptr;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            pending_h_ptr as *mut c_void,
                            hm_ptr as *const c_void,
                            m_toks * row_bytes,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "save cohort h_m -> mtp_pending_h_buf",
                )?;
                let slot_infos: Vec<(usize, usize, usize, bool, bool)> = (0..slots.len())
                    .map(|slot_idx| {
                        let off = slot_offsets[slot_idx];
                        let n_acc = n_acc_per_slot[slot_idx];
                        let stoks = slot_tokens[slot_idx];
                        let (old_pos, warmed_pos) = match slots[slot_idx].as_deref() {
                            Some(sl) => (sl.pos, sl.mtp_warmed_pos),
                            None => (self.pos, self.spec.as_ref().unwrap().mtp_warmed_pos),
                        };
                        let was_warm = warmed_pos == old_pos && old_pos > 0;
                        let did_step0 = mtp_drafted.is_some_and(|f| f[slot_idx]) && stoks.len() > 1;
                        (off, n_acc, old_pos, was_warm, did_step0)
                    })
                    .collect();

                let mut sync_segs: Vec<(usize, u64, Vec<u32>, usize)> = Vec::with_capacity(slots.len() * 2);
                for (slot_idx, &(off, n_acc, old_pos, was_warm, did_step0)) in slot_infos.iter().enumerate() {
                    if !was_warm {
                        continue;
                    }
                    let stoks = slot_tokens[slot_idx];
                    let acc = &out_accepted[slot_idx];
                    let slot_h_ptr = match slots[slot_idx].as_deref() {
                        Some(sl) => sl.mtp_h_trunk_last.as_ref().unwrap().ptr,
                        None => self.spec.as_ref().unwrap().mtp_h_trunk_last.ptr,
                    };
                    if !did_step0 {
                        sync_segs.push((slot_idx, slot_h_ptr, vec![stoks[0]], old_pos - 1));
                    }
                    if n_acc >= 2 {
                        let src_h = pending_h_ptr + (off * row_bytes) as u64;
                        sync_segs.push((slot_idx, src_h, acc[..n_acc - 1].to_vec(), old_pos));
                    }
                }
                let did_mtp_sync = !sync_segs.is_empty();
                if did_mtp_sync {
                    self.sync_cohort_mtp_batch(slots, &sync_segs)?;
                }
                for (slot_idx, &(off, n_acc, _old_pos, was_warm, _did_step0)) in slot_infos.iter().enumerate() {
                    if !was_warm {
                        continue;
                    }
                    let slot_h_ptr = match slots[slot_idx].as_deref() {
                        Some(sl) => sl.mtp_h_trunk_last.as_ref().unwrap().ptr,
                        None => self.spec.as_ref().unwrap().mtp_h_trunk_last.ptr,
                    };
                    let new_last_h = pending_h_ptr + ((off + n_acc - 1) * row_bytes) as u64;
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                slot_h_ptr as *mut c_void,
                                new_last_h as *const c_void,
                                row_bytes,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "update cohort mtp_h_trunk_last",
                    )?;
                }
                if did_mtp_sync && std::env::var_os("BAREKRNL_SYNC_AFTER_COHORT_MTP").is_some() {
                    self.rt.sync_stream_fast()?;
                }
                for (slot_idx, &(_, n_acc, old_pos, was_warm, _)) in slot_infos.iter().enumerate() {
                    if !was_warm {
                        continue;
                    }
                    let new_pos = old_pos + n_acc;
                    match slots[slot_idx].as_deref_mut() {
                        Some(sl) => {
                            sl.mtp_pos = new_pos - 1;
                            sl.mtp_warmed_pos = new_pos;
                        }
                        None => {
                            if let Some(ref mut sp_mut) = self.spec {
                                sp_mut.mtp_pos = new_pos - 1;
                                sp_mut.mtp_warmed_pos = new_pos;
                            }
                        }
                    }
                }
            } else if skip_mtp_for_dflash {
                for slot in slots.iter_mut() {
                    match slot.as_deref_mut() {
                        Some(sl) => sl.mtp_warmed_pos = usize::MAX,
                        None => {
                            if let Some(ref mut sp_mut) = self.spec {
                                sp_mut.mtp_warmed_pos = usize::MAX;
                            }
                        }
                    }
                }
            }

            for ((slot, &stoks), &n_acc) in slots
                .iter_mut()
                .zip(slot_tokens.iter())
                .zip(n_acc_per_slot.iter())
            {
                match slot {
                    Some(s) => {
                        s.resident_tokens.truncate(s.pos);
                        s.resident_tokens.extend_from_slice(&stoks[..n_acc]);
                        s.pos += n_acc;
                        s.token_history.extend_from_slice(&stoks[..n_acc]);
                    }
                    None => {
                        self.resident_tokens.truncate(self.pos);
                        self.resident_tokens.extend_from_slice(&stoks[..n_acc]);
                        self.pos += n_acc;
                        self.token_history.extend_from_slice(&stoks[..n_acc]);
                    }
                }
            }
            return Ok(CohortStepOut::GreedyAccepted(out_accepted));
        }

        self.rt.sync_stream_fast()?;

        for (slot, &stoks) in slots.iter_mut().zip(slot_tokens.iter()) {
            match slot {
                Some(s) => {
                    s.resident_tokens.truncate(s.pos);
                    s.resident_tokens.push(stoks[0]);
                    s.pos += 1;
                    s.token_history.push(stoks[0]);
                }
                None => {
                    self.resident_tokens.truncate(self.pos);
                    self.resident_tokens.push(stoks[0]);
                    self.pos += 1;
                    self.token_history.push(stoks[0]);
                }
            }
        }

        let vocab = cfg.vocab_size;
        let mut raw = vec![0u8; m_toks * vocab * 4];
        self.rt.api.check(
            unsafe {
                (self.rt.api.hip_memcpy)(
                    raw.as_mut_ptr() as *mut c_void,
                    sp.logits_m.ptr as *const c_void,
                    raw.len(),
                    barekrnl_amd::hip_ffi::HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "download cohort logits_m",
        )?;
        let mut out = Vec::with_capacity(m_toks);
        for m in 0..m_toks {
            let slice = &raw[m * vocab * 4..(m + 1) * vocab * 4];
            let v: Vec<f32> = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            out.push(v);
        }
        Ok(CohortStepOut::Logits(out))
    }
}

pub struct TokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

pub enum CohortEvent {
    Delta(Vec<u8>),
    Logprob(TokenLogprob),
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_prefix_tokens: usize,
        finish_reason: &'static str,
        ttft_ms: f64,
        decode_tok_s: f64,
    },
    Error(String),
}

/// Context a request can reach: its prompt plus every token it may generate.
fn request_ctx(req: &CohortRequest) -> usize {
    req.prompt_tokens.len().saturating_add(req.max_tokens)
}

/// How many requests may exceed the short context at once (`BAREKRNL_LONG_STREAMS`,
/// default: every stream). Never below 1, so a long request is always admissible when idle.
pub fn long_streams_from_env(max_sessions: usize) -> usize {
    std::env::var("BAREKRNL_LONG_STREAMS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(max_sessions)
        .clamp(1, max_sessions.max(1))
}

/// Queue index of the first request that may start now. Short requests always may; a long one
/// only while fewer than `long_streams` long requests are running. This bounds worst-case KV
/// memory to `long_streams * max_ctx + (streams - long_streams) * short_ctx` tokens.
fn next_admissible(
    mut queued_ctx: impl Iterator<Item = usize>,
    long_active: usize,
    long_streams: usize,
    short_ctx: usize,
) -> Option<usize> {
    queued_ctx.position(|ctx| ctx <= short_ctx || long_active < long_streams)
}

pub struct CohortRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub json_schema: Option<serde_json::Value>,
    pub stop_sequences: Vec<String>,
    pub enable_thinking: bool,
    pub thinking_budget: Option<usize>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub addon_plan: ActiveAddonPlan,
    pub mm: Option<MultimodalPrefillInput>,
}

pub struct CohortStream {
    pub rx: tokio_mpsc::Receiver<CohortEvent>,
    cancel_flag: Arc<AtomicBool>,
}

impl Drop for CohortStream {
    fn drop(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
    }
}

struct CohortSubmit {
    req: CohortRequest,
    tx: tokio_mpsc::Sender<CohortEvent>,
    cancel: Arc<AtomicBool>,
}

struct ActiveJob {
    req: CohortRequest,
    tx: tokio_mpsc::Sender<CohortEvent>,
    cancel: Arc<AtomicBool>,
    slot: Option<SessionSlot>,
    slot_in_session: bool,
    prefill_cursor: usize,
    prefill_done: bool,
    cached_prefix: usize,
    ttft_ms: f64,
    t_start: Instant,
    t_decode0: Option<Instant>,
    generated: Vec<u32>,
    sent_bytes: usize,
    last_tok: u32,
    grammar: Option<GrammarSession>,
    ssd: SsdL3Drafter,
    drafter_router: AdaptiveDrafterRouter,
    in_thinking: bool,
    thinking_tokens_used: usize,
    solo_steps: u32,
    solo_df_steps: u32,
    solo_mtp_steps: u32,
    solo_acc_toks: usize,
    solo_draft_ms: f64,
    solo_vf_ms: f64,
    solo_sync_ms: f64,
    finish_reason: Option<&'static str>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ActiveDrafterKind {
    DFlash,
    Mtp,
}

#[derive(Clone, Copy, Debug)]
struct RegimeDrafterStats {
    dflash_tps_ewma: f32,
    dflash_al_ewma: f32,
    mtp_tps_ewma: f32,
    dflash_calls: u32,
    mtp_calls: u32,
    step: u32,
}

impl Default for RegimeDrafterStats {
    fn default() -> Self {
        Self {
            dflash_tps_ewma: 0.0,
            dflash_al_ewma: 0.0,
            mtp_tps_ewma: 0.0,
            dflash_calls: 0,
            mtp_calls: 0,
            step: 0,
        }
    }
}

/// Online EWMA router picking `DFlash2` vs native `MTP` independently per thinking regime.
struct AdaptiveDrafterRouter {
    regimes: [RegimeDrafterStats; 2],
}

impl AdaptiveDrafterRouter {
    fn new() -> Self {
        Self {
            regimes: [RegimeDrafterStats::default(); 2],
        }
    }

    #[inline]
    fn idx(in_thinking: bool) -> usize {
        if in_thinking { 0 } else { 1 }
    }

    fn choose(&mut self, in_thinking: bool, mtp_ready: bool) -> ActiveDrafterKind {
        let r = &mut self.regimes[Self::idx(in_thinking)];
        r.step = r.step.wrapping_add(1);
        let min_df_calls = 4;
        if r.dflash_calls < min_df_calls {
            return ActiveDrafterKind::DFlash;
        }
        let mtp_probe_al = 1.15f32;
        if r.dflash_al_ewma < mtp_probe_al && mtp_ready && r.mtp_calls == 0 {
            return ActiveDrafterKind::Mtp;
        }
        if r.mtp_calls == 0 || r.dflash_tps_ewma >= r.mtp_tps_ewma || !mtp_ready {
            ActiveDrafterKind::DFlash
        } else if r.step.is_multiple_of(12) {
            // DFlash auxiliary state is maintained on every verify commit, so probing DFlash is zero-cost.
            ActiveDrafterKind::DFlash
        } else {
            ActiveDrafterKind::Mtp
        }
    }

    #[inline]
    fn dflash_draft_k(&self, in_thinking: bool, cap: usize) -> usize {
        let r = &self.regimes[Self::idx(in_thinking)];
        if !in_thinking {
            if let Some(ov) = std::env::var("BAREKRNL_PROSE_K")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&v| (1..=7).contains(&v))
            {
                return cap.min(ov);
            }
            if r.dflash_calls >= 2 && r.dflash_al_ewma >= 3.85 {
                cap
            } else if r.dflash_calls >= 2 && r.dflash_al_ewma >= 3.15 {
                cap.min(5)
            } else {
                cap.min(3)
            }
        } else if r.dflash_calls < 2 {
            cap.min(6)
        } else if r.dflash_al_ewma >= 3.4 {
            cap
        } else if r.dflash_al_ewma >= 2.5 {
            cap.min(6)
        } else {
            cap.min(4)
        }
    }

    #[inline]
    fn should_sync_mtp(
        &self,
        in_thinking: bool,
        drafted: Option<ActiveDrafterKind>,
        dflash_ready: bool,
        _multi_active: bool,
    ) -> bool {
        if !dflash_ready || drafted == Some(ActiveDrafterKind::Mtp) {
            return true;
        }
        let r = &self.regimes[Self::idx(in_thinking)];
        let min_df_calls = 4;
        let mtp_probe_al = 1.15f32;
        if drafted == Some(ActiveDrafterKind::DFlash) {
            return r.dflash_calls >= min_df_calls
                && r.dflash_al_ewma < mtp_probe_al
                && (r.mtp_calls == 0 || r.dflash_tps_ewma < 1.15 * r.mtp_tps_ewma);
        }
        r.dflash_calls >= min_df_calls && r.dflash_al_ewma < mtp_probe_al
    }

    fn observe(&mut self, in_thinking: bool, kind: ActiveDrafterKind, accepted: usize, step_ms: f32) {
        if accepted == 0 || !step_ms.is_finite() || step_ms <= 0.0 {
            return;
        }
        let tps = (accepted as f32) / step_ms;
        let r = &mut self.regimes[Self::idx(in_thinking)];
        match kind {
            ActiveDrafterKind::DFlash => {
                r.dflash_tps_ewma = if r.dflash_calls == 0 {
                    tps
                } else {
                    0.75 * r.dflash_tps_ewma + 0.25 * tps
                };
                r.dflash_al_ewma = if r.dflash_calls == 0 {
                    accepted as f32
                } else {
                    0.70 * r.dflash_al_ewma + 0.30 * (accepted as f32)
                };
                r.dflash_calls = r.dflash_calls.saturating_add(1);
            }
            ActiveDrafterKind::Mtp => {
                r.mtp_tps_ewma = if r.mtp_calls == 0 {
                    tps
                } else {
                    0.75 * r.mtp_tps_ewma + 0.25 * tps
                };
                r.mtp_calls = r.mtp_calls.saturating_add(1);
            }
        }
    }
}

impl ActiveJob {
    #[inline]
    fn thinking_remaining(&self) -> Option<usize> {
        if self.in_thinking {
            self.req
                .thinking_budget
                .map(|b| b.saturating_sub(self.thinking_tokens_used))
        } else {
            None
        }
    }

    fn is_greedy_no_grammar(&self) -> bool {
        self.req.sampling.temperature <= 0.0
            && (self.req.sampling.repetition_penalty - 1.0).abs() <= 1e-6
            && self.req.sampling.frequency_penalty.abs() <= 1e-6
            && self.req.sampling.presence_penalty.abs() <= 1e-6
            && self.req.sampling.logit_bias.is_empty()
            && self.grammar.is_none()
            && self.req.stop_sequences.is_empty()
            && !self.req.logprobs
            && self.thinking_remaining().is_none_or(|rem| rem > 1)
    }
}

#[inline]
fn record_generated_token(
    job: &mut ActiveJob,
    t: u32,
    think_close_id: Option<u32>,
    eos_ids: &[u32],
) -> bool {
    job.last_tok = t;
    if think_close_id == Some(t) {
        job.in_thinking = false;
    } else if job.in_thinking {
        job.thinking_tokens_used += 1;
    }
    if eos_ids.contains(&t) {
        job.finish_reason = Some("stop");
        return false;
    }
    job.generated.push(t);
    job.ssd.ingest(&[t]);
    true
}

fn sample_job_logits(
    job: &mut ActiveJob,
    logits: &[f32],
    history: &[u32],
    step_counter: u64,
    think_close_id: Option<u32>,
) -> u32 {
    let top_lp_n = if job.req.logprobs {
        job.req.top_logprobs.clamp(1, 20)
    } else {
        0
    };
    let mask = job.grammar.as_mut().and_then(|g| g.next_mask().ok());
    let mut out = canonical_sample(
        logits,
        history,
        &job.req.sampling,
        mask.as_ref(),
        step_counter,
        top_lp_n,
    );
    if job.thinking_remaining() == Some(0)
        && let Some(close_id) = think_close_id
    {
        out.token_id = close_id;
    }
    if let Some(ref mut g) = job.grammar {
        let _ = g.commit_token(out.token_id);
    }
    if job.req.logprobs {
        let _ = job.tx.blocking_send(CohortEvent::Logprob(TokenLogprob {
            token_id: out.token_id,
            logprob: out.logprob,
            top_logprobs: out.top_logprobs,
        }));
    }
    out.token_id
}

fn emit_utf8_delta(job: &mut ActiveJob, tok: &Tokenizer, flush: bool) {
    let decoded = tok.decode(&job.generated);
    let clean_end = if !flush && decoded.ends_with('\u{FFFD}') {
        decoded
            .rfind(|c| c != '\u{FFFD}')
            .map_or(0, |i| i + decoded[i..].chars().next().map_or(0, |c| c.len_utf8()))
    } else {
        decoded.len()
    };

    if !job.req.stop_sequences.is_empty() && clean_end > job.sent_bytes {
        let unsent = &decoded[job.sent_bytes..clean_end];
        let mut cut: Option<usize> = None;
        for stop in &job.req.stop_sequences {
            if !stop.is_empty()
                && let Some(pos) = unsent.find(stop)
            {
                cut = Some(cut.map_or(pos, |c| c.min(pos)));
            }
        }
        if let Some(rel) = cut {
            if rel > 0 {
                let _ = job
                    .tx
                    .blocking_send(CohortEvent::Delta(unsent.as_bytes()[..rel].to_vec()));
            }
            job.sent_bytes += rel;
            job.finish_reason = Some("stop");
            return;
        }
    }

    if clean_end > job.sent_bytes {
        let _ = job.tx.blocking_send(CohortEvent::Delta(
            decoded.as_bytes()[job.sent_bytes..clean_end].to_vec(),
        ));
        job.sent_bytes = clean_end;
    }
}

fn release_job_slot(
    job: &mut ActiveJob,
    pool: &mut Vec<SessionSlot>,
    session: &mut Qwen4Session,
    radix: &mut HybridRadixCache,
    capture_ckpt: bool,
) -> bool {
    let mut reset_session = false;
    if job.slot_in_session {
        let _ = session.flush_pending_gdn_commit();
        let _ = session.flush_pending_mtp_sync();
        let should_capture = capture_ckpt
            && job.req.addon_plan.loop_active.is_none()
            && !job.req.prompt_tokens.is_empty()
            && session.pos >= RADIX_CKPT_STRIDE
            && job.generated.len() > 16;
        if should_capture && let Ok(ckpt) = session.capture_hybrid_checkpoint() {
            radix.insert_checkpoint_for(job.req.addon_plan.addon_hash, &session.token_history, ckpt);
        }
        let _ = session.set_active_addons(ActiveAddonPlan::default());
        // Keep session resident tokens and KV cache warm across normal solo completions so
        // `restore_hybrid_checkpoint` hits `resident_match`; only reset eagerly on error.
        if !capture_ckpt {
            let _ = session.reset_state();
            reset_session = true;
        }
        job.slot_in_session = false;
    } else if let Some(mut s) = job.slot.take() {
        let _ = s.reset(session.rt.stream);
        let _ = s.shrink_to_init(session);
        pool.push(s);
    }
    reset_session
}

fn finish_job(
    job: &mut ActiveJob,
    pool: &mut Vec<SessionSlot>,
    session: &mut Qwen4Session,
    radix: &mut HybridRadixCache,
    tok: &Tokenizer,
    total_reqs: &AtomicU64,
    total_toks: &AtomicU64,
) -> bool {
    emit_utf8_delta(job, tok, true);
    let reason = job.finish_reason.unwrap_or("stop");
    let dec_s = job
        .t_decode0
        .map_or(0.0, |t| t.elapsed().as_secs_f64())
        .max(1e-6);
    let n_gen = job.generated.len();
    let tps = if n_gen > 1 {
        ((n_gen - 1) as f64) / dec_s
    } else {
        0.0
    };
    let req_idx = total_reqs.fetch_add(1, Ordering::Relaxed) + 1;
    total_toks.fetch_add(n_gen as u64, Ordering::Relaxed);
    if req_idx <= 3 && std::env::var_os("BAREKRNL_COHORT_TIMING").is_some() {
        eprintln!(
            "[cohort-timing] req={} plen={} cached={} gen={} ttft_ms={:.2} decode_ms={:.2} tok_s={:.2} mtp_loaded={}",
            req_idx,
            job.req.prompt_tokens.len(),
            job.cached_prefix,
            n_gen,
            job.ttft_ms,
            dec_s * 1e3,
            tps,
            session.model.mtp.is_some(),
        );
    }
    if job.solo_steps > 0 && std::env::var_os("BAREKRNL_COHORT_TIMING").is_some() {
        let acc = (job.solo_acc_toks as f64) / (job.solo_steps as f64);
        eprintln!(
            "[solo-summary] req={} plen={} gen={} ttft={:.1}ms dec={:.1}ms tok_s={:.2} steps={} df={} mtp={} acc={:.2} draft={:.1}ms vf={:.1}ms sync={:.1}ms",
            req_idx,
            job.req.prompt_tokens.len(),
            n_gen,
            job.ttft_ms,
            dec_s * 1e3,
            tps,
            job.solo_steps,
            job.solo_df_steps,
            job.solo_mtp_steps,
            acc,
            job.solo_draft_ms,
            job.solo_vf_ms,
            job.solo_sync_ms,
        );
    }
    let _ = job.tx.blocking_send(CohortEvent::Done {
        prompt_tokens: job.req.prompt_tokens.len(),
        completion_tokens: n_gen,
        cached_prefix_tokens: job.cached_prefix,
        finish_reason: reason,
        ttft_ms: job.ttft_ms,
        decode_tok_s: tps,
    });
    release_job_slot(job, pool, session, radix, true)
}

fn ensure_idx_in_session(
    active: &mut [ActiveJob],
    pool: &mut Vec<SessionSlot>,
    target_idx: usize,
    session: &mut Qwen4Session,
) -> Result<(), String> {
    if active[target_idx].slot_in_session {
        return Ok(());
    }
    session.flush_pending_gdn_commit()?;
    session.flush_pending_mtp_sync()?;
    session.flush_slot_pending_gdn_commit(active[target_idx].slot.as_mut())?;
    let _ = session.ensure_spec_state();
    let mut s = active[target_idx]
        .slot
        .take()
        .ok_or("target cohort slot missing")?;
    s.swap_with_session(session);
    active[target_idx].slot_in_session = true;
    if let Some(prev_idx) = active
        .iter()
        .enumerate()
        .position(|(i, j)| i != target_idx && j.slot_in_session)
    {
        active[prev_idx].slot = Some(s);
        active[prev_idx].slot_in_session = false;
    } else {
        let _ = s.reset(session.rt.stream);
        let _ = s.shrink_to_init(session);
        pool.push(s);
    }
    Ok(())
}

/// Lock-free continuous batching & chunked-prefill interleaving scheduler over a single GPU `Qwen4Session`.
pub struct CohortScheduler {
    submit_tx: SyncSender<CohortSubmit>,
    pub max_sessions: usize,
    active_sessions: Arc<AtomicU64>,
    queued_sessions: Arc<AtomicU64>,
    total_requests: Arc<AtomicU64>,
    total_tokens: Arc<AtomicU64>,
    addons: Option<Arc<RwLock<AddonRegistry>>>,
    invalidate_epoch: Arc<AtomicU64>,
    dflash_meta: Option<(usize, &'static str)>,
    dflash_calls: Arc<AtomicU64>,
    dflash_accepted_tokens: Arc<AtomicU64>,
    ple_ring_stats: Arc<crate::uma_ple_ring::UmaPleRingStats>,
    worker: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// The worker owns every GPU buffer. If the process exits while the worker is still freeing
/// them, the GPU runtime's exit handlers run under it and the process crashes at stop. So the
/// scheduler closes the queue and waits for the worker before it goes away.
impl Drop for CohortScheduler {
    fn drop(&mut self) {
        let (closed, _) = mpsc::sync_channel(0);
        drop(std::mem::replace(&mut self.submit_tx, closed));
        if let Some(h) = self.worker.lock().ok().and_then(|mut w| w.take()) {
            let _ = h.join();
        }
    }
}

impl CohortScheduler {
    pub fn addons(&self) -> Option<&Arc<RwLock<AddonRegistry>>> {
        self.addons.as_ref()
    }

    pub fn ple_ring_stats(&self) -> Arc<crate::uma_ple_ring::UmaPleRingStats> {
        self.ple_ring_stats.clone()
    }

    pub fn invalidate_caches(&self) {
        self.invalidate_epoch.fetch_add(1, Ordering::Release);
    }
    pub fn spawn(
        session: Qwen4Session,
        tokenizer: Arc<Tokenizer>,
        spec_mode: Option<String>,
        max_sessions: usize,
    ) -> Arc<Self> {
        Self::spawn_with_cache_budget(session, tokenizer, spec_mode, max_sessions, 2048)
    }

    pub fn spawn_with_cache_budget(
        session: Qwen4Session,
        tokenizer: Arc<Tokenizer>,
        spec_mode: Option<String>,
        max_sessions: usize,
        prefix_cache_mib: usize,
    ) -> Arc<Self> {
        let max_s = max_sessions.clamp(1, MAX_COHORT_SESSIONS);
        let (submit_tx, submit_rx) = mpsc::sync_channel::<CohortSubmit>(64);
        let active_sessions = Arc::new(AtomicU64::new(0));
        let queued_sessions = Arc::new(AtomicU64::new(0));
        let total_requests = Arc::new(AtomicU64::new(0));
        let total_tokens = Arc::new(AtomicU64::new(0));
        let addons = session.addons.clone();
        let ple_ring_stats = session.uma_ple_ring_stats.clone();
        let invalidate_epoch = Arc::new(AtomicU64::new(0));
        let dflash_meta = session
            .dflash_model
            .as_ref()
            .map(|m| (m.cfg.block_size, m.tap_mode.as_str()));
        let dflash_calls = Arc::new(AtomicU64::new(0));
        let dflash_accepted_tokens = Arc::new(AtomicU64::new(0));

        let a_cnt = active_sessions.clone();
        let q_cnt = queued_sessions.clone();
        let tr_cnt = total_requests.clone();
        let tt_cnt = total_tokens.clone();
        let inv_ep = invalidate_epoch.clone();
        let df_calls = dflash_calls.clone();
        let df_acc = dflash_accepted_tokens.clone();

        struct SendSession(Qwen4Session);
        // Safety: Qwen4Session owns HIP device buffers/streams and is moved exclusively
        // into the dedicated single-owner GPU worker thread.
        unsafe impl Send for SendSession {}
        impl SendSession {
            fn into_inner(self) -> Qwen4Session {
                self.0
            }
        }
        let send_session = SendSession(session);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);

        let worker = std::thread::Builder::new()
            .name("qwen4-cohort-gpu".into())
            .spawn(move || {
                let mut sess = send_session.into_inner();
                let warm_res = if std::env::var_os("BAREKRNL_SKIP_WARMUP").is_none() {
                    let tw0 = Instant::now();
                    let r = sess.warmup_graphs();
                    if r.is_ok() {
                        eprintln!("[barekrnl] warmed HIP graphs on worker thread in {:.2}s", tw0.elapsed().as_secs_f64());
                    }
                    r
                } else {
                    Ok(())
                };
                if let Err(e) = &warm_res {
                    eprintln!("[barekrnl] worker warmup failed: {e}");
                }
                let _ = ready_tx.send(warm_res);
                Self::worker_loop(
                    &mut sess,
                    &tokenizer,
                    spec_mode.as_deref().unwrap_or("auto"),
                    max_s,
                    prefix_cache_mib,
                    submit_rx,
                    a_cnt,
                    q_cnt,
                    tr_cnt,
                    tt_cnt,
                    inv_ep,
                    df_calls,
                    df_acc,
                );
            })
            .expect("spawn qwen4 cohort worker thread");

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => eprintln!("[barekrnl] continuing after worker warmup warning: {e}"),
            Err(e) => eprintln!("[barekrnl] worker warmup channel closed: {e}"),
        }

        Arc::new(Self {
            submit_tx,
            max_sessions: max_s,
            active_sessions,
            queued_sessions,
            total_requests,
            total_tokens,
            addons: Some(addons),
            invalidate_epoch,
            dflash_meta,
            dflash_calls,
            dflash_accepted_tokens,
            ple_ring_stats,
            worker: std::sync::Mutex::new(Some(worker)),
        })
    }

    /// Spawn a continuous-batching cohort scheduler backed by a Strata v3 `Edge0Session`.
    pub fn spawn_edge0(
        mut session: crate::edge0_runner::Edge0Session,
        tokenizer: Arc<Tokenizer>,
        max_sessions: usize,
    ) -> Arc<Self> {
        let max_s = max_sessions.clamp(1, MAX_COHORT_SESSIONS);
        let (submit_tx, submit_rx) = mpsc::sync_channel::<CohortSubmit>(64);
        let active_sessions = Arc::new(AtomicU64::new(0));
        let queued_sessions = Arc::new(AtomicU64::new(0));
        let total_requests = Arc::new(AtomicU64::new(0));
        let total_tokens = Arc::new(AtomicU64::new(0));

        let a_cnt = active_sessions.clone();
        let q_cnt = queued_sessions.clone();
        let tr_cnt = total_requests.clone();
        let tt_cnt = total_tokens.clone();
        let dflash_calls = Arc::new(AtomicU64::new(0));
        let dflash_accepted_tokens = Arc::new(AtomicU64::new(0));

        let worker = std::thread::Builder::new()
            .name("edge0-cohort-gpu".into())
            .spawn(move || {
                struct Edge0Job {
                    req: CohortRequest,
                    tx: tokio_mpsc::Sender<CohortEvent>,
                    cancel: Arc<AtomicBool>,
                    slot: crate::edge0_runner::Edge0Slot,
                    prefill_cursor: usize,
                    prefill_done: bool,
                    ttft_ms: f64,
                    t_start: Instant,
                    t_decode0: Option<Instant>,
                    generated: Vec<u32>,
                    sent_bytes: usize,
                    last_tok: u32,
                    finish_reason: Option<&'static str>,
                }

                let mut slot_pool: Vec<crate::edge0_runner::Edge0Slot> = Vec::new();
                let mut active: Vec<Edge0Job> = Vec::new();
                let mut pending: VecDeque<CohortSubmit> = VecDeque::new();
                let eos = session.model.cfg.eos_token_id;
                let mut eos_ids = tokenizer.eos_ids.clone();
                if !eos_ids.contains(&eos) {
                    eos_ids.push(eos);
                }

                loop {
                    while let Ok(sub) = submit_rx.try_recv() {
                        q_cnt.fetch_sub(1, Ordering::Relaxed);
                        pending.push_back(sub);
                    }
                    if active.is_empty() && pending.is_empty() {
                        match submit_rx.recv() {
                            Ok(sub) => {
                                q_cnt.fetch_sub(1, Ordering::Relaxed);
                                pending.push_back(sub);
                            }
                            Err(_) => break,
                        }
                    }
                    while active.len() < max_s {
                        let Some(sub) = pending.pop_front() else {
                            break;
                        };
                        if sub.cancel.load(Ordering::Acquire) {
                            continue;
                        }
                        let mut slot = match slot_pool.pop() {
                            Some(s) => s,
                            None => match crate::edge0_runner::Edge0Slot::alloc(&session.model, session.max_seq) {
                                Ok(s) => s,
                                Err(e) => {
                                    let _ = sub.tx.blocking_send(CohortEvent::Error(e));
                                    continue;
                                }
                            },
                        };
                        if let Err(e) = slot.reset() {
                            let _ = sub.tx.blocking_send(CohortEvent::Error(e));
                            slot_pool.push(slot);
                            continue;
                        }
                        active.push(Edge0Job {
                            req: sub.req,
                            tx: sub.tx,
                            cancel: sub.cancel,
                            slot,
                            prefill_cursor: 0,
                            prefill_done: false,
                            ttft_ms: 0.0,
                            t_start: Instant::now(),
                            t_decode0: None,
                            generated: Vec::new(),
                            sent_bytes: 0,
                            last_tok: eos,
                            finish_reason: None,
                        });
                    }
                    a_cnt.store(active.len() as u64, Ordering::Relaxed);

                    let mut idx = 0;
                    while idx < active.len() {
                        if active[idx].cancel.load(Ordering::Acquire) || active[idx].finish_reason.is_some() {
                            let mut job = active.swap_remove(idx);
                            let _ = job.slot.reset();
                            slot_pool.push(job.slot);
                            let decoded = tokenizer.decode(&job.generated);
                            if decoded.len() > job.sent_bytes {
                                let _ = job.tx.blocking_send(CohortEvent::Delta(
                                    decoded.as_bytes()[job.sent_bytes..].to_vec(),
                                ));
                            }
                            let dec_s = job.t_decode0.map_or(0.0, |t| t.elapsed().as_secs_f64()).max(1e-6);
                            let n_gen = job.generated.len();
                            let tps = if n_gen > 1 { ((n_gen - 1) as f64) / dec_s } else { 0.0 };
                            tr_cnt.fetch_add(1, Ordering::Relaxed);
                            tt_cnt.fetch_add(n_gen as u64, Ordering::Relaxed);
                            let _ = job.tx.blocking_send(CohortEvent::Done {
                                prompt_tokens: job.req.prompt_tokens.len(),
                                completion_tokens: n_gen,
                                cached_prefix_tokens: 0,
                                finish_reason: job.finish_reason.unwrap_or("stop"),
                                ttft_ms: job.ttft_ms,
                                decode_tok_s: tps,
                            });
                        } else {
                            idx += 1;
                        }
                    }
                    a_cnt.store(active.len() as u64, Ordering::Relaxed);
                    if active.is_empty() {
                        continue;
                    }

                    // Interleave 16-token prefill slices and 1-token decode steps across all active slots.
                    for job in &mut active {
                        if job.cancel.load(Ordering::Acquire) || job.finish_reason.is_some() {
                            continue;
                        }
                        if !job.prefill_done {
                            let end = (job.prefill_cursor + 16).min(job.req.prompt_tokens.len());
                            let mut last_pred = eos;
                            let mut failed = None;
                            for i in job.prefill_cursor..end {
                                match session.forward_token(&mut job.slot, job.req.prompt_tokens[i]) {
                                    Ok(pred) => last_pred = pred,
                                    Err(e) => {
                                        failed = Some(e);
                                        break;
                                    }
                                }
                            }
                            if let Some(e) = failed {
                                let _ = job.tx.blocking_send(CohortEvent::Error(e));
                                job.finish_reason = Some("stop");
                                continue;
                            }
                            job.prefill_cursor = end;
                            if end == job.req.prompt_tokens.len() {
                                job.ttft_ms = job.t_start.elapsed().as_secs_f64() * 1e3;
                                job.prefill_done = true;
                                job.t_decode0 = Some(Instant::now());
                                if job.req.max_tokens == 0 {
                                    job.finish_reason = Some("stop");
                                    continue;
                                }
                                let next_tok = if job.req.sampling.temperature > 0.0 {
                                    session
                                        .download_logits()
                                        .map(|l| canonical_sample(&l, &job.slot.token_history, &job.req.sampling, None, 0, 0).token_id)
                                        .unwrap_or(last_pred)
                                } else {
                                    last_pred
                                };
                                job.last_tok = next_tok;
                                if eos_ids.contains(&next_tok) {
                                    job.finish_reason = Some("stop");
                                } else {
                                    job.generated.push(next_tok);
                                    if job.generated.len() >= job.req.max_tokens {
                                        job.finish_reason = Some("length");
                                    }
                                }
                            }
                        } else {
                            match session.forward_token(&mut job.slot, job.last_tok) {
                                Ok(pred) => {
                                    let next_tok = if job.req.sampling.temperature > 0.0 {
                                        session
                                            .download_logits()
                                            .map(|l| canonical_sample(&l, &job.slot.token_history, &job.req.sampling, None, 0, 0).token_id)
                                            .unwrap_or(pred)
                                    } else {
                                        pred
                                    };
                                    job.last_tok = next_tok;
                                    if eos_ids.contains(&next_tok) {
                                        job.finish_reason = Some("stop");
                                    } else {
                                        job.generated.push(next_tok);
                                        if job.generated.len() >= job.req.max_tokens {
                                            job.finish_reason = Some("length");
                                        }
                                    }
                                }
                                Err(e) => {
                                    let _ = job.tx.blocking_send(CohortEvent::Error(e));
                                    job.finish_reason = Some("stop");
                                }
                            }
                        }
                        if !job.generated.is_empty() {
                            let decoded = tokenizer.decode(&job.generated);
                            let clean_end = if job.finish_reason.is_none() && decoded.ends_with('\u{FFFD}') {
                                decoded.rfind(|c| c != '\u{FFFD}')
                                    .map_or(0, |i| i + decoded[i..].chars().next().map_or(0, |c| c.len_utf8()))
                            } else {
                                decoded.len()
                            };
                            if clean_end > job.sent_bytes {
                                let unsent = &decoded[job.sent_bytes..clean_end];
                                let mut cut = None;
                                for s in &job.req.stop_sequences {
                                    if !s.is_empty()
                                        && let Some(p) = unsent.find(s)
                                    {
                                        cut = Some(cut.map_or(p, |c: usize| c.min(p)));
                                    }
                                }
                                if let Some(rel) = cut {
                                    if rel > 0 {
                                        let _ = job.tx.blocking_send(CohortEvent::Delta(unsent.as_bytes()[..rel].to_vec()));
                                    }
                                    job.sent_bytes += rel;
                                    job.finish_reason = Some("stop");
                                } else {
                                    let _ = job.tx.blocking_send(CohortEvent::Delta(decoded.as_bytes()[job.sent_bytes..clean_end].to_vec()));
                                    job.sent_bytes = clean_end;
                                }
                            }
                        }
                    }
                }
            })
            .expect("spawn edge0 cohort worker thread");

        let invalidate_epoch = Arc::new(AtomicU64::new(0));

        let ple_ring_stats = Arc::new(crate::uma_ple_ring::UmaPleRingStats::new(
            std::thread::available_parallelism().map_or(1, |n| n.get()),
        ));

        Arc::new(Self {
            submit_tx,
            max_sessions: max_s,
            active_sessions,
            queued_sessions,
            total_requests,
            total_tokens,
            addons: None,
            invalidate_epoch,
            dflash_meta: None,
            dflash_calls,
            dflash_accepted_tokens,
            ple_ring_stats,
            worker: std::sync::Mutex::new(Some(worker)),
        })
    }

    pub fn active_count(&self) -> u64 {
        self.active_sessions.load(Ordering::Relaxed)
    }

    pub fn total_requests(&self) -> u64 {
        self.total_requests.load(Ordering::Relaxed)
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_tokens.load(Ordering::Relaxed)
    }

    pub fn dflash_stats(&self) -> (bool, usize, &'static str, u64, f64) {
        let Some((block_size, tap_mode)) = self.dflash_meta else {
            return (false, 0, "", 0, 0.0);
        };
        let calls = self.dflash_calls.load(Ordering::Relaxed);
        let acc = self.dflash_accepted_tokens.load(Ordering::Relaxed);
        let al = if calls > 0 { acc as f64 / calls as f64 } else { 0.0 };
        (true, block_size, tap_mode, calls, al)
    }

    pub fn submit(&self, req: CohortRequest) -> Result<CohortStream, (u16, String)> {
        let (tx, rx) = tokio_mpsc::channel(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let msg = CohortSubmit {
            req,
            tx,
            cancel: cancel.clone(),
        };
        match self.submit_tx.try_send(msg) {
            Ok(()) => {
                self.queued_sessions.fetch_add(1, Ordering::Relaxed);
                Ok(CohortStream {
                    rx,
                    cancel_flag: cancel,
                })
            }
            Err(mpsc::TrySendError::Full(_)) => Err((
                429,
                "server busy: cohort admission queue full".to_string(),
            )),
            Err(mpsc::TrySendError::Disconnected(_)) => {
                Err((503, "cohort GPU worker terminated".to_string()))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn worker_loop(
        session: &mut Qwen4Session,
        tok: &Tokenizer,
        spec_mode: &str,
        max_sessions: usize,
        prefix_cache_mib: usize,
        submit_rx: Receiver<CohortSubmit>,
        active_cnt: Arc<AtomicU64>,
        queued_cnt: Arc<AtomicU64>,
        total_reqs: Arc<AtomicU64>,
        total_toks: Arc<AtomicU64>,
        invalidate_epoch: Arc<AtomicU64>,
        dflash_calls: Arc<AtomicU64>,
        dflash_acc_toks: Arc<AtomicU64>,
    ) {
        let _ = session.ensure_spec_state();
        let gguf = session.model.is_gguf();
        let spec_mode = if gguf { "none" } else { spec_mode };
        let mut radix = HybridRadixCache::with_budget(128, prefix_cache_mib.max(64) * 1024 * 1024);
        if session.state_key != 0
            && let Some((tier, found)) = crate::state_spill::DiskTier::from_env(session.state_key)
        {
            eprintln!(
                "[barekrnl] state spill: {} checkpoints ({} MiB) on disk, budget {} MiB",
                found.len(),
                tier.used_bytes() >> 20,
                tier.max_bytes() >> 20
            );
            radix.attach_disk_tier(tier, found, Some(session.rt.api.clone()));
        }
        let short_ctx = session.kv_init_cap;
        let long_streams = long_streams_from_env(max_sessions);
        let mut pool: Vec<SessionSlot> = Vec::with_capacity(max_sessions.saturating_sub(1));
        for _ in 0..max_sessions.saturating_sub(1) {
            match SessionSlot::alloc(session) {
                Ok(s) => pool.push(s),
                Err(e) => {
                    eprintln!("[barekrnl] warn: failed to pre-alloc cohort slot: {e}");
                    break;
                }
            }
        }
        if !gguf
            && !pool.is_empty()
            && std::env::var_os("BAREKRNL_NO_COHORT_GRAPH").is_none()
            && std::env::var_os("BAREKRNL_NO_GRAPH_WARMUP").is_none()
            && std::env::var_os("BAREKRNL_SKIP_WARMUP").is_none()
            && session.model.is_all_experts_ready()
        {
            let tw_c = Instant::now();
            let d2 = [1u32, 2u32];
            let d3 = [1u32, 2u32, 3u32];
            let plen = pool.len();
            if let Some(df_block_size) = session.dflash_model.as_ref().map(|m| m.cfg.block_size)
                && session.dflash_state.is_some()
            {
                session.pos = 4;
                if let Some(ref mut st) = session.dflash_state {
                    st.ctx_len = 4;
                }
                let _ = session.warmup_spec_graphs(8);
                for k in [3usize, 5, 7] {
                    if k < df_block_size {
                        let _ = session.dflash_draft_block(1, k, 0.0, 0, 0);
                    }
                }
                let _ = session.reset_state();
                if let Some(ref mut st) = session.dflash_state {
                    st.reset();
                }
            } else {
                session.pos = 4;
                let _ = session.warmup_spec_graphs(8);
                let _ = session.reset_state();
            }
            if plen >= 1 {
                let d4 = [1u32, 2u32, 3u32, 4u32];
                let s1 = &mut pool[plen - 1];
                s1.pos = 1;
                session.pos = 1;
                if let Some(ref mut sp) = session.spec {
                    sp.mtp_pos = 0;
                }
                if session.model.mtp.is_some() {
                    let mut sr_mt = [Some(s1), None];
                    let _ = session.forward_cohort_mtp_draft(&mut sr_mt, &[1u32, 2u32], 2);
                }
                let s1 = &mut pool[plen - 1];
                if session.dflash_model.is_some()
                    && session.dflash_state.is_some()
                    && s1.dflash_state.is_some()
                {
                    if let Some(ref mut st) = session.dflash_state {
                        st.ctx_len = 4;
                    }
                    if let Some(ref mut st) = s1.dflash_state {
                        st.ctx_len = 4;
                    }
                    let mut sr_df = [Some(s1), None];
                    let _ = session.forward_cohort_dflash_draft(&mut sr_df, &[1u32, 2u32], 3);
                }
                let s1 = &mut pool[plen - 1];
                let mut sr_a = [Some(s1), None];
                let _ = session.forward_cohort_spec_step(&mut sr_a, &[&d3, &d3], None);
                let _ = session.forward_cohort_spec_step(&mut sr_a, &[&d4, &d4], None);
                let _ = session.forward_cohort_step(&mut sr_a, &[1u32, 1u32], true);
                let _ = session.reset_state();
                if let Some(ref mut st) = session.dflash_state {
                    st.reset();
                }
                let _ = pool[plen - 1].reset(session.rt.stream);
                if let Some(ref mut st) = pool[plen - 1].dflash_state {
                    st.reset();
                }
                let s1b = &mut pool[plen - 1];
                s1b.pos = 1;
                session.pos = 1;
                if session.model.mtp.is_some() {
                    let mut sr_mtb = [None, Some(s1b)];
                    let _ = session.forward_cohort_mtp_draft(&mut sr_mtb, &[1u32, 2u32], 2);
                }
                let s1b = &mut pool[plen - 1];
                if session.dflash_model.is_some()
                    && session.dflash_state.is_some()
                    && s1b.dflash_state.is_some()
                {
                    if let Some(ref mut st) = session.dflash_state {
                        st.ctx_len = 4;
                    }
                    if let Some(ref mut st) = s1b.dflash_state {
                        st.ctx_len = 4;
                    }
                    let mut sr_dfb = [None, Some(s1b)];
                    let _ = session.forward_cohort_dflash_draft(&mut sr_dfb, &[1u32, 2u32], 3);
                }
                let s1b = &mut pool[plen - 1];
                let mut sr_b = [None, Some(s1b)];
                let _ = session.forward_cohort_spec_step(&mut sr_b, &[&d3, &d3], None);
                let _ = session.forward_cohort_spec_step(&mut sr_b, &[&d4, &d4], None);
                let _ = session.forward_cohort_step(&mut sr_b, &[1u32, 1u32], true);
                let _ = session.reset_state();
                if let Some(ref mut st) = session.dflash_state {
                    st.reset();
                }
                let _ = pool[plen - 1].reset(session.rt.stream);
                if let Some(ref mut st) = pool[plen - 1].dflash_state {
                    st.reset();
                }
            }
            if plen >= 3 {
                {
                    let [s3, s2, s1] = &mut pool[plen - 3..plen] else {
                        unreachable!()
                    };
                    s1.pos = 1;
                    s2.pos = 1;
                    s3.pos = 1;
                    session.pos = 1;
                    if session.model.mtp.is_some() {
                        let mut sr4_mt = [Some(s1), Some(s2), Some(s3), None];
                        let _ = session.forward_cohort_mtp_draft(&mut sr4_mt, &[1u32, 2u32, 3u32, 4u32], 2);
                    }
                }
                let [s3, s2, s1] = &mut pool[plen - 3..plen] else {
                    unreachable!()
                };
                let mut sr4 = [Some(s1), Some(s2), Some(s3), None];
                let _ = session.forward_cohort_spec_step(&mut sr4, &[&d2, &d2, &d2, &d2], None);
                let _ = session.forward_cohort_step(&mut sr4, &[1u32, 1u32, 1u32, 1u32], true);
                let _ = session.reset_state();
                for sl in &mut pool[plen - 3..plen] {
                    let _ = sl.reset(session.rt.stream);
                }
            }
            session.resident_tokens.clear();
            eprintln!(
                "[barekrnl] pre-warmed cohort graphs (conc2/conc4) in {:.2}s",
                tw_c.elapsed().as_secs_f64()
            );
        }
        let mut active: Vec<ActiveJob> = Vec::new();
        let mut pending: VecDeque<CohortSubmit> = VecDeque::new();
        let mut grammar_eng: Option<GrammarEngine> = GrammarEngine::from_tokenizer(tok).ok();
        let eos = session.model.cfg.eos_token_id;
        let mut eos_ids = tok.eos_ids.clone();
        if !eos_ids.contains(&eos) {
            eos_ids.push(eos);
        }
        let mut draft_cal = DraftCalibration::with_prior(session.plug_calib.draft_bucket_prior);
        let think_close_id = tok
            .encode("</think>", false)
            .into_iter()
            .last()
            .filter(|_| !tok.encode("</think>", false).is_empty());
        let mut seen_invalidate = invalidate_epoch.load(Ordering::Acquire);

        loop {
            let cur_inv = invalidate_epoch.load(Ordering::Acquire);
            if cur_inv != seen_invalidate {
                seen_invalidate = cur_inv;
                radix.clear();
                session.invalidate_spec_graphs();
            }
            while let Ok(sub) = submit_rx.try_recv() {
                queued_cnt.fetch_sub(1, Ordering::Relaxed);
                pending.push_back(sub);
            }
            if active.is_empty() && pending.is_empty() {
                match submit_rx.recv() {
                    Ok(sub) => {
                        queued_cnt.fetch_sub(1, Ordering::Relaxed);
                        pending.push_back(sub);
                        if max_sessions > 1 && std::env::var_os("BAREKRNL_BATCH_PREFILL").is_some() {
                            let first_wait_us: u64 = std::env::var("BAREKRNL_COALESCE_US")
                                .ok()
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(500);
                            if first_wait_us > 0 {
                                let mut deadline =
                                    Instant::now() + std::time::Duration::from_micros(first_wait_us);
                                let mut extended = false;
                                while pending.len() < max_sessions.min(4) {
                                    let Some(rem) = deadline.checked_duration_since(Instant::now())
                                    else {
                                        break;
                                    };
                                    if rem.is_zero() {
                                        break;
                                    }
                                    match submit_rx.recv_timeout(rem) {
                                        Ok(sub2) => {
                                            queued_cnt.fetch_sub(1, Ordering::Relaxed);
                                            pending.push_back(sub2);
                                            if !extended && pending.len() >= 2 {
                                                extended = true;
                                                deadline = Instant::now()
                                                    + std::time::Duration::from_micros(2000);
                                            }
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                        }
                    }
                    Err(_) => break,
                }
            }

            // Admit queued requests up to `max_sessions`, using `session` primary state for Slot 0
            // and pre-allocated `SessionSlot`s from `pool` for additional concurrent requests.
            while active.len() < max_sessions {
                let long_active = active.iter().filter(|j| request_ctx(&j.req) > short_ctx).count();
                let Some(sub) = next_admissible(
                    pending.iter().map(|s| request_ctx(&s.req)),
                    long_active,
                    long_streams,
                    short_ctx,
                )
                .and_then(|i| pending.remove(i)) else {
                    break;
                };
                if sub.cancel.load(Ordering::Acquire) {
                    continue;
                }
                let grammar = if let Some(schema) = sub.req.json_schema.as_ref() {
                    if grammar_eng.is_none() {
                        grammar_eng = GrammarEngine::from_tokenizer(tok).ok();
                    }
                    grammar_eng
                        .as_ref()
                        .and_then(|g| g.compile_json_schema(schema.clone()).ok())
                } else {
                    None
                };
                let session_in_use = active.iter().any(|j| j.slot_in_session);
                let (slot, slot_in_session) = if !session_in_use {
                    (None, true)
                } else {
                    let mut s = match pool.pop() {
                        Some(s) => s,
                        None => match SessionSlot::alloc(session) {
                            Ok(s) => s,
                            Err(e) => {
                                let _ = sub.tx.blocking_send(CohortEvent::Error(e));
                                continue;
                            }
                        },
                    };
                    if let Err(e) = s.reset(session.rt.stream) {
                        let _ = sub.tx.blocking_send(CohortEvent::Error(e));
                        pool.push(s);
                        continue;
                    }
                    (Some(s), false)
                };
                let in_thinking = sub.req.enable_thinking;
                let mut ssd = SsdL3Drafter::new();
                ssd.ingest(&sub.req.prompt_tokens);
                let job = ActiveJob {
                    req: sub.req,
                    tx: sub.tx,
                    cancel: sub.cancel,
                    slot,
                    slot_in_session,
                    prefill_cursor: 0,
                    prefill_done: false,
                    cached_prefix: 0,
                    ttft_ms: 0.0,
                    t_start: Instant::now(),
                    t_decode0: None,
                    generated: Vec::new(),
                    sent_bytes: 0,
                    last_tok: eos,
                    grammar,
                    ssd,
                    drafter_router: AdaptiveDrafterRouter::new(),
                    in_thinking,
                    thinking_tokens_used: 0,
                    solo_steps: 0,
                    solo_df_steps: 0,
                    solo_mtp_steps: 0,
                    solo_acc_toks: 0,
                    solo_draft_ms: 0.0,
                    solo_vf_ms: 0.0,
                    solo_sync_ms: 0.0,
                    finish_reason: None,
                };
                let cur_idx = active.len();
                active.push(job);
                // Match radix prefix eagerly for concurrent requests; solo requests hit `prefill_chunked`.
                if (active.len() > 1 || !pending.is_empty())
                    && active[cur_idx].req.addon_plan.loop_active.is_none()
                    && let Some(ckpt) = radix.match_prefix_any_for(
                        active[cur_idx].req.addon_plan.addon_hash,
                        &active[cur_idx].req.prompt_tokens,
                    )
                {
                    let safe_len = ckpt
                        .kv_len
                        .min(active[cur_idx].req.prompt_tokens.len().saturating_sub(1));
                    if safe_len > 0
                        && ensure_idx_in_session(&mut active, &mut pool, cur_idx, session).is_ok()
                        && session.set_active_addons(active[cur_idx].req.addon_plan.clone()).is_ok()
                        && session.restore_hybrid_checkpoint(&ckpt).is_ok()
                    {
                        active[cur_idx].prefill_cursor = safe_len;
                        active[cur_idx].cached_prefix = safe_len;
                    }
                }
            }
            active_cnt.store(active.len() as u64, Ordering::Relaxed);

            // Reap cancelled or already-finished requests before running GPU work.
            let mut idx = 0;
            while idx < active.len() {
                if active[idx].cancel.load(Ordering::Acquire) || active[idx].finish_reason.is_some() {
                    let mut done_job = active.swap_remove(idx);
                    let _ = finish_job(
                        &mut done_job,
                        &mut pool,
                        session,
                        &mut radix,
                        tok,
                        &total_reqs,
                        &total_toks,
                    );
                } else {
                    idx += 1;
                }
            }
            active_cnt.store(active.len() as u64, Ordering::Relaxed);
            if active.is_empty() {
                continue;
            }

            if std::env::var_os("BAREKRNL_BATCH_PREFILL").is_some() && active.len() >= 2 {
                let mut batch_idxs: Vec<usize> = Vec::with_capacity(4);
                let mut total_toks = 0usize;
                let mut batch_addon_hash: Option<u64> = None;
                for (i, j) in active.iter().enumerate() {
                    if batch_idxs.len() >= 4 {
                        break;
                    }
                    if j.prefill_done
                        || j.prefill_cursor != 0
                        || j.cached_prefix != 0
                        || j.req.mm.is_some()
                        || j.req.addon_plan.has_trunk_mods()
                        || j.req.prompt_tokens.is_empty()
                    {
                        continue;
                    }
                    if let Some(h) = batch_addon_hash {
                        if j.req.addon_plan.addon_hash != h {
                            continue;
                        }
                    }
                    let plen = j.req.prompt_tokens.len();
                    if plen < 24 || total_toks + plen > 256 {
                        continue;
                    }
                    if radix
                        .match_prefix_any_for(j.req.addon_plan.addon_hash, &j.req.prompt_tokens)
                        .is_some()
                    {
                        continue;
                    }
                    if batch_addon_hash.is_none() {
                        batch_addon_hash = Some(j.req.addon_plan.addon_hash);
                    }
                    batch_idxs.push(i);
                    total_toks += plen;
                }
                let skip_two_short_batch = batch_idxs.len() == 2
                    && batch_idxs
                        .iter()
                        .any(|&i| active[i].req.prompt_tokens.len() <= 64 || active[i].in_thinking);
                if batch_idxs.len() >= 2 && !skip_two_short_batch && !gguf {
                    let t_bpf = Instant::now();
                    let n_b = batch_idxs.len();
                    let addon_plan = active[batch_idxs[0]].req.addon_plan.clone();
                    let batch_res = (|| -> Result<(Vec<u32>, Vec<Option<Vec<f32>>>), String> {
                        session.set_active_addons(addon_plan)?;
                        for &idx_b in &batch_idxs {
                            if active[idx_b].slot_in_session {
                                if session.pos != 0 {
                                    session.reset_state()?;
                                }
                            } else if let Some(ref mut sl) = active[idx_b].slot
                                && sl.pos != 0
                            {
                                sl.reset(session.rt.stream)?;
                            }
                        }
                        let mut want_mtp_v = Vec::with_capacity(n_b);
                        let mut want_df_v = Vec::with_capacity(n_b);
                        let mut greedy_v = Vec::with_capacity(n_b);
                        let mut prompt_vecs: Vec<Vec<u32>> = Vec::with_capacity(n_b);
                        let mut raw_slots: Vec<Option<*mut SessionSlot>> = Vec::with_capacity(n_b);
                        for &idx_b in &batch_idxs {
                            let j = &mut active[idx_b];
                            let w_mtp = spec_mode != "none"
                                && j.req.max_tokens > 1
                                && session.model.mtp.is_some()
                                && session.spec.is_some();
                            let w_df = (spec_mode == "dflash" || spec_mode == "auto")
                                && j.req.max_tokens > 32
                                && ((n_b == 2 && !j.in_thinking && std::env::var_os("BAREKRNL_CONC2_DFLASH").is_some())
                                    || (n_b == 2 && j.in_thinking && std::env::var_os("BAREKRNL_CONC2_NO_DFLASH").is_none())
                                    || (n_b == 1 && std::env::var_os("BAREKRNL_CONC2_NO_DFLASH").is_none())
                                    || (n_b > 2 && std::env::var_os("BAREKRNL_CONC4_DFLASH").is_some()))
                                && std::env::var_os("BAREKRNL_NO_COHORT_DFLASH").is_none()
                                && session.dflash_model.is_some()
                                && session.dflash_state.is_some();
                            want_mtp_v.push(w_mtp);
                            want_df_v.push(w_df);
                            greedy_v.push(j.is_greedy_no_grammar());
                            prompt_vecs.push(j.req.prompt_tokens.clone());
                            raw_slots.push(if j.slot_in_session {
                                None
                            } else {
                                Some(j.slot.as_mut().expect("pooled slot") as *mut SessionSlot)
                            });
                        }
                        let prompt_refs: Vec<&[u32]> =
                            prompt_vecs.iter().map(|v| v.as_slice()).collect();
                        let mut slot_refs: Vec<Option<&mut SessionSlot>> = raw_slots
                            .iter_mut()
                            .map(|p| p.map(|ptr| unsafe { &mut *ptr }))
                            .collect();
                        session.run_prefill_cohort_batch(
                            &mut slot_refs,
                            &prompt_refs,
                            &want_mtp_v,
                            &want_df_v,
                            &greedy_v,
                        )
                    })();
                    if std::env::var_os("BAREKRNL_COHORT_TIMING").is_some() {
                        eprintln!(
                            "[cohort-batch-pf] n={} total_toks={} ms={:.2}",
                            n_b,
                            total_toks,
                            t_bpf.elapsed().as_secs_f64() * 1e3
                        );
                    }
                    match batch_res {
                        Ok((first_toks, mut logits_opts)) => {
                            let mut fail_idxs: Vec<usize> = Vec::new();
                            for (bi, &idx_b) in batch_idxs.iter().enumerate() {
                                let plen = active[idx_b].req.prompt_tokens.len();
                                let job = &mut active[idx_b];
                                job.prefill_cursor = plen;
                                job.prefill_done = true;
                                job.cached_prefix = 0;
                                job.ttft_ms = job.t_start.elapsed().as_secs_f64() * 1e3;
                                if job.req.max_tokens == 0 {
                                    job.finish_reason = Some("stop");
                                    continue;
                                }
                                let mut next_tok = first_toks[bi];
                                if !job.is_greedy_no_grammar() {
                                    let Some(logits) = logits_opts[bi].take() else {
                                        fail_idxs.push(idx_b);
                                        continue;
                                    };
                                    let history = job.req.prompt_tokens.clone();
                                    next_tok = sample_job_logits(job, &logits, &history, 0, think_close_id);
                                }
                                job.t_decode0 = Some(Instant::now());
                                if record_generated_token(job, next_tok, think_close_id, &eos_ids) {
                                    emit_utf8_delta(job, tok, false);
                                    if job.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
                                        job.finish_reason = Some("stop");
                                    } else if job.generated.len() >= job.req.max_tokens {
                                        job.finish_reason = Some("length");
                                    }
                                }
                            }
                            fail_idxs.sort_unstable_by(|a, b| b.cmp(a));
                            for fi in fail_idxs {
                                let mut err_job = active.swap_remove(fi);
                                let _ = err_job.tx.blocking_send(CohortEvent::Error("missing cohort batch logits".into()));
                                let _ = release_job_slot(&mut err_job, &mut pool, session, &mut radix, false);
                            }
                            continue;
                        }
                        Err(e) => {
                            let mut rev_idxs = batch_idxs;
                            rev_idxs.sort_unstable_by(|a, b| b.cmp(a));
                            for idx_b in rev_idxs {
                                let mut err_job = active.swap_remove(idx_b);
                                let _ = err_job.tx.blocking_send(CohortEvent::Error(e.clone()));
                                let _ = release_job_slot(&mut err_job, &mut pool, session, &mut radix, false);
                            }
                            continue;
                        }
                    }
                }
            }

            // 1. Progress at most ONE 256-token prefill chunk on one prefilling request (chunked prefill interleaving).
            if let Some(pf_idx) = active.iter().position(|j| !j.prefill_done) {
                let solo_now = active.len() == 1 && pending.is_empty();
                let n_active = active.len();
                let mut defer_mtp_toks = false;
                let mut defer_dflash_toks = false;
                let res = (|| -> Result<(), String> {
                    ensure_idx_in_session(&mut active, &mut pool, pf_idx, session)?;
                    let job = &mut active[pf_idx];
                    session.set_active_addons(job.req.addon_plan.clone())?;
                    let has_addon_mods = job.req.addon_plan.has_trunk_mods();
                    let plen = job.req.prompt_tokens.len();
                    let (is_last, mut next_tok) = if solo_now && job.prefill_cursor == 0 {
                        if std::env::var_os("BAREKRNL_COHORT_TIMING").is_some() {
                            eprintln!("[cohort-solo-pf] plen={} session_pos={} df_ctx={:?}", plen, session.pos, session.dflash_state.as_ref().map(|d| d.ctx_len));
                        }
                        let want_dflash = !has_addon_mods
                            && (spec_mode == "dflash" || spec_mode == "auto")
                            && job.req.max_tokens > 32
                            && session.dflash_model.is_some();
                        let want_mtp = !has_addon_mods
                            && job.req.mm.is_none()
                            && spec_mode != "dflash"
                            && spec_mode != "none"
                            && job.req.max_tokens > 1
                            && (plen <= PREFILL_CHUNK_CAP || job.req.max_tokens > 32)
                            && session.model.mtp.is_some()
                            && session.spec.is_some();
                        let defer_mtp = want_mtp && plen <= PREFILL_CHUNK_CAP;
                        let defer_df = want_dflash && plen < RADIX_CKPT_STRIDE;
                        defer_mtp_toks = defer_mtp;
                        defer_dflash_toks = defer_df;
                        let allow_exact_resume =
                            job.is_greedy_no_grammar() && job.req.mm.is_none();
                        let (ftok, cached, _) = session.prefill_chunked_with_mtp_mode_dflash_defer_ex(
                            &job.req.prompt_tokens,
                            Some(&mut radix),
                            want_mtp && !defer_mtp,
                            defer_mtp,
                            want_dflash,
                            defer_df,
                            job.req.mm.as_ref(),
                            allow_exact_resume,
                        )?;
                        job.prefill_cursor = plen;
                        job.cached_prefix = cached;
                        (true, ftok)
                    } else {
                        if job.prefill_cursor == 0 {
                            if job.req.addon_plan.loop_active.is_none()
                                && let Some(ckpt) = radix.match_prefix_any_for(
                                    job.req.addon_plan.addon_hash,
                                    &job.req.prompt_tokens,
                                )
                            {
                                let safe_len = ckpt.kv_len.min(plen.saturating_sub(1));
                                if safe_len > 0 && session.restore_hybrid_checkpoint(&ckpt).is_ok() {
                                    job.prefill_cursor = safe_len;
                                    job.cached_prefix = safe_len;
                                }
                            }
                            if job.prefill_cursor == 0 && session.pos != 0 {
                                session.reset_state()?;
                            }
                        }
                        if job.prefill_cursor == 0 || job.req.mm.is_some() {
                            session.rope_pos_delta = job.req.mm.as_ref().map_or(0, |m| m.rope_pos_delta);
                        }
                        let cur = job.prefill_cursor;
                        let end = (cur + PREFILL_INTERLEAVE_CHUNK).min(plen);
                        let is_last = end == plen;
                        let want_mtp_interleave = !has_addon_mods
                            && job.req.mm.is_none()
                            && spec_mode != "none"
                            && job.req.max_tokens > 1
                            && job.cached_prefix == 0
                            && session.model.mtp.is_some()
                            && session.spec.is_some();
                        let want_dflash_interleave = !has_addon_mods
                            && job.req.mm.is_none()
                            && (spec_mode == "dflash" || spec_mode == "auto")
                            && job.req.max_tokens > 32
                            && job.cached_prefix == 0
                            && ((n_active <= 2 && std::env::var_os("BAREKRNL_CONC2_NO_DFLASH").is_none())
                                || (n_active > 2 && std::env::var_os("BAREKRNL_CONC4_DFLASH").is_some()))
                            && std::env::var_os("BAREKRNL_NO_COHORT_DFLASH").is_none()
                            && session.dflash_model.is_some()
                            && session.dflash_state.is_some();
                        session.ensure_prefill_workspace(end - cur)?;
                        let (ftok, _) = session.run_prefill_chunk_with_ckpt_mode_mm(
                            &job.req.prompt_tokens[cur..end],
                            is_last,
                            None,
                            want_mtp_interleave,
                            want_dflash_interleave,
                            job.req.mm.as_ref(),
                        )?;
                        if want_mtp_interleave {
                            let pair_end = end.min(plen.saturating_sub(1));
                            if pair_end > cur {
                                let pf_h_ptr = session.prefill.as_ref().unwrap().h_chunk.ptr;
                                session.sync_mtp_batch(
                                    pf_h_ptr,
                                    &job.req.prompt_tokens[cur + 1..pair_end + 1],
                                    cur,
                                )?;
                            }
                            if is_last {
                                let w_dim = session.model.cfg.hc_count * session.model.cfg.hidden_size;
                                let stream = session.rt.stream;
                                let h_trunk_last_ptr =
                                    session.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                                session.rt.api.check(
                                    unsafe {
                                        (session.rt.api.hip_memcpy_async)(
                                            h_trunk_last_ptr as *mut c_void,
                                            session.h_buf.ptr as *const c_void,
                                            w_dim * 4,
                                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                                            stream,
                                        )
                                    },
                                    "copy interleave h_buf -> mtp_h_trunk_last",
                                )?;
                                session.rt.sync_stream_fast()?;
                                let sp = session.spec.as_mut().unwrap();
                                sp.mtp_pos = plen - 1;
                                sp.mtp_warmed_pos = plen;
                            }
                        }
                        job.prefill_cursor = end;
                        if end.is_multiple_of(RADIX_CKPT_STRIDE)
                            && let Ok(ckpt) = session.capture_hybrid_checkpoint()
                        {
                            radix.insert_checkpoint_for(
                                job.req.addon_plan.addon_hash,
                                &job.req.prompt_tokens[..end],
                                ckpt,
                            );
                        }
                        (is_last, ftok)
                    };
                    if is_last {
                        job.ttft_ms = job.t_start.elapsed().as_secs_f64() * 1e3;
                        if job.req.max_tokens == 0 {
                            job.finish_reason = Some("stop");
                        } else {
                            if !job.is_greedy_no_grammar() {
                                let logits = session.download_last_logits()?;
                                next_tok = sample_job_logits(
                                    job,
                                    &logits,
                                    &session.token_history,
                                    0,
                                    think_close_id,
                                );
                            }
                            job.prefill_done = true;
                            job.t_decode0 = Some(Instant::now());
                            if record_generated_token(job, next_tok, think_close_id, &eos_ids) {
                                emit_utf8_delta(job, tok, false);
                                if job.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
                                    job.finish_reason = Some("stop");
                                } else if job.generated.len() >= job.req.max_tokens {
                                    job.finish_reason = Some("length");
                                } else {
                                    if defer_dflash_toks && job.cached_prefix == 0 {
                                        let _ = session.warm_dflash_from_prefill_aux(job.req.prompt_tokens.len());
                                    }
                                    if defer_mtp_toks && job.cached_prefix == 0 {
                                        let _ = session.warm_mtp_from_prefill_h_chunk(&job.req.prompt_tokens);
                                        if job.req.prompt_tokens.len() >= RADIX_CKPT_STRIDE
                                            && job.req.mm.is_none()
                                            && !job.req.addon_plan.has_trunk_mods()
                                            && let Ok(Some(mtp_ckpt)) = session.capture_mtp_checkpoint()
                                        {
                                            radix.attach_mtp_exact_for(
                                                job.req.addon_plan.addon_hash,
                                                &job.req.prompt_tokens,
                                                mtp_ckpt,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    let mut err_job = active.swap_remove(pf_idx);
                    let _ = err_job.tx.blocking_send(CohortEvent::Error(e));
                    let _ = release_job_slot(&mut err_job, &mut pool, session, &mut radix, false);
                    continue;
                }
                if active.len() > 1
                    && active.iter().any(|j| !j.prefill_done)
                    && active.iter().all(|j| j.generated.len() <= 1)
                {
                    continue;
                }
            }

            // 2. Solo speculative step when `active.len() == 1` (greedy, stochastic, or grammar).
            if active.len() == 1
                && pending.is_empty()
                && active[0].prefill_done
                && active[0].finish_reason.is_none()
                && spec_mode != "none"
                && !active[0].req.addon_plan.has_trunk_mods()
                && !active[0].req.logprobs
                && active[0].thinking_remaining() != Some(0)
            {
                if !active[0].slot_in_session
                    && let Err(e) = ensure_idx_in_session(&mut active, &mut pool, 0, session)
                {
                    let _ = active[0].tx.blocking_send(CohortEvent::Error(e));
                    active[0].finish_reason = Some("stop");
                    continue;
                }
                // The verify head applies the request's lm_head LoRA; trunk addons never reach here.
                if let Err(e) = session.set_active_addons(active[0].req.addon_plan.clone()) {
                    let _ = active[0].tx.blocking_send(CohortEvent::Error(e));
                    active[0].finish_reason = Some("stop");
                    continue;
                }
                let is_greedy = active[0].is_greedy_no_grammar();
                let rem = active[0].req.max_tokens - active[0].generated.len();
                let dflash_ready = (spec_mode == "dflash" || spec_mode == "auto")
                    && session.dflash_ready()
                    && session
                        .dflash_state
                        .as_ref()
                        .is_some_and(|st| st.ctx_len >= 4);
                let mtp_ready = spec_mode != "dflash"
                    && (spec_mode == "mtp" || spec_mode == "auto")
                    && session.model.mtp.is_some()
                    && session
                        .spec
                        .as_ref()
                        .is_some_and(|sp| sp.mtp_warmed_pos == session.pos);

                let multi_active = active.len() > 1 || !pending.is_empty();
                if is_greedy {
                    let job = &mut active[0];
                    let in_thinking = job.in_thinking;
                    let df_cap = session
                        .dflash_model
                        .as_ref()
                        .map_or(0, |m| m.cfg.block_size.saturating_sub(1));
                    let mtp_env_d = std::env::var("BAREKRNL_MTP_MAX_D")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|&v| (1..=7).contains(&v));
                    let mtp_solo_d = mtp_env_d
                        .unwrap_or(if in_thinking {
                            session.plug_calib.thinking_draft_k
                        } else {
                            session.plug_calib.max_draft_k.clamp(3, 4)
                        })
                        .min(rem.saturating_sub(1))
                        .min(VERIFY_MAX_M - 1);
                    let mtp_max_cap = mtp_env_d.unwrap_or(session.plug_calib.thinking_draft_k);
                    let think_cap = job.thinking_remaining().map_or(usize::MAX, |r| r.saturating_sub(1));
                    let max_d = (if dflash_ready { df_cap.max(mtp_max_cap) } else { mtp_max_cap })
                        .min(rem.saturating_sub(1))
                        .min(VERIFY_MAX_M - 1)
                        .min(think_cap);
                    let mut mtp_drafted_step0 = false;
                    let mut drafted_kind: Option<ActiveDrafterKind> = None;
                    let t_step0 = Instant::now();
                    let plan = if max_d == 0 {
                        DraftPlan {
                            tokens: Vec::new(),
                            branch_b_start: 0,
                            margin_buckets: Vec::new(),
                        }
                    } else if spec_mode == "auto" {
                        let sam_hit = job.ssd.propose(max_d, 3, false);
                        if sam_hit.len() >= 6 || (!dflash_ready && sam_hit.len() >= 4) {
                            DraftPlan {
                                tokens: sam_hit,
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            }
                        } else if dflash_ready && mtp_ready {
                            match job.drafter_router.choose(in_thinking, true) {
                                ActiveDrafterKind::DFlash => {
                                    let df_d = job
                                        .drafter_router
                                        .dflash_draft_k(in_thinking, df_cap)
                                        .min(rem.saturating_sub(1))
                                        .min(VERIFY_MAX_M - 1);
                                    if df_d > 0 {
                                        drafted_kind = Some(ActiveDrafterKind::DFlash);
                                        let dtoks = session
                                            .dflash_draft_block(
                                                job.last_tok,
                                                df_d,
                                                0.0,
                                                job.req.sampling.seed,
                                                job.generated.len() as u64,
                                            )
                                            .map(|(t, _)| t)
                                            .unwrap_or_default();
                                        DraftPlan {
                                            tokens: dtoks,
                                            branch_b_start: 0,
                                            margin_buckets: Vec::new(),
                                        }
                                    } else {
                                        mtp_drafted_step0 = true;
                                        drafted_kind = Some(ActiveDrafterKind::Mtp);
                                        session
                                            .mtp_draft_chain_tree(job.last_tok, mtp_solo_d, &draft_cal)
                                            .unwrap_or(DraftPlan {
                                                tokens: Vec::new(),
                                                branch_b_start: 0,
                                                margin_buckets: Vec::new(),
                                            })
                                    }
                                }
                                ActiveDrafterKind::Mtp => {
                                    mtp_drafted_step0 = true;
                                    drafted_kind = Some(ActiveDrafterKind::Mtp);
                                    session
                                        .mtp_draft_chain_tree(job.last_tok, mtp_solo_d, &draft_cal)
                                        .unwrap_or(DraftPlan {
                                            tokens: Vec::new(),
                                            branch_b_start: 0,
                                            margin_buckets: Vec::new(),
                                        })
                                }
                            }
                        } else if dflash_ready {
                            let df_d = job
                                .drafter_router
                                .dflash_draft_k(in_thinking, df_cap)
                                .min(rem.saturating_sub(1))
                                .min(VERIFY_MAX_M - 1);
                            if df_d > 0 {
                                drafted_kind = Some(ActiveDrafterKind::DFlash);
                                let dtoks = session
                                    .dflash_draft_block(
                                        job.last_tok,
                                        df_d,
                                        0.0,
                                        job.req.sampling.seed,
                                        job.generated.len() as u64,
                                    )
                                    .map(|(t, _)| t)
                                    .unwrap_or_default();
                                DraftPlan {
                                    tokens: dtoks,
                                    branch_b_start: 0,
                                    margin_buckets: Vec::new(),
                                }
                            } else {
                                DraftPlan {
                                    tokens: Vec::new(),
                                    branch_b_start: 0,
                                    margin_buckets: Vec::new(),
                                }
                            }
                        } else if mtp_ready {
                            mtp_drafted_step0 = true;
                            drafted_kind = Some(ActiveDrafterKind::Mtp);
                            session
                                .mtp_draft_chain_tree(job.last_tok, mtp_solo_d, &draft_cal)
                                .unwrap_or(DraftPlan {
                                    tokens: Vec::new(),
                                    branch_b_start: 0,
                                    margin_buckets: Vec::new(),
                                })
                        } else {
                            DraftPlan {
                                tokens: job.ssd.propose(max_d, 2, true),
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            }
                        }
                    } else if spec_mode == "dflash" && dflash_ready {
                        let df_d = df_cap.min(rem.saturating_sub(1)).min(VERIFY_MAX_M - 1);
                        if df_d > 0 {
                            drafted_kind = Some(ActiveDrafterKind::DFlash);
                            let dtoks = session
                                .dflash_draft_block(
                                    job.last_tok,
                                    df_d,
                                    0.0,
                                    job.req.sampling.seed,
                                    job.generated.len() as u64,
                                )
                                .map(|(t, _)| t)
                                .unwrap_or_default();
                            DraftPlan {
                                tokens: dtoks,
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            }
                        } else {
                            DraftPlan {
                                tokens: Vec::new(),
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            }
                        }
                    } else if spec_mode == "mtp" && mtp_ready {
                        mtp_drafted_step0 = true;
                        drafted_kind = Some(ActiveDrafterKind::Mtp);
                        session
                            .mtp_draft_chain_tree(job.last_tok, mtp_solo_d, &draft_cal)
                            .unwrap_or(DraftPlan {
                                tokens: Vec::new(),
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            })
                    } else {
                        DraftPlan {
                            tokens: job.ssd.propose(max_d, 2, true),
                            branch_b_start: 0,
                            margin_buckets: Vec::new(),
                        }
                    };
                    let keep_mtp_warm =
                        mtp_ready && job.drafter_router.should_sync_mtp(in_thinking, drafted_kind, dflash_ready, multi_active);
                    let t_sync0 = Instant::now();
                    if keep_mtp_warm && !mtp_drafted_step0 && session.pos > 0 {
                        let h_last = session.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                        let _ = session.sync_mtp_batch(h_last, &[job.last_tok], session.pos - 1);
                    }
                    let mut step_sync_ms = t_sync0.elapsed().as_secs_f64() * 1e3;
                    let tv0 = Instant::now();
                    let step_draft_ms = tv0.duration_since(t_step0).as_secs_f64() * 1e3 - step_sync_ms;
                    match session.verify_and_commit_greedy_tree(job.last_tok, &plan) {
                        Ok((accepted, _, did_overlap)) => {
                            let step_verify_ms = tv0.elapsed().as_secs_f32() * 1e3;
                            let step_total_ms = t_step0.elapsed().as_secs_f32() * 1e3;
                            if let Some(dk) = drafted_kind {
                                job.drafter_router.observe(in_thinking, dk, accepted.len(), step_total_ms);
                            }
                            let n_acc_drafts = accepted.len().saturating_sub(1);
                            draft_cal.observe(&plan.margin_buckets, plan.margin_buckets.len(), n_acc_drafts);
                            let t_post0 = Instant::now();
                            if session.dflash_model.is_some()
                                && session
                                    .dflash_state
                                    .as_ref()
                                    .is_some_and(|st| st.ctx_len + accepted.len() == session.pos)
                            {
                                let _ = session.dflash_commit_accepted(
                                    accepted.len(),
                                    session.pos - accepted.len(),
                                );
                                if drafted_kind == Some(ActiveDrafterKind::DFlash) {
                                    dflash_calls.fetch_add(1, Ordering::Relaxed);
                                    dflash_acc_toks.fetch_add(accepted.len() as u64, Ordering::Relaxed);
                                }
                            }
                            if session.model.mtp.is_some()
                                && keep_mtp_warm
                                && accepted.len() >= 2
                                && (!did_overlap || !mtp_drafted_step0)
                            {
                                let n_sync = accepted.len() - 1;
                                let base_p = session.pos - accepted.len();
                                let hm_ptr = session.spec.as_ref().unwrap().h_m.ptr;
                                let _ = session.sync_mtp_batch(hm_ptr, &accepted[..n_sync], base_p);
                            }
                            step_sync_ms += t_post0.elapsed().as_secs_f64() * 1e3;
                            job.solo_steps = job.solo_steps.saturating_add(1);
                            if drafted_kind == Some(ActiveDrafterKind::DFlash) {
                                job.solo_df_steps = job.solo_df_steps.saturating_add(1);
                            } else if drafted_kind == Some(ActiveDrafterKind::Mtp) {
                                job.solo_mtp_steps = job.solo_mtp_steps.saturating_add(1);
                            }
                            job.solo_acc_toks += accepted.len();
                            job.solo_draft_ms += step_draft_ms;
                            job.solo_vf_ms += step_verify_ms as f64;
                            job.solo_sync_ms += step_sync_ms;
                            if let Some(ref mut sp) = session.spec {
                                sp.draft_costs.observe_verify(plan.tokens.len(), step_verify_ms);
                                if keep_mtp_warm {
                                    sp.mtp_warmed_pos = session.pos;
                                }
                            }
                            for &t in &accepted {
                                if !record_generated_token(job, t, think_close_id, &eos_ids) {
                                    break;
                                }
                                if job.generated.len() >= job.req.max_tokens {
                                    job.finish_reason = Some("length");
                                    break;
                                }
                            }
                            emit_utf8_delta(job, tok, job.finish_reason.is_some());
                        }
                        Err(e) => {
                            let _ = job.tx.blocking_send(CohortEvent::Error(e));
                            job.finish_reason = Some("stop");
                        }
                    }
                    continue;
                } else {
                    // Stochastic / grammar-constrained solo speculative decoding.
                    let job = &mut active[0];
                    let in_thinking = job.in_thinking;
                    let df_cap = session
                        .dflash_model
                        .as_ref()
                        .map_or(4, |m| m.cfg.block_size.saturating_sub(1))
                        .min(VERIFY_MAX_M - 1);
                    let mtp_cap = if job.req.sampling.temperature > 0.0 { 2usize } else { 4usize };
                    let use_df_sampled = if dflash_ready && mtp_ready && spec_mode == "auto" {
                        job.drafter_router.choose(in_thinking, true) == ActiveDrafterKind::DFlash
                    } else {
                        dflash_ready
                    };
                    let cap_d = if use_df_sampled {
                        let k = job.drafter_router.dflash_draft_k(in_thinking, df_cap);
                        if job.req.sampling.temperature > 0.0 {
                            k.min(4)
                        } else {
                            k
                        }
                    } else {
                        mtp_cap
                    };
                    let think_cap = job.thinking_remaining().map_or(usize::MAX, |r| r.saturating_sub(1));
                    let max_d = cap_d.min(rem.saturating_sub(1)).min(think_cap);
                    let step_counter = job.generated.len() as u64;
                    let hist_snap = session.token_history.clone();
                    let mut mtp_drafted_step0 = false;
                    let mut drafted_kind: Option<ActiveDrafterKind> = None;
                    let t_step0 = Instant::now();
                    let (drafts, q_probs) = if max_d == 0 {
                        (Vec::new(), Vec::new())
                    } else if use_df_sampled {
                        drafted_kind = Some(ActiveDrafterKind::DFlash);
                        session
                            .dflash_draft_block(
                                job.last_tok,
                                max_d,
                                job.req.sampling.temperature,
                                job.req.sampling.seed,
                                step_counter,
                            )
                            .unwrap_or_default()
                    } else if mtp_ready {
                        mtp_drafted_step0 = true;
                        drafted_kind = Some(ActiveDrafterKind::Mtp);
                        session
                            .mtp_draft_chain_sampled(
                                job.last_tok,
                                max_d,
                                &job.req.sampling,
                                &hist_snap,
                                step_counter,
                                &draft_cal,
                            )
                            .unwrap_or_default()
                    } else {
                        (job.ssd.propose(max_d, 2, true), Vec::new())
                    };
                    let keep_mtp_warm =
                        mtp_ready && job.drafter_router.should_sync_mtp(in_thinking, drafted_kind, dflash_ready, multi_active);
                    if keep_mtp_warm && !mtp_drafted_step0 && session.pos > 0 {
                        let h_last = session.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                        let _ = session.sync_mtp_batch(h_last, &[job.last_tok], session.pos - 1);
                    }
                    match session.verify_and_commit_sampled(
                        job.last_tok,
                        &drafts,
                        &q_probs,
                        &job.req.sampling,
                        &hist_snap,
                        &mut job.grammar,
                        step_counter,
                    ) {
                        Ok(accepted) => {
                            let step_total_ms = t_step0.elapsed().as_secs_f32() * 1e3;
                            if let Some(dk) = drafted_kind {
                                job.drafter_router.observe(in_thinking, dk, accepted.len(), step_total_ms);
                            }
                            if session.dflash_model.is_some()
                                && session
                                    .dflash_state
                                    .as_ref()
                                    .is_some_and(|st| st.ctx_len + accepted.len() == session.pos)
                            {
                                let _ = session.dflash_commit_accepted(
                                    accepted.len(),
                                    session.pos - accepted.len(),
                                );
                                if drafted_kind == Some(ActiveDrafterKind::DFlash) {
                                    dflash_calls.fetch_add(1, Ordering::Relaxed);
                                    dflash_acc_toks.fetch_add(accepted.len() as u64, Ordering::Relaxed);
                                }
                            }
                            if session.model.mtp.is_some() && keep_mtp_warm && accepted.len() >= 2 {
                                let n_sync = accepted.len() - 1;
                                let base_p = session.pos - accepted.len();
                                let hm_ptr = session.spec.as_ref().unwrap().h_m.ptr;
                                let _ = session.sync_mtp_batch(hm_ptr, &accepted[..n_sync], base_p);
                            }
                            if let Some(ref mut sp) = session.spec && keep_mtp_warm {
                                sp.mtp_warmed_pos = session.pos;
                            }
                            for &t in &accepted {
                                if !record_generated_token(job, t, think_close_id, &eos_ids) {
                                    break;
                                }
                                if job.generated.len() >= job.req.max_tokens {
                                    job.finish_reason = Some("length");
                                    break;
                                }
                            }
                            if job.finish_reason.is_none()
                                && job.grammar.as_ref().is_some_and(|g| g.is_stopped())
                            {
                                job.finish_reason = Some("stop");
                            }
                            emit_utf8_delta(job, tok, job.finish_reason.is_some());
                        }
                        Err(e) => {
                            let _ = job.tx.blocking_send(CohortEvent::Error(e));
                            job.finish_reason = Some("stop");
                        }
                    }
                    continue;
                }
            }

            // 3. Multi-session (or solo sampling/grammar/interleaved/addon) decode step.
            let decode_indices: Vec<usize> = active
                .iter()
                .enumerate()
                .filter(|(_, j)| j.prefill_done && j.finish_reason.is_none())
                .map(|(i, _)| i)
                .collect();
            if decode_indices.is_empty() {
                continue;
            }

            // Batched decode applies one lm_head LoRA plan to every row; trunk addons or mixed
            // plans take the per-job path below.
            let common_hash = active[decode_indices[0]].req.addon_plan.addon_hash;
            if (gguf && std::env::var_os("BAREKRNL_GGUF_SERIAL_COHORT").is_some())
                || decode_indices.iter().any(|&i| {
                    let p = &active[i].req.addon_plan;
                    p.has_trunk_mods() || p.addon_hash != common_hash
                })
            {
                for &job_idx in &decode_indices {
                    if let Err(e) = ensure_idx_in_session(&mut active, &mut pool, job_idx, session) {
                        let _ = active[job_idx].tx.blocking_send(CohortEvent::Error(e));
                        active[job_idx].finish_reason = Some("stop");
                        continue;
                    }
                    let plan = active[job_idx].req.addon_plan.clone();
                    if let Err(e) = session.set_active_addons(plan) {
                        let _ = active[job_idx].tx.blocking_send(CohortEvent::Error(e));
                        active[job_idx].finish_reason = Some("stop");
                        continue;
                    }
                    let is_greedy = active[job_idx].is_greedy_no_grammar();
                    let last_tok = active[job_idx].last_tok;
                    let step_tok = if is_greedy {
                        session.forward_token_fast(last_tok).map(|(t, _)| t)
                    } else {
                        match session.forward_token(last_tok) {
                            Ok(logits) => {
                                let logits_vec = logits.to_vec();
                                let job = &mut active[job_idx];
                                let hist = session.token_history.clone();
                                let step_c = job.generated.len() as u64;
                                Ok(sample_job_logits(job, &logits_vec, &hist, step_c, think_close_id))
                            }
                            Err(e) => Err(e),
                        }
                    };
                    let _ = session.set_active_addons(ActiveAddonPlan::default());
                    let job = &mut active[job_idx];
                    match step_tok {
                        Ok(t) => {
                            if record_generated_token(job, t, think_close_id, &eos_ids) {
                                if job.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
                                    job.finish_reason = Some("stop");
                                } else if job.generated.len() >= job.req.max_tokens {
                                    job.finish_reason = Some("length");
                                }
                            }
                            emit_utf8_delta(job, tok, job.finish_reason.is_some());
                        }
                        Err(e) => {
                            let _ = job.tx.blocking_send(CohortEvent::Error(e));
                            job.finish_reason = Some("stop");
                        }
                    }
                }
                continue;
            }
            let common_plan = active[decode_indices[0]].req.addon_plan.clone();
            if let Err(e) = session.set_active_addons(common_plan) {
                for &i in &decode_indices {
                    let _ = active[i].tx.blocking_send(CohortEvent::Error(e.clone()));
                    active[i].finish_reason = Some("stop");
                }
                continue;
            }

            let greedy_only = decode_indices
                .iter()
                .all(|&i| active[i].is_greedy_no_grammar());
            let mut raw_slots: Vec<Option<*mut SessionSlot>> = decode_indices
                .iter()
                .map(|&i| {
                    if active[i].slot_in_session {
                        None
                    } else {
                        Some(active[i].slot.as_mut().expect("pooled slot") as *mut SessionSlot)
                    }
                })
                .collect();
            let mut slot_refs: Vec<Option<&mut SessionSlot>> = raw_slots
                .iter_mut()
                .map(|p| p.map(|ptr| unsafe { &mut *ptr }))
                .collect();

            if greedy_only
                && (2..=4).contains(&decode_indices.len())
                && spec_mode != "none"
                && std::env::var_os("BAREKRNL_NO_COHORT_SPEC").is_none()
            {
                let n_act = decode_indices.len();
                let max_rem_cap = decode_indices
                    .iter()
                    .map(|&i| active[i].req.max_tokens.saturating_sub(active[i].generated.len() + 1))
                    .max()
                    .unwrap_or(0);
                let use_conc_dflash = (n_act == 2
                    && std::env::var_os("BAREKRNL_NO_COHORT_DFLASH").is_none())
                    || (n_act == 4 && std::env::var_os("BAREKRNL_CONC4_DFLASH").is_some());
                let conc2_k = std::env::var("BAREKRNL_CONC2_K")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(3);
                let df_k_steps = ((8 / n_act).saturating_sub(1))
                    .min(conc2_k)
                    .min(3)
                    .min(max_rem_cap);
                let all_dflash_warmed = use_conc_dflash
                    && (spec_mode == "dflash" || spec_mode == "auto")
                    && session.dflash_model.is_some()
                    && df_k_steps > 0
                    && slot_refs.iter().all(|sr| match sr.as_deref() {
                        Some(sl) => sl.pos > 0 && sl.dflash_state.as_ref().is_some_and(|st| st.ctx_len >= 4),
                        None => {
                            session.pos > 0
                                && session.dflash_state.as_ref().is_some_and(|st| st.ctx_len >= 4)
                        }
                    });
                let conc_mtp_k = if n_act == 2 {
                    std::env::var("BAREKRNL_CONC2_MTP_K")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(session.plug_calib.conc2_mtp_k)
                } else {
                    std::env::var("BAREKRNL_CONC4_K")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(session.plug_calib.conc4_mtp_k)
                };
                let k_steps = ((8 / n_act).saturating_sub(1))
                    .min(conc_mtp_k)
                    .min(3)
                    .min(max_rem_cap);
                let any_thinking = decode_indices.iter().any(|&i| active[i].in_thinking);
                let slot_mtp_warm: Vec<bool> = if session.model.mtp.is_some()
                    && (spec_mode == "mtp" || spec_mode == "auto")
                    && k_steps > 0
                {
                    slot_refs
                        .iter()
                        .map(|sr| match sr.as_deref() {
                            Some(sl) => sl.pos > 0 && sl.mtp_warmed_pos == sl.pos,
                            None => {
                                session.pos > 0
                                    && session.spec.as_ref().is_some_and(|sp| sp.mtp_warmed_pos == session.pos)
                            }
                        })
                        .collect()
                } else {
                    vec![false; n_act]
                };
                let all_mtp_warmed = !slot_mtp_warm.is_empty() && slot_mtp_warm.iter().all(|&w| w);
                let some_mtp_warmed = !all_mtp_warmed && slot_mtp_warm.iter().any(|&w| w);
                let prefer_conc2_mtp = n_act == 2
                    && spec_mode == "auto"
                    && !any_thinking
                    && all_mtp_warmed
                    && std::env::var_os("BAREKRNL_CONC2_DFLASH").is_none();
                let mut draft_vecs: Vec<Vec<u32>> = Vec::with_capacity(n_act);
                let mut mtp_drafted_flags: Vec<bool> = vec![false; n_act];
                let t_draft0 = Instant::now();
                if all_dflash_warmed && !prefer_conc2_mtp {
                    let last_toks: Vec<u32> = decode_indices.iter().map(|&i| active[i].last_tok).collect();
                    let batched_drafts = session
                        .forward_cohort_dflash_draft(&mut slot_refs, &last_toks, df_k_steps)
                        .unwrap_or_else(|_| vec![Vec::new(); n_act]);
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let slot_cap = active[job_idx]
                            .req
                            .max_tokens
                            .saturating_sub(active[job_idx].generated.len() + 1)
                            .min(
                                active[job_idx]
                                    .thinking_remaining()
                                    .map_or(usize::MAX, |r| r.saturating_sub(1)),
                            );
                        let mut toks = vec![active[job_idx].last_tok];
                        let take = batched_drafts[bi].len().min(slot_cap);
                        toks.extend_from_slice(&batched_drafts[bi][..take]);
                        draft_vecs.push(toks);
                    }
                } else if all_mtp_warmed {
                    let last_toks: Vec<u32> = decode_indices.iter().map(|&i| active[i].last_tok).collect();
                    let batched_drafts = session
                        .forward_cohort_mtp_draft(&mut slot_refs, &last_toks, k_steps)
                        .unwrap_or_else(|_| vec![Vec::new(); n_act]);
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let slot_cap = active[job_idx]
                            .req
                            .max_tokens
                            .saturating_sub(active[job_idx].generated.len() + 1)
                            .min(
                                active[job_idx]
                                    .thinking_remaining()
                                    .map_or(usize::MAX, |r| r.saturating_sub(1)),
                            );
                        let mut toks = vec![active[job_idx].last_tok];
                        let take = batched_drafts[bi].len().min(slot_cap);
                        toks.extend_from_slice(&batched_drafts[bi][..take]);
                        draft_vecs.push(toks);
                        mtp_drafted_flags[bi] = slot_cap > 0;
                    }
                } else if some_mtp_warmed {
                    let mut warm_indices = Vec::new();
                    let mut warm_slots: Vec<Option<&mut SessionSlot>> = Vec::new();
                    let mut warm_toks = Vec::new();
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        if slot_mtp_warm[bi] {
                            warm_indices.push(bi);
                            warm_slots.push(slot_refs[bi].take());
                            warm_toks.push(active[job_idx].last_tok);
                        }
                    }
                    let mtp_res = session
                        .forward_cohort_mtp_draft(&mut warm_slots, &warm_toks, k_steps)
                        .unwrap_or_else(|_| vec![Vec::new(); warm_indices.len()]);
                    for (wi, &bi) in warm_indices.iter().enumerate() {
                        slot_refs[bi] = warm_slots[wi].take();
                    }
                    let mut warm_map = vec![None; n_act];
                    for (wi, &bi) in warm_indices.iter().enumerate() {
                        warm_map[bi] = Some(mtp_res[wi].clone());
                    }
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let job = &active[job_idx];
                        let slot_cap = job
                            .req
                            .max_tokens
                            .saturating_sub(job.generated.len() + 1)
                            .min(
                                job.thinking_remaining()
                                    .map_or(usize::MAX, |r| r.saturating_sub(1)),
                            );
                        let mut toks = vec![job.last_tok];
                        if let Some(ref md) = warm_map[bi] {
                            let take = md.len().min(slot_cap);
                            toks.extend_from_slice(&md[..take]);
                            mtp_drafted_flags[bi] = slot_cap > 0;
                        } else {
                            let cap_d = k_steps.min(job.req.max_tokens.saturating_sub(job.generated.len() + 1));
                            if cap_d > 0 {
                                let mut prop = job.ssd.propose(cap_d, 2, true);
                                if prop.is_empty() {
                                    prop = job.ssd.propose(cap_d, 1, true);
                                }
                                toks.extend(prop.into_iter().take(cap_d));
                            }
                        }
                        draft_vecs.push(toks);
                    }
                } else {
                    let base_m = 8 / n_act;
                    let rem_m = 8 % n_act;
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let job = &active[job_idx];
                        let target_m = base_m + usize::from(bi < rem_m);
                        let cap_d = target_m
                            .saturating_sub(1)
                            .min(job.req.max_tokens.saturating_sub(job.generated.len() + 1))
                            .min(
                                job.thinking_remaining()
                                    .map_or(usize::MAX, |r| r.saturating_sub(1)),
                            );
                        let mut toks = vec![job.last_tok];
                        if cap_d > 0 {
                            let mut prop = job.ssd.propose(cap_d, 2, true);
                            if prop.is_empty() {
                                prop = job.ssd.propose(cap_d, 1, true);
                            }
                            toks.extend(prop.into_iter().take(cap_d));
                        }
                        draft_vecs.push(toks);
                    }
                }
                let draft_ms = t_draft0.elapsed().as_secs_f64() * 1e3;
                if std::env::var_os("BAREKRNL_COHORT_TIMING").is_some() {
                    static CONC_LOG_CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let lc = CONC_LOG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if lc < 12 || lc % 32 == 0 || (n_act > 2 && !all_mtp_warmed && lc % 16 == 0) {
                        let mtp_dbg: Vec<(usize, usize)> = slot_refs
                            .iter()
                            .map(|sr| match sr.as_deref() {
                                Some(sl) => (sl.pos, sl.mtp_warmed_pos),
                                None => (session.pos, session.spec.as_ref().map_or(usize::MAX, |sp| sp.mtp_warmed_pos)),
                            })
                            .collect();
                        eprintln!(
                            "[conc-step {lc}] n_act={n_act} all_df={all_dflash_warmed} all_mtp={all_mtp_warmed} mtp_dbg={mtp_dbg:?} draft_vecs={:?} mode={spec_mode}",
                            draft_vecs.iter().map(|v| v.len()).collect::<Vec<_>>()
                        );
                    }
                }
                let t_vf0 = Instant::now();
                let slot_token_slices: Vec<&[u32]> =
                    draft_vecs.iter().map(|v| v.as_slice()).collect();
                match session.forward_cohort_spec_step(
                    &mut slot_refs,
                    &slot_token_slices,
                    Some(&mtp_drafted_flags),
                ) {
                    Ok(acc_batch) => {
                        if std::env::var_os("BAREKRNL_COHORT_TIMING").is_some() {
                            static VF_LOG_CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                            let lc = VF_LOG_CNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if lc < 12 || lc % 32 == 0 {
                                eprintln!(
                                    "[conc-acc {lc}] vf_ms={:.2} draft_ms={draft_ms:.2} acc={:?}",
                                    t_vf0.elapsed().as_secs_f64() * 1e3,
                                    acc_batch.iter().map(|v| v.len()).collect::<Vec<_>>()
                                );
                            }
                        }
                        for (bi, &job_idx) in decode_indices.iter().enumerate() {
                            let job = &mut active[job_idx];
                            for &t in &acc_batch[bi] {
                                if !record_generated_token(job, t, think_close_id, &eos_ids) {
                                    break;
                                }
                                if job.generated.len() >= job.req.max_tokens {
                                    job.finish_reason = Some("length");
                                    break;
                                }
                            }
                            emit_utf8_delta(job, tok, job.finish_reason.is_some());
                        }
                    }
                    Err(e) => {
                        for &job_idx in &decode_indices {
                            let _ = active[job_idx].tx.blocking_send(CohortEvent::Error(e.clone()));
                            active[job_idx].finish_reason = Some("stop");
                        }
                    }
                }
                continue;
            }

            let step_tokens: Vec<u32> = decode_indices.iter().map(|&i| active[i].last_tok).collect();
            match session.forward_cohort_step(&mut slot_refs, &step_tokens, greedy_only) {
                Ok(CohortStepOut::GreedyAccepted(acc_batch)) => {
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let job = &mut active[job_idx];
                        let t = acc_batch[bi][0];
                        if record_generated_token(job, t, think_close_id, &eos_ids)
                            && job.generated.len() >= job.req.max_tokens
                        {
                            job.finish_reason = Some("length");
                        }
                        emit_utf8_delta(job, tok, job.finish_reason.is_some());
                    }
                }
                Ok(CohortStepOut::Logits(logits_batch)) => {
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let job = &mut active[job_idx];
                        let hist = if job.slot_in_session {
                            session.token_history.clone()
                        } else {
                            job.slot.as_ref().expect("pooled slot").token_history.clone()
                        };
                        let step_c = job.generated.len() as u64;
                        let t = sample_job_logits(job, &logits_batch[bi], &hist, step_c, think_close_id);
                        if record_generated_token(job, t, think_close_id, &eos_ids) {
                            if job.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
                                job.finish_reason = Some("stop");
                            } else if job.generated.len() >= job.req.max_tokens {
                                job.finish_reason = Some("length");
                            }
                        }
                        emit_utf8_delta(job, tok, job.finish_reason.is_some());
                    }
                }
                Err(e) => {
                    for &job_idx in &decode_indices {
                        let _ = active[job_idx].tx.blocking_send(CohortEvent::Error(e.clone()));
                        active[job_idx].finish_reason = Some("stop");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod adaptive_router_tests {
    use super::*;

    #[test]
    fn router_prefers_faster_drafter_per_regime_and_probes() {
        let mut r = AdaptiveDrafterRouter::new();
        assert_eq!(r.choose(true, true), ActiveDrafterKind::DFlash);
        assert_eq!(r.dflash_draft_k(true, 7), 6);
        for _ in 0..4 {
            r.observe(true, ActiveDrafterKind::DFlash, 5, 25.0);
        }
        assert_eq!(r.dflash_draft_k(true, 7), 7);
        assert_eq!(r.choose(true, true), ActiveDrafterKind::DFlash);
        assert!(!r.should_sync_mtp(true, Some(ActiveDrafterKind::DFlash), true, false));

        assert_eq!(r.choose(false, true), ActiveDrafterKind::DFlash);
        assert_eq!(r.dflash_draft_k(false, 7), 3);
        r.observe(false, ActiveDrafterKind::DFlash, 3, 25.0);
        r.observe(false, ActiveDrafterKind::DFlash, 3, 25.0);
        assert_eq!(r.dflash_draft_k(false, 7), 3);
        r.observe(false, ActiveDrafterKind::DFlash, 4, 25.0);
        r.observe(false, ActiveDrafterKind::DFlash, 4, 25.0);
        assert_eq!(r.dflash_draft_k(false, 7), 5);
        r.observe(false, ActiveDrafterKind::DFlash, 5, 25.0);
        r.observe(false, ActiveDrafterKind::DFlash, 5, 25.0);
        assert_eq!(r.dflash_draft_k(false, 7), 7);
        assert!(!r.should_sync_mtp(false, Some(ActiveDrafterKind::DFlash), true, false));
        assert_eq!(r.choose(false, true), ActiveDrafterKind::DFlash);
        for _ in 0..9 {
            r.observe(false, ActiveDrafterKind::DFlash, 1, 25.0);
        }
        assert_eq!(r.dflash_draft_k(false, 7), 3);
        assert!(r.should_sync_mtp(false, Some(ActiveDrafterKind::DFlash), true, false));
        assert!(r.should_sync_mtp(true, None, false, false));
        assert!(r.should_sync_mtp(false, None, false, false));
        assert_eq!(r.choose(false, true), ActiveDrafterKind::Mtp);
        r.observe(false, ActiveDrafterKind::Mtp, 4, 20.0);
        assert_eq!(r.choose(false, true), ActiveDrafterKind::Mtp);
        assert_eq!(r.choose(true, true), ActiveDrafterKind::DFlash);
    }

    #[test]
    fn cohort_conv_desc_offset_is_bank_and_slot_isolated() {
        assert_eq!(cohort_conv_desc_offset(0, 0, 30), 0);
        assert_eq!(cohort_conv_desc_offset(0, 1, 30), 30);
        assert_eq!(cohort_conv_desc_offset(1, 0, 30), 240);
        assert_eq!(cohort_conv_desc_offset(1, 1, 30), 270);
    }

    #[test]
    fn long_requests_wait_for_a_long_stream() {
        let short = 32_768;
        // Two long streams, both busy: the queued long request waits, the short one behind it runs.
        assert_eq!(next_admissible([40_000, 1_000].into_iter(), 2, 2, short), Some(1));
        // A long stream is free: queue order is kept.
        assert_eq!(next_admissible([40_000, 1_000].into_iter(), 1, 2, short), Some(0));
        // Only long requests queued and no long stream free: nothing starts.
        assert_eq!(next_admissible([40_000, 50_000].into_iter(), 2, 2, short), None);
        // Exactly the short context counts as short.
        assert_eq!(next_admissible([short].into_iter(), 2, 2, short), Some(0));
        assert_eq!(next_admissible(std::iter::empty(), 0, 2, short), None);
    }

    #[test]
    fn cohort_pending_flush_rules() {
        assert!(!should_flush_cohort_pending(0, 3, 0, 0, 0, 1, true, false));
        assert!(!should_flush_cohort_pending(2, 3, 1, 1, 3, 3, true, false));
        assert!(should_flush_cohort_pending(2, 3, 1, 1, 3, 1, true, false));
        assert!(should_flush_cohort_pending(2, 3, 1, 1, 2, 3, true, false));
        assert!(should_flush_cohort_pending(2, 3, 0, 1, 3, 3, true, false));
        assert!(should_flush_cohort_pending(2, 3, 1, 1, 3, 3, false, false));
        assert!(should_flush_cohort_pending(2, 0, 1, 1, 0, 3, true, true));
    }
}
