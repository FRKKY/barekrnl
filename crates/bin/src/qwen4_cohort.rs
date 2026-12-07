use crate::qwen4_prefill::{
    HybridRadixCache, MultimodalPrefillInput, PREFILL_CHUNK_CAP, RADIX_CKPT_STRIDE,
};
use crate::qwen4_runner::{
    AttnState, QsaLayerState, Qwen4Session, alloc_attn_states, reset_attn_states_on,
};
use crate::qwen4_spec::{
    DraftCalibration, DraftPlan, VERIFY_MAX_M, run_hc_read_m, run_moe_layer_m, run_qsa_out_m,
    run_qsa_proj_m, run_qsa_slot_kv_attend_m,
};
use barekrnl_amd::HipDevBuf;
use barekrnl_amd::hip_ffi::HIP_MEMCPY_DEVICE_TO_DEVICE;
use barekrnl_amd::qwen4_addons::{ActiveAddonPlan, AddonRegistry};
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
}

unsafe impl Send for SessionSlot {}

impl SessionSlot {
    pub(crate) fn alloc(sess: &Qwen4Session) -> Result<Self, String> {
        let cfg = &sess.model.cfg;
        let ple_bytes = 9 * cfg.hc_count * cfg.hidden_size * 4;
        let ple_hist = HipDevBuf::alloc(sess.rt.api.clone(), ple_bytes)?;
        ple_hist.zero()?;
        let attn_states =
            alloc_attn_states(&sess.rt, &sess.model, sess.kv_init_cap, sess.qsa_kv_f16)?;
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
            sp.state_bank = 0;
            sp.pending_gdn_n = 0;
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

impl Qwen4Session {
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
            self.flush_pending_gdn_commit()?;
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
        let mtp = self.model.mtp.as_ref().unwrap();
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let stream = self.rt.stream;
        let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;

        let mut out_drafts: Vec<Vec<u32>> = vec![Vec::with_capacity(k_steps); b_cnt];
        let mut cur_toks: Vec<u32> = last_tokens.to_vec();

        for step in 0..k_steps {
            let tok_slice = unsafe {
                std::slice::from_raw_parts_mut(sp.tokens_m_uma.host_ptr() as *mut i32, b_cnt)
            };
            for (dst, &src) in tok_slice.iter_mut().zip(cur_toks.iter()) {
                *dst = src as i32;
            }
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
                    None,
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
            self.rt
                .launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, b_cnt, stream)?;
            let use_q2_head = sp.mtp_lm_q2_data.is_some()
                && sp.mtp_lm_q2_sc.is_some()
                && std::env::var_os("BAREKRNL_MTP_FULL_VOCAB").is_none();
            let eval_vocab = if use_q2_head {
                65536usize.min(cfg.vocab_size)
            } else {
                cfg.vocab_size
            };
            if use_q2_head {
                let q2p_base = sp.mtp_lm_q2_data.as_ref().unwrap().ptr;
                let scp_base = sp.mtp_lm_q2_sc.as_ref().unwrap().ptr;
                let mut rows_i = eval_vocab as i32;
                let mut cols_i = d as i32;
                for slot_idx in 0..b_cnt {
                    let mut q2p = q2p_base;
                    let mut scp = scp_base;
                    let mut xhp = sp.xh_lm_m.ptr + (slot_idx * d * 2) as u64;
                    let mut lp = sp.logits_m.ptr + (slot_idx * eval_vocab * 4) as u64;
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
                }
            } else {
                self.rt.launch_exl3_ring_flow_m(
                    rg_lm.jobs_dev.ptr,
                    rg_lm.items_dev.ptr,
                    rg_lm.n_items,
                    b_cnt as i32,
                    rg_lm.grid_x,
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
            )?;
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
            self.flush_pending_gdn_commit()?;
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
        let sp = self.spec.as_ref().unwrap();
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let stream = self.rt.stream;
        let gemv_k = if m_toks > 4 {
            "gemv_f16_m8_part_f32"
        } else {
            "gemv_f16_m_part_f32"
        };

        let tok_slice =
            unsafe { std::slice::from_raw_parts_mut(sp.tokens_m_uma.host_ptr() as *mut i32, m_toks) };
        for (dst, &src) in tok_slice.iter_mut().zip(flat_tokens.iter()) {
            *dst = src as i32;
        }
        if let Some(ptbl) = self.model.ple_table() {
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

            if slots.len() >= 2 && m_toks > 8 {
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

        let ple_target_layer = cfg.ple_layer_ids.first().map(|id| id.saturating_sub(1));
        let mut gdn_idx = 0usize;
        let use_f16_state = self.adaptive.gdn_f16;
        let gdn_fused_k = if use_f16_state {
            "gdn_verify_fused_m_f16state_f32"
        } else {
            "gdn_verify_fused_m_f32"
        };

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
                    let mut p0i = s_pos as i32;
                    let mut mi_slot = m_i as i32;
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

            run_hc_read_m(self, sp, &layer.attn_hc, sp.x_m.ptr, m_toks, stream)?;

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
                    self.rt
                        .launch_hadamard128_in_m(sp.x_m.ptr, 0, &slots_in, d as i32, m_toks, stream)?;
                    let rg_in = sp.layer_ring_in_m[l]
                        .as_ref()
                        .ok_or("missing cohort GDN ring_in")?;
                    self.rt.launch_exl3_ring_flow_m(
                        rg_in.jobs_dev.ptr,
                        rg_in.items_dev.ptr,
                        rg_in.n_items,
                        m_toks as i32,
                        rg_in.grid_x,
                        stream,
                    )?;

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
                        let mut step_meta = 0u64;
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
                            &mut di as *mut _ as *mut c_void,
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
                            (128, 1, 1),
                            0,
                            stream,
                            &mut gf_args,
                        )?;
                        if m_i == 1 {
                            let mut cdim = qkv_dim as i32;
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

                    let rg_out = sp.layer_ring_out_m[l]
                        .as_ref()
                        .ok_or("missing cohort GDN ring_out")?;
                    self.rt.launch_exl3_ring_flow_m(
                        rg_out.jobs_dev.ptr,
                        rg_out.items_dev.ptr,
                        rg_out.n_items,
                        m_toks as i32,
                        rg_out.grid_x,
                        stream,
                    )?;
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
                            None,
                            slot_offsets[slot_idx],
                            slot_tokens[slot_idx].len(),
                            false,
                            stream,
                        )?;
                    }
                    run_qsa_out_m(self, sp, o_proj, &sp.layer_ring_out_m[l], m_toks, stream)?;
                }
            }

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
        }

        run_hc_read_m(self, sp, &self.model.final_hc, sp.x_m.ptr, m_toks, stream)?;
        let lm_slots = [(
            self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr),
            sp.xh_lm_m.ptr,
        )];
        self.rt
            .launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, m_toks, stream)?;
        let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;
        self.rt.launch_exl3_ring_flow_m(
            rg_lm.jobs_dev.ptr,
            rg_lm.items_dev.ptr,
            rg_lm.n_items,
            m_toks as i32,
            rg_lm.grid_x,
            stream,
        )?;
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
            let ids = unsafe {
                std::slice::from_raw_parts(sp.acc_tokens_uma.host_ptr() as *const u32, m_toks)
            };
            self.rt.sync_stream_fast()?;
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
            for (slot_idx, slot) in slots.iter().enumerate() {
                let m_i = slot_tokens[slot_idx].len();
                if m_i <= 1 {
                    continue;
                }
                need_commit_sync = true;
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
                        let mut rq = sp.qkv_raw_m_layers[cg_idx].ptr + (off * qkv_dim * 4) as u64;
                        let mut ch = gst.conv_hist.ptr;
                        let mut cdim = qkv_dim as i32;
                        let mut p0i = s_pos as i32;
                        let mut nai = n_acc as i32;
                        let mut cc_args = [
                            &mut ch as *mut _ as *mut c_void,
                            &mut rq as *mut _ as *mut c_void,
                            &mut cdim as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut nai as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "gdn_conv_commit_k_f32",
                            ((qkv_dim as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut cc_args,
                        )?;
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
                        let mut zero_i = 0i32;
                        let mut one_i = 1i32;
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
                            &mut one_i as *mut _ as *mut c_void,
                            &mut zero_i as *mut _ as *mut c_void,
                            &mut zero_i as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            gdn_fused_k,
                            (v_heads as u32, 1, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut cf_args,
                        )?;
                        cg_idx += 1;
                    }
                }
            }
            if need_commit_sync {
                self.rt.sync_stream_fast()?;
            }

            if self.model.mtp.is_some() {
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

                let mut did_mtp_sync = false;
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
                        did_mtp_sync = true;
                        let first_tok = [stoks[0]];
                        if let Some(sl) = slots[slot_idx].as_deref() {
                            self.sync_mtp_batch_into_qsa(
                                sl.mtp_qsa_state.as_ref(),
                                slot_h_ptr,
                                &first_tok,
                                old_pos - 1,
                            )?;
                        } else {
                            self.sync_mtp_batch_into_qsa(None, slot_h_ptr, &first_tok, old_pos - 1)?;
                        }
                    }
                    if n_acc >= 2 {
                        did_mtp_sync = true;
                        let src_h = pending_h_ptr + (off * row_bytes) as u64;
                        if let Some(sl) = slots[slot_idx].as_deref() {
                            self.sync_mtp_batch_into_qsa(
                                sl.mtp_qsa_state.as_ref(),
                                src_h,
                                &acc[..n_acc - 1],
                                old_pos,
                            )?;
                        } else {
                            self.sync_mtp_batch_into_qsa(None, src_h, &acc[..n_acc - 1], old_pos)?;
                        }
                    }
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
                if did_mtp_sync {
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

pub enum CohortEvent {
    Delta(Vec<u8>),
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

pub struct CohortRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub sampling: SamplingParams,
    pub json_schema: Option<serde_json::Value>,
    pub stop_sequences: Vec<String>,
    pub enable_thinking: bool,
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
    finish_reason: Option<&'static str>,
}

impl ActiveJob {
    fn is_greedy_no_grammar(&self) -> bool {
        self.req.sampling.temperature <= 0.0
            && (self.req.sampling.repetition_penalty - 1.0).abs() <= 1e-6
            && self.req.sampling.frequency_penalty.abs() <= 1e-6
            && self.req.sampling.presence_penalty.abs() <= 1e-6
            && self.req.sampling.logit_bias.is_empty()
            && self.grammar.is_none()
            && self.req.stop_sequences.is_empty()
    }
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
        let _ = session.reset_state();
        job.slot_in_session = false;
        reset_session = true;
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
    session_clean: &mut bool,
) -> Result<(), String> {
    if active[target_idx].slot_in_session {
        *session_clean = false;
        return Ok(());
    }
    session.flush_pending_gdn_commit()?;
    session.flush_pending_mtp_sync()?;
    let _ = session.ensure_spec_state();
    let mut s = active[target_idx]
        .slot
        .take()
        .ok_or("target cohort slot missing")?;
    s.swap_with_session(session);
    active[target_idx].slot_in_session = true;
    *session_clean = false;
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
}

impl CohortScheduler {
    pub fn addons(&self) -> Option<&Arc<RwLock<AddonRegistry>>> {
        self.addons.as_ref()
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

        std::thread::Builder::new()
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

        std::thread::Builder::new()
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
        let mut radix = HybridRadixCache::with_budget(128, prefix_cache_mib.max(64) * 1024 * 1024);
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
        let mut active: Vec<ActiveJob> = Vec::new();
        let mut pending: VecDeque<CohortSubmit> = VecDeque::new();
        let mut grammar_eng: Option<GrammarEngine> = None;
        let eos = session.model.cfg.eos_token_id;
        let mut eos_ids = tok.eos_ids.clone();
        if !eos_ids.contains(&eos) {
            eos_ids.push(eos);
        }
        let mut draft_cal = DraftCalibration::new();
        let mut session_clean = true;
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
                    }
                    Err(_) => break,
                }
            }

            // Admit queued requests up to `max_sessions`, using `session` primary state for Slot 0
            // and pre-allocated `SessionSlot`s from `pool` for additional concurrent requests.
            while active.len() < max_sessions {
                let Some(sub) = pending.pop_front() else {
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
                    if !session_clean
                        && let Err(e) = session.reset_state()
                    {
                        let _ = sub.tx.blocking_send(CohortEvent::Error(e));
                        continue;
                    }
                    session_clean = false;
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
                        && ensure_idx_in_session(&mut active, &mut pool, cur_idx, session, &mut session_clean).is_ok()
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
                    if finish_job(
                        &mut done_job,
                        &mut pool,
                        session,
                        &mut radix,
                        tok,
                        &total_reqs,
                        &total_toks,
                    ) {
                        session_clean = true;
                    }
                } else {
                    idx += 1;
                }
            }
            active_cnt.store(active.len() as u64, Ordering::Relaxed);
            if active.is_empty() {
                continue;
            }

            // 1. Progress at most ONE 256-token prefill chunk on one prefilling request (chunked prefill interleaving).
            if let Some(pf_idx) = active.iter().position(|j| !j.prefill_done) {
                let solo_now = active.len() == 1 && pending.is_empty();
                let mut defer_mtp_toks = false;
                let res = (|| -> Result<(), String> {
                    ensure_idx_in_session(&mut active, &mut pool, pf_idx, session, &mut session_clean)?;
                    let job = &mut active[pf_idx];
                    session.set_active_addons(job.req.addon_plan.clone())?;
                    let has_addon_mods = job.req.addon_plan.has_forward_mods();
                    let plen = job.req.prompt_tokens.len();
                    let (is_last, mut next_tok) = if solo_now && job.prefill_cursor == 0 {
                        let want_dflash = !has_addon_mods
                            && (spec_mode == "dflash" || spec_mode == "auto")
                            && job.req.max_tokens > 1
                            && session.dflash_model.is_some();
                        let want_mtp = !has_addon_mods
                            && job.req.mm.is_none()
                            && (!want_dflash || plen <= 256)
                            && spec_mode != "none"
                            && job.req.max_tokens > 1
                            && session.model.mtp.is_some()
                            && session.spec.is_some();
                        let defer_mtp = want_mtp && plen <= PREFILL_CHUNK_CAP;
                        defer_mtp_toks = defer_mtp;
                        let (ftok, cached, _) = session.prefill_chunked_with_mtp_mode_dflash_mm(
                            &job.req.prompt_tokens,
                            Some(&mut radix),
                            want_mtp && !defer_mtp,
                            defer_mtp,
                            want_dflash,
                            job.req.mm.as_ref(),
                        )?;
                        job.prefill_cursor = plen;
                        job.cached_prefix = cached;
                        (true, ftok)
                    } else {
                        if job.prefill_cursor == 0
                            && job.req.addon_plan.loop_active.is_none()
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
                        session.ensure_prefill_workspace(end - cur)?;
                        let (ftok, _) = session.run_prefill_chunk_with_ckpt_mode_mm(
                            &job.req.prompt_tokens[cur..end],
                            is_last,
                            None,
                            want_mtp_interleave,
                            false,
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
                                let mask = job.grammar.as_mut().and_then(|g| g.next_mask().ok());
                                let out = canonical_sample(
                                    &logits,
                                    &session.token_history,
                                    &job.req.sampling,
                                    mask.as_ref(),
                                    0,
                                    0,
                                );
                                next_tok = out.token_id;
                                if let Some(ref mut g) = job.grammar {
                                    let _ = g.commit_token(next_tok);
                                }
                            }
                            job.prefill_done = true;
                            job.t_decode0 = Some(Instant::now());
                            job.last_tok = next_tok;
                            if eos_ids.contains(&next_tok) {
                                job.finish_reason = Some("stop");
                            } else {
                                job.generated.push(next_tok);
                                job.ssd.ingest(&[next_tok]);
                                emit_utf8_delta(job, tok, false);
                                if job.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
                                    job.finish_reason = Some("stop");
                                } else if job.generated.len() >= job.req.max_tokens {
                                    job.finish_reason = Some("length");
                                } else if defer_mtp_toks && job.cached_prefix == 0 {
                                    let _ = session.warm_mtp_from_prefill_h_chunk(&job.req.prompt_tokens);
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    let mut err_job = active.swap_remove(pf_idx);
                    let _ = err_job.tx.blocking_send(CohortEvent::Error(e));
                    if release_job_slot(&mut err_job, &mut pool, session, &mut radix, false) {
                        session_clean = true;
                    }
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
                && !active[0].req.addon_plan.has_forward_mods()
            {
                if !active[0].slot_in_session
                    && let Err(e) = ensure_idx_in_session(&mut active, &mut pool, 0, session, &mut session_clean)
                {
                    let _ = active[0].tx.blocking_send(CohortEvent::Error(e));
                    active[0].finish_reason = Some("stop");
                    continue;
                }
                let is_greedy = active[0].is_greedy_no_grammar();
                let rem = active[0].req.max_tokens - active[0].generated.len();
                let dflash_ready = (spec_mode == "dflash" || spec_mode == "auto") && session.dflash_ready();
                let mtp_ready = !dflash_ready
                    && (spec_mode == "mtp" || spec_mode == "auto")
                    && session.model.mtp.is_some()
                    && session
                        .spec
                        .as_ref()
                        .is_some_and(|sp| sp.mtp_warmed_pos == session.pos);

                if is_greedy {
                    let job = &mut active[0];
                    let df_cap = session
                        .dflash_model
                        .as_ref()
                        .map_or(0, |m| m.cfg.block_size.saturating_sub(1));
                    let max_d = (if dflash_ready { df_cap.max(6) } else { 6 })
                        .min(rem.saturating_sub(1))
                        .min(VERIFY_MAX_M - 1);
                    let mut mtp_drafted_step0 = false;
                    let mut dflash_drafted = false;
                    let plan = if max_d == 0 {
                        DraftPlan {
                            tokens: Vec::new(),
                            branch_b_start: 0,
                            margin_buckets: Vec::new(),
                        }
                    } else if dflash_ready {
                        let df_d = df_cap.min(rem.saturating_sub(1)).min(VERIFY_MAX_M - 1);
                        let sam_df = if spec_mode == "auto" {
                            job.ssd.propose(max_d, 3, false)
                        } else {
                            Vec::new()
                        };
                        if spec_mode == "auto" && sam_df.len() >= 6 {
                            DraftPlan {
                                tokens: sam_df,
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            }
                        } else if df_d > 0 {
                            dflash_drafted = true;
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
                    } else if spec_mode == "auto" {
                        let ssd_hit = job.ssd.propose(max_d, 3, false);
                        if ssd_hit.len() >= 4 {
                            DraftPlan {
                                tokens: ssd_hit,
                                branch_b_start: 0,
                                margin_buckets: Vec::new(),
                            }
                        } else if mtp_ready {
                            mtp_drafted_step0 = true;
                            session
                                .mtp_draft_chain_tree(job.last_tok, max_d, &draft_cal)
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
                    } else if spec_mode == "mtp" && mtp_ready {
                        mtp_drafted_step0 = true;
                        session
                            .mtp_draft_chain_tree(job.last_tok, max_d, &draft_cal)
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
                    if mtp_ready && !mtp_drafted_step0 && session.pos > 0 {
                        let h_last = session.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                        let _ = session.sync_mtp_batch(h_last, &[job.last_tok], session.pos - 1);
                    }
                    let tv0 = Instant::now();
                    match session.verify_and_commit_greedy_tree(job.last_tok, &plan) {
                        Ok((accepted, _, did_overlap)) => {
                            let step_verify_ms = tv0.elapsed().as_secs_f32() * 1e3;
                            let n_acc_drafts = accepted.len().saturating_sub(1);
                            draft_cal.observe(&plan.margin_buckets, plan.margin_buckets.len(), n_acc_drafts);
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
                                if dflash_drafted {
                                    dflash_calls.fetch_add(1, Ordering::Relaxed);
                                    dflash_acc_toks.fetch_add(accepted.len() as u64, Ordering::Relaxed);
                                }
                            } else if session.model.mtp.is_some()
                                && accepted.len() >= 2
                                && (!did_overlap || !mtp_drafted_step0)
                            {
                                let n_sync = accepted.len() - 1;
                                let base_p = session.pos - accepted.len();
                                let hm_ptr = session.spec.as_ref().unwrap().h_m.ptr;
                                let _ = session.sync_mtp_batch(hm_ptr, &accepted[..n_sync], base_p);
                            }
                            if let Some(ref mut sp) = session.spec {
                                sp.draft_costs.observe_verify(plan.tokens.len(), step_verify_ms);
                                if mtp_ready {
                                    sp.mtp_warmed_pos = session.pos;
                                }
                            }
                            for &t in &accepted {
                                job.last_tok = t;
                                if eos_ids.contains(&t) {
                                    job.finish_reason = Some("stop");
                                    break;
                                }
                                job.generated.push(t);
                                job.ssd.ingest(&[t]);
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
                    let cap_d = if dflash_ready {
                        session
                            .dflash_model
                            .as_ref()
                            .map_or(4, |m| m.cfg.block_size.saturating_sub(1))
                            .min(VERIFY_MAX_M - 1)
                    } else if job.req.sampling.temperature > 0.0 {
                        2usize
                    } else {
                        4usize
                    };
                    let max_d = cap_d.min(rem.saturating_sub(1));
                    let step_counter = job.generated.len() as u64;
                    let hist_snap = session.token_history.clone();
                    let mut mtp_drafted_step0 = false;
                    let mut dflash_drafted = false;
                    let (drafts, q_probs) = if max_d == 0 {
                        (Vec::new(), Vec::new())
                    } else if dflash_ready {
                        dflash_drafted = true;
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
                    if mtp_ready && !mtp_drafted_step0 && session.pos > 0 {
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
                                if dflash_drafted {
                                    dflash_calls.fetch_add(1, Ordering::Relaxed);
                                    dflash_acc_toks.fetch_add(accepted.len() as u64, Ordering::Relaxed);
                                }
                            } else if session.model.mtp.is_some() && accepted.len() >= 2 {
                                let n_sync = accepted.len() - 1;
                                let base_p = session.pos - accepted.len();
                                let hm_ptr = session.spec.as_ref().unwrap().h_m.ptr;
                                let _ = session.sync_mtp_batch(hm_ptr, &accepted[..n_sync], base_p);
                            }
                            if let Some(ref mut sp) = session.spec && mtp_ready {
                                sp.mtp_warmed_pos = session.pos;
                            }
                            for &t in &accepted {
                                job.last_tok = t;
                                if eos_ids.contains(&t) {
                                    job.finish_reason = Some("stop");
                                    break;
                                }
                                job.generated.push(t);
                                job.ssd.ingest(&[t]);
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

            if decode_indices.iter().any(|&i| active[i].req.addon_plan.has_forward_mods()) {
                for &job_idx in &decode_indices {
                    if let Err(e) = ensure_idx_in_session(&mut active, &mut pool, job_idx, session, &mut session_clean) {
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
                                let mask = job.grammar.as_mut().and_then(|g| g.next_mask().ok());
                                let sampled = canonical_sample(
                                    &logits_vec,
                                    &session.token_history,
                                    &job.req.sampling,
                                    mask.as_ref(),
                                    job.generated.len() as u64,
                                    0,
                                );
                                if let Some(ref mut g) = job.grammar {
                                    let _ = g.commit_token(sampled.token_id);
                                }
                                Ok(sampled.token_id)
                            }
                            Err(e) => Err(e),
                        }
                    };
                    let _ = session.set_active_addons(ActiveAddonPlan::default());
                    let job = &mut active[job_idx];
                    match step_tok {
                        Ok(t) => {
                            job.last_tok = t;
                            if eos_ids.contains(&t) {
                                job.finish_reason = Some("stop");
                            } else {
                                job.generated.push(t);
                                job.ssd.ingest(&[t]);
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
            let _ = session.set_active_addons(ActiveAddonPlan::default());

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
                let min_rem_cap = decode_indices
                    .iter()
                    .map(|&i| active[i].req.max_tokens.saturating_sub(active[i].generated.len() + 1))
                    .min()
                    .unwrap_or(0);
                let k_steps = ((8 / n_act).saturating_sub(1)).min(2).min(min_rem_cap);
                let all_mtp_warmed = session.model.mtp.is_some()
                    && (spec_mode == "mtp" || spec_mode == "auto")
                    && k_steps > 0
                    && slot_refs.iter().all(|sr| match sr.as_deref() {
                        Some(sl) => sl.pos > 0 && sl.mtp_warmed_pos == sl.pos,
                        None => {
                            session.pos > 0
                                && session.spec.as_ref().is_some_and(|sp| sp.mtp_warmed_pos == session.pos)
                        }
                    });
                let mut draft_vecs: Vec<Vec<u32>> = Vec::with_capacity(n_act);
                let mut mtp_drafted_flags: Vec<bool> = vec![false; n_act];
                if all_mtp_warmed {
                    let last_toks: Vec<u32> = decode_indices.iter().map(|&i| active[i].last_tok).collect();
                    let batched_drafts = session
                        .forward_cohort_mtp_draft(&mut slot_refs, &last_toks, k_steps)
                        .unwrap_or_else(|_| vec![Vec::new(); n_act]);
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let mut toks = vec![active[job_idx].last_tok];
                        toks.extend_from_slice(&batched_drafts[bi]);
                        draft_vecs.push(toks);
                        mtp_drafted_flags[bi] = true;
                    }
                } else {
                    let base_m = 8 / n_act;
                    let rem_m = 8 % n_act;
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let job = &active[job_idx];
                        let target_m = base_m + usize::from(bi < rem_m);
                        let cap_d = target_m
                            .saturating_sub(1)
                            .min(job.req.max_tokens.saturating_sub(job.generated.len() + 1));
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
                let slot_token_slices: Vec<&[u32]> =
                    draft_vecs.iter().map(|v| v.as_slice()).collect();
                match session.forward_cohort_spec_step(
                    &mut slot_refs,
                    &slot_token_slices,
                    Some(&mtp_drafted_flags),
                ) {
                    Ok(acc_batch) => {
                        for (bi, &job_idx) in decode_indices.iter().enumerate() {
                            let job = &mut active[job_idx];
                            for &t in &acc_batch[bi] {
                                job.last_tok = t;
                                if eos_ids.contains(&t) {
                                    job.finish_reason = Some("stop");
                                    break;
                                }
                                job.generated.push(t);
                                job.ssd.ingest(&[t]);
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
                        job.last_tok = t;
                        if eos_ids.contains(&t) {
                            job.finish_reason = Some("stop");
                        } else {
                            job.generated.push(t);
                            job.ssd.ingest(&[t]);
                            if job.generated.len() >= job.req.max_tokens {
                                job.finish_reason = Some("length");
                            }
                        }
                        emit_utf8_delta(job, tok, job.finish_reason.is_some());
                    }
                }
                Ok(CohortStepOut::Logits(logits_batch)) => {
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        let job = &mut active[job_idx];
                        let mask = job.grammar.as_mut().and_then(|g| g.next_mask().ok());
                        let hist = if job.slot_in_session {
                            &session.token_history
                        } else {
                            &job.slot.as_ref().expect("pooled slot").token_history
                        };
                        let sampled = canonical_sample(
                            &logits_batch[bi],
                            hist,
                            &job.req.sampling,
                            mask.as_ref(),
                            job.generated.len() as u64,
                            0,
                        );
                        let t = sampled.token_id;
                        job.last_tok = t;
                        if eos_ids.contains(&t) {
                            job.finish_reason = Some("stop");
                        } else {
                            if let Some(ref mut g) = job.grammar {
                                let _ = g.commit_token(t);
                            }
                            job.generated.push(t);
                            job.ssd.ingest(&[t]);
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
