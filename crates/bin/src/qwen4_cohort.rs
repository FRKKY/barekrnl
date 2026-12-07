use crate::qwen4_prefill::{HybridRadixCache, RADIX_CKPT_STRIDE};
use crate::qwen4_runner::{AttnState, Qwen4Session, alloc_attn_states, reset_attn_states};
use crate::qwen4_spec::{
    DraftCalibration, DraftPlan, VERIFY_MAX_M, run_hc_read_m, run_moe_layer_m, run_qsa_out_m,
    run_qsa_proj_m, run_qsa_slot_kv_attend_m,
};
use barekrnl_amd::HipDevBuf;
use barekrnl_amd::qwen4_model::Qwen4AttnWeights;
use barekrnl_core::traits::UnifiedBuffer;
use barekrnl_decode::spec::SsdL3Drafter;
use barekrnl_decode::{
    GrammarEngine, GrammarSession, SamplingParams, Tokenizer, canonical_sample,
};
use std::collections::VecDeque;
use std::os::raw::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::time::Instant;
use tokio::sync::mpsc as tokio_mpsc;

pub const MAX_COHORT_SESSIONS: usize = 8;
const PREFILL_INTERLEAVE_CHUNK: usize = 256;

/// Isolated per-session KV + GDN + PLE recurrent GPU buffers.
pub(crate) struct SessionSlot {
    pub(crate) attn_states: Vec<AttnState>,
    pub(crate) ple_hist: HipDevBuf,
    pub(crate) pos: usize,
    pub(crate) token_history: Vec<u32>,
    pub(crate) resident_tokens: Vec<u32>,
}

unsafe impl Send for SessionSlot {}

impl SessionSlot {
    pub(crate) fn alloc(sess: &Qwen4Session) -> Result<Self, String> {
        let cfg = &sess.model.cfg;
        let ple_bytes = 9 * cfg.hc_count * cfg.hidden_size * 4;
        let ple_hist = HipDevBuf::alloc(sess.rt.api.clone(), ple_bytes)?;
        ple_hist.zero()?;
        let attn_states =
            alloc_attn_states(&sess.rt, &sess.model, sess.max_seq, sess.qsa_kv_f16)?;
        Ok(Self {
            attn_states,
            ple_hist,
            pos: 0,
            token_history: Vec::with_capacity(1024),
            resident_tokens: Vec::new(),
        })
    }

    pub(crate) fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        self.token_history.clear();
        self.ple_hist.zero()?;
        reset_attn_states(&self.attn_states)
    }

    pub(crate) fn swap_with_session(&mut self, sess: &mut Qwen4Session) {
        std::mem::swap(&mut self.attn_states, &mut sess.attn_states);
        std::mem::swap(&mut self.ple_hist, &mut sess.ple_hist);
        std::mem::swap(&mut self.pos, &mut sess.pos);
        std::mem::swap(&mut self.token_history, &mut sess.token_history);
        std::mem::swap(&mut self.resident_tokens, &mut sess.resident_tokens);
        sess.invalidate_spec_graphs();
        if let Ok(mut cache) = sess.rt.graphs.lock() {
            cache.invalidate(sess.dense_graph_key);
        }
        if let Some(ref mut sp) = sess.spec {
            sp.mtp_warmed_pos = usize::MAX;
            sp.state_bank = 0;
            sp.pending_gdn_n = 0;
            sp.mtp_pending_tokens.clear();
        }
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
        self.forward_cohort_core(slots, &slices, greedy_only)
    }

    /// Execute one batched multi-session speculative verify+commit step (`sum(slot_tokens[i].len()) <= 8`).
    /// Each slot `i` passes `[anchor_tok, draft_0, ...]`; verified tokens commit into each slot's
    /// private QSA/GDN/PLE state without cross-slot interference.
    pub(crate) fn forward_cohort_spec_step(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        slot_tokens: &[&[u32]],
    ) -> Result<Vec<Vec<u32>>, String> {
        match self.forward_cohort_core(slots, slot_tokens, true)? {
            CohortStepOut::GreedyAccepted(acc) => Ok(acc),
            CohortStepOut::Logits(_) => Err("unreachable logits in greedy spec cohort".into()),
        }
    }

    fn forward_cohort_core(
        &mut self,
        slots: &mut [Option<&mut SessionSlot>],
        slot_tokens: &[&[u32]],
        greedy_only: bool,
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
        if let Some(ref ptbl) = self.model.ple_table {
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

            if slots.len() >= 2 {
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
                let (s_pos, s_hist) = match slots[0].as_deref() {
                    Some(slot) => (slot.pos, slot.token_history.as_slice()),
                    None => (self.pos, self.token_history.as_slice()),
                };
                gather_slot(slot_tokens[0], s_pos, s_hist, ple_host)?;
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
                        let (ast, s_pos) = match slot.as_deref() {
                            Some(sl) => (&sl.attn_states[l], sl.pos),
                            None => (&self.attn_states[l], self.pos),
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
) {
    if job.slot_in_session {
        let _ = session.flush_pending_gdn_commit();
        let _ = session.flush_pending_mtp_sync();
        let should_capture = capture_ckpt
            && !job.req.prompt_tokens.is_empty()
            && session.pos >= RADIX_CKPT_STRIDE
            && job.generated.len() > 16;
        if should_capture && let Ok(ckpt) = session.capture_hybrid_checkpoint() {
            radix.insert_checkpoint(&session.token_history, ckpt);
        }
        let _ = session.reset_state();
        job.slot_in_session = false;
    } else if let Some(mut s) = job.slot.take() {
        let _ = s.reset();
        pool.push(s);
    }
}

fn finish_job(
    job: &mut ActiveJob,
    pool: &mut Vec<SessionSlot>,
    session: &mut Qwen4Session,
    radix: &mut HybridRadixCache,
    tok: &Tokenizer,
    total_reqs: &AtomicU64,
    total_toks: &AtomicU64,
) {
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
    release_job_slot(job, pool, session, radix, true);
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
        let _ = s.reset();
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
}

impl CohortScheduler {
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

        let a_cnt = active_sessions.clone();
        let q_cnt = queued_sessions.clone();
        let tr_cnt = total_requests.clone();
        let tt_cnt = total_tokens.clone();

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

        Arc::new(Self {
            submit_tx,
            max_sessions: max_s,
            active_sessions,
            queued_sessions,
            total_requests,
            total_tokens,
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
    ) {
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

        loop {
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
                    if let Err(e) = session.reset_state() {
                        let _ = sub.tx.blocking_send(CohortEvent::Error(e));
                        continue;
                    }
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
                    if let Err(e) = s.reset() {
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
                    && let Some(ckpt) = radix.match_prefix_any(&active[cur_idx].req.prompt_tokens)
                {
                    let safe_len = ckpt
                        .kv_len
                        .min(active[cur_idx].req.prompt_tokens.len().saturating_sub(1));
                    if safe_len > 0
                        && ensure_idx_in_session(&mut active, &mut pool, cur_idx, session).is_ok()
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
                    finish_job(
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

            // 1. Progress at most ONE 256-token prefill chunk on one prefilling request (chunked prefill interleaving).
            if let Some(pf_idx) = active.iter().position(|j| !j.prefill_done) {
                let solo_now = active.len() == 1 && pending.is_empty();
                let res = (|| -> Result<(), String> {
                    ensure_idx_in_session(&mut active, &mut pool, pf_idx, session)?;
                    let job = &mut active[pf_idx];
                    let plen = job.req.prompt_tokens.len();
                    let (is_last, mut next_tok) = if solo_now && job.prefill_cursor == 0 {
                        let (ftok, cached, _) =
                            session.prefill_chunked(&job.req.prompt_tokens, Some(&mut radix))?;
                        job.prefill_cursor = plen;
                        job.cached_prefix = cached;
                        (true, ftok)
                    } else {
                        if job.prefill_cursor == 0
                            && let Some(ckpt) = radix.match_prefix_any(&job.req.prompt_tokens)
                        {
                            let safe_len = ckpt.kv_len.min(plen.saturating_sub(1));
                            if safe_len > 0 && session.restore_hybrid_checkpoint(&ckpt).is_ok() {
                                job.prefill_cursor = safe_len;
                                job.cached_prefix = safe_len;
                            }
                        }
                        let end = (job.prefill_cursor + PREFILL_INTERLEAVE_CHUNK).min(plen);
                        let is_last = end == plen;
                        session.ensure_prefill_workspace(end - job.prefill_cursor)?;
                        let (ftok, _) = session.run_prefill_chunk_with_ckpt_mode(
                            &job.req.prompt_tokens[job.prefill_cursor..end],
                            is_last,
                            None,
                            false,
                        )?;
                        job.prefill_cursor = end;
                        if end.is_multiple_of(RADIX_CKPT_STRIDE)
                            && let Ok(ckpt) = session.capture_hybrid_checkpoint()
                        {
                            radix.insert_checkpoint(&job.req.prompt_tokens[..end], ckpt);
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
                                }
                            }
                        }
                    }
                    Ok(())
                })();
                if let Err(e) = res {
                    let mut err_job = active.swap_remove(pf_idx);
                    let _ = err_job.tx.blocking_send(CohortEvent::Error(e));
                    release_job_slot(&mut err_job, &mut pool, session, &mut radix, false);
                    continue;
                }
            }

            // 2. Solo speculative step when `active.len() == 1` and ready and greedy.
            if active.len() == 1 && active[0].prefill_done && active[0].finish_reason.is_none() && active[0].is_greedy_no_grammar() {
                if !active[0].slot_in_session
                    && let Err(e) = ensure_idx_in_session(&mut active, &mut pool, 0, session)
                {
                    let _ = active[0].tx.blocking_send(CohortEvent::Error(e));
                    active[0].finish_reason = Some("stop");
                    continue;
                }
                let job = &mut active[0];
                let rem = job.req.max_tokens - job.generated.len();
                let max_d = 6usize.min(rem.saturating_sub(1)).min(VERIFY_MAX_M - 1);
                let mtp_ready = (spec_mode == "mtp" || spec_mode == "auto")
                    && session.model.mtp.is_some()
                    && session
                        .spec
                        .as_ref()
                        .is_some_and(|sp| sp.mtp_warmed_pos == session.pos);
                let plan = if max_d == 0 {
                    DraftPlan {
                        tokens: Vec::new(),
                        branch_b_start: 0,
                        margin_buckets: Vec::new(),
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
                let tv0 = Instant::now();
                match session.verify_and_commit_greedy_tree(job.last_tok, &plan) {
                    Ok((accepted, _, did_overlap)) => {
                        let step_verify_ms = tv0.elapsed().as_secs_f32() * 1e3;
                        let n_acc_drafts = accepted.len().saturating_sub(1);
                        draft_cal.observe(&plan.margin_buckets, plan.margin_buckets.len(), n_acc_drafts);
                        if session.model.mtp.is_some() && accepted.len() >= 2 && !did_overlap {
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
            }

            // 3. Multi-session (or solo sampling/grammar/interleaved) batched cohort decode step.
            let decode_indices: Vec<usize> = active
                .iter()
                .enumerate()
                .filter(|(_, j)| j.prefill_done && j.finish_reason.is_none())
                .map(|(i, _)| i)
                .collect();
            if decode_indices.is_empty() {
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
                && decode_indices.len() >= 2
                && spec_mode != "none"
                && std::env::var_os("BAREKRNL_COHORT_SPEC").is_some()
            {
                let n_act = decode_indices.len();
                let base_m = VERIFY_MAX_M / n_act;
                let rem_m = VERIFY_MAX_M % n_act;
                let mut draft_vecs: Vec<Vec<u32>> = Vec::with_capacity(n_act);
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
                let slot_token_slices: Vec<&[u32]> =
                    draft_vecs.iter().map(|v| v.as_slice()).collect();
                match session.forward_cohort_spec_step(&mut slot_refs, &slot_token_slices) {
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
