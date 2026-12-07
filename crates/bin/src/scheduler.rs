use crate::engine::{
    GeneratedToken, GenerationOutput, GenerationRequest, InferenceEngine, LoadedRuntimeModel,
    ModelKvSession,
};
use barekrnl_core::mem::kv_pool::KV_PAGE_TOKENS;
use barekrnl_decode::{GrammarSession, canonical_sample};
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self as std_mpsc, Receiver, SyncSender};
use std::time::Instant;
use tokio::sync::mpsc;

const PREFILL_CHUNK: usize = 8;

/// Continuous batching & iteration token-budget admission scheduler with instant cancellation & 429/503 backpressure.
pub struct BatchScheduler {
    pub engine: Arc<InferenceEngine>,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    active_seqs: Arc<AtomicUsize>,
    submit_tx: SyncSender<BatchSubmit>,
}

pub struct ScheduledStream {
    pub rx: mpsc::Receiver<StreamEvent>,
    cancel_flag: Arc<AtomicBool>,
}

impl Drop for ScheduledStream {
    fn drop(&mut self) {
        // Instant client-disconnect cancellation: aborts generation loop on the very next token
        self.cancel_flag.store(true, Ordering::Release);
    }
}

pub enum StreamEvent {
    Token(GeneratedToken),
    Done(GenerationOutput),
    Error(String),
}

struct BatchSubmit {
    req: GenerationRequest,
    tx: mpsc::Sender<StreamEvent>,
    cancel: Arc<AtomicBool>,
}

struct ActiveBatchJob {
    req: GenerationRequest,
    tx: mpsc::Sender<StreamEvent>,
    cancel: Arc<AtomicBool>,
    sess: ModelKvSession,
    grammar: Option<GrammarSession>,
    history: Vec<u32>,
    generated: Vec<GeneratedToken>,
    prefill_cursor: usize,
    prefill_done: bool,
    cached_prefix: usize,
    next_input_tok: u32,
    t_start: Instant,
    t_decode0: Option<Instant>,
    ttft_ms: f64,
    step: u64,
    finish_reason: Option<String>,
}

impl BatchScheduler {
    pub fn new(
        engine: Arc<InferenceEngine>,
        max_num_seqs: usize,
        max_num_batched_tokens: usize,
    ) -> Arc<Self> {
        let max_s = max_num_seqs.clamp(1, 8);
        let max_bt = max_num_batched_tokens.max(512);
        let active_seqs = Arc::new(AtomicUsize::new(0));
        let (submit_tx, submit_rx) = std_mpsc::sync_channel::<BatchSubmit>(64);

        let eng_w = engine.clone();
        let active_w = active_seqs.clone();
        std::thread::Builder::new()
            .name("barekrnl-batch-worker".into())
            .spawn(move || Self::worker_loop(eng_w, max_s, active_w, submit_rx))
            .expect("spawn batch scheduler worker");

        Arc::new(Self {
            engine,
            max_num_seqs: max_s,
            max_num_batched_tokens: max_bt,
            active_seqs,
            submit_tx,
        })
    }

    pub fn active_count(&self) -> usize {
        self.active_seqs.load(Ordering::Acquire)
    }

    pub fn submit(
        self: &Arc<Self>,
        req: GenerationRequest,
    ) -> Result<ScheduledStream, (u16, String)> {
        let m = self.engine.model.current();
        let cfg_max = m.loaded.plan.config.max_position_embeddings;
        if req.prompt_tokens.is_empty() {
            return Err((400, "empty prompt".into()));
        }
        if req.prompt_tokens.len() >= cfg_max {
            return Err((
                400,
                format!(
                    "prompt length {} exceeds model context {cfg_max}",
                    req.prompt_tokens.len()
                ),
            ));
        }

        let (tx, rx) = mpsc::channel(64);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        if req.dump_layer_stats {
            let sched = self.clone();
            let cw = cancel_flag.clone();
            sched.active_seqs.fetch_add(1, Ordering::AcqRel);
            tokio::task::spawn_blocking(move || {
                let res = sched.engine.generate(&req, |tok| {
                    if cw.load(Ordering::Acquire) {
                        return false;
                    }
                    tx.blocking_send(StreamEvent::Token(tok.clone())).is_ok()
                });
                sched.active_seqs.fetch_sub(1, Ordering::AcqRel);
                match res {
                    Ok(out) => {
                        let _ = tx.blocking_send(StreamEvent::Done(out));
                    }
                    Err(e) => {
                        let _ = tx.blocking_send(StreamEvent::Error(e));
                    }
                }
            });
            return Ok(ScheduledStream { rx, cancel_flag });
        }

        let msg = BatchSubmit {
            req,
            tx,
            cancel: cancel_flag.clone(),
        };
        match self.submit_tx.try_send(msg) {
            Ok(()) => Ok(ScheduledStream { rx, cancel_flag }),
            Err(std_mpsc::TrySendError::Full(_)) => Err((
                429,
                format!("server busy: max_num_seqs ({}) queue full", self.max_num_seqs),
            )),
            Err(std_mpsc::TrySendError::Disconnected(_)) => {
                Err((503, "batch worker terminated".into()))
            }
        }
    }

    fn is_eos(m: &LoadedRuntimeModel, tok: u32) -> bool {
        m.loaded.plan.config.eos_token_ids.contains(&tok) || m.tokenizer.eos_ids.contains(&tok)
    }

    fn emit_sampled_token(job: &mut ActiveBatchJob, m: &LoadedRuntimeModel, logits: &[f32]) {
        let cfg = &m.loaded.plan.config;
        let max_new = job
            .req
            .max_tokens
            .min(cfg.max_position_embeddings.saturating_sub(job.req.prompt_tokens.len()));
        if job.generated.len() >= max_new {
            job.finish_reason = Some("length".into());
            return;
        }
        if let Some(ref gs) = job.grammar
            && gs.is_stopped()
        {
            job.finish_reason = Some("stop".into());
            return;
        }
        let g_mask = job.grammar.as_mut().and_then(|g| g.next_mask().ok());
        let top_lp_n = if job.req.logprobs {
            job.req.top_logprobs.max(1)
        } else {
            0
        };
        let samp = canonical_sample(
            logits,
            &job.history,
            &job.req.sampling,
            g_mask.as_ref(),
            job.step,
            top_lp_n,
        );
        let tok = samp.token_id;
        job.step += 1;
        if Self::is_eos(m, tok) {
            job.finish_reason = Some("stop".into());
            return;
        }
        if let Some(ref mut gs) = job.grammar {
            let _ = gs.commit_token(tok);
        }
        let gt = GeneratedToken {
            token_id: tok,
            bytes: m.tokenizer.decode_tokens_raw_bytes(&[tok]),
            logprob: samp.logprob,
            top_logprobs: samp.top_logprobs,
        };
        job.history.push(tok);
        let keep_going = job.tx.blocking_send(StreamEvent::Token(gt.clone())).is_ok();
        job.generated.push(gt);
        job.next_input_tok = tok;
        if !keep_going {
            job.finish_reason = Some("cancelled".into());
        } else if job.generated.len() >= max_new {
            job.finish_reason = Some("length".into());
        } else if job.grammar.as_ref().is_some_and(|g| g.is_stopped()) {
            job.finish_reason = Some("stop".into());
        }
    }

    fn finish_job(engine: &InferenceEngine, mut job: ActiveBatchJob) {
        if let (Ok(mut rx), Ok(mut pool)) = (engine.radix.lock(), engine.kv_pool.lock()) {
            let n_pages = job.req.prompt_tokens.len().div_ceil(KV_PAGE_TOKENS).min(4);
            let mut pids = Vec::new();
            for _ in 0..n_pages {
                if let Some(id) = pool.alloc_page(job.req.prompt_tokens.len()) {
                    pids.push(id);
                }
            }
            rx.insert_prefix(&job.req.prompt_tokens, pids, None, &mut pool);
        }
        let total_ms = job.t_start.elapsed().as_secs_f64() * 1000.0;
        let decode_s = job
            .t_decode0
            .map_or(1e-6, |t| t.elapsed().as_secs_f64())
            .max(1e-6);
        let n_gen = job.generated.len();
        if let Ok(mut c) = engine.total_requests.lock() {
            *c += 1;
        }
        if let Ok(mut t) = engine.total_tokens.lock() {
            *t += n_gen as u64;
        }
        let reason = job
            .finish_reason
            .take()
            .unwrap_or_else(|| "length".to_string());
        let _ = job.tx.blocking_send(StreamEvent::Done(GenerationOutput {
            completion_tokens: n_gen,
            tokens: job.generated,
            prompt_tokens: job.req.prompt_tokens.len(),
            cached_prefix_tokens: job.cached_prefix,
            ttft_ms: job.ttft_ms,
            total_ms,
            decode_tok_s: n_gen as f64 / decode_s,
            spec_proposed: 0,
            spec_accepted: 0,
            layer_stats: Vec::new(),
            finish_reason: reason,
        }));
    }

    fn worker_loop(
        engine: Arc<InferenceEngine>,
        max_seqs: usize,
        active_cnt: Arc<AtomicUsize>,
        submit_rx: Receiver<BatchSubmit>,
    ) {
        let mut active: Vec<ActiveBatchJob> = Vec::new();
        let mut pending: VecDeque<BatchSubmit> = VecDeque::new();

        loop {
            while let Ok(sub) = submit_rx.try_recv() {
                pending.push_back(sub);
            }
            if active.is_empty() && pending.is_empty() {
                match submit_rx.recv() {
                    Ok(sub) => pending.push_back(sub),
                    Err(_) => break,
                }
            }

            let m = engine.model.current();
            let n_layers = m.loaded.plan.layers.len();

            while active.len() < max_seqs {
                let Some(sub) = pending.pop_front() else {
                    break;
                };
                if sub.cancel.load(Ordering::Acquire) {
                    continue;
                }
                let grammar = match (&sub.req.json_schema, &m.grammar_engine) {
                    (Some(schema), Some(ge)) => match ge.compile_json_schema(schema.clone()) {
                        Ok(g) => Some(g),
                        Err(e) => {
                            let _ = sub.tx.blocking_send(StreamEvent::Error(e));
                            continue;
                        }
                    },
                    _ => None,
                };
                let cached_prefix = if let Ok(mut rx) = engine.radix.lock() {
                    rx.match_longest(&sub.req.prompt_tokens).0
                } else {
                    0
                };
                let history = sub.req.prompt_tokens.clone();
                active.push(ActiveBatchJob {
                    req: sub.req,
                    tx: sub.tx,
                    cancel: sub.cancel,
                    sess: ModelKvSession::new(n_layers),
                    grammar,
                    history,
                    generated: Vec::new(),
                    prefill_cursor: 0,
                    prefill_done: false,
                    cached_prefix,
                    next_input_tok: 0,
                    t_start: Instant::now(),
                    t_decode0: None,
                    ttft_ms: 0.0,
                    step: 0,
                    finish_reason: None,
                });
            }

            let mut idx = 0;
            while idx < active.len() {
                if active[idx].cancel.load(Ordering::Acquire) && active[idx].finish_reason.is_none()
                {
                    active[idx].finish_reason = Some("cancelled".into());
                }
                if active[idx].finish_reason.is_some() {
                    let done = active.swap_remove(idx);
                    Self::finish_job(&engine, done);
                } else {
                    idx += 1;
                }
            }
            active_cnt.store(active.len(), Ordering::Release);
            if active.is_empty() {
                continue;
            }

            // 1. Progress at most one batched 8-token prefill chunk on one prefilling request.
            if let Some(pf_idx) = active.iter().position(|j| !j.prefill_done) {
                let job = &mut active[pf_idx];
                let plen = job.req.prompt_tokens.len();
                let end = (job.prefill_cursor + PREFILL_CHUNK).min(plen);
                let is_last = end == plen;
                let chunk = &job.req.prompt_tokens[job.prefill_cursor..end];
                match engine.forward_prefill_chunk(&m, &mut job.sess, chunk, is_last) {
                    Ok(logits_opt) => {
                        job.prefill_cursor = end;
                        if is_last {
                            job.ttft_ms = job.t_start.elapsed().as_secs_f64() * 1000.0;
                            job.prefill_done = true;
                            job.t_decode0 = Some(Instant::now());
                            if let Some(logits) = logits_opt {
                                Self::emit_sampled_token(job, &m, &logits);
                            }
                        }
                    }
                    Err(e) => {
                        let _ = job.tx.blocking_send(StreamEvent::Error(e));
                        job.finish_reason = Some("error".into());
                    }
                }
                continue;
            }

            // 2. Shared-weight batched decode step across all ready active sessions (up to 8).
            let decode_indices: Vec<usize> = active
                .iter()
                .enumerate()
                .filter(|(_, j)| j.prefill_done && j.finish_reason.is_none())
                .map(|(i, _)| i)
                .collect();
            if decode_indices.is_empty() {
                continue;
            }

            let decode_toks: Vec<u32> = decode_indices
                .iter()
                .map(|&i| active[i].next_input_tok)
                .collect();
            let mut raw_sess: Vec<*mut ModelKvSession> = decode_indices
                .iter()
                .map(|&i| &mut active[i].sess as *mut ModelKvSession)
                .collect();
            let mut sess_refs: Vec<&mut ModelKvSession> = raw_sess
                .iter_mut()
                .map(|&mut p| unsafe { &mut *p })
                .collect();

            match engine.forward_batch_decode(&m, &mut sess_refs, &decode_toks) {
                Ok(logits_batch) => {
                    for (bi, &job_idx) in decode_indices.iter().enumerate() {
                        Self::emit_sampled_token(&mut active[job_idx], &m, &logits_batch[bi]);
                    }
                }
                Err(e) => {
                    for &job_idx in &decode_indices {
                        let _ = active[job_idx].tx.blocking_send(StreamEvent::Error(e.clone()));
                        active[job_idx].finish_reason = Some("error".into());
                    }
                }
            }
        }
    }
}
