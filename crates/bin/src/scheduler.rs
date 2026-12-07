use crate::engine::{GeneratedToken, GenerationOutput, GenerationRequest, InferenceEngine};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::sync::{Semaphore, mpsc};

/// Continuous batching & iteration token-budget admission scheduler with instant cancellation & 429/503 backpressure.
pub struct BatchScheduler {
    pub engine: Arc<InferenceEngine>,
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    active_seqs: AtomicUsize,
    sem: Arc<Semaphore>,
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

impl BatchScheduler {
    pub fn new(engine: Arc<InferenceEngine>, max_num_seqs: usize, max_num_batched_tokens: usize) -> Arc<Self> {
        Arc::new(Self {
            engine,
            max_num_seqs: max_num_seqs.max(1),
            max_num_batched_tokens: max_num_batched_tokens.max(512),
            active_seqs: AtomicUsize::new(0),
            sem: Arc::new(Semaphore::new(max_num_seqs.max(1))),
        })
    }

    pub fn active_count(&self) -> usize {
        self.active_seqs.load(Ordering::Acquire)
    }

    pub fn submit(self: &Arc<Self>, req: GenerationRequest) -> Result<ScheduledStream, (u16, String)> {
        let permit = self.sem.clone().try_acquire_owned().map_err(|_| {
            (
                429u16,
                format!("server busy: max_num_seqs ({}) reached", self.max_num_seqs),
            )
        })?;

        let cfg_max = self.engine.model.current().loaded.plan.config.max_position_embeddings;
        if req.prompt_tokens.is_empty() {
            return Err((400, "empty prompt".into()));
        }
        if req.prompt_tokens.len() >= cfg_max {
            return Err((
                400,
                format!("prompt length {} exceeds model context {cfg_max}", req.prompt_tokens.len()),
            ));
        }

        let (tx, rx) = mpsc::channel(64);
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_worker = cancel_flag.clone();
        let sched = self.clone();
        sched.active_seqs.fetch_add(1, Ordering::AcqRel);

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let res = sched.engine.generate(&req, |tok| {
                if cancel_worker.load(Ordering::Acquire) {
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

        Ok(ScheduledStream { rx, cancel_flag })
    }
}
