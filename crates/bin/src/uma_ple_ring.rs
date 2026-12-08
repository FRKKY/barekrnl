use barekrnl_amd::gpu_runner::HipRuntime;
use barekrnl_core::UnifiedBuffer;
use barekrnl_core::mem::uma::UmaSlab;
use barekrnl_amd::qwen4_model::Qwen4GpuModel;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::JoinHandle;

#[derive(Debug)]
pub struct UmaPleRingStats {
    pub prefill_overlapped_chunks: AtomicU64,
    pub decode_ring_steps: AtomicU64,
    pub cpu_threads: usize,
}

impl UmaPleRingStats {
    pub fn new(cpu_threads: usize) -> Self {
        Self {
            prefill_overlapped_chunks: AtomicU64::new(0),
            decode_ring_steps: AtomicU64::new(0),
            cpu_threads: cpu_threads.max(1),
        }
    }

    #[inline]
    pub fn record_prefill_chunk(&self) {
        self.prefill_overlapped_chunks.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_decode_step(&self) {
        self.decode_ring_steps.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) struct PrefillPleRing {
    f32_slots: [UmaSlab; 2],
    f16_slots: [UmaSlab; 2],
    cap_toks: usize,
    inflight: [Option<JoinHandle<Result<(), String>>>; 2],
    ready_key: [Option<(usize, usize, bool)>; 2],
}

impl Drop for PrefillPleRing {
    fn drop(&mut self) {
        for h in self.inflight.iter_mut() {
            if let Some(handle) = h.take() {
                let _ = handle.join();
            }
        }
    }
}

impl PrefillPleRing {
    pub(crate) fn new(rt: &Arc<HipRuntime>, cap_toks: usize, d: usize) -> Result<Self, String> {
        let cap = cap_toks.max(64);
        let f32_bytes = (cap * d * 4).max(256);
        let f16_bytes = (cap * d * 2).max(256);
        Ok(Self {
            f32_slots: [
                rt.alloc_mapped_uma_slab(f32_bytes)?,
                rt.alloc_mapped_uma_slab(f32_bytes)?,
            ],
            f16_slots: [
                rt.alloc_mapped_uma_slab(f16_bytes)?,
                rt.alloc_mapped_uma_slab(f16_bytes)?,
            ],
            cap_toks: cap,
            inflight: [None, None],
            ready_key: [None, None],
        })
    }

    pub(crate) fn join_slot(&mut self, slot: usize) -> Result<(), String> {
        if let Some(h) = self.inflight[slot & 1].take() {
            h.join()
                .map_err(|_| "UMA PLE ring prefetch worker panicked".to_string())??;
        }
        Ok(())
    }

    pub(crate) fn start_prefetch(
        &mut self,
        slot: usize,
        model: Arc<Qwen4GpuModel>,
        pos0: usize,
        triples: Vec<(u32, u32, u32)>,
        ple_use_lt: bool,
        d: usize,
        max_threads: usize,
    ) -> Result<(), String> {
        let s = slot & 1;
        let n_toks = triples.len();
        if n_toks == 0 || n_toks > self.cap_toks {
            return Ok(());
        }
        self.join_slot(s)?;
        if self.ready_key[s] == Some((pos0, n_toks, ple_use_lt)) {
            return Ok(());
        }
        self.ready_key[s] = Some((pos0, n_toks, ple_use_lt));
        let f32_addr = self.f32_slots[s].host_ptr() as usize;
        let f16_addr = self.f16_slots[s].host_ptr() as usize;
        let threads = max_threads.clamp(1, 32).min(n_toks);
        let handle = std::thread::spawn(move || -> Result<(), String> {
            let ptbl_arc = model.ple_table().ok_or("missing ple_table")?;
            let ptbl = ptbl_arc.as_ref();
            let ple_host = unsafe { std::slice::from_raw_parts_mut(f32_addr as *mut f32, n_toks * d) };
            let ple_f16_host = unsafe { std::slice::from_raw_parts_mut(f16_addr as *mut u16, n_toks * d) };
            if threads <= 1 || n_toks <= 4 {
                if ple_use_lt {
                    ptbl.gather_batch_f16_no_advise(&triples, ple_f16_host)?;
                } else {
                    ptbl.gather_batch_pair_no_advise(&triples, ple_host, ple_f16_host)?;
                }
                return Ok(());
            }
            let chunk_toks = n_toks.div_ceil(threads);
            std::thread::scope(|scope| -> Result<(), String> {
                let mut sub = Vec::with_capacity(threads);
                for ((tri_c, f32_c), f16_c) in triples
                    .chunks(chunk_toks)
                    .zip(ple_host.chunks_mut(chunk_toks * d))
                    .zip(ple_f16_host.chunks_mut(chunk_toks * d))
                {
                    sub.push(scope.spawn(move || -> Result<(), String> {
                        if ple_use_lt {
                            ptbl.gather_batch_f16_no_advise(tri_c, f16_c)?;
                        } else {
                            ptbl.gather_batch_pair_no_advise(tri_c, f32_c, f16_c)?;
                        }
                        Ok(())
                    }));
                }
                for h in sub {
                    h.join()
                        .map_err(|_| "UMA PLE ring scoped worker panicked".to_string())??;
                }
                Ok(())
            })
        });
        self.inflight[s] = Some(handle);
        Ok(())
    }

    pub(crate) fn consume_or_wait(
        &mut self,
        slot: usize,
        pos0: usize,
        len: usize,
        ple_use_lt: bool,
        stats: &UmaPleRingStats,
    ) -> Result<Option<(u64, u64)>, String> {
        let s = slot & 1;
        let res = self.join_slot(s);
        let key = self.ready_key[s].take();
        res?;
        if key == Some((pos0, len, ple_use_lt)) {
            stats.record_prefill_chunk();
            Ok(Some((
                self.f32_slots[s].dev_ptr(),
                self.f16_slots[s].dev_ptr(),
            )))
        } else {
            Ok(None)
        }
    }
}

pub(crate) fn build_prefill_ple_triples(
    all_tokens: &[u32],
    pos0: usize,
    chunk_len: usize,
    history: &[u32],
    eos: u32,
) -> Vec<(u32, u32, u32)> {
    let tok_at = |abs_p: isize| -> u32 {
        if abs_p < 0 {
            eos
        } else {
            let up = abs_p as usize;
            if let Some(&t) = all_tokens.get(up) {
                t
            } else if let Some(&t) = history.get(up) {
                t
            } else {
                eos
            }
        }
    };
    (0..chunk_len)
        .map(|m| {
            let p_i = (pos0 + m) as isize;
            let u0 = tok_at(p_i);
            let prev1 = tok_at(p_i - 1);
            let u1 = if p_i == 0 || prev1 == eos { eos } else { prev1 };
            let prev2 = tok_at(p_i - 2);
            let u2 = if p_i < 2 || u1 == eos || prev2 == eos { eos } else { prev2 };
            (u0, u1, u2)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_track_prefill_and_decode_and_triples_respect_eos() {
        let stats = UmaPleRingStats::new(32);
        assert_eq!(stats.cpu_threads, 32);
        stats.record_prefill_chunk();
        stats.record_prefill_chunk();
        stats.record_decode_step();
        assert_eq!(stats.prefill_overlapped_chunks.load(Ordering::Relaxed), 2);
        assert_eq!(stats.decode_ring_steps.load(Ordering::Relaxed), 1);

        let eos = 999u32;
        let toks = [10u32, 20u32, 999u32, 30u32, 40u32];
        let tri = build_prefill_ple_triples(&toks, 1, 4, &[], eos);
        assert_eq!(
            tri,
            vec![
                (20, 10, eos),
                (eos, 20, 10),
                (30, eos, eos),
                (40, 30, eos),
            ]
        );
    }

    #[test]
    fn ring_slot_alternation_index_is_disjoint() {
        assert_ne!(0usize & 1, 1usize & 1);
        assert_ne!(2usize & 1, 3usize & 1);
    }
}
