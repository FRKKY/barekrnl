use barekrnl_core::mem::io_uring::{IoReadJob, IoUringReader, open_direct_or_buffered};
use barekrnl_core::mem::topo::{CcdTopology, pin_current_thread};
use half::f16;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Identical seedless deterministic Rademacher hash used in GPU `build_rademacher128_hint_router_k`.
#[inline]
pub fn rademacher_sign(r: u32, c: u32) -> f32 {
    let mut h = r
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B1)
        ^ c.wrapping_add(1).wrapping_mul(0x85EB_CA77);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 16;
    if (h & 1) != 0 { -1.0 } else { 1.0 }
}

/// CCD0-resident rank-128 INT8 Rademacher hint routers (`~3.15 MiB` for 48 layers x 512 experts).
/// Drives causal router-ahead NVMe priority streaming during cold startup and co-routed tree scoring in Phase 4.
pub struct CausalHintRouter {
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden: usize,
    pub data_i8: Vec<i8>,
    pub scales_f16: Vec<f32>,
}

impl CausalHintRouter {
    pub fn from_raw_bytes(
        num_layers: usize,
        num_experts: usize,
        hidden: usize,
        raw_i8: &[u8],
        raw_scales_f16: &[u16],
    ) -> Self {
        let data_i8 = raw_i8.iter().map(|&b| b as i8).collect();
        let scales_f16 = raw_scales_f16
            .iter()
            .map(|&bits| f16::from_bits(bits).to_f32())
            .collect();
        Self {
            num_layers,
            num_experts,
            hidden,
            data_i8,
            scales_f16,
        }
    }

    pub fn l3_footprint_bytes(&self) -> usize {
        self.data_i8.len() + self.scales_f16.len() * 4
    }

    #[inline]
    pub fn project_x(&self, x: &[f32]) -> [f32; 128] {
        let mut proj = [0.0f32; 128];
        let cols = x.len().min(self.hidden);
        let inv = 1.0f32 / (self.hidden.max(1) as f32).sqrt();
        for (c, &xv) in x.iter().take(cols).enumerate() {
            let cu = c as u32;
            for (r, dst) in proj.iter_mut().enumerate() {
                *dst += xv * rademacher_sign(r as u32, cu);
            }
        }
        for v in &mut proj {
            *v *= inv;
        }
        proj
    }

    /// Predict top-`k` expert IDs for future `layer` from already-projected hidden vector.
    pub fn top_k_for_layer(&self, layer: usize, x_proj: &[f32; 128], top_k: usize) -> Vec<u16> {
        if layer >= self.num_layers || self.num_experts == 0 || top_k == 0 {
            return Vec::new();
        }
        let l_base = layer * self.num_experts;
        let mut scores: Vec<(f32, u16)> = Vec::with_capacity(self.num_experts);
        for e in 0..self.num_experts {
            let sc = self.scales_f16[l_base + e];
            let row = &self.data_i8[(l_base + e) * 128..(l_base + e + 1) * 128];
            let mut dot = 0.0f32;
            for r in 0..128 {
                dot += (row[r] as f32) * x_proj[r];
            }
            scores.push((dot * sc, e as u16));
        }
        let k = top_k.min(scores.len());
        scores.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
        scores[..k].iter().map(|&(_, id)| id).collect()
    }
}

/// Lock-free per-layer, per-expert readiness bitmask + causal router-ahead priority queue.
pub struct ExpertReadiness {
    num_layers: usize,
    words_per_layer: usize,
    bits: Vec<AtomicU64>,
    prio_queue: Mutex<VecDeque<(usize, u16)>>,
    prio_queued_set: Mutex<HashSet<u32>>,
    ready_lock: Mutex<()>,
    ready_cv: Condvar,
    pub all_done: AtomicBool,
    pub hit_counts: Vec<Vec<AtomicU64>>,
    pub error: Mutex<Option<String>>,
}

impl ExpertReadiness {
    pub fn new(num_layers: usize, num_experts: usize) -> Arc<Self> {
        let words_per_layer = num_experts.div_ceil(64).max(1);
        let mut bits = Vec::with_capacity(num_layers * words_per_layer);
        for _ in 0..(num_layers * words_per_layer) {
            bits.push(AtomicU64::new(0));
        }
        let mut hit_counts = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut v = Vec::with_capacity(num_experts);
            for _ in 0..num_experts {
                v.push(AtomicU64::new(0));
            }
            hit_counts.push(v);
        }
        Arc::new(Self {
            num_layers,
            words_per_layer,
            bits,
            prio_queue: Mutex::new(VecDeque::with_capacity(256)),
            prio_queued_set: Mutex::new(HashSet::with_capacity(512)),
            ready_lock: Mutex::new(()),
            ready_cv: Condvar::new(),
            all_done: AtomicBool::new(false),
            hit_counts,
            error: Mutex::new(None),
        })
    }

    #[inline]
    pub fn is_ready(&self, layer: usize, expert: usize) -> bool {
        if self.all_done.load(Ordering::Acquire) {
            return true;
        }
        let w = expert >> 6;
        let b = expert & 63;
        (self.bits[layer * self.words_per_layer + w].load(Ordering::Acquire) & (1u64 << b)) != 0
    }

    pub fn mark_ready_batch(&self, items: &[(usize, usize)]) {
        if items.is_empty() {
            return;
        }
        for &(layer, expert) in items {
            let w = expert >> 6;
            let b = expert & 63;
            self.bits[layer * self.words_per_layer + w].fetch_or(1u64 << b, Ordering::Release);
        }
        let _g = self.ready_lock.lock();
        self.ready_cv.notify_all();
    }

    pub fn mark_all_done(&self, err: Option<String>) {
        if let Some(e) = err
            && let Ok(mut slot) = self.error.lock()
        {
            *slot = Some(e);
        } else {
            for b in &self.bits {
                b.store(u64::MAX, Ordering::Release);
            }
        }
        self.all_done.store(true, Ordering::Release);
        let _g = self.ready_lock.lock();
        self.ready_cv.notify_all();
    }

    pub fn push_priority(&self, layer: usize, experts: &[u16]) {
        if self.all_done.load(Ordering::Acquire) || layer >= self.num_layers {
            return;
        }
        let Ok(mut set) = self.prio_queued_set.lock() else {
            return;
        };
        let Ok(mut q) = self.prio_queue.lock() else {
            return;
        };
        for &e in experts {
            if !self.is_ready(layer, e as usize) {
                let key = ((layer as u32) << 16) | (e as u32);
                if set.insert(key) {
                    q.push_back((layer, e));
                }
            }
        }
    }

    pub fn pop_priority_batch(&self, max_items: usize) -> Vec<(usize, u16)> {
        let Ok(mut q) = self.prio_queue.lock() else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(max_items.min(q.len()));
        for _ in 0..max_items {
            let Some(item) = q.pop_front() else {
                break;
            };
            out.push(item);
        }
        out
    }

    pub fn wait_experts_ready(&self, layer: usize, expert_ids: &[i32]) -> Result<(), String> {
        if self.all_done.load(Ordering::Acquire) {
            if let Ok(g) = self.error.lock()
                && let Some(ref e) = *g
            {
                return Err(e.clone());
            }
            return Ok(());
        }
        // Push urgent priority immediately if any expert is still missing.
        let mut missing = Vec::new();
        for &id in expert_ids {
            if id >= 0 && !self.is_ready(layer, id as usize) {
                missing.push(id as u16);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        self.push_priority(layer, &missing);
        let mut guard = self.ready_lock.lock().map_err(|_| "ready mutex poisoned")?;
        loop {
            if let Ok(g) = self.error.lock()
                && let Some(ref e) = *g
            {
                return Err(e.clone());
            }
            if expert_ids
                .iter()
                .all(|&id| id < 0 || self.is_ready(layer, id as usize))
            {
                return Ok(());
            }
            guard = self.ready_cv.wait(guard).map_err(|_| "ready condvar poisoned")?;
        }
    }

    pub fn wait_all(&self) -> Result<(), String> {
        if !self.all_done.load(Ordering::Acquire) {
            let mut guard = self.ready_lock.lock().map_err(|_| "ready mutex poisoned")?;
            while !self.all_done.load(Ordering::Acquire) {
                guard = self.ready_cv.wait(guard).map_err(|_| "ready condvar poisoned")?;
            }
        }
        if let Ok(g) = self.error.lock()
            && let Some(ref e) = *g
        {
            return Err(e.clone());
        }
        Ok(())
    }

    #[inline]
    pub fn record_hits(&self, layer: usize, expert_ids: &[i32]) {
        if let Some(layer_hits) = self.hit_counts.get(layer) {
            for &id in expert_ids {
                if let Some(c) = layer_hits.get(id as usize) {
                    c.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Return the top `k_hot` most frequently activated expert indices in `layer`.
    pub fn top_hot_experts(&self, layer: usize, k_hot: usize) -> Vec<usize> {
        let Some(layer_hits) = self.hit_counts.get(layer) else {
            return Vec::new();
        };
        let mut ranked: Vec<(u64, usize)> = layer_hits
            .iter()
            .enumerate()
            .map(|(idx, c)| (c.load(Ordering::Relaxed), idx))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ranked.into_iter().take(k_hot).map(|(_, idx)| idx).collect()
    }
}

#[derive(Clone)]
pub struct DirectShardHandle {
    pub path: PathBuf,
    pub file: Arc<File>,
    pub fd: i32,
    pub is_direct: bool,
}

impl DirectShardHandle {
    pub fn open_all(paths: &[PathBuf]) -> Result<(Vec<Self>, HashMap<PathBuf, usize>), String> {
        let mut handles = Vec::with_capacity(paths.len());
        let mut map = HashMap::with_capacity(paths.len());
        for (idx, p) in paths.iter().enumerate() {
            let (file, is_direct) = open_direct_or_buffered(p)?;
            let fd = IoUringReader::fd_of(&file);
            map.insert(p.clone(), idx);
            handles.push(Self {
                path: p.clone(),
                file: Arc::new(file),
                fd,
                is_direct,
            });
        }
        Ok((handles, map))
    }
}

/// Coalesced file-range read plan built from sorted individual slice offsets (`max_gap` up to `256 KiB`).
pub struct CoalescedReadSpan {
    pub shard_idx: usize,
    pub aligned_off: u64,
    pub aligned_len: usize,
    pub min_len: usize,
    pub item_indices: Vec<(usize, usize)>, // (item_index, offset_in_aligned_span)
}

pub fn build_coalesced_spans(
    items: &[(usize, u64, usize)], // (shard_idx, file_offset, byte_len)
    max_gap: u64,
    max_span_bytes: usize,
) -> Vec<CoalescedReadSpan> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| (items[i].0, items[i].1));

    let mut spans: Vec<CoalescedReadSpan> = Vec::new();
    let mut cur_shard = usize::MAX;
    let mut cur_start = 0u64;
    let mut cur_end = 0u64;
    let mut cur_items: Vec<(usize, u64)> = Vec::new();

    let flush = |shard: usize, start: u64, end: u64, list: Vec<(usize, u64)>, out: &mut Vec<CoalescedReadSpan>| {
        if list.is_empty() {
            return;
        }
        let aligned_off = start & !4095u64;
        let tail_end = (end + 4095u64) & !4095u64;
        let aligned_len = (tail_end - aligned_off) as usize;
        let min_len = (end - aligned_off) as usize;
        let mut mapped = Vec::with_capacity(list.len());
        for (idx, foff) in list {
            mapped.push((idx, (foff - aligned_off) as usize));
        }
        out.push(CoalescedReadSpan {
            shard_idx: shard,
            aligned_off,
            aligned_len,
            min_len,
            item_indices: mapped,
        });
    };

    for idx in order {
        let (sh, foff, blen) = items[idx];
        let fend = foff + blen as u64;
        let new_aligned_off = if sh == cur_shard && !cur_items.is_empty() {
            cur_start & !4095u64
        } else {
            foff & !4095u64
        };
        let new_tail = (fend.max(cur_end) + 4095u64) & !4095u64;
        let fits_span = sh == cur_shard
            && !cur_items.is_empty()
            && foff <= cur_end.saturating_add(max_gap)
            && (new_tail - new_aligned_off) as usize <= max_span_bytes;

        if fits_span {
            cur_end = cur_end.max(fend);
            cur_items.push((idx, foff));
        } else {
            flush(cur_shard, cur_start, cur_end, std::mem::take(&mut cur_items), &mut spans);
            cur_shard = sh;
            cur_start = foff;
            cur_end = fend;
            cur_items.push((idx, foff));
        }
    }
    flush(cur_shard, cur_start, cur_end, cur_items, &mut spans);
    spans
}

pub fn read_coalesced_span(
    uring: &mut IoUringReader,
    shards: &[DirectShardHandle],
    span: &CoalescedReadSpan,
    dst_ptr: *mut u8,
) -> Result<(), String> {
    const SUB_CHUNK: usize = 4 * 1024 * 1024;
    let sh = &shards[span.shard_idx];
    if span.aligned_len <= SUB_CHUNK {
        return uring.read_batch(&[IoReadJob {
            fd: sh.fd,
            file_offset: span.aligned_off,
            dst_ptr,
            len: span.aligned_len,
            min_len: span.min_len,
        }]);
    }
    let mut jobs = Vec::with_capacity(span.aligned_len.div_ceil(SUB_CHUNK));
    let mut off = 0usize;
    while off < span.aligned_len {
        let take = (span.aligned_len - off).min(SUB_CHUNK);
        let min_req = span.min_len.saturating_sub(off).min(take);
        jobs.push(IoReadJob {
            fd: sh.fd,
            file_offset: span.aligned_off + off as u64,
            dst_ptr: unsafe { dst_ptr.add(off) },
            len: take,
            min_len: min_req,
        });
        off += take;
    }
    uring.read_batch(&jobs)
}

/// Group consecutive `CoalescedReadSpan`s into buffer-sized superbatches (`<= max_buf_bytes`) and
/// submit ALL `4 MiB` sub-chunks per superbatch inside a single `io_uring_enter` `QD=256` batch!
pub fn read_superbatch_into_stage(
    uring: &mut IoUringReader,
    shards: &[DirectShardHandle],
    spans: &[CoalescedReadSpan],
    stage_ptr: *mut u8,
) -> Result<Vec<(usize, usize)>, String> {
    const SUB_CHUNK: usize = 4 * 1024 * 1024;
    let mut jobs = Vec::with_capacity(64);
    let mut combined_items = Vec::new();
    let mut buf_off = 0usize;

    for sp in spans {
        let sh = &shards[sp.shard_idx];
        let mut off = 0usize;
        while off < sp.aligned_len {
            let take = (sp.aligned_len - off).min(SUB_CHUNK);
            let min_req = sp.min_len.saturating_sub(off).min(take);
            jobs.push(IoReadJob {
                fd: sh.fd,
                file_offset: sp.aligned_off + off as u64,
                dst_ptr: unsafe { stage_ptr.add(buf_off + off) },
                len: take,
                min_len: min_req,
            });
            off += take;
        }
        for &(item_idx, off_in_span) in &sp.item_indices {
            combined_items.push((item_idx, buf_off + off_in_span));
        }
        buf_off += sp.aligned_len;
    }
    if !jobs.is_empty() {
        uring.read_batch(&jobs)?;
    }
    Ok(combined_items)
}

/// Pin current thread to CCD1 (if discovered) for background Stage 2 NVMe streaming.
pub fn pin_loader_to_ccd1() {
    let topo = CcdTopology::probe();
    let _ = pin_current_thread(topo.ccd1_cpus());
}

/// Optional warm-SHM path generator inside `/dev/shm` keyed by canonical model path + byte budget.
/// Automatically skips `/dev/shm` if available tmpfs space is smaller than `total_bytes + 4 GiB`.
pub fn warm_shm_arena_path(model_dir: &std::path::Path, total_bytes: usize) -> Option<(PathBuf, PathBuf)> {
    if std::env::var("BAREKRNL_WARM_SHM").as_deref() != Ok("1") {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        let mut vfs: libc::statvfs = unsafe { std::mem::zeroed() };
        let cdir = c"/dev/shm";
        if unsafe { libc::statvfs(cdir.as_ptr(), &mut vfs) } == 0 {
            let avail = (vfs.f_bavail as u128) * (vfs.f_frsize as u128);
            let need = (total_bytes as u128) + (4u128 * 1024 * 1024 * 1024);
            if avail < need {
                eprintln!("warm_shm skipped: /dev/shm avail={:.1} GiB < need={:.1} GiB", avail as f64 / (1024.0 * 1024.0 * 1024.0), need as f64 / (1024.0 * 1024.0 * 1024.0));
                return None;
            }
        }
    }
    let canon = std::fs::canonicalize(model_dir).unwrap_or_else(|_| model_dir.to_path_buf());
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in canon.to_string_lossy().as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x1000_0000_01b3);
    }
    hash ^= total_bytes as u64;
    let base = PathBuf::from(format!("/dev/shm/barekrnl-{hash:016x}.arena"));
    let ready = PathBuf::from(format!("/dev/shm/barekrnl-{hash:016x}.ready"));
    Some((base, ready))
}

#[allow(dead_code)]
pub fn atomic_inc_counter(c: &AtomicUsize) -> usize {
    c.fetch_add(1, Ordering::Relaxed)
}
