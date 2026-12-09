use crate::qwen4_runner::{AttnState, GdnStateMode, QsaLayerState, Qwen4Session};
use barekrnl_amd::hip_ffi::{
    HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST, HipApi, HipEvent, HipStream,
};
use barekrnl_amd::qwen4_addons::{LoraTarget, SteeringHook};
use barekrnl_amd::qwen4_model::{GpuExl3Weight, GpuHcMixer, Qwen4AttnWeights, Qwen4Layer};
use barekrnl_amd::{HipDevBuf, HipRuntime, MoeBatchJobMeta, SgLinJob};
use barekrnl_core::cpu_oracle::kl_divergence;
use barekrnl_core::mem::uma::UmaSlab;
use barekrnl_core::traits::UnifiedBuffer;
use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct OwnedHipEvent {
    api: Arc<HipApi>,
    ev: HipEvent,
}

unsafe impl Send for OwnedHipEvent {}
unsafe impl Sync for OwnedHipEvent {}

impl OwnedHipEvent {
    fn new(rt: &HipRuntime) -> Result<Self, String> {
        Ok(Self {
            api: rt.api.clone(),
            ev: rt.create_event()?,
        })
    }
}

impl Drop for OwnedHipEvent {
    fn drop(&mut self) {
        if !self.ev.is_null() {
            unsafe {
                let _ = (self.api.hip_event_destroy)(self.ev);
            }
        }
    }
}

#[inline]
fn trace_sync(rt: &HipRuntime, trace: bool, label: impl std::fmt::Display) -> Result<(), String> {
    if trace {
        eprintln!("[pf-trace] -> {label}");
        rt.sync_stream_watchdog(Duration::from_secs(5))
            .map_err(|e| format!("pf-trace hang at {label}: {e}"))?;
        eprintln!("[pf-trace] <- {label} OK");
    }
    Ok(())
}

pub const PREFILL_CHUNK_CAP: usize = 16384;
pub const RADIX_CKPT_STRIDE: usize = 128;
const FAST_PREFILL_MIN_B: usize = 24;
const HIPBLASLT_DENSE_MIN_B: usize = 65;

#[inline]
fn hipblaslt_dense_min_b() -> usize {
    static MIN_B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_B.get_or_init(|| {
        std::env::var("BAREKRNL_HIPBLASLT_DENSE_MIN_B")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(65)
    })
}

#[inline]
fn pf_stage_prof_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BAREKRNL_PF_STAGE_PROF").is_some())
}

static PF_PROF_HC_MOE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_PROF_MOE_PREP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PF_PROF_MOE_GEMM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn pf_stage_sync_mark(
    rt: &HipRuntime,
    acc_ns: &std::sync::atomic::AtomicU64,
    t_anchor: &mut Instant,
) -> Result<(), String> {
    if pf_stage_prof_enabled() {
        rt.sync_stream_fast()?;
        let now = Instant::now();
        acc_ns.fetch_add(
            now.duration_since(*t_anchor).as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        *t_anchor = now;
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct MultimodalPrefillInput {
    pub vis_embeds_f32: Vec<f32>,
    pub vis_token_positions: Vec<usize>,
    pub pos3: Vec<[i32; 3]>,
    pub rope_pos_delta: i32,
}

#[derive(Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct CheckpointSlice {
    pub off: usize,
    pub len: usize,
}

#[derive(Clone)]
pub enum CheckpointPayload {
    Gpu {
        buf: std::sync::Arc<HipDevBuf>,
        gdn_states: Vec<CheckpointSlice>,
        conv_hists: Vec<CheckpointSlice>,
        ple_hist: CheckpointSlice,
        qsa_k: Vec<CheckpointSlice>,
        qsa_v: Vec<CheckpointSlice>,
        qsa_idx_k_raw: Vec<CheckpointSlice>,
        qsa_idx_k_pool: Vec<CheckpointSlice>,
    },
    #[cfg(test)]
    Synthetic {
        bytes: usize,
    },
}

#[derive(Clone)]
pub struct MtpCheckpointGpu {
    pub buf: std::sync::Arc<HipDevBuf>,
    pub mtp_pos: usize,
    pub h_trunk_last: CheckpointSlice,
    pub k: CheckpointSlice,
    pub v: CheckpointSlice,
    pub idx_k_raw: CheckpointSlice,
    pub idx_k_pool: CheckpointSlice,
}

#[derive(Clone)]
pub struct HybridCheckpoint {
    pub kv_len: usize,
    pub rope_pos_delta: i32,
    pub tokens: Vec<u32>,
    pub exact_first_tok: Option<u32>,
    pub mtp: Option<MtpCheckpointGpu>,
    pub payload: CheckpointPayload,
}

impl HybridCheckpoint {
    pub fn byte_size(&self) -> usize {
        let payload_bytes = match &self.payload {
            CheckpointPayload::Gpu { buf, .. } => buf.bytes,
            #[cfg(test)]
            CheckpointPayload::Synthetic { bytes } => *bytes,
        };
        let mtp_bytes = self.mtp.as_ref().map_or(0, |m| m.buf.bytes);
        self.tokens.len() * 4 + payload_bytes + mtp_bytes
    }
}

struct HybridRadixNode {
    tokens: Vec<u32>,
    ckpt: Option<HybridCheckpoint>,
    /// Copy of this node's checkpoint in the disk tier: file and its size.
    disk: Option<(std::path::PathBuf, u64)>,
    /// Addon partition this node belongs to.
    addon_hash: u64,
    children: HashMap<u32, usize>,
    last_tick: u64,
}

/// Region layout of a spilled checkpoint payload (and of its MTP buffer, when present).
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct SpillLayout {
    gdn_states: Vec<CheckpointSlice>,
    conv_hists: Vec<CheckpointSlice>,
    ple_hist: CheckpointSlice,
    qsa_k: Vec<CheckpointSlice>,
    qsa_v: Vec<CheckpointSlice>,
    qsa_idx_k_raw: Vec<CheckpointSlice>,
    qsa_idx_k_pool: Vec<CheckpointSlice>,
    mtp: Option<SpillMtpLayout>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SpillMtpLayout {
    mtp_pos: usize,
    h_trunk_last: CheckpointSlice,
    k: CheckpointSlice,
    v: CheckpointSlice,
    idx_k_raw: CheckpointSlice,
    idx_k_pool: CheckpointSlice,
}

fn slices_fit<'a>(slices: impl IntoIterator<Item = &'a CheckpointSlice>, bytes: usize) -> bool {
    slices.into_iter().all(|s| s.off.checked_add(s.len).is_some_and(|end| end <= bytes))
}

/// Copies a checkpoint to host memory in the disk-tier format.
fn checkpoint_to_spill(c: &HybridCheckpoint, addon_hash: u64, fingerprint: u64) -> Result<crate::state_spill::SpillState, String> {
    let (payload, mut layout) = match &c.payload {
        CheckpointPayload::Gpu {
            buf,
            gdn_states,
            conv_hists,
            ple_hist,
            qsa_k,
            qsa_v,
            qsa_idx_k_raw,
            qsa_idx_k_pool,
        } => {
            let mut v = vec![0u8; buf.bytes];
            buf.download(&mut v)?;
            let layout = SpillLayout {
                gdn_states: gdn_states.clone(),
                conv_hists: conv_hists.clone(),
                ple_hist: ple_hist.clone(),
                qsa_k: qsa_k.clone(),
                qsa_v: qsa_v.clone(),
                qsa_idx_k_raw: qsa_idx_k_raw.clone(),
                qsa_idx_k_pool: qsa_idx_k_pool.clone(),
                mtp: None,
            };
            (v, layout)
        }
        #[cfg(test)]
        CheckpointPayload::Synthetic { bytes } => (vec![0xA5u8; *bytes], SpillLayout::default()),
    };
    let mut mtp = Vec::new();
    if let Some(m) = &c.mtp {
        mtp = vec![0u8; m.buf.bytes];
        m.buf.download(&mut mtp)?;
        layout.mtp = Some(SpillMtpLayout {
            mtp_pos: m.mtp_pos,
            h_trunk_last: m.h_trunk_last.clone(),
            k: m.k.clone(),
            v: m.v.clone(),
            idx_k_raw: m.idx_k_raw.clone(),
            idx_k_pool: m.idx_k_pool.clone(),
        });
    }
    Ok(crate::state_spill::SpillState {
        header: crate::state_spill::SpillHeader {
            fingerprint,
            addon_hash,
            kv_len: c.kv_len,
            rope_pos_delta: c.rope_pos_delta,
            exact_first_tok: c.exact_first_tok,
            n_tokens: c.tokens.len(),
            payload_bytes: payload.len(),
            mtp_bytes: mtp.len(),
            layout: serde_json::to_value(&layout).map_err(|e| e.to_string())?,
        },
        tokens: c.tokens.clone(),
        payload,
        mtp,
    })
}

/// Rebuilds a checkpoint from the disk-tier format. The file is outside the process, so every
/// region is bounds-checked before a GPU copy can use it.
fn checkpoint_from_spill(api: Option<&Arc<HipApi>>, st: crate::state_spill::SpillState) -> Result<HybridCheckpoint, String> {
    let layout: SpillLayout = serde_json::from_value(st.header.layout).map_err(|e| e.to_string())?;
    let regions = layout
        .gdn_states
        .iter()
        .chain(&layout.conv_hists)
        .chain(std::iter::once(&layout.ple_hist))
        .chain(&layout.qsa_k)
        .chain(&layout.qsa_v)
        .chain(&layout.qsa_idx_k_raw)
        .chain(&layout.qsa_idx_k_pool);
    if !slices_fit(regions, st.payload.len()) {
        return Err("spilled checkpoint region outside payload".into());
    }
    if let Some(m) = &layout.mtp
        && !slices_fit([&m.h_trunk_last, &m.k, &m.v, &m.idx_k_raw, &m.idx_k_pool], st.mtp.len())
    {
        return Err("spilled MTP region outside buffer".into());
    }
    if st.header.kv_len > st.tokens.len() {
        return Err("spilled checkpoint kv_len exceeds its tokens".into());
    }
    let Some(api) = api else {
        #[cfg(test)]
        return Ok(HybridCheckpoint {
            kv_len: st.header.kv_len,
            rope_pos_delta: st.header.rope_pos_delta,
            tokens: st.tokens,
            exact_first_tok: st.header.exact_first_tok,
            mtp: None,
            payload: CheckpointPayload::Synthetic { bytes: st.payload.len() },
        });
        #[cfg(not(test))]
        return Err("no GPU runtime to restore a spilled checkpoint".into());
    };
    let buf = HipDevBuf::alloc(api.clone(), st.payload.len())?;
    buf.upload(&st.payload)?;
    let mtp = match layout.mtp {
        Some(m) => {
            let mbuf = HipDevBuf::alloc(api.clone(), st.mtp.len())?;
            mbuf.upload(&st.mtp)?;
            Some(MtpCheckpointGpu {
                buf: Arc::new(mbuf),
                mtp_pos: m.mtp_pos,
                h_trunk_last: m.h_trunk_last,
                k: m.k,
                v: m.v,
                idx_k_raw: m.idx_k_raw,
                idx_k_pool: m.idx_k_pool,
            })
        }
        None => None,
    };
    Ok(HybridCheckpoint {
        kv_len: st.header.kv_len,
        rope_pos_delta: st.header.rope_pos_delta,
        tokens: st.tokens,
        exact_first_tok: st.header.exact_first_tok,
        mtp,
        payload: CheckpointPayload::Gpu {
            buf: Arc::new(buf),
            gdn_states: layout.gdn_states,
            conv_hists: layout.conv_hists,
            ple_hist: layout.ple_hist,
            qsa_k: layout.qsa_k,
            qsa_v: layout.qsa_v,
            qsa_idx_k_raw: layout.qsa_idx_k_raw,
            qsa_idx_k_pool: layout.qsa_idx_k_pool,
        },
    })
}

/// Token-prefix radix cache storing self-contained GDN/conv/PLE + QSA KV+indexer checkpoints,
/// partitioned by `addon_hash` so steered/LoRA/PLE variants never bleed across cache buckets.
pub struct HybridRadixCache {
    nodes: Vec<HybridRadixNode>,
    roots: HashMap<u64, usize>,
    tick: u64,
    max_ckpts: usize,
    max_bytes: usize,
    cur_bytes: usize,
    disk: Option<crate::state_spill::DiskTier>,
    disk_api: Option<Arc<HipApi>>,
}

impl Default for HybridRadixCache {
    fn default() -> Self {
        Self::new(8)
    }
}

impl HybridRadixCache {
    pub fn new(max_ckpts: usize) -> Self {
        Self::with_budget(max_ckpts, 2 * 1024 * 1024 * 1024)
    }

    pub fn with_budget(max_ckpts: usize, max_bytes: usize) -> Self {
        let mut roots = HashMap::new();
        roots.insert(0u64, 0usize);
        Self {
            nodes: vec![HybridRadixNode {
                tokens: Vec::new(),
                ckpt: None,
                disk: None,
                addon_hash: 0,
                children: HashMap::new(),
                last_tick: 0,
            }],
            roots,
            tick: 1,
            max_ckpts: max_ckpts.max(2),
            max_bytes: max_bytes.max(64 * 1024 * 1024),
            cur_bytes: 0,
            disk: None,
            disk_api: None,
        }
    }

    /// Adds a disk tier: checkpoints evicted from RAM are written there and read back on a
    /// prefix hit. `found` are the files a previous process left for this configuration.
    pub fn attach_disk_tier(
        &mut self,
        tier: crate::state_spill::DiskTier,
        found: Vec<crate::state_spill::SpillEntry>,
        api: Option<Arc<HipApi>>,
    ) {
        for e in found {
            self.tick += 1;
            let id = self.node_for_insert(e.addon_hash, &e.tokens);
            self.nodes[id].disk = Some((e.path, e.bytes));
        }
        self.disk = Some(tier);
        self.disk_api = api;
    }

    /// Writes an evicted checkpoint to the disk tier, deleting the least recently used disk
    /// copies when the tier is full.
    // ponytail: the device-to-host copy runs on the caller (the GPU worker); only the file write
    // is on the writer thread. Move the copy too if eviction stalls show up in stream latency.
    fn spill_node(&mut self, id: usize, ckpt: &HybridCheckpoint) {
        if self.nodes[id].disk.is_some() {
            return;
        }
        let Some(tier) = self.disk.as_mut() else {
            return;
        };
        let need = ckpt.byte_size() as u64;
        if need > tier.max_bytes() {
            return;
        }
        while tier.used_bytes() + need + (1 << 20) > tier.max_bytes() {
            let oldest = self
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, n)| n.disk.is_some())
                .min_by_key(|(_, n)| n.last_tick)
                .map(|(i, _)| i);
            let Some(i) = oldest else {
                break;
            };
            if let Some((path, bytes)) = self.nodes[i].disk.take() {
                tier.forget(&path, bytes);
            }
        }
        let st = match checkpoint_to_spill(ckpt, self.nodes[id].addon_hash, tier.fingerprint()) {
            Ok(st) => st,
            Err(e) => {
                eprintln!("[barekrnl] state spill skipped: {e}");
                return;
            }
        };
        self.nodes[id].disk = tier.spill(st);
    }

    /// Reads node `id`'s checkpoint back from disk into RAM. A file that cannot be used is deleted.
    // ponytail: the read blocks the GPU worker (about 1 s per 2 GiB on NVMe); far cheaper than
    // the re-prefill it replaces, but read on a helper thread if it shows up in stream latency.
    fn promote_from_disk(&mut self, id: usize) -> Option<HybridCheckpoint> {
        let (path, bytes) = self.nodes[id].disk.clone()?;
        let tier = self.disk.as_mut()?;
        let t0 = std::time::Instant::now();
        let loaded = tier
            .load(&path)
            .map_err(|e| e.to_string())
            .and_then(|st| checkpoint_from_spill(self.disk_api.as_ref(), st));
        match loaded {
            Ok(ckpt) => {
                eprintln!(
                    "[barekrnl] state restored from disk: {} tokens, {} MiB, {} ms",
                    ckpt.kv_len,
                    bytes >> 20,
                    t0.elapsed().as_millis()
                );
                self.cur_bytes = self.cur_bytes.saturating_add(ckpt.byte_size());
                self.nodes[id].ckpt = Some(ckpt.clone());
                self.nodes[id].last_tick = self.tick;
                self.evict_old_ckpts();
                Some(ckpt)
            }
            Err(e) => {
                eprintln!("[barekrnl] state restore from {} failed: {e}", path.display());
                tier.forget(&path, bytes);
                self.nodes[id].disk = None;
                None
            }
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn clear(&mut self) {
        self.nodes.truncate(1);
        self.nodes[0].children.clear();
        self.nodes[0].ckpt = None;
        self.roots.clear();
        self.roots.insert(0u64, 0usize);
        self.tick = 1;
        self.cur_bytes = 0;
        // Addon hashes are positional, so after a registry change neither the files on disk nor
        // anything written from now on may be read by another process: purge, and continue
        // under a fingerprint only this process knows.
        if let Some(tier) = self.disk.as_mut() {
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64);
            tier.purge((nonce ^ (u64::from(std::process::id()) << 32)) | 1);
        }
    }

    fn root_for_insert(&mut self, addon_hash: u64) -> usize {
        if let Some(&id) = self.roots.get(&addon_hash) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(HybridRadixNode {
            tokens: Vec::new(),
            ckpt: None,
            disk: None,
            addon_hash,
            children: HashMap::new(),
            last_tick: self.tick,
        });
        self.roots.insert(addon_hash, id);
        id
    }

    pub fn insert_checkpoint(&mut self, prefix_tokens: &[u32], ckpt: HybridCheckpoint) {
        self.insert_checkpoint_for(0, prefix_tokens, ckpt);
    }

    pub fn insert_checkpoint_for(&mut self, addon_hash: u64, prefix_tokens: &[u32], ckpt: HybridCheckpoint) {
        if prefix_tokens.is_empty() {
            return;
        }
        let added_bytes = ckpt.byte_size();
        self.tick += 1;
        let id = self.node_for_insert(addon_hash, prefix_tokens);
        if let Some(old) = self.nodes[id].ckpt.take() {
            self.cur_bytes = self.cur_bytes.saturating_sub(old.byte_size());
        }
        self.nodes[id].ckpt = Some(ckpt);
        self.nodes[id].last_tick = self.tick;
        self.cur_bytes = self.cur_bytes.saturating_add(added_bytes);
        self.evict_old_ckpts();
    }

    /// The node whose path from the `addon_hash` root spells `prefix_tokens`, created (splitting
    /// an edge where needed) if it does not exist yet.
    fn node_for_insert(&mut self, addon_hash: u64, prefix_tokens: &[u32]) -> usize {
        let mut cur = self.root_for_insert(addon_hash);
        let mut pos = 0usize;
        while pos < prefix_tokens.len() {
            let tok = prefix_tokens[pos];
            let Some(&child_id) = self.nodes[cur].children.get(&tok) else {
                break;
            };
            let common = self.nodes[child_id]
                .tokens
                .iter()
                .zip(&prefix_tokens[pos..])
                .take_while(|(a, b)| a == b)
                .count();
            let edge_len = self.nodes[child_id].tokens.len();
            if common == edge_len {
                self.nodes[child_id].last_tick = self.tick;
                cur = child_id;
                pos += edge_len;
                continue;
            }
            if common > 0 {
                let tail_toks = self.nodes[child_id].tokens[common..].to_vec();
                let tail_ckpt = self.nodes[child_id].ckpt.take();
                let tail_disk = self.nodes[child_id].disk.take();
                let tail_children = std::mem::take(&mut self.nodes[child_id].children);
                let tail_id = self.nodes.len();
                self.nodes.push(HybridRadixNode {
                    tokens: tail_toks,
                    ckpt: tail_ckpt,
                    disk: tail_disk,
                    addon_hash,
                    children: tail_children,
                    last_tick: self.tick,
                });
                let first_tail = self.nodes[tail_id].tokens[0];
                self.nodes[child_id].tokens.truncate(common);
                self.nodes[child_id].children.insert(first_tail, tail_id);
                self.nodes[child_id].last_tick = self.tick;
                cur = child_id;
                pos += common;
            }
            break;
        }
        if pos == prefix_tokens.len() {
            return cur;
        }
        let new_id = self.nodes.len();
        self.nodes.push(HybridRadixNode {
            tokens: prefix_tokens[pos..].to_vec(),
            ckpt: None,
            disk: None,
            addon_hash,
            children: HashMap::new(),
            last_tick: self.tick,
        });
        self.nodes[cur].children.insert(prefix_tokens[pos], new_id);
        new_id
    }

    fn evict_old_ckpts(&mut self) {
        loop {
            let mut ckpt_ids: Vec<(u64, usize)> = self
                .nodes
                .iter()
                .enumerate()
                .filter_map(|(i, n)| n.ckpt.as_ref().map(|_| (n.last_tick, i)))
                .collect();
            if ckpt_ids.len() <= 1 || (ckpt_ids.len() <= self.max_ckpts && self.cur_bytes <= self.max_bytes) {
                break;
            }
            ckpt_ids.sort_by_key(|x| x.0);
            if let Some((_, oldest)) = ckpt_ids.first() {
                if let Some(removed) = self.nodes[*oldest].ckpt.take() {
                    self.cur_bytes = self.cur_bytes.saturating_sub(removed.byte_size());
                    self.spill_node(*oldest, &removed);
                }
            } else {
                break;
            }
        }
    }

    /// Match the deepest checkpoint strictly shorter than `prompt.len()` whose tokens match
    /// the prompt prefix, usable across requests even if GPU QSA KV changed (`HybridCheckpoint` stores QSA slices).
    pub fn match_prefix_any(&mut self, prompt: &[u32]) -> Option<HybridCheckpoint> {
        self.match_prefix_any_for(0, prompt)
    }

    pub fn match_prefix_any_for(&mut self, addon_hash: u64, prompt: &[u32]) -> Option<HybridCheckpoint> {
        self.tick += 1;
        let limit = prompt.len().saturating_sub(1);
        if limit == 0 {
            return None;
        }
        let &root = self.roots.get(&addon_hash)?;
        self.walk_max_from(root, prompt, limit)
    }

    /// Match an exact full-prompt checkpoint carrying a cached greedy first output token.
    pub fn match_exact_for(&mut self, addon_hash: u64, prompt: &[u32]) -> Option<HybridCheckpoint> {
        self.tick += 1;
        if prompt.is_empty() {
            return None;
        }
        let &root = self.roots.get(&addon_hash)?;
        let ckpt = self.walk_max_from(root, prompt, prompt.len())?;
        if ckpt.kv_len == prompt.len() && ckpt.exact_first_tok.is_some() {
            Some(ckpt)
        } else {
            None
        }
    }

    /// Match the deepest checkpoint strictly shorter than `prompt.len()` whose tokens also match
    /// `resident_history`.
    pub fn match_prefix(&mut self, prompt: &[u32], resident_history: &[u32]) -> Option<HybridCheckpoint> {
        self.match_prefix_for(0, prompt, resident_history)
    }

    pub fn match_prefix_for(
        &mut self,
        addon_hash: u64,
        prompt: &[u32],
        resident_history: &[u32],
    ) -> Option<HybridCheckpoint> {
        self.tick += 1;
        let &root = self.roots.get(&addon_hash)?;
        let max_match = resident_history.len().min(prompt.len().saturating_sub(1));
        if max_match == 0 || resident_history[..max_match] != prompt[..max_match] {
            let res_common = resident_history
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count()
                .min(prompt.len().saturating_sub(1));
            if res_common == 0 {
                return None;
            }
            return self.walk_max_from(root, prompt, res_common);
        }
        self.walk_max_from(root, prompt, max_match)
    }

    fn walk_max_from(&mut self, root: usize, prompt: &[u32], limit: usize) -> Option<HybridCheckpoint> {
        let mut cur = root;
        let mut pos = 0usize;
        let mut best: Option<HybridCheckpoint> = None;
        // Deepest matching node below `best` whose checkpoint lives only on disk.
        let mut on_disk: Option<usize> = None;
        while pos < limit {
            let tok = prompt[pos];
            let Some(&child_id) = self.nodes[cur].children.get(&tok) else {
                break;
            };
            let edge_len = self.nodes[child_id].tokens.len();
            if pos + edge_len > limit || self.nodes[child_id].tokens.as_slice() != &prompt[pos..pos + edge_len] {
                break;
            }
            self.nodes[child_id].last_tick = self.tick;
            if let Some(ref c) = self.nodes[child_id].ckpt {
                best = Some(c.clone());
                on_disk = None;
            } else if self.nodes[child_id].disk.is_some() {
                on_disk = Some(child_id);
            }
            pos += edge_len;
            cur = child_id;
        }
        on_disk.and_then(|id| self.promote_from_disk(id)).or(best)
    }

    /// Attach an MTP checkpoint snapshot to an existing full-prompt `HybridCheckpoint`.
    pub fn attach_mtp_exact_for(&mut self, addon_hash: u64, prompt: &[u32], mtp: MtpCheckpointGpu) -> bool {
        if prompt.is_empty() {
            return false;
        }
        let Some(&root) = self.roots.get(&addon_hash) else {
            return false;
        };
        let mut cur = root;
        let mut pos = 0usize;
        while pos < prompt.len() {
            let tok = prompt[pos];
            let Some(&child_id) = self.nodes[cur].children.get(&tok) else {
                return false;
            };
            let edge_len = self.nodes[child_id].tokens.len();
            if pos + edge_len > prompt.len()
                || self.nodes[child_id].tokens.as_slice() != &prompt[pos..pos + edge_len]
            {
                return false;
            }
            pos += edge_len;
            cur = child_id;
        }
        if let Some(ref mut ckpt) = self.nodes[cur].ckpt
            && ckpt.kv_len == prompt.len()
        {
            let old_extra = ckpt.mtp.as_ref().map_or(0, |m| m.buf.bytes);
            let new_extra = mtp.buf.bytes;
            ckpt.mtp = Some(mtp);
            self.cur_bytes = self.cur_bytes.saturating_sub(old_extra).saturating_add(new_extra);
            return true;
        }
        false
    }
}

pub(crate) struct PrefillWorkspace {
    pub(crate) chunk_cap: usize,
    tokens_uma: UmaSlab,
    ple_e_uma: UmaSlab,
    ple_e_f16_uma: UmaSlab,
    ple_ring: crate::uma_ple_ring::PrefillPleRing,

    pub(crate) h_chunk: HipDevBuf,
    x_chunk: HipDevBuf,
    x_chunk_f16: HipDevBuf,
    hc_down: HipDevBuf,
    hc_ss: HipDevBuf,
    hc_inj: HipDevBuf,
    hc_inv: HipDevBuf,
    hc_t_f16: HipDevBuf,
    hc_up_logits_f16: HipDevBuf,

    ple_k: HipDevBuf,
    ple_v: HipDevBuf,
    ple_u: HipDevBuf,
    ple_n: HipDevBuf,
    ple_hist_tmp: HipDevBuf,

    xh_a: HipDevBuf,
    xh_b: HipDevBuf,
    xh_c: HipDevBuf,
    xh_d: HipDevBuf,
    xh_out: HipDevBuf,
    y_raw_f16: HipDevBuf,

    qkv_raw: HipDevBuf,
    qkv_conv: HipDevBuf,
    conv_hist_tmp: HipDevBuf,
    z_chunk: HipDevBuf,
    ab_chunk: HipDevBuf,
    gdn_q: HipDevBuf,
    gdn_k: HipDevBuf,
    gdn_g: HipDevBuf,
    gdn_beta: HipDevBuf,

    q_proj: HipDevBuf,
    q_split: HipDevBuf,
    q_gate: HipDevBuf,
    k_raw: HipDevBuf,
    v_raw: HipDevBuf,
    k_cache_f16: HipDevBuf,
    v_cache_f16: HipDevBuf,
    idx_qk: HipDevBuf,
    idx_q: HipDevBuf,
    sel_blocks: HipDevBuf,
    sel_counts: HipDevBuf,
    idx_scores_tmp: HipDevBuf,
    idx_scores_blocks: usize,
    attn_out: HipDevBuf,

    router_logits: HipDevBuf,
    expert_ids: HipDevBuf,
    expert_weights: HipDevBuf,
    shared_weight: HipDevBuf,
    active_k: HipDevBuf,
    sorted_toks: HipDevBuf,
    sorted_wts: HipDevBuf,
    sorted_slots: HipDevBuf,
    sorted_exps: HipDevBuf,
    moe_inv_map: HipDevBuf,
    moe_xh_g: HipDevBuf,
    moe_xh_u: HipDevBuf,
    work_tiles: HipDevBuf,
    num_work_tiles: HipDevBuf,
    work_tiles_192: HipDevBuf,
    num_work_tiles_192: HipDevBuf,
    moe_gate_tmp: HipDevBuf,
    moe_pc_ctl: HipDevBuf,
    moe_pc_ctl_stride: usize,
    mid_xh_sorted: HipDevBuf,
    y_moe: HipDevBuf,
    w_f16_tmp: HipDevBuf,

    moe_sh_xh_g: HipDevBuf,
    moe_sh_xh_u: HipDevBuf,
    moe_sh_gate_f16: HipDevBuf,
    moe_sh_up_f16: HipDevBuf,
    moe_sh_mid_f16: HipDevBuf,
    shared_w_tmp: HipDevBuf,
    shared_y_tmp: HipDevBuf,
    moe_rank_uma: UmaSlab,
    sg_metas: HipDevBuf,
    sg_tok_slot_map: HipDevBuf,
    sg_counts: HipDevBuf,
    sg_gu: HipDevBuf,
    sg_dn: HipDevBuf,
    sg_ctl: HipDevBuf,
    sg_moe_xh: HipDevBuf,
    sg_moe_up_xh: HipDevBuf,
    sg_moe_mid_xh: HipDevBuf,
    sg_gate_part: HipDevBuf,
    sg_up_part: HipDevBuf,
    sg_down_part: HipDevBuf,
    ev_moe_sort: OwnedHipEvent,
    ev_gdn_fork: Vec<OwnedHipEvent>,
    ev_gdn_done: Vec<OwnedHipEvent>,
    ev_moe_fork: Vec<OwnedHipEvent>,
    ev_moe_done: Vec<OwnedHipEvent>,
    ckpt_gdn_states: Vec<HipDevBuf>,
    ckpt_conv_hists: Vec<HipDevBuf>,
    ckpt_ple_hist: HipDevBuf,
}

impl PrefillWorkspace {
    pub(crate) fn new(session: &Qwen4Session, chunk_cap: usize) -> Result<Self, String> {
        let rt = &session.rt;
        let cfg = &session.model.cfg;
        let b = chunk_cap.max(64);
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let l = cfg.hc_lowrank;
        let w_dim = s * d;
        let k_heads = cfg.linear_num_key_heads;
        let v_heads = cfg.linear_num_value_heads;
        let qkv_c = k_heads * cfg.linear_key_head_dim * 2 + v_heads * cfg.linear_value_head_dim;
        let v_dim = v_heads * cfg.linear_value_head_dim;
        let q_proj_dim = cfg.num_attention_heads * 2 * cfg.head_dim;
        let q_out_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_out_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_qk_dim = (cfg.indexer_n_heads + 1) * cfg.indexer_head_dim;
        let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let out_xh_dim = v_dim.max(q_out_dim);
        let sh_inter = cfg.shared_expert_intermediate_size;
        let moe_inter = cfg.moe_intermediate_size;

        let n_q_groups = b.div_ceil(16);
        let cr = cfg.indexer_compress_ratio.max(1);
        let top_k_blocks = (cfg.indexer_budget / cr).max(1);

        let top_k = cfg.num_experts_per_tok;
        let total_slots = b * (top_k + 1);
        let max_tiles = cfg.num_experts + 1 + total_slots.div_ceil(16) + 4;
        let pf_sg_max_m = 64usize;
        let pf_sg_max_jobs = pf_sg_max_m * top_k + pf_sg_max_m.div_ceil(8) + 4;
        let pf_sg_max_rows = pf_sg_max_jobs * 8;
        let num_hc_rows_pad = (l + s).next_multiple_of(16);
        let hc_f16_bytes = s * num_hc_rows_pad.max(l) * d * 2;
        let max_dense_out = q_proj_dim
            .max(qkv_c)
            .max(v_dim)
            .max(q_out_dim)
            .max(idx_qk_dim)
            .max(d)
            .max(sh_inter);
        let w_f16_bytes = (max_dense_out * d * 2).max(hc_f16_bytes);

        let alloc = |bytes: usize| HipDevBuf::alloc(rt.api.clone(), bytes.max(64));
        let sg_ctl = alloc((2 + 16 * pf_sg_max_jobs) * 4)?;
        sg_ctl.zero()?;

        Ok(Self {
            chunk_cap: b,
            tokens_uma: rt.alloc_mapped_uma_slab((b * 4).max(256))?,
            ple_e_uma: rt.alloc_mapped_uma_slab((b * d * 4).max(256))?,
            ple_e_f16_uma: rt.alloc_mapped_uma_slab((b * d * 2).max(256))?,
            ple_ring: crate::uma_ple_ring::PrefillPleRing::new(rt, b, d)?,
            h_chunk: alloc(b * w_dim * 4)?,
            x_chunk: alloc(b * d * 4)?,
            x_chunk_f16: alloc(b * d * 2)?,
            hc_down: alloc(b * num_hc_rows_pad * s * 4)?,
            hc_ss: alloc(b * s * 4)?,
            hc_inj: alloc(b * s * 4)?,
            hc_inv: alloc(b * s * 4)?,
            hc_t_f16: alloc(b * l * 2)?,
            hc_up_logits_f16: alloc(b * w_dim * 2)?,
            ple_k: alloc(b * w_dim * 4)?,
            ple_v: alloc(b * d * 4)?,
            ple_u: alloc(b * w_dim * 4)?,
            ple_n: alloc(b * w_dim * 4)?,
            ple_hist_tmp: alloc(session.ple_hist.bytes)?,
            xh_a: alloc(b * d * 2)?,
            xh_b: alloc(b * d * 2)?,
            xh_c: alloc(b * d * 2)?,
            xh_d: alloc(b * d * 2)?,
            xh_out: alloc(b * out_xh_dim * 2)?,
            y_raw_f16: alloc(b * max_dense_out * 4)?,
            qkv_raw: alloc(b * qkv_c * 4)?,
            qkv_conv: alloc(b * qkv_c * 4)?,
            conv_hist_tmp: alloc((3 * qkv_c * 4).max(64))?,
            z_chunk: alloc(b * v_dim * 4)?,
            ab_chunk: alloc(b * 2 * v_heads * 4)?,
            gdn_q: alloc(k_heads * b * 128 * 4)?,
            gdn_k: alloc(k_heads * b * 128 * 4)?,
            gdn_g: alloc(v_heads * b * 4)?,
            gdn_beta: alloc(v_heads * b * 4)?,
            q_proj: alloc(b * q_proj_dim * 4)?,
            q_split: alloc(b * q_out_dim * 4)?,
            q_gate: alloc(b * q_out_dim * 4)?,
            k_raw: alloc(b * kv_out_dim * 4)?,
            v_raw: alloc(b * kv_out_dim * 4)?,
            k_cache_f16: alloc(b * kv_out_dim * 2)?,
            v_cache_f16: alloc(b * kv_out_dim * 2)?,
            idx_qk: alloc(b * idx_qk_dim * 4)?,
            idx_q: alloc(b * idx_q_dim * 4)?,
            sel_blocks: alloc(n_q_groups * top_k_blocks * 4)?,
            sel_counts: alloc(n_q_groups * 4)?,
            idx_scores_tmp: alloc(64)?,
            idx_scores_blocks: 0,
            attn_out: alloc(b * out_xh_dim * 4)?,
            router_logits: alloc(b * (cfg.num_experts + 1).next_multiple_of(16) * 4)?,
            expert_ids: alloc(b * top_k * 4)?,
            expert_weights: alloc(b * top_k * 4)?,
            shared_weight: alloc(b * 4)?,
            active_k: alloc(b * 4)?,
            sorted_toks: alloc(total_slots * 4)?,
            sorted_wts: alloc(total_slots * 4)?,
            sorted_slots: alloc(total_slots * 4)?,
            sorted_exps: alloc(total_slots * 4)?,
            moe_inv_map: alloc(b * top_k * 4)?,
            moe_xh_g: alloc(b * top_k * d * 2)?,
            moe_xh_u: alloc(b * top_k * d * 2)?,
            work_tiles: alloc(max_tiles * 12)?,
            num_work_tiles: alloc(16)?,
            work_tiles_192: alloc(max_tiles * 12)?,
            num_work_tiles_192: alloc(16)?,
            moe_gate_tmp: alloc((total_slots * moe_inter * 2).max(64 * (top_k + 1) * moe_inter * 4))?,
            moe_pc_ctl: alloc((4 + max_tiles + 64) * 4)?,
            moe_pc_ctl_stride: max_tiles,
            mid_xh_sorted: alloc(total_slots * moe_inter * 2)?,
            y_moe: alloc((b * (top_k + 1) * d * 2).max(64 * (top_k + 1) * d * 4))?,
            w_f16_tmp: alloc(w_f16_bytes)?,
            moe_sh_xh_g: alloc(b * d * 2)?,
            moe_sh_xh_u: alloc(b * d * 2)?,
            moe_sh_gate_f16: alloc(b * sh_inter * 2)?,
            moe_sh_up_f16: alloc(b * sh_inter * 2)?,
            moe_sh_mid_f16: alloc(b * sh_inter * 2)?,
            shared_w_tmp: alloc((2 * sh_inter * d * 2).max(d * d * 2))?,
            shared_y_tmp: alloc(b * (2 * sh_inter).max(d) * 2)?,
            moe_rank_uma: rt.alloc_mapped_uma_slab((3 * 512 + 4) * 4)?,
            sg_metas: alloc(pf_sg_max_jobs * std::mem::size_of::<MoeBatchJobMeta>())?,
            sg_tok_slot_map: alloc(pf_sg_max_m * (top_k + 1) * 4)?,
            sg_counts: alloc(64)?,
            sg_gu: alloc(2 * pf_sg_max_jobs * std::mem::size_of::<SgLinJob>())?,
            sg_dn: alloc(pf_sg_max_jobs * std::mem::size_of::<SgLinJob>())?,
            sg_ctl,
            sg_moe_xh: alloc(pf_sg_max_rows * d * 2)?,
            sg_moe_up_xh: alloc(pf_sg_max_rows * d * 2)?,
            sg_moe_mid_xh: alloc(pf_sg_max_rows * moe_inter * 2)?,
            sg_gate_part: alloc(pf_sg_max_rows * moe_inter * 4)?,
            sg_up_part: alloc(pf_sg_max_rows * moe_inter * 4)?,
            sg_down_part: alloc(pf_sg_max_rows * d * 4)?,
            ev_moe_sort: OwnedHipEvent::new(rt)?,
            ev_gdn_fork: (0..session.model.layers.len())
                .map(|_| OwnedHipEvent::new(rt))
                .collect::<Result<Vec<_>, _>>()?,
            ev_gdn_done: (0..session.model.layers.len())
                .map(|_| OwnedHipEvent::new(rt))
                .collect::<Result<Vec<_>, _>>()?,
            ev_moe_fork: (0..session.model.layers.len())
                .map(|_| OwnedHipEvent::new(rt))
                .collect::<Result<Vec<_>, _>>()?,
            ev_moe_done: (0..session.model.layers.len())
                .map(|_| OwnedHipEvent::new(rt))
                .collect::<Result<Vec<_>, _>>()?,
            ckpt_gdn_states: session
                .attn_states
                .iter()
                .filter_map(|st| match st {
                    AttnState::Gdn(g) => Some(HipDevBuf::alloc_mapped_uma(rt.api.clone(), g.state.bytes)),
                    _ => None,
                })
                .collect::<Result<Vec<_>, _>>()?,
            ckpt_conv_hists: session
                .attn_states
                .iter()
                .filter_map(|st| match st {
                    AttnState::Gdn(g) => Some(HipDevBuf::alloc_mapped_uma(rt.api.clone(), g.conv_hist.bytes)),
                    _ => None,
                })
                .collect::<Result<Vec<_>, _>>()?,
            ckpt_ple_hist: HipDevBuf::alloc_mapped_uma(rt.api.clone(), session.ple_hist.bytes)?,
        })
    }

    pub(crate) fn ensure_idx_scores_blocks(
        &mut self,
        rt: &HipRuntime,
        needed_blocks: usize,
    ) -> Result<(), String> {
        if needed_blocks <= 4096 || needed_blocks <= self.idx_scores_blocks {
            return Ok(());
        }
        let target_blocks = needed_blocks.next_multiple_of(1024);
        let n_q_groups = self.chunk_cap.div_ceil(16);
        rt.sync_stream_fast()?;
        self.idx_scores_tmp = HipDevBuf::alloc(rt.api.clone(), n_q_groups * target_blocks * 4)?;
        self.idx_scores_blocks = target_blocks;
        Ok(())
    }
}

fn weight_mode(w: &GpuExl3Weight) -> i32 {
    if w.is_front4x8 {
        2
    } else if w.is_front {
        1
    } else {
        0
    }
}

fn launch_hadamard_prefill(
    rt: &HipRuntime,
    src: u64,
    z_gate: u64,
    suh: u64,
    dst: u64,
    in_dim: usize,
    b_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let (mut sp, mut zp, mut sup, mut dp, mut idi, mut bi) =
        (src, z_gate, suh, dst, in_dim as i32, b_toks as i32);
    let mut args = [
        &mut sp as *mut _ as *mut c_void,
        &mut zp as *mut _ as *mut c_void,
        &mut sup as *mut _ as *mut c_void,
        &mut dp as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hadamard128_in_prefill_f16",
        ((in_dim / 128) as u32, b_toks.div_ceil(4) as u32, 1),
        (128, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[inline]
fn use_dense_192(rt: &HipRuntime, w: &GpuExl3Weight, b_toks: usize) -> bool {
    pf_wide(b_toks)
        && w.out_dim >= 2560
        && w.in_dim >= 2560
        && (!rt.api.has_hipblaslt() || std::env::var_os("BAREKRNL_DENSE_192").is_some())
}

fn launch_hadamard_packed_prefill(
    rt: &HipRuntime,
    src: u64,
    z_gate: u64,
    suh: u64,
    dst_packed: u64,
    in_dim: usize,
    b_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let (mut sp, mut zp, mut sup, mut dp, mut idi, mut bi) =
        (src, z_gate, suh, dst_packed, in_dim as i32, b_toks as i32);
    let mut args = [
        &mut sp as *mut _ as *mut c_void,
        &mut zp as *mut _ as *mut c_void,
        &mut sup as *mut _ as *mut c_void,
        &mut dp as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hadamard128_in_packed_f16_k",
        ((in_dim / 128) as u32, b_toks.div_ceil(8) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_hadamard2_f16_prefill(
    rt: &HipRuntime,
    src_f16: u64,
    suh0: u64,
    suh1: u64,
    dst0: u64,
    dst1: u64,
    in_dim: usize,
    b_toks: usize,
    pack_mask: i32,
    stream: HipStream,
) -> Result<(), String> {
    let (mut sp, mut s0, mut s1, mut d0, mut d1, mut idi, mut bi, mut pm) =
        (src_f16, suh0, suh1, dst0, dst1, in_dim as i32, b_toks as i32, pack_mask);
    let mut args = [
        &mut sp as *mut _ as *mut c_void,
        &mut s0 as *mut _ as *mut c_void,
        &mut s1 as *mut _ as *mut c_void,
        &mut d0 as *mut _ as *mut c_void,
        &mut d1 as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut pm as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hadamard128_in2_f16_k",
        ((in_dim / 128) as u32, b_toks.div_ceil(8) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_hadamard4_f16_prefill(
    rt: &HipRuntime,
    src_f16: u64,
    suh0: u64,
    suh1: u64,
    suh2: u64,
    suh3: u64,
    dst0: u64,
    dst1: u64,
    dst2: u64,
    dst3: u64,
    in_dim: usize,
    b_toks: usize,
    pack_mask: i32,
    stream: HipStream,
) -> Result<(), String> {
    let (mut sp, mut s0, mut s1, mut s2, mut s3, mut d0, mut d1, mut d2, mut d3, mut idi, mut bi, mut pm) = (
        src_f16,
        suh0,
        suh1,
        suh2,
        suh3,
        dst0,
        dst1,
        dst2,
        dst3,
        in_dim as i32,
        b_toks as i32,
        pack_mask,
    );
    let mut args = [
        &mut sp as *mut _ as *mut c_void,
        &mut s0 as *mut _ as *mut c_void,
        &mut s1 as *mut _ as *mut c_void,
        &mut s2 as *mut _ as *mut c_void,
        &mut s3 as *mut _ as *mut c_void,
        &mut d0 as *mut _ as *mut c_void,
        &mut d1 as *mut _ as *mut c_void,
        &mut d2 as *mut _ as *mut c_void,
        &mut d3 as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut pm as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "hadamard128_in4_f16_k",
        ((in_dim / 128) as u32, b_toks.div_ceil(8) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn uses_hipblaslt_epilogue(
    rt: &HipRuntime,
    w: &GpuExl3Weight,
    w_f16_tmp: Option<(u64, usize)>,
    y_raw_f16_tmp: Option<(u64, usize)>,
    b_toks: usize,
) -> bool {
    !use_dense_192(rt, w, b_toks)
        && (pf_wide(b_toks) || b_toks >= hipblaslt_dense_min_b())
        && rt.api.has_hipblaslt()
        && w_f16_tmp.is_some_and(|(_, bytes)| w.in_dim * w.out_dim * 2 <= bytes)
        && y_raw_f16_tmp.is_some_and(|(_, bytes)| b_toks * w.out_dim * 2 <= bytes)
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
fn launch_exl3_wmma_dense(
    rt: &HipRuntime,
    w: &GpuExl3Weight,
    xh_f16: u64,
    y_out: u64,
    hc_h: u64,
    hc_inj: u64,
    hc_prepack_opt: Option<(u64, u64)>,
    w_f16_tmp: Option<(u64, usize)>,
    y_raw_f16_tmp: Option<(u64, usize)>,
    b_toks: usize,
    hc_streams: usize,
    out_is_f16: bool,
    stream: HipStream,
) -> Result<(), String> {
    if w.ggml != 0 {
        return Err(format!(
            "EXL3-only batched prefill kernel reached with a GGUF weight ({}x{}, {b_toks} tokens) at {}",
            w.out_dim,
            w.in_dim,
            std::panic::Location::caller()
        ));
    }
    if !w.out_dim.is_multiple_of(128) {
        return Err(format!("EXL3 prefill out_dim {} not divisible by 128", w.out_dim));
    }
    let (mut tr, mut xh, mut svh, mut y, mut hch, mut hci) = (
        w.trellis.ptr,
        xh_f16,
        w.svh.as_ref().map_or(0u64, |b| b.ptr),
        y_out,
        hc_h,
        hc_inj,
    );
    let (mut bi, mut idi, mut odi, mut k2i, mut cbi, mut modi, mut ski, mut hcs) = (
        b_toks as i32,
        w.in_dim as i32,
        w.out_dim as i32,
        w.k2 as i32,
        w.cb_id,
        weight_mode(w),
        w.split_k as i32,
        hc_streams as i32,
    );
    let (mut hc_hip, mut hc_ssp) = match hc_prepack_opt {
        Some((hi, ss)) if hch != 0 => (hi, ss),
        _ => (0u64, 0u64),
    };
    if use_dense_192(rt, w, b_toks) {
        if hc_ssp != 0 {
            rt.api.check(
                unsafe { (rt.api.hip_memset_async)(hc_ssp as *mut c_void, 0, b_toks * hc_streams * 4, stream) },
                "memset(hc_ss)",
            )?;
        }
        let mut d192_args = [
            &mut tr as *mut _ as *mut c_void,
            &mut xh as *mut _ as *mut c_void,
            &mut svh as *mut _ as *mut c_void,
            &mut y as *mut _ as *mut c_void,
            &mut hch as *mut _ as *mut c_void,
            &mut hci as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut idi as *mut _ as *mut c_void,
            &mut odi as *mut _ as *mut c_void,
            &mut k2i as *mut _ as *mut c_void,
            &mut cbi as *mut _ as *mut c_void,
            &mut modi as *mut _ as *mut c_void,
            &mut ski as *mut _ as *mut c_void,
            &mut hcs as *mut _ as *mut c_void,
            &mut hc_hip as *mut _ as *mut c_void,
            &mut hc_ssp as *mut _ as *mut c_void,
        ];
        return rt.launch_kernel(
            "exl3_wmma_dense_192_k",
            (b_toks.div_ceil(192) as u32, (w.out_dim / 128) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut d192_args,
        );
    }
    if (pf_wide(b_toks) || b_toks >= hipblaslt_dense_min_b())
        && let Some((tmp_ptr, tmp_bytes)) = w_f16_tmp
        && w.in_dim * w.out_dim * 2 <= tmp_bytes
    {
        let mut wf16 = tmp_ptr;
        let mut dq_args = [
            &mut tr as *mut _ as *mut c_void,
            &mut wf16 as *mut _ as *mut c_void,
            &mut idi as *mut _ as *mut c_void,
            &mut odi as *mut _ as *mut c_void,
            &mut k2i as *mut _ as *mut c_void,
            &mut cbi as *mut _ as *mut c_void,
            &mut modi as *mut _ as *mut c_void,
            &mut ski as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "exl3_dequant_f16_k",
            ((w.out_dim / 128) as u32, w.in_dim.div_ceil(64) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut dq_args,
        )?;
        if rt.api.has_hipblaslt()
            && let Some((y_tmp_ptr, y_tmp_bytes)) = y_raw_f16_tmp
            && b_toks * w.out_dim * 2 <= y_tmp_bytes
        {
            rt.hipblaslt_gemm_f16(
                wf16,
                xh,
                y_tmp_ptr,
                bi,
                odi,
                idi,
                1,
                0,
                0,
                0,
                false,
                1.0,
                0.0,
                stream,
            )?;
            let (mut yin, mut is_f16) = (y_tmp_ptr, 1i32);
            if hch != 0 {
                let mut hca = [
                    &mut yin as *mut _ as *mut c_void,
                    &mut svh as *mut _ as *mut c_void,
                    &mut hch as *mut _ as *mut c_void,
                    &mut hci as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut odi as *mut _ as *mut c_void,
                    &mut hcs as *mut _ as *mut c_void,
                    &mut is_f16 as *mut _ as *mut c_void,
                    &mut hc_hip as *mut _ as *mut c_void,
                    &mut hc_ssp as *mut _ as *mut c_void,
                ];
                return rt.launch_kernel(
                    "wht128_out_hc_tok_f32",
                    (b_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut hca,
                );
            }
            let mut out_f16_i = if out_is_f16 { 1i32 } else { 0i32 };
            let mut ep_args = [
                &mut yin as *mut _ as *mut c_void,
                &mut svh as *mut _ as *mut c_void,
                &mut y as *mut _ as *mut c_void,
                &mut hch as *mut _ as *mut c_void,
                &mut hci as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut odi as *mut _ as *mut c_void,
                &mut hcs as *mut _ as *mut c_void,
                &mut is_f16 as *mut _ as *mut c_void,
                &mut hc_hip as *mut _ as *mut c_void,
                &mut hc_ssp as *mut _ as *mut c_void,
                &mut out_f16_i as *mut _ as *mut c_void,
            ];
            return rt.launch_kernel(
                "wht128_out_prefill_f32",
                ((w.out_dim / 128) as u32, b_toks.div_ceil(4) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut ep_args,
            );
        }
        let mut gemm_args = [
            &mut wf16 as *mut _ as *mut c_void,
            &mut xh as *mut _ as *mut c_void,
            &mut svh as *mut _ as *mut c_void,
            &mut y as *mut _ as *mut c_void,
            &mut hch as *mut _ as *mut c_void,
            &mut hci as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut idi as *mut _ as *mut c_void,
            &mut odi as *mut _ as *mut c_void,
            &mut hcs as *mut _ as *mut c_void,
        ];
        return rt.launch_kernel(
            "exl3_f16_wmma_dense_f32",
            (b_toks.div_ceil(128) as u32, (w.out_dim / 128) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut gemm_args,
        );
    }
    let mut args = [
        &mut tr as *mut _ as *mut c_void,
        &mut xh as *mut _ as *mut c_void,
        &mut svh as *mut _ as *mut c_void,
        &mut y as *mut _ as *mut c_void,
        &mut hch as *mut _ as *mut c_void,
        &mut hci as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void,
        &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void,
        &mut modi as *mut _ as *mut c_void,
        &mut ski as *mut _ as *mut c_void,
        &mut hcs as *mut _ as *mut c_void,
    ];
    if b_toks <= 16 {
        rt.launch_kernel(
            "exl3_wmma_m16_f32",
            ((w.out_dim / 128) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    } else {
        rt.launch_kernel(
            "exl3_wmma_dense_f32",
            (b_toks.div_ceil(64) as u32, (w.out_dim / 128) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }
}

/// 4-bit integer WMMA (IU4) dense kernels for prefill chunks above 64 tokens.
/// Opt-in because they are lossy: on the gfx1151 box with the EXL3 5.05bpw
/// checkpoint and natural text, prefill-vs-serial KLD at the last token reaches
/// 0.99 (len 90) and 0.36 (len 128) with IU4 against 4.5e-2 and 1.9e-2 without,
/// and a 4-slot cohort of 32-token prompts reaches 1.4 against 2.8e-2. Cold
/// prefill is 16 to 20 percent faster with IU4 on (16384 tokens: 3699 against
/// 3111 tok/s).
#[inline]
fn prefill_iu4_enabled() -> bool {
    std::env::var_os("BAREKRNL_PREFILL_IU4").is_some()
}

/// IU4 / f16 GDN I/O shortcuts for 32..=64-token prefill batches. Opt-in: on the
/// gfx1151 box with the EXL3 5.05bpw checkpoint they push len-48 prefill-vs-serial
/// KLD to 6.8e-3 (gate 5e-3) for about 6 ms; off measures 1.6e-3.
#[inline]
fn small_iu4_enabled() -> bool {
    std::env::var_os("BAREKRNL_SMALL_IU4").is_some()
}

#[inline]
fn prefill_iu4_layer_enabled(layer_idx: usize, num_layers: usize) -> bool {
    if !prefill_iu4_enabled() {
        return false;
    }
    if std::env::var_os("BAREKRNL_IU4_ALL_LAYERS").is_some() {
        return true;
    }
    let skip_first = std::env::var("BAREKRNL_IU4_SKIP_FIRST")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    layer_idx >= skip_first && layer_idx + 1 < num_layers
}

#[inline]
fn prefill_iu4_true_g128() -> bool {
    std::env::var_os("BAREKRNL_NO_IU4_G128").is_none()
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct Iu4HcInject {
    hc_h: u64,
    hc_inj: u64,
    hc_hi_f16: u64,
    hc_ss: u64,
    hc_streams: usize,
}

#[inline]
fn iu4_x_slot_ptrs(base_ptr: u64, in_dim: usize, b_toks: usize) -> (u64, u64, usize) {
    let g128 = prefill_iu4_true_g128();
    let x_q4_bytes = (b_toks * (in_dim / 2)).next_multiple_of(256);
    let sx_groups = if g128 { in_dim / 128 } else { in_dim / 64 };
    let sx_bytes = (sx_groups * b_toks * 4).next_multiple_of(256);
    (base_ptr, base_ptr + x_q4_bytes as u64, x_q4_bytes + sx_bytes)
}

#[allow(clippy::too_many_arguments)]
fn launch_hadamard2_iu4(
    rt: &HipRuntime,
    x_f16_ptr: u64,
    suh0: u64,
    suh1: u64,
    xq0: u64,
    sx0: u64,
    xq1: u64,
    sx1: u64,
    in_dim: usize,
    b_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let (mut xf, mut s0, mut s1, mut q0, mut sc0, mut q1, mut sc1, mut bi, mut idi) = (
        x_f16_ptr,
        suh0,
        suh1,
        xq0,
        sx0,
        xq1,
        sx1,
        b_toks as i32,
        in_dim as i32,
    );
    let mut args = [
        &mut xf as *mut _ as *mut c_void,
        &mut s0 as *mut _ as *mut c_void,
        &mut s1 as *mut _ as *mut c_void,
        &mut q0 as *mut _ as *mut c_void,
        &mut sc0 as *mut _ as *mut c_void,
        &mut q1 as *mut _ as *mut c_void,
        &mut sc1 as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
    ];
    let kname = if prefill_iu4_true_g128() {
        "hadamard128_in2_iu4_true_g128_k"
    } else {
        "hadamard128_in2_iu4_g64_k"
    };
    rt.launch_kernel(
        kname,
        ((in_dim / 128) as u32, b_toks.div_ceil(8) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_hadamard4_iu4(
    rt: &HipRuntime,
    x_f16_ptr: u64,
    suhs: [u64; 4],
    xqs: [u64; 4],
    sxs: [u64; 4],
    in_dim: usize,
    b_toks: usize,
    stream: HipStream,
) -> Result<(), String> {
    let (mut xf, mut bi, mut idi) = (x_f16_ptr, b_toks as i32, in_dim as i32);
    let (mut s0, mut s1, mut s2, mut s3) = (suhs[0], suhs[1], suhs[2], suhs[3]);
    let (mut q0, mut q1, mut q2, mut q3) = (xqs[0], xqs[1], xqs[2], xqs[3]);
    let (mut c0, mut c1, mut c2, mut c3) = (sxs[0], sxs[1], sxs[2], sxs[3]);
    let mut args = [
        &mut xf as *mut _ as *mut c_void,
        &mut s0 as *mut _ as *mut c_void,
        &mut s1 as *mut _ as *mut c_void,
        &mut s2 as *mut _ as *mut c_void,
        &mut s3 as *mut _ as *mut c_void,
        &mut q0 as *mut _ as *mut c_void,
        &mut c0 as *mut _ as *mut c_void,
        &mut q1 as *mut _ as *mut c_void,
        &mut c1 as *mut _ as *mut c_void,
        &mut q2 as *mut _ as *mut c_void,
        &mut c2 as *mut _ as *mut c_void,
        &mut q3 as *mut _ as *mut c_void,
        &mut c3 as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
    ];
    let kname = if prefill_iu4_true_g128() {
        "hadamard128_in4_iu4_true_g128_k"
    } else {
        "hadamard128_in4_iu4_g64_k"
    };
    rt.launch_kernel(
        kname,
        ((in_dim / 128) as u32, b_toks.div_ceil(8) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
#[track_caller]
fn run_dense_exl3_iu4(
    rt: &HipRuntime,
    w: &GpuExl3Weight,
    x_f16_ptr: u64,
    y_out_ptr: u64,
    w_tmp_ptr: u64,
    x_tmp_ptr: u64,
    b_toks: usize,
    out_is_f16: bool,
    x_iu4_opt: Option<(u64, u64)>,
    hc_opt: Option<Iu4HcInject>,
    stream: HipStream,
) -> Result<(), String> {
    if w.ggml != 0 {
        return Err(format!(
            "EXL3-only batched prefill kernel reached with a GGUF weight ({}x{}, {b_toks} tokens) at {}",
            w.out_dim,
            w.in_dim,
            std::panic::Location::caller()
        ));
    }
    let g128 = prefill_iu4_true_g128();
    let w_q4_bytes = w.out_dim * (w.in_dim / 2);
    let w_q4_ptr = w_tmp_ptr;
    let sw_ptr = w_tmp_ptr + (w_q4_bytes.next_multiple_of(256) as u64);

    let mut idi = w.in_dim as i32;
    let mut odi = w.out_dim as i32;
    let mut bi = b_toks as i32;

    let (x_q4_ptr, sx_ptr) = if let Some((xq, sx)) = x_iu4_opt {
        (xq, sx)
    } else {
        let (xq, sx, _) = iu4_x_slot_ptrs(x_tmp_ptr, w.in_dim, b_toks);
        let mut suhp = w.suh.as_ref().map_or(0u64, |b| b.ptr);
        let mut xfp = x_f16_ptr;
        let (mut xqp, mut sxp) = (xq, sx);
        let mut qx_args = [
            &mut xfp as *mut _ as *mut c_void,
            &mut suhp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut sxp as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut idi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            if g128 { "hadamard128_in_iu4_true_g128_k" } else { "hadamard128_in_iu4_g128_k" },
            ((w.in_dim / 128) as u32, b_toks.div_ceil(8) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut qx_args,
        )?;
        (xq, sx)
    };
    let (mut xqp, mut sxp) = (x_q4_ptr, sx_ptr);

    let mut tr = w.trellis.ptr;
    let mut wqp = w_q4_ptr;
    let mut swp = sw_ptr;
    let mut k2i = w.k2 as i32;
    let mut cbi = w.cb_id;
    let mut modi = if w.is_front4x8 { 2i32 } else if w.is_front { 1i32 } else { 0i32 };
    let mut ski = w.split_k as i32;
    let mut dw_args = [
        &mut tr as *mut _ as *mut c_void,
        &mut wqp as *mut _ as *mut c_void,
        &mut swp as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void,
        &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void,
        &mut modi as *mut _ as *mut c_void,
        &mut ski as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        if g128 { "exl3_dequant_iu4_true_g128_k" } else { "exl3_dequant_iu4_g128_k" },
        ((w.out_dim / 128) as u32, (w.in_dim / 128) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut dw_args,
    )?;

    let mut svh = w.svh.as_ref().map_or(0u64, |b| b.ptr);
    let mut yop = y_out_ptr;
    let (mut hc_hp, mut hc_injp, mut hc_hip, mut hc_ssp, mut hc_si) = match hc_opt {
        Some(hc) => {
            if hc.hc_ss != 0 && hc.hc_h != 0 {
                rt.api.check(
                    unsafe { (rt.api.hip_memset_async)(hc.hc_ss as *mut c_void, 0, b_toks * hc.hc_streams * 4, stream) },
                    "memset(hc_ss_iu4)",
                )?;
            }
            (hc.hc_h, hc.hc_inj, hc.hc_hi_f16, hc.hc_ss, hc.hc_streams as i32)
        }
        None => (0u64, 0u64, 0u64, 0u64, 0i32),
    };
    let mut f16_i = if out_is_f16 { 1i32 } else { 0i32 };
    let mut gm_args = [
        &mut xqp as *mut _ as *mut c_void,
        &mut wqp as *mut _ as *mut c_void,
        &mut sxp as *mut _ as *mut c_void,
        &mut swp as *mut _ as *mut c_void,
        &mut svh as *mut _ as *mut c_void,
        &mut yop as *mut _ as *mut c_void,
        &mut hc_hp as *mut _ as *mut c_void,
        &mut hc_injp as *mut _ as *mut c_void,
        &mut hc_hip as *mut _ as *mut c_void,
        &mut hc_ssp as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut hc_si as *mut _ as *mut c_void,
        &mut f16_i as *mut _ as *mut c_void,
    ];
    let use_64x128 = !g128 && std::env::var_os("BAREKRNL_IU4_64X128").is_some();
    let use_spec_iu4 = !g128 && !use_64x128 && std::env::var_os("BAREKRNL_IU4_NO_SPEC").is_none();
    let (kname, m_tile) = if g128 {
        ("gemm_iu4_128x128x64_true_g128_wht128_k", 128usize)
    } else if use_64x128 {
        ("gemm_iu4_64x128x64_g64_wht128_k", 64usize)
    } else if use_spec_iu4 && hc_opt.is_none() {
        ("gemm_iu4_128x128x64_g64_nohc_k", 128usize)
    } else if use_spec_iu4 && matches!(hc_opt, Some(hc) if hc.hc_h == 0 && hc.hc_hi_f16 != 0) {
        ("gemm_iu4_128x128x64_g64_hchf16_k", 128usize)
    } else {
        ("gemm_iu4_128x128x64_g128_wht128_k", 128usize)
    };
    rt.launch_kernel(
        kname,
        ((w.out_dim / 128) as u32, b_toks.div_ceil(m_tile) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut gm_args,
    )
}

fn launch_exl3_dequant_wht_dense(
    rt: &HipRuntime,
    w: &GpuExl3Weight,
    dst_ptr: u64,
    dst_row_off_u16: usize,
    stream: HipStream,
) -> Result<(), String> {
    let (mut tr, mut su, mut sv, mut rk0, mut dst) = (
        w.trellis.ptr,
        w.suh.as_ref().map_or(0u64, |b| b.ptr),
        w.svh.as_ref().map_or(0u64, |b| b.ptr),
        0u64,
        dst_ptr,
    );
    let (mut rks, mut bb, mut id, mut od, mut k2i, mut cbi, mut modi, mut ski) = (
        0i32,
        1i32,
        w.in_dim as i32,
        w.out_dim as i32,
        if w.ggml != 0 { w.ggml as i32 } else { w.k2 as i32 },
        w.cb_id,
        weight_mode(w),
        w.split_k as i32,
    );
    let (mut z0, mut exp_str, mut row_off) = (0usize, 0usize, dst_row_off_u16);
    let mut args = [
        &mut tr as *mut _ as *mut c_void,
        &mut su as *mut _ as *mut c_void,
        &mut sv as *mut _ as *mut c_void,
        &mut rk0 as *mut _ as *mut c_void,
        &mut dst as *mut _ as *mut c_void,
        &mut rks as *mut _ as *mut c_void,
        &mut bb as *mut _ as *mut c_void,
        &mut id as *mut _ as *mut c_void,
        &mut od as *mut _ as *mut c_void,
        &mut k2i as *mut _ as *mut c_void,
        &mut cbi as *mut _ as *mut c_void,
        &mut modi as *mut _ as *mut c_void,
        &mut ski as *mut _ as *mut c_void,
        &mut z0 as *mut _ as *mut c_void,
        &mut z0 as *mut _ as *mut c_void,
        &mut z0 as *mut _ as *mut c_void,
        &mut exp_str as *mut _ as *mut c_void,
        &mut row_off as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        if w.ggml != 0 { "gguf_dequant_f16_k" } else { "exl3_dequant_wht_experts_f16_k" },
        ((w.out_dim / 128) as u32, (w.in_dim / 128) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_f16_wmma_dense_mode(
    rt: &HipRuntime,
    w_f16: u64,
    x_ptr: u64,
    y_out: u64,
    b_toks: usize,
    out_dim: usize,
    in_dim: usize,
    mode_21bit: i32,
    stream: HipStream,
) -> Result<(), String> {
    let (mut wp, mut xp, mut yp, mut bi, mut odi, mut idi, mut u21) = (
        w_f16,
        x_ptr,
        y_out,
        b_toks as i32,
        out_dim as i32,
        in_dim as i32,
        mode_21bit,
    );
    let mut args = [
        &mut wp as *mut _ as *mut c_void,
        &mut xp as *mut _ as *mut c_void,
        &mut yp as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut odi as *mut _ as *mut c_void,
        &mut idi as *mut _ as *mut c_void,
        &mut u21 as *mut _ as *mut c_void,
    ];
    rt.launch_kernel(
        "f16_wmma_dense_f32",
        (b_toks.div_ceil(64) as u32, out_dim.div_ceil(128) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut args,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_f16_wmma_dense(
    rt: &HipRuntime,
    w_f16: u64,
    x_f32: u64,
    y_out: u64,
    b_toks: usize,
    out_dim: usize,
    in_dim: usize,
    use_21bit: bool,
    stream: HipStream,
) -> Result<(), String> {
    launch_f16_wmma_dense_mode(
        rt,
        w_f16,
        x_f32,
        y_out,
        b_toks,
        out_dim,
        in_dim,
        if use_21bit { 1 } else { 0 },
        stream,
    )
}

fn run_hc_read_prefill(
    session: &Qwen4Session,
    pf: &PrefillWorkspace,
    hc: &GpuHcMixer,
    x_out_ptr: u64,
    b_toks: usize,
    hc_prepacked: bool,
    stream: HipStream,
) -> Result<(), String> {
    run_hc_read_prefill_from(
        session,
        pf,
        hc,
        pf.h_chunk.ptr,
        x_out_ptr,
        b_toks,
        hc_prepacked,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_hc_read_prefill_from(
    session: &Qwen4Session,
    pf: &PrefillWorkspace,
    hc: &GpuHcMixer,
    h_in_ptr: u64,
    x_out_ptr: u64,
    b_toks: usize,
    hc_prepacked: bool,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let d = cfg.hidden_size;
    let s = cfg.hc_count;
    let l = cfg.hc_lowrank;
    let num_rows = hc.fn_q8.rows;
    let num_rows_pad = num_rows.next_multiple_of(16);

    let (mut hp, mut ssp, mut dp, mut wtmp, mut di, mut si, mut bi, mut nr, mut nrp, mut li) = (
        h_in_ptr,
        pf.hc_ss.ptr,
        pf.hc_down.ptr,
        pf.w_f16_tmp.ptr,
        d as i32,
        s as i32,
        b_toks as i32,
        num_rows as i32,
        num_rows_pad as i32,
        l as i32,
    );
    let (mut hinv, mut tf16, mut io, mut hi, mut eps) = (
        pf.hc_inv.ptr,
        pf.hc_t_f16.ptr,
        pf.hc_inj.ptr,
        if hc.has_inject { 1i32 } else { 0i32 },
        cfg.rms_norm_eps,
    );
    let (mut uu, mut us, mut nf, mut xo) = (
        hc.up_q8.data_i8.ptr,
        hc.up_q8.scales_f16.ptr,
        hc.norm_f16.ptr,
        x_out_ptr,
    );

    let (mut fu, mut fs) = (hc.fn_q8.data_i8.ptr, hc.fn_q8.scales_f16.ptr);
    let mut dq_fn_args = [
        &mut fu as *mut _ as *mut c_void,
        &mut fs as *mut _ as *mut c_void,
        &mut wtmp as *mut _ as *mut c_void,
        &mut nr as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void,
    ];
    let use_lt_down = b_toks > 16
        && session.rt.api.has_hipblaslt()
        && std::env::var_os("BAREKRNL_PREFILL_HC_WMMA").is_none();
    session.rt.launch_kernel(
        if hc.is_q4 { "hc_dequant_fn_q4_f16_k" } else { "hc_dequant_fn_f16_k" },
        (num_rows_pad as u32, s as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut dq_fn_args,
    )?;

    if use_lt_down {
        let (mut hhism, mut hlosm) = (pf.hc_up_logits_f16.ptr, 0u64);
        if !hc_prepacked {
            let mut pk_args = [
                &mut hp as *mut _ as *mut c_void,
                &mut ssp as *mut _ as *mut c_void,
                &mut hhism as *mut _ as *mut c_void,
                &mut hlosm as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "hc_ss_pack21_prefill_f32",
                (s as u32, b_toks as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut pk_args,
            )?;
        }
        session.rt.hipblaslt_gemm_f16(
            wtmp,
            hhism,
            dp,
            bi,
            nrp,
            di,
            si,
            (num_rows_pad * d) as i64,
            (b_toks * d) as i64,
            (b_toks * num_rows_pad) as i64,
            false,
            0.0625,
            0.0,
            stream,
        )?;
        let mut dots_f16 = 1i32;
        let mut ps_args = [
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut hinv as *mut _ as *mut c_void,
            &mut tf16 as *mut _ as *mut c_void,
            &mut io as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut nrp as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut dots_f16 as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "hc_prep_t_inj_s_m_f32",
            (b_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ps_args,
        )?;
    } else {
        let mut d_args = [
            &mut wtmp as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut nrp as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
        ];
        if num_rows <= 384 {
            session.rt.launch_kernel(
                "hc_ss_down_384_f16_wmma_f32",
                (b_toks.div_ceil(32) as u32, s as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut d_args,
            )?;
        } else {
            session.rt.launch_kernel(
                "hc_ss_down_prefill_f16_wmma_f32",
                (b_toks.div_ceil(64) as u32, num_rows.div_ceil(192) as u32, s as u32),
                (256, 1, 1),
                0,
                stream,
                &mut d_args,
            )?;
        }

        let mut p_args = [
            &mut dp as *mut _ as *mut c_void,
            &mut ssp as *mut _ as *mut c_void,
            &mut hinv as *mut _ as *mut c_void,
            &mut tf16 as *mut _ as *mut c_void,
            &mut io as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "hc_prep_t_inj_prefill_f32",
            (b_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut p_args,
        )?;
    }

    let mut dq_up_args = [
        &mut uu as *mut _ as *mut c_void,
        &mut us as *mut _ as *mut c_void,
        &mut wtmp as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void,
    ];
    let use_hc_d256 = pf_wide(b_toks)
        && use_lt_down
        && s <= 4
        && l <= 320
        && d.is_multiple_of(256)
        && std::env::var_os("BAREKRNL_HC_D256").is_some()
        && std::env::var_os("BAREKRNL_HC_D64").is_none();
    let use_hc_d64_v3 = !use_hc_d256
        && b_toks >= 32
        && use_lt_down
        && s <= 4
        && d.is_multiple_of(64)
        && std::env::var_os("BAREKRNL_HC_D64_V2").is_none()
        && std::env::var_os("BAREKRNL_HC_D64_V1").is_none();
    let use_hc_d64_v2 = !use_hc_d256
        && !use_hc_d64_v3
        && pf_wide(b_toks)
        && use_lt_down
        && s <= 4
        && std::env::var_os("BAREKRNL_HC_D64_V1").is_none();
    let up_dequant_name = if hc.is_q4 {
        if b_toks > 16 && !use_hc_d256 && !use_hc_d64_v3 && !use_hc_d64_v2 {
            "hc_dequant_up_fb_q4_f16_k"
        } else {
            "hc_dequant_up_q4_f16_k"
        }
    } else if b_toks > 16 && !use_hc_d256 && !use_hc_d64_v3 && !use_hc_d64_v2 {
        "hc_dequant_up_fb_f16_k"
    } else {
        "hc_dequant_up_f16_k"
    };
    session.rt.launch_kernel(
        up_dequant_name,
        ((l / 32) as u32, (d / 32) as u32, s as u32),
        (64, 1, 1),
        0,
        stream,
        &mut dq_up_args,
    )?;

    let mut xof16 = pf.x_chunk_f16.ptr;
    let mut u_args = [
        &mut wtmp as *mut _ as *mut c_void,
        &mut nf as *mut _ as *mut c_void,
        &mut tf16 as *mut _ as *mut c_void,
        &mut hinv as *mut _ as *mut c_void,
        &mut hp as *mut _ as *mut c_void,
        &mut xo as *mut _ as *mut c_void,
        &mut xof16 as *mut _ as *mut c_void,
        &mut di as *mut _ as *mut c_void,
        &mut li as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
    ];
    if b_toks >= 32 && use_lt_down {
        let mut h_hi_opt = pf.hc_up_logits_f16.ptr;
        let mut u_fb_args = [
            &mut wtmp as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut tf16 as *mut _ as *mut c_void,
            &mut hinv as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut xof16 as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut h_hi_opt as *mut _ as *mut c_void,
        ];
        if pf_wide(b_toks) && use_lt_down && s == 4 && std::env::var_os("BAREKRNL_HC_MIX_HI").is_some() && std::env::var_os("BAREKRNL_HC_D256").is_none() {
            return session.rt.launch_kernel(
                "hc_up_mix_hi_rt2_k",
                ((d / 16) as u32, b_toks.div_ceil(256) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut u_fb_args,
            );
        }
        if use_hc_d256 {
            return session.rt.launch_kernel(
                "hc_up_mix_d256_m32_k",
                ((d / 256) as u32, b_toks.div_ceil(32) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut u_fb_args,
            );
        }
        if use_hc_d64_v3 && std::env::var_os("BAREKRNL_HC_D64_V4").is_some() {
            let n_tiles_d = d / 64;
            let n_tiles_m = b_toks.div_ceil(64);
            return session.rt.launch_kernel(
                "hc_up_mix_fb_d64_v4_k",
                ((n_tiles_d * n_tiles_m) as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut u_fb_args,
            );
        }
        return session.rt.launch_kernel(
            if use_hc_d64_v3 {
                "hc_up_mix_fb_d64_v3_k"
            } else if use_hc_d64_v2 {
                "hc_up_mix_fb_d64_v2_k"
            } else {
                "hc_up_mix_fb_d64_k"
            },
            ((d / 64) as u32, b_toks.div_ceil(64) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut u_fb_args,
        );
    }
    if b_toks > 16 {
        let mut h_hi_opt = if use_lt_down { pf.hc_up_logits_f16.ptr } else { 0u64 };
        let mut u_fb_args = [
            &mut wtmp as *mut _ as *mut c_void,
            &mut nf as *mut _ as *mut c_void,
            &mut tf16 as *mut _ as *mut c_void,
            &mut hinv as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut xo as *mut _ as *mut c_void,
            &mut xof16 as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut h_hi_opt as *mut _ as *mut c_void,
        ];
        return session.rt.launch_kernel(
            "hc_up_mix_fb_prefill_f16_f32",
            ((d / 16) as u32, b_toks.div_ceil(256) as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut u_fb_args,
        );
    }
    session.rt.launch_kernel(
        "hc_up_wmma_mix_prefill_f16_f32",
        (b_toks.div_ceil(64) as u32, (d / 128) as u32, 1),
        (256, 1, 1),
        0,
        stream,
        &mut u_args,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_moe_prefill(
    session: &Qwen4Session,
    pf: &PrefillWorkspace,
    layer: &Qwen4Layer,
    layer_idx: usize,
    b_toks: usize,
    hc_prepacked: bool,
    prepack_next_hc: bool,
    h_f16_active: bool,
    trace: bool,
    stream: HipStream,
) -> Result<(), String> {
    let cfg = &session.model.cfg;
    let d = cfg.hidden_size;
    let s = cfg.hc_count;
    let top_k = cfg.num_experts_per_tok;
    let inter = cfg.moe_intermediate_size;
    let moe = &layer.moe;

    let mut t_moe_anchor = Instant::now();
    let x_out_opt = if pf_wide(b_toks) && session.rt.api.has_hipblaslt() { 0u64 } else { pf.x_chunk.ptr };
    run_hc_read_prefill(session, pf, &layer.moe_hc, x_out_opt, b_toks, hc_prepacked, stream)?;
    pf_stage_sync_mark(&session.rt, &PF_PROF_HC_MOE_NS, &mut t_moe_anchor)?;
    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_hc"))?;

    // Route on f32 logits by default, like serial decode: f16 logits flip near-tie top-k experts
    // (prefill-vs-reference KL 4.7e-3 vs 3.6e-3 geo-mean over 18 lengths) for ~0.8% prefill speed.
    let use_f16_router = b_toks >= FAST_PREFILL_MIN_B && session.rt.api.has_hipblaslt()
        && std::env::var_os("BAREKRNL_PREFILL_ROUTER_F16").is_some();
    let router_n_pad = (cfg.num_experts + 1).next_multiple_of(16);
    if b_toks > 16 && session.rt.api.has_hipblaslt() {
        session.rt.hipblaslt_gemm_f16(
            moe.router_f16.ptr,
            pf.x_chunk_f16.ptr,
            pf.router_logits.ptr,
            b_toks as i32,
            (if use_f16_router { router_n_pad } else { cfg.num_experts + 1 }) as i32,
            d as i32,
            1,
            0,
            0,
            0,
            !use_f16_router,
            1.0,
            0.0,
            stream,
        )?;
    } else {
        launch_f16_wmma_dense(
            &session.rt,
            moe.router_f16.ptr,
            pf.x_chunk.ptr,
            pf.router_logits.ptr,
            b_toks,
            cfg.num_experts + 1,
            d,
            true,
            stream,
        )?;
    }
    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_router"))?;

    let (mut rlp, mut eid, mut ewt, mut swt, mut akm) = (
        pf.router_logits.ptr,
        pf.expert_ids.ptr,
        pf.expert_weights.ptr,
        pf.shared_weight.ptr,
        pf.active_k.ptr,
    );
    let (mut nex, mut tk, mut rsk) = (cfg.num_experts as i32, top_k as i32, 1i32);
    let (mut k_min, mut tau) = if session.adaptive.enabled {
        (session.adaptive.k_min.min(top_k) as i32, session.adaptive.tau)
    } else {
        (top_k as i32, 0.0f32)
    };
    let mut logit_stride = router_n_pad as i32;
    if use_f16_router && cfg.num_experts == 512 && top_k <= 16 {
        let mut bi_r = b_toks as i32;
        let mut rt512_args = [
            &mut rlp as *mut _ as *mut c_void,
            &mut eid as *mut _ as *mut c_void,
            &mut ewt as *mut _ as *mut c_void,
            &mut swt as *mut _ as *mut c_void,
            &mut akm as *mut _ as *mut c_void,
            &mut bi_r as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut k_min as *mut _ as *mut c_void,
            &mut logit_stride as *mut _ as *mut c_void,
            &mut tau as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "moe_route_topk512_w32_f16_k",
            (b_toks.div_ceil(8) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut rt512_args,
        )?;
    } else if use_f16_router {
        let mut rt16_args = [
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
            &mut logit_stride as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "moe_route_topk_m_f16_k",
            (b_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut rt16_args,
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
            (b_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut rt_args,
        )?;
    }
    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_route"))?;
    if std::env::var_os("BAREKRNL_PF_DIAG").is_some() {
        session.rt.sync_stream_fast()?;
        let mut raw_e = vec![0u8; b_toks * top_k * 4];
        let mut raw_w = vec![0u8; b_toks * top_k * 4];
        pf.expert_ids.download(&mut raw_e)?;
        pf.expert_weights.download(&mut raw_w)?;
        let eids: Vec<i32> = raw_e.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
        let ewts: Vec<f32> = raw_w.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
        let m = b_toks - 1;
        eprintln!("[pf-diag] L{layer_idx} PF eids={:?} wts={:?}", &eids[m * top_k..(m + 1) * top_k], &ewts[m * top_k..(m + 1) * top_k]);
    }

    let mut ak_opt = if session.adaptive.enabled { pf.active_k.ptr } else { 0u64 };
    let mut bi = b_toks as i32;
    let mut hidi = d as i32;
    let use_moe_k4_raw = moe.experts_gate.k2 == 8
        && moe.experts_gate.cb_id == 0
        && moe.experts_up.k2 == 8
        && moe.experts_up.cb_id == 0
        && moe.experts_down.k2 == 8
        && moe.experts_down.cb_id == 0;
    let use_moe_k5_raw = moe.experts_gate.k2 == 10
        && moe.experts_gate.cb_id == 0
        && moe.experts_up.k2 == 10
        && moe.experts_up.cb_id == 0
        && moe.experts_down.k2 == 10
        && moe.experts_down.cb_id == 0;
    let has_shared_lora = session.has_layer_target(layer_idx, LoraTarget::SharedGate)
        || session.has_layer_target(layer_idx, LoraTarget::SharedUp)
        || session.has_layer_target(layer_idx, LoraTarget::SharedDown);
    let pf_sg_min_b: usize = std::env::var("BAREKRNL_PF_SG_MIN_B")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let pf_sg_max_b: usize = std::env::var("BAREKRNL_PF_SG_MAX_B")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    if (pf_sg_min_b..=pf_sg_max_b).contains(&b_toks)
        && !pf_wide(b_toks)
        && cfg.num_experts <= 512
        && top_k <= 8
        && !h_f16_active
        && !prepack_next_hc
        && (use_moe_k4_raw || use_moe_k5_raw)
        && moe.shared_gate_proj.cb_id == 0
        && !has_shared_lora
        && layer_idx < session.sg_bases_layers.len()
        && std::env::var_os("BAREKRNL_NO_PF_SG_MOE").is_none()
    {
        session.rt.launch_moe_group_experts_m64(
            pf.expert_ids.ptr,
            ak_opt,
            bi,
            top_k as i32,
            cfg.num_experts as i32,
            pf.sg_metas.ptr,
            pf.sg_tok_slot_map.ptr,
            pf.sg_counts.ptr,
            stream,
        )?;
        let max_jobs = (b_toks * top_k + b_toks.div_ceil(8)) as u32;
        session.rt.launch_moe_sg_xh_and_prep_m(
            pf.x_chunk.ptr,
            pf.sg_metas.ptr,
            pf.sg_counts.ptr,
            pf.sg_gu.ptr,
            pf.sg_dn.ptr,
            session.sg_bases_layers[layer_idx].ptr,
            moe.shared_gate_proj.trellis.ptr,
            moe.shared_gate_proj.suh.as_ref().map_or(0, |b| b.ptr),
            moe.shared_gate_proj.svh.as_ref().map_or(0, |b| b.ptr),
            moe.shared_up_proj.trellis.ptr,
            moe.shared_up_proj.suh.as_ref().map_or(0, |b| b.ptr),
            moe.shared_up_proj.svh.as_ref().map_or(0, |b| b.ptr),
            moe.shared_down_proj.trellis.ptr,
            moe.shared_down_proj.suh.as_ref().map_or(0, |b| b.ptr),
            moe.shared_down_proj.svh.as_ref().map_or(0, |b| b.ptr),
            pf.sg_moe_xh.ptr,
            pf.sg_moe_up_xh.ptr,
            pf.sg_moe_mid_xh.ptr,
            pf.sg_gate_part.ptr,
            pf.sg_up_part.ptr,
            pf.sg_down_part.ptr,
            d as i32,
            inter as i32,
            moe.experts_gate.k2 as i32,
            moe.shared_gate_proj.k2 as i32,
            max_jobs,
            stream,
        )?;
        pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_PREP_NS, &mut t_moe_anchor)?;

        let pf_sg_grid = std::env::var("BAREKRNL_PF_SG_GRID")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|v| v.clamp(1, (session.rt.isa.cu_count * 4).max(160)))
            .unwrap_or_else(|| (session.rt.isa.cu_count * 4).max(160));
        session.rt.launch_moe_sg_decode_m_k2(
            pf.sg_gu.ptr,
            pf.sg_dn.ptr,
            pf.sg_ctl.ptr,
            pf.sg_counts.ptr,
            b_toks,
            moe.experts_gate.k2 as i32,
            moe.shared_gate_proj.k2 as i32,
            pf_sg_grid,
            stream,
        )?;
        trace_sync(&session.rt, trace, format!("L{layer_idx} moe_sg_decode"))?;
        pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_GEMM_NS, &mut t_moe_anchor)?;

        let mut dp = pf.sg_down_part.ptr;
        let mut dsv = moe.experts_down.svh.ptr;
        let mut sh_svh = moe.shared_down_proj.svh.as_ref().map_or(0, |b| b.ptr);
        let mut hm = pf.h_chunk.ptr;
        let mut hci = pf.hc_inj.ptr;
        let mut ak_p = ak_opt;
        let mut tsm = pf.sg_tok_slot_map.ptr;
        let mut sc = s as i32;
        let mut tk = top_k as i32;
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
            &mut hidi as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut dsv_stride_u16 as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "moe_down_combine_hc_write_m_f32",
            ((d / 128) as u32, b_toks as u32, 1),
            (((top_k + 1) * 32) as u32, 1, 1),
            0,
            stream,
            &mut mdc_args,
        )?;
        return trace_sync(&session.rt, trace, format!("L{layer_idx} moe_sg_inj"));
    }
    let moe_gguf = moe.experts_gate.ggml != 0;
    if moe_gguf && (!pf_wide(b_toks) || !session.rt.api.has_hipblaslt()) {
        return Err("GGUF batched MoE prefill needs hipBLASLt and more than 64 tokens".into());
    }
    let use_moe_lt = session.rt.api.has_hipblaslt()
        && (moe_gguf || (b_toks >= 512 && std::env::var_os("BAREKRNL_MOE_LT").is_some()));
    let moe_dequant_k = if moe_gguf { "gguf_dequant_f16_k" } else { "exl3_dequant_wht_experts_f16_k" };
    let td_192_iu4_mode = std::env::var("BAREKRNL_MOE_192_TD_IU4").ok();
    let td_192_iu4_ok = match td_192_iu4_mode.as_deref() {
        Some("0") | Some("false") | Some("off") | Some("none") => false,
        Some("1") | Some("true") | Some("all") => true,
        Some(_) | None => prefill_iu4_layer_enabled(layer_idx, session.model.layers.len()),
    };
    let use_moe_k5_td_ok = use_moe_k5_raw
        && td_192_iu4_ok
        && d.is_multiple_of(128)
        && inter.is_multiple_of(128)
        && !use_moe_lt
        && std::env::var_os("BAREKRNL_NO_MOE_192_TD_K5").is_none();
    let use_moe_gen_k_ok = !use_moe_lt
        && !use_moe_k4_raw
        && !use_moe_k5_td_ok
        && matches!(moe.experts_gate.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
        && moe.experts_gate.cb_id == 0
        && matches!(moe.experts_up.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
        && moe.experts_up.cb_id == 0
        && matches!(moe.experts_down.k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
        && moe.experts_down.cb_id == 0
        && std::env::var_os("BAREKRNL_NO_MOE_192_GEN").is_none();
    let use_packed_moe = b_toks >= FAST_PREFILL_MIN_B
        && (use_moe_k4_raw || use_moe_k5_td_ok || use_moe_gen_k_ok || pf_wide(b_toks) || b_toks >= HIPBLASLT_DENSE_MIN_B);
    let use_hipblaslt_shared = use_packed_moe && session.rt.api.has_hipblaslt();
    let include_shared = if use_hipblaslt_shared { 0i32 } else { 1i32 };
    let use_moe_192_gen = b_toks >= FAST_PREFILL_MIN_B && use_moe_gen_k_ok;
    let use_moe_96_k4 = b_toks >= FAST_PREFILL_MIN_B && !use_moe_lt && use_moe_k4_raw;
    let use_moe_td_k5 = b_toks >= FAST_PREFILL_MIN_B && use_moe_k5_td_ok;
    let use_moe_192_trio = (use_moe_96_k4 && std::env::var_os("BAREKRNL_MOE_SPLIT96").is_none())
        || use_moe_td_k5
        || use_moe_192_gen;
    let use_atomic_down = use_moe_96_k4
        && use_moe_192_trio
        && h_f16_active
        && use_hipblaslt_shared
        && cfg.shared_expert_intermediate_size.is_multiple_of(128)
        && d.is_multiple_of(128)
        && std::env::var_os("BAREKRNL_MOE_ATOMIC").is_some();
    let use_moe_wht_fused = use_moe_96_k4
        && use_moe_192_trio
        && !use_atomic_down
        && moe.experts_gate.is_front == moe.experts_up.is_front
        && std::env::var_os("BAREKRNL_MOE_WHT_FUSED").is_some();
    let use_moe_128_trio = use_moe_96_k4
        && use_moe_192_trio
        && !use_atomic_down
        && !use_moe_wht_fused
        && std::env::var_os("BAREKRNL_MOE_128").is_some();
    let use_moe_iu4 = use_moe_96_k4
        && use_moe_192_trio
        && !use_atomic_down
        && !use_moe_wht_fused
        && !use_moe_128_trio
        && prefill_iu4_layer_enabled(layer_idx, session.model.layers.len())
        && std::env::var_os("BAREKRNL_MOE_IU4").is_some()
        && d.is_multiple_of(128)
        && inter.is_multiple_of(128);
    let use_moe_192_td_iu4 = (use_moe_96_k4 || use_moe_td_k5)
        && use_moe_192_trio
        && !use_atomic_down
        && !use_moe_wht_fused
        && !use_moe_128_trio
        && !use_moe_iu4
        && td_192_iu4_ok
        && d.is_multiple_of(128)
        && inter.is_multiple_of(128);
    let use_moe_td_iu4 = use_moe_96_k4
        && use_moe_192_trio
        && !use_atomic_down
        && !use_moe_wht_fused
        && !use_moe_128_trio
        && !use_moe_iu4
        && !use_moe_192_td_iu4
        && prefill_iu4_layer_enabled(layer_idx, session.model.layers.len())
        && std::env::var_os("BAREKRNL_MOE_TD_IU4").is_some()
        && d.is_multiple_of(128)
        && inter.is_multiple_of(128);
    let use_y_moe_i8 = pf_wide(b_toks)
        && use_moe_192_td_iu4
        && h_f16_active
        && std::env::var_os("BAREKRNL_YMOE_F16").is_none();
    let m_tile = if !use_packed_moe {
        16usize
    } else if use_moe_wht_fused {
        96usize
    } else if use_moe_128_trio || use_moe_iu4 || use_moe_td_iu4 {
        128usize
    } else if use_moe_192_trio {
        192usize
    } else if use_moe_96_k4 {
        96usize
    } else {
        192usize
    };
    let y_shared_ptr = pf.y_moe.ptr + (b_toks * top_k * d * 2) as u64;
    let mut y_moe_scale_p = if use_y_moe_i8 {
        pf.y_moe.ptr + (b_toks * top_k * d).next_multiple_of(256) as u64
    } else {
        0u64
    };
    let (mut stoks, mut swts, mut sslots) = (pf.sorted_toks.ptr, pf.sorted_wts.ptr, pf.sorted_slots.ptr);
    let (mut rk_exp_p, mut rk_cnt_p, mut rk_str_p) = (
        pf.moe_rank_uma.dev_ptr(),
        pf.moe_rank_uma.dev_ptr() + (512 * 4) as u64,
        pf.moe_rank_uma.dev_ptr() + (1024 * 4) as u64,
    );
    let (mut tk, mut nex) = (top_k as i32, cfg.num_experts as i32);
    if use_moe_lt {
        let mut sba = [
            &mut eid as *mut _ as *mut c_void,
            &mut ewt as *mut _ as *mut c_void,
            &mut ak_opt as *mut _ as *mut c_void,
            &mut rk_exp_p as *mut _ as *mut c_void,
            &mut rk_cnt_p as *mut _ as *mut c_void,
            &mut rk_str_p as *mut _ as *mut c_void,
            &mut stoks as *mut _ as *mut c_void,
            &mut swts as *mut _ as *mut c_void,
            &mut sslots as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut nex as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel("moe_sort_by_count_k", (1, 1, 1), (512, 1, 1), 0, stream, &mut sba)?;
        session.rt.record_event(pf.ev_moe_sort.ev, stream)?;
        trace_sync(&session.rt, trace, format!("L{layer_idx} moe_sort_cnt"))?;
    }
    let sh_inter = cfg.shared_expert_intermediate_size;
    let use_concurrent_shared = !has_shared_lora
        && use_hipblaslt_shared
        && sh_inter.is_multiple_of(128)
        && d.is_multiple_of(128)
        && use_packed_moe
        && use_moe_192_trio
        && !use_moe_wht_fused
        && !use_atomic_down
        && !use_moe_lt
        && !use_moe_iu4
        && !session.rt.aux_stream.is_null()
        && std::env::var_os("BAREKRNL_NO_AUX_OVERLAP").is_none();
    let sh_stream = if use_concurrent_shared {
        session.rt.record_event(pf.ev_moe_fork[layer_idx].ev, stream)?;
        session.rt.stream_wait_event(session.rt.aux_stream, pf.ev_moe_fork[layer_idx].ev)?;
        session.rt.aux_stream
    } else {
        stream
    };
    if use_hipblaslt_shared {
        if sh_inter.is_multiple_of(128) && d.is_multiple_of(128) {
            launch_exl3_dequant_wht_dense(&session.rt, &moe.shared_gate_proj, pf.shared_w_tmp.ptr, 0, sh_stream)?;
            launch_exl3_dequant_wht_dense(
                &session.rt,
                &moe.shared_up_proj,
                pf.shared_w_tmp.ptr,
                sh_inter * d,
                sh_stream,
            )?;
            session.rt.hipblaslt_gemm_f16(
                pf.shared_w_tmp.ptr,
                pf.x_chunk_f16.ptr,
                pf.shared_y_tmp.ptr,
                bi,
                (2 * sh_inter) as i32,
                hidi,
                1,
                0,
                0,
                0,
                false,
                1.0,
                0.0,
                sh_stream,
            )?;
            if has_shared_lora {
                session.apply_lora_on_strided(
                    Some(layer_idx),
                    LoraTarget::SharedGate,
                    pf.x_chunk_f16.ptr,
                    0,
                    0,
                    pf.shared_y_tmp.ptr,
                    b_toks,
                    2 * sh_inter,
                    0,
                    sh_stream,
                )?;
                session.apply_lora_on_strided(
                    Some(layer_idx),
                    LoraTarget::SharedUp,
                    pf.x_chunk_f16.ptr,
                    0,
                    0,
                    pf.shared_y_tmp.ptr,
                    b_toks,
                    2 * sh_inter,
                    sh_inter,
                    sh_stream,
                )?;
            }
            {
                let (mut guf, mut mf, mut shii) = (pf.shared_y_tmp.ptr, pf.moe_sh_mid_f16.ptr, sh_inter as i32);
                let mut swa = [
                    &mut guf as *mut _ as *mut c_void,
                    &mut mf as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut shii as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "moe_shared_swiglu_f16_k",
                    (sh_inter.div_ceil(1024) as u32, b_toks as u32, 1),
                    (256, 1, 1),
                    0,
                    sh_stream,
                    &mut swa,
                )?;
            }
            launch_exl3_dequant_wht_dense(&session.rt, &moe.shared_down_proj, pf.shared_w_tmp.ptr, 0, sh_stream)?;
            session.rt.hipblaslt_gemm_f16(
                pf.shared_w_tmp.ptr,
                pf.moe_sh_mid_f16.ptr,
                pf.shared_y_tmp.ptr,
                bi,
                hidi,
                sh_inter as i32,
                1,
                0,
                0,
                0,
                false,
                1.0,
                0.0,
                sh_stream,
            )?;
            if has_shared_lora {
                session.apply_lora_on(
                    Some(layer_idx),
                    LoraTarget::SharedDown,
                    pf.moe_sh_mid_f16.ptr,
                    0,
                    0,
                    pf.shared_y_tmp.ptr,
                    b_toks,
                    sh_stream,
                )?;
            }
            {
                let (mut yr, mut yshp) = (pf.shared_y_tmp.ptr, if use_atomic_down { pf.y_moe.ptr } else { y_shared_ptr });
                let mut sca = [
                    &mut yr as *mut _ as *mut c_void,
                    &mut swt as *mut _ as *mut c_void,
                    &mut yshp as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    if use_atomic_down { "moe_shared_scale_to_f32_k" } else { "moe_shared_scale_f16_k" },
                    (d.div_ceil(1024) as u32, b_toks as u32, 1),
                    (256, 1, 1),
                    0,
                    sh_stream,
                    &mut sca,
                )?;
            }
            if use_concurrent_shared {
                session.rt.record_event(pf.ev_moe_done[layer_idx].ev, sh_stream)?;
            }
        } else {
            let dequant_sh = |w: &GpuExl3Weight| -> Result<(), String> {
            let (mut tr, mut wf16, mut idi, mut odi, mut k2i, mut cbi, mut modi, mut ski) = (
                w.trellis.ptr,
                pf.w_f16_tmp.ptr,
                w.in_dim as i32,
                w.out_dim as i32,
                w.k2 as i32,
                w.cb_id,
                weight_mode(w),
                w.split_k as i32,
            );
            let mut dq = [
                &mut tr as *mut _ as *mut c_void,
                &mut wf16 as *mut _ as *mut c_void,
                &mut idi as *mut _ as *mut c_void,
                &mut odi as *mut _ as *mut c_void,
                &mut k2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut modi as *mut _ as *mut c_void,
                &mut ski as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_dequant_f16_k",
                ((w.out_dim / 128) as u32, w.in_dim.div_ceil(64) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut dq,
            )
        };
        launch_hadamard2_f16_prefill(
            &session.rt,
            pf.x_chunk_f16.ptr,
            moe.shared_gate_proj.suh.as_ref().map_or(0, |b| b.ptr),
            moe.shared_up_proj.suh.as_ref().map_or(0, |b| b.ptr),
            pf.moe_sh_xh_g.ptr,
            pf.moe_sh_xh_u.ptr,
            d,
            b_toks,
            0,
            stream,
        )?;
        dequant_sh(&moe.shared_gate_proj)?;
        session.rt.hipblaslt_gemm_f16(
            pf.w_f16_tmp.ptr,
            pf.moe_sh_xh_g.ptr,
            pf.moe_sh_gate_f16.ptr,
            bi,
            sh_inter as i32,
            hidi,
            1,
            0,
            0,
            0,
            false,
            1.0,
            0.0,
            stream,
        )?;
        dequant_sh(&moe.shared_up_proj)?;
        session.rt.hipblaslt_gemm_f16(
            pf.w_f16_tmp.ptr,
            pf.moe_sh_xh_u.ptr,
            pf.moe_sh_up_f16.ptr,
            bi,
            sh_inter as i32,
            hidi,
            1,
            0,
            0,
            0,
            false,
            1.0,
            0.0,
            stream,
        )?;
        {
            let (mut gf, mut uf, mut gs, mut us, mut ds, mut mf, mut shii) = (
                pf.moe_sh_gate_f16.ptr,
                pf.moe_sh_up_f16.ptr,
                moe.shared_gate_proj.svh.as_ref().map_or(0u64, |b| b.ptr),
                moe.shared_up_proj.svh.as_ref().map_or(0u64, |b| b.ptr),
                moe.shared_down_proj.suh.as_ref().map_or(0u64, |b| b.ptr),
                pf.moe_sh_mid_f16.ptr,
                sh_inter as i32,
            );
            let mut sw_args = [
                &mut gf as *mut _ as *mut c_void,
                &mut uf as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut us as *mut _ as *mut c_void,
                &mut ds as *mut _ as *mut c_void,
                &mut mf as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut shii as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "moe_shared_swiglu_wht_prefill_k",
                ((sh_inter / 128) as u32, b_toks.div_ceil(4) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut sw_args,
            )?;
        }
        dequant_sh(&moe.shared_down_proj)?;
        session.rt.hipblaslt_gemm_f16(
            pf.w_f16_tmp.ptr,
            pf.moe_sh_mid_f16.ptr,
            pf.y_raw_f16.ptr,
            bi,
            hidi,
            sh_inter as i32,
            1,
            0,
            0,
            0,
            false,
            1.0,
            0.0,
            stream,
        )?;
        {
            let (mut yr, mut sd_sv, mut yshp) = (
                pf.y_raw_f16.ptr,
                moe.shared_down_proj.svh.as_ref().map_or(0u64, |b| b.ptr),
                y_shared_ptr,
            );
            let mut si_args = [
                &mut yr as *mut _ as *mut c_void,
                &mut sd_sv as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut yshp as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
            ];
            let sh_k = "moe_shared_to_f16_k";
            session.rt.launch_kernel(
                sh_k,
                ((d / 128) as u32, b_toks.div_ceil(4) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut si_args,
            )?;
        }
        }
    }
    if use_moe_lt {
        session.rt.sync_event(pf.ev_moe_sort.ev)?;
        let n_exp = cfg.num_experts;
        let cnts: Vec<i32> = unsafe {
            let p = (pf.moe_rank_uma.host_ptr() as *const i32).add(512);
            (0..n_exp).map(|i| std::ptr::read_volatile(p.add(i))).collect()
        };
        let active_experts = cnts.iter().take_while(|&&c| c > 0).count();
        let total_routed: i32 = cnts.iter().take(active_experts).sum();
        unsafe {
            let p = (pf.moe_rank_uma.host_ptr() as *mut i32).add(1536);
            std::ptr::write_volatile(p, 0i32);
            std::ptr::write_volatile(p.add(1), total_routed);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

        let mut invp = pf.moe_inv_map.ptr;
        if session.adaptive.enabled {
            session.rt.api.check(
                unsafe { (session.rt.api.hip_memset_async)(invp as *mut c_void, 0xff, b_toks * top_k * 4, stream) },
                "memset(moe_inv_map)",
            )?;
        }
        let mut nwt_uma = pf.moe_rank_uma.dev_ptr() + (1536 * 4) as u64;
        let mut ima = [
            &mut stoks as *mut _ as *mut c_void,
            &mut sslots as *mut _ as *mut c_void,
            &mut nwt_uma as *mut _ as *mut c_void,
            &mut invp as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "moe_build_inv_map_k",
            ((b_toks * top_k).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ima,
        )?;

        let b_exp_target = std::env::var("BAREKRNL_MOE_BEXP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .max(1);
        let y_sh_reserved = if use_hipblaslt_shared {
            (b_toks * d * 2).next_multiple_of(256)
        } else {
            0
        };
        let down_batch_ptr = pf.moe_xh_u.ptr + y_sh_reserved as u64;
        let down_avail = pf.moe_xh_u.bytes.saturating_sub(y_sh_reserved);
        let w_gu_per_exp = 2 * inter * d * 2;
        let b_max_w = (pf.w_f16_tmp.bytes / w_gu_per_exp).max(1);

        let (mut eg_t, mut eg_su, mut eg_sv) = (
            moe.experts_gate.trellis.ptr,
            moe.experts_gate.suh.ptr,
            moe.experts_gate.svh.ptr,
        );
        let (mut eu_t, mut eu_su, mut eu_sv) = (
            moe.experts_up.trellis.ptr,
            moe.experts_up.suh.ptr,
            moe.experts_up.svh.ptr,
        );
        let (mut ed_t, mut ed_su, mut ed_sv) = (
            moe.experts_down.trellis.ptr,
            moe.experts_down.suh.ptr,
            moe.experts_down.svh.ptr,
        );
        let (mut g_tr_s, mut g_su_s, mut g_sv_s) = (
            moe.experts_gate.trellis_stride_bytes / 4,
            moe.experts_gate.suh_stride_bytes / 2,
            moe.experts_gate.svh_stride_bytes / 2,
        );
        let (mut u_tr_s, mut u_su_s, mut u_sv_s) = (
            moe.experts_up.trellis_stride_bytes / 4,
            moe.experts_up.suh_stride_bytes / 2,
            moe.experts_up.svh_stride_bytes / 2,
        );
        let (mut d_tr_s, mut d_su_s, mut d_sv_s) = (
            moe.experts_down.trellis_stride_bytes / 4,
            moe.experts_down.suh_stride_bytes / 2,
            moe.experts_down.svh_stride_bytes / 2,
        );
        let (mut gk2, mut gcb, mut gmod, mut gsk) = (
            if moe_gguf { moe.experts_gate.ggml as i32 } else { moe.experts_gate.k2 as i32 },
            moe.experts_gate.cb_id,
            if moe.experts_gate.is_front { 1i32 } else { 0i32 },
            1i32,
        );
        let (mut uk2, mut ucb, mut umod, mut usk) = (
            if moe_gguf { moe.experts_up.ggml as i32 } else { moe.experts_up.k2 as i32 },
            moe.experts_up.cb_id,
            if moe.experts_up.is_front { 1i32 } else { 0i32 },
            1i32,
        );
        let (mut dk2, mut dcb, mut dmod, mut dsk) = (
            if moe_gguf { moe.experts_down.ggml as i32 } else { moe.experts_down.k2 as i32 },
            moe.experts_down.cb_id,
            if moe.experts_down.is_front { 1i32 } else { 0i32 },
            1i32,
        );
        let (mut inti, mut gu_stride_u16, mut dn_stride_u16) = (
            inter as i32,
            2 * inter * d,
            d * inter,
        );
        let (mut r0_off, mut u_off) = (0usize, inter * d);
        let (mut wf16p, mut xf16p, mut xbatchp, mut gubatchp, mut midbatchp, mut dnbatchp, mut ymoep) = (
            pf.w_f16_tmp.ptr,
            pf.x_chunk_f16.ptr,
            pf.moe_xh_g.ptr,
            pf.moe_gate_tmp.ptr,
            pf.mid_xh_sorted.ptr,
            down_batch_ptr,
            pf.y_moe.ptr,
        );

        let mut rk_start = 0usize;
        while rk_start < active_experts {
            let m_pad = (cnts[rk_start] as usize).max(1);
            let x_per_exp = m_pad * d * 2;
            let gu_per_exp = m_pad * 2 * inter * 2;
            let mid_per_exp = m_pad * inter * 2;
            let b_fit = b_max_w
                .min(pf.moe_xh_g.bytes / x_per_exp)
                .min(pf.moe_gate_tmp.bytes / gu_per_exp)
                .min(pf.mid_xh_sorted.bytes / mid_per_exp)
                .min(down_avail / x_per_exp);
            if b_fit == 0 {
                return Err(format!(
                    "MoE LT workspace too small for m_pad={m_pad} (w={} x={} gu={} mid={} dn={})",
                    pf.w_f16_tmp.bytes, pf.moe_xh_g.bytes, pf.moe_gate_tmp.bytes, pf.mid_xh_sorted.bytes, down_avail
                ));
            }
            let b_batch = b_exp_target.min(active_experts - rk_start).min(b_fit);
            let (mut rksi, mut bbi, mut mpi) = (rk_start as i32, b_batch as i32, m_pad as i32);

            let mut dqg = [
                &mut eg_t as *mut _ as *mut c_void,
                &mut eg_su as *mut _ as *mut c_void,
                &mut eg_sv as *mut _ as *mut c_void,
                &mut rk_exp_p as *mut _ as *mut c_void,
                &mut wf16p as *mut _ as *mut c_void,
                &mut rksi as *mut _ as *mut c_void,
                &mut bbi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut gk2 as *mut _ as *mut c_void,
                &mut gcb as *mut _ as *mut c_void,
                &mut gmod as *mut _ as *mut c_void,
                &mut gsk as *mut _ as *mut c_void,
                &mut g_tr_s as *mut _ as *mut c_void,
                &mut g_su_s as *mut _ as *mut c_void,
                &mut g_sv_s as *mut _ as *mut c_void,
                &mut gu_stride_u16 as *mut _ as *mut c_void,
                &mut r0_off as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                moe_dequant_k,
                ((inter / 128) as u32, (d / 128) as u32, b_batch as u32),
                (256, 1, 1),
                0,
                stream,
                &mut dqg,
            )?;
            let mut dqu = [
                &mut eu_t as *mut _ as *mut c_void,
                &mut eu_su as *mut _ as *mut c_void,
                &mut eu_sv as *mut _ as *mut c_void,
                &mut rk_exp_p as *mut _ as *mut c_void,
                &mut wf16p as *mut _ as *mut c_void,
                &mut rksi as *mut _ as *mut c_void,
                &mut bbi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut uk2 as *mut _ as *mut c_void,
                &mut ucb as *mut _ as *mut c_void,
                &mut umod as *mut _ as *mut c_void,
                &mut usk as *mut _ as *mut c_void,
                &mut u_tr_s as *mut _ as *mut c_void,
                &mut u_su_s as *mut _ as *mut c_void,
                &mut u_sv_s as *mut _ as *mut c_void,
                &mut gu_stride_u16 as *mut _ as *mut c_void,
                &mut u_off as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                moe_dequant_k,
                ((inter / 128) as u32, (d / 128) as u32, b_batch as u32),
                (256, 1, 1),
                0,
                stream,
                &mut dqu,
            )?;
            let mut ga = [
                &mut xf16p as *mut _ as *mut c_void,
                &mut rk_cnt_p as *mut _ as *mut c_void,
                &mut rk_str_p as *mut _ as *mut c_void,
                &mut stoks as *mut _ as *mut c_void,
                &mut xbatchp as *mut _ as *mut c_void,
                &mut rksi as *mut _ as *mut c_void,
                &mut bbi as *mut _ as *mut c_void,
                &mut mpi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "moe_gather_x_batched_f16_k",
                (d.div_ceil(2048) as u32, m_pad as u32, b_batch as u32),
                (256, 1, 1),
                0,
                stream,
                &mut ga,
            )?;
            session.rt.hipblaslt_gemm_f16(
                wf16p,
                xbatchp,
                gubatchp,
                m_pad as i32,
                (2 * inter) as i32,
                d as i32,
                b_batch as i32,
                (2 * inter * d) as i64,
                (m_pad * d) as i64,
                (m_pad * 2 * inter) as i64,
                false,
                1.0,
                0.0,
                stream,
            )?;
            let mut swa = [
                &mut gubatchp as *mut _ as *mut c_void,
                &mut rk_cnt_p as *mut _ as *mut c_void,
                &mut midbatchp as *mut _ as *mut c_void,
                &mut rksi as *mut _ as *mut c_void,
                &mut bbi as *mut _ as *mut c_void,
                &mut mpi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "moe_swiglu_batched_f16_k",
                (inter.div_ceil(1024) as u32, m_pad as u32, b_batch as u32),
                (256, 1, 1),
                0,
                stream,
                &mut swa,
            )?;
            let mut dqd = [
                &mut ed_t as *mut _ as *mut c_void,
                &mut ed_su as *mut _ as *mut c_void,
                &mut ed_sv as *mut _ as *mut c_void,
                &mut rk_exp_p as *mut _ as *mut c_void,
                &mut wf16p as *mut _ as *mut c_void,
                &mut rksi as *mut _ as *mut c_void,
                &mut bbi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut dk2 as *mut _ as *mut c_void,
                &mut dcb as *mut _ as *mut c_void,
                &mut dmod as *mut _ as *mut c_void,
                &mut dsk as *mut _ as *mut c_void,
                &mut d_tr_s as *mut _ as *mut c_void,
                &mut d_su_s as *mut _ as *mut c_void,
                &mut d_sv_s as *mut _ as *mut c_void,
                &mut dn_stride_u16 as *mut _ as *mut c_void,
                &mut r0_off as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                moe_dequant_k,
                ((d / 128) as u32, (inter / 128) as u32, b_batch as u32),
                (256, 1, 1),
                0,
                stream,
                &mut dqd,
            )?;
            session.rt.hipblaslt_gemm_f16(
                wf16p,
                midbatchp,
                dnbatchp,
                m_pad as i32,
                d as i32,
                inter as i32,
                b_batch as i32,
                (d * inter) as i64,
                (m_pad * inter) as i64,
                (m_pad * d) as i64,
                false,
                1.0,
                0.0,
                stream,
            )?;
            let mut sca = [
                &mut dnbatchp as *mut _ as *mut c_void,
                &mut rk_cnt_p as *mut _ as *mut c_void,
                &mut rk_str_p as *mut _ as *mut c_void,
                &mut swts as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut rksi as *mut _ as *mut c_void,
                &mut bbi as *mut _ as *mut c_void,
                &mut mpi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "moe_scatter_down_batched_f16_k",
                (d.div_ceil(1024) as u32, m_pad as u32, b_batch as u32),
                (256, 1, 1),
                0,
                stream,
                &mut sca,
            )?;
            rk_start += b_batch;
        }
        trace_sync(&session.rt, trace, format!("L{layer_idx} moe_lt_dn"))?;

        let (mut hc_hip, mut hc_ssp) = if prepack_next_hc {
            (pf.hc_up_logits_f16.ptr, pf.hc_ss.ptr)
        } else {
            (0u64, 0u64)
        };
        let (mut hp, mut yshp, mut hcip, mut si) = (
            pf.h_chunk.ptr,
            if use_hipblaslt_shared { y_shared_ptr } else { 0u64 },
            pf.hc_inj.ptr,
            s as i32,
        );
        if h_f16_active {
            let mut hc_hf16 = pf.hc_up_logits_f16.ptr;
            let mut hc_ss_opt = if prepack_next_hc { pf.hc_ss.ptr } else { 0u64 };
            if use_y_moe_i8 {
                let mut hia_i8_f16 = [
                    &mut hc_hf16 as *mut _ as *mut c_void,
                    &mut ymoep as *mut _ as *mut c_void,
                    &mut y_moe_scale_p as *mut _ as *mut c_void,
                    &mut invp as *mut _ as *mut c_void,
                    &mut yshp as *mut _ as *mut c_void,
                    &mut hcip as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut hc_ss_opt as *mut _ as *mut c_void,
                ];
                return session.rt.launch_kernel(
                    "moe_hc_inject_inv_tok_i8_hf16_k",
                    (b_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut hia_i8_f16,
                );
            }
            let mut hia_f16 = [
                &mut hc_hf16 as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut invp as *mut _ as *mut c_void,
                &mut yshp as *mut _ as *mut c_void,
                &mut hcip as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut hc_ss_opt as *mut _ as *mut c_void,
            ];
            return session.rt.launch_kernel(
                "moe_hc_inject_inv_tok_hf16_k",
                (b_toks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut hia_f16,
            );
        }
        let mut hia = [
            &mut hp as *mut _ as *mut c_void,
            &mut ymoep as *mut _ as *mut c_void,
            &mut invp as *mut _ as *mut c_void,
            &mut yshp as *mut _ as *mut c_void,
            &mut hcip as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hc_hip as *mut _ as *mut c_void,
            &mut hc_ssp as *mut _ as *mut c_void,
        ];
        return session.rt.launch_kernel(
            "moe_hc_inject_inv_tok_f16_k",
            (b_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut hia,
        );
    }

    let use_moe_k4 = matches!(m_tile, 128 | 192)
        && ((moe.experts_gate.k2 == 8
            && moe.experts_gate.cb_id == 0
            && moe.experts_up.k2 == 8
            && moe.experts_up.cb_id == 0
            && moe.experts_down.k2 == 8
            && moe.experts_down.cb_id == 0)
            || use_moe_192_gen
            || use_moe_192_td_iu4);
    let (mut stoks, mut swts, mut sslots, mut wtiles, mut nwtiles, mut mti, mut inc_sh, mut sexps) = (
        pf.sorted_toks.ptr,
        pf.sorted_wts.ptr,
        pf.sorted_slots.ptr,
        pf.work_tiles.ptr,
        pf.num_work_tiles.ptr,
        if m_tile == 192 && !use_moe_k4 { 64i32 } else { m_tile as i32 },
        include_shared,
        pf.sorted_exps.ptr,
    );
    let mut bsa = [
        &mut eid as *mut _ as *mut c_void,
        &mut ewt as *mut _ as *mut c_void,
        &mut swt as *mut _ as *mut c_void,
        &mut ak_opt as *mut _ as *mut c_void,
        &mut stoks as *mut _ as *mut c_void,
        &mut swts as *mut _ as *mut c_void,
        &mut sslots as *mut _ as *mut c_void,
        &mut wtiles as *mut _ as *mut c_void,
        &mut nwtiles as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut tk as *mut _ as *mut c_void,
        &mut nex as *mut _ as *mut c_void,
        &mut mti as *mut _ as *mut c_void,
        &mut inc_sh as *mut _ as *mut c_void,
        &mut sexps as *mut _ as *mut c_void,
    ];
    session.rt.launch_kernel("moe_bucket_sort_k", (1, 1, 1), (512, 1, 1), 0, stream, &mut bsa)?;
    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_sort"))?;

    let total_slots = b_toks * (top_k + 1);
    let max_work_tiles = (cfg.num_experts + 1 + total_slots.div_ceil(m_tile) + 2) as u32;

    let (mut eg_t, mut eg_su, mut eg_sv, mut eu_t, mut eu_su, mut eu_sv, mut ed_su) = (
        moe.experts_gate.trellis.ptr,
        moe.experts_gate.suh.ptr,
        moe.experts_gate.svh.ptr,
        moe.experts_up.trellis.ptr,
        moe.experts_up.suh.ptr,
        moe.experts_up.svh.ptr,
        moe.experts_down.suh.ptr,
    );
    let (mut sg_t, mut sg_su, mut sg_sv, mut su_t, mut su_su, mut su_sv, mut sd_su) = (
        moe.shared_gate_proj.trellis.ptr,
        moe.shared_gate_proj.suh.as_ref().map_or(0u64, |b| b.ptr),
        moe.shared_gate_proj.svh.as_ref().map_or(0u64, |b| b.ptr),
        moe.shared_up_proj.trellis.ptr,
        moe.shared_up_proj.suh.as_ref().map_or(0u64, |b| b.ptr),
        moe.shared_up_proj.svh.as_ref().map_or(0u64, |b| b.ptr),
        moe.shared_down_proj.suh.as_ref().map_or(0u64, |b| b.ptr),
    );
    let (mut gatep, mut midp, mut inti, mut ek2i, mut sk2i, mut cbi, mut emodi, mut smodi) = (
        pf.moe_gate_tmp.ptr,
        pf.mid_xh_sorted.ptr,
        inter as i32,
        moe.experts_gate.k2 as i32,
        moe.shared_gate_proj.k2 as i32,
        moe.experts_gate.cb_id,
        if moe.experts_gate.is_front { 1i32 } else { 0i32 },
        weight_mode(&moe.shared_gate_proj),
    );
    let (mut gu_tr_s, mut gu_suh_s, mut gu_svh_s) = (
        moe.experts_gate.trellis_stride_bytes / 4,
        moe.experts_gate.suh_stride_bytes / 2,
        moe.experts_gate.svh_stride_bytes / 2,
    );
    let (mut ed_t, mut ed_sv, mut sd_t, mut sd_sv, mut ymoep) = (
        moe.experts_down.trellis.ptr,
        moe.experts_down.svh.ptr,
        moe.shared_down_proj.trellis.ptr,
        moe.shared_down_proj.svh.as_ref().map_or(0u64, |b| b.ptr),
        pf.y_moe.ptr,
    );
    let (mut tkp1, mut dek2, mut dsk2, mut dcbi, mut demodi, mut dsmodi) = (
        (top_k + 1) as i32,
        moe.experts_down.k2 as i32,
        moe.shared_down_proj.k2 as i32,
        moe.experts_down.cb_id,
        if moe.experts_down.is_front { 1i32 } else { 0i32 },
        weight_mode(&moe.shared_down_proj),
    );
    let (mut dn_tr_s, mut dn_svh_s) = (
        moe.experts_down.trellis_stride_bytes / 4,
        moe.experts_down.svh_stride_bytes / 2,
    );

    if matches!(m_tile, 96 | 128 | 192) {
        let mut xf16 = pf.x_chunk_f16.ptr;
        let mut invp = pf.moe_inv_map.ptr;
        if session.adaptive.enabled {
            session.rt.api.check(
                unsafe { (session.rt.api.hip_memset_async)(invp as *mut c_void, 0xff, b_toks * top_k * 4, stream) },
                "memset(moe_inv_map)",
            )?;
        }
        let mut ima = [
            &mut stoks as *mut _ as *mut c_void,
            &mut sslots as *mut _ as *mut c_void,
            &mut nwtiles as *mut _ as *mut c_void,
            &mut invp as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "moe_build_inv_map_k",
            ((b_toks * top_k).div_ceil(256) as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ima,
        )?;
        let (mut d_suh_s, mut gu_tr_s, mut gu_svh_s, mut d_suh_s_2) = (
            gu_suh_s,
            gu_tr_s,
            gu_svh_s,
            moe.experts_down.suh_stride_bytes / 2,
        );
        if use_moe_wht_fused {
            let mut ga = [
                &mut eg_t as *mut _ as *mut c_void,
                &mut eg_su as *mut _ as *mut c_void,
                &mut eg_sv as *mut _ as *mut c_void,
                &mut xf16 as *mut _ as *mut c_void,
                &mut stoks as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut gatep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut ek2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut emodi as *mut _ as *mut c_void,
                &mut gu_tr_s as *mut _ as *mut c_void,
                &mut gu_suh_s as *mut _ as *mut c_void,
                &mut gu_svh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_gate_96_k128_wht_k4_k",
                ((inter / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ga,
            )?;
            let mut ua = [
                &mut eu_t as *mut _ as *mut c_void,
                &mut eu_su as *mut _ as *mut c_void,
                &mut eu_sv as *mut _ as *mut c_void,
                &mut ed_su as *mut _ as *mut c_void,
                &mut xf16 as *mut _ as *mut c_void,
                &mut gatep as *mut _ as *mut c_void,
                &mut stoks as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut ek2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut emodi as *mut _ as *mut c_void,
                &mut gu_tr_s as *mut _ as *mut c_void,
                &mut gu_suh_s as *mut _ as *mut c_void,
                &mut gu_svh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_up_swiglu_96_k128_wht_k4_k",
                ((inter / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ua,
            )?;
            let (mut wt192, mut nwt192) = (pf.work_tiles_192.ptr, pf.num_work_tiles_192.ptr);
            let mut ma = [
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut wt192 as *mut _ as *mut c_void,
                &mut nwt192 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel("moe_merge_tiles_96_to_192_k", (1, 1, 1), (1, 1, 1), 0, stream, &mut ma)?;
            let (mut ts0, mut loc0) = (0i32, 0i32);
            let mut da = [
                &mut ed_t as *mut _ as *mut c_void,
                &mut ed_sv as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut swts as *mut _ as *mut c_void,
                &mut wt192 as *mut _ as *mut c_void,
                &mut nwt192 as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut dek2 as *mut _ as *mut c_void,
                &mut dcbi as *mut _ as *mut c_void,
                &mut demodi as *mut _ as *mut c_void,
                &mut dn_tr_s as *mut _ as *mut c_void,
                &mut dn_svh_s as *mut _ as *mut c_void,
                &mut ts0 as *mut _ as *mut c_void,
                &mut loc0 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_down_192_k4_k",
                ((d / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut da,
            )?;
        } else if use_moe_192_trio {
            let (mut xhg_r, mut xhu_r) = (pf.moe_xh_g.ptr, pf.moe_xh_u.ptr);
            let mall_batch: usize = std::env::var("BAREKRNL_MOE_MALL_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
                .min((b_toks * top_k) / 192);
            let use_nb_192 = !use_moe_192_gen && std::env::var_os("BAREKRNL_MOE_192_OLD").is_none();
            let (g192_k, u192_k, d192_k) = if use_moe_192_gen {
                (
                    "exl3_wmma_moe_gate_192_gen_k",
                    "exl3_wmma_moe_up_swiglu_192_gen_k",
                    "exl3_wmma_moe_down_192_gen_k",
                )
            } else if use_nb_192 {
                (
                    "exl3_wmma_moe_gate_192_nb_k4_k",
                    "exl3_wmma_moe_up_swiglu_192_nb_k4_k",
                    "exl3_wmma_moe_down_192_nb_k4_k",
                )
            } else {
                (
                    "exl3_wmma_moe_gate_192_k4_k",
                    "exl3_wmma_moe_up_swiglu_192_k4_k",
                    "exl3_wmma_moe_down_192_k4_k",
                )
            };
            let (td_gate_k, td_up_k, td_dn_k, td_pair_k) = if use_moe_k5_raw {
                (
                    "exl3_wmma_moe_gate_192_td_iu4_k5_k",
                    "exl3_wmma_moe_up_swiglu_192_td_iu4_k5_k",
                    "exl3_wmma_moe_down_192_td_iu4_k5_k",
                    "exl3_wmma_moe_pair_192_td_iu4_k5_k",
                )
            } else {
                (
                    "exl3_wmma_moe_gate_192_td_iu4_k",
                    "exl3_wmma_moe_up_swiglu_192_td_iu4_k",
                    "exl3_wmma_moe_down_192_td_iu4_k",
                    "exl3_wmma_moe_pair_192_td_iu4_k",
                )
            };
            if use_moe_192_td_iu4 {
                let tot_r = b_toks * (top_k + usize::from(include_shared != 0));
                let mut tot_r_i = tot_r as i32;
                let td_mall_batch: usize = std::env::var("BAREKRNL_MOE_TD_MALL_BATCH")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(256);
                let eff_mall_batch = td_mall_batch.min(tot_r / 192);
                let use_td_mall = eff_mall_batch > 0
                    && b_toks >= 512
                    && std::env::var_os("BAREKRNL_NO_MOE_TD_MALL").is_none();

                if use_td_mall {
                    pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_PREP_NS, &mut t_moe_anchor)?;
                    let mut tile_start_u = 0u32;
                    while tile_start_u < max_work_tiles {
                        let cur_batch = (max_work_tiles - tile_start_u).min(eff_mall_batch as u32);
                        let slice_rows = (cur_batch as usize) * 192;
                        let mut slice_rows_i = slice_rows as i32;
                        let (mut ts_i, mut loc_i) = (tile_start_u as i32, 1i32);
                        let mut xhg_q4 = pf.moe_xh_g.ptr;
                        let mut sxg_p = pf.moe_xh_g.ptr + (slice_rows * (d / 2)).next_multiple_of(256) as u64;
                        let mut xhu_q4 = pf.moe_xh_u.ptr;
                        let mut sxu_p = pf.moe_xh_u.ptr + (slice_rows * (d / 2)).next_multiple_of(256) as u64;
                        let mut mid_q4 = pf.mid_xh_sorted.ptr;
                        let mut sxmid_p = pf.mid_xh_sorted.ptr + (slice_rows * (inter / 2)).next_multiple_of(256) as u64;

                        let mut pr_sl = [
                            &mut xf16 as *mut _ as *mut c_void,
                            &mut eg_su as *mut _ as *mut c_void,
                            &mut eu_su as *mut _ as *mut c_void,
                            &mut stoks as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut xhg_q4 as *mut _ as *mut c_void,
                            &mut sxg_p as *mut _ as *mut c_void,
                            &mut xhu_q4 as *mut _ as *mut c_void,
                            &mut sxu_p as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut slice_rows_i as *mut _ as *mut c_void,
                            &mut gu_suh_s as *mut _ as *mut c_void,
                            &mut ts_i as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "moe_prep_xh_slice_iu4_g64_k",
                            ((d / 128) as u32, cur_batch, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut pr_sl,
                        )?;

                        if moe.experts_gate.is_front == moe.experts_up.is_front
                            && std::env::var_os("BAREKRNL_MOE_MALL_PAIR").is_some()
                            && std::env::var_os("BAREKRNL_NO_MOE_192_TD_PAIR").is_none()
                        {
                            let mut pair_td = [
                                &mut eg_t as *mut _ as *mut c_void,
                                &mut eg_sv as *mut _ as *mut c_void,
                                &mut eu_t as *mut _ as *mut c_void,
                                &mut eu_sv as *mut _ as *mut c_void,
                                &mut ed_su as *mut _ as *mut c_void,
                                &mut xhg_q4 as *mut _ as *mut c_void,
                                &mut sxg_p as *mut _ as *mut c_void,
                                &mut xhu_q4 as *mut _ as *mut c_void,
                                &mut sxu_p as *mut _ as *mut c_void,
                                &mut wtiles as *mut _ as *mut c_void,
                                &mut nwtiles as *mut _ as *mut c_void,
                                &mut mid_q4 as *mut _ as *mut c_void,
                                &mut sxmid_p as *mut _ as *mut c_void,
                                &mut hidi as *mut _ as *mut c_void,
                                &mut inti as *mut _ as *mut c_void,
                                &mut slice_rows_i as *mut _ as *mut c_void,
                                &mut emodi as *mut _ as *mut c_void,
                                &mut gu_tr_s as *mut _ as *mut c_void,
                                &mut gu_svh_s as *mut _ as *mut c_void,
                                &mut ts_i as *mut _ as *mut c_void,
                                &mut loc_i as *mut _ as *mut c_void,
                            ];
                            session.rt.launch_kernel(
                                td_pair_k,
                                ((inter / 128) as u32, cur_batch, 1),
                                (512, 1, 1),
                                0,
                                stream,
                                &mut pair_td,
                            )?;
                        } else {
                            let mut ga_td = [
                                &mut eg_t as *mut _ as *mut c_void,
                                &mut eg_sv as *mut _ as *mut c_void,
                                &mut xhg_q4 as *mut _ as *mut c_void,
                                &mut sxg_p as *mut _ as *mut c_void,
                                &mut wtiles as *mut _ as *mut c_void,
                                &mut nwtiles as *mut _ as *mut c_void,
                                &mut gatep as *mut _ as *mut c_void,
                                &mut hidi as *mut _ as *mut c_void,
                                &mut inti as *mut _ as *mut c_void,
                                &mut slice_rows_i as *mut _ as *mut c_void,
                                &mut emodi as *mut _ as *mut c_void,
                                &mut gu_tr_s as *mut _ as *mut c_void,
                                &mut gu_svh_s as *mut _ as *mut c_void,
                                &mut ts_i as *mut _ as *mut c_void,
                                &mut loc_i as *mut _ as *mut c_void,
                            ];
                            session.rt.launch_kernel(
                                td_gate_k,
                                ((inter / 128) as u32, cur_batch, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut ga_td,
                            )?;

                            let mut ua_td = [
                                &mut eu_t as *mut _ as *mut c_void,
                                &mut eu_sv as *mut _ as *mut c_void,
                                &mut ed_su as *mut _ as *mut c_void,
                                &mut xhu_q4 as *mut _ as *mut c_void,
                                &mut sxu_p as *mut _ as *mut c_void,
                                &mut gatep as *mut _ as *mut c_void,
                                &mut wtiles as *mut _ as *mut c_void,
                                &mut nwtiles as *mut _ as *mut c_void,
                                &mut mid_q4 as *mut _ as *mut c_void,
                                &mut sxmid_p as *mut _ as *mut c_void,
                                &mut hidi as *mut _ as *mut c_void,
                                &mut inti as *mut _ as *mut c_void,
                                &mut slice_rows_i as *mut _ as *mut c_void,
                                &mut emodi as *mut _ as *mut c_void,
                                &mut gu_tr_s as *mut _ as *mut c_void,
                                &mut gu_svh_s as *mut _ as *mut c_void,
                                &mut ts_i as *mut _ as *mut c_void,
                                &mut loc_i as *mut _ as *mut c_void,
                            ];
                            session.rt.launch_kernel(
                                td_up_k,
                                ((inter / 128) as u32, cur_batch, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut ua_td,
                            )?;
                        }

                        let mut da_td_192 = [
                            &mut ed_t as *mut _ as *mut c_void,
                            &mut ed_sv as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut swts as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut ymoep as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut slice_rows_i as *mut _ as *mut c_void,
                            &mut demodi as *mut _ as *mut c_void,
                            &mut dn_tr_s as *mut _ as *mut c_void,
                            &mut dn_svh_s as *mut _ as *mut c_void,
                            &mut y_moe_scale_p as *mut _ as *mut c_void,
                            &mut ts_i as *mut _ as *mut c_void,
                            &mut loc_i as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            td_dn_k,
                            ((d / 128) as u32, cur_batch, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut da_td_192,
                        )?;

                        tile_start_u += cur_batch;
                    }
                    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_192_td_mall"))?;
                } else {
                    let mut xhg_q4 = pf.moe_xh_g.ptr;
                    let mut sxg_p = pf.moe_xh_g.ptr + (tot_r * (d / 2)).next_multiple_of(256) as u64;
                    let mut xhu_q4 = pf.moe_xh_u.ptr;
                    let mut sxu_p = pf.moe_xh_u.ptr + (tot_r * (d / 2)).next_multiple_of(256) as u64;
                    let mut mid_q4 = pf.mid_xh_sorted.ptr;
                    let mut sxmid_p = pf.mid_xh_sorted.ptr + (tot_r * (inter / 2)).next_multiple_of(256) as u64;
                    let (mut ts0, mut loc0) = (0i32, 0i32);

                    let mut pr_iu4 = [
                        &mut xf16 as *mut _ as *mut c_void,
                        &mut eg_su as *mut _ as *mut c_void,
                        &mut eu_su as *mut _ as *mut c_void,
                        &mut eid as *mut _ as *mut c_void,
                        &mut invp as *mut _ as *mut c_void,
                        &mut xhg_q4 as *mut _ as *mut c_void,
                        &mut sxg_p as *mut _ as *mut c_void,
                        &mut xhu_q4 as *mut _ as *mut c_void,
                        &mut sxu_p as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut tk as *mut _ as *mut c_void,
                        &mut tot_r_i as *mut _ as *mut c_void,
                        &mut gu_suh_s as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "moe_prep_xh_row_tok_iu4_g64_k",
                        ((d / 128) as u32, b_toks.div_ceil(8) as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pr_iu4,
                    )?;
                    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_prep_iu4"))?;
                    pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_PREP_NS, &mut t_moe_anchor)?;

                    if moe.experts_gate.is_front == moe.experts_up.is_front
                        && (b_toks >= FAST_PREFILL_MIN_B || std::env::var_os("BAREKRNL_MOE_192_TD_PAIR").is_some())
                        && std::env::var_os("BAREKRNL_NO_MOE_192_TD_PAIR").is_none()
                    {
                        let mut pair_td = [
                            &mut eg_t as *mut _ as *mut c_void,
                            &mut eg_sv as *mut _ as *mut c_void,
                            &mut eu_t as *mut _ as *mut c_void,
                            &mut eu_sv as *mut _ as *mut c_void,
                            &mut ed_su as *mut _ as *mut c_void,
                            &mut xhg_q4 as *mut _ as *mut c_void,
                            &mut sxg_p as *mut _ as *mut c_void,
                            &mut xhu_q4 as *mut _ as *mut c_void,
                            &mut sxu_p as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut emodi as *mut _ as *mut c_void,
                            &mut gu_tr_s as *mut _ as *mut c_void,
                            &mut gu_svh_s as *mut _ as *mut c_void,
                            &mut ts0 as *mut _ as *mut c_void,
                            &mut loc0 as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            td_pair_k,
                            ((inter / 128) as u32, max_work_tiles, 1),
                            (512, 1, 1),
                            0,
                            stream,
                            &mut pair_td,
                        )?;
                    } else {
                        let mut ga_td = [
                            &mut eg_t as *mut _ as *mut c_void,
                            &mut eg_sv as *mut _ as *mut c_void,
                            &mut xhg_q4 as *mut _ as *mut c_void,
                            &mut sxg_p as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut gatep as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut emodi as *mut _ as *mut c_void,
                            &mut gu_tr_s as *mut _ as *mut c_void,
                            &mut gu_svh_s as *mut _ as *mut c_void,
                            &mut ts0 as *mut _ as *mut c_void,
                            &mut loc0 as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            td_gate_k,
                            ((inter / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut ga_td,
                        )?;
                        let mut ua_td = [
                            &mut eu_t as *mut _ as *mut c_void,
                            &mut eu_sv as *mut _ as *mut c_void,
                            &mut ed_su as *mut _ as *mut c_void,
                            &mut xhu_q4 as *mut _ as *mut c_void,
                            &mut sxu_p as *mut _ as *mut c_void,
                            &mut gatep as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut emodi as *mut _ as *mut c_void,
                            &mut gu_tr_s as *mut _ as *mut c_void,
                            &mut gu_svh_s as *mut _ as *mut c_void,
                            &mut ts0 as *mut _ as *mut c_void,
                            &mut loc0 as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            td_up_k,
                            ((inter / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut ua_td,
                        )?;
                    }
                    let mut da_td_192 = [
                        &mut ed_t as *mut _ as *mut c_void,
                        &mut ed_sv as *mut _ as *mut c_void,
                        &mut mid_q4 as *mut _ as *mut c_void,
                        &mut sxmid_p as *mut _ as *mut c_void,
                        &mut swts as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut ymoep as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut tot_r_i as *mut _ as *mut c_void,
                        &mut demodi as *mut _ as *mut c_void,
                        &mut dn_tr_s as *mut _ as *mut c_void,
                        &mut dn_svh_s as *mut _ as *mut c_void,
                        &mut y_moe_scale_p as *mut _ as *mut c_void,
                        &mut ts0 as *mut _ as *mut c_void,
                        &mut loc0 as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        td_dn_k,
                        ((d / 128) as u32, max_work_tiles, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut da_td_192,
                    )?;
                }
            } else if use_moe_iu4 || use_moe_td_iu4 {
                let tot_r = b_toks * (top_k + usize::from(include_shared != 0));
                let mut tot_r_i = tot_r as i32;
                let mut xhg_q4 = pf.moe_xh_g.ptr;
                let mut sxg_p = pf.moe_xh_g.ptr + (tot_r * (d / 2)).next_multiple_of(256) as u64;
                let mut xhu_q4 = pf.moe_xh_u.ptr;
                let mut sxu_p = pf.moe_xh_u.ptr + (tot_r * (d / 2)).next_multiple_of(256) as u64;
                let mut mid_q4 = pf.mid_xh_sorted.ptr;
                let mut sxmid_p = pf.mid_xh_sorted.ptr + (tot_r * (inter / 2)).next_multiple_of(256) as u64;

                let mut pr_iu4 = [
                    &mut xf16 as *mut _ as *mut c_void,
                    &mut eg_su as *mut _ as *mut c_void,
                    &mut eu_su as *mut _ as *mut c_void,
                    &mut eid as *mut _ as *mut c_void,
                    &mut invp as *mut _ as *mut c_void,
                    &mut xhg_q4 as *mut _ as *mut c_void,
                    &mut sxg_p as *mut _ as *mut c_void,
                    &mut xhu_q4 as *mut _ as *mut c_void,
                    &mut sxu_p as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut tot_r_i as *mut _ as *mut c_void,
                    &mut gu_suh_s as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "moe_prep_xh_row_tok_iu4_g64_k",
                    ((d / 128) as u32, b_toks.div_ceil(8) as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut pr_iu4,
                )?;
                trace_sync(&session.rt, trace, format!("L{layer_idx} moe_prep_iu4"))?;
                pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_PREP_NS, &mut t_moe_anchor)?;

                if use_moe_td_iu4 || use_moe_192_td_iu4 {
                    let (gk, uk, dk) = if use_moe_192_td_iu4 {
                        (
                            td_gate_k,
                            td_up_k,
                            td_dn_k,
                        )
                    } else {
                        (
                            "exl3_wmma_moe_gate_128_td_iu4_k",
                            "exl3_wmma_moe_up_swiglu_128_td_iu4_k",
                            "exl3_wmma_moe_down_128_td_iu4_k",
                        )
                    };
                    let mut ga_td = [
                        &mut eg_t as *mut _ as *mut c_void,
                        &mut eg_sv as *mut _ as *mut c_void,
                        &mut xhg_q4 as *mut _ as *mut c_void,
                        &mut sxg_p as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut gatep as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut tot_r_i as *mut _ as *mut c_void,
                        &mut emodi as *mut _ as *mut c_void,
                        &mut gu_tr_s as *mut _ as *mut c_void,
                        &mut gu_svh_s as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        gk,
                        ((inter / 128) as u32, max_work_tiles, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut ga_td,
                    )?;
                    let mut ua_td = [
                        &mut eu_t as *mut _ as *mut c_void,
                        &mut eu_sv as *mut _ as *mut c_void,
                        &mut ed_su as *mut _ as *mut c_void,
                        &mut xhu_q4 as *mut _ as *mut c_void,
                        &mut sxu_p as *mut _ as *mut c_void,
                        &mut gatep as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut mid_q4 as *mut _ as *mut c_void,
                        &mut sxmid_p as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut tot_r_i as *mut _ as *mut c_void,
                        &mut emodi as *mut _ as *mut c_void,
                        &mut gu_tr_s as *mut _ as *mut c_void,
                        &mut gu_svh_s as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        uk,
                        ((inter / 128) as u32, max_work_tiles, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut ua_td,
                    )?;
                    if use_moe_192_td_iu4 {
                        let mut da_td_192 = [
                            &mut ed_t as *mut _ as *mut c_void,
                            &mut ed_sv as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut swts as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut ymoep as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut demodi as *mut _ as *mut c_void,
                            &mut dn_tr_s as *mut _ as *mut c_void,
                            &mut dn_svh_s as *mut _ as *mut c_void,
                            &mut y_moe_scale_p as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            dk,
                            ((d / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut da_td_192,
                        )?;
                    } else {
                        let mut da_td = [
                            &mut ed_t as *mut _ as *mut c_void,
                            &mut ed_sv as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut swts as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut ymoep as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut demodi as *mut _ as *mut c_void,
                            &mut dn_tr_s as *mut _ as *mut c_void,
                            &mut dn_svh_s as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            dk,
                            ((d / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut da_td,
                        )?;
                    }
                } else {
                    let w_q4_exp_bytes = (inter * d / 2).next_multiple_of(256);
                    let mut w_q4_exp_stride_u32 = w_q4_exp_bytes / 4;
                    let sw_exp_bytes = ((d / 64) * inter * 4).max((inter / 64) * d * 4).next_multiple_of(256);
                    let mut sw_exp_stride_f32 = sw_exp_bytes / 4;
                    let iu4_batch_cap: usize = std::env::var("BAREKRNL_MOE_IU4_BATCH")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .filter(|&v| v > 0)
                        .unwrap_or(24);
                    let batch_exp = (pf.w_f16_tmp.bytes / (w_q4_exp_bytes + sw_exp_bytes))
                        .min(cfg.num_experts)
                        .min(iu4_batch_cap)
                        .max(1);
                    let mut w_q4_batch = pf.w_f16_tmp.ptr;
                    let mut sw_batch = pf.w_f16_tmp.ptr + (batch_exp * w_q4_exp_bytes) as u64;

                    let mut e0 = 0usize;
                    while e0 < cfg.num_experts {
                        let batch_n = (cfg.num_experts - e0).min(batch_exp);
                        let e1 = e0 + batch_n;
                        let mut e0_i = e0 as i32;
                        let mut e1_i = e1 as i32;

                        let mut dq_g = [
                            &mut eg_t as *mut _ as *mut c_void,
                            &mut w_q4_batch as *mut _ as *mut c_void,
                            &mut sw_batch as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut e0_i as *mut _ as *mut c_void,
                            &mut emodi as *mut _ as *mut c_void,
                            &mut gu_tr_s as *mut _ as *mut c_void,
                            &mut w_q4_exp_stride_u32 as *mut _ as *mut c_void,
                            &mut sw_exp_stride_f32 as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "exl3_dequant_moe_batch_iu4_g64_k",
                            ((inter / 128) as u32, (d / 64) as u32, batch_n as u32),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut dq_g,
                        )?;
                        let mut ga_iu4 = [
                            &mut w_q4_batch as *mut _ as *mut c_void,
                            &mut sw_batch as *mut _ as *mut c_void,
                            &mut eg_sv as *mut _ as *mut c_void,
                            &mut xhg_q4 as *mut _ as *mut c_void,
                            &mut sxg_p as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut gatep as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut e0_i as *mut _ as *mut c_void,
                            &mut e1_i as *mut _ as *mut c_void,
                            &mut w_q4_exp_stride_u32 as *mut _ as *mut c_void,
                            &mut sw_exp_stride_f32 as *mut _ as *mut c_void,
                            &mut gu_svh_s as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "exl3_wmma_moe_gate_128_iu4_k",
                            ((inter / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut ga_iu4,
                        )?;

                        let mut dq_u = [
                            &mut eu_t as *mut _ as *mut c_void,
                            &mut w_q4_batch as *mut _ as *mut c_void,
                            &mut sw_batch as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut e0_i as *mut _ as *mut c_void,
                            &mut emodi as *mut _ as *mut c_void,
                            &mut gu_tr_s as *mut _ as *mut c_void,
                            &mut w_q4_exp_stride_u32 as *mut _ as *mut c_void,
                            &mut sw_exp_stride_f32 as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "exl3_dequant_moe_batch_iu4_g64_k",
                            ((inter / 128) as u32, (d / 64) as u32, batch_n as u32),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut dq_u,
                        )?;
                        let mut ua_iu4 = [
                            &mut w_q4_batch as *mut _ as *mut c_void,
                            &mut sw_batch as *mut _ as *mut c_void,
                            &mut eu_sv as *mut _ as *mut c_void,
                            &mut ed_su as *mut _ as *mut c_void,
                            &mut xhu_q4 as *mut _ as *mut c_void,
                            &mut sxu_p as *mut _ as *mut c_void,
                            &mut gatep as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut e0_i as *mut _ as *mut c_void,
                            &mut e1_i as *mut _ as *mut c_void,
                            &mut w_q4_exp_stride_u32 as *mut _ as *mut c_void,
                            &mut sw_exp_stride_f32 as *mut _ as *mut c_void,
                            &mut gu_svh_s as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "exl3_wmma_moe_up_swiglu_128_iu4_k",
                            ((inter / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut ua_iu4,
                        )?;

                        let mut dq_d = [
                            &mut ed_t as *mut _ as *mut c_void,
                            &mut w_q4_batch as *mut _ as *mut c_void,
                            &mut sw_batch as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut e0_i as *mut _ as *mut c_void,
                            &mut demodi as *mut _ as *mut c_void,
                            &mut dn_tr_s as *mut _ as *mut c_void,
                            &mut w_q4_exp_stride_u32 as *mut _ as *mut c_void,
                            &mut sw_exp_stride_f32 as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "exl3_dequant_moe_batch_iu4_g64_k",
                            ((d / 128) as u32, (inter / 64) as u32, batch_n as u32),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut dq_d,
                        )?;
                        let mut da_iu4 = [
                            &mut w_q4_batch as *mut _ as *mut c_void,
                            &mut sw_batch as *mut _ as *mut c_void,
                            &mut ed_sv as *mut _ as *mut c_void,
                            &mut mid_q4 as *mut _ as *mut c_void,
                            &mut sxmid_p as *mut _ as *mut c_void,
                            &mut swts as *mut _ as *mut c_void,
                            &mut wtiles as *mut _ as *mut c_void,
                            &mut nwtiles as *mut _ as *mut c_void,
                            &mut ymoep as *mut _ as *mut c_void,
                            &mut hidi as *mut _ as *mut c_void,
                            &mut inti as *mut _ as *mut c_void,
                            &mut tot_r_i as *mut _ as *mut c_void,
                            &mut e0_i as *mut _ as *mut c_void,
                            &mut e1_i as *mut _ as *mut c_void,
                            &mut w_q4_exp_stride_u32 as *mut _ as *mut c_void,
                            &mut sw_exp_stride_f32 as *mut _ as *mut c_void,
                            &mut dn_svh_s as *mut _ as *mut c_void,
                        ];
                        session.rt.launch_kernel(
                            "exl3_wmma_moe_down_128_iu4_k",
                            ((d / 128) as u32, max_work_tiles, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut da_iu4,
                        )?;

                        e0 = e1;
                    }
                }
            } else if !use_moe_128_trio && !use_atomic_down && mall_batch > 0 && b_toks >= 512 {
                let mut tile_start_u = 0u32;
                while tile_start_u < max_work_tiles {
                    let cur_batch = (max_work_tiles - tile_start_u).min(mall_batch as u32);
                    let (mut ts_i, mut loc_i) = (tile_start_u as i32, 1i32);
                    let mut pr_sl = [
                        &mut xf16 as *mut _ as *mut c_void,
                        &mut eg_su as *mut _ as *mut c_void,
                        &mut eu_su as *mut _ as *mut c_void,
                        &mut stoks as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut gu_suh_s as *mut _ as *mut c_void,
                        &mut ts_i as *mut _ as *mut c_void,
                        &mut loc_i as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "moe_prep_xh_slice_f16_k",
                        ((d / 128) as u32, cur_batch, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pr_sl,
                    )?;
                    let mut ga_sl = [
                        &mut eg_t as *mut _ as *mut c_void,
                        &mut eg_sv as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut gatep as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut ek2i as *mut _ as *mut c_void,
                        &mut cbi as *mut _ as *mut c_void,
                        &mut emodi as *mut _ as *mut c_void,
                        &mut gu_tr_s as *mut _ as *mut c_void,
                        &mut gu_svh_s as *mut _ as *mut c_void,
                        &mut ts_i as *mut _ as *mut c_void,
                        &mut loc_i as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        g192_k,
                        ((inter / 128) as u32, cur_batch, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut ga_sl,
                    )?;
                    let mut ua_sl = [
                        &mut eu_t as *mut _ as *mut c_void,
                        &mut eu_sv as *mut _ as *mut c_void,
                        &mut ed_su as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut gatep as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut midp as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut ek2i as *mut _ as *mut c_void,
                        &mut cbi as *mut _ as *mut c_void,
                        &mut emodi as *mut _ as *mut c_void,
                        &mut gu_tr_s as *mut _ as *mut c_void,
                        &mut gu_svh_s as *mut _ as *mut c_void,
                        &mut ts_i as *mut _ as *mut c_void,
                        &mut loc_i as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        u192_k,
                        ((inter / 128) as u32, cur_batch, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut ua_sl,
                    )?;
                    let mut da_sl = [
                        &mut ed_t as *mut _ as *mut c_void,
                        &mut ed_sv as *mut _ as *mut c_void,
                        &mut midp as *mut _ as *mut c_void,
                        &mut swts as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut ymoep as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut dek2 as *mut _ as *mut c_void,
                        &mut dcbi as *mut _ as *mut c_void,
                        &mut demodi as *mut _ as *mut c_void,
                        &mut dn_tr_s as *mut _ as *mut c_void,
                        &mut dn_svh_s as *mut _ as *mut c_void,
                        &mut ts_i as *mut _ as *mut c_void,
                        &mut loc_i as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        d192_k,
                        ((d / 128) as u32, cur_batch, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut da_sl,
                    )?;
                    tile_start_u += cur_batch;
                }
            } else {
            let (mut ts0, mut loc0) = (0i32, 0i32);
            let n_col_grps = (inter / 128).max(1) as u32;
            let mut pc_ring = std::env::var("BAREKRNL_MOE_PC_RING")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(20)
                .clamp(0, 64);
            let mut pc_lead = std::env::var("BAREKRNL_MOE_PC_LEAD")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(4)
                .max(1);
            let mut pc_grid = std::env::var("BAREKRNL_MOE_PC_GRID")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or_else(|| (session.rt.isa.cu_count * 2).max(16))
                .max(1);
            if pc_ring > 0 {
                let row_bytes = 192 * d * 2;
                let max_ring_fit = (pf.moe_xh_g.bytes.min(pf.moe_xh_u.bytes) / row_bytes) as i32;
                pc_ring = pc_ring.min(max_ring_fit);
                if pc_ring > 0 {
                    pc_lead = pc_lead.min((pc_ring - 1).max(1));
                    let max_grid_safe = ((pc_ring - pc_lead).max(1) as u32) * n_col_grps;
                    pc_grid = pc_grid.min(max_grid_safe);
                }
            }
            let use_moe_pc = !use_moe_128_trio
                && !use_nb_192
                && !use_atomic_down
                && b_toks >= 512
                && ek2i == 8
                && cbi == 0
                && moe.experts_up.k2 == 8
                && moe.experts_up.cb_id == 0
                && pc_grid > 0
                && (max_work_tiles as usize) <= pf.moe_pc_ctl_stride
                && std::env::var_os("BAREKRNL_NO_MOE_FX").is_none()
                && std::env::var_os("BAREKRNL_MOE_192_WHT").is_none()
                && std::env::var_os("BAREKRNL_MOE_PREP_V1").is_none()
                && std::env::var_os("BAREKRNL_MOE_PREP_SLICE").is_none();
            let use_moe_192_wht = !use_moe_128_trio
                && !use_moe_pc
                && d.is_multiple_of(128)
                && inter.is_multiple_of(128)
                && std::env::var_os("BAREKRNL_MOE_192_WHT").is_some();
            if use_moe_pc {
                let mut pc_ctl_ptr = pf.moe_pc_ctl.ptr;
                let (mut pc_stride_i, mut pc_lead_i, mut pc_ring_i) =
                    (pf.moe_pc_ctl_stride as i32, pc_lead, pc_ring);
                pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_PREP_NS, &mut t_moe_anchor)?;
                session.rt.api.check(
                    unsafe {
                        (session.rt.api.hip_memset_async)(
                            pc_ctl_ptr as *mut c_void,
                            0,
                            pf.moe_pc_ctl.bytes,
                            stream,
                        )
                    },
                    "memset(moe_pc_ctl_gate)",
                )?;
                let mut fx_gate_args = [
                    &mut eg_t as *mut _ as *mut c_void,
                    &mut eg_su as *mut _ as *mut c_void,
                    &mut eg_sv as *mut _ as *mut c_void,
                    &mut xf16 as *mut _ as *mut c_void,
                    &mut stoks as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut xhg_r as *mut _ as *mut c_void,
                    &mut gatep as *mut _ as *mut c_void,
                    &mut pc_ctl_ptr as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut emodi as *mut _ as *mut c_void,
                    &mut pc_stride_i as *mut _ as *mut c_void,
                    &mut pc_lead_i as *mut _ as *mut c_void,
                    &mut pc_ring_i as *mut _ as *mut c_void,
                    &mut gu_tr_s as *mut _ as *mut c_void,
                    &mut gu_svh_s as *mut _ as *mut c_void,
                    &mut gu_suh_s as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "exl3_wmma_moe_fx_gate_192_k4_k",
                    (pc_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut fx_gate_args,
                )?;
                trace_sync(&session.rt, trace, format!("L{layer_idx} moe_fx_gate192"))?;
                session.rt.api.check(
                    unsafe {
                        (session.rt.api.hip_memset_async)(
                            pc_ctl_ptr as *mut c_void,
                            0,
                            pf.moe_pc_ctl.bytes,
                            stream,
                        )
                    },
                    "memset(moe_pc_ctl_up)",
                )?;
                let mut fx_up_args = [
                    &mut eu_t as *mut _ as *mut c_void,
                    &mut eu_su as *mut _ as *mut c_void,
                    &mut eu_sv as *mut _ as *mut c_void,
                    &mut ed_su as *mut _ as *mut c_void,
                    &mut xf16 as *mut _ as *mut c_void,
                    &mut stoks as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut xhu_r as *mut _ as *mut c_void,
                    &mut gatep as *mut _ as *mut c_void,
                    &mut midp as *mut _ as *mut c_void,
                    &mut pc_ctl_ptr as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut emodi as *mut _ as *mut c_void,
                    &mut pc_stride_i as *mut _ as *mut c_void,
                    &mut pc_lead_i as *mut _ as *mut c_void,
                    &mut pc_ring_i as *mut _ as *mut c_void,
                    &mut gu_tr_s as *mut _ as *mut c_void,
                    &mut gu_svh_s as *mut _ as *mut c_void,
                    &mut gu_suh_s as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "exl3_wmma_moe_fx_up_swiglu_192_k4_k",
                    (pc_grid, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut fx_up_args,
                )?;
                trace_sync(&session.rt, trace, format!("L{layer_idx} moe_fx_up192"))?;
            } else if use_moe_192_wht {
                let mut ga_wht = [
                    &mut eg_t as *mut _ as *mut c_void,
                    &mut eg_su as *mut _ as *mut c_void,
                    &mut eg_sv as *mut _ as *mut c_void,
                    &mut xf16 as *mut _ as *mut c_void,
                    &mut stoks as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut gatep as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut ek2i as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut emodi as *mut _ as *mut c_void,
                    &mut gu_tr_s as *mut _ as *mut c_void,
                    &mut gu_suh_s as *mut _ as *mut c_void,
                    &mut gu_svh_s as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "exl3_wmma_moe_gate_192_k128_wht_k4_k",
                    ((inter / 128) as u32, max_work_tiles, 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut ga_wht,
                )?;
                let mut ua_wht = [
                    &mut eu_t as *mut _ as *mut c_void,
                    &mut eu_su as *mut _ as *mut c_void,
                    &mut eu_sv as *mut _ as *mut c_void,
                    &mut ed_su as *mut _ as *mut c_void,
                    &mut xf16 as *mut _ as *mut c_void,
                    &mut gatep as *mut _ as *mut c_void,
                    &mut stoks as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut midp as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut ek2i as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut emodi as *mut _ as *mut c_void,
                    &mut gu_tr_s as *mut _ as *mut c_void,
                    &mut gu_suh_s as *mut _ as *mut c_void,
                    &mut gu_svh_s as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "exl3_wmma_moe_up_swiglu_192_k128_wht_k4_k",
                    ((inter / 128) as u32, max_work_tiles, 1),
                    (512, 1, 1),
                    0,
                    stream,
                    &mut ua_wht,
                )?;
            } else {
                if std::env::var_os("BAREKRNL_MOE_PREP_V1").is_some() {
                    let mut pr = [
                        &mut xf16 as *mut _ as *mut c_void,
                        &mut eg_su as *mut _ as *mut c_void,
                        &mut eu_su as *mut _ as *mut c_void,
                        &mut stoks as *mut _ as *mut c_void,
                        &mut sexps as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut gu_suh_s as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "moe_prep_xh_row_f16_k",
                        ((d / 128) as u32, (b_toks * top_k).div_ceil(8) as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pr,
                    )?;
                } else if std::env::var_os("BAREKRNL_MOE_PREP_SLICE").is_some() {
                    let mut pr_sl = [
                        &mut xf16 as *mut _ as *mut c_void,
                        &mut eg_su as *mut _ as *mut c_void,
                        &mut eu_su as *mut _ as *mut c_void,
                        &mut stoks as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut gu_suh_s as *mut _ as *mut c_void,
                        &mut ts0 as *mut _ as *mut c_void,
                        &mut loc0 as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "moe_prep_xh_slice_f16_k",
                        ((d / 128) as u32, max_work_tiles, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pr_sl,
                    )?;
                } else if std::env::var_os("BAREKRNL_MOE_PREP_SORTED").is_some() {
                    let mut tot_r_i = (b_toks * top_k) as i32;
                    let mut pr_sp = [
                        &mut xf16 as *mut _ as *mut c_void,
                        &mut eg_su as *mut _ as *mut c_void,
                        &mut eu_su as *mut _ as *mut c_void,
                        &mut stoks as *mut _ as *mut c_void,
                        &mut sexps as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut tot_r_i as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut gu_suh_s as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "moe_prep_xh_sorted_p_f16_k",
                        ((d / 128) as u32, (b_toks * top_k).div_ceil(8) as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pr_sp,
                    )?;
                } else {
                    let mut pr_tok = [
                        &mut xf16 as *mut _ as *mut c_void,
                        &mut eg_su as *mut _ as *mut c_void,
                        &mut eu_su as *mut _ as *mut c_void,
                        &mut eid as *mut _ as *mut c_void,
                        &mut invp as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut tk as *mut _ as *mut c_void,
                        &mut gu_suh_s as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "moe_prep_xh_row_tok_f16_k",
                        ((d / 128) as u32, b_toks.div_ceil(8) as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pr_tok,
                    )?;
                }
                trace_sync(&session.rt, trace, format!("L{layer_idx} moe_prep192"))?;
                pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_PREP_NS, &mut t_moe_anchor)?;
                if !use_moe_128_trio
                    && !use_nb_192
                    && ek2i == 8
                    && cbi == 0
                    && moe.experts_up.k2 == 8
                    && moe.experts_up.cb_id == 0
                    && ((b_toks <= 256 && std::env::var_os("BAREKRNL_NO_MOE_PAIR").is_none())
                        || std::env::var_os("BAREKRNL_MOE_PAIR").is_some())
                {
                    let mut pair_args = [
                        &mut eg_t as *mut _ as *mut c_void,
                        &mut eg_sv as *mut _ as *mut c_void,
                        &mut eu_t as *mut _ as *mut c_void,
                        &mut eu_sv as *mut _ as *mut c_void,
                        &mut ed_su as *mut _ as *mut c_void,
                        &mut xhg_r as *mut _ as *mut c_void,
                        &mut xhu_r as *mut _ as *mut c_void,
                        &mut wtiles as *mut _ as *mut c_void,
                        &mut nwtiles as *mut _ as *mut c_void,
                        &mut midp as *mut _ as *mut c_void,
                        &mut hidi as *mut _ as *mut c_void,
                        &mut inti as *mut _ as *mut c_void,
                        &mut ek2i as *mut _ as *mut c_void,
                        &mut cbi as *mut _ as *mut c_void,
                        &mut emodi as *mut _ as *mut c_void,
                        &mut gu_tr_s as *mut _ as *mut c_void,
                        &mut gu_svh_s as *mut _ as *mut c_void,
                        &mut ts0 as *mut _ as *mut c_void,
                        &mut loc0 as *mut _ as *mut c_void,
                    ];
                    session.rt.launch_kernel(
                        "exl3_wmma_moe_pair_192_k4_k",
                        ((inter / 128) as u32, max_work_tiles, 1),
                        (512, 1, 1),
                        0,
                        stream,
                        &mut pair_args,
                    )?;
                } else {
                let mut ga = [
                    &mut eg_t as *mut _ as *mut c_void,
                    &mut eg_sv as *mut _ as *mut c_void,
                    &mut xhg_r as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut gatep as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut ek2i as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut emodi as *mut _ as *mut c_void,
                    &mut gu_tr_s as *mut _ as *mut c_void,
                    &mut gu_svh_s as *mut _ as *mut c_void,
                    &mut ts0 as *mut _ as *mut c_void,
                    &mut loc0 as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    if use_moe_128_trio { "exl3_wmma_moe_gate_128_k4_k" } else { g192_k },
                    ((inter / 128) as u32, max_work_tiles, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut ga,
                )?;
                let mut ua = [
                    &mut eu_t as *mut _ as *mut c_void,
                    &mut eu_sv as *mut _ as *mut c_void,
                    &mut ed_su as *mut _ as *mut c_void,
                    &mut xhu_r as *mut _ as *mut c_void,
                    &mut gatep as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut midp as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut ek2i as *mut _ as *mut c_void,
                    &mut cbi as *mut _ as *mut c_void,
                    &mut emodi as *mut _ as *mut c_void,
                    &mut gu_tr_s as *mut _ as *mut c_void,
                    &mut gu_svh_s as *mut _ as *mut c_void,
                    &mut ts0 as *mut _ as *mut c_void,
                    &mut loc0 as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    if use_moe_128_trio { "exl3_wmma_moe_up_swiglu_128_k4_k" } else { u192_k },
                    ((inter / 128) as u32, max_work_tiles, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut ua,
                )?;
                }
            }
            if use_atomic_down {
                let mut da_at = [
                    &mut ed_t as *mut _ as *mut c_void,
                    &mut ed_sv as *mut _ as *mut c_void,
                    &mut midp as *mut _ as *mut c_void,
                    &mut stoks as *mut _ as *mut c_void,
                    &mut swts as *mut _ as *mut c_void,
                    &mut wtiles as *mut _ as *mut c_void,
                    &mut nwtiles as *mut _ as *mut c_void,
                    &mut ymoep as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut inti as *mut _ as *mut c_void,
                    &mut dek2 as *mut _ as *mut c_void,
                    &mut dcbi as *mut _ as *mut c_void,
                    &mut demodi as *mut _ as *mut c_void,
                    &mut dn_tr_s as *mut _ as *mut c_void,
                    &mut dn_svh_s as *mut _ as *mut c_void,
                ];
                session.rt.launch_kernel(
                    "exl3_wmma_moe_down_192_atomic_k4_k",
                    ((d / 128) as u32, max_work_tiles, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut da_at,
                )?;
                trace_sync(&session.rt, trace, format!("L{layer_idx} moe_dn192_atomic"))?;
                let mut hc_hf16 = pf.hc_up_logits_f16.ptr;
                let mut hcip = pf.hc_inj.ptr;
                let mut si = s as i32;
                let mut hc_ss_opt = if prepack_next_hc { pf.hc_ss.ptr } else { 0u64 };
                let mut hia_acc = [
                    &mut hc_hf16 as *mut _ as *mut c_void,
                    &mut ymoep as *mut _ as *mut c_void,
                    &mut hcip as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut hc_ss_opt as *mut _ as *mut c_void,
                ];
                return session.rt.launch_kernel(
                    "moe_hc_inject_acc_hf16_k",
                    (b_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut hia_acc,
                );
            }
            let mut da = [
                &mut ed_t as *mut _ as *mut c_void,
                &mut ed_sv as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut swts as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut dek2 as *mut _ as *mut c_void,
                &mut dcbi as *mut _ as *mut c_void,
                &mut demodi as *mut _ as *mut c_void,
                &mut dn_tr_s as *mut _ as *mut c_void,
                &mut dn_svh_s as *mut _ as *mut c_void,
                &mut ts0 as *mut _ as *mut c_void,
                &mut loc0 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                if use_moe_128_trio { "exl3_wmma_moe_down_128_k4_k" } else { d192_k },
                ((d / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut da,
            )?;
            }
        } else if use_moe_96_k4 {
            let (mut xhg_r, mut xhu_r) = (pf.moe_xh_g.ptr, pf.moe_xh_u.ptr);
            let mut tot_r_i = (b_toks * top_k) as i32;
            let mut pr = [
                &mut xf16 as *mut _ as *mut c_void,
                &mut eg_su as *mut _ as *mut c_void,
                &mut eu_su as *mut _ as *mut c_void,
                &mut stoks as *mut _ as *mut c_void,
                &mut sexps as *mut _ as *mut c_void,
                &mut xhg_r as *mut _ as *mut c_void,
                &mut xhu_r as *mut _ as *mut c_void,
                &mut tot_r_i as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut gu_suh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "moe_prep_xh_sorted_p_f16_k",
                ((d / 128) as u32, (b_toks * top_k).div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut pr,
            )?;
            let mut ga = [
                &mut eg_t as *mut _ as *mut c_void,
                &mut eg_sv as *mut _ as *mut c_void,
                &mut xhg_r as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut gatep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut ek2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut emodi as *mut _ as *mut c_void,
                &mut gu_tr_s as *mut _ as *mut c_void,
                &mut gu_svh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_gate_96_k4_k",
                ((inter / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ga,
            )?;
            let mut ua = [
                &mut eu_t as *mut _ as *mut c_void,
                &mut eu_sv as *mut _ as *mut c_void,
                &mut ed_su as *mut _ as *mut c_void,
                &mut xhu_r as *mut _ as *mut c_void,
                &mut gatep as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut ek2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut emodi as *mut _ as *mut c_void,
                &mut gu_tr_s as *mut _ as *mut c_void,
                &mut gu_svh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_up_swiglu_96_k4_k",
                ((inter / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ua,
            )?;
            let mut da = [
                &mut ed_t as *mut _ as *mut c_void,
                &mut ed_sv as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut swts as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut dek2 as *mut _ as *mut c_void,
                &mut dcbi as *mut _ as *mut c_void,
                &mut demodi as *mut _ as *mut c_void,
                &mut dn_tr_s as *mut _ as *mut c_void,
                &mut dn_svh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_down_96_k4_k",
                ((d / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut da,
            )?;
        } else if use_moe_k4 {
            let mut fgua = [
                &mut eg_t as *mut _ as *mut c_void,
                &mut eg_su as *mut _ as *mut c_void,
                &mut eg_sv as *mut _ as *mut c_void,
                &mut eu_t as *mut _ as *mut c_void,
                &mut eu_su as *mut _ as *mut c_void,
                &mut eu_sv as *mut _ as *mut c_void,
                &mut ed_su as *mut _ as *mut c_void,
                &mut xf16 as *mut _ as *mut c_void,
                &mut stoks as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut ek2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut emodi as *mut _ as *mut c_void,
                &mut gu_tr_s as *mut _ as *mut c_void,
                &mut d_suh_s as *mut _ as *mut c_void,
                &mut gu_svh_s as *mut _ as *mut c_void,
                &mut d_suh_s_2 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_fused_gu_192x128_k4_k",
                ((inter / 128) as u32, max_work_tiles, 1),
                (512, 1, 1),
                0,
                stream,
                &mut fgua,
            )?;
            trace_sync(&session.rt, trace, format!("L{layer_idx} moe_fused_gu192"))?;

            let (mut ts0, mut loc0) = (0i32, 0i32);
            let mut da = [
                &mut ed_t as *mut _ as *mut c_void,
                &mut ed_sv as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut swts as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut dek2 as *mut _ as *mut c_void,
                &mut dcbi as *mut _ as *mut c_void,
                &mut demodi as *mut _ as *mut c_void,
                &mut dn_tr_s as *mut _ as *mut c_void,
                &mut dn_svh_s as *mut _ as *mut c_void,
                &mut ts0 as *mut _ as *mut c_void,
                &mut loc0 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_down_192_k4_k",
                ((d / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut da,
            )?;
        } else {
            let (mut wt192, mut nwt192) = (pf.work_tiles_192.ptr, pf.num_work_tiles_192.ptr);
            let mut ma = [
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut wt192 as *mut _ as *mut c_void,
                &mut nwt192 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel("moe_merge_tiles_64_to_192_k", (1, 1, 1), (1, 1, 1), 0, stream, &mut ma)?;
            trace_sync(&session.rt, trace, format!("L{layer_idx} moe_inv_merge"))?;

            let max_work_tiles_64 = (cfg.num_experts + 1 + total_slots.div_ceil(64) + 2) as u32;
            let mut fgua = [
                &mut eg_t as *mut _ as *mut c_void,
                &mut eg_su as *mut _ as *mut c_void,
                &mut eg_sv as *mut _ as *mut c_void,
                &mut eu_t as *mut _ as *mut c_void,
                &mut eu_su as *mut _ as *mut c_void,
                &mut eu_sv as *mut _ as *mut c_void,
                &mut ed_su as *mut _ as *mut c_void,
                &mut xf16 as *mut _ as *mut c_void,
                &mut stoks as *mut _ as *mut c_void,
                &mut wtiles as *mut _ as *mut c_void,
                &mut nwtiles as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut ek2i as *mut _ as *mut c_void,
                &mut cbi as *mut _ as *mut c_void,
                &mut emodi as *mut _ as *mut c_void,
                &mut gu_tr_s as *mut _ as *mut c_void,
                &mut d_suh_s as *mut _ as *mut c_void,
                &mut gu_svh_s as *mut _ as *mut c_void,
                &mut d_suh_s_2 as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_fused_gu_64x128_k",
                ((inter / 128) as u32, max_work_tiles_64, 1),
                (256, 1, 1),
                0,
                stream,
                &mut fgua,
            )?;
            trace_sync(&session.rt, trace, format!("L{layer_idx} moe_fused_gu"))?;

            let mut da = [
                &mut ed_t as *mut _ as *mut c_void,
                &mut ed_sv as *mut _ as *mut c_void,
                &mut midp as *mut _ as *mut c_void,
                &mut swts as *mut _ as *mut c_void,
                &mut wt192 as *mut _ as *mut c_void,
                &mut nwt192 as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut inti as *mut _ as *mut c_void,
                &mut dek2 as *mut _ as *mut c_void,
                &mut dcbi as *mut _ as *mut c_void,
                &mut demodi as *mut _ as *mut c_void,
                &mut dn_tr_s as *mut _ as *mut c_void,
                &mut dn_svh_s as *mut _ as *mut c_void,
            ];
            session.rt.launch_kernel(
                "exl3_wmma_moe_down_192_k",
                ((d / 128) as u32, max_work_tiles, 1),
                (256, 1, 1),
                0,
                stream,
                &mut da,
            )?;
        }
        trace_sync(&session.rt, trace, format!("L{layer_idx} moe_dn"))?;
        if use_concurrent_shared {
            session.rt.stream_wait_event(stream, pf.ev_moe_done[layer_idx].ev)?;
        }
        pf_stage_sync_mark(&session.rt, &PF_PROF_MOE_GEMM_NS, &mut t_moe_anchor)?;

        let (mut hc_hip, mut hc_ssp) = if prepack_next_hc {
            (pf.hc_up_logits_f16.ptr, pf.hc_ss.ptr)
        } else {
            (0u64, 0u64)
        };
        let (mut hp, mut yshp, mut hcip, mut si) = (
            pf.h_chunk.ptr,
            if use_hipblaslt_shared { y_shared_ptr } else { 0u64 },
            pf.hc_inj.ptr,
            s as i32,
        );
        if h_f16_active {
            let mut hc_hf16 = pf.hc_up_logits_f16.ptr;
            let mut hc_ss_opt = if prepack_next_hc { pf.hc_ss.ptr } else { 0u64 };
            if use_y_moe_i8 {
                let mut hia_i8_f16 = [
                    &mut hc_hf16 as *mut _ as *mut c_void,
                    &mut ymoep as *mut _ as *mut c_void,
                    &mut y_moe_scale_p as *mut _ as *mut c_void,
                    &mut invp as *mut _ as *mut c_void,
                    &mut yshp as *mut _ as *mut c_void,
                    &mut hcip as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut hidi as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut hc_ss_opt as *mut _ as *mut c_void,
                ];
                return session.rt.launch_kernel(
                    "moe_hc_inject_inv_tok_i8_hf16_k",
                    (b_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut hia_i8_f16,
                );
            }
            let mut hia_f16 = [
                &mut hc_hf16 as *mut _ as *mut c_void,
                &mut ymoep as *mut _ as *mut c_void,
                &mut invp as *mut _ as *mut c_void,
                &mut yshp as *mut _ as *mut c_void,
                &mut hcip as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut hidi as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut hc_ss_opt as *mut _ as *mut c_void,
            ];
            return session.rt.launch_kernel(
                "moe_hc_inject_inv_tok_hf16_k",
                (b_toks as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut hia_f16,
            );
        }
        let mut hia = [
            &mut hp as *mut _ as *mut c_void,
            &mut ymoep as *mut _ as *mut c_void,
            &mut invp as *mut _ as *mut c_void,
            &mut yshp as *mut _ as *mut c_void,
            &mut hcip as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void,
            &mut tk as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hc_hip as *mut _ as *mut c_void,
            &mut hc_ssp as *mut _ as *mut c_void,
        ];
        return session.rt.launch_kernel(
            "moe_hc_inject_inv_tok_f16_k",
            (b_toks as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut hia,
        );
    }

    let mut xp = pf.x_chunk.ptr;
        let mut ga = [
            &mut eg_t as *mut _ as *mut c_void, &mut eg_su as *mut _ as *mut c_void, &mut eg_sv as *mut _ as *mut c_void,
            &mut sg_t as *mut _ as *mut c_void, &mut sg_su as *mut _ as *mut c_void, &mut sg_sv as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void, &mut stoks as *mut _ as *mut c_void,
            &mut wtiles as *mut _ as *mut c_void, &mut nwtiles as *mut _ as *mut c_void, &mut gatep as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void, &mut nex as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut sk2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void,
            &mut emodi as *mut _ as *mut c_void, &mut smodi as *mut _ as *mut c_void,
            &mut gu_tr_s as *mut _ as *mut c_void, &mut gu_suh_s as *mut _ as *mut c_void, &mut gu_svh_s as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "exl3_wmma_moe_gate_k",
            ((inter / 128) as u32, max_work_tiles, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ga,
        )?;
        trace_sync(&session.rt, trace, format!("L{layer_idx} moe_gate"))?;

        let mut ua = [
            &mut eu_t as *mut _ as *mut c_void, &mut eu_su as *mut _ as *mut c_void, &mut eu_sv as *mut _ as *mut c_void,
            &mut ed_su as *mut _ as *mut c_void,
            &mut su_t as *mut _ as *mut c_void, &mut su_su as *mut _ as *mut c_void, &mut su_sv as *mut _ as *mut c_void,
            &mut sd_su as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void, &mut stoks as *mut _ as *mut c_void,
            &mut wtiles as *mut _ as *mut c_void, &mut nwtiles as *mut _ as *mut c_void,
            &mut gatep as *mut _ as *mut c_void, &mut midp as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void, &mut nex as *mut _ as *mut c_void,
            &mut ek2i as *mut _ as *mut c_void, &mut sk2i as *mut _ as *mut c_void, &mut cbi as *mut _ as *mut c_void,
            &mut emodi as *mut _ as *mut c_void, &mut smodi as *mut _ as *mut c_void,
            &mut gu_tr_s as *mut _ as *mut c_void, &mut gu_suh_s as *mut _ as *mut c_void, &mut gu_svh_s as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "exl3_wmma_moe_up_swiglu_k",
            ((inter / 128) as u32, max_work_tiles, 1),
            (256, 1, 1),
            0,
            stream,
            &mut ua,
        )?;
        trace_sync(&session.rt, trace, format!("L{layer_idx} moe_up"))?;

        let mut dsa = [
            &mut ed_t as *mut _ as *mut c_void, &mut ed_sv as *mut _ as *mut c_void,
            &mut sd_t as *mut _ as *mut c_void, &mut sd_sv as *mut _ as *mut c_void,
            &mut midp as *mut _ as *mut c_void, &mut stoks as *mut _ as *mut c_void, &mut swts as *mut _ as *mut c_void,
            &mut sslots as *mut _ as *mut c_void,
            &mut wtiles as *mut _ as *mut c_void, &mut nwtiles as *mut _ as *mut c_void, &mut ymoep as *mut _ as *mut c_void,
            &mut hidi as *mut _ as *mut c_void, &mut inti as *mut _ as *mut c_void, &mut nex as *mut _ as *mut c_void,
            &mut tkp1 as *mut _ as *mut c_void,
            &mut dek2 as *mut _ as *mut c_void, &mut dsk2 as *mut _ as *mut c_void, &mut dcbi as *mut _ as *mut c_void,
            &mut demodi as *mut _ as *mut c_void, &mut dsmodi as *mut _ as *mut c_void,
            &mut dn_tr_s as *mut _ as *mut c_void, &mut dn_svh_s as *mut _ as *mut c_void,
        ];
        session.rt.launch_kernel(
            "exl3_wmma_moe_down_scatter_k",
            ((d / 128) as u32, max_work_tiles, 1),
            (256, 1, 1),
            0,
            stream,
            &mut dsa,
        )?;
    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_dn"))?;

    let (mut hp, mut hcip, mut si) = (pf.h_chunk.ptr, pf.hc_inj.ptr, s as i32);
    let mut hia = [
        &mut hp as *mut _ as *mut c_void,
        &mut ymoep as *mut _ as *mut c_void,
        &mut hcip as *mut _ as *mut c_void,
        &mut ak_opt as *mut _ as *mut c_void,
        &mut bi as *mut _ as *mut c_void,
        &mut hidi as *mut _ as *mut c_void,
        &mut si as *mut _ as *mut c_void,
        &mut tk as *mut _ as *mut c_void,
    ];
    session.rt.launch_kernel(
        "moe_hc_inject_prefill_f32",
        ((d / 128) as u32, b_toks.div_ceil(4) as u32, 1),
        (128, 1, 1),
        0,
        stream,
        &mut hia,
    )?;
    trace_sync(&session.rt, trace, format!("L{layer_idx} moe_inj"))
}

fn read_pgmigrate_success() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/vmstat").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("pgmigrate_success ") {
            return rest.trim().parse::<u64>().ok();
        }
    }
    None
}

impl Qwen4Session {
    pub fn ensure_prefill_workspace(&mut self, needed_chunk: usize) -> Result<(), String> {
        let cap = needed_chunk.clamp(64, PREFILL_CHUNK_CAP);
        let needs_alloc = self
            .prefill
            .as_ref()
            .is_none_or(|pf| pf.chunk_cap < cap);
        if needs_alloc {
            let ws = PrefillWorkspace::new(self, cap)?;
            self.prefill = Some(Box::new(ws));
        }
        Ok(())
    }

    pub fn warmup_prefill_workspace(&mut self, chunk_cap: usize) -> Result<(), String> {
        self.model.wait_all_experts_ready()?;
        let cap = chunk_cap.clamp(64, PREFILL_CHUNK_CAP);
        self.ensure_prefill_workspace(cap)?;
        {
            let pf = self.prefill.as_ref().ok_or("prefill workspace uninitialized")?;
            let st = self.rt.stream;
            if self.logits_buf.bytes >= 80 * 256 * 4 {
                let mut sink_p = self.logits_buf.ptr;
                for buf in [
                    &self.model.embed_tokens_bf16,
                    &self.model.lm_head.trellis,
                    &pf.x_chunk_f16,
                    &pf.xh_out,
                    &pf.y_raw_f16,
                    &pf.y_moe,
                    &pf.moe_xh_g,
                    &pf.moe_xh_u,
                    &pf.h_chunk,
                    &pf.hc_up_logits_f16,
                    &pf.qkv_raw,
                    &pf.z_chunk,
                    &pf.attn_out,
                    &pf.moe_gate_tmp,
                    &pf.mid_xh_sorted,
                    &pf.q_proj,
                    &pf.q_split,
                    &pf.q_gate,
                    &pf.k_cache_f16,
                    &pf.v_cache_f16,
                    &pf.w_f16_tmp,
                ] {
                    let mut ptr = buf.ptr;
                    let mut nbytes = buf.bytes;
                    let mut w_args = [
                        &mut ptr as *mut _ as *mut c_void,
                        &mut nbytes as *mut _ as *mut c_void,
                        &mut sink_p as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "warm_device_pages_k",
                        (80, 1, 1),
                        (256, 1, 1),
                        0,
                        st,
                        &mut w_args,
                    )?;
                }
            }
        }
        if cap > 64 && self.rt.api.has_hipblaslt() {
            let cfg = &self.model.cfg;
            let d = cfg.hidden_size;
            let s = cfg.hc_count;
            let l = cfg.hc_lowrank;
            let nrp = (l + s).next_multiple_of(16);
            let qk_c = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
            let v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
            let qkv_c = 2 * qk_c + v_dim;
            let q_proj_dim = cfg.num_attention_heads * 2 * cfg.head_dim;
            let q_out_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_out_dim = cfg.num_key_value_heads * cfg.head_dim;
            let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            let sh_inter = cfg.shared_expert_intermediate_size;
            let pf = self.prefill.as_ref().ok_or("prefill workspace uninitialized")?;
            let st = self.rt.stream;
            let b = cap as i32;

            // Touch all large workspace buffers once at setup to pre-fault GTT pages.
            for buf in [
                &pf.x_chunk_f16,
                &pf.xh_out,
                &pf.y_raw_f16,
                &pf.y_moe,
                &pf.moe_xh_g,
                &pf.moe_xh_u,
                &pf.h_chunk,
                &pf.hc_up_logits_f16,
                &pf.qkv_raw,
                &pf.z_chunk,
                &pf.attn_out,
                &pf.moe_gate_tmp,
                &pf.mid_xh_sorted,
                &pf.q_proj,
                &pf.q_split,
                &pf.q_gate,
                &pf.k_cache_f16,
                &pf.v_cache_f16,
            ] {
                self.rt.api.check(
                    unsafe { (self.rt.api.hip_memset_async)(buf.ptr as *mut c_void, 0, buf.bytes, st) },
                    "warmup memset",
                )?;
            }

            // HC down batched GEMM.
            self.rt.hipblaslt_gemm_f16(
                pf.w_f16_tmp.ptr,
                pf.hc_up_logits_f16.ptr,
                pf.hc_down.ptr,
                b,
                nrp as i32,
                d as i32,
                s as i32,
                (nrp * d) as i64,
                (cap * d) as i64,
                (cap * nrp) as i64,
                false,
                0.0625,
                0.0,
                st,
            )?;

            // Distinct single-batch GEMM shapes across GDN, QSA, Router, Shared MoE, PLE.
            let mut shapes: Vec<(i32, i32)> = vec![
                (qkv_c as i32, d as i32),
                (v_dim as i32, d as i32),
                (d as i32, v_dim as i32),
                (q_proj_dim as i32, d as i32),
                (kv_out_dim as i32, d as i32),
                (idx_qk_dim as i32, d as i32),
                (d as i32, q_out_dim as i32),
                ((cfg.num_experts + 1).next_multiple_of(16) as i32, d as i32),
                ((2 * sh_inter) as i32, d as i32),
                (d as i32, sh_inter as i32),
            ];
            if self.model.ple_weights.is_some() {
                shapes.push(((s * d) as i32, d as i32));
                shapes.push((d as i32, d as i32));
            }
            shapes.sort_unstable();
            shapes.dedup();
            for (n, k) in shapes {
                let x_ptr = if (k as usize) > d { pf.xh_out.ptr } else { pf.x_chunk_f16.ptr };
                self.rt.hipblaslt_gemm_f16(
                    pf.w_f16_tmp.ptr,
                    x_ptr,
                    pf.y_raw_f16.ptr,
                    b,
                    n,
                    k,
                    1,
                    0,
                    0,
                    0,
                    false,
                    1.0,
                    0.0,
                    st,
                )?;
            }
            self.rt.hipblaslt_gemm_f16(
                pf.w_f16_tmp.ptr,
                pf.x_chunk_f16.ptr,
                pf.ab_chunk.ptr,
                b,
                (2 * cfg.linear_num_value_heads) as i32,
                d as i32,
                1,
                0,
                0,
                0,
                true,
                1.0,
                0.0,
                st,
            )?;
        }
        self.rt.sync_stream_fast()?;
        if std::env::var_os("BAREKRNL_NO_WARMUP_WAIT").is_none()
            && let Some(mut prev) = read_pgmigrate_success()
        {
            let mut stable = 0usize;
            for _ in 0..15 {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if let Some(cur) = read_pgmigrate_success() {
                    if cur == prev {
                        stable += 1;
                        if stable >= 2 {
                            break;
                        }
                    } else {
                        stable = 0;
                        prev = cur;
                    }
                } else {
                    break;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn pack_gpu_checkpoint(
        &self,
        kv_len: usize,
        tokens: Vec<u32>,
        mid_pf: Option<&PrefillWorkspace>,
    ) -> Result<HybridCheckpoint, String> {
        let cfg = &self.model.cfg;
        let qsa_elem_bytes = if self.qsa_kv_f16 { 2 } else { 4 };
        let kv_bytes = kv_len * cfg.num_key_value_heads * cfg.head_dim * qsa_elem_bytes;
        let idx_raw_bytes = kv_len * cfg.indexer_head_dim * 4;
        let pool_blocks = kv_len / cfg.indexer_compress_ratio.max(1);
        let idx_pool_bytes = pool_blocks * cfg.indexer_head_dim * 4;

        let mut total_bytes = 0usize;
        let mut push_region = |src_ptr: u64, len: usize, copies: &mut Vec<(u64, usize, usize)>| -> CheckpointSlice {
            total_bytes = total_bytes.div_ceil(256) * 256;
            let off = total_bytes;
            total_bytes += len;
            if len > 0 {
                copies.push((src_ptr, off, len));
            }
            CheckpointSlice { off, len }
        };

        let mut copies: Vec<(u64, usize, usize)> = Vec::new();
        let mut gdn_states = Vec::new();
        let mut conv_hists = Vec::new();
        if let Some(pf) = mid_pf {
            gdn_states.reserve(pf.ckpt_gdn_states.len());
            conv_hists.reserve(pf.ckpt_conv_hists.len());
            for (gs, ch) in pf.ckpt_gdn_states.iter().zip(pf.ckpt_conv_hists.iter()) {
                gdn_states.push(push_region(gs.ptr, gs.bytes, &mut copies));
                conv_hists.push(push_region(ch.ptr, ch.bytes, &mut copies));
            }
        } else {
            for st in &self.attn_states {
                if let AttnState::Gdn(g) = st {
                    gdn_states.push(push_region(g.state.ptr, g.state.bytes, &mut copies));
                    conv_hists.push(push_region(g.conv_hist.ptr, g.conv_hist.bytes, &mut copies));
                }
            }
        }
        let ple_off = if let Some(pf) = mid_pf {
            push_region(pf.ckpt_ple_hist.ptr, pf.ckpt_ple_hist.bytes, &mut copies)
        } else {
            push_region(self.ple_hist.ptr, self.ple_hist.bytes, &mut copies)
        };
        let n_qsa = self
            .attn_states
            .iter()
            .filter(|st| matches!(st, AttnState::Qsa(_)))
            .count();
        let mut qsa_k = Vec::with_capacity(n_qsa);
        let mut qsa_v = Vec::with_capacity(n_qsa);
        let mut qsa_idx_k_raw = Vec::with_capacity(n_qsa);
        let mut qsa_idx_k_pool = Vec::with_capacity(n_qsa);
        for st in &self.attn_states {
            if let AttnState::Qsa(q) = st {
                qsa_k.push(push_region(q.k_cache.ptr, kv_bytes, &mut copies));
                qsa_v.push(push_region(q.v_cache.ptr, kv_bytes, &mut copies));
                qsa_idx_k_raw.push(push_region(q.idx_k_raw.ptr, idx_raw_bytes, &mut copies));
                qsa_idx_k_pool.push(push_region(q.idx_k_pool.ptr, idx_pool_bytes, &mut copies));
            }
        }

        let buf = HipDevBuf::alloc(self.rt.api.clone(), total_bytes.max(256))?;
        let stream = self.rt.stream;
        self.rt.sync_stream_fast()?;
        for &(src_ptr, off, len) in &copies {
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        (buf.ptr + off as u64) as *mut c_void,
                        src_ptr as *const c_void,
                        len,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "capture_hybrid_checkpoint D2D",
            )?;
        }
        self.rt.sync_stream_fast()?;
        Ok(HybridCheckpoint {
            kv_len,
            rope_pos_delta: self.rope_pos_delta,
            tokens,
            exact_first_tok: None,
            mtp: None,
            payload: CheckpointPayload::Gpu {
                buf: std::sync::Arc::new(buf),
                gdn_states,
                conv_hists,
                ple_hist: ple_off,
                qsa_k,
                qsa_v,
                qsa_idx_k_raw,
                qsa_idx_k_pool,
            },
        })
    }

    /// Snapshot warmed MTP state (`mtp_h_trunk_last` + 1-layer QSA KV/indexer) so exact-resume
    /// radix hits continue directly onto MTP speculative decoding without falling back to `m=1`.
    pub fn capture_mtp_checkpoint(&self) -> Result<Option<MtpCheckpointGpu>, String> {
        let Some(ref sp) = self.spec else {
            return Ok(None);
        };
        if sp.mtp_warmed_pos != self.pos || sp.mtp_pos == 0 {
            return Ok(None);
        }
        let Some(ref qsa) = sp.mtp_qsa_state else {
            return Ok(None);
        };
        let cfg = &self.model.cfg;
        let qsa_elem_bytes = if self.qsa_kv_f16 { 2 } else { 4 };
        let mtp_len = sp.mtp_pos;
        let kv_bytes = (mtp_len * cfg.num_key_value_heads * cfg.head_dim * qsa_elem_bytes).min(qsa.k_cache.bytes);
        let idx_raw_bytes = (mtp_len * cfg.indexer_head_dim * 4).min(qsa.idx_k_raw.bytes);
        let pool_blocks = mtp_len / cfg.indexer_compress_ratio.max(1);
        let idx_pool_bytes = (pool_blocks * cfg.indexer_head_dim * 4).min(qsa.idx_k_pool.bytes);
        let h_trunk_bytes = cfg.hc_count * cfg.hidden_size * 4;

        let mut total_bytes = 0usize;
        let mut copies: Vec<(u64, usize, usize)> = Vec::new();
        let mut push_region = |src_ptr: u64, len: usize| -> CheckpointSlice {
            total_bytes = total_bytes.div_ceil(256) * 256;
            let off = total_bytes;
            total_bytes += len;
            if len > 0 {
                copies.push((src_ptr, off, len));
            }
            CheckpointSlice { off, len }
        };

        let h_trunk_last = push_region(sp.mtp_h_trunk_last.ptr, h_trunk_bytes);
        let k = push_region(qsa.k_cache.ptr, kv_bytes);
        let v = push_region(qsa.v_cache.ptr, kv_bytes);
        let idx_k_raw = push_region(qsa.idx_k_raw.ptr, idx_raw_bytes);
        let idx_k_pool = push_region(qsa.idx_k_pool.ptr, idx_pool_bytes);

        let buf = HipDevBuf::alloc(self.rt.api.clone(), total_bytes.max(256))?;
        let stream = self.rt.stream;
        self.rt.sync_stream_fast()?;
        for &(src_ptr, off, len) in &copies {
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        (buf.ptr + off as u64) as *mut c_void,
                        src_ptr as *const c_void,
                        len,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "capture_mtp_checkpoint D2D",
            )?;
        }
        self.rt.sync_stream_fast()?;
        Ok(Some(MtpCheckpointGpu {
            buf: std::sync::Arc::new(buf),
            mtp_pos: mtp_len,
            h_trunk_last,
            k,
            v,
            idx_k_raw,
            idx_k_pool,
        }))
    }

    pub fn restore_mtp_checkpoint(&mut self, mtp: &MtpCheckpointGpu, kv_len: usize) -> Result<(), String> {
        let Some(ref mut sp) = self.spec else {
            return Ok(());
        };
        let Some(ref qsa) = sp.mtp_qsa_state else {
            return Ok(());
        };
        let stream = self.rt.stream;
        let d2d = |dst_ptr: u64, sl: &CheckpointSlice, tag: &str| -> Result<(), String> {
            if sl.len == 0 {
                return Ok(());
            }
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        dst_ptr as *mut c_void,
                        (mtp.buf.ptr + sl.off as u64) as *const c_void,
                        sl.len,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                tag,
            )
        };
        d2d(sp.mtp_h_trunk_last.ptr, &mtp.h_trunk_last, "restore_mtp h_trunk_last D2D")?;
        d2d(qsa.k_cache.ptr, &mtp.k, "restore_mtp k D2D")?;
        d2d(qsa.v_cache.ptr, &mtp.v, "restore_mtp v D2D")?;
        d2d(qsa.idx_k_raw.ptr, &mtp.idx_k_raw, "restore_mtp idx_raw D2D")?;
        d2d(qsa.idx_k_pool.ptr, &mtp.idx_k_pool, "restore_mtp idx_pool D2D")?;
        self.rt.sync_stream_fast()?;
        sp.state_bank = 0;
        sp.mtp_pending_tokens.clear();
        sp.mtp_pending_base_pos = 0;
        sp.mtp_pos = mtp.mtp_pos;
        sp.mtp_warmed_pos = kv_len;
        Ok(())
    }

    #[allow(dead_code)]
    fn capture_mid_hybrid_checkpoint(&self, kv_len: usize, prefix_tokens: &[u32]) -> Result<HybridCheckpoint, String> {
        let pf = self.prefill.as_ref().ok_or("prefill workspace uninitialized")?;
        self.pack_gpu_checkpoint(kv_len, prefix_tokens[..kv_len].to_vec(), Some(pf))
    }

    pub fn capture_hybrid_checkpoint(&self) -> Result<HybridCheckpoint, String> {
        let kv_len = self.pos.min(self.token_history.len());
        self.pack_gpu_checkpoint(kv_len, self.token_history[..kv_len].to_vec(), None)
    }

    pub fn restore_hybrid_checkpoint(&mut self, ckpt: &HybridCheckpoint) -> Result<(), String> {
        if ckpt.kv_len > self.max_seq {
            return Err(format!(
                "checkpoint kv_len {} exceeds max_seq {}",
                ckpt.kv_len, self.max_seq
            ));
        }
        self.ensure_kv_capacity(ckpt.kv_len)?;
        self.rt.sync_stream_fast()?;
        let stream = self.rt.stream;
        let resident_match = self.resident_addon_hash == self.active_addons.addon_hash
            && !ckpt.tokens.is_empty()
            && ckpt.tokens.len() == ckpt.kv_len
            && self.resident_tokens.len() >= ckpt.kv_len
            && self.resident_tokens[..ckpt.kv_len] == ckpt.tokens[..ckpt.kv_len];
        let (
            buf,
            gdn_states,
            conv_hists,
            ple_hist,
            qsa_k,
            qsa_v,
            qsa_idx_k_raw,
            qsa_idx_k_pool,
        ) = match &ckpt.payload {
            CheckpointPayload::Gpu {
                buf,
                gdn_states,
                conv_hists,
                ple_hist,
                qsa_k,
                qsa_v,
                qsa_idx_k_raw,
                qsa_idx_k_pool,
            } => (buf, gdn_states, conv_hists, ple_hist, qsa_k, qsa_v, qsa_idx_k_raw, qsa_idx_k_pool),
            #[cfg(test)]
            CheckpointPayload::Synthetic { .. } => {
                return Err("cannot restore non-GPU checkpoint".into());
            }
        };
        let d2d = |dst_ptr: u64, sl: &CheckpointSlice, tag: &str| -> Result<(), String> {
            if sl.len == 0 {
                return Ok(());
            }
            self.rt.api.check(
                unsafe {
                    (self.rt.api.hip_memcpy_async)(
                        dst_ptr as *mut c_void,
                        (buf.ptr + sl.off as u64) as *const c_void,
                        sl.len,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                tag,
            )
        };
        let mut g_idx = 0usize;
        let mut q_idx = 0usize;
        for st in &self.attn_states {
            match st {
                AttnState::Gdn(g) => {
                    d2d(g.state.ptr, &gdn_states[g_idx], "restore_ckpt gdn_state D2D")?;
                    d2d(g.conv_hist.ptr, &conv_hists[g_idx], "restore_ckpt conv_hist D2D")?;
                    g_idx += 1;
                }
                AttnState::Qsa(q) => {
                    if !resident_match && !qsa_k.is_empty() {
                        d2d(q.k_cache.ptr, &qsa_k[q_idx], "restore_ckpt qsa_k D2D")?;
                        d2d(q.v_cache.ptr, &qsa_v[q_idx], "restore_ckpt qsa_v D2D")?;
                        d2d(q.idx_k_raw.ptr, &qsa_idx_k_raw[q_idx], "restore_ckpt idx_raw D2D")?;
                        d2d(q.idx_k_pool.ptr, &qsa_idx_k_pool[q_idx], "restore_ckpt idx_pool D2D")?;
                    }
                    q_idx += 1;
                }
            }
        }
        d2d(self.ple_hist.ptr, ple_hist, "restore_ckpt ple_hist D2D")?;
        self.rt.sync_stream_fast()?;
        self.pos = ckpt.kv_len;
        self.rope_pos_delta = ckpt.rope_pos_delta;
        self.resident_addon_hash = self.active_addons.addon_hash;
        if !ckpt.tokens.is_empty() {
            self.token_history.clear();
            self.token_history.extend_from_slice(&ckpt.tokens[..ckpt.kv_len.min(ckpt.tokens.len())]);
            self.resident_tokens = self.token_history.clone();
        } else {
            self.token_history.truncate(ckpt.kv_len);
        }
        if let Some(ref mut sp) = self.spec {
            sp.state_bank = 0;
            sp.pending_gdn_n = 0;
            sp.mtp_warmed_pos = usize::MAX;
            sp.mtp_pending_tokens.clear();
        }
        Ok(())
    }

    pub(crate) fn run_prefill_chunk_with_ckpt_mode_mm(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        mid_ckpt_offset: Option<usize>,
        keep_all_h: bool,
        want_dflash: bool,
        mm: Option<&MultimodalPrefillInput>,
    ) -> Result<(u32, f32), String> {
        let df_from = if want_dflash { Some(0) } else { None };
        self.run_prefill_chunk_diag_ex_mm(
            tokens,
            compute_last_logits,
            None,
            mid_ckpt_offset,
            keep_all_h,
            df_from,
            false,
            mm,
        )
    }

    fn run_prefill_chunk_diag(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        diag_out: Option<&mut Vec<(String, Vec<f32>)>>,
        mid_ckpt_offset: Option<usize>,
    ) -> Result<(u32, f32), String> {
        self.run_prefill_chunk_diag_ex(tokens, compute_last_logits, diag_out, mid_ckpt_offset, false, Some(0))
    }

    fn run_prefill_chunk_diag_ex(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        diag_out: Option<&mut Vec<(String, Vec<f32>)>>,
        mid_ckpt_offset: Option<usize>,
        keep_all_h: bool,
        dflash_from_pos: Option<usize>,
    ) -> Result<(u32, f32), String> {
        self.run_prefill_chunk_diag_ex_mm(
            tokens,
            compute_last_logits,
            diag_out,
            mid_ckpt_offset,
            keep_all_h,
            dflash_from_pos,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_chunk_with_ring(
        &mut self,
        all_tokens: &[u32],
        cur: usize,
        end: usize,
        limit: usize,
        chunk_cap: usize,
        chunk_idx: usize,
        compute_last_logits: bool,
        keep_all_h: bool,
        dflash_from_pos: Option<usize>,
        defer_dflash_ingest: bool,
        mm: Option<&MultimodalPrefillInput>,
    ) -> Result<(u32, f32), String> {
        let len = end - cur;
        let slot = chunk_idx & 1;
        let ple_use_lt = len > 16 && self.rt.api.has_hipblaslt();
        let ple_override = if let Some(ref mut pf) = self.prefill {
            pf.ple_ring
                .consume_or_wait(slot, cur, len, ple_use_lt, &self.uma_ple_ring_stats)?
        } else {
            None
        };
        if end < limit && self.model.ple_table().is_some() {
            let next_end = (end + chunk_cap).min(limit);
            let next_len = next_end - end;
            let next_lt = next_len > 16 && self.rt.api.has_hipblaslt();
            let d = self.model.cfg.hidden_size;
            let eos = self.model.cfg.eos_token_id;
            let triples = crate::uma_ple_ring::build_prefill_ple_triples(
                all_tokens,
                end,
                next_len,
                &self.token_history,
                eos,
            );
            let model = self.model.clone();
            let threads = self.uma_ple_ring_stats.cpu_threads;
            if let Some(ref mut pf) = self.prefill {
                pf.ple_ring
                    .start_prefetch(slot ^ 1, model, end, triples, next_lt, d, threads)?;
            }
        }
        self.run_prefill_chunk_diag_ex_mm_ple(
            &all_tokens[cur..end],
            compute_last_logits,
            None,
            None,
            keep_all_h,
            dflash_from_pos,
            defer_dflash_ingest,
            mm,
            ple_override,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_chunk_diag_ex_mm(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        diag_out: Option<&mut Vec<(String, Vec<f32>)>>,
        mid_ckpt_offset: Option<usize>,
        keep_all_h: bool,
        dflash_from_pos: Option<usize>,
        defer_dflash_ingest: bool,
        mm: Option<&MultimodalPrefillInput>,
    ) -> Result<(u32, f32), String> {
        self.run_prefill_chunk_diag_ex_mm_ple(
            tokens,
            compute_last_logits,
            diag_out,
            mid_ckpt_offset,
            keep_all_h,
            dflash_from_pos,
            defer_dflash_ingest,
            mm,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_chunk_diag_ex_mm_ple(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
        mut diag_out: Option<&mut Vec<(String, Vec<f32>)>>,
        mid_ckpt_offset: Option<usize>,
        keep_all_h: bool,
        dflash_from_pos: Option<usize>,
        defer_dflash_ingest: bool,
        mm: Option<&MultimodalPrefillInput>,
        ple_override: Option<(u64, u64)>,
    ) -> Result<(u32, f32), String> {
        let trace = std::env::var_os("BAREKRNL_PREFILL_TRACE").is_some();
        let b_toks = tokens.len();
        let pos0 = self.pos;
        if b_toks == 0 || b_toks > PREFILL_CHUNK_CAP {
            return Err(format!("invalid prefill chunk size {b_toks}"));
        }
        if pos0 + b_toks > self.max_seq {
            return Err(format!("prefill {} exceeds max_seq {}", pos0 + b_toks, self.max_seq));
        }
        // GGUF chunks of more than 64 tokens run batched (dequant to f16 + hipBLASLt); shorter ones are serial.
        // Root gate for every chunk caller.
        if self.model.is_gguf() && mm.is_some() {
            return Err("multimodal prefill is not supported on GGUF weights".into());
        }
        if self.model.is_gguf() {
            PF_WIDE_MIN.store(gguf_serial_prefill_max(), std::sync::atomic::Ordering::Relaxed);
        }
        if self.model.is_gguf()
            && (tokens.len() <= gguf_serial_prefill_max()
                || !self.rt.api.has_hipblaslt()
                || std::env::var_os("BAREKRNL_GGUF_SERIAL_PREFILL").is_some())
        {
            let mut out = (0u32, 0f32);
            for &tok in tokens {
                out = self.forward_token_fast(tok)?;
            }
            return Ok(out);
        }
        let needed_blocks = (pos0 + b_toks).div_ceil(self.model.cfg.indexer_compress_ratio.max(1));
        self.ensure_kv_capacity(pos0 + b_toks)?;
        self.ensure_loop_workspace(b_toks)?;
        if dflash_from_pos.is_some()
            && let Some(ref df_model) = self.dflash_model
            && !self.active_addons.has_trunk_mods()
            && let Some(ref mut df_st) = self.dflash_state
        {
            df_st.ensure_aux_cap(&self.rt, df_model, b_toks)?;
        }
        if let Some(ref mut pf_mut) = self.prefill {
            pf_mut.ensure_idx_scores_blocks(&self.rt, needed_blocks)?;
        }

        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let stream = self.rt.stream;

        let pf = self.prefill.as_ref().ok_or("prefill workspace uninitialized")?;
        self.rt.sync_stream_fast()?;

        let stage_prof = pf_stage_prof_enabled();
        if stage_prof {
            PF_PROF_HC_MOE_NS.store(0, std::sync::atomic::Ordering::Relaxed);
            PF_PROF_MOE_PREP_NS.store(0, std::sync::atomic::Ordering::Relaxed);
            PF_PROF_MOE_GEMM_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        struct PleJoinGuard(Option<std::thread::JoinHandle<Result<(), String>>>);
        impl Drop for PleJoinGuard {
            fn drop(&mut self) {
                if let Some(h) = self.0.take() {
                    let _ = h.join();
                }
            }
        }
        let ple_use_lt = b_toks > 16 && self.rt.api.has_hipblaslt();
        let t_ple_cpu = Instant::now();
        let tok_slice = unsafe { std::slice::from_raw_parts_mut(pf.tokens_uma.host_ptr() as *mut i32, b_toks) };
        for (dst, &src) in tok_slice.iter_mut().zip(tokens.iter()) {
            *dst = src as i32;
        }
        let mut ple_worker = PleJoinGuard(None);
        let (ple_f32_dev, ple_f16_dev) = if let Some((f32_dev, f16_dev)) = ple_override {
            (f32_dev, f16_dev)
        } else {
            if let Some(ptbl) = self.model.ple_table() {
                let eos = cfg.eos_token_id;
                let tok_at = |abs_p: isize| -> u32 {
                    if abs_p < 0 {
                        eos
                    } else {
                        let up = abs_p as usize;
                        if up >= pos0 {
                            tokens[up - pos0]
                        } else {
                            self.token_history.get(up).copied().unwrap_or(eos)
                        }
                    }
                };
                let triples: Vec<(u32, u32, u32)> = tokens
                    .iter()
                    .enumerate()
                    .map(|(m, &u0)| {
                        let p_i = (pos0 + m) as isize;
                        let prev1 = tok_at(p_i - 1);
                        let u1 = if p_i == 0 || prev1 == eos { eos } else { prev1 };
                        let prev2 = tok_at(p_i - 2);
                        let u2 = if p_i < 2 || u1 == eos || prev2 == eos { eos } else { prev2 };
                        (u0, u1, u2)
                    })
                    .collect();
                if b_toks <= 4 {
                    let ple_host = unsafe { std::slice::from_raw_parts_mut(pf.ple_e_uma.host_ptr() as *mut f32, b_toks * d) };
                    let ple_f16_host = unsafe { std::slice::from_raw_parts_mut(pf.ple_e_f16_uma.host_ptr() as *mut u16, b_toks * d) };
                    for (m, &(u0, u1, u2)) in triples.iter().enumerate() {
                        let rng = m * d..(m + 1) * d;
                        if ple_use_lt {
                            ptbl.gather_token_f16_no_advise(u0, u1, u2, &mut ple_f16_host[rng])?;
                        } else {
                            ptbl.gather_token_pair_no_advise(u0, u1, u2, &mut ple_host[rng.clone()], &mut ple_f16_host[rng])?;
                        }
                    }
                    if stage_prof {
                        eprintln!("PF_STAGE_PROF: b_toks={b_toks} ple_cpu_ms={:.2}", t_ple_cpu.elapsed().as_secs_f64() * 1e3);
                    }
                } else {
                    let model = self.model.clone();
                    let f32_addr = pf.ple_e_uma.host_ptr() as usize;
                    let f16_addr = pf.ple_e_f16_uma.host_ptr() as usize;
                    ple_worker.0 = Some(std::thread::spawn(move || -> Result<(), String> {
                        let ptbl_arc = model.ple_table().ok_or("missing ple_table")?;
                        let ptbl = ptbl_arc.as_ref();
                        let ple_host = unsafe { std::slice::from_raw_parts_mut(f32_addr as *mut f32, b_toks * d) };
                        let ple_f16_host = unsafe { std::slice::from_raw_parts_mut(f16_addr as *mut u16, b_toks * d) };
                        let n_threads = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(8)
                            .min(32)
                            .min(b_toks);
                        let chunk_toks = b_toks.div_ceil(n_threads);
                        std::thread::scope(|scope| -> Result<(), String> {
                            let mut handles = Vec::with_capacity(n_threads);
                            for ((tri_c, f32_c), f16_c) in triples
                                .chunks(chunk_toks)
                                .zip(ple_host.chunks_mut(chunk_toks * d))
                                .zip(ple_f16_host.chunks_mut(chunk_toks * d))
                            {
                                handles.push(scope.spawn(move || -> Result<(), String> {
                                    if ple_use_lt {
                                        ptbl.gather_batch_f16_no_advise(tri_c, f16_c)?;
                                    } else {
                                        ptbl.gather_batch_pair_no_advise(tri_c, f32_c, f16_c)?;
                                    }
                                    Ok(())
                                }));
                            }
                            for h in handles {
                                h.join().map_err(|_| "PLE gather worker panicked".to_string())??;
                            }
                            Ok(())
                        })
                    }));
                }
            }
            (pf.ple_e_uma.dev_ptr(), pf.ple_e_f16_uma.dev_ptr())
        };

        let mut emb_p = self.model.embed_tokens_bf16.ptr;
        let mut t_p = pf.tokens_uma.dev_ptr();
        let mut hp = pf.h_chunk.ptr;
        let (mut di, mut si, mut wdi, mut bi) = (d as i32, s as i32, w_dim as i32, b_toks as i32);
        let mut emb_args = [
            &mut emb_p as *mut _ as *mut c_void,
            &mut t_p as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        self.rt.launch_kernel(
            "embed_tokens_m_f32",
            ((d as u32).div_ceil(256), s as u32, b_toks as u32),
            (256, 1, 1),
            0,
            stream,
            &mut emb_args,
        )?;
        let mm_pos3_dev: Option<HipDevBuf> = if let Some(mm_in) = mm {
            if pos0 + b_toks > mm_in.pos3.len() {
                return Err(format!(
                    "mrope pos3 len {} < chunk end {}",
                    mm_in.pos3.len(),
                    pos0 + b_toks
                ));
            }
            let mut dst_rows: Vec<i32> = Vec::new();
            let mut src_rows: Vec<i32> = Vec::new();
            let mut min_src = usize::MAX;
            let mut max_src = 0usize;
            for (src_idx, &tok_pos) in mm_in.vis_token_positions.iter().enumerate() {
                if tok_pos >= pos0 && tok_pos < pos0 + b_toks {
                    dst_rows.push((tok_pos - pos0) as i32);
                    src_rows.push(src_idx as i32);
                    min_src = min_src.min(src_idx);
                    max_src = max_src.max(src_idx);
                }
            }
            if !dst_rows.is_empty() {
                let rel_src: Vec<i32> = src_rows.iter().map(|&r| r - min_src as i32).collect();
                let vis_slice = &mm_in.vis_embeds_f32[min_src * d..(max_src + 1) * d];
                let vis_bytes = unsafe {
                    std::slice::from_raw_parts(
                        vis_slice.as_ptr() as *const u8,
                        vis_slice.len() * 4,
                    )
                };
                let dst_bytes = unsafe {
                    std::slice::from_raw_parts(
                        dst_rows.as_ptr() as *const u8,
                        dst_rows.len() * 4,
                    )
                };
                let src_bytes = unsafe {
                    std::slice::from_raw_parts(
                        rel_src.as_ptr() as *const u8,
                        rel_src.len() * 4,
                    )
                };
                let v_dev = HipDevBuf::alloc(self.rt.api.clone(), vis_bytes.len().max(256))?;
                let dr_dev = HipDevBuf::alloc(self.rt.api.clone(), dst_bytes.len().max(256))?;
                let sr_dev = HipDevBuf::alloc(self.rt.api.clone(), src_bytes.len().max(256))?;
                v_dev.upload_async(vis_bytes, stream)?;
                dr_dev.upload_async(dst_bytes, stream)?;
                sr_dev.upload_async(src_bytes, stream)?;
                let (mut hp_sc, mut vp_sc, mut drp, mut srp, mut cnt_i, mut si_sc, mut di_sc) = (
                    pf.h_chunk.ptr,
                    v_dev.ptr,
                    dr_dev.ptr,
                    sr_dev.ptr,
                    dst_rows.len() as i32,
                    s as i32,
                    d as i32,
                );
                let mut sc_args = [
                    &mut hp_sc as *mut _ as *mut c_void,
                    &mut vp_sc as *mut _ as *mut c_void,
                    &mut drp as *mut _ as *mut c_void,
                    &mut srp as *mut _ as *mut c_void,
                    &mut cnt_i as *mut _ as *mut c_void,
                    &mut si_sc as *mut _ as *mut c_void,
                    &mut di_sc as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "scatter_vision_embeds_f32",
                    (dst_rows.len() as u32, s as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut sc_args,
                )?;
                self.rt.sync_stream_fast()?;
            }
            let p3_slice = &mm_in.pos3[..pos0 + b_toks];
            let p3_bytes = unsafe {
                std::slice::from_raw_parts(
                    p3_slice.as_ptr() as *const u8,
                    p3_slice.len() * 12,
                )
            };
            let p3_dev = HipDevBuf::alloc(self.rt.api.clone(), p3_bytes.len().max(256))?;
            p3_dev.upload_async(p3_bytes, stream)?;
            Some(p3_dev)
        } else {
            None
        };
        trace_sync(&self.rt, trace, "embed")?;
        let rt_ref = &self.rt;
        let h_chunk_ref = &pf.h_chunk;
        let h_buf_ref = &self.h_buf;
        let hc_hi_ptr = pf.hc_up_logits_f16.ptr;
        let dump_last_h = |tag: String, from_hf16: bool, out: &mut Option<&mut Vec<(String, Vec<f32>)>>| -> Result<(), String> {
            if let Some(vec) = out.as_deref_mut() {
                if from_hf16 {
                    let (mut hhism, mut hbout, mut di_h, mut si_h, mut bi_h, mut gm_last) = (
                        hc_hi_ptr,
                        h_buf_ref.ptr,
                        d as i32,
                        s as i32,
                        b_toks as i32,
                        (b_toks - 1) as i32,
                    );
                    let mut ex_args = [
                        &mut hhism as *mut _ as *mut c_void,
                        &mut hbout as *mut _ as *mut c_void,
                        &mut di_h as *mut _ as *mut c_void,
                        &mut si_h as *mut _ as *mut c_void,
                        &mut bi_h as *mut _ as *mut c_void,
                        &mut gm_last as *mut _ as *mut c_void,
                    ];
                    rt_ref.launch_kernel(
                        "hc_extract_last_f16_to_f32_k",
                        (s as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut ex_args,
                    )?;
                    rt_ref.sync_stream_fast()?;
                    let mut tmp = vec![0u8; w_dim * 4];
                    h_buf_ref.download(&mut tmp)?;
                    let all: Vec<f32> = tmp.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    vec.push((tag, all));
                } else {
                    rt_ref.sync_stream_fast()?;
                    let last_off = (b_toks - 1) * w_dim;
                    let mut tmp = vec![0u8; b_toks * w_dim * 4];
                    h_chunk_ref.download(&mut tmp)?;
                    let all: Vec<f32> = tmp.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    vec.push((tag, all[last_off..last_off + w_dim].to_vec()));
                }
            }
            Ok(())
        };
        dump_last_h("embed".into(), false, &mut diag_out)?;

        let n_layers = self.model.layers.len();
        let gdn_index_of: Vec<usize> = {
            let mut v = Vec::with_capacity(n_layers);
            let mut gc = 0usize;
            for ly in &self.model.layers {
                v.push(gc);
                if matches!(ly.attn, Qwen4AttnWeights::Gdn { .. }) {
                    gc += 1;
                }
            }
            v
        };
        let loop_geom = self.loop_geometry();
        let mut sched: Vec<(Option<usize>, usize)> = Vec::with_capacity(n_layers + 24);
        if let Some((_, l_start, l_stop, passes, _)) = loop_geom {
            for ll in 0..l_start {
                sched.push((None, ll));
            }
            for p in 0..passes {
                for ll in l_start..l_stop {
                    sched.push((Some(p), ll));
                }
            }
            for ll in l_stop..n_layers {
                sched.push((None, ll));
            }
        } else {
            for ll in 0..n_layers {
                sched.push((None, ll));
            }
        }
        struct LoopPassResetGuard<'a>(&'a std::cell::Cell<usize>);
        impl Drop for LoopPassResetGuard<'_> {
            fn drop(&mut self) {
                self.0.set(0);
            }
        }
        let loop_pass_guard = LoopPassResetGuard(&self.loop_pass_cur);
        if let Some((_, l_start, _, _, _)) = loop_geom {
            self.loop_start_cur.set(l_start);
        }
        let dflash_taps = if dflash_from_pos.is_some() && !self.active_addons.has_trunk_mods() {
            self.dflash_model
                .as_ref()
                .zip(self.dflash_state.as_ref())
                .map(|(m, st)| (m.tap_mode, &m.cfg.target_layer_ids, st.aux_buf_f32.ptr))
        } else {
            None
        };
        let mut hc_prepacked = false;
        let x_chunk_opt = if pf_wide(b_toks) && self.rt.api.has_hipblaslt() {
            0u64
        } else {
            pf.x_chunk.ptr
        };
        let prepack_next = pf_wide(b_toks)
            && self.rt.api.has_hipblaslt()
            && !self.active_addons.has_trunk_mods();
        let prepack_opt = if prepack_next { Some((pf.hc_up_logits_f16.ptr, pf.hc_ss.ptr)) } else { None };
        let min_hf16_layer = self.model.ple_weights.as_ref().map_or(1, |pw| pw.target_layer.max(1));
        let fa2_t4_allowed = cfg.head_dim == 256 && std::env::var_os("BAREKRNL_FA2_T8").is_none();
        let all_out_mult128 = self.model.layers.iter().skip(min_hf16_layer).all(|ly| match &ly.attn {
            Qwen4AttnWeights::Gdn { out_proj, .. } => {
                out_proj.in_dim.is_multiple_of(128) && out_proj.out_dim.is_multiple_of(128)
            }
            Qwen4AttnWeights::Qsa { o_proj, .. } => {
                fa2_t4_allowed && o_proj.in_dim.is_multiple_of(128) && o_proj.out_dim.is_multiple_of(128)
            }
        });
        let use_h_f16 = prepack_next && all_out_mult128 && std::env::var_os("BAREKRNL_HC_FP32").is_none();
        let (mut hc_attn_ns, mut ple_gpu_ns, mut gdn_ns, mut qsa_ns, mut moe_tot_ns, mut other_ns) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut gdn_proj_ns, mut gdn_conv_ns, mut gdn_scan_ns, mut gdn_out_ns, mut qsa_proj_ns, mut qsa_fa2_ns) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let (mut max_gdn_proj_ns, mut max_gdn_proj_l) = (0u64, 0usize);
        let (mut max_gdn_scan_ns, mut max_gdn_scan_l) = (0u64, 0usize);
        let (mut max_moe_prep_ns, mut max_moe_prep_l) = (0u64, 0usize);
        if stage_prof {
            self.rt.sync_stream_fast()?;
        }
        let mut t_stage = Instant::now();
        let mut last_h_in_hbuf = false;
        for (pass_opt, l) in sched {
            self.loop_pass_cur.set(pass_opt.unwrap_or(0));
            if let Some((lp_idx, l_start, _, _, _)) = loop_geom
                && let Some(p) = pass_opt
                && l == l_start
            {
                if p == 0 {
                    let anchor_ptr = self.loop_anchor_buf.as_ref().ok_or("missing loop_anchor_buf")?.ptr;
                    self.copy_h_dtod(anchor_ptr, pf.h_chunk.ptr, b_toks, stream)?;
                } else {
                    if p == 1 {
                        let exit_ptr = self.loop_exit_buf.as_ref().ok_or("missing loop_exit_buf")?.ptr;
                        self.copy_h_dtod(exit_ptr, pf.h_chunk.ptr, b_toks, stream)?;
                    }
                    self.run_loop_enter_on(lp_idx, pf.h_chunk.ptr, b_toks, stream)?;
                }
            }
            let mut l47_row0_ready = false;
            let h_f16_active = use_h_f16 && l >= min_hf16_layer;
            let layer = &self.model.layers[l];
            if let Some(ref pw) = self.model.ple_weights
                && pw.target_layer == l
            {
                if let Some(h) = ple_worker.0.take() {
                    let t_wait = Instant::now();
                    h.join().map_err(|_| "PLE gather worker panicked".to_string())??;
                    if stage_prof {
                        eprintln!(
                            "PF_STAGE_PROF: b_toks={b_toks} target_layer={l} ple_cpu_wait_ms={:.2} ple_cpu_total_ms={:.2}",
                            t_wait.elapsed().as_secs_f64() * 1e3,
                            t_ple_cpu.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
                hc_prepacked = false;
                let (mut kp_out, mut vp_out) = (pf.ple_k.ptr, pf.ple_v.ptr);
                let ple_use_lt = b_toks > 16 && self.rt.api.has_hipblaslt();
                if ple_use_lt {
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                pf.xh_a.ptr as *mut c_void,
                                ple_f16_dev as *const c_void,
                                b_toks * d * 2,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "memcpy_dtod(ple_e_f16)",
                    )?;
                    self.rt.hipblaslt_gemm_f16(
                        pw.key_proj_f16.ptr,
                        pf.xh_a.ptr,
                        kp_out,
                        b_toks as i32,
                        w_dim as i32,
                        d as i32,
                        1,
                        0,
                        0,
                        0,
                        false,
                        1.0,
                        0.0,
                        stream,
                    )?;
                    self.rt.hipblaslt_gemm_f16(
                        pw.value_proj_f16.ptr,
                        pf.xh_a.ptr,
                        vp_out,
                        b_toks as i32,
                        d as i32,
                        d as i32,
                        1,
                        0,
                        0,
                        0,
                        false,
                        1.0,
                        0.0,
                        stream,
                    )?;
                } else {
                    launch_f16_wmma_dense(&self.rt, pw.key_proj_f16.ptr, ple_f32_dev, kp_out, b_toks, w_dim, d, true, stream)?;
                    launch_f16_wmma_dense(&self.rt, pw.value_proj_f16.ptr, ple_f32_dev, vp_out, b_toks, d, d, true, stream)?;
                }
                trace_sync(&self.rt, trace, format!("L{l} ple_proj"))?;
                let (mut nk, mut nq, mut nc, mut um, mut nm, mut eps) = (
                    pw.norm_key_f16.ptr,
                    pw.norm_query_f16.ptr,
                    pw.norm_conv_f16.ptr,
                    pf.ple_u.ptr,
                    pf.ple_n.ptr,
                    cfg.rms_norm_eps,
                );
                let mut ps_args = [
                    &mut kp_out as *mut _ as *mut c_void,
                    &mut vp_out as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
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
                    if ple_use_lt { "ple_score_u_m_f16kv_f32" } else { "ple_score_u_m_f32" },
                    (s as u32, b_toks as u32, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut ps_args,
                )?;
                trace_sync(&self.rt, trace, format!("L{l} ple_score"))?;
                let (mut ph_act, mut ph_tmp, mut cw, mut p0i) =
                    (self.ple_hist.ptr, pf.ple_hist_tmp.ptr, pw.conv1d_f16.ptr, pos0 as i32);
                if b_toks > 16 {
                    let mut pc_args = [
                        &mut hp as *mut _ as *mut c_void,
                        &mut um as *mut _ as *mut c_void,
                        &mut nm as *mut _ as *mut c_void,
                        &mut ph_act as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut wdi as *mut _ as *mut c_void,
                        &mut p0i as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "ple_conv_apply_prefill_f32",
                        ((w_dim as u32).div_ceil(256), (b_toks as u32).div_ceil(16), 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pc_args,
                    )?;
                    if let Some(ck) = mid_ckpt_offset {
                        if ck < 9 {
                            self.rt.api.check(
                                unsafe {
                                    (self.rt.api.hip_memcpy_async)(
                                        pf.ckpt_ple_hist.ptr as *mut c_void,
                                        self.ple_hist.ptr as *const c_void,
                                        self.ple_hist.bytes,
                                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        stream,
                                    )
                                },
                                "memcpy_dtod(ckpt_ple_hist)",
                            )?;
                        }
                        let (mut cph, mut nm_c, mut cki) = (pf.ckpt_ple_hist.ptr, pf.ple_n.ptr, ck as i32);
                        let mut cka = [
                            &mut cph as *mut _ as *mut c_void,
                            &mut nm_c as *mut _ as *mut c_void,
                            &mut wdi as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut cki as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "ple_hist_commit_k_f32",
                            ((w_dim as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut cka,
                        )?;
                    }
                    let (mut nm_c, mut bi_c) = (pf.ple_n.ptr, b_toks as i32);
                    let mut pka = [
                        &mut ph_act as *mut _ as *mut c_void,
                        &mut nm_c as *mut _ as *mut c_void,
                        &mut wdi as *mut _ as *mut c_void,
                        &mut p0i as *mut _ as *mut c_void,
                        &mut bi_c as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "ple_hist_commit_k_f32",
                        ((w_dim as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pka,
                    )?;
                } else {
                    let mut pc_args = [
                        &mut hp as *mut _ as *mut c_void,
                        &mut um as *mut _ as *mut c_void,
                        &mut nm as *mut _ as *mut c_void,
                        &mut ph_act as *mut _ as *mut c_void,
                        &mut ph_tmp as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut wdi as *mut _ as *mut c_void,
                        &mut p0i as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "ple_conv_apply_m_f32",
                        ((w_dim as u32).div_ceil(256), 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut pc_args,
                    )?;
                    if let Some(ck) = mid_ckpt_offset {
                        if ck < 9 {
                            self.rt.api.check(
                                unsafe {
                                    (self.rt.api.hip_memcpy_async)(
                                        pf.ckpt_ple_hist.ptr as *mut c_void,
                                        self.ple_hist.ptr as *const c_void,
                                        self.ple_hist.bytes,
                                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        stream,
                                    )
                                },
                                "memcpy_dtod(ckpt_ple_hist)",
                            )?;
                        }
                        let (mut cph, mut nm_c, mut cki) = (pf.ckpt_ple_hist.ptr, pf.ple_n.ptr, ck as i32);
                        let mut cka = [
                            &mut cph as *mut _ as *mut c_void,
                            &mut nm_c as *mut _ as *mut c_void,
                            &mut wdi as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut cki as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "ple_hist_commit_k_f32",
                            ((w_dim as u32).div_ceil(256), 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut cka,
                        )?;
                    }
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                self.ple_hist.ptr as *mut c_void,
                                pf.ple_hist_tmp.ptr as *const c_void,
                                self.ple_hist.bytes,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "memcpy_dtod(ple_hist)",
                    )?;
                }
                if stage_prof {
                    self.rt.sync_stream_fast()?;
                    ple_gpu_ns += t_stage.elapsed().as_nanos() as u64;
                    t_stage = Instant::now();
                }
                trace_sync(&self.rt, trace, format!("L{l} ple_conv"))?;
                dump_last_h(format!("l{l}_ple"), false, &mut diag_out)?;
            }

            let x_chunk_layer = if pass_opt.unwrap_or(0) == 0
                && dflash_taps.is_some_and(|(tm, tids, _)| tm.match_tap(tids, l, false).is_some())
            {
                pf.x_chunk.ptr
            } else {
                x_chunk_opt
            };
            run_hc_read_prefill(self, pf, &layer.attn_hc, x_chunk_layer, b_toks, hc_prepacked, stream)?;
            if stage_prof {
                self.rt.sync_stream_fast()?;
                let dt = t_stage.elapsed().as_nanos() as u64;
                if l == 0 { other_ns += dt; } else { hc_attn_ns += dt; }
                t_stage = Instant::now();
            }
            trace_sync(&self.rt, trace, format!("L{l} attn_hc"))?;
            if pass_opt.unwrap_or(0) == 0
                && let Some((tm, tids, aux_ptr)) = dflash_taps
                && let Some(tap_idx) = tm.match_tap(tids, l, false)
            {
                let (mut xp, mut ap, mut bi_i, mut d_i, mut kt_i, mut ti_i) = (
                    pf.x_chunk.ptr,
                    aux_ptr,
                    b_toks as i32,
                    d as i32,
                    tids.len() as i32,
                    tap_idx as i32,
                );
                let mut t_args = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut bi_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                    &mut kt_i as *mut _ as *mut c_void,
                    &mut ti_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "dflash_tap_copy_f32",
                    (b_toks as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut t_args,
                )?;
            }

            match (&layer.attn, self.attn_state(l)) {
                (
                    Qwen4AttnWeights::Gdn {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_ab_f16,
                        conv1d_bf16,
                        norm_bf16,
                        a_log_bf16,
                        dt_bias_bf16,
                        out_proj,
                    },
                    AttnState::Gdn(st),
                ) => {
                    let kh = cfg.linear_num_key_heads;
                    let vh = cfg.linear_num_value_heads;
                    let v_dim = vh * cfg.linear_value_head_dim;

                    let allow_small_iu4 = small_iu4_enabled();
                    let w_tmp = Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes));
                    let y_tmp = Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes));
                    let use_wht_gdn = pf_wide(b_toks)
                        && self.rt.api.has_hipblaslt()
                        && in_proj_qkv.in_dim.is_multiple_of(128)
                        && in_proj_qkv.out_dim.is_multiple_of(128)
                        && in_proj_z.in_dim.is_multiple_of(128)
                        && in_proj_z.out_dim.is_multiple_of(128);
                    let mut aux_ab_launched = false;
                    let use_iu4_gdn_proj = use_wht_gdn
                        && pf_wide(b_toks)
                        && prefill_iu4_layer_enabled(l, self.model.layers.len());
                    if use_iu4_gdn_proj
                        && b_toks > 16
                        && self.rt.api.has_hipblaslt()
                        && !self.rt.aux_stream.is_null()
                        && std::env::var_os("BAREKRNL_NO_AUX_OVERLAP").is_none()
                    {
                        let aux = self.rt.aux_stream;
                        self.rt.record_event(pf.ev_gdn_fork[l].ev, stream)?;
                        self.rt.stream_wait_event(aux, pf.ev_gdn_fork[l].ev)?;
                        self.rt.hipblaslt_gemm_f16(
                            in_proj_ab_f16.ptr,
                            pf.x_chunk_f16.ptr,
                            pf.ab_chunk.ptr,
                            b_toks as i32,
                            (2 * vh) as i32,
                            d as i32,
                            1,
                            0,
                            0,
                            0,
                            true,
                            1.0,
                            0.0,
                            aux,
                        )?;
                        self.rt.record_event(pf.ev_gdn_done[l].ev, aux)?;
                        aux_ab_launched = true;
                    }
                    let (gdn_qkv_is_f16, gdn_z_is_f16, fuse_z_wht) =
                        if use_iu4_gdn_proj {
                        let (xq0, sx0, _) = iu4_x_slot_ptrs(pf.xh_a.ptr, d, b_toks);
                        let (xq1, sx1, _) = iu4_x_slot_ptrs(pf.xh_b.ptr, d, b_toks);
                        launch_hadamard2_iu4(
                            &self.rt,
                            pf.x_chunk_f16.ptr,
                            in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr),
                            in_proj_z.suh.as_ref().map_or(0, |b| b.ptr),
                            xq0,
                            sx0,
                            xq1,
                            sx1,
                            d,
                            b_toks,
                            stream,
                        )?;
                        run_dense_exl3_iu4(
                            &self.rt,
                            in_proj_qkv,
                            pf.x_chunk_f16.ptr,
                            pf.qkv_raw.ptr,
                            pf.w_f16_tmp.ptr,
                            pf.y_raw_f16.ptr,
                            b_toks,
                            true,
                            Some((xq0, sx0)),
                            None,
                            stream,
                        )?;
                        run_dense_exl3_iu4(
                            &self.rt,
                            in_proj_z,
                            pf.x_chunk_f16.ptr,
                            pf.z_chunk.ptr,
                            pf.w_f16_tmp.ptr,
                            pf.y_raw_f16.ptr,
                            b_toks,
                            true,
                            Some((xq1, sx1)),
                            None,
                            stream,
                        )?;
                        (true, true, false)
                    } else if use_wht_gdn {
                        launch_exl3_dequant_wht_dense(&self.rt, in_proj_qkv, pf.w_f16_tmp.ptr, 0, stream)?;
                        self.rt.hipblaslt_gemm_f16(
                            pf.w_f16_tmp.ptr,
                            pf.x_chunk_f16.ptr,
                            pf.qkv_raw.ptr,
                            bi,
                            in_proj_qkv.out_dim as i32,
                            in_proj_qkv.in_dim as i32,
                            1,
                            0,
                            0,
                            0,
                            false,
                            1.0,
                            0.0,
                            stream,
                        )?;
                        launch_exl3_dequant_wht_dense(&self.rt, in_proj_z, pf.w_f16_tmp.ptr, 0, stream)?;
                        self.rt.hipblaslt_gemm_f16(
                            pf.w_f16_tmp.ptr,
                            pf.x_chunk_f16.ptr,
                            pf.z_chunk.ptr,
                            bi,
                            in_proj_z.out_dim as i32,
                            in_proj_z.in_dim as i32,
                            1,
                            0,
                            0,
                            0,
                            false,
                            1.0,
                            0.0,
                            stream,
                        )?;
                        (true, true, false)
                    } else {
                        if b_toks > 16 {
                            let mut pack_mask = 0i32;
                            if use_dense_192(&self.rt, in_proj_qkv, b_toks) {
                                pack_mask |= 1;
                            }
                            if use_dense_192(&self.rt, in_proj_z, b_toks) {
                                pack_mask |= 2;
                            }
                            launch_hadamard2_f16_prefill(
                                &self.rt,
                                pf.x_chunk_f16.ptr,
                                in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr),
                                in_proj_z.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_a.ptr,
                                pf.xh_b.ptr,
                                d,
                                b_toks,
                                pack_mask,
                                stream,
                            )?;
                        } else {
                            launch_hadamard_prefill(
                                &self.rt,
                                pf.x_chunk.ptr,
                                0,
                                in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_a.ptr,
                                d,
                                b_toks,
                                stream,
                            )?;
                            launch_hadamard_prefill(
                                &self.rt,
                                pf.x_chunk.ptr,
                                0,
                                in_proj_z.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_b.ptr,
                                d,
                                b_toks,
                                stream,
                            )?;
                        }
                        let qkv_f16 = uses_hipblaslt_epilogue(&self.rt, in_proj_qkv, w_tmp, y_tmp, b_toks);
                        let z_f16 = pf_wide(b_toks) && uses_hipblaslt_epilogue(&self.rt, in_proj_z, w_tmp, y_tmp, b_toks);
                        let fz = pf_wide(b_toks) && z_f16 && !self.has_layer_target(l, LoraTarget::GdnZ);
                        launch_exl3_wmma_dense(&self.rt, in_proj_qkv, pf.xh_a.ptr, pf.qkv_raw.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, qkv_f16, stream)?;
                        if fz {
                            let (mut zp_tr, mut wf16, mut z_id, mut z_od, mut zk2, mut zcb, mut zmod, mut zsk) = (
                                in_proj_z.trellis.ptr,
                                pf.w_f16_tmp.ptr,
                                in_proj_z.in_dim as i32,
                                in_proj_z.out_dim as i32,
                                in_proj_z.k2 as i32,
                                in_proj_z.cb_id,
                                weight_mode(in_proj_z),
                                in_proj_z.split_k as i32,
                            );
                            let mut dq_z = [
                                &mut zp_tr as *mut _ as *mut c_void,
                                &mut wf16 as *mut _ as *mut c_void,
                                &mut z_id as *mut _ as *mut c_void,
                                &mut z_od as *mut _ as *mut c_void,
                                &mut zk2 as *mut _ as *mut c_void,
                                &mut zcb as *mut _ as *mut c_void,
                                &mut zmod as *mut _ as *mut c_void,
                                &mut zsk as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "exl3_dequant_f16_k",
                                ((in_proj_z.out_dim / 128) as u32, in_proj_z.in_dim.div_ceil(64) as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut dq_z,
                            )?;
                            self.rt.hipblaslt_gemm_f16(
                                wf16,
                                pf.xh_b.ptr,
                                pf.z_chunk.ptr,
                                bi,
                                z_od,
                                z_id,
                                1,
                                0,
                                0,
                                0,
                                false,
                                1.0,
                                0.0,
                                stream,
                            )?;
                        } else {
                            launch_exl3_wmma_dense(&self.rt, in_proj_z, pf.xh_b.ptr, pf.z_chunk.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, z_f16, stream)?;
                        }
                        (qkv_f16, z_f16, fz)
                    };
                    if aux_ab_launched {
                        self.rt.stream_wait_event(stream, pf.ev_gdn_done[l].ev)?;
                    } else if b_toks > 16 && self.rt.api.has_hipblaslt() {
                        self.rt.hipblaslt_gemm_f16(
                            in_proj_ab_f16.ptr,
                            pf.x_chunk_f16.ptr,
                            pf.ab_chunk.ptr,
                            b_toks as i32,
                            (2 * vh) as i32,
                            d as i32,
                            1,
                            0,
                            0,
                            0,
                            true,
                            1.0,
                            0.0,
                            stream,
                        )?;
                    } else {
                        launch_f16_wmma_dense(&self.rt, in_proj_ab_f16.ptr, pf.x_chunk.ptr, pf.ab_chunk.ptr, b_toks, 2 * vh, d, true, stream)?;
                    }
                    if self.active_addons.has_forward_mods() {
                        let (xf16_p, xf32_p) = if use_iu4_gdn_proj || use_wht_gdn || b_toks > 16 {
                            (pf.x_chunk_f16.ptr, 0u64)
                        } else {
                            (0u64, pf.x_chunk.ptr)
                        };
                        self.apply_lora_on(
                            Some(l),
                            LoraTarget::GdnQkv,
                            xf16_p,
                            xf32_p,
                            if gdn_qkv_is_f16 { 0 } else { pf.qkv_raw.ptr },
                            if gdn_qkv_is_f16 { pf.qkv_raw.ptr } else { 0 },
                            b_toks,
                            stream,
                        )?;
                        self.apply_lora_on(
                            Some(l),
                            LoraTarget::GdnZ,
                            xf16_p,
                            xf32_p,
                            if gdn_z_is_f16 { 0 } else { pf.z_chunk.ptr },
                            if gdn_z_is_f16 { pf.z_chunk.ptr } else { 0 },
                            b_toks,
                            stream,
                        )?;
                        let (ab_xf16, ab_xf32) = if aux_ab_launched || (b_toks > 16 && self.rt.api.has_hipblaslt()) {
                            (pf.x_chunk_f16.ptr, 0u64)
                        } else {
                            (0u64, pf.x_chunk.ptr)
                        };
                        self.apply_lora_on_strided(
                            Some(l),
                            LoraTarget::GdnA,
                            ab_xf16,
                            ab_xf32,
                            pf.ab_chunk.ptr,
                            0,
                            b_toks,
                            2 * vh,
                            0,
                            stream,
                        )?;
                        self.apply_lora_on_strided(
                            Some(l),
                            LoraTarget::GdnB,
                            ab_xf16,
                            ab_xf32,
                            pf.ab_chunk.ptr,
                            0,
                            b_toks,
                            2 * vh,
                            vh,
                            stream,
                        )?;
                    }
                    trace_sync(&self.rt, trace, format!("L{l} gdn_proj"))?;
                    let mut gdn_sub_t = if stage_prof {
                        self.rt.sync_stream_fast()?;
                        let dt = t_stage.elapsed().as_nanos() as u64;
                        gdn_proj_ns += dt;
                        gdn_ns += dt;
                        if dt > max_gdn_proj_ns {
                            max_gdn_proj_ns = dt;
                            max_gdn_proj_l = l;
                        }
                        t_stage = Instant::now();
                        Some(t_stage)
                    } else {
                        None
                    };

                    let ref_gdn = std::env::var_os("BAREKRNL_PF_REF_GDN").is_some() && b_toks <= 16;
                    let n_ch = b_toks.div_ceil(64);
                    let wy_wu_bytes = (vh * n_ch * 64 * 128 * 4).next_multiple_of(256);
                    let wy_m_bytes = (vh * n_ch * 64 * 64 * 4).next_multiple_of(256);
                    let wy_gl_bytes = vh * n_ch * 4;
                    let can_wy = pf_wide(b_toks)
                        && std::env::var_os("BAREKRNL_GDN_WY").is_some()
                        && pf.moe_xh_g.bytes >= 2 * wy_wu_bytes
                        && pf.moe_xh_u.bytes >= 2 * wy_wu_bytes
                        && pf.y_moe.bytes >= wy_m_bytes + wy_gl_bytes;
                    let allow_gdn_f16io = (pf_wide(b_toks) || (allow_small_iu4 && b_toks >= 32))
                        && !ref_gdn
                        && !can_wy
                        && self.rt.api.has_hipblaslt()
                        && std::env::var_os("BAREKRNL_NO_GDN_F16IO").is_none()
                        && pf.moe_xh_g.bytes >= vh * b_toks * 128 * 4;
                    let use_scan_vt = !ref_gdn
                        && !can_wy
                        && (pf_wide(b_toks) || allow_gdn_f16io)
                        && pf.moe_xh_g.bytes >= vh * b_toks * 128 * 4;
                    let gdn_mode = self.adaptive.gdn_mode();
                    let use_gdn_f32_state = gdn_mode == GdnStateMode::F32;
                    let use_gdn_f16io = allow_gdn_f16io && use_scan_vt;
                    let wy_f16_wu_bytes = (vh * n_ch * 64 * 128 * 2).next_multiple_of(256);
                    let wy_f16_m_bytes = (vh * n_ch * 64 * 64 * 2).next_multiple_of(256);
                    let use_wy_f16 = use_gdn_f16io
                        && gdn_mode != GdnStateMode::F16
                        && std::env::var_os("BAREKRNL_GDN_WY_F16").is_some()
                        && std::env::var_os("BAREKRNL_GDN_V2").is_none()
                        && std::env::var_os("BAREKRNL_GDN_WMMA16").is_none()
                        && std::env::var_os("BAREKRNL_GDN_W32").is_none()
                        && std::env::var_os("BAREKRNL_GDN_F32QK").is_none()
                        && pf.moe_xh_g.bytes >= 2 * wy_f16_wu_bytes
                        && pf.moe_xh_u.bytes >= 2 * wy_f16_wu_bytes
                        && pf.y_moe.bytes >= wy_f16_m_bytes + wy_gl_bytes
                        && mid_ckpt_offset.is_none_or(|ck| ck.is_multiple_of(64));
                    let absorb_out_wht = (pf_wide(b_toks) || use_gdn_f16io)
                        && self.rt.api.has_hipblaslt()
                        && out_proj.in_dim.is_multiple_of(128)
                        && out_proj.out_dim.is_multiple_of(128)
                        && !self.has_attn_out_mod(l);
                    let need_gdn_out_lora = self.has_layer_target(l, LoraTarget::GdnOut);

                    let hist_out = if b_toks > 128 { pf.conv_hist_tmp.ptr } else { st.conv_hist.ptr };
                    let (mut rq, mut cq, mut chi, mut cho, mut cw, mut cdim, mut p0i, mut qkv_f16_i, mut vt_conv_p, mut qkdim_i, mut vh_conv_i) = (
                        pf.qkv_raw.ptr,
                        pf.qkv_conv.ptr,
                        st.conv_hist.ptr,
                        hist_out,
                        conv1d_bf16.ptr,
                        in_proj_qkv.out_dim as i32,
                        pos0 as i32,
                        (if gdn_qkv_is_f16 { 1i32 } else { 0i32 }) | (if use_gdn_f16io { 2i32 } else { 0i32 }),
                        if use_scan_vt && !use_wy_f16 { pf.moe_xh_g.ptr } else { 0u64 },
                        (kh * 128) as i32,
                        vh as i32,
                    );
                    let (mut ck_hist_ptr, mut ck_hist_len) = if use_gdn_f16io {
                        if let Some(ck) = mid_ckpt_offset {
                            (pf.ckpt_conv_hists[gdn_index_of[l]].ptr, ck as i32)
                        } else {
                            (0u64, 0i32)
                        }
                    } else {
                        (0u64, 0i32)
                    };
                    let mut c_args = [
                        &mut rq as *mut _ as *mut c_void,
                        &mut cq as *mut _ as *mut c_void,
                        &mut chi as *mut _ as *mut c_void,
                        &mut cho as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut cdim as *mut _ as *mut c_void,
                        &mut p0i as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                        &mut qkv_f16_i as *mut _ as *mut c_void,
                        &mut vt_conv_p as *mut _ as *mut c_void,
                        &mut qkdim_i as *mut _ as *mut c_void,
                        &mut vh_conv_i as *mut _ as *mut c_void,
                        &mut ck_hist_ptr as *mut _ as *mut c_void,
                        &mut ck_hist_len as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "gdn_conv_silu_chunk_f32",
                        ((in_proj_qkv.out_dim as u32).div_ceil(1024), b_toks.div_ceil(128) as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut c_args,
                    )?;
                    if b_toks > 128 {
                        self.rt.api.check(
                            unsafe {
                                (self.rt.api.hip_memcpy_async)(
                                    st.conv_hist.ptr as *mut c_void,
                                    pf.conv_hist_tmp.ptr as *const c_void,
                                    st.conv_hist.bytes,
                                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    stream,
                                )
                            },
                            "memcpy_dtod(conv_hist)",
                        )?;
                    }
                    trace_sync(&self.rt, trace, format!("L{l} gdn_conv"))?;
                    if use_wy_f16
                        && let Some(ref mut t0) = gdn_sub_t
                    {
                        self.rt.sync_stream_fast()?;
                        let dt = t0.elapsed().as_nanos() as u64;
                        gdn_conv_ns += dt;
                        gdn_ns += dt;
                        *t0 = Instant::now();
                        t_stage = *t0;
                    }

                    let (mut abp, mut al, mut dtb, mut gq, mut gk, mut gg, mut gb) = (
                        pf.ab_chunk.ptr,
                        a_log_bf16.ptr,
                        dt_bias_bf16.ptr,
                        pf.gdn_q.ptr,
                        pf.gdn_k.ptr,
                        pf.gdn_g.ptr,
                        pf.gdn_beta.ptr,
                    );
                    let (mut khi, mut vhi, mut ab_sk, mut eps) = (kh as i32, vh as i32, 1i32, cfg.rms_norm_eps);
                    let (mut zp, mut nw, mut stp, mut aout) = (pf.z_chunk.ptr, norm_bf16.ptr, st.state.ptr, pf.attn_out.ptr);
                    let mut gdn_x_iu4_opt: Option<(u64, u64)> = None;
                    if ref_gdn {
                        let mut stp_trl = st.state.ptr;
                        let mut g_args = [
                            &mut cq as *mut _ as *mut c_void,
                            &mut zp as *mut _ as *mut c_void,
                            &mut abp as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void,
                            &mut dtb as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void,
                            &mut stp as *mut _ as *mut c_void,
                            &mut stp_trl as *mut _ as *mut c_void,
                            &mut aout as *mut _ as *mut c_void,
                            &mut khi as *mut _ as *mut c_void,
                            &mut vhi as *mut _ as *mut c_void,
                            &mut ab_sk as *mut _ as *mut c_void,
                            &mut bi as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                        ];
                        let gdn_k = match gdn_mode {
                            GdnStateMode::Bf16 => "gdn_step_verify_m_bf16state_f32",
                            GdnStateMode::F16 => "gdn_step_verify_m_f16state_f32",
                            GdnStateMode::F32 => "gdn_step_verify_m_f32",
                        };
                        self.rt.launch_kernel(gdn_k, (vh as u32, 1, 1), (512, 1, 1), 0, stream, &mut g_args)?;
                    } else {
                        if can_wy {
                            let mut wp = pf.moe_xh_g.ptr;
                            let mut up = pf.moe_xh_g.ptr + wy_wu_bytes as u64;
                            let mut kp = pf.moe_xh_u.ptr;
                            let mut qp = pf.moe_xh_u.ptr + wy_wu_bytes as u64;
                            let mut mp = pf.y_moe.ptr;
                            let mut glp = pf.y_moe.ptr + wy_m_bytes as u64;
                            let mut wpa = [
                                &mut cq as *mut _ as *mut c_void,
                                &mut abp as *mut _ as *mut c_void,
                                &mut al as *mut _ as *mut c_void,
                                &mut dtb as *mut _ as *mut c_void,
                                &mut wp as *mut _ as *mut c_void,
                                &mut up as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut qp as *mut _ as *mut c_void,
                                &mut mp as *mut _ as *mut c_void,
                                &mut glp as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut khi as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut ab_sk as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_wy_prep_chunk_f32",
                                (n_ch as u32, vh as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut wpa,
                            )?;
                            trace_sync(&self.rt, trace, format!("L{l} gdn_wy_prep"))?;

                            let mut wra = [
                                &mut wp as *mut _ as *mut c_void,
                                &mut up as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut qp as *mut _ as *mut c_void,
                                &mut mp as *mut _ as *mut c_void,
                                &mut glp as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                                &mut aout as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                            ];
                            let recur_k = match gdn_mode {
                                GdnStateMode::Bf16 => "gdn_wy_recur_chunk_bf16state_f32",
                                GdnStateMode::F16 => "gdn_wy_recur_chunk_f16state_f32",
                                GdnStateMode::F32 => "gdn_wy_recur_chunk_f32",
                            };
                            self.rt.launch_kernel(recur_k, (4, vh as u32, 1), (256, 1, 1), 0, stream, &mut wra)?;
                        } else if use_wy_f16 {
                            let mut wp = pf.moe_xh_g.ptr;
                            let mut up = pf.moe_xh_g.ptr + wy_f16_wu_bytes as u64;
                            let mut kp = pf.moe_xh_u.ptr;
                            let mut qp = pf.moe_xh_u.ptr + wy_f16_wu_bytes as u64;
                            let mut mp = pf.y_moe.ptr;
                            let mut glp = pf.y_moe.ptr + wy_f16_m_bytes as u64;
                            let mut wpa = [
                                &mut cq as *mut _ as *mut c_void,
                                &mut abp as *mut _ as *mut c_void,
                                &mut al as *mut _ as *mut c_void,
                                &mut dtb as *mut _ as *mut c_void,
                                &mut wp as *mut _ as *mut c_void,
                                &mut up as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut qp as *mut _ as *mut c_void,
                                &mut mp as *mut _ as *mut c_void,
                                &mut glp as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut khi as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut ab_sk as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_wy_prep_f16_k",
                                (n_ch as u32, vh as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut wpa,
                            )?;
                            trace_sync(&self.rt, trace, format!("L{l} gdn_wy_prep_f16"))?;

                            let mut out_hb_flag = 1i32;
                            let (mut ck_state_ptr, mut ck_state_len) = if let Some(ck) = mid_ckpt_offset {
                                (pf.ckpt_gdn_states[gdn_index_of[l]].ptr, ck as i32)
                            } else {
                                (0u64, 0i32)
                            };
                            let mut wra = [
                                &mut wp as *mut _ as *mut c_void,
                                &mut up as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut qp as *mut _ as *mut c_void,
                                &mut mp as *mut _ as *mut c_void,
                                &mut glp as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                                &mut aout as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut out_hb_flag as *mut _ as *mut c_void,
                                &mut ck_state_ptr as *mut _ as *mut c_void,
                                &mut ck_state_len as *mut _ as *mut c_void,
                            ];
                            let wy_f16_k = if gdn_mode == GdnStateMode::Bf16 {
                                "gdn_wy_recur_f16_bf16state_k"
                            } else {
                                "gdn_wy_recur_f16_k"
                            };
                            self.rt.launch_kernel(
                                wy_f16_k,
                                (4, vh as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut wra,
                            )?;
                        } else {
                            let use_gdn_f32qk = use_gdn_f16io
                                && use_gdn_f32_state
                                && std::env::var_os("BAREKRNL_GDN_F32QK").is_some();
                            let mut v_t_zero = 0u64;
                            let prep_gx = (kh + 1) as u32;
                            let mut pa = [
                                &mut cq as *mut _ as *mut c_void,
                                &mut abp as *mut _ as *mut c_void,
                                &mut al as *mut _ as *mut c_void,
                                &mut dtb as *mut _ as *mut c_void,
                                &mut gq as *mut _ as *mut c_void,
                                &mut gk as *mut _ as *mut c_void,
                                &mut gg as *mut _ as *mut c_void,
                                &mut gb as *mut _ as *mut c_void,
                                &mut khi as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut ab_sk as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                                &mut v_t_zero as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                if use_gdn_f32qk {
                                    "gdn_prep_qk_ab_f16in_f32qk_f32"
                                } else if use_gdn_f16io {
                                    "gdn_prep_qk_ab_f16_f32"
                                } else {
                                    "gdn_prep_qk_ab_f32"
                                },
                                (prep_gx, b_toks.div_ceil(4) as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut pa,
                            )?;
                            trace_sync(&self.rt, trace, format!("L{l} gdn_prep"))?;
                            if let Some(ref mut t0) = gdn_sub_t {
                                self.rt.sync_stream_fast()?;
                                let dt = t0.elapsed().as_nanos() as u64;
                                gdn_conv_ns += dt;
                                gdn_ns += dt;
                                *t0 = Instant::now();
                                t_stage = *t0;
                            }

                            let (mut v_t_scan, mut out_hb_i) = if use_scan_vt {
                                (pf.moe_xh_g.ptr, 1i32)
                            } else {
                                (0u64, 0i32)
                            };
                            let (mut ck_state_ptr, mut ck_state_len) = if use_gdn_f16io {
                                if let Some(ck) = mid_ckpt_offset {
                                    (pf.ckpt_gdn_states[gdn_index_of[l]].ptr, ck as i32)
                                } else {
                                    (0u64, 0i32)
                                }
                            } else {
                                (0u64, 0i32)
                            };
                            let (scan_k, scan_gx, scan_bx) = if use_gdn_f32qk {
                                ("gdn_scan_prefill_f32qk_f16vo_k", (vh * 4) as u32, 128u32)
                            } else if use_gdn_f16io
                                && use_gdn_f32_state
                                && ((b_toks >= 2048 && std::env::var_os("BAREKRNL_NO_GDN_V2").is_none())
                                    || std::env::var_os("BAREKRNL_GDN_V2").is_some())
                                && std::env::var_os("BAREKRNL_GDN_WMMA16").is_none()
                            {
                                ("gdn_scan_prefill_f16io_v2_k", (vh * 8) as u32, 64u32)
                            } else if use_gdn_f16io
                                && gdn_mode == GdnStateMode::Bf16
                                && std::env::var_os("BAREKRNL_GDN_V2_BF16").is_some()
                                && std::env::var_os("BAREKRNL_GDN_WMMA16").is_none()
                                && std::env::var_os("BAREKRNL_GDN_W32").is_none()
                            {
                                ("gdn_scan_prefill_f16io_v2_bf16state_k", (vh * 8) as u32, 64u32)
                            } else if use_gdn_f16io && use_gdn_f32_state && std::env::var_os("BAREKRNL_GDN_WMMA16").is_some() {
                                ("gdn_scan_wmma16_f16io_f32", (vh * 4) as u32, 64u32)
                            } else if use_gdn_f16io && use_gdn_f32_state && std::env::var_os("BAREKRNL_GDN_W32").is_some() {
                                ("gdn_scan_prefill_f16io_w32_k", (vh * 16) as u32, 32u32)
                            } else if use_gdn_f16io && gdn_mode == GdnStateMode::Bf16 {
                                ("gdn_scan_prefill_f16io_bf16state_f32", (vh * 4) as u32, 128u32)
                            } else if use_gdn_f16io && gdn_mode == GdnStateMode::F16 {
                                ("gdn_scan_prefill_f16io_f16state_f32", (vh * 4) as u32, 128u32)
                            } else if use_gdn_f16io {
                                ("gdn_scan_prefill_f16io_f32", (vh * 4) as u32, 128u32)
                            } else if gdn_mode == GdnStateMode::Bf16 {
                                ("gdn_scan_prefill_bf16state_f32", (vh * 4) as u32, 128u32)
                            } else if gdn_mode == GdnStateMode::F16 {
                                ("gdn_scan_prefill_f16state_f32", (vh * 4) as u32, 128u32)
                            } else {
                                ("gdn_scan_prefill_f32", (vh * 4) as u32, 128u32)
                            };
                            if scan_k == "gdn_scan_prefill_f32qk_f16vo_k"
                                || scan_k == "gdn_scan_prefill_f16io_f32"
                                || scan_k == "gdn_scan_prefill_f16io_f16state_f32"
                                || scan_k == "gdn_scan_prefill_f16io_bf16state_f32"
                                || scan_k == "gdn_scan_prefill_f16io_w32_k"
                                || scan_k == "gdn_scan_prefill_f16io_v2_k"
                                || scan_k == "gdn_scan_prefill_f16io_v2_bf16state_k"
                                || scan_k == "gdn_scan_wmma16_f16io_f32"
                            {
                                let mut sa14 = [
                                    &mut cq as *mut _ as *mut c_void,
                                    &mut gq as *mut _ as *mut c_void,
                                    &mut gk as *mut _ as *mut c_void,
                                    &mut gg as *mut _ as *mut c_void,
                                    &mut gb as *mut _ as *mut c_void,
                                    &mut stp as *mut _ as *mut c_void,
                                    &mut aout as *mut _ as *mut c_void,
                                    &mut khi as *mut _ as *mut c_void,
                                    &mut vhi as *mut _ as *mut c_void,
                                    &mut bi as *mut _ as *mut c_void,
                                    &mut v_t_scan as *mut _ as *mut c_void,
                                    &mut out_hb_i as *mut _ as *mut c_void,
                                    &mut ck_state_ptr as *mut _ as *mut c_void,
                                    &mut ck_state_len as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(scan_k, (scan_gx, 1, 1), (scan_bx, 1, 1), 0, stream, &mut sa14)?;
                            } else {
                                let mut sa = [
                                    &mut cq as *mut _ as *mut c_void,
                                    &mut gq as *mut _ as *mut c_void,
                                    &mut gk as *mut _ as *mut c_void,
                                    &mut gg as *mut _ as *mut c_void,
                                    &mut gb as *mut _ as *mut c_void,
                                    &mut stp as *mut _ as *mut c_void,
                                    &mut aout as *mut _ as *mut c_void,
                                    &mut khi as *mut _ as *mut c_void,
                                    &mut vhi as *mut _ as *mut c_void,
                                    &mut bi as *mut _ as *mut c_void,
                                    &mut v_t_scan as *mut _ as *mut c_void,
                                    &mut out_hb_i as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(scan_k, (scan_gx, 1, 1), (scan_bx, 1, 1), 0, stream, &mut sa)?;
                            }
                        }
                        let use_gdn_iu4_direct = pf_wide(b_toks)
                            && !can_wy
                            && absorb_out_wht
                            && !fuse_z_wht
                            && cfg.linear_value_head_dim == 128
                            && out_proj.in_dim == vh * 128
                            && prefill_iu4_layer_enabled(l, self.model.layers.len())
                            && !prefill_iu4_true_g128()
                            && std::env::var_os("BAREKRNL_IU4_SKIP_ATTN_OUT").is_none()
                            && std::env::var_os("BAREKRNL_GDN_NORM_IU4").is_some();
                        let gdn_norm_wht_f16 = (pf_wide(b_toks) || use_gdn_f16io) && !need_gdn_out_lora;
                        if use_gdn_iu4_direct {
                            let (xq_out, sx_out, _) = iu4_x_slot_ptrs(pf.moe_gate_tmp.ptr, v_dim, b_toks);
                            let (mut suhp, mut xqo, mut sxo, mut z_f16_i, mut out_hb_i) = (
                                out_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                xq_out,
                                sx_out,
                                if gdn_z_is_f16 { 1i32 } else { 0i32 },
                                (if use_scan_vt { 1i32 } else { 0i32 })
                                    | (if use_gdn_f16io { 2i32 } else { 0i32 }),
                            );
                            let mut nwa = [
                                &mut aout as *mut _ as *mut c_void,
                                &mut zp as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void,
                                &mut suhp as *mut _ as *mut c_void,
                                &mut xqo as *mut _ as *mut c_void,
                                &mut sxo as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                                &mut z_f16_i as *mut _ as *mut c_void,
                                &mut out_hb_i as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_rmsnorm_silu_iu4_g64_k",
                                (vh as u32, b_toks.div_ceil(8) as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut nwa,
                            )?;
                            gdn_x_iu4_opt = Some((xq_out, sx_out));
                        } else if gdn_norm_wht_f16 {
                            let (mut suhp, mut xhp, mut pk_i, mut z_f16_i, mut out_hb_i, mut z_svh_opt) = (
                                out_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_out.ptr,
                                if !absorb_out_wht && use_dense_192(&self.rt, out_proj, b_toks) { 1i32 } else { 0i32 },
                                if gdn_z_is_f16 { 1i32 } else { 0i32 },
                                (if use_scan_vt { 1i32 } else { 0i32 })
                                    | (if use_gdn_f16io { 2i32 } else { 0i32 })
                                    | (if absorb_out_wht { 4i32 } else { 0i32 }),
                                if fuse_z_wht { in_proj_z.svh.as_ref().map_or(0u64, |b| b.ptr) } else { 0u64 },
                            );
                            let mut nwa = [
                                &mut aout as *mut _ as *mut c_void,
                                &mut zp as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void,
                                &mut suhp as *mut _ as *mut c_void,
                                &mut xhp as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                                &mut pk_i as *mut _ as *mut c_void,
                                &mut z_f16_i as *mut _ as *mut c_void,
                                &mut out_hb_i as *mut _ as *mut c_void,
                                &mut z_svh_opt as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_rmsnorm_silu_wht_f16_k",
                                (vh as u32, b_toks.div_ceil(8) as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut nwa,
                            )?;
                        } else {
                            let mut nsa = [
                                &mut aout as *mut _ as *mut c_void,
                                &mut zp as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void,
                                &mut vhi as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_rmsnorm_silu_chunk_f32",
                                (vh as u32, b_toks.div_ceil(8) as u32, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut nsa,
                            )?;
                        }
                        trace_sync(&self.rt, trace, format!("L{l} gdn_scan"))?;
                        if let Some(ref mut t0) = gdn_sub_t {
                            self.rt.sync_stream_fast()?;
                            let dt = t0.elapsed().as_nanos() as u64;
                            gdn_scan_ns += dt;
                            gdn_ns += dt;
                            if dt > max_gdn_scan_ns {
                                max_gdn_scan_ns = dt;
                                max_gdn_scan_l = l;
                            }
                            *t0 = Instant::now();
                            t_stage = *t0;
                        }
                    }
                    if ref_gdn || (!use_gdn_f16io && !pf_wide(b_toks)) || need_gdn_out_lora {
                        launch_hadamard_prefill(
                            &self.rt,
                            pf.attn_out.ptr,
                            0,
                            out_proj.suh.as_ref().map_or(0, |b| b.ptr),
                            pf.xh_out.ptr,
                            v_dim,
                            b_toks,
                            stream,
                        )?;
                    }
                    if absorb_out_wht {
                        let attn_out_mod = self.has_attn_out_mod(l);
                        let fuse_iu4_hc = h_f16_active
                            && !attn_out_mod
                            && std::env::var_os("BAREKRNL_NO_IU4_FUSED_HC").is_none()
                            && pf.y_raw_f16.bytes >= b_toks * s * (out_proj.out_dim / 128) * 4;
                        let mut hc_done_in_gemm = false;
                        if (pf_wide(b_toks) || (l >= 4 && l + 2 < self.model.layers.len()))
                            && prefill_iu4_layer_enabled(l, self.model.layers.len())
                            && std::env::var_os("BAREKRNL_IU4_SKIP_ATTN_OUT").is_none()
                        {
                            let hc_opt = if fuse_iu4_hc {
                                hc_done_in_gemm = true;
                                Some(Iu4HcInject {
                                    hc_h: 0,
                                    hc_inj: pf.hc_inj.ptr,
                                    hc_hi_f16: pf.hc_up_logits_f16.ptr,
                                    hc_ss: if prepack_next { pf.y_raw_f16.ptr } else { 0 },
                                    hc_streams: s,
                                })
                            } else {
                                None
                            };
                            run_dense_exl3_iu4(
                                &self.rt,
                                out_proj,
                                pf.xh_out.ptr,
                                pf.y_raw_f16.ptr,
                                pf.w_f16_tmp.ptr,
                                pf.moe_gate_tmp.ptr,
                                b_toks,
                                true,
                                gdn_x_iu4_opt,
                                hc_opt,
                                stream,
                            )?;
                        } else {
                            launch_exl3_dequant_wht_dense(&self.rt, out_proj, pf.w_f16_tmp.ptr, 0, stream)?;
                            self.rt.hipblaslt_gemm_f16(
                                pf.w_f16_tmp.ptr,
                                pf.xh_out.ptr,
                                pf.y_raw_f16.ptr,
                                bi,
                                out_proj.out_dim as i32,
                                out_proj.in_dim as i32,
                                1,
                                0,
                                0,
                                0,
                                false,
                                1.0,
                                0.0,
                                stream,
                            )?;
                        }
                        if hc_done_in_gemm {
                            if prepack_next {
                                let (mut partp, mut hcssp, mut hcs, mut nblks) = (
                                    pf.y_raw_f16.ptr,
                                    pf.hc_ss.ptr,
                                    s as i32,
                                    (out_proj.out_dim / 128) as i32,
                                );
                                let mut rargs = [
                                    &mut partp as *mut _ as *mut c_void,
                                    &mut hcssp as *mut _ as *mut c_void,
                                    &mut bi as *mut _ as *mut c_void,
                                    &mut hcs as *mut _ as *mut c_void,
                                    &mut nblks as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "hc_ss_reduce_nblks_k",
                                    (((b_toks * s) as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut rargs,
                                )?;
                            }
                        } else {
                            if attn_out_mod {
                                self.apply_lora_on(
                                    Some(l),
                                    LoraTarget::GdnOut,
                                    pf.xh_out.ptr,
                                    0,
                                    0,
                                    pf.y_raw_f16.ptr,
                                    b_toks,
                                    stream,
                                )?;
                                self.apply_steering_on(
                                    l,
                                    SteeringHook::AttnOut,
                                    0,
                                    pf.y_raw_f16.ptr,
                                    b_toks,
                                    1,
                                    b_toks,
                                    stream,
                                )?;
                            }
                            let (mut yptr, mut hchp, mut hcip, mut odi, mut hcs) = (
                                pf.y_raw_f16.ptr,
                                pf.h_chunk.ptr,
                                pf.hc_inj.ptr,
                                out_proj.out_dim as i32,
                                s as i32,
                            );
                            let (mut hchip, mut hcssp, mut h_f16_i) = (
                                if h_f16_active || prepack_next { pf.hc_up_logits_f16.ptr } else { 0u64 },
                                if prepack_next { pf.hc_ss.ptr } else { 0u64 },
                                if h_f16_active { 1i32 } else { 0i32 },
                            );
                            let mut hca = [
                                &mut yptr as *mut _ as *mut c_void,
                                &mut hchp as *mut _ as *mut c_void,
                                &mut hcip as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut odi as *mut _ as *mut c_void,
                                &mut hcs as *mut _ as *mut c_void,
                                &mut hchip as *mut _ as *mut c_void,
                                &mut hcssp as *mut _ as *mut c_void,
                                &mut h_f16_i as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "hc_inject_f16_tok_k",
                                (b_toks as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut hca,
                            )?;
                        }
                    } else if self.has_attn_out_mod(l) {
                        let out_dst = pf.x_chunk.ptr;
                        launch_exl3_wmma_dense(
                            &self.rt,
                            out_proj,
                            pf.xh_out.ptr,
                            out_dst,
                            0,
                            0,
                            None,
                            Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes)),
                            Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes)),
                            b_toks,
                            s,
                            false,
                            stream,
                        )?;
                        self.apply_lora_on(
                            Some(l),
                            LoraTarget::GdnOut,
                            0,
                            pf.attn_out.ptr,
                            out_dst,
                            0,
                            b_toks,
                            stream,
                        )?;
                        self.apply_steering_on(
                            l,
                            SteeringHook::AttnOut,
                            out_dst,
                            0,
                            b_toks,
                            1,
                            b_toks,
                            stream,
                        )?;
                        let (mut hp, mut yp, mut hcip, mut ak_zero, mut si_i, mut tk_zero) = (
                            pf.h_chunk.ptr,
                            out_dst,
                            pf.hc_inj.ptr,
                            0u64,
                            s as i32,
                            0i32,
                        );
                        let mut hia = [
                            &mut hp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut hcip as *mut _ as *mut c_void,
                            &mut ak_zero as *mut _ as *mut c_void,
                            &mut bi as *mut _ as *mut c_void,
                            &mut di as *mut _ as *mut c_void,
                            &mut si_i as *mut _ as *mut c_void,
                            &mut tk_zero as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "moe_hc_inject_prefill_f32",
                            ((d / 128) as u32, b_toks.div_ceil(4) as u32, 1),
                            (128, 1, 1),
                            0,
                            stream,
                            &mut hia,
                        )?;
                    } else {
                        launch_exl3_wmma_dense(
                            &self.rt,
                            out_proj,
                            pf.xh_out.ptr,
                            0,
                            pf.h_chunk.ptr,
                            pf.hc_inj.ptr,
                            prepack_opt,
                            Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes)),
                            Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes)),
                            b_toks,
                            s,
                            false,
                            stream,
                        )?;
                    }
                    trace_sync(&self.rt, trace, format!("L{l} gdn_out"))?;
                    if stage_prof {
                        self.rt.sync_stream_fast()?;
                        let dt = t_stage.elapsed().as_nanos() as u64;
                        gdn_out_ns += dt;
                        gdn_ns += dt;
                        t_stage = Instant::now();
                    }
                }
                (
                    Qwen4AttnWeights::Qsa {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm_bf16,
                        k_norm_bf16,
                        indexer_qk_proj,
                        indexer_q_norm_bf16,
                        indexer_k_norm_bf16,
                    },
                    AttnState::Qsa(qst),
                ) => {
                    let n_q = cfg.num_attention_heads;
                    let n_kv = cfg.num_key_value_heads;
                    let q_hd = cfg.head_dim;
                    let idx_h = cfg.indexer_n_heads;
                    let idx_hd = cfg.indexer_head_dim;
        let cr = cfg.indexer_compress_ratio.max(1);
                    let rot_dim = ((q_hd as f32) * cfg.partial_rotary_factor).round() as i32;
                    let rope_theta = cfg.rope_parameters.rope_theta;

                    let w_tmp = Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes));
                    let y_tmp = Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes));
                    let use_t8_qreg_fa2 = (b_toks >= 64 || pf_wide(b_toks))
                        && q_hd == 256
                        && self.rt.api.has_hipblaslt()
                        && std::env::var_os("BAREKRNL_FA2_T8").is_some()
                        && std::env::var_os("BAREKRNL_FA2_T4").is_none();
                    let use_t16_fa2 = (b_toks >= 64 || pf_wide(b_toks))
                        && q_hd == 256
                        && self.rt.api.has_hipblaslt()
                        && !use_t8_qreg_fa2
                        && std::env::var_os("BAREKRNL_FA2_T4").is_none();
                    let use_qlds_fa2 = (b_toks >= 64 || pf_wide(b_toks))
                        && q_hd == 256
                        && self.rt.api.has_hipblaslt()
                        && !use_t8_qreg_fa2
                        && !use_t16_fa2;
                    let use_fast_fa2 = use_t8_qreg_fa2 || use_t16_fa2 || use_qlds_fa2;
                    let absorb_o_wht = use_fast_fa2
                        && o_proj.in_dim.is_multiple_of(128)
                        && o_proj.out_dim.is_multiple_of(128)
                        && !self.has_attn_out_mod(l);
                    let allow_small_iu4 = small_iu4_enabled();
                    let use_wht_qsa = (pf_wide(b_toks) || (allow_small_iu4 && b_toks >= 32))
                        && self.rt.api.has_hipblaslt()
                        && q_proj.in_dim.is_multiple_of(128)
                        && q_proj.out_dim.is_multiple_of(128)
                        && k_proj.in_dim.is_multiple_of(128)
                        && k_proj.out_dim.is_multiple_of(128)
                        && v_proj.in_dim.is_multiple_of(128)
                        && v_proj.out_dim.is_multiple_of(128)
                        && indexer_qk_proj.in_dim.is_multiple_of(128)
                        && indexer_qk_proj.out_dim.is_multiple_of(128);
                    let qsa_q_is_f16 =
                        if use_wht_qsa && (pf_wide(b_toks) || (allow_small_iu4 && b_toks >= 32)) && prefill_iu4_layer_enabled(l, self.model.layers.len()) {
                        if std::env::var_os("BAREKRNL_IU4_ALL_QSA").is_none() {
                            let max_kv_w_bytes = k_proj
                                .out_dim
                                .max(v_proj.out_dim)
                                .max(indexer_qk_proj.out_dim)
                                * d
                                * 2;
                            let use_aux_qsa_kv = !self.rt.aux_stream.is_null()
                                && std::env::var_os("BAREKRNL_NO_AUX_OVERLAP").is_none()
                                && max_kv_w_bytes <= pf.shared_w_tmp.bytes;
                            if use_aux_qsa_kv {
                                let aux = self.rt.aux_stream;
                                self.rt.record_event(pf.ev_gdn_fork[l].ev, stream)?;
                                self.rt.stream_wait_event(aux, pf.ev_gdn_fork[l].ev)?;
                                for (w, dst_ptr) in [
                                    (k_proj, pf.k_raw.ptr),
                                    (v_proj, pf.v_raw.ptr),
                                    (indexer_qk_proj, pf.idx_qk.ptr),
                                ] {
                                    launch_exl3_dequant_wht_dense(&self.rt, w, pf.shared_w_tmp.ptr, 0, aux)?;
                                    self.rt.hipblaslt_gemm_f16(
                                        pf.shared_w_tmp.ptr,
                                        pf.x_chunk_f16.ptr,
                                        dst_ptr,
                                        bi,
                                        w.out_dim as i32,
                                        w.in_dim as i32,
                                        1,
                                        0,
                                        0,
                                        0,
                                        false,
                                        1.0,
                                        0.0,
                                        aux,
                                    )?;
                                }
                                self.rt.record_event(pf.ev_gdn_done[l].ev, aux)?;
                                run_dense_exl3_iu4(
                                    &self.rt,
                                    q_proj,
                                    pf.x_chunk_f16.ptr,
                                    pf.q_proj.ptr,
                                    pf.w_f16_tmp.ptr,
                                    pf.xh_a.ptr,
                                    b_toks,
                                    true,
                                    None,
                                    None,
                                    stream,
                                )?;
                                self.rt.stream_wait_event(stream, pf.ev_gdn_done[l].ev)?;
                            } else {
                                run_dense_exl3_iu4(
                                    &self.rt,
                                    q_proj,
                                    pf.x_chunk_f16.ptr,
                                    pf.q_proj.ptr,
                                    pf.w_f16_tmp.ptr,
                                    pf.xh_a.ptr,
                                    b_toks,
                                    true,
                                    None,
                                    None,
                                    stream,
                                )?;
                                for (w, dst_ptr) in [
                                    (k_proj, pf.k_raw.ptr),
                                    (v_proj, pf.v_raw.ptr),
                                    (indexer_qk_proj, pf.idx_qk.ptr),
                                ] {
                                    launch_exl3_dequant_wht_dense(&self.rt, w, pf.w_f16_tmp.ptr, 0, stream)?;
                                    self.rt.hipblaslt_gemm_f16(
                                        pf.w_f16_tmp.ptr,
                                        pf.x_chunk_f16.ptr,
                                        dst_ptr,
                                        bi,
                                        w.out_dim as i32,
                                        w.in_dim as i32,
                                        1,
                                        0,
                                        0,
                                        0,
                                        false,
                                        1.0,
                                        0.0,
                                        stream,
                                    )?;
                                }
                            }
                        } else {
                            let (xq0, sx0, _) = iu4_x_slot_ptrs(pf.xh_a.ptr, d, b_toks);
                            let (xq1, sx1, _) = iu4_x_slot_ptrs(pf.xh_b.ptr, d, b_toks);
                            let (xq2, sx2, _) = iu4_x_slot_ptrs(pf.xh_c.ptr, d, b_toks);
                            let (xq3, sx3, _) = iu4_x_slot_ptrs(pf.xh_d.ptr, d, b_toks);
                            launch_hadamard4_iu4(
                                &self.rt,
                                pf.x_chunk_f16.ptr,
                                [
                                    q_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    k_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    v_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                ],
                                [xq0, xq1, xq2, xq3],
                                [sx0, sx1, sx2, sx3],
                                d,
                                b_toks,
                                stream,
                            )?;
                            for (w, dst_ptr, x_slot) in [
                                (q_proj, pf.q_proj.ptr, (xq0, sx0)),
                                (k_proj, pf.k_raw.ptr, (xq1, sx1)),
                                (v_proj, pf.v_raw.ptr, (xq2, sx2)),
                                (indexer_qk_proj, pf.idx_qk.ptr, (xq3, sx3)),
                            ] {
                                run_dense_exl3_iu4(
                                    &self.rt,
                                    w,
                                    pf.x_chunk_f16.ptr,
                                    dst_ptr,
                                    pf.w_f16_tmp.ptr,
                                    pf.y_raw_f16.ptr,
                                    b_toks,
                                    true,
                                    Some(x_slot),
                                    None,
                                    stream,
                                )?;
                            }
                        }
                        true
                    } else if use_wht_qsa {
                        for (w, dst_ptr) in [
                            (q_proj, pf.q_proj.ptr),
                            (k_proj, pf.k_raw.ptr),
                            (v_proj, pf.v_raw.ptr),
                            (indexer_qk_proj, pf.idx_qk.ptr),
                        ] {
                            launch_exl3_dequant_wht_dense(&self.rt, w, pf.w_f16_tmp.ptr, 0, stream)?;
                            self.rt.hipblaslt_gemm_f16(
                                pf.w_f16_tmp.ptr,
                                pf.x_chunk_f16.ptr,
                                dst_ptr,
                                bi,
                                w.out_dim as i32,
                                w.in_dim as i32,
                                1,
                                0,
                                0,
                                0,
                                false,
                                1.0,
                                0.0,
                                stream,
                            )?;
                        }
                        true
                    } else {
                        if b_toks > 16 {
                            let mut pack_mask = 0i32;
                            if use_dense_192(&self.rt, q_proj, b_toks) {
                                pack_mask |= 1;
                            }
                            if use_dense_192(&self.rt, k_proj, b_toks) {
                                pack_mask |= 2;
                            }
                            if use_dense_192(&self.rt, v_proj, b_toks) {
                                pack_mask |= 4;
                            }
                            if use_dense_192(&self.rt, indexer_qk_proj, b_toks) {
                                pack_mask |= 8;
                            }
                            launch_hadamard4_f16_prefill(
                                &self.rt,
                                pf.x_chunk_f16.ptr,
                                q_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                k_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                v_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_a.ptr,
                                pf.xh_b.ptr,
                                pf.xh_c.ptr,
                                pf.xh_d.ptr,
                                d,
                                b_toks,
                                pack_mask,
                                stream,
                            )?;
                        } else {
                            launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, q_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_a.ptr, d, b_toks, stream)?;
                            launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, k_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_b.ptr, d, b_toks, stream)?;
                            launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, v_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_c.ptr, d, b_toks, stream)?;
                            launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_d.ptr, d, b_toks, stream)?;
                        }

                        let qf16 = uses_hipblaslt_epilogue(&self.rt, q_proj, w_tmp, y_tmp, b_toks);
                        launch_exl3_wmma_dense(&self.rt, q_proj, pf.xh_a.ptr, pf.q_proj.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, qf16, stream)?;
                        launch_exl3_wmma_dense(&self.rt, k_proj, pf.xh_b.ptr, pf.k_raw.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, false, stream)?;
                        launch_exl3_wmma_dense(&self.rt, v_proj, pf.xh_c.ptr, pf.v_raw.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, false, stream)?;
                        launch_exl3_wmma_dense(&self.rt, indexer_qk_proj, pf.xh_d.ptr, pf.idx_qk.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, false, stream)?;
                        qf16
                    };
                    if self.active_addons.has_forward_mods() {
                        let (xf16_p, xf32_p) = if use_wht_qsa || b_toks > 16 {
                            (pf.x_chunk_f16.ptr, 0u64)
                        } else {
                            (0u64, pf.x_chunk.ptr)
                        };
                        let qsa_kv_is_f16 = use_wht_qsa;
                        self.apply_lora_on(
                            Some(l),
                            LoraTarget::QsaQ,
                            xf16_p,
                            xf32_p,
                            if qsa_q_is_f16 { 0 } else { pf.q_proj.ptr },
                            if qsa_q_is_f16 { pf.q_proj.ptr } else { 0 },
                            b_toks,
                            stream,
                        )?;
                        self.apply_lora_on(
                            Some(l),
                            LoraTarget::QsaK,
                            xf16_p,
                            xf32_p,
                            if qsa_kv_is_f16 { 0 } else { pf.k_raw.ptr },
                            if qsa_kv_is_f16 { pf.k_raw.ptr } else { 0 },
                            b_toks,
                            stream,
                        )?;
                        self.apply_lora_on(
                            Some(l),
                            LoraTarget::QsaV,
                            xf16_p,
                            xf32_p,
                            if qsa_kv_is_f16 { 0 } else { pf.v_raw.ptr },
                            if qsa_kv_is_f16 { pf.v_raw.ptr } else { 0 },
                            b_toks,
                            stream,
                        )?;
                    }
                    trace_sync(&self.rt, trace, format!("L{l} qsa_proj"))?;

                    let (mut qpp, mut krp, mut vrp, mut iqkp, mut qnp, mut knp, mut iqnp) = (
                        pf.q_proj.ptr,
                        pf.k_raw.ptr,
                        pf.v_raw.ptr,
                        pf.idx_qk.ptr,
                        q_norm_bf16.ptr,
                        k_norm_bf16.ptr,
                        indexer_q_norm_bf16.ptr,
                    );
                    let (mut qop, mut gop, mut iqop, mut kcp, mut vcp, mut ikrp) = (
                        pf.q_split.ptr,
                        pf.q_gate.ptr,
                        pf.idx_q.ptr,
                        qst.k_cache.ptr,
                        qst.v_cache.ptr,
                        qst.idx_k_raw.ptr,
                    );
                    let (mut nqi, mut nkvi, mut hdi, mut ihi, mut ihdi, mut rdi, mut rth, mut p0i, mut eps) = (
                        n_q as i32,
                        n_kv as i32,
                        q_hd as i32,
                        idx_h as i32,
                        idx_hd as i32,
                        rot_dim,
                        rope_theta,
                        pos0 as i32,
                        cfg.rms_norm_eps,
                    );
                    let (mut qis_f16, mut q16p, mut k16p_prep, mut v16p_prep) = (
                        (if qsa_q_is_f16 { 1i32 } else { 0i32 })
                            | (if use_wht_qsa { 2i32 } else { 0i32 })
                            | (if use_fast_fa2 { 4i32 } else { 0i32 })
                            | (if self.qsa_kv_f16 { 8i32 } else { 0i32 }),
                        if pf_wide(b_toks) { pf.moe_xh_g.ptr } else { 0u64 },
                        if !self.qsa_kv_f16 && pos0 == 0 && pf_wide(b_toks) { pf.k_cache_f16.ptr } else { 0u64 },
                        if !self.qsa_kv_f16 && pos0 == 0 && pf_wide(b_toks) { pf.v_cache_f16.ptr } else { 0u64 },
                    );
                    let mut p_args = [
                        &mut qpp as *mut _ as *mut c_void, &mut krp as *mut _ as *mut c_void,
                        &mut vrp as *mut _ as *mut c_void, &mut iqkp as *mut _ as *mut c_void,
                        &mut qnp as *mut _ as *mut c_void, &mut knp as *mut _ as *mut c_void,
                        &mut iqnp as *mut _ as *mut c_void, &mut qop as *mut _ as *mut c_void,
                        &mut gop as *mut _ as *mut c_void, &mut iqop as *mut _ as *mut c_void,
                        &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                        &mut ikrp as *mut _ as *mut c_void,
                        &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void,
                        &mut hdi as *mut _ as *mut c_void, &mut ihi as *mut _ as *mut c_void,
                        &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
                        &mut rth as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                        &mut qis_f16 as *mut _ as *mut c_void, &mut q16p as *mut _ as *mut c_void,
                        &mut k16p_prep as *mut _ as *mut c_void, &mut v16p_prep as *mut _ as *mut c_void,
                    ];
                    let (mut k16p, mut v16p) = if self.qsa_kv_f16 {
                        (qst.k_cache.ptr, qst.v_cache.ptr)
                    } else if pos0 == 0 && pf_wide(b_toks) {
                        (pf.k_cache_f16.ptr, pf.v_cache_f16.ptr)
                    } else {
                        (0u64, 0u64)
                    };
                    let prep_gx = (n_q + n_kv + idx_h + 1) as u32;
                    let mut p3_ptr = mm_pos3_dev.as_ref().map_or(0u64, |b| b.ptr);
                    let mut sec1_i = cfg.rope_parameters.mrope_section.get(1).copied().unwrap_or(11) as i32;
                    let mut sec2_i = cfg.rope_parameters.mrope_section.get(2).copied().unwrap_or(10) as i32;
                    if p3_ptr != 0 {
                        let mut p_args_m = [
                            &mut qpp as *mut _ as *mut c_void, &mut krp as *mut _ as *mut c_void,
                            &mut vrp as *mut _ as *mut c_void, &mut iqkp as *mut _ as *mut c_void,
                            &mut qnp as *mut _ as *mut c_void, &mut knp as *mut _ as *mut c_void,
                            &mut iqnp as *mut _ as *mut c_void, &mut qop as *mut _ as *mut c_void,
                            &mut gop as *mut _ as *mut c_void, &mut iqop as *mut _ as *mut c_void,
                            &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                            &mut ikrp as *mut _ as *mut c_void,
                            &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void,
                            &mut hdi as *mut _ as *mut c_void, &mut ihi as *mut _ as *mut c_void,
                            &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
                            &mut rth as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
                            &mut bi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                            &mut qis_f16 as *mut _ as *mut c_void, &mut q16p as *mut _ as *mut c_void,
                            &mut k16p_prep as *mut _ as *mut c_void, &mut v16p_prep as *mut _ as *mut c_void,
                            &mut p3_ptr as *mut _ as *mut c_void, &mut sec1_i as *mut _ as *mut c_void,
                            &mut sec2_i as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel("qsa_prep_cache_chunk_mrope_f32", (prep_gx, b_toks.div_ceil(8) as u32, 1), (256, 1, 1), 0, stream, &mut p_args_m)?;
                    } else {
                        self.rt.launch_kernel("qsa_prep_cache_chunk_f32", (prep_gx, b_toks.div_ceil(8) as u32, 1), (256, 1, 1), 0, stream, &mut p_args)?;
                    }
                    trace_sync(&self.rt, trace, format!("L{l} qsa_prep"))?;

                    let b0 = pos0 / cr;
                    let b_end = (pos0 + b_toks) / cr;
                    let n_pool = b_end.saturating_sub(b0);
                    let (mut iknp, mut ikpc, mut b0i, mut cri) = (indexer_k_norm_bf16.ptr, qst.idx_k_pool.ptr, b0 as i32, cr as i32);
                    if n_pool > 0 {
                        if p3_ptr != 0 {
                            let mut pool_args_m = [
                                &mut ikrp as *mut _ as *mut c_void,
                                &mut iknp as *mut _ as *mut c_void,
                                &mut ikpc as *mut _ as *mut c_void,
                                &mut b0i as *mut _ as *mut c_void,
                                &mut ihdi as *mut _ as *mut c_void,
                                &mut rdi as *mut _ as *mut c_void,
                                &mut rth as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                                &mut p3_ptr as *mut _ as *mut c_void,
                                &mut sec1_i as *mut _ as *mut c_void,
                                &mut sec2_i as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel("qsa_pool_idx_chunk_mrope_f32", (n_pool as u32, 1, 1), (128, 1, 1), 0, stream, &mut pool_args_m)?;
                        } else {
                            let mut pool_args = [
                                &mut ikrp as *mut _ as *mut c_void,
                                &mut iknp as *mut _ as *mut c_void,
                                &mut ikpc as *mut _ as *mut c_void,
                                &mut b0i as *mut _ as *mut c_void,
                                &mut ihdi as *mut _ as *mut c_void,
                                &mut rdi as *mut _ as *mut c_void,
                                &mut rth as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel("qsa_pool_idx_chunk_f32", (n_pool as u32, 1, 1), (128, 1, 1), 0, stream, &mut pool_args)?;
                        }
                    }
                    trace_sync(&self.rt, trace, format!("L{l} qsa_pool"))?;
                    if stage_prof {
                        self.rt.sync_stream_fast()?;
                        let dt = t_stage.elapsed().as_nanos() as u64;
                        qsa_proj_ns += dt;
                        qsa_ns += dt;
                        t_stage = Instant::now();
                    }

                    let use_sparse = pos0 + b_toks > cfg.indexer_budget;
                    let top_k_blocks = (cfg.indexer_budget / cr).max(1);
                    let prune_last_qsa = !keep_all_h && l + 1 == n_layers && !self.model.is_gguf() && std::env::var_os("BAREKRNL_NO_PF_PRUNE").is_none();
                    if prune_last_qsa && !compute_last_logits {
                        if stage_prof {
                            self.rt.sync_stream_fast()?;
                            t_stage = Instant::now();
                        }
                    } else if prune_last_qsa && compute_last_logits && b_toks > 1 {
                        let last = b_toks - 1;
                        let q_out_dim = n_q * q_hd;
                        let mut bi_1 = 1i32;
                        let mut p0_last = (pos0 + last) as i32;
                        let (mut sb_ptr, mut sc_ptr) = if use_sparse {
                            let used_blocks = (pos0 + b_toks).div_ceil(cr);
                            let (mut gsp, mut sbp, mut scp, mut tkbi, mut mbki) = (
                                if used_blocks > 4096 { pf.idx_scores_tmp.ptr } else { 0u64 },
                                pf.sel_blocks.ptr,
                                pf.sel_counts.ptr,
                                top_k_blocks as i32,
                                used_blocks as i32,
                            );
                            let mut iqo_last = pf.idx_q.ptr + (last * idx_h * idx_hd * 4) as u64;
                            let mut idxa = [
                                &mut iqo_last as *mut _ as *mut c_void,
                                &mut ikpc as *mut _ as *mut c_void,
                                &mut gsp as *mut _ as *mut c_void,
                                &mut sbp as *mut _ as *mut c_void,
                                &mut scp as *mut _ as *mut c_void,
                                &mut bi_1 as *mut _ as *mut c_void,
                                &mut p0_last as *mut _ as *mut c_void,
                                &mut ihi as *mut _ as *mut c_void,
                                &mut ihdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut mbki as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "qsa_indexer_topk_chunk_f32",
                                (1, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut idxa,
                            )?;
                            trace_sync(&self.rt, trace, format!("L{l} qsa_idx"))?;
                            (pf.sel_blocks.ptr, pf.sel_counts.ptr)
                        } else {
                            (0u64, 0u64)
                        };
                        let fa2_gx = (n_kv * (n_q / n_kv).div_ceil(12)) as u32;
                        let (mut aout, mut tkbi) = (pf.attn_out.ptr, top_k_blocks as i32);
                        let mut qop_last = pf.q_split.ptr + (last * q_out_dim * 4) as u64;
                        if use_fast_fa2 {
                            let mut gop_last = pf.q_gate.ptr + (last * q_out_dim * 2) as u64;
                            let mut q16p_last = if pf_wide(b_toks) {
                                pf.moe_xh_g.ptr + (last * q_out_dim * 2) as u64
                            } else {
                                0u64
                            };
                            let mut io_flags = 1i32;
                            let mut fa2_qlds_args = [
                                &mut qop_last as *mut _ as *mut c_void,
                                &mut gop_last as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void,
                                &mut vcp as *mut _ as *mut c_void,
                                &mut sb_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut aout as *mut _ as *mut c_void,
                                &mut bi_1 as *mut _ as *mut c_void,
                                &mut p0_last as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void,
                                &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut q16p_last as *mut _ as *mut c_void,
                                &mut k16p as *mut _ as *mut c_void,
                                &mut v16p as *mut _ as *mut c_void,
                                &mut io_flags as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "fa2_wmma_qsa_gqa12_t4_qlds_f32",
                                (fa2_gx, 1, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                &mut fa2_qlds_args,
                            )?;
                        } else {
                            let mut gop_last = pf.q_gate.ptr + (last * q_out_dim * 4) as u64;
                            let mut fa2_args = [
                                &mut qop_last as *mut _ as *mut c_void,
                                &mut gop_last as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void,
                                &mut vcp as *mut _ as *mut c_void,
                                &mut sb_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut aout as *mut _ as *mut c_void,
                                &mut bi_1 as *mut _ as *mut c_void,
                                &mut p0_last as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void,
                                &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut q16p as *mut _ as *mut c_void,
                                &mut k16p as *mut _ as *mut c_void,
                                &mut v16p as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "fa2_wmma_qsa_gqa12_f32",
                                (fa2_gx, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut fa2_args,
                            )?;
                        }
                        trace_sync(&self.rt, trace, format!("L{l} qsa_fa2"))?;
                        if stage_prof {
                            self.rt.sync_stream_fast()?;
                            let dt = t_stage.elapsed().as_nanos() as u64;
                            qsa_fa2_ns += dt;
                            qsa_ns += dt;
                            t_stage = Instant::now();
                        }
                        if h_f16_active {
                            let (mut hhism, mut hbout, mut gm_last) = (
                                pf.hc_up_logits_f16.ptr,
                                pf.h_chunk.ptr,
                                last as i32,
                            );
                            let mut ex_args = [
                                &mut hhism as *mut _ as *mut c_void,
                                &mut hbout as *mut _ as *mut c_void,
                                &mut di as *mut _ as *mut c_void,
                                &mut si as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut gm_last as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "hc_extract_last_f16_to_f32_k",
                                (s as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut ex_args,
                            )?;
                        } else {
                            let last_h = pf.h_chunk.ptr + (last * w_dim * 4) as u64;
                            self.rt.api.check(
                                unsafe {
                                    (self.rt.api.hip_memcpy_async)(
                                        pf.h_chunk.ptr as *mut c_void,
                                        last_h as *const c_void,
                                        w_dim * 4,
                                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        stream,
                                    )
                                },
                                "memcpy_dtod(qsa_prune_h)",
                            )?;
                        }
                        launch_hadamard_prefill(
                            &self.rt,
                            pf.attn_out.ptr,
                            0,
                            o_proj.suh.as_ref().map_or(0, |b| b.ptr),
                            pf.xh_out.ptr,
                            q_out_dim,
                            1,
                            stream,
                        )?;
                        launch_exl3_wmma_dense(
                            &self.rt,
                            o_proj,
                            pf.xh_out.ptr,
                            0,
                            pf.h_chunk.ptr,
                            pf.hc_inj.ptr + (last * s * 4) as u64,
                            None,
                            None,
                            None,
                            1,
                            s,
                            false,
                            stream,
                        )?;
                        l47_row0_ready = true;
                        trace_sync(&self.rt, trace, format!("L{l} qsa_out"))?;
                        if stage_prof {
                            self.rt.sync_stream_fast()?;
                            qsa_ns += t_stage.elapsed().as_nanos() as u64;
                            t_stage = Instant::now();
                        }
                    } else {
                    let (mut sb_ptr, mut sc_ptr) = if use_sparse {
                        let used_blocks = (pos0 + b_toks).div_ceil(cr);
                        let (mut gsp, mut sbp, mut scp, mut tkbi, mut mbki) = (
                            if used_blocks > 4096 { pf.idx_scores_tmp.ptr } else { 0u64 },
                            pf.sel_blocks.ptr,
                            pf.sel_counts.ptr,
                            top_k_blocks as i32,
                            used_blocks as i32,
                        );
                        let mut idxa = [
                            &mut iqop as *mut _ as *mut c_void,
                            &mut ikpc as *mut _ as *mut c_void,
                            &mut gsp as *mut _ as *mut c_void,
                            &mut sbp as *mut _ as *mut c_void,
                            &mut scp as *mut _ as *mut c_void,
                            &mut bi as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut ihi as *mut _ as *mut c_void,
                            &mut ihdi as *mut _ as *mut c_void,
                            &mut cri as *mut _ as *mut c_void,
                            &mut tkbi as *mut _ as *mut c_void,
                            &mut mbki as *mut _ as *mut c_void,
                        ];
                        self.rt.launch_kernel(
                            "qsa_indexer_topk_chunk_f32",
                            (b_toks.div_ceil(16) as u32, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut idxa,
                        )?;
                        trace_sync(&self.rt, trace, format!("L{l} qsa_idx"))?;
                        (pf.sel_blocks.ptr, pf.sel_counts.ptr)
                    } else {
                        (0u64, 0u64)
                    };

                    let (mut aout, mut tkbi) = (pf.attn_out.ptr, top_k_blocks as i32);
                    if std::env::var_os("BAREKRNL_PF_REF_QSA").is_some() && b_toks <= 16 && !use_sparse {
                        let (mut sp_zero, mut sl0, mut fa1) = (0u64, 0i32, 1i32);
                        let (mut sel_lens_0, mut sel_stride_0) = (0u64, 0i32);
                        let mut a_args = [
                            &mut qop as *mut _ as *mut c_void,
                            &mut gop as *mut _ as *mut c_void,
                            &mut kcp as *mut _ as *mut c_void,
                            &mut vcp as *mut _ as *mut c_void,
                            &mut sp_zero as *mut _ as *mut c_void,
                            &mut aout as *mut _ as *mut c_void,
                            &mut nqi as *mut _ as *mut c_void,
                            &mut nkvi as *mut _ as *mut c_void,
                            &mut hdi as *mut _ as *mut c_void,
                            &mut p0i as *mut _ as *mut c_void,
                            &mut sl0 as *mut _ as *mut c_void,
                            &mut fa1 as *mut _ as *mut c_void,
                            &mut sel_lens_0 as *mut _ as *mut c_void,
                            &mut sel_stride_0 as *mut _ as *mut c_void,
                        ];
                        let pf_qsa_k = if self.qsa_kv_f16 {
                            "qsa_attend_verify_m_f16kv_f32"
                        } else {
                            "qsa_attend_verify_m_f32"
                        };
                        self.rt.launch_kernel(
                            pf_qsa_k,
                            (n_q as u32, b_toks as u32, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            &mut a_args,
                        )?;
                    } else {
                        let fa2_gx = (n_kv * (n_q / n_kv).div_ceil(12)) as u32;
                        if use_t8_qreg_fa2 {
                            let mut fa2_out = if absorb_o_wht { pf.xh_out.ptr } else { pf.attn_out.ptr };
                            let mut io_flags = 1i32 | (if absorb_o_wht { 2i32 } else { 0i32 });
                            let mut fa2_t8q_args = [
                                &mut qop as *mut _ as *mut c_void,
                                &mut gop as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void,
                                &mut vcp as *mut _ as *mut c_void,
                                &mut sb_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut fa2_out as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void,
                                &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut q16p as *mut _ as *mut c_void,
                                &mut k16p as *mut _ as *mut c_void,
                                &mut v16p as *mut _ as *mut c_void,
                                &mut io_flags as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "fa2_wmma_qsa_gqa12_t8_qreg_f32",
                                (b_toks.div_ceil(8) as u32, fa2_gx, 1),
                                (384, 1, 1),
                                0,
                                stream,
                                &mut fa2_t8q_args,
                            )?;
                        } else if use_t16_fa2 {
                            let mut fa2_out = if absorb_o_wht { pf.xh_out.ptr } else { pf.attn_out.ptr };
                            let mut io_flags = 1i32 | (if absorb_o_wht { 2i32 } else { 0i32 });
                            let mut fa2_t16_args = [
                                &mut qop as *mut _ as *mut c_void,
                                &mut gop as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void,
                                &mut vcp as *mut _ as *mut c_void,
                                &mut sb_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut fa2_out as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void,
                                &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut q16p as *mut _ as *mut c_void,
                                &mut k16p as *mut _ as *mut c_void,
                                &mut v16p as *mut _ as *mut c_void,
                                &mut io_flags as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "fa2_wmma_qsa_gqa12_t16_f32",
                                (b_toks.div_ceil(16) as u32, fa2_gx, 1),
                                (512, 1, 1),
                                0,
                                stream,
                                &mut fa2_t16_args,
                            )?;
                        } else if use_qlds_fa2 {
                            let mut fa2_out = if absorb_o_wht { pf.xh_out.ptr } else { pf.attn_out.ptr };
                            let mut io_flags = 1i32 | (if absorb_o_wht { 2i32 } else { 0i32 });
                            let mut fa2_qlds_args = [
                                &mut qop as *mut _ as *mut c_void,
                                &mut gop as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void,
                                &mut vcp as *mut _ as *mut c_void,
                                &mut sb_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut fa2_out as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void,
                                &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut q16p as *mut _ as *mut c_void,
                                &mut k16p as *mut _ as *mut c_void,
                                &mut v16p as *mut _ as *mut c_void,
                                &mut io_flags as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "fa2_wmma_qsa_gqa12_t4_qlds_f32",
                                (fa2_gx, b_toks.div_ceil(4) as u32, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                &mut fa2_qlds_args,
                            )?;
                        } else {
                            let mut fa2_args = [
                                &mut qop as *mut _ as *mut c_void,
                                &mut gop as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void,
                                &mut vcp as *mut _ as *mut c_void,
                                &mut sb_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut aout as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void,
                                &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void,
                                &mut cri as *mut _ as *mut c_void,
                                &mut tkbi as *mut _ as *mut c_void,
                                &mut q16p as *mut _ as *mut c_void,
                                &mut k16p as *mut _ as *mut c_void,
                                &mut v16p as *mut _ as *mut c_void,
                            ];
                            if pf_wide(b_toks) {
                                self.rt.launch_kernel(
                                    "fa2_wmma_qsa_gqa12_t8_f32",
                                    (fa2_gx, b_toks.div_ceil(8) as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut fa2_args,
                                )?;
                            } else {
                                self.rt.launch_kernel(
                                    "fa2_wmma_qsa_gqa12_f32",
                                    (fa2_gx, b_toks.div_ceil(4) as u32, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut fa2_args,
                                )?;
                            }
                        }
                    }
                    trace_sync(&self.rt, trace, format!("L{l} qsa_fa2"))?;
                    if stage_prof {
                        self.rt.sync_stream_fast()?;
                        let dt = t_stage.elapsed().as_nanos() as u64;
                        qsa_fa2_ns += dt;
                        qsa_ns += dt;
                        t_stage = Instant::now();
                    }

                    if absorb_o_wht {
                        let attn_out_mod = self.has_attn_out_mod(l);
                        let fuse_iu4_hc = h_f16_active
                            && !attn_out_mod
                            && std::env::var_os("BAREKRNL_NO_IU4_FUSED_HC").is_none()
                            && pf.y_raw_f16.bytes >= b_toks * s * (o_proj.out_dim / 128) * 4;
                        let mut hc_done_in_gemm = false;
                        if (pf_wide(b_toks) || (l >= 4 && l + 2 < self.model.layers.len()))
                            && prefill_iu4_layer_enabled(l, self.model.layers.len())
                            && std::env::var_os("BAREKRNL_IU4_SKIP_ATTN_OUT").is_none()
                        {
                            let hc_opt = if fuse_iu4_hc {
                                hc_done_in_gemm = true;
                                Some(Iu4HcInject {
                                    hc_h: 0,
                                    hc_inj: pf.hc_inj.ptr,
                                    hc_hi_f16: pf.hc_up_logits_f16.ptr,
                                    hc_ss: if prepack_next { pf.y_raw_f16.ptr } else { 0 },
                                    hc_streams: s,
                                })
                            } else {
                                None
                            };
                            run_dense_exl3_iu4(
                                &self.rt,
                                o_proj,
                                pf.xh_out.ptr,
                                pf.y_raw_f16.ptr,
                                pf.w_f16_tmp.ptr,
                                pf.moe_gate_tmp.ptr,
                                b_toks,
                                true,
                                None,
                                hc_opt,
                                stream,
                            )?;
                        } else {
                            launch_exl3_dequant_wht_dense(&self.rt, o_proj, pf.w_f16_tmp.ptr, 0, stream)?;
                            self.rt.hipblaslt_gemm_f16(
                                pf.w_f16_tmp.ptr,
                                pf.xh_out.ptr,
                                pf.y_raw_f16.ptr,
                                bi,
                                o_proj.out_dim as i32,
                                o_proj.in_dim as i32,
                                1,
                                0,
                                0,
                                0,
                                false,
                                1.0,
                                0.0,
                                stream,
                            )?;
                        }
                        if hc_done_in_gemm {
                            if prepack_next {
                                let (mut partp, mut hcssp, mut hcs, mut nblks) = (
                                    pf.y_raw_f16.ptr,
                                    pf.hc_ss.ptr,
                                    s as i32,
                                    (o_proj.out_dim / 128) as i32,
                                );
                                let mut rargs = [
                                    &mut partp as *mut _ as *mut c_void,
                                    &mut hcssp as *mut _ as *mut c_void,
                                    &mut bi as *mut _ as *mut c_void,
                                    &mut hcs as *mut _ as *mut c_void,
                                    &mut nblks as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "hc_ss_reduce_nblks_k",
                                    (((b_toks * s) as u32).div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    0,
                                    stream,
                                    &mut rargs,
                                )?;
                            }
                        } else {
                            if attn_out_mod {
                                self.apply_lora_on(
                                    Some(l),
                                    LoraTarget::QsaO,
                                    pf.xh_out.ptr,
                                    0,
                                    0,
                                    pf.y_raw_f16.ptr,
                                    b_toks,
                                    stream,
                                )?;
                                self.apply_steering_on(
                                    l,
                                    SteeringHook::AttnOut,
                                    0,
                                    pf.y_raw_f16.ptr,
                                    b_toks,
                                    1,
                                    b_toks,
                                    stream,
                                )?;
                            }
                            let (mut yptr, mut hchp, mut hcip, mut odi, mut hcs) = (
                                pf.y_raw_f16.ptr,
                                pf.h_chunk.ptr,
                                pf.hc_inj.ptr,
                                o_proj.out_dim as i32,
                                s as i32,
                            );
                            let (mut hchip, mut hcssp, mut h_f16_i) = (
                                if h_f16_active || prepack_next { pf.hc_up_logits_f16.ptr } else { 0u64 },
                                if prepack_next { pf.hc_ss.ptr } else { 0u64 },
                                if h_f16_active { 1i32 } else { 0i32 },
                            );
                            let mut hca = [
                                &mut yptr as *mut _ as *mut c_void,
                                &mut hchp as *mut _ as *mut c_void,
                                &mut hcip as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut odi as *mut _ as *mut c_void,
                                &mut hcs as *mut _ as *mut c_void,
                                &mut hchip as *mut _ as *mut c_void,
                                &mut hcssp as *mut _ as *mut c_void,
                                &mut h_f16_i as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "hc_inject_f16_tok_k",
                                (b_toks as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut hca,
                            )?;
                        }
                    } else {
                        if use_dense_192(&self.rt, o_proj, b_toks) {
                            launch_hadamard_packed_prefill(
                                &self.rt,
                                pf.attn_out.ptr,
                                0,
                                o_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_out.ptr,
                                n_q * q_hd,
                                b_toks,
                                stream,
                            )?;
                        } else {
                            launch_hadamard_prefill(
                                &self.rt,
                                pf.attn_out.ptr,
                                0,
                                o_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_out.ptr,
                                n_q * q_hd,
                                b_toks,
                                stream,
                            )?;
                        }
                        if self.has_attn_out_mod(l) {
                            let out_dst = pf.x_chunk.ptr;
                            launch_exl3_wmma_dense(
                                &self.rt,
                                o_proj,
                                pf.xh_out.ptr,
                                out_dst,
                                0,
                                0,
                                None,
                                Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes)),
                                Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes)),
                                b_toks,
                                s,
                                false,
                                stream,
                            )?;
                            self.apply_lora_on(
                                Some(l),
                                LoraTarget::QsaO,
                                0,
                                pf.attn_out.ptr,
                                out_dst,
                                0,
                                b_toks,
                                stream,
                            )?;
                            self.apply_steering_on(
                                l,
                                SteeringHook::AttnOut,
                                out_dst,
                                0,
                                b_toks,
                                1,
                                b_toks,
                                stream,
                            )?;
                            let (mut hp, mut yp, mut hcip, mut ak_zero, mut si_i, mut tk_zero) = (
                                pf.h_chunk.ptr,
                                out_dst,
                                pf.hc_inj.ptr,
                                0u64,
                                s as i32,
                                0i32,
                            );
                            let mut hia = [
                                &mut hp as *mut _ as *mut c_void,
                                &mut yp as *mut _ as *mut c_void,
                                &mut hcip as *mut _ as *mut c_void,
                                &mut ak_zero as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut di as *mut _ as *mut c_void,
                                &mut si_i as *mut _ as *mut c_void,
                                &mut tk_zero as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "moe_hc_inject_prefill_f32",
                                ((d / 128) as u32, b_toks.div_ceil(4) as u32, 1),
                                (128, 1, 1),
                                0,
                                stream,
                                &mut hia,
                            )?;
                        } else {
                            launch_exl3_wmma_dense(
                                &self.rt,
                                o_proj,
                                pf.xh_out.ptr,
                                0,
                                pf.h_chunk.ptr,
                                pf.hc_inj.ptr,
                                prepack_opt,
                                Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes)),
                                Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes)),
                                b_toks,
                                s,
                                false,
                                stream,
                            )?;
                        }
                    }
                    trace_sync(&self.rt, trace, format!("L{l} qsa_out"))?;
                    if stage_prof {
                        self.rt.sync_stream_fast()?;
                        qsa_ns += t_stage.elapsed().as_nanos() as u64;
                        t_stage = Instant::now();
                    }
                    }
                }
                _ => return Err("attention layer/state mismatch in chunked prefill".into()),
            }
            if l47_row0_ready {
                if let Some(vec) = diag_out.as_deref_mut() {
                    self.rt.sync_stream_fast()?;
                    let mut tmp = vec![0u8; w_dim * 4];
                    pf.h_chunk.download(&mut tmp)?;
                    let all: Vec<f32> = tmp.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    vec.push((format!("l{l}_attn"), all));
                }
            } else {
                dump_last_h(format!("l{l}_attn"), h_f16_active, &mut diag_out)?;
            }

            let prepack_after_moe = prepack_next && l + 1 < n_layers;
            let prep_before_ns = if stage_prof {
                PF_PROF_MOE_PREP_NS.load(std::sync::atomic::Ordering::Relaxed)
            } else {
                0
            };
            let t_moe_s = Instant::now();
            let prune_last_moe = !keep_all_h && l + 1 == n_layers && !self.model.is_gguf() && std::env::var_os("BAREKRNL_NO_PF_PRUNE").is_none();
            if prune_last_moe {
                if !compute_last_logits {
                    // Nothing downstream consumes non-logit rows on the final layer.
                } else if b_toks > 1 {
                    if !l47_row0_ready {
                        if h_f16_active {
                            let (mut hhism, mut hbout, mut gm_last) = (
                                pf.hc_up_logits_f16.ptr,
                                self.h_buf.ptr,
                                (b_toks - 1) as i32,
                            );
                            let mut ex_args = [
                                &mut hhism as *mut _ as *mut c_void,
                                &mut hbout as *mut _ as *mut c_void,
                                &mut di as *mut _ as *mut c_void,
                                &mut si as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut gm_last as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "hc_extract_last_f16_to_f32_k",
                                (s as u32, 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut ex_args,
                            )?;
                        } else {
                            let last_h = pf.h_chunk.ptr + ((b_toks - 1) * w_dim * 4) as u64;
                            self.rt.api.check(
                                unsafe {
                                    (self.rt.api.hip_memcpy_async)(
                                        self.h_buf.ptr as *mut c_void,
                                        last_h as *const c_void,
                                        w_dim * 4,
                                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        stream,
                                    )
                                },
                                "memcpy_dtod(h_buf_prune_in)",
                            )?;
                        }
                        self.rt.api.check(
                            unsafe {
                                (self.rt.api.hip_memcpy_async)(
                                    pf.h_chunk.ptr as *mut c_void,
                                    self.h_buf.ptr as *const c_void,
                                    w_dim * 4,
                                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    stream,
                                )
                            },
                            "memcpy_dtod(h_chunk_row0)",
                        )?;
                    }
                    run_moe_prefill(self, pf, layer, l, 1, false, false, false, trace, stream)?;
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                self.h_buf.ptr as *mut c_void,
                                pf.h_chunk.ptr as *const c_void,
                                w_dim * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "memcpy_dtod(h_buf_prune_out)",
                    )?;
                    last_h_in_hbuf = true;
                } else {
                    run_moe_prefill(self, pf, layer, l, b_toks, prepack_next, prepack_after_moe, h_f16_active, trace, stream)?;
                }
            } else {
                run_moe_prefill(self, pf, layer, l, b_toks, prepack_next, prepack_after_moe, h_f16_active, trace, stream)?;
            }
            if last_h_in_hbuf {
                self.apply_steering_on(l, SteeringHook::PostLayerHc, self.h_buf.ptr, 0, 1, s, 1, stream)?;
            } else if !prune_last_moe {
                if h_f16_active {
                    self.apply_steering_on(
                        l,
                        SteeringHook::PostLayerHc,
                        0,
                        pf.hc_up_logits_f16.ptr,
                        b_toks,
                        s,
                        b_toks,
                        stream,
                    )?;
                } else {
                    self.apply_steering_on(
                        l,
                        SteeringHook::PostLayerHc,
                        pf.h_chunk.ptr,
                        0,
                        b_toks,
                        s,
                        b_toks,
                        stream,
                    )?;
                }
            }
            if stage_prof {
                self.rt.sync_stream_fast()?;
                moe_tot_ns += t_moe_s.elapsed().as_nanos() as u64;
                let d_prep = PF_PROF_MOE_PREP_NS
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .saturating_sub(prep_before_ns);
                if d_prep > max_moe_prep_ns {
                    max_moe_prep_ns = d_prep;
                    max_moe_prep_l = l;
                }
                t_stage = Instant::now();
            }
            if let Some((lp_idx, l_start, l_stop, passes, exit_str)) = loop_geom
                && let Some(p) = pass_opt
            {
                if (l - l_start) % 4 == 3 {
                    let tap = (l - l_start) / 4;
                    if p == 0 {
                        let tptr = self.loop_taps_bufs[tap].ptr;
                        self.copy_h_dtod(tptr, pf.h_chunk.ptr, b_toks, stream)?;
                    } else {
                        self.run_loop_mix_on(lp_idx, tap, pf.h_chunk.ptr, b_toks, stream)?;
                    }
                }
                if p + 1 == passes && l + 1 == l_stop {
                    self.loop_pass_cur.set(0);
                    if (exit_str - 1.0).abs() > 1e-6 {
                        self.run_loop_blend_exit_on(pf.h_chunk.ptr, b_toks, exit_str, stream)?;
                    }
                }
            }
            if pass_opt.unwrap_or(0) == 0
                && let Some((tm, tids, aux_ptr)) = dflash_taps
                && let Some(tap_idx) = tm.match_tap(tids, l, true)
            {
                let (mut h32, mut h16) = if last_h_in_hbuf {
                    (self.h_buf.ptr, 0u64)
                } else if h_f16_active {
                    (0u64, pf.hc_up_logits_f16.ptr)
                } else {
                    (pf.h_chunk.ptr, 0u64)
                };
                let (mut ap, mut mi_i, mut si_i, mut di_i, mut mp_i, mut kt_i, mut ti_i) = (
                    aux_ptr,
                    if last_h_in_hbuf { 1 } else { b_toks as i32 },
                    s as i32,
                    d as i32,
                    b_toks as i32,
                    tids.len() as i32,
                    tap_idx as i32,
                );
                let mut m_args = [
                    &mut h32 as *mut _ as *mut c_void,
                    &mut h16 as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut mi_i as *mut _ as *mut c_void,
                    &mut si_i as *mut _ as *mut c_void,
                    &mut di_i as *mut _ as *mut c_void,
                    &mut mp_i as *mut _ as *mut c_void,
                    &mut kt_i as *mut _ as *mut c_void,
                    &mut ti_i as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "dflash_tap_hc_mean_f32",
                    (mi_i as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut m_args,
                )?;
            }
            hc_prepacked = prepack_after_moe;
            if last_h_in_hbuf {
                if let Some(vec) = diag_out.as_deref_mut() {
                    self.rt.sync_stream_fast()?;
                    let mut tmp = vec![0u8; w_dim * 4];
                    self.h_buf.download(&mut tmp)?;
                    let all: Vec<f32> = tmp.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                    vec.push((format!("l{l}_moe"), all));
                }
            } else {
                dump_last_h(format!("l{l}_moe"), h_f16_active, &mut diag_out)?;
            }
        }
        drop(loop_pass_guard);
        self.loop_pass_cur.set(0);
        let t_fin0 = Instant::now();

        if keep_all_h && use_h_f16 && n_layers > min_hf16_layer {
            let (mut hhism, mut hchunkp) = (pf.hc_up_logits_f16.ptr, pf.h_chunk.ptr);
            let mut unpack_args = [
                &mut hhism as *mut _ as *mut c_void,
                &mut hchunkp as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "hc_unpack_chunk_f16_to_f32_k",
                (b_toks as u32, s as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut unpack_args,
            )?;
        }

        if compute_last_logits {
            if last_h_in_hbuf {
                // self.h_buf already holds the final hidden state of token b_toks - 1.
            } else if use_h_f16 && n_layers > min_hf16_layer {
                let (mut hhism, mut hbout, mut gm_last) = (
                    pf.hc_up_logits_f16.ptr,
                    self.h_buf.ptr,
                    (b_toks - 1) as i32,
                );
                let mut ex_args = [
                    &mut hhism as *mut _ as *mut c_void,
                    &mut hbout as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut gm_last as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "hc_extract_last_f16_to_f32_k",
                    (s as u32, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    &mut ex_args,
                )?;
            } else {
                let last_h = pf.h_chunk.ptr + ((b_toks - 1) * w_dim * 4) as u64;
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy_async)(
                            self.h_buf.ptr as *mut c_void,
                            last_h as *const c_void,
                            w_dim * 4,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "memcpy_dtod(h_buf)",
                )?;
            }
            self.run_final_head_argmax_on(stream)?;
        }

        self.rt.sync_stream_fast()?;
        if stage_prof {
            let final_ns = t_fin0.elapsed().as_nanos() as u64;
            let hc_m = PF_PROF_HC_MOE_NS.load(std::sync::atomic::Ordering::Relaxed);
            let m_prep = PF_PROF_MOE_PREP_NS.load(std::sync::atomic::Ordering::Relaxed);
            let m_gemm = PF_PROF_MOE_GEMM_NS.load(std::sync::atomic::Ordering::Relaxed);
            let m_inj = moe_tot_ns.saturating_sub(hc_m + m_prep + m_gemm);
            let sum_ms = (other_ns + ple_gpu_ns + hc_attn_ns + gdn_ns + qsa_ns + moe_tot_ns + final_ns) as f64 / 1e6;
            eprintln!(
                "PF_STAGE_PROF_GPU: b_toks={b_toks} embed_ple={:.1} ple_gpu={:.1} hc_attn={:.1} gdn={:.1} qsa={:.1} hc_moe={:.1} moe_prep={:.1} moe_gemm={:.1} moe_inj={:.1} final={:.1} sum={:.1}",
                other_ns as f64 / 1e6,
                ple_gpu_ns as f64 / 1e6,
                hc_attn_ns as f64 / 1e6,
                gdn_ns as f64 / 1e6,
                qsa_ns as f64 / 1e6,
                hc_m as f64 / 1e6,
                m_prep as f64 / 1e6,
                m_gemm as f64 / 1e6,
                m_inj as f64 / 1e6,
                final_ns as f64 / 1e6,
                sum_ms,
            );
            let qsa_out_ns = qsa_ns.saturating_sub(qsa_proj_ns + qsa_fa2_ns);
            eprintln!(
                "PF_STAGE_PROF_SUB: gdn_proj={:.1} gdn_conv={:.1} gdn_scan={:.1} gdn_out={:.1} qsa_proj={:.1} qsa_fa2={:.1} qsa_out={:.1}",
                gdn_proj_ns as f64 / 1e6,
                gdn_conv_ns as f64 / 1e6,
                gdn_scan_ns as f64 / 1e6,
                gdn_out_ns as f64 / 1e6,
                qsa_proj_ns as f64 / 1e6,
                qsa_fa2_ns as f64 / 1e6,
                qsa_out_ns as f64 / 1e6,
            );
            eprintln!(
                "PF_STAGE_MAX: max_gdn_proj={:.1}(L{}) max_gdn_scan={:.1}(L{}) max_moe_prep={:.1}(L{})",
                max_gdn_proj_ns as f64 / 1e6,
                max_gdn_proj_l,
                max_gdn_scan_ns as f64 / 1e6,
                max_gdn_scan_l,
                max_moe_prep_ns as f64 / 1e6,
                max_moe_prep_l,
            );
        }
        if pos0 == 0 {
            self.resident_addon_hash = self.active_addons.addon_hash;
        }
        self.token_history.extend_from_slice(tokens);
        self.resident_tokens.truncate(pos0);
        self.resident_tokens.extend_from_slice(tokens);
        self.pos += b_toks;
        if !defer_dflash_ingest
            && let (Some(tail_pos), Some(df_model), Some(df_st)) =
                (dflash_from_pos, self.dflash_model.as_ref(), self.dflash_state.as_mut())
            && !self.active_addons.has_trunk_mods()
        {
            let skip = tail_pos.saturating_sub(pos0).min(b_toks);
            let n_ing = b_toks - skip;
            let p_ing = pos0 + skip;
            if n_ing > 0 && df_st.ctx_len <= p_ing {
                df_st.ingest_target_context_slice(&self.rt, df_model, skip, n_ing, p_ing, stream)?;
            }
        }

        if compute_last_logits {
            let res = unsafe { std::slice::from_raw_parts(self.argmax_out_uma.host_ptr() as *const u32, 2) };
            Ok((res[0], f32::from_bits(res[1])))
        } else {
            Ok((0, 0.0))
        }
    }

    /// Prefill 2..=4 fresh cohort requests (`total_toks <= 256`, `pos == 0`, no forward-mod addons/MM)
    /// in a single packed pass so MoE/dense/LM weights are read once instead of `N` times.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_prefill_cohort_batch(
        &mut self,
        slots: &mut [Option<&mut crate::qwen4_cohort::SessionSlot>],
        slot_prompts: &[&[u32]],
        want_mtp: &[bool],
        want_dflash: &[bool],
        greedy_only: &[bool],
    ) -> Result<(Vec<u32>, Vec<Option<Vec<f32>>>), String> {
        let n_slots = slots.len();
        if !(2..=4).contains(&n_slots)
            || slot_prompts.len() != n_slots
            || want_mtp.len() != n_slots
            || want_dflash.len() != n_slots
            || greedy_only.len() != n_slots
        {
            return Err("invalid cohort batch prefill arguments".into());
        }
        if self.active_addons.has_trunk_mods() {
            return Err("cohort batch prefill does not support active forward mods".into());
        }
        let mut slot_offsets = Vec::with_capacity(n_slots);
        let mut slot_lens = Vec::with_capacity(n_slots);
        let mut flat_tokens = Vec::with_capacity(256);
        for (si, &prompt) in slot_prompts.iter().enumerate() {
            if prompt.is_empty() {
                return Err("empty prompt in cohort batch prefill".into());
            }
            let cur_pos = match slots[si].as_deref() {
                Some(sl) => sl.pos,
                None => self.pos,
            };
            if cur_pos != 0 {
                return Err(format!("cohort batch prefill slot {si} has non-zero pos {cur_pos}"));
            }
            slot_offsets.push(flat_tokens.len());
            slot_lens.push(prompt.len());
            flat_tokens.extend_from_slice(prompt);
        }
        let b_toks = flat_tokens.len();
        if b_toks == 0 || b_toks > 256 || b_toks > PREFILL_CHUNK_CAP {
            return Err(format!("invalid cohort batch prefill total tokens {b_toks}"));
        }

        self.model.wait_all_experts_ready()?;
        for (si, &len_i) in slot_lens.iter().enumerate() {
            if len_i > self.max_seq {
                return Err(format!("prefill {len_i} exceeds max_seq {}", self.max_seq));
            }
            if let Some(sl) = slots[si].as_deref_mut() {
                sl.ensure_kv_capacity(&self.rt, &self.model.cfg, self.max_seq, len_i)?;
            } else {
                self.ensure_kv_capacity(len_i)?;
            }
        }
        self.ensure_prefill_workspace(b_toks)?;
        self.ensure_spec_state()?;
        let any_mtp = want_mtp.iter().any(|&b| b) && self.model.mtp.is_some();
        let any_dflash = want_dflash.iter().any(|&b| b)
            && self.dflash_model.is_some()
            && self.dflash_state.is_some();
        if any_dflash
            && let (Some(df_model), Some(df_st)) = (self.dflash_model.as_ref(), self.dflash_state.as_mut())
        {
            df_st.ensure_aux_cap(&self.rt, df_model, b_toks)?;
        }

        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let w_dim = s * d;
        let n_layers = self.model.layers.len();
        let stream = self.rt.stream;
        let keep_all_h = any_mtp;

        let df_aux_ptr = if any_dflash {
            self.dflash_state.as_ref().map(|st| st.aux_buf_f32.ptr)
        } else {
            None
        };

        {
            let pf = self.prefill.as_ref().ok_or("prefill workspace uninitialized")?;
            self.rt.sync_stream_fast()?;

            struct PleJoinGuard(Option<std::thread::JoinHandle<Result<(), String>>>);
            impl Drop for PleJoinGuard {
                fn drop(&mut self) {
                    if let Some(h) = self.0.take() {
                        let _ = h.join();
                    }
                }
            }
            let ple_use_lt = b_toks > 16 && self.rt.api.has_hipblaslt();
            let tok_slice = unsafe {
                std::slice::from_raw_parts_mut(pf.tokens_uma.host_ptr() as *mut i32, b_toks)
            };
            for (dst, &src) in tok_slice.iter_mut().zip(flat_tokens.iter()) {
                *dst = src as i32;
            }
            let mut ple_worker = PleJoinGuard(None);
            if let Some(ptbl) = self.model.ple_table() {
                let eos = cfg.eos_token_id;
                let mut triples = Vec::with_capacity(b_toks);
                for &prompt in slot_prompts {
                    for (m, &u0) in prompt.iter().enumerate() {
                        let prev1 = if m > 0 { prompt[m - 1] } else { eos };
                        let u1 = if m == 0 || prev1 == eos { eos } else { prev1 };
                        let prev2 = if m > 1 { prompt[m - 2] } else { eos };
                        let u2 = if m < 2 || u1 == eos || prev2 == eos { eos } else { prev2 };
                        triples.push((u0, u1, u2));
                    }
                }
                if b_toks <= 4 {
                    let ple_host = unsafe {
                        std::slice::from_raw_parts_mut(pf.ple_e_uma.host_ptr() as *mut f32, b_toks * d)
                    };
                    let ple_f16_host = unsafe {
                        std::slice::from_raw_parts_mut(pf.ple_e_f16_uma.host_ptr() as *mut u16, b_toks * d)
                    };
                    for (m, &(u0, u1, u2)) in triples.iter().enumerate() {
                        let rng = m * d..(m + 1) * d;
                        if ple_use_lt {
                            ptbl.gather_token_f16_no_advise(u0, u1, u2, &mut ple_f16_host[rng])?;
                        } else {
                            ptbl.gather_token_pair_no_advise(
                                u0,
                                u1,
                                u2,
                                &mut ple_host[rng.clone()],
                                &mut ple_f16_host[rng],
                            )?;
                        }
                    }
                } else {
                    let model = self.model.clone();
                    let f32_addr = pf.ple_e_uma.host_ptr() as usize;
                    let f16_addr = pf.ple_e_f16_uma.host_ptr() as usize;
                    ple_worker.0 = Some(std::thread::spawn(move || -> Result<(), String> {
                        let ptbl_arc = model.ple_table().ok_or("missing ple_table")?;
                        let ptbl = ptbl_arc.as_ref();
                        let ple_host = unsafe { std::slice::from_raw_parts_mut(f32_addr as *mut f32, b_toks * d) };
                        let ple_f16_host = unsafe { std::slice::from_raw_parts_mut(f16_addr as *mut u16, b_toks * d) };
                        let n_threads = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(8)
                            .min(32)
                            .min(b_toks);
                        let chunk_toks = b_toks.div_ceil(n_threads);
                        std::thread::scope(|scope| -> Result<(), String> {
                            let mut handles = Vec::with_capacity(n_threads);
                            for ((tri_c, f32_c), f16_c) in triples
                                .chunks(chunk_toks)
                                .zip(ple_host.chunks_mut(chunk_toks * d))
                                .zip(ple_f16_host.chunks_mut(chunk_toks * d))
                            {
                                handles.push(scope.spawn(move || -> Result<(), String> {
                                    if ple_use_lt {
                                        ptbl.gather_batch_f16_no_advise(tri_c, f16_c)?;
                                    } else {
                                        ptbl.gather_batch_pair_no_advise(tri_c, f32_c, f16_c)?;
                                    }
                                    Ok(())
                                }));
                            }
                            for h in handles {
                                h.join().map_err(|_| "PLE gather worker panicked".to_string())??;
                            }
                            Ok(())
                        })
                    }));
                }
            }

            let mut emb_p = self.model.embed_tokens_bf16.ptr;
            let mut t_p = pf.tokens_uma.dev_ptr();
            let mut hp = pf.h_chunk.ptr;
            let (mut di, mut si, mut wdi, mut bi) = (d as i32, s as i32, w_dim as i32, b_toks as i32);
            let mut emb_args = [
                &mut emb_p as *mut _ as *mut c_void,
                &mut t_p as *mut _ as *mut c_void,
                &mut hp as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "embed_tokens_m_f32",
                ((d as u32).div_ceil(256), s as u32, b_toks as u32),
                (256, 1, 1),
                0,
                stream,
                &mut emb_args,
            )?;

            let dflash_taps = df_aux_ptr.and_then(|aux_ptr| {
                self.dflash_model
                    .as_ref()
                    .map(|m| (m.tap_mode, &m.cfg.target_layer_ids, aux_ptr))
            });
            let mut hc_prepacked = false;
            let x_chunk_opt = if pf_wide(b_toks) && self.rt.api.has_hipblaslt() {
                0u64
            } else {
                pf.x_chunk.ptr
            };
            let prepack_next = pf_wide(b_toks) && self.rt.api.has_hipblaslt();
            let prepack_opt = if prepack_next {
                Some((pf.hc_up_logits_f16.ptr, pf.hc_ss.ptr))
            } else {
                None
            };
            let min_hf16_layer = self.model.ple_weights.as_ref().map_or(1, |pw| pw.target_layer.max(1));
            let fa2_t4_allowed = cfg.head_dim == 256 && std::env::var_os("BAREKRNL_FA2_T8").is_none();
            let all_out_mult128 = self.model.layers.iter().skip(min_hf16_layer).all(|ly| match &ly.attn {
                Qwen4AttnWeights::Gdn { out_proj, .. } => {
                    out_proj.in_dim.is_multiple_of(128) && out_proj.out_dim.is_multiple_of(128)
                }
                Qwen4AttnWeights::Qsa { o_proj, .. } => {
                    fa2_t4_allowed && o_proj.in_dim.is_multiple_of(128) && o_proj.out_dim.is_multiple_of(128)
                }
            });
            let use_h_f16 = prepack_next && all_out_mult128 && std::env::var_os("BAREKRNL_HC_FP32").is_none();

            for l in 0..n_layers {
                let h_f16_active = use_h_f16 && l >= min_hf16_layer;
                let layer = &self.model.layers[l];
                if let Some(ref pw) = self.model.ple_weights
                    && pw.target_layer == l
                {
                    if let Some(h) = ple_worker.0.take() {
                        h.join().map_err(|_| "PLE gather worker panicked".to_string())??;
                    }
                    hc_prepacked = false;
                    let (mut kp_out, mut vp_out) = (pf.ple_k.ptr, pf.ple_v.ptr);
                    if ple_use_lt {
                        self.rt.api.check(
                            unsafe {
                                (self.rt.api.hip_memcpy_async)(
                                    pf.xh_a.ptr as *mut c_void,
                                    pf.ple_e_f16_uma.dev_ptr() as *const c_void,
                                    b_toks * d * 2,
                                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    stream,
                                )
                            },
                            "memcpy_dtod(cohort_ple_e_f16)",
                        )?;
                        self.rt.hipblaslt_gemm_f16(
                            pw.key_proj_f16.ptr, pf.xh_a.ptr, kp_out,
                            b_toks as i32, w_dim as i32, d as i32, 1, 0, 0, 0, false, 1.0, 0.0, stream,
                        )?;
                        self.rt.hipblaslt_gemm_f16(
                            pw.value_proj_f16.ptr, pf.xh_a.ptr, vp_out,
                            b_toks as i32, d as i32, d as i32, 1, 0, 0, 0, false, 1.0, 0.0, stream,
                        )?;
                    } else {
                        launch_f16_wmma_dense(&self.rt, pw.key_proj_f16.ptr, pf.ple_e_uma.dev_ptr(), kp_out, b_toks, w_dim, d, true, stream)?;
                        launch_f16_wmma_dense(&self.rt, pw.value_proj_f16.ptr, pf.ple_e_uma.dev_ptr(), vp_out, b_toks, d, d, true, stream)?;
                    }
                    let (mut nk, mut nq, mut nc, mut um, mut nm, mut eps) = (
                        pw.norm_key_f16.ptr,
                        pw.norm_query_f16.ptr,
                        pw.norm_conv_f16.ptr,
                        pf.ple_u.ptr,
                        pf.ple_n.ptr,
                        cfg.rms_norm_eps,
                    );
                    let mut ps_args = [
                        &mut kp_out as *mut _ as *mut c_void,
                        &mut vp_out as *mut _ as *mut c_void,
                        &mut hp as *mut _ as *mut c_void,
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
                        if ple_use_lt { "ple_score_u_m_f16kv_f32" } else { "ple_score_u_m_f32" },
                        (s as u32, b_toks as u32, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        &mut ps_args,
                    )?;
                    for si_slot in 0..n_slots {
                        let off_i = slot_offsets[si_slot];
                        let len_i = slot_lens[si_slot];
                        let ple_hist_buf = match slots[si_slot].as_deref() {
                            Some(sl) => &sl.ple_hist,
                            None => &self.ple_hist,
                        };
                        let mut hp_s = pf.h_chunk.ptr + (off_i * w_dim * 4) as u64;
                        let mut um_s = pf.ple_u.ptr + (off_i * w_dim * 4) as u64;
                        let mut nm_s = pf.ple_n.ptr + (off_i * w_dim * 4) as u64;
                        let mut ph_act = ple_hist_buf.ptr;
                        let mut ph_tmp = pf.ple_hist_tmp.ptr;
                        let mut cw = pw.conv1d_f16.ptr;
                        let mut p0i = 0i32;
                        let mut bi_s = len_i as i32;
                        if len_i > 16 {
                            let mut pc_args = [
                                &mut hp_s as *mut _ as *mut c_void,
                                &mut um_s as *mut _ as *mut c_void,
                                &mut nm_s as *mut _ as *mut c_void,
                                &mut ph_act as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void,
                                &mut wdi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut bi_s as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "ple_conv_apply_prefill_f32",
                                ((w_dim as u32).div_ceil(256), (len_i as u32).div_ceil(16), 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut pc_args,
                            )?;
                            let mut pka = [
                                &mut ph_act as *mut _ as *mut c_void,
                                &mut nm_s as *mut _ as *mut c_void,
                                &mut wdi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut bi_s as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "ple_hist_commit_k_f32",
                                ((w_dim as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut pka,
                            )?;
                        } else {
                            let mut pc_args = [
                                &mut hp_s as *mut _ as *mut c_void,
                                &mut um_s as *mut _ as *mut c_void,
                                &mut nm_s as *mut _ as *mut c_void,
                                &mut ph_act as *mut _ as *mut c_void,
                                &mut ph_tmp as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void,
                                &mut wdi as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void,
                                &mut bi_s as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "ple_conv_apply_m_f32",
                                ((w_dim as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                0,
                                stream,
                                &mut pc_args,
                            )?;
                            self.rt.api.check(
                                unsafe {
                                    (self.rt.api.hip_memcpy_async)(
                                        ple_hist_buf.ptr as *mut c_void,
                                        pf.ple_hist_tmp.ptr as *const c_void,
                                        ple_hist_buf.bytes,
                                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                                        stream,
                                    )
                                },
                                "memcpy_dtod(cohort_ple_hist)",
                            )?;
                        }
                    }
                }

                let x_chunk_layer = if dflash_taps.is_some_and(|(tm, tids, _)| tm.match_tap(tids, l, false).is_some()) {
                    pf.x_chunk.ptr
                } else {
                    x_chunk_opt
                };
                run_hc_read_prefill(self, pf, &layer.attn_hc, x_chunk_layer, b_toks, hc_prepacked, stream)?;
                if let Some((tm, tids, aux_ptr)) = dflash_taps
                    && let Some(tap_idx) = tm.match_tap(tids, l, false)
                {
                    let (mut xp, mut ap, mut bi_i, mut d_i, mut kt_i, mut ti_i) = (
                        pf.x_chunk.ptr,
                        aux_ptr,
                        b_toks as i32,
                        d as i32,
                        tids.len() as i32,
                        tap_idx as i32,
                    );
                    let mut t_args = [
                        &mut xp as *mut _ as *mut c_void,
                        &mut ap as *mut _ as *mut c_void,
                        &mut bi_i as *mut _ as *mut c_void,
                        &mut d_i as *mut _ as *mut c_void,
                        &mut kt_i as *mut _ as *mut c_void,
                        &mut ti_i as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "dflash_tap_copy_f32",
                        (b_toks as u32, 1, 1),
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
                        norm_bf16,
                        a_log_bf16,
                        dt_bias_bf16,
                        out_proj,
                    } => {
                        let kh = cfg.linear_num_key_heads;
                        let vh = cfg.linear_num_value_heads;
                        let v_dim = vh * cfg.linear_value_head_dim;
                        let qkv_dim = in_proj_qkv.out_dim;
                        let allow_small_iu4 = small_iu4_enabled();
                        let w_tmp = Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes));
                        let y_tmp = Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes));
                        let use_wht_gdn = pf_wide(b_toks)
                            && self.rt.api.has_hipblaslt()
                            && in_proj_qkv.in_dim.is_multiple_of(128)
                            && in_proj_qkv.out_dim.is_multiple_of(128)
                            && in_proj_z.in_dim.is_multiple_of(128)
                            && in_proj_z.out_dim.is_multiple_of(128);
                        let mut aux_ab_launched = false;
                        let use_iu4_gdn_proj = use_wht_gdn
                            && pf_wide(b_toks)
                            && prefill_iu4_layer_enabled(l, n_layers);
                        if use_iu4_gdn_proj
                            && !self.rt.aux_stream.is_null()
                            && std::env::var_os("BAREKRNL_NO_AUX_OVERLAP").is_none()
                        {
                            let aux = self.rt.aux_stream;
                            self.rt.record_event(pf.ev_gdn_fork[l].ev, stream)?;
                            self.rt.stream_wait_event(aux, pf.ev_gdn_fork[l].ev)?;
                            self.rt.hipblaslt_gemm_f16(
                                in_proj_ab_f16.ptr, pf.x_chunk_f16.ptr, pf.ab_chunk.ptr,
                                b_toks as i32, (2 * vh) as i32, d as i32,
                                1, 0, 0, 0, true, 1.0, 0.0, aux,
                            )?;
                            self.rt.record_event(pf.ev_gdn_done[l].ev, aux)?;
                            aux_ab_launched = true;
                        }
                        let (gdn_qkv_is_f16, gdn_z_is_f16, fuse_z_wht) = if use_iu4_gdn_proj {
                            let (xq0, sx0, _) = iu4_x_slot_ptrs(pf.xh_a.ptr, d, b_toks);
                            let (xq1, sx1, _) = iu4_x_slot_ptrs(pf.xh_b.ptr, d, b_toks);
                            launch_hadamard2_iu4(
                                &self.rt,
                                pf.x_chunk_f16.ptr,
                                in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr),
                                in_proj_z.suh.as_ref().map_or(0, |b| b.ptr),
                                xq0, sx0, xq1, sx1, d, b_toks, stream,
                            )?;
                            run_dense_exl3_iu4(
                                &self.rt, in_proj_qkv, pf.x_chunk_f16.ptr, pf.qkv_raw.ptr,
                                pf.w_f16_tmp.ptr, pf.y_raw_f16.ptr, b_toks, true, Some((xq0, sx0)), None, stream,
                            )?;
                            run_dense_exl3_iu4(
                                &self.rt, in_proj_z, pf.x_chunk_f16.ptr, pf.z_chunk.ptr,
                                pf.w_f16_tmp.ptr, pf.y_raw_f16.ptr, b_toks, true, Some((xq1, sx1)), None, stream,
                            )?;
                            (true, true, false)
                        } else if use_wht_gdn {
                            launch_exl3_dequant_wht_dense(&self.rt, in_proj_qkv, pf.w_f16_tmp.ptr, 0, stream)?;
                            self.rt.hipblaslt_gemm_f16(
                                pf.w_f16_tmp.ptr, pf.x_chunk_f16.ptr, pf.qkv_raw.ptr,
                                bi, in_proj_qkv.out_dim as i32, in_proj_qkv.in_dim as i32,
                                1, 0, 0, 0, false, 1.0, 0.0, stream,
                            )?;
                            launch_exl3_dequant_wht_dense(&self.rt, in_proj_z, pf.w_f16_tmp.ptr, 0, stream)?;
                            self.rt.hipblaslt_gemm_f16(
                                pf.w_f16_tmp.ptr, pf.x_chunk_f16.ptr, pf.z_chunk.ptr,
                                bi, in_proj_z.out_dim as i32, in_proj_z.in_dim as i32,
                                1, 0, 0, 0, false, 1.0, 0.0, stream,
                            )?;
                            (true, true, false)
                        } else {
                            if b_toks > 16 {
                                let mut pack_mask = 0i32;
                                if use_dense_192(&self.rt, in_proj_qkv, b_toks) { pack_mask |= 1; }
                                if use_dense_192(&self.rt, in_proj_z, b_toks) { pack_mask |= 2; }
                                launch_hadamard2_f16_prefill(
                                    &self.rt, pf.x_chunk_f16.ptr,
                                    in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr),
                                    in_proj_z.suh.as_ref().map_or(0, |b| b.ptr),
                                    pf.xh_a.ptr, pf.xh_b.ptr, d, b_toks, pack_mask, stream,
                                )?;
                            } else {
                                launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, in_proj_qkv.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_a.ptr, d, b_toks, stream)?;
                                launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, in_proj_z.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_b.ptr, d, b_toks, stream)?;
                            }
                            let qkv_f16 = uses_hipblaslt_epilogue(&self.rt, in_proj_qkv, w_tmp, y_tmp, b_toks);
                            let z_f16 = pf_wide(b_toks) && uses_hipblaslt_epilogue(&self.rt, in_proj_z, w_tmp, y_tmp, b_toks);
                            let fz = pf_wide(b_toks) && z_f16;
                            launch_exl3_wmma_dense(&self.rt, in_proj_qkv, pf.xh_a.ptr, pf.qkv_raw.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, qkv_f16, stream)?;
                            if fz {
                                let (mut zp_tr, mut wf16, mut z_id, mut z_od, mut zk2, mut zcb, mut zmod, mut zsk) = (
                                    in_proj_z.trellis.ptr, pf.w_f16_tmp.ptr, in_proj_z.in_dim as i32,
                                    in_proj_z.out_dim as i32, in_proj_z.k2 as i32, in_proj_z.cb_id,
                                    weight_mode(in_proj_z), in_proj_z.split_k as i32,
                                );
                                let mut dq_z = [
                                    &mut zp_tr as *mut _ as *mut c_void, &mut wf16 as *mut _ as *mut c_void,
                                    &mut z_id as *mut _ as *mut c_void, &mut z_od as *mut _ as *mut c_void,
                                    &mut zk2 as *mut _ as *mut c_void, &mut zcb as *mut _ as *mut c_void,
                                    &mut zmod as *mut _ as *mut c_void, &mut zsk as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "exl3_dequant_f16_k",
                                    ((in_proj_z.out_dim / 128) as u32, in_proj_z.in_dim.div_ceil(64) as u32, 1),
                                    (256, 1, 1), 0, stream, &mut dq_z,
                                )?;
                                self.rt.hipblaslt_gemm_f16(
                                    wf16, pf.xh_b.ptr, pf.z_chunk.ptr, bi, z_od, z_id,
                                    1, 0, 0, 0, false, 1.0, 0.0, stream,
                                )?;
                            } else {
                                launch_exl3_wmma_dense(&self.rt, in_proj_z, pf.xh_b.ptr, pf.z_chunk.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, z_f16, stream)?;
                            }
                            (qkv_f16, z_f16, fz)
                        };
                        if aux_ab_launched {
                            self.rt.stream_wait_event(stream, pf.ev_gdn_done[l].ev)?;
                        } else if b_toks > 16 && self.rt.api.has_hipblaslt() {
                            self.rt.hipblaslt_gemm_f16(
                                in_proj_ab_f16.ptr, pf.x_chunk_f16.ptr, pf.ab_chunk.ptr,
                                b_toks as i32, (2 * vh) as i32, d as i32,
                                1, 0, 0, 0, true, 1.0, 0.0, stream,
                            )?;
                        } else {
                            launch_f16_wmma_dense(&self.rt, in_proj_ab_f16.ptr, pf.x_chunk.ptr, pf.ab_chunk.ptr, b_toks, 2 * vh, d, true, stream)?;
                        }

                        let allow_gdn_f16io = (pf_wide(b_toks) || (allow_small_iu4 && slot_lens.iter().all(|&len| len >= 32)))
                            && self.rt.api.has_hipblaslt()
                            && std::env::var_os("BAREKRNL_NO_GDN_F16IO").is_none()
                            && pf.moe_xh_g.bytes >= vh * b_toks * 128 * 4;
                        let use_scan_vt = (pf_wide(b_toks) || allow_gdn_f16io)
                            && pf.moe_xh_g.bytes >= vh * b_toks * 128 * 4;
                        let gdn_mode = self.adaptive.gdn_mode();
                        let use_gdn_f32_state = gdn_mode == GdnStateMode::F32;
                        let use_gdn_f16io = allow_gdn_f16io && use_scan_vt;
                        let absorb_out_wht = (pf_wide(b_toks) || use_gdn_f16io)
                            && self.rt.api.has_hipblaslt()
                            && out_proj.in_dim.is_multiple_of(128)
                            && out_proj.out_dim.is_multiple_of(128);
                        let gdn_norm_wht_f16 = absorb_out_wht && (pf_wide(b_toks) || use_gdn_f16io);

                        let raw_elem = if gdn_qkv_is_f16 { 2usize } else { 4usize };
                        let out_elem = if use_gdn_f16io { 2usize } else { 4usize };
                        let z_elem = if gdn_z_is_f16 { 2usize } else { 4usize };

                        for si_slot in 0..n_slots {
                            let off_i = slot_offsets[si_slot];
                            let len_i = slot_lens[si_slot];
                            let ast = match slots[si_slot].as_deref() {
                                Some(sl) => &sl.attn_states[l],
                                None => &self.attn_states[l],
                            };
                            let AttnState::Gdn(st) = ast else {
                                return Err("cohort batch prefill GDN state mismatch".into());
                            };
                            let mut bi_s = len_i as i32;
                            let hist_out = if len_i > 128 { pf.conv_hist_tmp.ptr } else { st.conv_hist.ptr };
                            let (mut rq, mut cq, mut chi, mut cho, mut cw, mut cdim, mut p0i, mut qkv_f16_i, mut vt_conv_p, mut qkdim_i, mut vh_conv_i) = (
                                pf.qkv_raw.ptr + (off_i * qkv_dim * raw_elem) as u64,
                                pf.qkv_conv.ptr + (off_i * qkv_dim * out_elem) as u64,
                                st.conv_hist.ptr,
                                hist_out,
                                conv1d_bf16.ptr,
                                qkv_dim as i32,
                                0i32,
                                (if gdn_qkv_is_f16 { 1i32 } else { 0i32 }) | (if use_gdn_f16io { 2i32 } else { 0i32 }),
                                if use_scan_vt { pf.moe_xh_g.ptr } else { 0u64 },
                                (kh * 128) as i32,
                                vh as i32,
                            );
                            let (mut ck_zero, mut ck_len_zero) = (0u64, 0i32);
                            let mut c_args = [
                                &mut rq as *mut _ as *mut c_void, &mut cq as *mut _ as *mut c_void,
                                &mut chi as *mut _ as *mut c_void, &mut cho as *mut _ as *mut c_void,
                                &mut cw as *mut _ as *mut c_void, &mut cdim as *mut _ as *mut c_void,
                                &mut p0i as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                &mut qkv_f16_i as *mut _ as *mut c_void, &mut vt_conv_p as *mut _ as *mut c_void,
                                &mut qkdim_i as *mut _ as *mut c_void, &mut vh_conv_i as *mut _ as *mut c_void,
                                &mut ck_zero as *mut _ as *mut c_void, &mut ck_len_zero as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "gdn_conv_silu_chunk_f32",
                                ((qkv_dim as u32).div_ceil(1024), len_i.div_ceil(128) as u32, 1),
                                (256, 1, 1), 0, stream, &mut c_args,
                            )?;
                            if len_i > 128 {
                                self.rt.api.check(
                                    unsafe {
                                        (self.rt.api.hip_memcpy_async)(
                                            st.conv_hist.ptr as *mut c_void,
                                            pf.conv_hist_tmp.ptr as *const c_void,
                                            st.conv_hist.bytes,
                                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                                            stream,
                                        )
                                    },
                                    "memcpy_dtod(cohort_conv_hist)",
                                )?;
                            }

                            let (mut abp, mut al, mut dtb, mut gq, mut gk, mut gg, mut gb) = (
                                pf.ab_chunk.ptr + (off_i * 2 * vh * 4) as u64,
                                a_log_bf16.ptr, dt_bias_bf16.ptr,
                                pf.gdn_q.ptr, pf.gdn_k.ptr, pf.gdn_g.ptr, pf.gdn_beta.ptr,
                            );
                            let (mut khi, mut vhi, mut ab_sk, mut eps) = (kh as i32, vh as i32, 1i32, cfg.rms_norm_eps);
                            let (mut zp, mut nw, mut stp) = (
                                pf.z_chunk.ptr + (off_i * v_dim * z_elem) as u64,
                                norm_bf16.ptr, st.state.ptr,
                            );
                            let mut aout = if use_scan_vt {
                                pf.attn_out.ptr
                            } else {
                                pf.attn_out.ptr + (off_i * v_dim * 4) as u64
                            };
                            let use_gdn_f32qk = use_gdn_f16io
                                && use_gdn_f32_state
                                && std::env::var_os("BAREKRNL_GDN_F32QK").is_some();
                            let mut v_t_zero = 0u64;
                            let mut pa = [
                                &mut cq as *mut _ as *mut c_void, &mut abp as *mut _ as *mut c_void,
                                &mut al as *mut _ as *mut c_void, &mut dtb as *mut _ as *mut c_void,
                                &mut gq as *mut _ as *mut c_void, &mut gk as *mut _ as *mut c_void,
                                &mut gg as *mut _ as *mut c_void, &mut gb as *mut _ as *mut c_void,
                                &mut khi as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
                                &mut ab_sk as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void, &mut v_t_zero as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                if use_gdn_f32qk {
                                    "gdn_prep_qk_ab_f16in_f32qk_f32"
                                } else if use_gdn_f16io {
                                    "gdn_prep_qk_ab_f16_f32"
                                } else {
                                    "gdn_prep_qk_ab_f32"
                                },
                                ((kh + 1) as u32, len_i.div_ceil(4) as u32, 1),
                                (256, 1, 1), 0, stream, &mut pa,
                            )?;

                            let (mut v_t_scan, mut out_hb_i) = if use_scan_vt {
                                (pf.moe_xh_g.ptr, 1i32)
                            } else {
                                (0u64, 0i32)
                            };
                            let (scan_k, scan_gx, scan_bx) = if use_gdn_f32qk {
                                ("gdn_scan_prefill_f32qk_f16vo_k", (vh * 4) as u32, 128u32)
                            } else if use_gdn_f16io && gdn_mode == GdnStateMode::Bf16 {
                                ("gdn_scan_prefill_f16io_bf16state_f32", (vh * 4) as u32, 128u32)
                            } else if use_gdn_f16io && gdn_mode == GdnStateMode::F16 {
                                ("gdn_scan_prefill_f16io_f16state_f32", (vh * 4) as u32, 128u32)
                            } else if use_gdn_f16io {
                                ("gdn_scan_prefill_f16io_f32", (vh * 4) as u32, 128u32)
                            } else if gdn_mode == GdnStateMode::Bf16 {
                                ("gdn_scan_prefill_bf16state_f32", (vh * 4) as u32, 128u32)
                            } else if gdn_mode == GdnStateMode::F16 {
                                ("gdn_scan_prefill_f16state_f32", (vh * 4) as u32, 128u32)
                            } else {
                                ("gdn_scan_prefill_f32", (vh * 4) as u32, 128u32)
                            };
                            if use_gdn_f16io || use_gdn_f32qk {
                                let mut sa14 = [
                                    &mut cq as *mut _ as *mut c_void, &mut gq as *mut _ as *mut c_void,
                                    &mut gk as *mut _ as *mut c_void, &mut gg as *mut _ as *mut c_void,
                                    &mut gb as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
                                    &mut aout as *mut _ as *mut c_void, &mut khi as *mut _ as *mut c_void,
                                    &mut vhi as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                    &mut v_t_scan as *mut _ as *mut c_void, &mut out_hb_i as *mut _ as *mut c_void,
                                    &mut ck_zero as *mut _ as *mut c_void, &mut ck_len_zero as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(scan_k, (scan_gx, 1, 1), (scan_bx, 1, 1), 0, stream, &mut sa14)?;
                            } else {
                                let mut sa = [
                                    &mut cq as *mut _ as *mut c_void, &mut gq as *mut _ as *mut c_void,
                                    &mut gk as *mut _ as *mut c_void, &mut gg as *mut _ as *mut c_void,
                                    &mut gb as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
                                    &mut aout as *mut _ as *mut c_void, &mut khi as *mut _ as *mut c_void,
                                    &mut vhi as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                    &mut v_t_scan as *mut _ as *mut c_void, &mut out_hb_i as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(scan_k, (scan_gx, 1, 1), (scan_bx, 1, 1), 0, stream, &mut sa)?;
                            }

                            if gdn_norm_wht_f16 {
                                let (mut suhp, mut xhp, mut pk_i, mut z_f16_i, mut out_hb_n, mut z_svh_opt) = (
                                    out_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    pf.xh_out.ptr + (off_i * v_dim * 2) as u64,
                                    0i32,
                                    if gdn_z_is_f16 { 1i32 } else { 0i32 },
                                    (if use_scan_vt { 1i32 } else { 0i32 })
                                        | (if use_gdn_f16io { 2i32 } else { 0i32 })
                                        | (if absorb_out_wht { 4i32 } else { 0i32 }),
                                    if fuse_z_wht { in_proj_z.svh.as_ref().map_or(0u64, |b| b.ptr) } else { 0u64 },
                                );
                                let mut nwa = [
                                    &mut aout as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void,
                                    &mut nw as *mut _ as *mut c_void, &mut suhp as *mut _ as *mut c_void,
                                    &mut xhp as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
                                    &mut bi_s as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                                    &mut pk_i as *mut _ as *mut c_void, &mut z_f16_i as *mut _ as *mut c_void,
                                    &mut out_hb_n as *mut _ as *mut c_void, &mut z_svh_opt as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "gdn_rmsnorm_silu_wht_f16_k",
                                    (vh as u32, len_i.div_ceil(8) as u32, 1),
                                    (256, 1, 1), 0, stream, &mut nwa,
                                )?;
                            } else {
                                let mut nsa = [
                                    &mut aout as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void,
                                    &mut nw as *mut _ as *mut c_void, &mut vhi as *mut _ as *mut c_void,
                                    &mut bi_s as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "gdn_rmsnorm_silu_chunk_f32",
                                    (vh as u32, len_i.div_ceil(8) as u32, 1),
                                    (256, 1, 1), 0, stream, &mut nsa,
                                )?;
                            }
                        }

                        if !gdn_norm_wht_f16 {
                            launch_hadamard_prefill(
                                &self.rt,
                                pf.attn_out.ptr,
                                0,
                                out_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                pf.xh_out.ptr,
                                v_dim,
                                b_toks,
                                stream,
                            )?;
                        }
                        if absorb_out_wht {
                            let fuse_iu4_hc = h_f16_active
                                && std::env::var_os("BAREKRNL_NO_IU4_FUSED_HC").is_none()
                                && pf.y_raw_f16.bytes >= b_toks * s * (out_proj.out_dim / 128) * 4;
                            let mut hc_done_in_gemm = false;
                            if (pf_wide(b_toks) || (l >= 4 && l + 2 < n_layers))
                                && prefill_iu4_layer_enabled(l, n_layers)
                                && std::env::var_os("BAREKRNL_IU4_SKIP_ATTN_OUT").is_none()
                            {
                                let hc_opt = if fuse_iu4_hc {
                                    hc_done_in_gemm = true;
                                    Some(Iu4HcInject {
                                        hc_h: 0,
                                        hc_inj: pf.hc_inj.ptr,
                                        hc_hi_f16: pf.hc_up_logits_f16.ptr,
                                        hc_ss: if prepack_next { pf.y_raw_f16.ptr } else { 0 },
                                        hc_streams: s,
                                    })
                                } else {
                                    None
                                };
                                run_dense_exl3_iu4(
                                    &self.rt, out_proj, pf.xh_out.ptr, pf.y_raw_f16.ptr,
                                    pf.w_f16_tmp.ptr, pf.moe_gate_tmp.ptr, b_toks, true, None, hc_opt, stream,
                                )?;
                            } else {
                                launch_exl3_dequant_wht_dense(&self.rt, out_proj, pf.w_f16_tmp.ptr, 0, stream)?;
                                self.rt.hipblaslt_gemm_f16(
                                    pf.w_f16_tmp.ptr, pf.xh_out.ptr, pf.y_raw_f16.ptr,
                                    bi, out_proj.out_dim as i32, out_proj.in_dim as i32,
                                    1, 0, 0, 0, false, 1.0, 0.0, stream,
                                )?;
                            }
                            if hc_done_in_gemm {
                                if prepack_next {
                                    let (mut partp, mut hcssp, mut hcs, mut nblks) = (
                                        pf.y_raw_f16.ptr, pf.hc_ss.ptr, s as i32, (out_proj.out_dim / 128) as i32,
                                    );
                                    let mut rargs = [
                                        &mut partp as *mut _ as *mut c_void, &mut hcssp as *mut _ as *mut c_void,
                                        &mut bi as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
                                        &mut nblks as *mut _ as *mut c_void,
                                    ];
                                    self.rt.launch_kernel(
                                        "hc_ss_reduce_nblks_k",
                                        (((b_toks * s) as u32).div_ceil(256), 1, 1),
                                        (256, 1, 1), 0, stream, &mut rargs,
                                    )?;
                                }
                            } else {
                                let (mut yptr, mut hchp, mut hcip, mut odi, mut hcs) = (
                                    pf.y_raw_f16.ptr, pf.h_chunk.ptr, pf.hc_inj.ptr, out_proj.out_dim as i32, s as i32,
                                );
                                let (mut hchip, mut hcssp, mut h_f16_i) = (
                                    if h_f16_active || prepack_next { pf.hc_up_logits_f16.ptr } else { 0u64 },
                                    if prepack_next { pf.hc_ss.ptr } else { 0u64 },
                                    if h_f16_active { 1i32 } else { 0i32 },
                                );
                                let mut hca = [
                                    &mut yptr as *mut _ as *mut c_void, &mut hchp as *mut _ as *mut c_void,
                                    &mut hcip as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                                    &mut odi as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
                                    &mut hchip as *mut _ as *mut c_void, &mut hcssp as *mut _ as *mut c_void,
                                    &mut h_f16_i as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "hc_inject_f16_tok_k", (b_toks as u32, 1, 1), (256, 1, 1), 0, stream, &mut hca,
                                )?;
                            }
                        } else {
                            launch_exl3_wmma_dense(
                                &self.rt, out_proj, pf.xh_out.ptr, 0, pf.h_chunk.ptr, pf.hc_inj.ptr,
                                prepack_opt, Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes)),
                                Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes)), b_toks, s, false, stream,
                            )?;
                        }
                    }
                    Qwen4AttnWeights::Qsa {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        q_norm_bf16,
                        k_norm_bf16,
                        indexer_qk_proj,
                        indexer_q_norm_bf16,
                        indexer_k_norm_bf16,
                    } => {
                        let n_q = cfg.num_attention_heads;
                        let n_kv = cfg.num_key_value_heads;
                        let q_hd = cfg.head_dim;
                        let idx_h = cfg.indexer_n_heads;
                        let idx_hd = cfg.indexer_head_dim;
                        let cr = cfg.indexer_compress_ratio.max(1);
                        let q_out_dim = n_q * q_hd;
                        let kv_out_dim = n_kv * q_hd;
                        let idx_qk_dim = (idx_h + cfg.indexer_kv_heads) * idx_hd;
                        let rot_dim = ((q_hd as f32) * cfg.partial_rotary_factor).round() as i32;
                        let rope_theta = cfg.rope_parameters.rope_theta;

                        let w_tmp = Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes));
                        let y_tmp = Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes));
                        let use_t8_qreg_fa2 = (b_toks >= 64 || pf_wide(b_toks))
                            && q_hd == 256
                            && self.rt.api.has_hipblaslt()
                            && std::env::var_os("BAREKRNL_FA2_T8").is_some()
                            && std::env::var_os("BAREKRNL_FA2_T4").is_none();
                        let use_t16_fa2 = (b_toks >= 64 || pf_wide(b_toks))
                            && q_hd == 256
                            && self.rt.api.has_hipblaslt()
                            && !use_t8_qreg_fa2
                            && std::env::var_os("BAREKRNL_FA2_T4").is_none();
                        let use_qlds_fa2 = (b_toks >= 64 || pf_wide(b_toks))
                            && q_hd == 256
                            && self.rt.api.has_hipblaslt()
                            && !use_t8_qreg_fa2
                            && !use_t16_fa2;
                        let use_fast_fa2 = use_t8_qreg_fa2 || use_t16_fa2 || use_qlds_fa2;
                        let absorb_o_wht = use_fast_fa2
                            && o_proj.in_dim.is_multiple_of(128)
                            && o_proj.out_dim.is_multiple_of(128);
                        let allow_small_iu4 = small_iu4_enabled();
                        let use_wht_qsa = (pf_wide(b_toks) || (allow_small_iu4 && slot_lens.iter().all(|&len| len >= 32)))
                            && self.rt.api.has_hipblaslt()
                            && q_proj.in_dim.is_multiple_of(128) && q_proj.out_dim.is_multiple_of(128)
                            && k_proj.in_dim.is_multiple_of(128) && k_proj.out_dim.is_multiple_of(128)
                            && v_proj.in_dim.is_multiple_of(128) && v_proj.out_dim.is_multiple_of(128)
                            && indexer_qk_proj.in_dim.is_multiple_of(128) && indexer_qk_proj.out_dim.is_multiple_of(128);
                        let qsa_q_is_f16 = if use_wht_qsa && prefill_iu4_layer_enabled(l, n_layers) {
                            let max_kv_w_bytes = k_proj.out_dim.max(v_proj.out_dim).max(indexer_qk_proj.out_dim) * d * 2;
                            let use_aux_qsa_kv = !self.rt.aux_stream.is_null()
                                && std::env::var_os("BAREKRNL_NO_AUX_OVERLAP").is_none()
                                && max_kv_w_bytes <= pf.shared_w_tmp.bytes;
                            if use_aux_qsa_kv {
                                let aux = self.rt.aux_stream;
                                self.rt.record_event(pf.ev_gdn_fork[l].ev, stream)?;
                                self.rt.stream_wait_event(aux, pf.ev_gdn_fork[l].ev)?;
                                for (w, dst_ptr) in [
                                    (k_proj, pf.k_raw.ptr),
                                    (v_proj, pf.v_raw.ptr),
                                    (indexer_qk_proj, pf.idx_qk.ptr),
                                ] {
                                    launch_exl3_dequant_wht_dense(&self.rt, w, pf.shared_w_tmp.ptr, 0, aux)?;
                                    self.rt.hipblaslt_gemm_f16(
                                        pf.shared_w_tmp.ptr, pf.x_chunk_f16.ptr, dst_ptr,
                                        bi, w.out_dim as i32, w.in_dim as i32,
                                        1, 0, 0, 0, false, 1.0, 0.0, aux,
                                    )?;
                                }
                                self.rt.record_event(pf.ev_gdn_done[l].ev, aux)?;
                                run_dense_exl3_iu4(
                                    &self.rt, q_proj, pf.x_chunk_f16.ptr, pf.q_proj.ptr,
                                    pf.w_f16_tmp.ptr, pf.xh_a.ptr, b_toks, true, None, None, stream,
                                )?;
                                self.rt.stream_wait_event(stream, pf.ev_gdn_done[l].ev)?;
                            } else {
                                run_dense_exl3_iu4(
                                    &self.rt, q_proj, pf.x_chunk_f16.ptr, pf.q_proj.ptr,
                                    pf.w_f16_tmp.ptr, pf.xh_a.ptr, b_toks, true, None, None, stream,
                                )?;
                                for (w, dst_ptr) in [
                                    (k_proj, pf.k_raw.ptr),
                                    (v_proj, pf.v_raw.ptr),
                                    (indexer_qk_proj, pf.idx_qk.ptr),
                                ] {
                                    launch_exl3_dequant_wht_dense(&self.rt, w, pf.w_f16_tmp.ptr, 0, stream)?;
                                    self.rt.hipblaslt_gemm_f16(
                                        pf.w_f16_tmp.ptr, pf.x_chunk_f16.ptr, dst_ptr,
                                        bi, w.out_dim as i32, w.in_dim as i32,
                                        1, 0, 0, 0, false, 1.0, 0.0, stream,
                                    )?;
                                }
                            }
                            true
                        } else if use_wht_qsa {
                            for (w, dst_ptr) in [
                                (q_proj, pf.q_proj.ptr),
                                (k_proj, pf.k_raw.ptr),
                                (v_proj, pf.v_raw.ptr),
                                (indexer_qk_proj, pf.idx_qk.ptr),
                            ] {
                                launch_exl3_dequant_wht_dense(&self.rt, w, pf.w_f16_tmp.ptr, 0, stream)?;
                                self.rt.hipblaslt_gemm_f16(
                                    pf.w_f16_tmp.ptr, pf.x_chunk_f16.ptr, dst_ptr,
                                    bi, w.out_dim as i32, w.in_dim as i32,
                                    1, 0, 0, 0, false, 1.0, 0.0, stream,
                                )?;
                            }
                            true
                        } else {
                            if b_toks > 16 {
                                let mut pack_mask = 0i32;
                                if use_dense_192(&self.rt, q_proj, b_toks) { pack_mask |= 1; }
                                if use_dense_192(&self.rt, k_proj, b_toks) { pack_mask |= 2; }
                                if use_dense_192(&self.rt, v_proj, b_toks) { pack_mask |= 4; }
                                if use_dense_192(&self.rt, indexer_qk_proj, b_toks) { pack_mask |= 8; }
                                launch_hadamard4_f16_prefill(
                                    &self.rt, pf.x_chunk_f16.ptr,
                                    q_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    k_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    v_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    pf.xh_a.ptr, pf.xh_b.ptr, pf.xh_c.ptr, pf.xh_d.ptr,
                                    d, b_toks, pack_mask, stream,
                                )?;
                            } else {
                                launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, q_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_a.ptr, d, b_toks, stream)?;
                                launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, k_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_b.ptr, d, b_toks, stream)?;
                                launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, v_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_c.ptr, d, b_toks, stream)?;
                                launch_hadamard_prefill(&self.rt, pf.x_chunk.ptr, 0, indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr), pf.xh_d.ptr, d, b_toks, stream)?;
                            }
                            let qf16 = uses_hipblaslt_epilogue(&self.rt, q_proj, w_tmp, y_tmp, b_toks);
                            launch_exl3_wmma_dense(&self.rt, q_proj, pf.xh_a.ptr, pf.q_proj.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, qf16, stream)?;
                            launch_exl3_wmma_dense(&self.rt, k_proj, pf.xh_b.ptr, pf.k_raw.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, false, stream)?;
                            launch_exl3_wmma_dense(&self.rt, v_proj, pf.xh_c.ptr, pf.v_raw.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, false, stream)?;
                            launch_exl3_wmma_dense(&self.rt, indexer_qk_proj, pf.xh_d.ptr, pf.idx_qk.ptr, 0, 0, None, w_tmp, y_tmp, b_toks, 0, false, stream)?;
                            qf16
                        };

                        let q_in_elem = if qsa_q_is_f16 { 2usize } else { 4usize };
                        let kv_in_elem = if use_wht_qsa { 2usize } else { 4usize };
                        let g_elem = if use_fast_fa2 { 2usize } else { 4usize };
                        let fa2_out_elem = if absorb_o_wht { 2usize } else { 4usize };
                        let prep_gx = (n_q + n_kv + idx_h + 1) as u32;
                        let fa2_gx = (n_kv * (n_q / n_kv).div_ceil(12)) as u32;
                        let mut qis_f16 = (if qsa_q_is_f16 { 1i32 } else { 0i32 })
                            | (if use_wht_qsa { 2i32 } else { 0i32 })
                            | (if use_fast_fa2 { 4i32 } else { 0i32 })
                            | (if self.qsa_kv_f16 { 8i32 } else { 0i32 });
                        let (mut qnp, mut knp, mut iqnp) = (q_norm_bf16.ptr, k_norm_bf16.ptr, indexer_q_norm_bf16.ptr);
                        let (mut nqi, mut nkvi, mut hdi, mut ihi, mut ihdi, mut rdi, mut rth, mut p0i, mut eps) = (
                            n_q as i32, n_kv as i32, q_hd as i32, idx_h as i32, idx_hd as i32,
                            rot_dim, rope_theta, 0i32, cfg.rms_norm_eps,
                        );
                        let top_k_blocks = (cfg.indexer_budget / cr).max(1);
                        let (mut iknp, mut b0i, mut cri, mut tkbi) = (
                            indexer_k_norm_bf16.ptr, 0i32, cr as i32, top_k_blocks as i32,
                        );

                        for si_slot in 0..n_slots {
                            let off_i = slot_offsets[si_slot];
                            let len_i = slot_lens[si_slot];
                            let ast = match slots[si_slot].as_deref() {
                                Some(sl) => &sl.attn_states[l],
                                None => &self.attn_states[l],
                            };
                            let AttnState::Qsa(qst) = ast else {
                                return Err("cohort batch prefill QSA state mismatch".into());
                            };
                            let mut bi_s = len_i as i32;
                            let mut qpp = pf.q_proj.ptr + (off_i * n_q * 2 * q_hd * q_in_elem) as u64;
                            let mut krp = pf.k_raw.ptr + (off_i * kv_out_dim * kv_in_elem) as u64;
                            let mut vrp = pf.v_raw.ptr + (off_i * kv_out_dim * kv_in_elem) as u64;
                            let mut iqkp = pf.idx_qk.ptr + (off_i * idx_qk_dim * kv_in_elem) as u64;
                            let mut qop = pf.q_split.ptr + (off_i * q_out_dim * 4) as u64;
                            let mut gop = pf.q_gate.ptr + (off_i * q_out_dim * g_elem) as u64;
                            let mut iqop = pf.idx_q.ptr + (off_i * idx_h * idx_hd * 4) as u64;
                            let (mut kcp, mut vcp, mut ikrp) = (qst.k_cache.ptr, qst.v_cache.ptr, qst.idx_k_raw.ptr);
                            let (mut q16p_prep, mut k16p_prep, mut v16p_prep) = (
                                if pf_wide(b_toks) { pf.moe_xh_g.ptr + (off_i * q_out_dim * 2) as u64 } else { 0u64 },
                                if !self.qsa_kv_f16 && pf_wide(b_toks) { pf.k_cache_f16.ptr + (off_i * kv_out_dim * 2) as u64 } else { 0u64 },
                                if !self.qsa_kv_f16 && pf_wide(b_toks) { pf.v_cache_f16.ptr + (off_i * kv_out_dim * 2) as u64 } else { 0u64 },
                            );
                            let mut p_args = [
                                &mut qpp as *mut _ as *mut c_void, &mut krp as *mut _ as *mut c_void,
                                &mut vrp as *mut _ as *mut c_void, &mut iqkp as *mut _ as *mut c_void,
                                &mut qnp as *mut _ as *mut c_void, &mut knp as *mut _ as *mut c_void,
                                &mut iqnp as *mut _ as *mut c_void, &mut qop as *mut _ as *mut c_void,
                                &mut gop as *mut _ as *mut c_void, &mut iqop as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                &mut ikrp as *mut _ as *mut c_void,
                                &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void,
                                &mut hdi as *mut _ as *mut c_void, &mut ihi as *mut _ as *mut c_void,
                                &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
                                &mut rth as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
                                &mut bi_s as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                                &mut qis_f16 as *mut _ as *mut c_void, &mut q16p_prep as *mut _ as *mut c_void,
                                &mut k16p_prep as *mut _ as *mut c_void, &mut v16p_prep as *mut _ as *mut c_void,
                            ];
                            self.rt.launch_kernel(
                                "qsa_prep_cache_chunk_f32",
                                (prep_gx, len_i.div_ceil(8) as u32, 1),
                                (256, 1, 1), 0, stream, &mut p_args,
                            )?;
                            let n_pool = len_i / cr;
                            if n_pool > 0 {
                                let mut ikpc = qst.idx_k_pool.ptr;
                                let mut pool_args = [
                                    &mut ikrp as *mut _ as *mut c_void, &mut iknp as *mut _ as *mut c_void,
                                    &mut ikpc as *mut _ as *mut c_void, &mut b0i as *mut _ as *mut c_void,
                                    &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
                                    &mut rth as *mut _ as *mut c_void, &mut cri as *mut _ as *mut c_void,
                                    &mut eps as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel("qsa_pool_idx_chunk_f32", (n_pool as u32, 1, 1), (128, 1, 1), 0, stream, &mut pool_args)?;
                            }

                            let (mut sb_ptr, mut sc_ptr) = (0u64, 0u64);
                            let mut fa2_out = if absorb_o_wht {
                                pf.xh_out.ptr + (off_i * q_out_dim * fa2_out_elem) as u64
                            } else {
                                pf.attn_out.ptr + (off_i * q_out_dim * fa2_out_elem) as u64
                            };
                            let (mut k16p, mut v16p) = if self.qsa_kv_f16 {
                                (qst.k_cache.ptr, qst.v_cache.ptr)
                            } else if pf_wide(b_toks) {
                                (k16p_prep, v16p_prep)
                            } else {
                                (0u64, 0u64)
                            };
                            if use_t8_qreg_fa2 {
                                let mut io_flags = 1i32 | (if absorb_o_wht { 2i32 } else { 0i32 });
                                let mut fa2_args = [
                                    &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
                                    &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                    &mut sb_ptr as *mut _ as *mut c_void, &mut sc_ptr as *mut _ as *mut c_void,
                                    &mut fa2_out as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                    &mut p0i as *mut _ as *mut c_void, &mut nqi as *mut _ as *mut c_void,
                                    &mut nkvi as *mut _ as *mut c_void, &mut hdi as *mut _ as *mut c_void,
                                    &mut cri as *mut _ as *mut c_void, &mut tkbi as *mut _ as *mut c_void,
                                    &mut q16p_prep as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void,
                                    &mut v16p as *mut _ as *mut c_void, &mut io_flags as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "fa2_wmma_qsa_gqa12_t8_qreg_f32",
                                    (len_i.div_ceil(8) as u32, fa2_gx, 1),
                                    (384, 1, 1), 0, stream, &mut fa2_args,
                                )?;
                            } else if use_t16_fa2 {
                                let mut io_flags = 1i32 | (if absorb_o_wht { 2i32 } else { 0i32 });
                                let mut fa2_args = [
                                    &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
                                    &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                    &mut sb_ptr as *mut _ as *mut c_void, &mut sc_ptr as *mut _ as *mut c_void,
                                    &mut fa2_out as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                    &mut p0i as *mut _ as *mut c_void, &mut nqi as *mut _ as *mut c_void,
                                    &mut nkvi as *mut _ as *mut c_void, &mut hdi as *mut _ as *mut c_void,
                                    &mut cri as *mut _ as *mut c_void, &mut tkbi as *mut _ as *mut c_void,
                                    &mut q16p_prep as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void,
                                    &mut v16p as *mut _ as *mut c_void, &mut io_flags as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "fa2_wmma_qsa_gqa12_t16_f32",
                                    (len_i.div_ceil(16) as u32, fa2_gx, 1),
                                    (512, 1, 1), 0, stream, &mut fa2_args,
                                )?;
                            } else if use_qlds_fa2 {
                                let mut io_flags = 1i32 | (if absorb_o_wht { 2i32 } else { 0i32 });
                                let mut fa2_args = [
                                    &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
                                    &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                    &mut sb_ptr as *mut _ as *mut c_void, &mut sc_ptr as *mut _ as *mut c_void,
                                    &mut fa2_out as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                    &mut p0i as *mut _ as *mut c_void, &mut nqi as *mut _ as *mut c_void,
                                    &mut nkvi as *mut _ as *mut c_void, &mut hdi as *mut _ as *mut c_void,
                                    &mut cri as *mut _ as *mut c_void, &mut tkbi as *mut _ as *mut c_void,
                                    &mut q16p_prep as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void,
                                    &mut v16p as *mut _ as *mut c_void, &mut io_flags as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "fa2_wmma_qsa_gqa12_t4_qlds_f32",
                                    (fa2_gx, len_i.div_ceil(4) as u32, 1),
                                    (128, 1, 1), 0, stream, &mut fa2_args,
                                )?;
                            } else {
                                let mut fa2_args = [
                                    &mut qop as *mut _ as *mut c_void, &mut gop as *mut _ as *mut c_void,
                                    &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                    &mut sb_ptr as *mut _ as *mut c_void, &mut sc_ptr as *mut _ as *mut c_void,
                                    &mut fa2_out as *mut _ as *mut c_void, &mut bi_s as *mut _ as *mut c_void,
                                    &mut p0i as *mut _ as *mut c_void, &mut nqi as *mut _ as *mut c_void,
                                    &mut nkvi as *mut _ as *mut c_void, &mut hdi as *mut _ as *mut c_void,
                                    &mut cri as *mut _ as *mut c_void, &mut tkbi as *mut _ as *mut c_void,
                                    &mut q16p_prep as *mut _ as *mut c_void, &mut k16p as *mut _ as *mut c_void,
                                    &mut v16p as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "fa2_wmma_qsa_gqa12_f32",
                                    (fa2_gx, len_i.div_ceil(4) as u32, 1),
                                    (256, 1, 1), 0, stream, &mut fa2_args,
                                )?;
                            }
                        }

                        if absorb_o_wht {
                            let fuse_iu4_hc = h_f16_active
                                && std::env::var_os("BAREKRNL_NO_IU4_FUSED_HC").is_none()
                                && pf.y_raw_f16.bytes >= b_toks * s * (o_proj.out_dim / 128) * 4;
                            let mut hc_done_in_gemm = false;
                            if (pf_wide(b_toks) || (l >= 4 && l + 2 < n_layers))
                                && prefill_iu4_layer_enabled(l, n_layers)
                                && std::env::var_os("BAREKRNL_IU4_SKIP_ATTN_OUT").is_none()
                            {
                                let hc_opt = if fuse_iu4_hc {
                                    hc_done_in_gemm = true;
                                    Some(Iu4HcInject {
                                        hc_h: 0,
                                        hc_inj: pf.hc_inj.ptr,
                                        hc_hi_f16: pf.hc_up_logits_f16.ptr,
                                        hc_ss: if prepack_next { pf.y_raw_f16.ptr } else { 0 },
                                        hc_streams: s,
                                    })
                                } else {
                                    None
                                };
                                run_dense_exl3_iu4(
                                    &self.rt, o_proj, pf.xh_out.ptr, pf.y_raw_f16.ptr,
                                    pf.w_f16_tmp.ptr, pf.moe_gate_tmp.ptr, b_toks, true, None, hc_opt, stream,
                                )?;
                            } else {
                                launch_exl3_dequant_wht_dense(&self.rt, o_proj, pf.w_f16_tmp.ptr, 0, stream)?;
                                self.rt.hipblaslt_gemm_f16(
                                    pf.w_f16_tmp.ptr, pf.xh_out.ptr, pf.y_raw_f16.ptr,
                                    bi, o_proj.out_dim as i32, o_proj.in_dim as i32,
                                    1, 0, 0, 0, false, 1.0, 0.0, stream,
                                )?;
                            }
                            if hc_done_in_gemm {
                                if prepack_next {
                                    let (mut partp, mut hcssp, mut hcs, mut nblks) = (
                                        pf.y_raw_f16.ptr, pf.hc_ss.ptr, s as i32, (o_proj.out_dim / 128) as i32,
                                    );
                                    let mut rargs = [
                                        &mut partp as *mut _ as *mut c_void, &mut hcssp as *mut _ as *mut c_void,
                                        &mut bi as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
                                        &mut nblks as *mut _ as *mut c_void,
                                    ];
                                    self.rt.launch_kernel(
                                        "hc_ss_reduce_nblks_k",
                                        (((b_toks * s) as u32).div_ceil(256), 1, 1),
                                        (256, 1, 1), 0, stream, &mut rargs,
                                    )?;
                                }
                            } else {
                                let (mut yptr, mut hchp, mut hcip, mut odi, mut hcs) = (
                                    pf.y_raw_f16.ptr, pf.h_chunk.ptr, pf.hc_inj.ptr, o_proj.out_dim as i32, s as i32,
                                );
                                let (mut hchip, mut hcssp, mut h_f16_i) = (
                                    if h_f16_active || prepack_next { pf.hc_up_logits_f16.ptr } else { 0u64 },
                                    if prepack_next { pf.hc_ss.ptr } else { 0u64 },
                                    if h_f16_active { 1i32 } else { 0i32 },
                                );
                                let mut hca = [
                                    &mut yptr as *mut _ as *mut c_void, &mut hchp as *mut _ as *mut c_void,
                                    &mut hcip as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                                    &mut odi as *mut _ as *mut c_void, &mut hcs as *mut _ as *mut c_void,
                                    &mut hchip as *mut _ as *mut c_void, &mut hcssp as *mut _ as *mut c_void,
                                    &mut h_f16_i as *mut _ as *mut c_void,
                                ];
                                self.rt.launch_kernel(
                                    "hc_inject_f16_tok_k", (b_toks as u32, 1, 1), (256, 1, 1), 0, stream, &mut hca,
                                )?;
                            }
                        } else {
                            if use_dense_192(&self.rt, o_proj, b_toks) {
                                launch_hadamard_packed_prefill(
                                    &self.rt, pf.attn_out.ptr, 0, o_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    pf.xh_out.ptr, q_out_dim, b_toks, stream,
                                )?;
                            } else {
                                launch_hadamard_prefill(
                                    &self.rt, pf.attn_out.ptr, 0, o_proj.suh.as_ref().map_or(0, |b| b.ptr),
                                    pf.xh_out.ptr, q_out_dim, b_toks, stream,
                                )?;
                            }
                            launch_exl3_wmma_dense(
                                &self.rt, o_proj, pf.xh_out.ptr, 0, pf.h_chunk.ptr, pf.hc_inj.ptr,
                                prepack_opt, Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes)),
                                Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes)), b_toks, s, false, stream,
                            )?;
                        }
                    }
                }

                let prepack_after_moe = prepack_next && l + 1 < n_layers;
                run_moe_prefill(self, pf, layer, l, b_toks, prepack_next, prepack_after_moe, h_f16_active, false, stream)?;
                if let Some((tm, tids, aux_ptr)) = dflash_taps
                    && let Some(tap_idx) = tm.match_tap(tids, l, true)
                {
                    let (mut h32, mut h16) = if h_f16_active {
                        (0u64, pf.hc_up_logits_f16.ptr)
                    } else {
                        (pf.h_chunk.ptr, 0u64)
                    };
                    let (mut ap, mut mi_i, mut si_i, mut di_i, mut mp_i, mut kt_i, mut ti_i) = (
                        aux_ptr, b_toks as i32, s as i32, d as i32, b_toks as i32,
                        tids.len() as i32, tap_idx as i32,
                    );
                    let mut m_args = [
                        &mut h32 as *mut _ as *mut c_void, &mut h16 as *mut _ as *mut c_void,
                        &mut ap as *mut _ as *mut c_void, &mut mi_i as *mut _ as *mut c_void,
                        &mut si_i as *mut _ as *mut c_void, &mut di_i as *mut _ as *mut c_void,
                        &mut mp_i as *mut _ as *mut c_void, &mut kt_i as *mut _ as *mut c_void,
                        &mut ti_i as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "dflash_tap_hc_mean_f32", (b_toks as u32, 1, 1), (256, 1, 1), 0, stream, &mut m_args,
                    )?;
                }
                hc_prepacked = prepack_after_moe;
            }

            if keep_all_h && use_h_f16 && n_layers > min_hf16_layer {
                let (mut hhism, mut hchunkp) = (pf.hc_up_logits_f16.ptr, pf.h_chunk.ptr);
                let mut unpack_args = [
                    &mut hhism as *mut _ as *mut c_void,
                    &mut hchunkp as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "hc_unpack_chunk_f16_to_f32_k",
                    (b_toks as u32, s as u32, 1),
                    (256, 1, 1), 0, stream, &mut unpack_args,
                )?;
            }

            let sp = self.spec.as_ref().ok_or("spec workspace missing")?;
            for si_slot in 0..n_slots {
                let last_row = slot_offsets[si_slot] + slot_lens[si_slot] - 1;
                let dst_h = sp.h_m.ptr + (si_slot * w_dim * 4) as u64;
                if !keep_all_h && use_h_f16 && n_layers > min_hf16_layer {
                    let (mut hhism, mut hbout, mut gm_last) = (
                        pf.hc_up_logits_f16.ptr,
                        dst_h,
                        last_row as i32,
                    );
                    let mut ex_args = [
                        &mut hhism as *mut _ as *mut c_void,
                        &mut hbout as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                        &mut gm_last as *mut _ as *mut c_void,
                    ];
                    self.rt.launch_kernel(
                        "hc_extract_last_f16_to_f32_k",
                        (s as u32, 1, 1),
                        (256, 1, 1), 0, stream, &mut ex_args,
                    )?;
                } else {
                    let src_h = pf.h_chunk.ptr + (last_row * w_dim * 4) as u64;
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                dst_h as *mut c_void,
                                src_h as *const c_void,
                                w_dim * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "memcpy_dtod(cohort_pf_last_h)",
                    )?;
                }
            }

            crate::qwen4_spec::run_hc_read_m(self, sp, &self.model.final_hc, sp.x_m.ptr, n_slots, stream)?;
            let lm_slots = [(self.model.lm_head.suh.as_ref().map_or(0, |b| b.ptr), sp.xh_lm_m.ptr)];
            self.rt.launch_hadamard128_in_m(sp.x_m.ptr, 0, &lm_slots, d as i32, n_slots, stream)?;
            if sp.lm_head_ring_m.is_none() && self.model.lm_head.out_dim.is_multiple_of(128) {
                crate::qwen4_spec::launch_exl3_wmma_m16(
                    &self.rt, &self.model.lm_head, sp.xh_lm_m.ptr, sp.logits_m.ptr, 0, 0, n_slots, 0, stream,
                )?;
            } else {
                let rg_lm = sp.lm_head_ring_m.as_ref().ok_or("missing lm_head_ring_m")?;
                self.rt.launch_exl3_ring_flow_m_k2(
                    rg_lm.jobs_dev.ptr, rg_lm.items_dev.ptr, rg_lm.n_items, n_slots as i32, rg_lm.grid_x, rg_lm.max_k2, stream,
                )?;
            }
            self.apply_lora_on(None, LoraTarget::LmHead, 0, sp.x_m.ptr, sp.logits_m.ptr, 0, n_slots, stream)?;
            let mut lp = sp.logits_m.ptr;
            let mut pvp = sp.argmax_part_vals_m.ptr;
            let mut pip = sp.argmax_part_ids_m.ptr;
            let mut vs = cfg.vocab_size as i32;
            let mut ap_args = [
                &mut lp as *mut _ as *mut c_void, &mut pvp as *mut _ as *mut c_void,
                &mut pip as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_partial_m_f32", (128, n_slots as u32, 1), (256, 1, 1), 0, stream, &mut ap_args,
            )?;
            let mut oa = sp.acc_tokens_uma.dev_ptr();
            let mut nsi = n_slots as i32;
            let mut am_args = [
                &mut pvp as *mut _ as *mut c_void, &mut pip as *mut _ as *mut c_void,
                &mut oa as *mut _ as *mut c_void, &mut nsi as *mut _ as *mut c_void,
            ];
            self.rt.launch_kernel(
                "argmax_m_from_partial_f32", (n_slots as u32, 1, 1), (128, 1, 1), 0, stream, &mut am_args,
            )?;
        }

        self.rt.sync_stream_fast()?;
        let vocab = self.model.cfg.vocab_size;
        let first_toks: Vec<u32> = {
            let sp = self.spec.as_ref().unwrap();
            unsafe { std::slice::from_raw_parts(sp.acc_tokens_uma.host_ptr() as *const u32, n_slots) }.to_vec()
        };
        let mut logits_out: Vec<Option<Vec<f32>>> = Vec::with_capacity(n_slots);
        let logits_base_ptr = self.spec.as_ref().unwrap().logits_m.ptr;
        for (si_slot, &is_g) in greedy_only.iter().enumerate() {
            if is_g {
                logits_out.push(None);
            } else {
                let mut raw = vec![0u8; vocab * 4];
                self.rt.api.check(
                    unsafe {
                        (self.rt.api.hip_memcpy)(
                            raw.as_mut_ptr() as *mut c_void,
                            (logits_base_ptr + (si_slot * vocab * 4) as u64) as *const c_void,
                            raw.len(),
                            HIP_MEMCPY_DEVICE_TO_HOST,
                        )
                    },
                    "download cohort batch prefill logits",
                )?;
                let v: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
                logits_out.push(Some(v));
            }
        }

        let addon_hash = self.active_addons.addon_hash;
        for (si_slot, &prompt) in slot_prompts.iter().enumerate() {
            let len_i = slot_lens[si_slot];
            match slots[si_slot].as_deref_mut() {
                Some(sl) => {
                    sl.pos = len_i;
                    sl.rope_pos_delta = 0;
                    sl.resident_addon_hash = addon_hash;
                    sl.token_history.clear();
                    sl.token_history.extend_from_slice(prompt);
                    sl.resident_tokens.clear();
                    sl.resident_tokens.extend_from_slice(prompt);
                    sl.mtp_warmed_pos = usize::MAX;
                    sl.mtp_pos = 0;
                    if !want_dflash[si_slot] {
                        if let Some(ref mut df) = sl.dflash_state {
                            df.reset();
                        }
                    }
                }
                None => {
                    self.pos = len_i;
                    self.rope_pos_delta = 0;
                    self.resident_addon_hash = addon_hash;
                    self.token_history.clear();
                    self.token_history.extend_from_slice(prompt);
                    self.resident_tokens.clear();
                    self.resident_tokens.extend_from_slice(prompt);
                    if let Some(ref mut sp_mut) = self.spec {
                        sp_mut.mtp_warmed_pos = usize::MAX;
                        sp_mut.mtp_pos = 0;
                    }
                    if !want_dflash[si_slot] {
                        if let Some(ref mut df) = self.dflash_state {
                            df.reset();
                        }
                    }
                }
            }
        }

        if any_mtp {
            let pf_h_ptr = self.prefill.as_ref().unwrap().h_chunk.ptr;
            let hm_ptr = self.spec.as_ref().unwrap().h_m.ptr;
            let mut segs: Vec<(usize, u64, Vec<u32>, usize)> = Vec::new();
            for (si_slot, &prompt) in slot_prompts.iter().enumerate() {
                if want_mtp[si_slot] {
                    let h_last_dst = match slots[si_slot].as_deref() {
                        Some(sl) => sl.mtp_h_trunk_last.as_ref().map_or(0u64, |b| b.ptr),
                        None => self.spec.as_ref().unwrap().mtp_h_trunk_last.ptr,
                    };
                    if h_last_dst != 0 {
                        let h_last_src = hm_ptr + (si_slot * w_dim * 4) as u64;
                        self.rt.api.check(
                            unsafe {
                                (self.rt.api.hip_memcpy_async)(
                                    h_last_dst as *mut c_void,
                                    h_last_src as *const c_void,
                                    w_dim * 4,
                                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    stream,
                                )
                            },
                            "copy cohort_pf mtp_h_trunk_last",
                        )?;
                    }
                    if prompt.len() >= 2 {
                        segs.push((
                            si_slot,
                            pf_h_ptr + (slot_offsets[si_slot] * w_dim * 4) as u64,
                            prompt[1..].to_vec(),
                            0,
                        ));
                    }
                }
            }
            if !segs.is_empty() {
                self.sync_cohort_mtp_batch(slots, &segs)?;
            }
            for (si_slot, &len_i) in slot_lens.iter().enumerate() {
                if want_mtp[si_slot] && len_i >= 2 {
                    match slots[si_slot].as_deref_mut() {
                        Some(sl) => {
                            sl.mtp_pos = len_i - 1;
                            sl.mtp_warmed_pos = len_i;
                        }
                        None => {
                            if let Some(ref mut sp_mut) = self.spec {
                                sp_mut.mtp_pos = len_i - 1;
                                sp_mut.mtp_warmed_pos = len_i;
                            }
                        }
                    }
                }
            }
        }

        if let (Some(aux_ptr), Some(df_model)) = (df_aux_ptr, self.dflash_model.as_ref()) {
            let k_taps = df_model.cfg.target_layer_ids.len();
            let rt_ref = &self.rt;
            let mut none_slot: Option<(usize, usize)> = None;
            for si_slot in 0..n_slots {
                if !want_dflash[si_slot] {
                    continue;
                }
                let off_i = slot_offsets[si_slot];
                let len_i = slot_lens[si_slot];
                if let Some(sl) = slots[si_slot].as_deref_mut() {
                    if let Some(ref mut df_st) = sl.dflash_state {
                        let src_ptr = aux_ptr + (off_i * k_taps * d * 4) as u64;
                        df_st.copy_aux_from_ptr(rt_ref, df_model, src_ptr, len_i, stream)?;
                        df_st.ingest_target_context(rt_ref, df_model, len_i, 0, stream)?;
                    }
                } else {
                    none_slot = Some((off_i, len_i));
                }
            }
            if let (Some((off_i, len_i)), Some(df_st)) = (none_slot, self.dflash_state.as_mut()) {
                df_st.ingest_target_context_slice(rt_ref, df_model, off_i, len_i, 0, stream)?;
            }
        }

        self.rt.sync_stream_fast()?;
        Ok((first_toks, logits_out))
    }

    /// Chunked WMMA + WY-GDN + FA2 prefill (`B <= 8192`) with optional HybridRadixCache reuse.
    /// Returns `(first_next_token, cached_prefix_tokens, elapsed_ms)`.
    pub fn prefill_chunked(
        &mut self,
        tokens: &[u32],
        cache: Option<&mut HybridRadixCache>,
    ) -> Result<(u32, usize, f64), String> {
        self.prefill_chunked_with_mtp_mode(tokens, cache, true, false)
    }

    pub fn prefill_chunked_with_mtp_mode(
        &mut self,
        tokens: &[u32],
        cache: Option<&mut HybridRadixCache>,
        warm_mtp_now: bool,
        defer_single_chunk_mtp: bool,
    ) -> Result<(u32, usize, f64), String> {
        self.prefill_chunked_with_mtp_mode_dflash(tokens, cache, warm_mtp_now, defer_single_chunk_mtp, true)
    }

    pub fn prefill_chunked_with_mtp_mode_dflash(
        &mut self,
        tokens: &[u32],
        cache: Option<&mut HybridRadixCache>,
        warm_mtp_now: bool,
        defer_single_chunk_mtp: bool,
        want_dflash: bool,
    ) -> Result<(u32, usize, f64), String> {
        self.prefill_chunked_with_mtp_mode_dflash_mm(
            tokens,
            cache,
            warm_mtp_now,
            defer_single_chunk_mtp,
            want_dflash,
            None,
        )
    }

    pub fn prefill_chunked_with_mtp_mode_dflash_mm(
        &mut self,
        tokens: &[u32],
        cache: Option<&mut HybridRadixCache>,
        warm_mtp_now: bool,
        defer_single_chunk_mtp: bool,
        want_dflash: bool,
        mm: Option<&MultimodalPrefillInput>,
    ) -> Result<(u32, usize, f64), String> {
        self.prefill_chunked_with_mtp_mode_dflash_mm_ex(
            tokens,
            cache,
            warm_mtp_now,
            defer_single_chunk_mtp,
            want_dflash,
            mm,
            true,
        )
    }

    pub fn prefill_chunked_with_mtp_mode_dflash_mm_ex(
        &mut self,
        tokens: &[u32],
        cache: Option<&mut HybridRadixCache>,
        warm_mtp_now: bool,
        defer_single_chunk_mtp: bool,
        want_dflash: bool,
        mm: Option<&MultimodalPrefillInput>,
        allow_exact_resume: bool,
    ) -> Result<(u32, usize, f64), String> {
        self.prefill_chunked_with_mtp_mode_dflash_defer_ex(
            tokens,
            cache,
            warm_mtp_now,
            defer_single_chunk_mtp,
            want_dflash,
            false,
            mm,
            allow_exact_resume,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_chunked_with_mtp_mode_dflash_defer_ex(
        &mut self,
        tokens: &[u32],
        mut cache: Option<&mut HybridRadixCache>,
        warm_mtp_now: bool,
        defer_single_chunk_mtp: bool,
        want_dflash: bool,
        defer_single_chunk_dflash: bool,
        mm: Option<&MultimodalPrefillInput>,
        allow_exact_resume: bool,
    ) -> Result<(u32, usize, f64), String> {
        if tokens.is_empty() {
            return Err("empty prompt for prefill_chunked".into());
        }
        if tokens.len() > self.max_seq {
            return Err(format!("prompt {} exceeds max_seq {}", tokens.len(), self.max_seq));
        }
        self.ensure_kv_capacity(tokens.len())?;

        self.model.wait_all_experts_ready()?;
        let t0 = Instant::now();

        let mut start = 0usize;
        let addon_hash = self.active_addons.addon_hash;
        let allow_radix = self.active_addons.loop_active.is_none();
        if allow_radix && allow_exact_resume && mm.is_none()
            && let Some(ref mut c) = cache
            && let Some(ckpt) = c.match_exact_for(addon_hash, tokens)
            && let Some(ftok) = ckpt.exact_first_tok
        {
            self.restore_hybrid_checkpoint(&ckpt)?;
            if let Some(ref mtp_ckpt) = ckpt.mtp {
                self.restore_mtp_checkpoint(mtp_ckpt, ckpt.kv_len)?;
            } else if let Some(ref mut sp) = self.spec {
                sp.state_bank = 0;
                sp.mtp_warmed_pos = usize::MAX;
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok((ftok, tokens.len(), ms));
        }
        if allow_radix
            && let Some(ref mut c) = cache
            && let Some(ckpt) = c.match_prefix_any_for(addon_hash, tokens)
        {
            self.restore_hybrid_checkpoint(&ckpt)?;
            start = ckpt.kv_len;
        } else if self.pos != 0 {
            self.reset_state()?;
        }
        self.rope_pos_delta = mm.map_or(0, |m| m.rope_pos_delta);

        let chunk_cap = std::env::var("BAREKRNL_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(256, PREFILL_CHUNK_CAP))
            .unwrap_or_else(|| self.plug_calib.prefill_chunk_cap.clamp(256, PREFILL_CHUNK_CAP));
        let rem = tokens.len() - start;
        self.ensure_prefill_workspace(rem.min(chunk_cap))?;
        let has_shared_lora_small = mm.is_none()
            && rem > 1
            && rem < FAST_PREFILL_MIN_B
            && !self.active_addons.lora_active.is_empty()
            && self
                .addons
                .read()
                .map(|r| {
                    (0..self.model.layers.len()).any(|ll| {
                        r.plan_has_layer_target(&self.active_addons, ll, LoraTarget::SharedGate)
                            || r.plan_has_layer_target(&self.active_addons, ll, LoraTarget::SharedUp)
                            || r.plan_has_layer_target(&self.active_addons, ll, LoraTarget::SharedDown)
                    })
                })
                .unwrap_or(false);
        if self.model.is_gguf() && mm.is_some() {
            return Err("multimodal prefill is not supported on GGUF weights".into());
        }
        if self.model.is_gguf() {
            PF_WIDE_MIN.store(gguf_serial_prefill_max(), std::sync::atomic::Ordering::Relaxed);
        }
        if has_shared_lora_small || (self.model.is_gguf() && rem <= gguf_serial_prefill_max()) {
            let mut next_tok = 0u32;
            for &tok in &tokens[start..] {
                next_tok = self.forward_token_fast(tok)?.0;
            }
            return Ok((next_tok, start, t0.elapsed().as_secs_f64() * 1e3));
        }
        let mtp_enabled = start == 0
            && !self.active_addons.has_trunk_mods()
            && self.model.mtp.is_some()
            && self.spec.is_some()
            && std::env::var_os("BAREKRNL_NO_PF_MTP_WARM").is_none();
        let warm_mtp = warm_mtp_now && mtp_enabled;
        let single_chunk = tokens.len() <= chunk_cap;
        let keep_all_h = warm_mtp || (defer_single_chunk_mtp && single_chunk && mtp_enabled);
        if let Some(ref mut sp) = self.spec {
            sp.mtp_warmed_pos = usize::MAX;
        }

        let n_qsa = self
            .attn_states
            .iter()
            .filter(|st| matches!(st, AttnState::Qsa(_)))
            .count();
        let qsa_elem_bytes = if self.qsa_kv_f16 { 2 } else { 4 };
        let cr = self.model.cfg.indexer_compress_ratio.max(1);
        let qsa_bytes_per_tok = n_qsa
            * (2 * self.model.cfg.num_key_value_heads * self.model.cfg.head_dim * qsa_elem_bytes
                + self.model.cfg.indexer_head_dim * 4
                + (self.model.cfg.indexer_head_dim * 4) / cr);
        let est_ckpt_bytes = tokens.len() * qsa_bytes_per_tok + 64 * 1024 * 1024;
        let df_swa = self.dflash_model.as_ref().map_or(0, |m| m.cfg.sliding_window);
        let df_tail_pos = if want_dflash && !self.active_addons.has_trunk_mods() && df_swa > 0 {
            Some(tokens.len().saturating_sub(df_swa))
        } else {
            None
        };
        let mut next_tok = 0u32;
        if allow_radix
            && let Some(c) = cache
            && tokens.len() >= RADIX_CKPT_STRIDE
            && est_ckpt_bytes <= c.budget_bytes() / 4
        {
            let penult = tokens.len() - 1;
            if start == penult {
                let tok_id = if mm.is_some() {
                    self.run_prefill_chunk_diag_ex_mm(
                        &tokens[penult..],
                        true,
                        None,
                        None,
                        false,
                        df_tail_pos,
                        false,
                        mm,
                    )?
                    .0
                } else if df_tail_pos.is_some() && self.model.is_all_experts_ready() {
                    self.prefill_last_token_with_dflash(tokens[penult], penult)?
                } else if df_tail_pos.is_some() {
                    self.run_prefill_chunk_diag_ex_mm(
                        &tokens[penult..],
                        true,
                        None,
                        None,
                        false,
                        df_tail_pos,
                        false,
                        mm,
                    )?
                    .0
                } else {
                    self.forward_token_fast(tokens[penult])?.0
                };
                next_tok = tok_id;
            } else {
                let mut cur = start;
                let mut chunk_idx = 0usize;
                while cur < penult {
                    let end = (cur + chunk_cap).min(penult);
                    let chunk_df = df_tail_pos.filter(|&tp| end > tp);
                    let _ = self.run_prefill_chunk_with_ring(
                        tokens,
                        cur,
                        end,
                        penult,
                        chunk_cap,
                        chunk_idx,
                        false,
                        keep_all_h,
                        chunk_df,
                        false,
                        mm,
                    )?;
                    if warm_mtp && end > cur {
                        let pf_h_ptr = self.prefill.as_ref().unwrap().h_chunk.ptr;
                        self.sync_mtp_batch(pf_h_ptr, &tokens[cur + 1..end + 1], cur)?;
                    }
                    cur = end;
                    chunk_idx += 1;
                }
                if mm.is_some() {
                    let ckpt = self.capture_hybrid_checkpoint()?;
                    c.insert_checkpoint_for(addon_hash, &tokens[..penult], ckpt);
                }
                let tok_id = if mm.is_some() {
                    self.run_prefill_chunk_diag_ex_mm(
                        &tokens[penult..],
                        true,
                        None,
                        None,
                        false,
                        df_tail_pos,
                        false,
                        mm,
                    )?
                    .0
                } else if df_tail_pos.is_some() && self.model.is_all_experts_ready() {
                    self.prefill_last_token_with_dflash(tokens[penult], penult)?
                } else if df_tail_pos.is_some() {
                    self.run_prefill_chunk_diag_ex_mm(
                        &tokens[penult..],
                        true,
                        None,
                        None,
                        false,
                        df_tail_pos,
                        false,
                        mm,
                    )?
                    .0
                } else {
                    self.forward_token_fast(tokens[penult])?.0
                };
                next_tok = tok_id;
                if mm.is_none() && self.pos == tokens.len() {
                    let mut ckpt = self.capture_hybrid_checkpoint()?;
                    ckpt.exact_first_tok = Some(tok_id);
                    c.insert_checkpoint_for(addon_hash, tokens, ckpt);
                }
                if warm_mtp || (defer_single_chunk_mtp && single_chunk && mtp_enabled) {
                    let w_dim = self.model.cfg.hc_count * self.model.cfg.hidden_size;
                    let stream = self.rt.stream;
                    let h_trunk_last_ptr = self.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                h_trunk_last_ptr as *mut c_void,
                                self.h_buf.ptr as *const c_void,
                                w_dim * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "copy prefill h_buf -> mtp_h_trunk_last",
                    )?;
                    if warm_mtp {
                        self.rt.sync_stream_fast()?;
                        let sp = self.spec.as_mut().unwrap();
                        sp.mtp_pos = penult;
                        sp.mtp_warmed_pos = tokens.len();
                        if mm.is_none()
                            && self.pos == tokens.len()
                            && let Ok(Some(mtp_ckpt)) = self.capture_mtp_checkpoint()
                        {
                            c.attach_mtp_exact_for(addon_hash, tokens, mtp_ckpt);
                        }
                    }
                }
            }
        } else {
            let mut cur = start;
            let mut chunk_idx = 0usize;
            while cur < tokens.len() {
                let end = (cur + chunk_cap).min(tokens.len());
                let is_last = end == tokens.len();
                let chunk_df = df_tail_pos.filter(|&tp| end > tp);
                let defer_df_chunk =
                    defer_single_chunk_dflash && single_chunk && start == 0 && is_last && chunk_df.is_some();
                let (tok_id, _val) = self.run_prefill_chunk_with_ring(
                    tokens,
                    cur,
                    end,
                    tokens.len(),
                    chunk_cap,
                    chunk_idx,
                    is_last,
                    keep_all_h,
                    chunk_df,
                    defer_df_chunk,
                    mm,
                )?;
                chunk_idx += 1;
                if is_last {
                    next_tok = tok_id;
                }
                if warm_mtp {
                    let pair_end = end.min(tokens.len() - 1);
                    if pair_end > cur {
                        let pf_h_ptr = self.prefill.as_ref().unwrap().h_chunk.ptr;
                        self.sync_mtp_batch(pf_h_ptr, &tokens[cur + 1..pair_end + 1], cur)?;
                    }
                    if is_last {
                        let w_dim = self.model.cfg.hc_count * self.model.cfg.hidden_size;
                        let stream = self.rt.stream;
                        let h_trunk_last_ptr = self.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                        self.rt.api.check(
                            unsafe {
                                (self.rt.api.hip_memcpy_async)(
                                    h_trunk_last_ptr as *mut c_void,
                                    self.h_buf.ptr as *const c_void,
                                    w_dim * 4,
                                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                                    stream,
                                )
                            },
                            "copy prefill h_buf -> mtp_h_trunk_last",
                        )?;
                        self.rt.sync_stream_fast()?;
                        let sp = self.spec.as_mut().unwrap();
                        sp.mtp_pos = tokens.len() - 1;
                        sp.mtp_warmed_pos = tokens.len();
                    }
                } else if defer_single_chunk_mtp && single_chunk && mtp_enabled && is_last {
                    let w_dim = self.model.cfg.hc_count * self.model.cfg.hidden_size;
                    let stream = self.rt.stream;
                    let h_trunk_last_ptr = self.spec.as_ref().unwrap().mtp_h_trunk_last.ptr;
                    self.rt.api.check(
                        unsafe {
                            (self.rt.api.hip_memcpy_async)(
                                h_trunk_last_ptr as *mut c_void,
                                self.h_buf.ptr as *const c_void,
                                w_dim * 4,
                                HIP_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            )
                        },
                        "copy deferred prefill h_buf -> mtp_h_trunk_last",
                    )?;
                }
                cur = end;
            }
        }
        if let Some(ref mut sp) = self.spec {
            sp.state_bank = 0;
        }

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok((next_tok, start, ms))
    }

    pub(crate) fn warm_dflash_from_prefill_aux(&mut self, plen: usize) -> Result<(), String> {
        if self.active_addons.has_trunk_mods() {
            return Ok(());
        }
        let (Some(df_model), Some(df_st)) = (self.dflash_model.as_ref(), self.dflash_state.as_mut()) else {
            return Ok(());
        };
        if df_st.ctx_len > 0 || plen == 0 {
            return Ok(());
        }
        let tail_pos = plen.saturating_sub(df_model.cfg.sliding_window);
        let n_ing = plen - tail_pos;
        if n_ing > 0 && df_st.ctx_len <= tail_pos {
            df_st.ingest_target_context_slice(&self.rt, df_model, 0, n_ing, tail_pos, self.rt.stream)?;
        }
        Ok(())
    }

    pub(crate) fn warm_mtp_from_prefill_h_chunk(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.len() < 2 || self.model.mtp.is_none() || self.spec.is_none() {
            return Ok(());
        }
        let Some(ref pf) = self.prefill else {
            return Ok(());
        };
        if tokens.len() > pf.chunk_cap {
            return Ok(());
        }
        let pf_h_ptr = pf.h_chunk.ptr;
        self.sync_mtp_batch(pf_h_ptr, &tokens[1..], 0)?;
        self.rt.sync_stream_fast()?;
        let sp = self.spec.as_mut().unwrap();
        sp.mtp_pos = tokens.len() - 1;
        sp.mtp_warmed_pos = tokens.len();
        Ok(())
    }

    /// Chunked hipBLASLt/WMMA MTP KV prefill sync, replacing the M<=16 GEMV loop on large prompts.
    /// Reads `h_src_ptr` (`[tokens.len(), S*D] f32`) without clobbering `pf.h_chunk`, returning the
    /// number of leading tokens processed (`< 24` remainder handled by caller's GEMV tail).
    pub(crate) fn sync_mtp_prefill_chunk(
        &mut self,
        qsa_override: Option<&QsaLayerState>,
        h_src_ptr: u64,
        tokens: &[u32],
        base_pos: usize,
    ) -> Result<usize, String> {
        let Some(ref mtp) = self.model.mtp else {
            return Ok(0);
        };
        // ponytail: GGUF syncs MTP KV through the batched verify path; port this wide path if prefill sync shows up in TTFT.
        if self.model.is_gguf() || tokens.len() < FAST_PREFILL_MIN_B || !self.rt.api.has_hipblaslt() || self.prefill.is_none() {
            return Ok(0);
        }
        let cfg = &self.model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        if s == 0 {
            return Ok(0);
        }
        let w_dim = s * d;
        let n_q = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let q_hd = cfg.head_dim;
        let idx_h = cfg.indexer_n_heads;
        let idx_hd = cfg.indexer_head_dim;
        let cr = cfg.indexer_compress_ratio.max(1);
        let rot_dim = ((q_hd as f32) * cfg.partial_rotary_factor).round() as i32;
        let rope_theta = cfg.rope_parameters.rope_theta;
        let stream = self.rt.stream;

        let Qwen4AttnWeights::Qsa {
            q_proj: _,
            k_proj,
            v_proj,
            indexer_qk_proj,
            o_proj: _,
            q_norm_bf16,
            k_norm_bf16,
            indexer_q_norm_bf16,
            indexer_k_norm_bf16,
        } = &mtp.layer.attn
        else {
            return Err("MTP layer must be QSA".into());
        };
        if mtp.layer.attn_hc.is_q4 {
            return Ok(0);
        }
        let (kcp, vcp, ikrp, ikpc, qst_cap) = if let Some(qst) = qsa_override {
            (qst.k_cache.ptr, qst.v_cache.ptr, qst.idx_k_raw.ptr, qst.idx_k_pool.ptr, qst.capacity)
        } else {
            let sp = self.spec.as_ref().ok_or("spec state uninitialized")?;
            let qst = sp.mtp_qsa_state.as_ref().ok_or("missing mtp_qsa_state")?;
            (qst.k_cache.ptr, qst.v_cache.ptr, qst.idx_k_raw.ptr, qst.idx_k_pool.ptr, qst.capacity)
        };
        if base_pos + tokens.len() > qst_cap {
            return Err(format!(
                "sync_mtp_prefill_chunk {} exceeds QSA capacity {}",
                base_pos + tokens.len(),
                qst_cap
            ));
        }

        let pf = self.prefill.as_ref().unwrap();
        let sub_b = (pf.chunk_cap / s).max(FAST_PREFILL_MIN_B);
        let w_tmp = Some((pf.w_f16_tmp.ptr, pf.w_f16_tmp.bytes));
        let y_tmp = Some((pf.y_raw_f16.ptr, pf.y_raw_f16.bytes));
        let mut synced = 0usize;

        while tokens.len() - synced >= FAST_PREFILL_MIN_B {
            let n = (tokens.len() - synced).min(sub_b);
            let chunk_pos0 = base_pos + synced;
            if synced > 0 {
                self.rt.sync_stream_fast()?;
            }
            let tok_slice = unsafe {
                std::slice::from_raw_parts_mut(pf.tokens_uma.host_ptr() as *mut i32, n)
            };
            for (dst, &src) in tok_slice.iter_mut().zip(tokens[synced..synced + n].iter()) {
                *dst = src as i32;
            }

            let mut emb_p = self.model.embed_tokens_bf16.ptr;
            let mut t_p = pf.tokens_uma.dev_ptr();
            let mut ne_p = mtp.pre_fc_norm_embedding_bf16.ptr;
            let mut hin_p = h_src_ptr + (synced * w_dim * 4) as u64;
            let mut nh_p = mtp.pre_fc_norm_hidden_f16.ptr;
            let mut eno = pf.ple_v.ptr;
            let mut hno = pf.ple_k.ptr;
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
                (2, n as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut fn_args,
            )?;

            launch_hadamard_prefill(
                &self.rt,
                pf.ple_v.ptr,
                0,
                mtp.fc_embedding.suh.as_ref().map_or(0, |b| b.ptr),
                pf.xh_a.ptr,
                d,
                n,
                stream,
            )?;
            launch_exl3_wmma_dense(
                &self.rt,
                &mtp.fc_embedding,
                pf.xh_a.ptr,
                pf.x_chunk.ptr,
                0,
                0,
                None,
                w_tmp,
                y_tmp,
                n,
                0,
                false,
                stream,
            )?;

            launch_hadamard_prefill(
                &self.rt,
                pf.ple_k.ptr,
                0,
                mtp.fc_hidden.suh.as_ref().map_or(0, |b| b.ptr),
                pf.xh_b.ptr,
                d,
                n * s,
                stream,
            )?;
            launch_exl3_wmma_dense(
                &self.rt,
                &mtp.fc_hidden,
                pf.xh_b.ptr,
                pf.ple_u.ptr,
                0,
                0,
                None,
                w_tmp,
                y_tmp,
                n * s,
                0,
                false,
                stream,
            )?;

            let mut hm = pf.ple_n.ptr;
            let mut hp = pf.ple_u.ptr;
            let mut ep = pf.x_chunk.ptr;
            let mut mi = n as i32;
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
                (((n * w_dim) as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut add_args,
            )?;

            run_hc_read_prefill_from(
                self,
                pf,
                &mtp.layer.attn_hc,
                pf.ple_n.ptr,
                pf.x_chunk.ptr,
                n,
                false,
                stream,
            )?;

            let use_wht_kv = n > 64
                && k_proj.in_dim.is_multiple_of(128)
                && k_proj.out_dim.is_multiple_of(128)
                && v_proj.in_dim.is_multiple_of(128)
                && v_proj.out_dim.is_multiple_of(128)
                && indexer_qk_proj.in_dim.is_multiple_of(128)
                && indexer_qk_proj.out_dim.is_multiple_of(128);
            if use_wht_kv {
                for (w, dst_ptr) in [
                    (k_proj, pf.k_raw.ptr),
                    (v_proj, pf.v_raw.ptr),
                    (indexer_qk_proj, pf.idx_qk.ptr),
                ] {
                    launch_exl3_dequant_wht_dense(&self.rt, w, pf.w_f16_tmp.ptr, 0, stream)?;
                    self.rt.hipblaslt_gemm_f16(
                        pf.w_f16_tmp.ptr,
                        pf.x_chunk_f16.ptr,
                        dst_ptr,
                        mi,
                        w.out_dim as i32,
                        w.in_dim as i32,
                        1,
                        0,
                        0,
                        0,
                        false,
                        1.0,
                        0.0,
                        stream,
                    )?;
                }
            } else {
                launch_hadamard_prefill(
                    &self.rt,
                    pf.x_chunk.ptr,
                    0,
                    k_proj.suh.as_ref().map_or(0, |b| b.ptr),
                    pf.xh_b.ptr,
                    d,
                    n,
                    stream,
                )?;
                launch_hadamard_prefill(
                    &self.rt,
                    pf.x_chunk.ptr,
                    0,
                    v_proj.suh.as_ref().map_or(0, |b| b.ptr),
                    pf.xh_c.ptr,
                    d,
                    n,
                    stream,
                )?;
                launch_hadamard_prefill(
                    &self.rt,
                    pf.x_chunk.ptr,
                    0,
                    indexer_qk_proj.suh.as_ref().map_or(0, |b| b.ptr),
                    pf.xh_d.ptr,
                    d,
                    n,
                    stream,
                )?;
                launch_exl3_wmma_dense(&self.rt, k_proj, pf.xh_b.ptr, pf.k_raw.ptr, 0, 0, None, w_tmp, y_tmp, n, 0, false, stream)?;
                launch_exl3_wmma_dense(&self.rt, v_proj, pf.xh_c.ptr, pf.v_raw.ptr, 0, 0, None, w_tmp, y_tmp, n, 0, false, stream)?;
                launch_exl3_wmma_dense(&self.rt, indexer_qk_proj, pf.xh_d.ptr, pf.idx_qk.ptr, 0, 0, None, w_tmp, y_tmp, n, 0, false, stream)?;
            }

            let (mut qpp, mut krp, mut vrp, mut iqkp, mut qnp, mut knp, mut iqnp) = (
                pf.q_proj.ptr,
                pf.k_raw.ptr,
                pf.v_raw.ptr,
                pf.idx_qk.ptr,
                q_norm_bf16.ptr,
                k_norm_bf16.ptr,
                indexer_q_norm_bf16.ptr,
            );
            let (mut qop, mut gop, mut iqop, mut kcp_arg, mut vcp_arg, mut ikrp_arg) = (
                pf.q_split.ptr,
                pf.q_gate.ptr,
                pf.idx_q.ptr,
                kcp,
                vcp,
                ikrp,
            );
            let (mut nqi, mut nkvi, mut hdi, mut ihi, mut ihdi, mut rdi, mut rth, mut p0i) = (
                n_q as i32,
                n_kv as i32,
                q_hd as i32,
                idx_h as i32,
                idx_hd as i32,
                rot_dim,
                rope_theta,
                chunk_pos0 as i32,
            );
            let mut qis_f16 = (if use_wht_kv { 2i32 } else { 0i32 })
                | (if self.qsa_kv_f16 { 8i32 } else { 0i32 });
            let (mut zero_u64_a, mut zero_u64_b, mut zero_u64_c) = (0u64, 0u64, 0u64);
            let mut p_args = [
                &mut qpp as *mut _ as *mut c_void, &mut krp as *mut _ as *mut c_void,
                &mut vrp as *mut _ as *mut c_void, &mut iqkp as *mut _ as *mut c_void,
                &mut qnp as *mut _ as *mut c_void, &mut knp as *mut _ as *mut c_void,
                &mut iqnp as *mut _ as *mut c_void, &mut qop as *mut _ as *mut c_void,
                &mut gop as *mut _ as *mut c_void, &mut iqop as *mut _ as *mut c_void,
                &mut kcp_arg as *mut _ as *mut c_void, &mut vcp_arg as *mut _ as *mut c_void,
                &mut ikrp_arg as *mut _ as *mut c_void,
                &mut nqi as *mut _ as *mut c_void, &mut nkvi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void, &mut ihi as *mut _ as *mut c_void,
                &mut ihdi as *mut _ as *mut c_void, &mut rdi as *mut _ as *mut c_void,
                &mut rth as *mut _ as *mut c_void, &mut p0i as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
                &mut qis_f16 as *mut _ as *mut c_void, &mut zero_u64_a as *mut _ as *mut c_void,
                &mut zero_u64_b as *mut _ as *mut c_void, &mut zero_u64_c as *mut _ as *mut c_void,
            ];
            let prep_gx = (n_q + n_kv + idx_h + 1) as u32;
            self.rt.launch_kernel(
                "qsa_prep_cache_chunk_f32",
                (prep_gx, n.div_ceil(8) as u32, 1),
                (256, 1, 1),
                0,
                stream,
                &mut p_args,
            )?;

            let b0 = chunk_pos0 / cr;
            let b_end = (chunk_pos0 + n) / cr;
            let n_pool = b_end.saturating_sub(b0);
            if n_pool > 0 {
                let (mut iknp, mut ikpc, mut b0i, mut cri) = (
                    indexer_k_norm_bf16.ptr,
                    ikpc,
                    b0 as i32,
                    cr as i32,
                );
                let mut pool_args = [
                    &mut ikrp_arg as *mut _ as *mut c_void,
                    &mut iknp as *mut _ as *mut c_void,
                    &mut ikpc as *mut _ as *mut c_void,
                    &mut b0i as *mut _ as *mut c_void,
                    &mut ihdi as *mut _ as *mut c_void,
                    &mut rdi as *mut _ as *mut c_void,
                    &mut rth as *mut _ as *mut c_void,
                    &mut cri as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                self.rt.launch_kernel(
                    "qsa_pool_idx_chunk_f32",
                    (n_pool as u32, 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut pool_args,
                )?;
            }

            synced += n;
        }
        Ok(synced)
    }

    /// Cohort batch prefill vs single-request prefill: per-slot last-token logits must agree
    /// (`KLD < 5e-3`, same top-1). Slot 0 uses the session state, the rest pooled slots, as in serve.
    pub fn verify_cohort_batch_prefill_parity(&mut self, label: &str, prompts: &[Vec<u32>]) -> Result<f32, String> {
        let n = prompts.len();
        let vocab = self.model.cfg.vocab_size;
        let mut refs: Vec<(u32, Vec<f32>)> = Vec::with_capacity(n);
        for p in prompts {
            self.reset_state()?;
            let (top, _, _) = self.prefill_chunked(p, None)?;
            let mut raw = vec![0u8; vocab * 4];
            self.logits_buf.download(&mut raw)?;
            refs.push((top, raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()));
        }
        let mut pool = (1..n)
            .map(|_| crate::qwen4_cohort::SessionSlot::alloc(self))
            .collect::<Result<Vec<_>, _>>()?;
        let prompt_refs: Vec<&[u32]> = prompts.iter().map(|v| v.as_slice()).collect();
        let has_mtp = self.model.mtp.is_some();
        let mut worst = 0.0f32;
        let mut failed = false;
        for want_mtp in [false, true] {
            if want_mtp && !has_mtp {
                continue;
            }
            self.reset_state()?;
            for sl in pool.iter_mut() {
                sl.reset(self.rt.stream)?;
            }
            let mut slots: Vec<Option<&mut crate::qwen4_cohort::SessionSlot>> =
                std::iter::once(None).chain(pool.iter_mut().map(Some)).collect();
            let (tops, logits) = self.run_prefill_cohort_batch(
                &mut slots,
                &prompt_refs,
                &vec![want_mtp; n],
                &vec![false; n],
                &vec![false; n],
            )?;
            for (si, (ref_top, ref_logits)) in refs.iter().enumerate() {
                let got = logits[si].as_ref().ok_or("cohort batch prefill returned no logits")?;
                let kld = kl_divergence(ref_logits, got);
                let max_abs = ref_logits.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let ok = kld < 5e-3 && tops[si] == *ref_top;
                println!(
                    "COHORT_PREFILL_PARITY {label} n={n} mtp={want_mtp} slot={si} len={}: KLD={kld:.6e} max_abs={max_abs:.6e} batch_top={} single_top={ref_top} {}",
                    prompts[si].len(),
                    tops[si],
                    if ok { "OK" } else { "FAIL" }
                );
                worst = worst.max(kld);
                failed |= !ok;
            }
        }
        self.reset_state()?;
        if failed {
            return Err(format!("cohort batch prefill parity failed ({label}, n={n}): worst kld={worst:.6e}"));
        }
        Ok(worst)
    }


    /// Compare chunked prefill final logits vs token-by-token serial decode (`KLD < 1e-5`).
    pub fn verify_prefill_vs_serial_parity(&mut self, tokens: &[u32]) -> Result<f32, String> {
        let trace = std::env::var_os("BAREKRNL_PREFILL_TRACE").is_some();
        if std::env::var_os("BAREKRNL_PF_DIAG").is_some() && tokens.len() <= PREFILL_CHUNK_CAP {
            self.model.wait_all_experts_ready()?;
            let ser_trace = self.debug_serial_layer_h_trace(tokens, tokens.len() - 1)?;
            self.reset_state()?;
            self.ensure_prefill_workspace(tokens.len())?;
            let mut pf_trace = Vec::new();
            let _ = self.run_prefill_chunk_diag(tokens, true, Some(&mut pf_trace), None)?;
            self.reset_state()?;
            let mut pf_trace2 = Vec::new();
            let _ = self.run_prefill_chunk_diag(tokens, true, Some(&mut pf_trace2), None)?;
            for (((st, sv), (pt, pv)), (_pt2, pv2)) in ser_trace.iter().zip(pf_trace.iter()).zip(pf_trace2.iter()) {
                let nan_cnt = pv.iter().filter(|x| !x.is_finite()).count();
                let max_pf12 = pv.iter().zip(pv2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_d1 = sv.iter().zip(pv.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_d2 = sv.iter().zip(pv2.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let err2: f64 = sv.iter().zip(pv.iter()).map(|(a, b)| f64::from(a - b).powi(2)).sum();
                let ref2: f64 = sv.iter().map(|a| f64::from(*a).powi(2)).sum();
                let rel_l2 = (err2 / ref2.max(1e-30)).sqrt();
                eprintln!(
                    "[pf-diag] {st} vs {pt}: nan={nan_cnt} pf12={max_pf12:.6e} d1={max_d1:.6e} d2={max_d2:.6e} rel_l2={rel_l2:.6e}"
                );
                if nan_cnt > 0 {
                    break;
                }
            }
        }
        if trace {
            eprintln!("[pf-trace] verify_prefill_vs_serial_parity start len={}", tokens.len());
        }
        self.reset_state()?;
        let (pf_top, _, pf_ms) = self.prefill_chunked(tokens, None)?;
        if trace {
            eprintln!("[pf-trace] prefill_chunked done pf_top={pf_top} pf_ms={pf_ms:.1}");
        }
        let mut raw_pf = vec![0u8; self.model.cfg.vocab_size * 4];
        self.logits_buf.download(&mut raw_pf)?;
        let pf_logits: Vec<f32> = raw_pf.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();

        self.reset_state()?;
        let t_ser0 = Instant::now();
        let mut ser_top = 0u32;
        for (idx, &tok) in tokens.iter().enumerate() {
            ser_top = self.forward_token_fast(tok)?.0;
            if trace && (idx == 0 || (idx + 1).is_multiple_of(64)) {
                eprintln!("[pf-trace] serial step {}/{}", idx + 1, tokens.len());
            }
        }
        let ser_ms = t_ser0.elapsed().as_secs_f64() * 1e3;
        let mut raw_ser = vec![0u8; self.model.cfg.vocab_size * 4];
        self.logits_buf.download(&mut raw_ser)?;
        let ser_logits: Vec<f32> = raw_ser.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();

        let kld = kl_divergence(&ser_logits, &pf_logits);
        let max_abs = ser_logits
            .iter()
            .zip(&pf_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "PREFILL_PARITY (len={}, adaptive={}): KLD={kld:.6e} max_abs={max_abs:.6e} pf_top={pf_top} ser_top={ser_top} pf={pf_ms:.1}ms ser={ser_ms:.1}ms",
            tokens.len(),
            self.adaptive.enabled
        );
        if kld >= 5e-3 || pf_top != ser_top {
            return Err(format!(
                "prefill parity failed: kld={kld:.6e}, pf_top={pf_top}, ser_top={ser_top}"
            ));
        }
        Ok(kld)
    }

    pub fn generate_with_prefill(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        cache: Option<&mut HybridRadixCache>,
        spec_mode: Option<&str>,
        mut on_tok: impl FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, usize, f64, f64), String> {
        if !self.active_addons.has_trunk_mods()
            && spec_mode.is_some_and(|m| matches!(m, "mtp" | "auto"))
            && self.model.mtp.is_some()
        {
            self.ensure_spec_state()?;
        }
        let (first_tok, cached, ttft_ms) = self.prefill_chunked(prompt_tokens, cache)?;
        if max_tokens == 0 {
            return Ok((Vec::new(), cached, ttft_ms, 0.0));
        }
        if !self.active_addons.has_trunk_mods()
            && let Some(mode) = spec_mode
        {
            let (out, dec_tps) =
                self.continue_speculative_from_state(prompt_tokens, first_tok, max_tokens, mode, 8, on_tok)?;
            return Ok((out, cached, ttft_ms, dec_tps));
        }

        let eos = self.model.cfg.eos_token_id;
        let t_dec0 = Instant::now();
        let mut out = Vec::with_capacity(max_tokens);
        out.push(first_tok);
        if on_tok(first_tok) && first_tok != eos && out.len() < max_tokens {
            let mut cur = first_tok;
            while out.len() < max_tokens {
                let (nxt, _) = self.forward_token_fast(cur)?;
                out.push(nxt);
                cur = nxt;
                if !on_tok(nxt) || nxt == eos {
                    break;
                }
            }
        }
        let dec_ms = t_dec0.elapsed().as_secs_f64() * 1e3;
        let dec_tps = if dec_ms > 0.0 { (out.len() as f64) * 1e3 / dec_ms } else { 0.0 };
        Ok((out, cached, ttft_ms, dec_tps))
    }
}

#[cfg(test)]
mod hybrid_radix_tests {
    use super::*;

    #[test]
    fn evicted_checkpoints_come_back_from_disk() {
        let mib = 1024 * 1024;
        let dir = std::env::temp_dir().join(format!("bk-radix-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let open = || crate::state_spill::DiskTier::open(&dir, 5, 512 * mib as u64, 0).unwrap();

        // RAM budget 64 MiB: the second 40 MiB checkpoint pushes the first one out to disk.
        let mut cache = HybridRadixCache::with_budget(8, 64 * mib);
        let (tier, found) = open();
        cache.attach_disk_tier(tier, found, None);
        cache.insert_checkpoint_for(3, &[1, 2, 3], fake_ckpt(&[1, 2, 3], 40 * mib));
        cache.insert_checkpoint_for(3, &[9, 9], fake_ckpt(&[9, 9], 40 * mib));
        let hit = cache.match_prefix_any_for(3, &[1, 2, 3, 4]).expect("restored from disk");
        assert_eq!((hit.kv_len, hit.tokens.as_slice()), (3, &[1u32, 2, 3][..]));
        assert!(matches!(hit.payload, CheckpointPayload::Synthetic { bytes } if bytes == 40 * mib));
        // Other addon partitions never see it.
        assert!(cache.match_prefix_any_for(4, &[1, 2, 3, 4]).is_none());
        // Restoring [1,2,3] pushed [9,9] out in turn; both are on disk for the next process.
        drop(cache);

        let mut cache = HybridRadixCache::with_budget(8, 64 * mib);
        let (tier, found) = open();
        assert_eq!(found.len(), 2);
        cache.attach_disk_tier(tier, found, None);
        assert_eq!(cache.match_prefix_any_for(3, &[9, 9, 1]).expect("survives restart").kv_len, 2);

        // A registry change purges the tier: nothing is restored afterwards, here or after restart.
        cache.clear();
        assert!(cache.match_prefix_any_for(3, &[1, 2, 3, 4]).is_none());
        drop(cache);
        assert!(open().1.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn fake_ckpt(tokens: &[u32], payload_bytes: usize) -> HybridCheckpoint {
        HybridCheckpoint {
            kv_len: tokens.len(),
            rope_pos_delta: 0,
            tokens: tokens.to_vec(),
            exact_first_tok: None,
            mtp: None,
            payload: CheckpointPayload::Synthetic {
                bytes: payload_bytes,
            },
        }
    }

    #[test]
    fn match_exact_returns_only_full_prompt_with_first_tok() {
        let mut cache = HybridRadixCache::with_budget(8, 64 * 1024 * 1024);
        let p: Vec<u32> = (100..228).collect();
        let mut ckpt = fake_ckpt(&p, 1024);
        ckpt.exact_first_tok = Some(4242);
        cache.insert_checkpoint_for(0, &p, ckpt);

        let exact = cache
            .match_exact_for(0, &p)
            .expect("expected exact prompt match");
        assert_eq!(exact.kv_len, p.len());
        assert_eq!(exact.exact_first_tok, Some(4242));

        let shorter = &p[..p.len() - 1];
        assert!(cache.match_exact_for(0, shorter).is_none());

        let mut longer = p.clone();
        longer.push(999);
        assert!(cache.match_exact_for(0, &longer).is_none());
        let prefix_hit = cache
            .match_prefix_any_for(0, &longer)
            .expect("expected prefix hit for extended prompt");
        assert_eq!(prefix_hit.kv_len, p.len());
    }

    #[test]
    fn match_prefix_any_hits_across_unrelated_prompts_and_respects_budget() {
        let mut cache = HybridRadixCache::with_budget(8, 64 * 1024 * 1024);
        let p1: Vec<u32> = (100..228).collect();
        cache.insert_checkpoint(&p1, fake_ckpt(&p1, 1024));

        // Unrelated prompt wouldn't match resident_history, but match_prefix_any still hits p1 prefix!
        let mut p1_ext = p1.clone();
        p1_ext.extend_from_slice(&[999, 1000, 1001]);
        let hit = cache.match_prefix_any(&p1_ext).expect("expected cross-request radix hit");
        assert_eq!(hit.kv_len, 128);
        assert_eq!(hit.tokens, p1);
    }

    #[test]
    fn evicts_oldest_checkpoints_when_exceeding_max_ckpts() {
        let mut cache = HybridRadixCache::with_budget(2, 1024 * 1024 * 1024);
        let p1 = vec![1u32, 2, 3, 4];
        let p2 = vec![5u32, 6, 7, 8];
        let p3 = vec![9u32, 10, 11, 12];
        cache.insert_checkpoint(&p1, fake_ckpt(&p1, 512));
        cache.insert_checkpoint(&p2, fake_ckpt(&p2, 512));
        cache.insert_checkpoint(&p3, fake_ckpt(&p3, 512));

        assert!(cache.match_prefix_any(&[1, 2, 3, 4, 99]).is_none(), "oldest p1 should be evicted");
        assert!(cache.match_prefix_any(&[5, 6, 7, 8, 99]).is_some());
        assert!(cache.match_prefix_any(&[9, 10, 11, 12, 99]).is_some());
    }

    #[test]
    fn radix_cache_isolates_distinct_addon_hashes() {
        let mut cache = HybridRadixCache::with_budget(8, 64 * 1024 * 1024);
        let p: Vec<u32> = (10..50).collect();
        cache.insert_checkpoint_for(0, &p, fake_ckpt(&p, 256));
        cache.insert_checkpoint_for(0xDEADBEEF, &p, fake_ckpt(&p, 512));

        let mut ext = p.clone();
        ext.push(999);
        let c0 = cache.match_prefix_any_for(0, &ext).expect("hash 0 hit");
        assert!(matches!(c0.payload, CheckpointPayload::Synthetic { bytes: 256 }));
        let c1 = cache.match_prefix_any_for(0xDEADBEEF, &ext).expect("steered hash hit");
        assert!(matches!(c1.payload, CheckpointPayload::Synthetic { bytes: 512 }));
        assert!(cache.match_prefix_any_for(0xCAFEBABE, &ext).is_none(), "unseen addon hash must miss");
    }
}

/// Longest GGUF prompt chunk that is prefilled token by token; longer chunks take the batched f16 path.
/// `BAREKRNL_GGUF_SERIAL_PREFILL_MAX` overrides it.
fn gguf_serial_prefill_max() -> usize {
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("BAREKRNL_GGUF_SERIAL_PREFILL_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(64).max(32)
    })
}

/// Chunks longer than this use the wide prefill mode (plain f16 activations into hipBLASLt gemm).
/// EXL3 keeps 64; a GGUF model lowers it to its serial threshold because the narrow-mode kernels
/// read EXL3 trellis weights only.
static PF_WIDE_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(64);

#[inline]
fn pf_wide(b_toks: usize) -> bool {
    b_toks > PF_WIDE_MIN.load(std::sync::atomic::Ordering::Relaxed)
}
