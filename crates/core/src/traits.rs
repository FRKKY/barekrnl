use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    BF16,
    FP8E4M3FN,
    FP8E4M3FNUZ,
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    I64,
}

impl DType {
    pub const fn byte_size(self) -> usize {
        match self {
            DType::I64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::F16 | DType::BF16 | DType::I16 | DType::U16 => 2,
            DType::FP8E4M3FN | DType::FP8E4M3FNUZ | DType::I8 | DType::U8 => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum QuantFormat {
    F32,
    F16,
    BF16,
    FP8E4M3FN,
    FP8E4M3FNUZ,
    Q8_0,
    Q6_K,
    Q4_K,
    IQ4_XS,
    MXFP4,
    NVFP4,
    EXL3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    HipGpu { arch_gfx: u32 },
    XdnaNpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceHint {
    NpuSram,
    GpuWave32,
    CpuHost,
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDTypePolicy {
    AutoQ8Above16K,
    StrictBF16,
    ForceQ8,
}

#[derive(Debug, Clone, Copy)]
pub struct TensorView {
    pub ptr: *const u8,
    pub dev_ptr: u64,
    pub rows: usize,
    pub cols: usize,
    pub stride_bytes: usize,
    pub dtype: DType,
}

unsafe impl Send for TensorView {}
unsafe impl Sync for TensorView {}

#[derive(Debug, Clone, Copy)]
pub struct TensorMut {
    pub ptr: *mut u8,
    pub dev_ptr: u64,
    pub rows: usize,
    pub cols: usize,
    pub stride_bytes: usize,
    pub dtype: DType,
}

unsafe impl Send for TensorMut {}
unsafe impl Sync for TensorMut {}

#[derive(Debug, Clone, Copy)]
pub struct ExecCtx {
    pub stream_handle: usize,
    pub strict_determinism: bool,
    pub batch_tokens: usize,
    pub seq_len_hint: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotId(pub u32);

#[derive(Debug, Clone)]
pub struct MoeRoute {
    pub top_k: usize,
    pub num_experts: usize,
    pub expert_ids_dev: u64,
    pub expert_weights_dev: u64,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
}

#[derive(Debug, Clone, Default)]
pub struct MixerCheckpoint {
    pub slot: u32,
    pub kv_token_len: usize,
    pub gdn_state_epoch: u64,
    pub mamba_state_epoch: u64,
    pub conv_ring_head: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalKind {
    CausalLinear,
    NonCausalBlock,
    SparseTree,
}

#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub kind: ProposalKind,
    pub anchor_token: u32,
    pub tokens: Vec<u32>,
    /// For SparseTree: parent_idx[i] = -1 for root anchor, or 0..i-1 for tree parent.
    pub parent_idx: Vec<i32>,
    /// Per-token draft distribution q(x) top-k / full-logit reference if stochastic verification.
    pub draft_probs: Vec<f32>,
    pub draft_logprobs: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct AcceptedPath {
    pub accepted_tokens: Vec<u32>,
    /// Indices into DraftProposal.tokens that were accepted (used for tree/KV commit).
    pub accepted_node_indices: Vec<usize>,
    pub bonus_token: u32,
    pub rejected_at: Option<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct HiddenTapSpec {
    pub layer_indices: Vec<usize>,
    pub norm_before_tap: bool,
}

#[derive(Debug, Clone, Default)]
pub struct HiddenTapBuffer {
    pub layers: HashMap<usize, Vec<f32>>,
    pub hidden_dim: usize,
    pub dev_ptrs: HashMap<usize, u64>,
}

#[derive(Debug, Clone)]
pub struct GrammarMask {
    pub allowed_bitset: Vec<u32>,
    pub vocab_size: usize,
}

impl GrammarMask {
    #[inline]
    pub fn is_allowed(&self, token_id: usize) -> bool {
        let word = token_id >> 5;
        let bit = token_id & 31;
        self.allowed_bitset
            .get(word)
            .map(|w| (w >> bit) & 1 == 1)
            .unwrap_or(true)
    }
}

#[derive(Debug, Clone, Default)]
pub struct RooflineTelemetry {
    pub dram_bw_gb_s: f32,
    pub dram_bus_eff_pct: f32,
    pub gpu_cu_busy_pct: f32,
    pub npu_tile_busy_pct: f32,
    pub gtt_used_bytes: u64,
    pub gtt_total_bytes: u64,
    pub last_graph_dispatch_us: f32,
    pub throttle_npu_heavy: bool,
}

/// Quantization-agnostic matrix contract decoupled from model architectures.
pub trait QuantMatrix: Send + Sync {
    fn name(&self) -> &str;
    fn format(&self) -> QuantFormat;
    fn shape(&self) -> (usize, usize);
    fn byte_len(&self) -> usize;
    /// M=1: Wave32 split-K non-temporal GEMV preserving 32 MB MALL cache.
    fn gemv_m1(&self, ctx: &ExecCtx, x: &[f32], out: &mut [f32]) -> Result<(), String>;
    /// M=2..16: Skinny 16x16x16 WMMA fused dequant-GEMM (reads weights once).
    fn gemm_skinny(&self, ctx: &ExecCtx, x: &[f32], m: usize, out: &mut [f32]) -> Result<(), String>;
    /// M>=32: Tiled LDS double-buffered WMMA prefill (or optional hipBLASLt).
    fn gemm_prefill(&self, ctx: &ExecCtx, x: &[f32], m: usize, out: &mut [f32]) -> Result<(), String>;
    /// Sparse MoE grouped GEMM reading only active top-k experts.
    fn moe_grouped(
        &self,
        ctx: &ExecCtx,
        x: &[f32],
        route: &MoeRoute,
        out: &mut [f32],
    ) -> Result<(), String>;
}

/// Every Attention / Hybrid Linear-Attention / SSM mixer implements O(1) rollback.
pub trait SequenceMixer: Send + Sync {
    fn name(&self) -> &str;
    fn snapshot(&self, slot: SlotId) -> MixerCheckpoint;
    fn prefill_chunk(
        &mut self,
        ctx: &ExecCtx,
        slot: SlotId,
        input: &[f32],
        seq_len: usize,
        start_pos: usize,
        out: &mut [f32],
    ) -> Result<(), String>;
    fn verify_proposal(
        &mut self,
        ctx: &ExecCtx,
        slot: SlotId,
        proposal: &DraftProposal,
        input: &[f32],
        start_pos: usize,
        out: &mut [f32],
    ) -> Result<(), String>;
    fn commit_or_rollback(
        &mut self,
        ctx: &ExecCtx,
        slot: SlotId,
        ckpt: &MixerCheckpoint,
        accepted: &AcceptedPath,
    ) -> Result<(), String>;
}

/// Plugin trait for genuinely novel neural operators registered without core rewrites.
pub trait LayerOp: Send + Sync {
    fn op_name(&self) -> &str;
    fn forward(
        &self,
        ctx: &ExecCtx,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
    ) -> Result<(), String>;
}

/// Universal drafter contract: MTP, DFlash, DFlash2, DMTP, EAGLE-3, N-gram, Small-Draft.
pub trait Drafter: Send + Sync {
    fn kind(&self) -> &str;
    fn tap_spec(&self) -> HiddenTapSpec;
    fn preferred_device(&self) -> DeviceHint;
    fn propose(
        &mut self,
        ctx: &ExecCtx,
        prefix_tokens: &[u32],
        taps: &HiddenTapBuffer,
        max_draft_len: usize,
        grammar: Option<&GrammarMask>,
    ) -> Result<DraftProposal, String>;
    fn on_verify_result(
        &mut self,
        ctx: &ExecCtx,
        accepted: &AcceptedPath,
        taps: &HiddenTapBuffer,
    ) -> Result<(), String>;
}

pub trait DeviceBackend: Send + Sync {
    fn kind(&self) -> DeviceKind;
    fn name(&self) -> &str;
    fn is_available(&self) -> bool;
    fn telemetry(&self) -> RooflineTelemetry;
    fn alloc_unified(&self, bytes: usize) -> Result<Arc<dyn UnifiedBuffer>, String>;
}

pub trait UnifiedBuffer: Send + Sync {
    fn host_ptr(&self) -> *mut u8;
    fn dev_ptr(&self) -> u64;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn dmabuf_fd(&self) -> Option<i32>;
}
