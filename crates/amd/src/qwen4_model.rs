use crate::causal_loader::{
    CausalHintRouter, CoalescedReadSpan, DirectShardHandle, ExpertReadiness,
    build_coalesced_spans, pin_loader_to_ccd1, read_coalesced_span, read_superbatch_into_stage,
    warm_shm_arena_path,
};
use crate::gpu_runner::{Exl3RepackJob, HipDevBuf, HipRuntime};
use crate::hip_ffi::{HIP_MEMCPY_DEVICE_TO_DEVICE, HipApi, HipEvent, HipStream};
use barekrnl_core::formats::exl3::{Exl3Codebook, front_fits_shape, front_group_splits};
use barekrnl_core::formats::ple::PleNgramTable;
use barekrnl_core::formats::safetensors::{SafeTensorEntry, load_safetensors_shard};
use barekrnl_core::mem::io_uring::IoUringReader;
use barekrnl_core::mem::uma::{DEFAULT_ARENA_SLAB_BYTES, LazyUmaArena, UmaSlab};
use barekrnl_core::traits::{DType, UnifiedBuffer};
use half::{bf16, f16};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::raw::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Instant;

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_num_pos_embed")]
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    #[serde(default = "default_vit_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub model_type: String,
}

#[derive(Debug, Clone)]
pub struct Qwen4PreprocessorConfig {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

impl Default for Qwen4PreprocessorConfig {
    fn default() -> Self {
        Self {
            min_pixels: 256 * 256,
            max_pixels: 2560 * 1440,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen4RootConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub text_config: Qwen4TextConfig,
    #[serde(default)]
    pub vision_config: Option<Qwen4VisionConfig>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Qwen4RopeParams {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Qwen4TextConfig {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_n_heads: usize,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f32,
    #[serde(default)]
    pub rope_parameters: Qwen4RopeParams,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub ple_conv_kernel_size: usize,
    #[serde(default)]
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    pub vocab_size: usize,
    #[serde(default)]
    pub bos_token_id: u32,
    #[serde(default)]
    pub eos_token_id: u32,
    pub max_position_embeddings: usize,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: u32,
    #[serde(skip)]
    pub vision_config: Option<Qwen4VisionConfig>,
    #[serde(skip)]
    pub preproc_config: Qwen4PreprocessorConfig,
}

fn default_in_channels() -> usize {
    3
}
fn default_patch_size() -> usize {
    16
}
fn default_temporal_patch_size() -> usize {
    2
}
fn default_spatial_merge_size() -> usize {
    2
}
fn default_num_pos_embed() -> usize {
    2304
}
fn default_vit_hidden_act() -> String {
    "gelu_pytorch_tanh".to_string()
}
fn default_mrope_section() -> Vec<usize> {
    vec![11, 11, 10]
}
fn default_image_token_id() -> u32 {
    248056
}
fn default_video_token_id() -> u32 {
    248057
}
fn default_vision_start_token_id() -> u32 {
    248053
}
fn default_vision_end_token_id() -> u32 {
    248054
}
fn default_rope_theta() -> f64 {
    10_000_000.0
}
fn default_partial_rotary() -> f32 {
    0.25
}
fn default_rms_eps() -> f32 {
    1e-6
}

pub struct GpuExl3Weight {
    pub trellis: Arc<HipDevBuf>,
    pub suh: Option<Arc<HipDevBuf>>,
    pub svh: Option<Arc<HipDevBuf>>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub k2: usize,
    pub cb_id: i32,
    pub split_k: usize,
    pub is_front: bool,
    pub is_front4x8: bool,
    /// GGML tensor type of a raw GGUF weight held in `trellis`; 0 = EXL3.
    pub ggml: u32,
}

pub struct GpuPackedExperts {
    pub trellis: Arc<HipDevBuf>,
    pub suh: Arc<HipDevBuf>,
    pub svh: Arc<HipDevBuf>,
    pub num_experts: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub k2: usize,
    pub cb_id: i32,
    pub split_k: usize,
    pub is_front: bool,
    pub trellis_stride_bytes: usize,
    pub suh_stride_bytes: usize,
    pub svh_stride_bytes: usize,
    /// GGML tensor type of raw GGUF experts held in `trellis`; 0 = EXL3.
    pub ggml: u32,
}

pub struct GpuQ8Matrix {
    pub data_i8: Arc<HipDevBuf>,
    pub scales_f16: Arc<HipDevBuf>,
    pub rows: usize,
    pub cols: usize,
}

pub struct GpuHcMixer {
    pub norm_f16: Arc<HipDevBuf>,
    pub fn_q8: GpuQ8Matrix,
    pub fn_q8_frag: Option<Arc<HipDevBuf>>,
    pub up_q8: GpuQ8Matrix,
    pub up_q8_frag: Option<Arc<HipDevBuf>>,
    pub is_packed_up: bool,
    pub has_inject: bool,
    pub is_q4: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4LoadOptions {
    pub hc_q4: bool,
    pub load_mtp: bool,
}

#[inline]
fn quantize_group_u8(src: &[f32], dst_u8: &mut [u8]) -> [u8; 2] {
    let mut max_abs = 0.0f32;
    for &v in src {
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 {
        dst_u8.fill(128);
        return f16::ZERO.to_le_bytes();
    }
    let mut sc_h = f16::from_f32(max_abs / 127.0);
    if sc_h.to_f32() * 127.0 < max_abs {
        sc_h = f16::from_bits(sc_h.to_bits() + 1);
    }
    let inv = 1.0 / sc_h.to_f32();
    for i in 0..src.len() {
        let q = (src[i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        dst_u8[i] = (q as i16 + 128) as u8;
    }
    sc_h.to_le_bytes()
}

/// Fold `f16` matrix `[rows, cols]` with `(1 + hc_norm[cols])` and quantize into `Q8_64` unsigned `q + 128`.
pub fn quantize_f16_folded_to_u8_64(
    w_f16_bytes: &[u8],
    hc_norm_f16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert!(cols.is_multiple_of(64), "Q8_64 cols {cols} must be a multiple of 64");
    let n_groups = cols / 64;
    let mut data_u8 = vec![0u8; rows * cols];
    let mut scales_f16 = vec![0u8; rows * n_groups * 2];
    let src_w = w_f16_bytes.as_chunks::<2>().0;
    let src_n = hc_norm_f16_bytes.as_chunks::<2>().0;
    let norm_w1: Vec<f32> = src_n.iter().map(|&b| 1.0 + f16::from_le_bytes(b).to_f32()).collect();
    let mut grp_f32 = [0.0f32; 64];

    for r in 0..rows {
        let row_src = &src_w[r * cols..(r + 1) * cols];
        let row_dst = &mut data_u8[r * cols..(r + 1) * cols];
        let row_sc = &mut scales_f16[r * n_groups * 2..(r + 1) * n_groups * 2];
        for g in 0..n_groups {
            let c0 = g * 64;
            for i in 0..64 {
                grp_f32[i] = f16::from_f32(f16::from_le_bytes(row_src[c0 + i]).to_f32() * norm_w1[c0 + i]).to_f32();
            }
            let sc_b = quantize_group_u8(&grp_f32, &mut row_dst[c0..c0 + 64]);
            row_sc[g * 2..g * 2 + 2].copy_from_slice(&sc_b);
        }
    }
    (data_u8, scales_f16)
}

/// Coalesced `Q8_32` unsigned `q + 128` packing for `hc_up` (`[S][L/32][D/32][2_k16][32_d][16B]`, scales `[S][L/32][D]`).
pub fn quantize_f16_to_u8_32_up_packed(
    f16_bytes: &[u8],
    s_cnt: usize,
    d_dim: usize,
    l_dim: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert!(d_dim.is_multiple_of(32) && l_dim.is_multiple_of(32));
    let g_cnt = l_dim / 32;
    let d_blocks = d_dim / 32;
    let mut data_u8 = vec![0u8; s_cnt * d_dim * l_dim];
    let mut scales_f16 = vec![0u8; s_cnt * g_cnt * d_dim * 2];
    let src_f16 = f16_bytes.as_chunks::<2>().0;
    let mut grp_f32 = [0.0f32; 32];
    let mut tmp_q = [0u8; 32];

    for s in 0..s_cnt {
        for db in 0..d_blocks {
            for lane in 0..32 {
                let d = db * 32 + lane;
                let row = s * d_dim + d;
                for g in 0..g_cnt {
                    let grp = &src_f16[row * l_dim + g * 32..row * l_dim + (g + 1) * 32];
                    for i in 0..32 {
                        grp_f32[i] = f16::from_le_bytes(grp[i]).to_f32();
                    }
                    let sc_b = quantize_group_u8(&grp_f32, &mut tmp_q);
                    let sc_off = ((s * g_cnt + g) * d_dim + d) * 2;
                    scales_f16[sc_off..sc_off + 2].copy_from_slice(&sc_b);
                    for k16 in 0..2 {
                        let dst_off = (((((s * g_cnt + g) * d_blocks + db) * 2) + k16) * 32 + lane) * 16;
                        data_u8[dst_off..dst_off + 16].copy_from_slice(&tmp_q[k16 * 16..k16 * 16 + 16]);
                    }
                }
            }
        }
    }
    (data_u8, scales_f16)
}

pub struct GpuPleWeights {
    pub target_layer: usize,
    pub conv1d_f16: Arc<HipDevBuf>,
    pub key_proj_f16: Arc<HipDevBuf>,
    pub value_proj_f16: Arc<HipDevBuf>,
    pub norm_conv_f16: Arc<HipDevBuf>,
    pub norm_key_f16: Arc<HipDevBuf>,
    pub norm_query_f16: Arc<HipDevBuf>,
}

pub enum Qwen4AttnWeights {
    Gdn {
        a_log_bf16: Arc<HipDevBuf>,
        dt_bias_bf16: Arc<HipDevBuf>,
        conv1d_bf16: Arc<HipDevBuf>,
        norm_bf16: Arc<HipDevBuf>,
        in_proj_ab_f16: Arc<HipDevBuf>,
        in_proj_qkv: GpuExl3Weight,
        in_proj_z: GpuExl3Weight,
        out_proj: GpuExl3Weight,
    },
    Qsa {
        q_proj: GpuExl3Weight,
        k_proj: GpuExl3Weight,
        v_proj: GpuExl3Weight,
        o_proj: GpuExl3Weight,
        q_norm_bf16: Arc<HipDevBuf>,
        k_norm_bf16: Arc<HipDevBuf>,
        indexer_qk_proj: GpuExl3Weight,
        indexer_q_norm_bf16: Arc<HipDevBuf>,
        indexer_k_norm_bf16: Arc<HipDevBuf>,
    },
}

pub struct Qwen4MoeWeights {
    pub router_f16: Arc<HipDevBuf>,
    pub router_q8: GpuQ8Matrix,
    pub shared_gate_proj: GpuExl3Weight,
    pub shared_up_proj: GpuExl3Weight,
    pub shared_down_proj: GpuExl3Weight,
    pub experts_gate: GpuPackedExperts,
    pub experts_up: GpuPackedExperts,
    pub experts_down: GpuPackedExperts,
}

pub struct Qwen4Layer {
    pub attn_hc: GpuHcMixer,
    pub attn: Qwen4AttnWeights,
    pub moe_hc: GpuHcMixer,
    pub moe: Qwen4MoeWeights,
}

pub struct Qwen4MtpWeights {
    pub pre_fc_norm_embedding_bf16: Arc<HipDevBuf>,
    pub pre_fc_norm_hidden_f16: Arc<HipDevBuf>,
    pub fc_embedding: GpuExl3Weight,
    pub fc_hidden: GpuExl3Weight,
    pub layer: Qwen4Layer,
    pub final_hc: GpuHcMixer,
}

pub struct Qwen4GpuModel {
    pub cfg: Qwen4TextConfig,
    pub arena: Arc<LazyUmaArena>,
    pub embed_tokens_bf16: Arc<HipDevBuf>,
    pub final_hc: GpuHcMixer,
    pub lm_head: GpuExl3Weight,
    ple_table: RwLock<Option<Arc<PleNgramTable>>>,
    pub ple_weights: Option<GpuPleWeights>,
    pub layers: Vec<Qwen4Layer>,
    pub mtp: Option<Qwen4MtpWeights>,
    pub static_base: u64,
    pub static_bytes: usize,
    pub total_gpu_bytes: usize,
    pub load_ready_ms: f64,
    pub hint_routers: Arc<CausalHintRouter>,
    pub expert_readiness: Arc<ExpertReadiness>,
    stage2_full_ms: Arc<Mutex<Option<f64>>>,
    stage2_worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for Qwen4GpuModel {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.stage2_worker.lock()
            && let Some(h) = guard.take()
        {
            let _ = h.join();
        }
    }
}

impl Qwen4GpuModel {
    /// Weights are raw GGUF blocks (serial decode kernels only; batched EXL3 paths must not run).
    pub fn is_gguf(&self) -> bool {
        self.lm_head.ggml != 0
    }

    pub fn ple_table(&self) -> Option<Arc<PleNgramTable>> {
        self.ple_table.read().ok().and_then(|g| g.clone())
    }

    pub fn set_ple_table(&self, next: Option<Arc<PleNgramTable>>) {
        if let Ok(mut g) = self.ple_table.write() {
            *g = next;
        }
    }

    #[inline]
    pub fn is_all_experts_ready(&self) -> bool {
        self.expert_readiness.all_done.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn wait_experts_ready(&self, layer: usize, expert_ids: &[i32]) -> Result<(), String> {
        self.expert_readiness.wait_experts_ready(layer, expert_ids)
    }

    pub fn record_expert_hits(&self, layer: usize, expert_ids: &[i32]) {
        self.expert_readiness.record_hits(layer, expert_ids);
    }

    pub fn prioritize_experts_ahead(&self, from_layer: usize, x_f32: &[f32]) {
        if self.is_all_experts_ready() {
            return;
        }
        let x_proj = self.hint_routers.project_x(x_f32);
        let look_end = (from_layer + 5).min(self.layers.len());
        let top_k = self.cfg.num_experts_per_tok.max(10) + 4;
        for l in (from_layer + 1)..look_end {
            let top = self.hint_routers.top_k_for_layer(l, &x_proj, top_k);
            self.expert_readiness.push_priority(l, &top);
        }
    }

    pub fn wait_all_experts_ready(&self) -> Result<f64, String> {
        self.expert_readiness.wait_all()?;
        if let Ok(mut guard) = self.stage2_worker.lock()
            && let Some(h) = guard.take()
        {
            let _ = h.join();
        }
        let ms = self
            .stage2_full_ms
            .lock()
            .ok()
            .and_then(|g| *g)
            .unwrap_or(self.load_ready_ms);
        Ok(ms)
    }

    /// Background/idle Hot-Expert Slab Compaction: copies top-`top_pct`% frequently hit experts of `layer`
    /// into a contiguous `2 MiB`-aligned slab inside `self.arena` for dense TLB & row-buffer locality.
    pub fn compact_hot_experts_slice(
        &self,
        rt: &HipRuntime,
        layer: usize,
        top_pct: usize,
    ) -> Result<Vec<(usize, Arc<HipDevBuf>)>, String> {
        let moe = &self.layers[layer].moe;
        let k_hot = (moe.experts_gate.num_experts * top_pct.clamp(1, 100)) / 100;
        let hot_ids = self.expert_readiness.top_hot_experts(layer, k_hot.max(1));
        let per_exp_bytes = moe.experts_gate.trellis_stride_bytes
            + moe.experts_up.trellis_stride_bytes
            + moe.experts_down.trellis_stride_bytes;
        let slab = Arc::new(HipDevBuf::alloc_from_arena(
            rt.api.clone(),
            self.arena.clone(),
            hot_ids.len() * per_exp_bytes,
            2 * 1024 * 1024,
        )?);
        let mut out = Vec::with_capacity(hot_ids.len());
        let mut off = 0usize;
        for eid in hot_ids {
            for pack in [&moe.experts_gate, &moe.experts_up, &moe.experts_down] {
                let len = pack.trellis_stride_bytes;
                let src = pack.trellis.ptr + (eid * len) as u64;
                let dst = slab.ptr + off as u64;
                rt.api.check(
                    unsafe {
                        (rt.api.hip_memcpy_async)(
                            dst as *mut c_void,
                            src as *const c_void,
                            len,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            rt.aux_stream,
                        )
                    },
                    "compact_hot_experts D2D",
                )?;
                off += len;
            }
            out.push((eid, slab.clone()));
        }
        rt.sync_aux_stream()?;
        Ok(out)
    }
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Clone, Copy)]
enum Exl3RepackMode {
    ColMajor,
    Front8,
    Front4x8(usize),
}

#[inline]
fn convert_u16_pairs(src: &[u8], dst: &mut [u8], f: fn([u8; 2]) -> [u8; 2]) {
    for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
        *d = f(*s);
    }
}

#[inline]
fn convert_f32_quads_to_u16(src: &[u8], dst: &mut [u8], f: fn(f32) -> [u8; 2]) {
    for (s, d) in src.as_chunks::<4>().0.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
        *d = f(f32::from_le_bytes(*s));
    }
}

pub fn convert_bf16_to_f16_bytes(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    convert_u16_pairs(src, dst, |c| f16::from_f32(bf16::from_le_bytes(c).to_f32()).to_le_bytes());
}

pub fn convert_f32_to_f16_bytes(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len() * 2);
    convert_f32_quads_to_u16(src, dst, |v| f16::from_f32(v).to_le_bytes());
}

pub fn convert_f16_to_bf16_bytes(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    convert_u16_pairs(src, dst, |c| bf16::from_f32(f16::from_le_bytes(c).to_f32()).to_le_bytes());
}

pub fn convert_f32_to_bf16_bytes(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len() * 2);
    convert_f32_quads_to_u16(src, dst, |v| bf16::from_f32(v).to_le_bytes());
}

#[derive(Clone, Copy)]
enum FloatConvKind {
    Bf16ToF16,
    F32ToF16,
    F16ToBf16,
    F32ToBf16,
}

impl FloatConvKind {
    fn src_elem_bytes(self) -> usize {
        match self {
            Self::Bf16ToF16 | Self::F16ToBf16 => 2,
            Self::F32ToF16 | Self::F32ToBf16 => 4,
        }
    }

    fn apply(self, src: &[u8], dst: &mut [u8]) {
        match self {
            Self::Bf16ToF16 => convert_bf16_to_f16_bytes(src, dst),
            Self::F32ToF16 => convert_f32_to_f16_bytes(src, dst),
            Self::F16ToBf16 => convert_f16_to_bf16_bytes(src, dst),
            Self::F32ToBf16 => convert_f32_to_bf16_bytes(src, dst),
        }
    }
}

enum UploadOp {
    Raw {
        buf: Arc<HipDevBuf>,
        dst_offset: usize,
        len: usize,
        arena_off: Option<usize>,
    },
    ConvertFloat16 {
        kind: FloatConvKind,
        buf: Arc<HipDevBuf>,
        dst_offset: usize,
        num_elems: usize,
        arena_off: Option<usize>,
    },
    Exl3Repack {
        buf: Arc<HipDevBuf>,
        dst_offset: usize,
        in_dim: usize,
        out_dim: usize,
        k2: usize,
        mode: Exl3RepackMode,
        arena_off: Option<usize>,
    },
    QuantizeQ8Folded {
        hc_norm_dev: u64,
        data_i8: Arc<HipDevBuf>,
        data_offset: usize,
        scales_f16: Arc<HipDevBuf>,
        scales_offset: usize,
        rows: usize,
        cols: usize,
        frag_i8: Option<Arc<HipDevBuf>>,
        frag_row_offset: usize,
        frag_total_rows: usize,
    },
    QuantizeQ8Up {
        data_i8: Arc<HipDevBuf>,
        scales_f16: Arc<HipDevBuf>,
        rows: usize,
        cols: usize,
    },
    QuantizeQ8UpPacked {
        data_i8: Arc<HipDevBuf>,
        scales_f16: Arc<HipDevBuf>,
        up_frag_i8: Option<Arc<HipDevBuf>>,
        s: usize,
        d: usize,
        l: usize,
    },
    QuantizeQ4Folded {
        hc_norm_dev: u64,
        data_u4: Arc<HipDevBuf>,
        data_offset: usize,
        scales_f16: Arc<HipDevBuf>,
        scales_offset: usize,
        rows: usize,
        cols: usize,
    },
    QuantizeQ4UpPacked {
        data_u4: Arc<HipDevBuf>,
        scales_f16: Arc<HipDevBuf>,
        s: usize,
        d: usize,
        l: usize,
    },
}

struct PlannedRead {
    shard_idx: usize,
    file_offset: u64,
    byte_len: usize,
    stage_tag: StageTag,
    op: UploadOp,
}

#[derive(Clone, Copy)]
enum StageTag {
    Stage1,
    Stage2Expert(usize, usize), // (layer, expert_id)
}

fn push_raw_alloc(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<Arc<HipDevBuf>, String> {
    let e = entries.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let buf = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), e.byte_len, 256)?);
    *total_bytes += buf.bytes;
    let sh = shard_idx_map[&e.shard_path];
    const MAX_RAW_CHUNK: usize = 256 * 1024 * 1024;
    let mut off = 0usize;
    while off < e.byte_len {
        let take = (e.byte_len - off).min(MAX_RAW_CHUNK);
        reads.push(PlannedRead {
            shard_idx: sh,
            file_offset: e.file_offset + off as u64,
            byte_len: take,
            stage_tag: StageTag::Stage1,
            op: UploadOp::Raw {
                buf: buf.clone(),
                dst_offset: off,
                len: take,
                arena_off: None,
            },
        });
        off += take;
    }
    Ok(buf)
}

fn push_converted_16bit_alloc(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    kind: FloatConvKind,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<Arc<HipDevBuf>, String> {
    let e = entries.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let src_eb = kind.src_elem_bytes();
    if !e.byte_len.is_multiple_of(src_eb) {
        return Err(format!("tensor {name} byte_len {} not divisible by {src_eb}", e.byte_len));
    }
    let total_elems = e.byte_len / src_eb;
    let dst_bytes = total_elems * 2;
    let buf = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), dst_bytes, 256)?);
    *total_bytes += buf.bytes;
    let sh = shard_idx_map[&e.shard_path];
    const MAX_RAW_CHUNK: usize = 256 * 1024 * 1024;
    let max_chunk_elems = MAX_RAW_CHUNK / src_eb;
    let mut done_elems = 0usize;
    while done_elems < total_elems {
        let take_elems = (total_elems - done_elems).min(max_chunk_elems);
        reads.push(PlannedRead {
            shard_idx: sh,
            file_offset: e.file_offset + (done_elems * src_eb) as u64,
            byte_len: take_elems * src_eb,
            stage_tag: StageTag::Stage1,
            op: UploadOp::ConvertFloat16 {
                kind,
                buf: buf.clone(),
                dst_offset: done_elems * 2,
                num_elems: take_elems,
                arena_off: None,
            },
        });
        done_elems += take_elems;
    }
    Ok(buf)
}

fn push_target_16bit_alloc(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    target: DType,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<Arc<HipDevBuf>, String> {
    let e = entries.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if e.dtype == target {
        return push_raw_alloc(api, arena, shard_idx_map, entries, name, reads, total_bytes);
    }
    let kind = match (e.dtype, target) {
        (DType::BF16, DType::F16) => FloatConvKind::Bf16ToF16,
        (DType::F32, DType::F16) => FloatConvKind::F32ToF16,
        (DType::F16, DType::BF16) => FloatConvKind::F16ToBf16,
        (DType::F32, DType::BF16) => FloatConvKind::F32ToBf16,
        (other, _) => return Err(format!("unsupported dtype {other:?} for {target:?} tensor {name}")),
    };
    push_converted_16bit_alloc(api, arena, shard_idx_map, entries, name, kind, reads, total_bytes)
}

/// Allocate and load a tensor guaranteed to land in GPU memory as `F16` (`half::f16`),
/// converting `BF16` or `F32` safetensors weights on ingest.
fn push_f16_alloc(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<Arc<HipDevBuf>, String> {
    push_target_16bit_alloc(api, arena, shard_idx_map, entries, name, DType::F16, reads, total_bytes)
}

/// Allocate and load a tensor guaranteed to land in GPU memory as `BF16` (`half::bf16`),
/// converting `F16` or `F32` safetensors weights on ingest.
fn push_bf16_alloc(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<Arc<HipDevBuf>, String> {
    push_target_16bit_alloc(api, arena, shard_idx_map, entries, name, DType::BF16, reads, total_bytes)
}

/// GGML type of a sidecar-indexed raw GGUF tensor, derived from its exact byte layout
/// (Q8_0 = 34 B / 32 weights, Q6_K = 210 B / 256 weights, BF16 = 2 B / weight).
fn ggml_of(e: &SafeTensorEntry) -> Result<u32, String> {
    let n: usize = e.shape.iter().product();
    if e.byte_len * 32 == n * 34 {
        Ok(8)
    } else if e.byte_len * 256 == n * 210 {
        Ok(14)
    } else if e.byte_len == n * 2 {
        Ok(30)
    } else {
        Err(format!("unsupported GGUF layout for {}: {} bytes, shape {:?}", e.name, e.byte_len, e.shape))
    }
}

fn alloc_exl3_with_mode(
    rt: &HipRuntime,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    prefix: &str,
    ring_split_k: Option<usize>,
    force_col_major: bool,
    reads: &mut Vec<PlannedRead>,
    markers: &HashMap<String, (Vec<u8>, Option<Vec<u8>>)>,
    total_bytes: &mut usize,
    max_repacked_bytes: &mut usize,
) -> Result<GpuExl3Weight, String> {
    if let Some(g) = entries.get(prefix) {
        let ggml = ggml_of(g)?;
        if g.shape.len() != 2 {
            return Err(format!("bad GGUF linear shape {prefix}: {:?}", g.shape));
        }
        let (out_dim, in_dim) = (g.shape[0], g.shape[1]);
        let trellis = push_raw_alloc(&rt.api, arena, shard_idx_map, entries, prefix, reads, total_bytes)?;
        return Ok(GpuExl3Weight {
            trellis,
            suh: None,
            svh: None,
            in_dim,
            out_dim,
            k2: 0,
            cb_id: 0,
            split_k: 1,
            is_front: false,
            is_front4x8: false,
            ggml,
        });
    }
    let tr_name = format!("{prefix}.trellis");
    let tr_e = entries.get(&tr_name).ok_or_else(|| format!("missing {tr_name}"))?;
    let sh_dims = &tr_e.shape;
    if sh_dims.len() != 3 || !sh_dims[2].is_multiple_of(8) {
        return Err(format!("bad EXL3 trellis shape {tr_name}: {sh_dims:?}"));
    }
    let in_dim = sh_dims[0] * 16;
    let out_dim = sh_dims[1] * 16;
    let k2 = sh_dims[2] / 8;

    let cb = if let Some((m1, mcg)) = markers.get(prefix) {
        Exl3Codebook::from_markers(Some(m1.as_slice()), mcg.as_deref())?
    } else {
        Exl3Codebook::Mul1
    };

    let use_front4x8 = !force_col_major
        && ring_split_k.is_some_and(|sk| {
            cb == Exl3Codebook::Mul1
                && matches!(k2, 4 | 6 | 8 | 10 | 12 | 14 | 16)
                && front_fits_shape(sh_dims[0], sh_dims[1], sk)
        });
    let is_front = !force_col_major && !use_front4x8 && out_dim.is_multiple_of(128);
    let split_k = if force_col_major {
        1
    } else if let Some(sk) = ring_split_k {
        if use_front4x8 { sk } else { rt.choose_exl3_split_k(in_dim, out_dim) }
    } else {
        rt.choose_exl3_split_k(in_dim, out_dim)
    };
    let mode = if use_front4x8 {
        Exl3RepackMode::Front4x8(split_k)
    } else if is_front {
        Exl3RepackMode::Front8
    } else {
        Exl3RepackMode::ColMajor
    };

    let trellis = Arc::new(HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), tr_e.byte_len, 256)?);
    *total_bytes += trellis.bytes;
    *max_repacked_bytes = (*max_repacked_bytes).max(tr_e.byte_len);
    reads.push(PlannedRead {
        shard_idx: shard_idx_map[&tr_e.shard_path],
        file_offset: tr_e.file_offset,
        byte_len: tr_e.byte_len,
        stage_tag: StageTag::Stage1,
        op: UploadOp::Exl3Repack {
            buf: trellis.clone(),
            dst_offset: 0,
            in_dim,
            out_dim,
            k2,
            mode,
            arena_off: None,
        },
    });

    let suh = if entries.contains_key(&format!("{prefix}.suh")) {
        Some(push_raw_alloc(&rt.api, arena, shard_idx_map, entries, &format!("{prefix}.suh"), reads, total_bytes)?)
    } else {
        None
    };
    let svh = if entries.contains_key(&format!("{prefix}.svh")) {
        Some(push_raw_alloc(&rt.api, arena, shard_idx_map, entries, &format!("{prefix}.svh"), reads, total_bytes)?)
    } else {
        None
    };

    Ok(GpuExl3Weight {
        trellis,
        suh,
        svh,
        in_dim,
        out_dim,
        k2,
        cb_id: cb as i32,
        split_k,
        is_front,
        is_front4x8: use_front4x8,
        ggml: 0,
    })
}

fn alloc_exl3_dense_group(
    rt: &HipRuntime,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    prefixes: &[&str],
    reads: &mut Vec<PlannedRead>,
    markers: &HashMap<String, (Vec<u8>, Option<Vec<u8>>)>,
    total_bytes: &mut usize,
    max_repacked_bytes: &mut usize,
) -> Result<Vec<GpuExl3Weight>, String> {
    if prefixes.iter().all(|p| entries.contains_key(*p)) {
        return prefixes
            .iter()
            .map(|p| {
                alloc_exl3_with_mode(rt, arena, shard_idx_map, entries, p, None, true, reads, markers, total_bytes, max_repacked_bytes)
            })
            .collect();
    }
    let mut io = Vec::with_capacity(prefixes.len());
    for &p in prefixes {
        let tr = entries.get(&format!("{p}.trellis")).ok_or_else(|| format!("missing {p}.trellis"))?;
        io.push((tr.shape[0] * 16, tr.shape[1] * 16));
    }
    let splits = front_group_splits(&io);
    let mut out = Vec::with_capacity(prefixes.len());
    for (p, sk) in prefixes.iter().zip(splits) {
        out.push(alloc_exl3_with_mode(
            rt, arena, shard_idx_map, entries, p, Some(sk), false, reads, markers, total_bytes, max_repacked_bytes,
        )?);
    }
    Ok(out)
}

fn alloc_hc_up_q8(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    s_cnt: usize,
    d_dim: usize,
    hc_q4: bool,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<(GpuQ8Matrix, Option<Arc<HipDevBuf>>, bool), String> {
    let e = entries.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let rows = *e.shape.first().ok_or("missing dim0")?;
    let cols = *e.shape.get(1).ok_or("missing dim1")?;
    let packed = s_cnt <= 8 && cols <= 512 && rows == s_cnt * d_dim && d_dim.is_multiple_of(32) && cols.is_multiple_of(32);
    let use_q4 = hc_q4 && packed;
    let data_bytes = if use_q4 { (rows * cols) / 2 } else { rows * cols };
    let data_i8 = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), data_bytes, 256)?);
    let scale_grp = if packed { 32 } else { 64 };
    let scales_f16 = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), rows * (cols / scale_grp) * 2, 256)?);
    *total_bytes += data_i8.bytes + scales_f16.bytes;
    let use_frag_hc = std::env::var_os("BAREKRNL_NO_HC_FRAG_SPLIT").is_none()
        || std::env::var_os("BAREKRNL_NO_HC_W2").is_none();
    let up_q8_frag = if !use_q4 && packed && use_frag_hc {
        let frag = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), rows * cols, 256)?);
        *total_bytes += frag.bytes;
        Some(frag)
    } else {
        None
    };
    let op = if use_q4 {
        UploadOp::QuantizeQ4UpPacked {
            data_u4: data_i8.clone(),
            scales_f16: scales_f16.clone(),
            s: s_cnt,
            d: d_dim,
            l: cols,
        }
    } else if packed {
        UploadOp::QuantizeQ8UpPacked {
            data_i8: data_i8.clone(),
            scales_f16: scales_f16.clone(),
            up_frag_i8: up_q8_frag.clone(),
            s: s_cnt,
            d: d_dim,
            l: cols,
        }
    } else {
        UploadOp::QuantizeQ8Up {
            data_i8: data_i8.clone(),
            scales_f16: scales_f16.clone(),
            rows,
            cols,
        }
    };
    reads.push(PlannedRead {
        shard_idx: shard_idx_map[&e.shard_path],
        file_offset: e.file_offset,
        byte_len: e.byte_len,
        stage_tag: StageTag::Stage1,
        op,
    });
    Ok((GpuQ8Matrix { data_i8, scales_f16, rows, cols }, up_q8_frag, packed))
}

#[allow(clippy::too_many_arguments)]
fn alloc_hc_mixer(
    api: &Arc<HipApi>,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    hc_norms: &HashMap<String, Vec<u8>>,
    prefix: &str,
    s_cnt: usize,
    d_dim: usize,
    with_inject: bool,
    hc_q4: bool,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<GpuHcMixer, String> {
    let norm_name = format!("{prefix}.hc_norm.weight");
    let down_name = format!("{prefix}.input_mix_weight_down.weight");
    let inj_name = format!("{prefix}.block_inject_weight.weight");

    // Pre-populate norm_f16 from Pass 1 directly into arena so QuantizeQ8Folded has it immediately!
    let e_norm = entries.get(&norm_name).ok_or_else(|| format!("missing tensor {norm_name}"))?;
    let norm_f16 = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), e_norm.byte_len, 256)?);
    *total_bytes += norm_f16.bytes;
    let norm_bytes = hc_norms.get(&norm_name).ok_or_else(|| format!("missing cached norm {norm_name}"))?;
    norm_f16.upload(norm_bytes)?;

    let e_dn = entries.get(&down_name).ok_or_else(|| format!("missing tensor {down_name}"))?;
    let l_dim = *e_dn.shape.first().ok_or("missing dim0")?;
    let w_dim = *e_dn.shape.get(1).ok_or("missing dim1")?;
    let fn_rows = l_dim + if with_inject {
        let e_in = entries.get(&inj_name).ok_or_else(|| format!("missing tensor {inj_name}"))?;
        *e_in.shape.first().ok_or("missing inj dim0")?
    } else {
        0
    };
    let use_q4 = hc_q4 && w_dim.is_multiple_of(64);
    let fn_bytes = if use_q4 { (fn_rows * w_dim) / 2 } else { fn_rows * w_dim };
    let data_i8 = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), fn_bytes, 256)?);
    let scales_f16 = Arc::new(HipDevBuf::alloc_from_arena(api.clone(), arena.clone(), fn_rows * (w_dim / 64) * 2, 256)?);
    *total_bytes += data_i8.bytes + scales_f16.bytes;
    let use_frag_hc = std::env::var_os("BAREKRNL_NO_HC_FRAG_SPLIT").is_none()
        || std::env::var_os("BAREKRNL_NO_HC_W2").is_none();
    let fn_q8_frag = if !use_q4 && w_dim.is_multiple_of(64) && d_dim.is_multiple_of(64) && use_frag_hc {
        let frag = Arc::new(HipDevBuf::alloc_from_arena(
            api.clone(),
            arena.clone(),
            fn_rows.div_ceil(16) * 16 * w_dim,
            256,
        )?);
        *total_bytes += frag.bytes;
        Some(frag)
    } else {
        None
    };

    reads.push(PlannedRead {
        shard_idx: shard_idx_map[&e_dn.shard_path],
        file_offset: e_dn.file_offset,
        byte_len: e_dn.byte_len,
        stage_tag: StageTag::Stage1,
        op: if use_q4 {
            UploadOp::QuantizeQ4Folded {
                hc_norm_dev: norm_f16.ptr,
                data_u4: data_i8.clone(),
                data_offset: 0,
                scales_f16: scales_f16.clone(),
                scales_offset: 0,
                rows: l_dim,
                cols: w_dim,
            }
        } else {
            UploadOp::QuantizeQ8Folded {
                hc_norm_dev: norm_f16.ptr,
                data_i8: data_i8.clone(),
                data_offset: 0,
                scales_f16: scales_f16.clone(),
                scales_offset: 0,
                rows: l_dim,
                cols: w_dim,
                frag_i8: fn_q8_frag.clone(),
                frag_row_offset: 0,
                frag_total_rows: fn_rows,
            }
        },
    });
    if with_inject {
        let e_in = entries.get(&inj_name).ok_or_else(|| format!("missing tensor {inj_name}"))?;
        let inj_rows = fn_rows - l_dim;
        reads.push(PlannedRead {
            shard_idx: shard_idx_map[&e_in.shard_path],
            file_offset: e_in.file_offset,
            byte_len: e_in.byte_len,
            stage_tag: StageTag::Stage1,
            op: if use_q4 {
                UploadOp::QuantizeQ4Folded {
                    hc_norm_dev: norm_f16.ptr,
                    data_u4: data_i8.clone(),
                    data_offset: (l_dim * w_dim) / 2,
                    scales_f16: scales_f16.clone(),
                    scales_offset: l_dim * (w_dim / 64) * 2,
                    rows: inj_rows,
                    cols: w_dim,
                }
            } else {
                UploadOp::QuantizeQ8Folded {
                    hc_norm_dev: norm_f16.ptr,
                    data_i8: data_i8.clone(),
                    data_offset: l_dim * w_dim,
                    scales_f16: scales_f16.clone(),
                    scales_offset: l_dim * (w_dim / 64) * 2,
                    rows: inj_rows,
                    cols: w_dim,
                    frag_i8: fn_q8_frag.clone(),
                    frag_row_offset: l_dim,
                    frag_total_rows: fn_rows,
                }
            },
        });
    }

    let (up_q8, up_q8_frag, is_packed_up) = alloc_hc_up_q8(
        api,
        arena,
        shard_idx_map,
        entries,
        &format!("{prefix}.input_mix_weight_up.weight"),
        s_cnt,
        d_dim,
        use_q4,
        reads,
        total_bytes,
    )?;

    Ok(GpuHcMixer {
        norm_f16,
        fn_q8: GpuQ8Matrix { data_i8, scales_f16, rows: fn_rows, cols: w_dim },
        fn_q8_frag,
        up_q8,
        up_q8_frag,
        is_packed_up,
        has_inject: with_inject,
        is_q4: use_q4 && is_packed_up,
    })
}

#[allow(clippy::too_many_arguments)]
fn alloc_packed_experts_deferred_prefix(
    rt: &HipRuntime,
    arena: &Arc<LazyUmaArena>,
    shard_idx_map: &HashMap<std::path::PathBuf, usize>,
    entries: &HashMap<String, SafeTensorEntry>,
    expert_prefix: &str,
    stage_layer: usize,
    proj: &str,
    num_experts: usize,
    markers: &HashMap<String, (Vec<u8>, Option<Vec<u8>>)>,
    reads: &mut Vec<PlannedRead>,
    total_bytes: &mut usize,
) -> Result<GpuPackedExperts, String> {
    if let Some(g) = entries.get(&format!("{expert_prefix}.{proj}")) {
        let ggml = ggml_of(g)?;
        if g.shape.len() != 3 || g.shape[0] != num_experts {
            return Err(format!("bad GGUF experts shape {expert_prefix}.{proj}: {:?}", g.shape));
        }
        let (out_dim, in_dim) = (g.shape[1], g.shape[2]);
        let stride = g.byte_len / num_experts;
        let (buf, aoff, _) = HipDevBuf::reserve_deferred_from_arena(rt.api.clone(), arena.clone(), g.byte_len, 256)?;
        let buf = Arc::new(buf);
        *total_bytes += buf.bytes;
        for e in 0..num_experts {
            reads.push(PlannedRead {
                shard_idx: shard_idx_map[&g.shard_path],
                file_offset: g.file_offset + (e * stride) as u64,
                byte_len: stride,
                stage_tag: StageTag::Stage2Expert(stage_layer, e),
                op: UploadOp::Raw {
                    buf: buf.clone(),
                    dst_offset: e * stride,
                    len: stride,
                    arena_off: Some(aoff + e * stride),
                },
            });
        }
        // suh/svh are unused by the GGUF kernels; alias the weight buffer so EXL3-shaped call sites stay valid.
        return Ok(GpuPackedExperts {
            trellis: buf.clone(),
            suh: buf.clone(),
            svh: buf,
            num_experts,
            in_dim,
            out_dim,
            k2: 0,
            cb_id: 0,
            split_k: 1,
            is_front: false,
            trellis_stride_bytes: stride,
            suh_stride_bytes: 0,
            svh_stride_bytes: 0,
            ggml,
        });
    }
    let p0 = format!("{expert_prefix}.0.{proj}");
    let tr0 = entries.get(&format!("{p0}.trellis")).ok_or_else(|| format!("missing {p0}.trellis"))?;
    let suh0 = entries.get(&format!("{p0}.suh")).ok_or_else(|| format!("missing {p0}.suh"))?;
    let svh0 = entries.get(&format!("{p0}.svh")).ok_or_else(|| format!("missing {p0}.svh"))?;
    let sh_dims = &tr0.shape;
    let in_dim = sh_dims[0] * 16;
    let out_dim = sh_dims[1] * 16;
    let k2 = sh_dims[2] / 8;

    let cb = if let Some((m1, mcg)) = markers.get(&p0) {
        Exl3Codebook::from_markers(Some(m1.as_slice()), mcg.as_deref())?
    } else {
        Exl3Codebook::Mul1
    };

    let tr_stride = tr0.byte_len.div_ceil(256) * 256;
    let suh_stride = suh0.byte_len.div_ceil(256) * 256;
    let svh_stride = svh0.byte_len.div_ceil(256) * 256;

    let (tr_buf, tr_aoff, _) = HipDevBuf::reserve_deferred_from_arena(
        rt.api.clone(),
        arena.clone(),
        tr_stride * num_experts,
        256,
    )?;
    let (suh_buf, suh_aoff, _) = HipDevBuf::reserve_deferred_from_arena(
        rt.api.clone(),
        arena.clone(),
        suh_stride * num_experts,
        256,
    )?;
    let (svh_buf, svh_aoff, _) = HipDevBuf::reserve_deferred_from_arena(
        rt.api.clone(),
        arena.clone(),
        svh_stride * num_experts,
        256,
    )?;
    let tr_buf = Arc::new(tr_buf);
    let suh_buf = Arc::new(suh_buf);
    let svh_buf = Arc::new(svh_buf);
    *total_bytes += tr_buf.bytes + suh_buf.bytes + svh_buf.bytes;

    for e in 0..num_experts {
        let p = format!("{expert_prefix}.{e}.{proj}");
        let tre = &entries[&format!("{p}.trellis")];
        let sue = &entries[&format!("{p}.suh")];
        let sve = &entries[&format!("{p}.svh")];
        reads.push(PlannedRead {
            shard_idx: shard_idx_map[&tre.shard_path],
            file_offset: tre.file_offset,
            byte_len: tre.byte_len,
            stage_tag: StageTag::Stage2Expert(stage_layer, e),
            op: UploadOp::Exl3Repack {
                buf: tr_buf.clone(),
                dst_offset: e * tr_stride,
                in_dim,
                out_dim,
                k2,
                mode: Exl3RepackMode::ColMajor,
                arena_off: Some(tr_aoff + e * tr_stride),
            },
        });
        reads.push(PlannedRead {
            shard_idx: shard_idx_map[&sue.shard_path],
            file_offset: sue.file_offset,
            byte_len: sue.byte_len,
            stage_tag: StageTag::Stage2Expert(stage_layer, e),
            op: UploadOp::Raw {
                buf: suh_buf.clone(),
                dst_offset: e * suh_stride,
                len: sue.byte_len,
                arena_off: Some(suh_aoff + e * suh_stride),
            },
        });
        reads.push(PlannedRead {
            shard_idx: shard_idx_map[&sve.shard_path],
            file_offset: sve.file_offset,
            byte_len: sve.byte_len,
            stage_tag: StageTag::Stage2Expert(stage_layer, e),
            op: UploadOp::Raw {
                buf: svh_buf.clone(),
                dst_offset: e * svh_stride,
                len: sve.byte_len,
                arena_off: Some(svh_aoff + e * svh_stride),
            },
        });
    }

    Ok(GpuPackedExperts {
        trellis: tr_buf,
        suh: suh_buf,
        svh: svh_buf,
        num_experts,
        in_dim,
        out_dim,
        k2,
        cb_id: cb as i32,
        split_k: 1,
        is_front: false,
        trellis_stride_bytes: tr_stride,
        suh_stride_bytes: suh_stride,
        svh_stride_bytes: svh_stride,
        ggml: 0,
    })
}

fn dispatch_items_to_gpu(
    rt: &HipRuntime,
    arena: &LazyUmaArena,
    stage: &UmaSlab,
    items: &[(usize, usize)],
    reads: &[PlannedRead],
    repack_jobs_buf: &HipDevBuf,
    repack_prefix_buf: &HipDevBuf,
    stream: HipStream,
) -> Result<(), String> {
    let mut batch_jobs: Vec<Exl3RepackJob> = Vec::new();
    let mut prefix_tiles: Vec<u64> = Vec::with_capacity(items.len() + 1);
    prefix_tiles.push(0);
    let mut gpu_raw_copies: Vec<(u64, u64, usize)> = Vec::new();
    let mut cur_tiles = 0u64;

    for &(r_idx, off_in_span) in items {
        let r = &reads[r_idx];
        match &r.op {
            UploadOp::Raw { buf, dst_offset, len, arena_off, .. } => {
                if let Some(aoff) = arena_off {
                    arena.ensure_offset_registered(*aoff, *len)?;
                }
                if *len <= 65_536 && let Some(dst_hp) = buf.host_ptr {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            stage.host_ptr().add(off_in_span),
                            dst_hp.add(*dst_offset),
                            *len,
                        );
                    }
                } else {
                    gpu_raw_copies.push((
                        buf.ptr + *dst_offset as u64,
                        stage.dev_ptr() + off_in_span as u64,
                        *len,
                    ));
                }
            }
            UploadOp::ConvertFloat16 { kind, buf, dst_offset, num_elems, arena_off } => {
                let dst_bytes = num_elems * 2;
                if let Some(aoff) = arena_off {
                    arena.ensure_offset_registered(*aoff, dst_bytes)?;
                }
                let src = unsafe {
                    std::slice::from_raw_parts(
                        stage.host_ptr().add(off_in_span),
                        num_elems * kind.src_elem_bytes(),
                    )
                };
                if let Some(dst_hp) = buf.host_ptr {
                    let dst = unsafe { std::slice::from_raw_parts_mut(dst_hp.add(*dst_offset), dst_bytes) };
                    kind.apply(src, dst);
                } else if *dst_offset == 0 && buf.bytes == dst_bytes {
                    let mut tmp = vec![0u8; dst_bytes];
                    kind.apply(src, &mut tmp);
                    buf.upload(&tmp)?;
                } else {
                    return Err(format!(
                        "ConvertFloat16 requires host-mapped buffer or whole-buffer upload (dst_offset={dst_offset}, len={dst_bytes}, buf={})",
                        buf.bytes
                    ));
                }
            }
            UploadOp::Exl3Repack { buf, dst_offset, in_dim, out_dim, k2, mode, arena_off } => {
                let a_tiles = (*in_dim / 16) as u32;
                let b_tiles = (*out_dim / 16) as u32;
                let expected = (a_tiles as usize) * (b_tiles as usize) * 16 * (*k2);
                if let Some(aoff) = arena_off {
                    arena.ensure_offset_registered(*aoff, expected)?;
                }
                let (m_id, sk) = match mode {
                    Exl3RepackMode::ColMajor => (0u32, 1u32),
                    Exl3RepackMode::Front8 => (1u32, 1u32),
                    Exl3RepackMode::Front4x8(s) => (2u32, *s as u32),
                };
                batch_jobs.push(Exl3RepackJob {
                    src: stage.dev_ptr() + off_in_span as u64,
                    dst: buf.ptr + *dst_offset as u64,
                    a_tiles,
                    b_tiles,
                    k2: *k2 as u32,
                    mode: m_id,
                    split_k: sk,
                    pad: 0,
                });
                cur_tiles += (a_tiles as u64) * (b_tiles as u64);
                prefix_tiles.push(cur_tiles);
            }
            UploadOp::QuantizeQ8Folded {
                hc_norm_dev,
                data_i8,
                data_offset,
                scales_f16,
                scales_offset,
                rows,
                cols,
                frag_i8,
                frag_row_offset,
                frag_total_rows,
            } => {
                rt.launch_hc_quantize_q8_64(
                    stage.dev_ptr() + off_in_span as u64,
                    *hc_norm_dev,
                    data_i8.ptr + *data_offset as u64,
                    scales_f16.ptr + *scales_offset as u64,
                    *rows as i32,
                    *cols as i32,
                    stream,
                )?;
                if let Some(frag) = frag_i8 {
                    rt.launch_hc_pack_fn_q8_frag(
                        data_i8.ptr + *data_offset as u64,
                        frag.ptr,
                        *frag_row_offset as i32,
                        *rows as i32,
                        *frag_total_rows as i32,
                        *cols as i32,
                        stream,
                    )?;
                }
            }
            UploadOp::QuantizeQ8Up { data_i8, scales_f16, rows, cols } => {
                rt.launch_hc_quantize_q8_64(
                    stage.dev_ptr() + off_in_span as u64,
                    0,
                    data_i8.ptr,
                    scales_f16.ptr,
                    *rows as i32,
                    *cols as i32,
                    stream,
                )?;
            }
            UploadOp::QuantizeQ8UpPacked { data_i8, scales_f16, up_frag_i8, s, d, l } => {
                rt.launch_hc_quantize_q8_32_up_packed(
                    stage.dev_ptr() + off_in_span as u64,
                    data_i8.ptr,
                    scales_f16.ptr,
                    *s as i32,
                    *d as i32,
                    *l as i32,
                    stream,
                )?;
                if let Some(frag) = up_frag_i8 {
                    rt.launch_hc_pack_up_q8_frag(
                        data_i8.ptr,
                        frag.ptr,
                        *s as i32,
                        *d as i32,
                        *l as i32,
                        stream,
                    )?;
                }
            }
            UploadOp::QuantizeQ4Folded {
                hc_norm_dev,
                data_u4,
                data_offset,
                scales_f16,
                scales_offset,
                rows,
                cols,
            } => {
                rt.launch_hc_quantize_q4_64(
                    stage.dev_ptr() + off_in_span as u64,
                    *hc_norm_dev,
                    data_u4.ptr + *data_offset as u64,
                    scales_f16.ptr + *scales_offset as u64,
                    *rows as i32,
                    *cols as i32,
                    stream,
                )?;
            }
            UploadOp::QuantizeQ4UpPacked { data_u4, scales_f16, s, d, l } => {
                rt.launch_hc_quantize_q4_32_up_packed(
                    stage.dev_ptr() + off_in_span as u64,
                    data_u4.ptr,
                    scales_f16.ptr,
                    *s as i32,
                    *d as i32,
                    *l as i32,
                    stream,
                )?;
            }
        }
    }

    for (dst, src, len) in gpu_raw_copies {
        rt.api.check(
            unsafe {
                (rt.api.hip_memcpy_async)(
                    dst as *mut c_void,
                    src as *const c_void,
                    len,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "hipMemcpyAsync D2D raw",
        )?;
    }

    if !batch_jobs.is_empty() {
        let jobs_bytes = unsafe {
            std::slice::from_raw_parts(
                batch_jobs.as_ptr() as *const u8,
                std::mem::size_of_val(batch_jobs.as_slice()),
            )
        };
        let pref_bytes = unsafe {
            std::slice::from_raw_parts(
                prefix_tiles.as_ptr() as *const u8,
                std::mem::size_of_val(prefix_tiles.as_slice()),
            )
        };
        repack_jobs_buf.upload(jobs_bytes)?;
        repack_prefix_buf.upload(pref_bytes)?;
        rt.launch_exl3_repack_batch(
            repack_jobs_buf.ptr,
            repack_prefix_buf.ptr,
            batch_jobs.len() as u32,
            cur_tiles.min(u32::MAX as u64) as u32,
            stream,
        )?;
    }
    Ok(())
}

impl Qwen4GpuModel {
    pub fn load(dir: &Path, rt: Arc<HipRuntime>) -> Result<Self, String> {
        Self::load_with_options(dir, rt, Qwen4LoadOptions::default())
    }

    pub fn load_with_options(dir: &Path, rt: Arc<HipRuntime>, opts: Qwen4LoadOptions) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        let root_cfg: Qwen4RootConfig =
            serde_json::from_str(&cfg_raw).map_err(|e| format!("parse config.json: {e}"))?;
        let mut cfg = root_cfg.text_config;
        if let Some(id) = root_cfg.image_token_id {
            cfg.image_token_id = id;
        }
        if let Some(id) = root_cfg.video_token_id {
            cfg.video_token_id = id;
        }
        if let Some(id) = root_cfg.vision_start_token_id {
            cfg.vision_start_token_id = id;
        }
        if let Some(id) = root_cfg.vision_end_token_id {
            cfg.vision_end_token_id = id;
        }
        cfg.vision_config = root_cfg.vision_config;
        cfg.preproc_config = load_preproc_config(dir, cfg.vision_config.as_ref());

        let idx_raw = std::fs::read_to_string(dir.join("model.safetensors.index.json"))
            .map_err(|e| format!("read model.safetensors.index.json: {e}"))?;
        let idx: IndexJson =
            serde_json::from_str(&idx_raw).map_err(|e| format!("parse index: {e}"))?;
        let mut shard_names: Vec<String> = idx.weight_map.values().cloned().collect();
        shard_names.sort();
        shard_names.dedup();
        let mut shard_paths: Vec<std::path::PathBuf> = shard_names.iter().map(|s| dir.join(s)).collect();

        // Pass 1: Parallel JSON header parse across all shards + batched buffered read of dense markers/norms & experts.0 only (NO 25K expert seeks!).
        type ShardPass1 = (
            Vec<SafeTensorEntry>,
            HashMap<String, (Vec<u8>, Option<Vec<u8>>)>,
            HashMap<String, Vec<u8>>,
            usize,
        );
        let shard_results: Vec<ShardPass1> = shard_paths
            .par_iter()
            .map(|sp| -> Result<ShardPass1, String> {
                let mut f = File::open(sp).map_err(|e| format!("open {}: {e}", sp.display()))?;
                let mut kept = Vec::new();
                let mut small_reads: Vec<SafeTensorEntry> = Vec::new();
                let mut est = 0usize;
                for e in load_safetensors_shard(sp, false)? {
                    if !(e.name.starts_with("model.language_model.")
                        || e.name.starts_with("lm_head.")
                        || (opts.load_mtp && e.name.starts_with("mtp.")))
                    {
                        continue;
                    }
                    let is_marker = e.name.ends_with(".mul1") || e.name.ends_with(".mcg");
                    let is_norm = e.name.ends_with(".hc_norm.weight");
                    if is_norm || (is_marker && (!e.name.contains(".experts.") || e.name.contains(".experts.0."))) {
                        small_reads.push(e.clone());
                    } else if !is_marker {
                        est += e.byte_len.div_ceil(256) * 256 + 1024;
                    }
                    kept.push(e);
                }
                small_reads.sort_by_key(|e| e.file_offset);
                let mut local_markers: HashMap<String, (Vec<u8>, Option<Vec<u8>>)> = HashMap::new();
                let mut local_norms: HashMap<String, Vec<u8>> = HashMap::new();
                for e in small_reads {
                    f.seek(SeekFrom::Start(e.file_offset))
                        .map_err(|err| format!("seek {}: {err}", sp.display()))?;
                    let mut buf = vec![0u8; e.byte_len];
                    f.read_exact(&mut buf)
                        .map_err(|err| format!("read {}: {err}", sp.display()))?;
                    if let Some(pfx) = e.name.strip_suffix(".mul1") {
                        local_markers.entry(pfx.to_string()).or_default().0 = buf;
                    } else if let Some(pfx) = e.name.strip_suffix(".mcg") {
                        local_markers.entry(pfx.to_string()).or_default().1 = Some(buf);
                    } else if e.name.ends_with(".hc_norm.weight") {
                        est += e.byte_len + 1024;
                        local_norms.insert(e.name, buf);
                    }
                }
                Ok((kept, local_markers, local_norms, est))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut entries: HashMap<String, SafeTensorEntry> = HashMap::with_capacity(200_000);
        let mut markers: HashMap<String, (Vec<u8>, Option<Vec<u8>>)> = HashMap::new();
        let mut hc_norms: HashMap<String, Vec<u8>> = HashMap::new();
        let mut estimated_total_bytes = 256usize * 1024 * 1024;
        for (kept, lm, ln, est) in shard_results {
            estimated_total_bytes += est;
            for e in kept {
                entries.insert(e.name.clone(), e);
            }
            for (k, v) in lm {
                markers.insert(k, v);
            }
            for (k, v) in ln {
                hc_norms.insert(k, v);
            }
        }
        // GGUF sidecar (`barekrnl gguf-sidecar`): large linears stay raw in model.gguf / gguf_perm.bin.
        let mut gguf_max_big = 0usize;
        if let Ok(raw) = std::fs::read_to_string(dir.join("gguf_big.json")) {
            let big: HashMap<String, barekrnl_core::formats::gguf_sidecar::BigEntry> =
                serde_json::from_str(&raw).map_err(|e| format!("parse gguf_big.json: {e}"))?;
            for (name, b) in big {
                let shard_path = dir.join(&b.file);
                if !shard_paths.contains(&shard_path) {
                    shard_paths.push(shard_path.clone());
                }
                estimated_total_bytes += b.byte_len;
                gguf_max_big = gguf_max_big.max(b.byte_len);
                entries.insert(
                    name.clone(),
                    SafeTensorEntry { name, shard_path, dtype: DType::U8, shape: b.shape, file_offset: b.offset, byte_len: b.byte_len },
                );
            }
        }
        let t_pass1_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t_p2 = Instant::now();
        // Account for slab alignment transitions (~32 slabs * 4 MiB max padding) and fragment-order HC buffers.
        let frag_pad = if std::env::var_os("BAREKRNL_NO_HC_FRAG_SPLIT").is_none()
            || std::env::var_os("BAREKRNL_NO_HC_W2").is_none()
        {
            1408 * 1024 * 1024
        } else {
            1024 * 1024 * 1024
        };
        // A tensor never spans slabs, so each slab can strand up to one largest raw GGUF tensor.
        let frag_pad = frag_pad + (estimated_total_bytes / DEFAULT_ARENA_SLAB_BYTES + 1) * gguf_max_big;
        let arena_reserve = (estimated_total_bytes + frag_pad).div_ceil(2 * 1024 * 1024) * (2 * 1024 * 1024);
        let warm_paths = warm_shm_arena_path(dir, arena_reserve);
        let shm_path_ref = warm_paths.as_ref().map(|(a, _)| a.as_path());
        let arena = rt.create_lazy_uma_arena(arena_reserve, DEFAULT_ARENA_SLAB_BYTES, shm_path_ref)?;
        let warm_already_ready = warm_paths.as_ref().is_some_and(|(_, r)| arena.warm_hit() && r.exists());

        let (direct_shards, shard_idx_map) = DirectShardHandle::open_all(&shard_paths)?;
        let mut reads: Vec<PlannedRead> = Vec::with_capacity(160_000);
        let mut total_bytes = 0usize;
        let mut max_repacked_bytes = 0usize;

        // Pass 2: Allocate ALL Stage 1 dense weights first inside Slabs 0..2, then reserve Stage 2 experts deferred!
        let embed_tokens_bf16 = push_bf16_alloc(
            &rt.api,
            &arena,
            &shard_idx_map,
            &entries,
            "model.language_model.embed_tokens.weight",
            &mut reads,
            &mut total_bytes,
        )?;

        let ple_target_layer = cfg.ple_layer_ids.first().map(|id| id.saturating_sub(1));
        let ple_weights = if let Some(tl) = ple_target_layer {
            let p = format!("model.language_model.layers.{tl}.ple");
            if entries.contains_key(&format!("{p}.key_proj.weight")) {
                Some(GpuPleWeights {
                    target_layer: tl,
                    conv1d_f16: push_f16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{p}.conv1d.weight"), &mut reads, &mut total_bytes)?,
                    key_proj_f16: push_f16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{p}.key_proj.weight"), &mut reads, &mut total_bytes)?,
                    value_proj_f16: push_f16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{p}.value_proj.weight"), &mut reads, &mut total_bytes)?,
                    norm_conv_f16: push_f16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{p}.norm_conv.weight"), &mut reads, &mut total_bytes)?,
                    norm_key_f16: push_f16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{p}.norm_key.weight"), &mut reads, &mut total_bytes)?,
                    norm_query_f16: push_f16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{p}.norm_query.weight"), &mut reads, &mut total_bytes)?,
                })
            } else {
                None
            }
        } else {
            None
        };

        // Pass 2a: All dense layer weights + routers + shared experts (Stage 1)
        let static_start = arena.allocated_bytes();
        let mut dense_layers_tmp = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("model.language_model.layers.{l}");
            let layer_hc_q4 = opts.hc_q4 && l > 0 && l + 1 < cfg.num_hidden_layers;
            let attn_hc = alloc_hc_mixer(
                &rt.api,
                &arena,
                &shard_idx_map,
                &entries,
                &hc_norms,
                &format!("{pfx}.attn_hyper_connection"),
                cfg.hc_count,
                cfg.hidden_size,
                true,
                layer_hc_q4,
                &mut reads,
                &mut total_bytes,
            )?;
            let is_qsa = cfg.layer_types.get(l).is_some_and(|t| t == "full_attention");
            let attn = if is_qsa {
                let qp_name = format!("{pfx}.self_attn.q_proj");
                let kp_name = format!("{pfx}.self_attn.k_proj");
                let vp_name = format!("{pfx}.self_attn.v_proj");
                let ip_name = format!("{pfx}.self_attn.indexer.index_qk_proj");
                let op_name = format!("{pfx}.self_attn.o_proj");
                let mut qkvi = alloc_exl3_dense_group(
                    &rt,
                    &arena,
                    &shard_idx_map,
                    &entries,
                    &[&qp_name, &kp_name, &vp_name, &ip_name],
                    &mut reads,
                    &markers,
                    &mut total_bytes,
                    &mut max_repacked_bytes,
                )?
                .into_iter();
                let o_proj = alloc_exl3_dense_group(
                    &rt, &arena, &shard_idx_map, &entries, &[&op_name], &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
                )?
                .into_iter()
                .next()
                .unwrap();
                Qwen4AttnWeights::Qsa {
                    q_proj: qkvi.next().unwrap(),
                    k_proj: qkvi.next().unwrap(),
                    v_proj: qkvi.next().unwrap(),
                    o_proj,
                    q_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.q_norm.weight"), &mut reads, &mut total_bytes)?,
                    k_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.k_norm.weight"), &mut reads, &mut total_bytes)?,
                    indexer_qk_proj: qkvi.next().unwrap(),
                    indexer_q_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.indexer.q_layernorm.weight"), &mut reads, &mut total_bytes)?,
                    indexer_k_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.indexer.k_layernorm.weight"), &mut reads, &mut total_bytes)?,
                }
            } else {
                let pa = entries.get(&format!("{pfx}.linear_attn.in_proj_a.weight")).ok_or("missing in_proj_a")?;
                let pb = entries.get(&format!("{pfx}.linear_attn.in_proj_b.weight")).ok_or("missing in_proj_b")?;
                let ab_buf = Arc::new(HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), pa.byte_len + pb.byte_len, 256)?);
                total_bytes += ab_buf.bytes;
                reads.push(PlannedRead {
                    shard_idx: shard_idx_map[&pa.shard_path],
                    file_offset: pa.file_offset,
                    byte_len: pa.byte_len,
                    stage_tag: StageTag::Stage1,
                    op: UploadOp::Raw { buf: ab_buf.clone(), dst_offset: 0, len: pa.byte_len, arena_off: None },
                });
                reads.push(PlannedRead {
                    shard_idx: shard_idx_map[&pb.shard_path],
                    file_offset: pb.file_offset,
                    byte_len: pb.byte_len,
                    stage_tag: StageTag::Stage1,
                    op: UploadOp::Raw { buf: ab_buf.clone(), dst_offset: pa.byte_len, len: pb.byte_len, arena_off: None },
                });
                let qkv_name = format!("{pfx}.linear_attn.in_proj_qkv");
                let z_name = format!("{pfx}.linear_attn.in_proj_z");
                let out_name = format!("{pfx}.linear_attn.out_proj");
                let (in_proj_qkv, in_proj_z) = if std::env::var_os("BAREKRNL_ENABLE_DUAL_GDN").is_some() {
                    let qkv = alloc_exl3_dense_group(
                        &rt,
                        &arena,
                        &shard_idx_map,
                        &entries,
                        &[&qkv_name],
                        &mut reads,
                        &markers,
                        &mut total_bytes,
                        &mut max_repacked_bytes,
                    )?
                    .into_iter()
                    .next()
                    .unwrap();
                    let z = alloc_exl3_dense_group(
                        &rt,
                        &arena,
                        &shard_idx_map,
                        &entries,
                        &[&z_name],
                        &mut reads,
                        &markers,
                        &mut total_bytes,
                        &mut max_repacked_bytes,
                    )?
                    .into_iter()
                    .next()
                    .unwrap();
                    (qkv, z)
                } else {
                    let mut qkvz = alloc_exl3_dense_group(
                        &rt,
                        &arena,
                        &shard_idx_map,
                        &entries,
                        &[&qkv_name, &z_name],
                        &mut reads,
                        &markers,
                        &mut total_bytes,
                        &mut max_repacked_bytes,
                    )?
                    .into_iter();
                    (qkvz.next().unwrap(), qkvz.next().unwrap())
                };
                let out_proj = alloc_exl3_dense_group(
                    &rt, &arena, &shard_idx_map, &entries, &[&out_name], &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
                )?
                .into_iter()
                .next()
                .unwrap();
                Qwen4AttnWeights::Gdn {
                    a_log_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.linear_attn.A_log"), &mut reads, &mut total_bytes)?,
                    dt_bias_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.linear_attn.dt_bias"), &mut reads, &mut total_bytes)?,
                    conv1d_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.linear_attn.conv1d.weight"), &mut reads, &mut total_bytes)?,
                    norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.linear_attn.norm.weight"), &mut reads, &mut total_bytes)?,
                    in_proj_ab_f16: ab_buf,
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                }
            };
            let moe_hc = alloc_hc_mixer(
                &rt.api,
                &arena,
                &shard_idx_map,
                &entries,
                &hc_norms,
                &format!("{pfx}.mlp_hyper_connection"),
                cfg.hc_count,
                cfg.hidden_size,
                true,
                layer_hc_q4,
                &mut reads,
                &mut total_bytes,
            )?;
            let gate_name = format!("{pfx}.mlp.gate.weight");
            let sh_gate_name = format!("{pfx}.mlp.shared_expert_gate.weight");
            let pg = entries.get(&gate_name).ok_or("missing mlp.gate.weight")?;
            let psg = entries.get(&sh_gate_name).ok_or("missing mlp.shared_expert_gate.weight")?;
            let r_rows_pad = (cfg.num_experts + 1).next_multiple_of(16);
            let rf16_bytes = (pg.byte_len + psg.byte_len).max(r_rows_pad * cfg.hidden_size * 2);
            let router_f16 = Arc::new(HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), rf16_bytes, 256)?);
            let r_used = pg.byte_len + psg.byte_len;
            if let Some(hp) = router_f16.host_ptr {
                unsafe { std::ptr::write_bytes(hp.add(r_used), 0, router_f16.bytes - r_used); }
            } else {
                router_f16.zero()?;
            }
            total_bytes += router_f16.bytes;
            let r_rows = cfg.num_experts + 1;
            let r_cols = cfg.hidden_size;
            let rq8_i8 = Arc::new(HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), r_rows * r_cols, 256)?);
            let rq8_sc = Arc::new(HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), r_rows * (r_cols / 64) * 2, 256)?);
            total_bytes += rq8_i8.bytes + rq8_sc.bytes;
            let router_q8 = GpuQ8Matrix {
                data_i8: rq8_i8,
                scales_f16: rq8_sc,
                rows: r_rows,
                cols: r_cols,
            };
            reads.push(PlannedRead {
                shard_idx: shard_idx_map[&pg.shard_path],
                file_offset: pg.file_offset,
                byte_len: pg.byte_len,
                stage_tag: StageTag::Stage1,
                op: UploadOp::Raw { buf: router_f16.clone(), dst_offset: 0, len: pg.byte_len, arena_off: None },
            });
            reads.push(PlannedRead {
                shard_idx: shard_idx_map[&psg.shard_path],
                file_offset: psg.file_offset,
                byte_len: psg.byte_len,
                stage_tag: StageTag::Stage1,
                op: UploadOp::Raw { buf: router_f16.clone(), dst_offset: pg.byte_len, len: psg.byte_len, arena_off: None },
            });
            let sh_gate = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, &format!("{pfx}.mlp.shared_expert.gate_proj"), None, true, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let sh_up = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, &format!("{pfx}.mlp.shared_expert.up_proj"), None, true, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let sh_down = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, &format!("{pfx}.mlp.shared_expert.down_proj"), None, true, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            dense_layers_tmp.push((attn_hc, attn, moe_hc, router_f16, router_q8, sh_gate, sh_up, sh_down));
        }

        // Monotonic static_base order: layers[0..47] -> final_hc -> lm_head.
        let final_hc = alloc_hc_mixer(
            &rt.api,
            &arena,
            &shard_idx_map,
            &entries,
            &hc_norms,
            "model.language_model.hyper_connection_mixer",
            cfg.hc_count,
            cfg.hidden_size,
            false,
            false,
            &mut reads,
            &mut total_bytes,
        )?;
        let lm_head = alloc_exl3_dense_group(
            &rt, &arena, &shard_idx_map, &entries, &["lm_head"], &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
        )?
        .into_iter()
        .next()
        .unwrap();

        let static_end = arena.allocated_bytes();
        let static_bytes = static_end.saturating_sub(static_start);
        if static_bytes > 0 {
            arena.ensure_offset_registered(static_start, static_bytes)?;
        }
        let static_base = (arena.base_host_ptr() as u64) + (static_start as u64);

        // Pass 2b: Reserve ALL Stage 2 routed experts deferred so Stage 1 only registers Slabs 0..2!
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for (l, (attn_hc, attn, moe_hc, router_f16, router_q8, shared_gate_proj, shared_up_proj, shared_down_proj)) in
            dense_layers_tmp.into_iter().enumerate()
        {
            let exp_pfx = format!("model.language_model.layers.{l}.mlp.experts");
            let experts_gate = alloc_packed_experts_deferred_prefix(
                &rt, &arena, &shard_idx_map, &entries, &exp_pfx, l, "gate_proj", cfg.num_experts, &markers, &mut reads, &mut total_bytes,
            )?;
            let experts_up = alloc_packed_experts_deferred_prefix(
                &rt, &arena, &shard_idx_map, &entries, &exp_pfx, l, "up_proj", cfg.num_experts, &markers, &mut reads, &mut total_bytes,
            )?;
            let experts_down = alloc_packed_experts_deferred_prefix(
                &rt, &arena, &shard_idx_map, &entries, &exp_pfx, l, "down_proj", cfg.num_experts, &markers, &mut reads, &mut total_bytes,
            )?;
            layers.push(Qwen4Layer {
                attn_hc,
                attn,
                moe_hc,
                moe: Qwen4MoeWeights {
                    router_f16,
                    router_q8,
                    shared_gate_proj,
                    shared_up_proj,
                    shared_down_proj,
                    experts_gate,
                    experts_up,
                    experts_down,
                },
            });
        }

        let mtp = if opts.load_mtp && entries.contains_key("mtp.hyper_connection_mixer.hc_norm.weight") {
            let pfx = "mtp.layers.0";
            let pre_fc_norm_embedding_bf16 = push_bf16_alloc(
                &rt.api,
                &arena,
                &shard_idx_map,
                &entries,
                "mtp.pre_fc_norm_embedding.weight",
                &mut reads,
                &mut total_bytes,
            )?;
            let pre_fc_norm_hidden_f16 = push_f16_alloc(
                &rt.api,
                &arena,
                &shard_idx_map,
                &entries,
                "mtp.pre_fc_norm_hidden.weight",
                &mut reads,
                &mut total_bytes,
            )?;
            let fc_embedding = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, "mtp.fc_embedding", None, false, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let fc_hidden = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, "mtp.fc_hidden", None, false, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let final_hc = alloc_hc_mixer(
                &rt.api, &arena, &shard_idx_map, &entries, &hc_norms, "mtp.hyper_connection_mixer", cfg.hc_count, cfg.hidden_size, false, false, &mut reads, &mut total_bytes,
            )?;
            let attn_hc = alloc_hc_mixer(
                &rt.api, &arena, &shard_idx_map, &entries, &hc_norms, &format!("{pfx}.attn_hyper_connection"), cfg.hc_count, cfg.hidden_size, true, opts.hc_q4, &mut reads, &mut total_bytes,
            )?;
            let qp_name = format!("{pfx}.self_attn.q_proj");
            let kp_name = format!("{pfx}.self_attn.k_proj");
            let vp_name = format!("{pfx}.self_attn.v_proj");
            let ip_name = format!("{pfx}.self_attn.indexer.index_qk_proj");
            let op_name = format!("{pfx}.self_attn.o_proj");
            let mut qkvi = alloc_exl3_dense_group(
                &rt, &arena, &shard_idx_map, &entries, &[&qp_name, &kp_name, &vp_name, &ip_name], &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?.into_iter();
            let o_proj = alloc_exl3_dense_group(
                &rt, &arena, &shard_idx_map, &entries, &[&op_name], &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?.into_iter().next().unwrap();
            let attn = Qwen4AttnWeights::Qsa {
                q_proj: qkvi.next().unwrap(),
                k_proj: qkvi.next().unwrap(),
                v_proj: qkvi.next().unwrap(),
                indexer_qk_proj: qkvi.next().unwrap(),
                o_proj,
                q_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.q_norm.weight"), &mut reads, &mut total_bytes)?,
                k_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.k_norm.weight"), &mut reads, &mut total_bytes)?,
                indexer_q_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.indexer.q_layernorm.weight"), &mut reads, &mut total_bytes)?,
                indexer_k_norm_bf16: push_bf16_alloc(&rt.api, &arena, &shard_idx_map, &entries, &format!("{pfx}.self_attn.indexer.k_layernorm.weight"), &mut reads, &mut total_bytes)?,
            };
            let moe_hc = alloc_hc_mixer(
                &rt.api, &arena, &shard_idx_map, &entries, &hc_norms, &format!("{pfx}.mlp_hyper_connection"), cfg.hc_count, cfg.hidden_size, true, opts.hc_q4, &mut reads, &mut total_bytes,
            )?;
            let pg = &entries[&format!("{pfx}.mlp.gate.weight")];
            let psg = &entries[&format!("{pfx}.mlp.shared_expert_gate.weight")];
            let r_rows_pad = (cfg.num_experts + 1).next_multiple_of(16);
            let rf16_bytes = (pg.byte_len + psg.byte_len).max(r_rows_pad * cfg.hidden_size * 2);
            let router_f16 = Arc::new(HipDevBuf::alloc_from_arena(rt.api.clone(), arena.clone(), rf16_bytes, 256)?);
            let r_used = pg.byte_len + psg.byte_len;
            if let Some(hp) = router_f16.host_ptr {
                unsafe { std::ptr::write_bytes(hp.add(r_used), 0, router_f16.bytes - r_used); }
            } else {
                router_f16.zero()?;
            }
            let router_q8 = GpuQ8Matrix {
                data_i8: Arc::new(HipDevBuf::alloc(rt.api.clone(), (cfg.num_experts + 1) * cfg.hidden_size)?),
                scales_f16: Arc::new(HipDevBuf::alloc(rt.api.clone(), (cfg.num_experts + 1) * (cfg.hidden_size / 64) * 2)?),
                rows: cfg.num_experts + 1,
                cols: cfg.hidden_size,
            };
            total_bytes += router_f16.bytes;
            reads.push(PlannedRead {
                shard_idx: shard_idx_map[&pg.shard_path],
                file_offset: pg.file_offset,
                byte_len: pg.byte_len,
                stage_tag: StageTag::Stage1,
                op: UploadOp::Raw { buf: router_f16.clone(), dst_offset: 0, len: pg.byte_len, arena_off: None },
            });
            reads.push(PlannedRead {
                shard_idx: shard_idx_map[&psg.shard_path],
                file_offset: psg.file_offset,
                byte_len: psg.byte_len,
                stage_tag: StageTag::Stage1,
                op: UploadOp::Raw { buf: router_f16.clone(), dst_offset: pg.byte_len, len: psg.byte_len, arena_off: None },
            });
            let sh_gate = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, &format!("{pfx}.mlp.shared_expert.gate_proj"), None, true, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let sh_up = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, &format!("{pfx}.mlp.shared_expert.up_proj"), None, true, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let sh_down = alloc_exl3_with_mode(
                &rt, &arena, &shard_idx_map, &entries, &format!("{pfx}.mlp.shared_expert.down_proj"), None, true, &mut reads, &markers, &mut total_bytes, &mut max_repacked_bytes,
            )?;
            let mtp_exp_pfx = format!("{pfx}.mlp.experts");
            let stage_l = cfg.num_hidden_layers;
            let experts_gate = alloc_packed_experts_deferred_prefix(
                &rt, &arena, &shard_idx_map, &entries, &mtp_exp_pfx, stage_l, "gate_proj", cfg.num_experts, &markers, &mut reads, &mut total_bytes,
            )?;
            let experts_up = alloc_packed_experts_deferred_prefix(
                &rt, &arena, &shard_idx_map, &entries, &mtp_exp_pfx, stage_l, "up_proj", cfg.num_experts, &markers, &mut reads, &mut total_bytes,
            )?;
            let experts_down = alloc_packed_experts_deferred_prefix(
                &rt, &arena, &shard_idx_map, &entries, &mtp_exp_pfx, stage_l, "down_proj", cfg.num_experts, &markers, &mut reads, &mut total_bytes,
            )?;
            Some(Qwen4MtpWeights {
                pre_fc_norm_embedding_bf16,
                pre_fc_norm_hidden_f16,
                fc_embedding,
                fc_hidden,
                final_hc,
                layer: Qwen4Layer {
                    attn_hc,
                    attn,
                    moe_hc,
                    moe: Qwen4MoeWeights {
                        router_f16,
                        router_q8,
                        shared_gate_proj: sh_gate,
                        shared_up_proj: sh_up,
                        shared_down_proj: sh_down,
                        experts_gate,
                        experts_up,
                        experts_down,
                    },
                },
            })
        } else {
            None
        };

        let stage2_layers = cfg.num_hidden_layers + usize::from(mtp.is_some());
        let expert_readiness = ExpertReadiness::new(stage2_layers, cfg.num_experts);
        let stage2_full_ms = Arc::new(Mutex::new(None));

        if warm_already_ready {
            // Instant warm restart: register Stage 1 slabs synchronously, then register remaining slabs in background!
            let s1_slabs = arena.registered_slabs().max(3).min(arena.slab_count());
            for s_idx in 0..s1_slabs {
                arena.ensure_slab_registered(s_idx)?;
            }
            let hint_routers = build_hint_routers_on_gpu(&rt, &layers, cfg.num_experts, cfg.hidden_size)?;
            let arena_warm = arena.clone();
            let readiness_warm = expert_readiness.clone();
            let full_ms_warm = stage2_full_ms.clone();
            let warm_handle = std::thread::spawn(move || {
                let res = (s1_slabs..arena_warm.slab_count()).into_par_iter().try_for_each(|s| {
                    arena_warm.ensure_slab_registered(s).map(|_| ())
                });
                let full_ms = t0.elapsed().as_secs_f64() * 1e3;
                if let Ok(mut g) = full_ms_warm.lock() {
                    *g = Some(full_ms);
                }
                readiness_warm.mark_all_done(res.err());
            });
            let ready_ms = t0.elapsed().as_secs_f64() * 1e3;
            let ngram_path = dir.join("ngram_embedding.safetensors");
            let ple_table = RwLock::new(if ngram_path.exists() {
                Some(Arc::new(PleNgramTable::open(&ngram_path)?))
            } else if dir.join("engram.gguf").exists() {
                let body = barekrnl_core::formats::gguf::GgufFile::open(&dir.join("model.gguf"))?;
                Some(Arc::new(PleNgramTable::open_gguf(&dir.join("engram.gguf"), &body)?))
            } else {
                None
            });
            return Ok(Self {
                cfg,
                arena,
                embed_tokens_bf16,
                final_hc,
                lm_head,
                ple_table,
                ple_weights,
                layers,
                mtp,
                static_base,
                static_bytes,
                total_gpu_bytes: total_bytes,
                load_ready_ms: ready_ms,
                hint_routers,
                expert_readiness,
                stage2_full_ms,
                stage2_worker: Mutex::new(Some(warm_handle)),
            });
        }

        let t_p2_ms = t_p2.elapsed().as_secs_f64() * 1e3;
        let t_st = Instant::now();
        // Allocate double-buffered 2 MiB-THP pinned staging slabs (`512 MiB` each or scaled to `lm_head`).
        let stage_cap = (max_repacked_bytes + 8 * 1024 * 1024).max(512 * 1024 * 1024);
        let stage_slabs = Arc::new([
            rt.alloc_registered_host_slab(stage_cap)?,
            rt.alloc_registered_host_slab(stage_cap)?,
        ]);
        let mut jobs_dev = [
            HipDevBuf::alloc_mapped_uma(rt.api.clone(), 16384 * std::mem::size_of::<Exl3RepackJob>())?,
            HipDevBuf::alloc_mapped_uma(rt.api.clone(), 16384 * std::mem::size_of::<Exl3RepackJob>())?,
        ];
        let mut pref_dev = [
            HipDevBuf::alloc_mapped_uma(rt.api.clone(), 16384 * 8)?,
            HipDevBuf::alloc_mapped_uma(rt.api.clone(), 16384 * 8)?,
        ];
        let mut evs: [HipEvent; 2] = [std::ptr::null_mut(), std::ptr::null_mut()];
        for ev in &mut evs {
            rt.api.check(unsafe { (rt.api.hip_event_create)(ev) }, "hipEventCreate stage")?;
        }

        // Partition reads into Stage 1 items & Stage 2 expert index map.
        let mut stage1_items: Vec<(usize, u64, usize)> = Vec::new();
        let mut stage1_map: Vec<usize> = Vec::new();
        let mut stage2_by_expert: HashMap<u32, Vec<usize>> = HashMap::with_capacity(cfg.num_hidden_layers * cfg.num_experts);
        let mut stage2_items: Vec<(usize, u64, usize)> = Vec::new();
        let mut stage2_map: Vec<usize> = Vec::new();

        for (i, r) in reads.iter().enumerate() {
            match r.stage_tag {
                StageTag::Stage1 => {
                    stage1_map.push(i);
                    stage1_items.push((r.shard_idx, r.file_offset, r.byte_len));
                }
                StageTag::Stage2Expert(l, e) => {
                    let key = ((l as u32) << 16) | (e as u32);
                    stage2_by_expert.entry(key).or_default().push(i);
                    stage2_map.push(i);
                    stage2_items.push((r.shard_idx, r.file_offset, r.byte_len));
                }
            }
        }

        let max_span_s1 = stage_cap - 16384;
        let mut s1_spans = build_coalesced_spans(&stage1_items, 256 * 1024, max_span_s1);
        for sp in &mut s1_spans {
            for (idx_ref, _) in &mut sp.item_indices {
                *idx_ref = stage1_map[*idx_ref];
            }
        }

        // Pack Stage 1 spans into `<= stage_cap` superbatches so all `4 MiB` sub-chunks fire together at `QD=256`.
        let mut s1_superbatches: Vec<(usize, usize)> = Vec::new(); // (start_span_idx, end_span_idx)
        let mut s_i = 0usize;
        while s_i < s1_spans.len() {
            let mut acc_bytes = 0usize;
            let start_i = s_i;
            while s_i < s1_spans.len() && (s_i == start_i || acc_bytes + s1_spans[s_i].aligned_len <= stage_cap) {
                acc_bytes += s1_spans[s_i].aligned_len;
                s_i += 1;
            }
            s1_superbatches.push((start_i, s_i));
        }

        let mut uring = IoUringReader::new(256);
        let t_s1_start = Instant::now();
        let mut s1_io_ms = 0.0f64;
        let mut s1_sync_ms = 0.0f64;
        let mut s1_disp_ms = 0.0f64;
        let mut s1_bytes = 0usize;
        for (bi, &(sb_start, sb_end)) in s1_superbatches.iter().enumerate() {
            let slot = bi & 1;
            let ts = Instant::now();
            if bi >= 2 {
                rt.api.check(unsafe { (rt.api.hip_event_synchronize)(evs[slot]) }, "sync stage ev")?;
            }
            s1_sync_ms += ts.elapsed().as_secs_f64() * 1e3;
            let ti = Instant::now();
            let batch_items = read_superbatch_into_stage(
                &mut uring,
                &direct_shards,
                &s1_spans[sb_start..sb_end],
                stage_slabs[slot].host_ptr(),
            )?;
            s1_io_ms += ti.elapsed().as_secs_f64() * 1e3;
            s1_bytes += s1_spans[sb_start..sb_end].iter().map(|s| s.aligned_len).sum::<usize>();
            if batch_items.len() >= jobs_dev[slot].bytes / std::mem::size_of::<Exl3RepackJob>() {
                let cap = batch_items.len() + 128;
                jobs_dev[slot] = HipDevBuf::alloc_mapped_uma(rt.api.clone(), cap * std::mem::size_of::<Exl3RepackJob>())?;
                pref_dev[slot] = HipDevBuf::alloc_mapped_uma(rt.api.clone(), (cap + 1) * 8)?;
            }
            let td = Instant::now();
            dispatch_items_to_gpu(
                &rt,
                &arena,
                &stage_slabs[slot],
                &batch_items,
                &reads,
                &jobs_dev[slot],
                &pref_dev[slot],
                rt.aux_stream,
            )?;
            rt.api.check(unsafe { (rt.api.hip_event_record)(evs[slot], rt.aux_stream) }, "rec stage ev")?;
            s1_disp_ms += td.elapsed().as_secs_f64() * 1e3;
        }
        rt.sync_aux_stream()?;
        let t_s1_io_gpu_ms = t_s1_start.elapsed().as_secs_f64() * 1e3;

        // Stage 1 done -> build 3.15 MiB Rademacher-128 hint routers on GPU and move to CCD0 L3!
        let t_hr = Instant::now();
        let hint_routers = build_hint_routers_on_gpu(&rt, &layers, cfg.num_experts, cfg.hidden_size)?;
        let t_hr_ms = t_hr.elapsed().as_secs_f64() * 1e3;
        let load_ready_ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "LOAD_S1_BREAKDOWN: pass1={t_pass1_ms:.1}ms pass2={t_p2_ms:.1}ms stage_alloc={:.1}ms superbatches={} spans={} ({:.1}MB direct={}) io={s1_io_ms:.1}ms wait_gpu={s1_sync_ms:.1}ms disp={s1_disp_ms:.1}ms s1_tot={t_s1_io_gpu_ms:.1}ms hint={t_hr_ms:.1}ms",
            t_st.elapsed().as_secs_f64() * 1e3 - t_s1_io_gpu_ms - t_hr_ms,
            s1_superbatches.len(),
            s1_spans.len(),
            s1_bytes as f64 / 1e6,
            direct_shards.first().is_some_and(|d| d.is_direct),
        );

        // Reuse the already-registered double-buffered staging slabs for Stage 2 without paying reallocation cost!
        let s2_max_span = stage_slabs[0].len() - 16384;
        let mut s2_spans = build_coalesced_spans(&stage2_items, 256 * 1024, s2_max_span.min(160 * 1024 * 1024));
        for sp in &mut s2_spans {
            for (idx_ref, _) in &mut sp.item_indices {
                *idx_ref = stage2_map[*idx_ref];
            }
        }

        let num_experts = cfg.num_experts;
        let num_layers = stage2_layers;
        let reads = Arc::new(reads);

        // Track remaining tensor count per expert atomically across the 2-thread NVMe/GPU Stage 2 pipeline.
        let pending_counts: Arc<Vec<std::sync::atomic::AtomicU8>> = Arc::new(
            (0..(num_layers * num_experts))
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
        );
        for r in reads.iter() {
            if let StageTag::Stage2Expert(l, e) = r.stage_tag {
                pending_counts[l * num_experts + e].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        struct SendEv(HipEvent);
        unsafe impl Send for SendEv {}
        let send_evs = [SendEv(evs[0]), SendEv(evs[1])];

        let rt_bg = rt.clone();
        let arena_bg = arena.clone();
        let readiness_bg = expert_readiness.clone();
        let full_ms_bg = stage2_full_ms.clone();
        let warm_ready_path = warm_paths.map(|(_, r)| r);

        let worker = std::thread::spawn(move || {
            pin_loader_to_ccd1();
            let slabs_guard = stage_slabs;
            let evs_local = send_evs;

            let (tx_full, rx_full) = std::sync::mpsc::sync_channel::<Option<(usize, CoalescedReadSpan)>>(2);
            let (tx_free, rx_free) = std::sync::mpsc::sync_channel::<usize>(2);
            let _ = tx_free.send(0);
            let _ = tx_free.send(1);

            let reads_io = reads.clone();
            let readiness_io = readiness_bg.clone();
            let pending_io = pending_counts.clone();
            let slabs_io = slabs_guard.clone();
            let direct_shards_io = direct_shards;

            // Thread 1 (CCD1): Pure NVMe io_uring O_DIRECT reader checking priority queue between every 48 MiB chunk.
            let io_handle = std::thread::spawn(move || -> Result<(), String> {
                pin_loader_to_ccd1();
                let mut uring = IoUringReader::new(256);
                for sp in &s2_spans {
                    let prios = readiness_io.pop_priority_batch(32);
                    if !prios.is_empty() {
                        let mut urgent_items: Vec<(usize, u64, usize)> = Vec::new();
                        let mut urgent_map: Vec<usize> = Vec::new();
                        for (l, e) in prios {
                            if pending_io[l * num_experts + (e as usize)].load(std::sync::atomic::Ordering::Acquire) == 0 {
                                continue;
                            }
                            let key = ((l as u32) << 16) | (e as u32);
                            if let Some(list) = stage2_by_expert.get(&key) {
                                for &idx in list {
                                    urgent_items.push((reads_io[idx].shard_idx, reads_io[idx].file_offset, reads_io[idx].byte_len));
                                    urgent_map.push(idx);
                                }
                            }
                        }
                        if !urgent_items.is_empty() {
                            let mut u_spans = build_coalesced_spans(&urgent_items, 64 * 1024, slabs_io[0].len() - 16384);
                            for mut usp in u_spans.drain(..) {
                                for (idx_ref, _) in &mut usp.item_indices {
                                    *idx_ref = urgent_map[*idx_ref];
                                }
                                let Ok(slot) = rx_free.recv() else {
                                    return Ok(());
                                };
                                read_coalesced_span(&mut uring, &direct_shards_io, &usp, slabs_io[slot].host_ptr())?;
                                if tx_full.send(Some((slot, usp))).is_err() {
                                    return Ok(());
                                }
                            }
                        }
                    }

                    let need_items: Vec<(usize, usize)> = sp
                        .item_indices
                        .iter()
                        .copied()
                        .filter(|&(r_idx, _)| match reads_io[r_idx].stage_tag {
                            StageTag::Stage2Expert(l, e) => {
                                pending_io[l * num_experts + e].load(std::sync::atomic::Ordering::Acquire) > 0
                            }
                            _ => false,
                        })
                        .collect();
                    if need_items.is_empty() {
                        continue;
                    }
                    let Ok(slot) = rx_free.recv() else {
                        return Ok(());
                    };
                    read_coalesced_span(&mut uring, &direct_shards_io, sp, slabs_io[slot].host_ptr())?;
                    let filtered_span = CoalescedReadSpan {
                        shard_idx: sp.shard_idx,
                        aligned_off: sp.aligned_off,
                        aligned_len: sp.aligned_len,
                        min_len: sp.min_len,
                        item_indices: need_items,
                    };
                    if tx_full.send(Some((slot, filtered_span))).is_err() {
                        return Ok(());
                    }
                }
                let _ = tx_full.send(None);
                Ok(())
            });

            // Thread 2: Lazy 2 GiB slab registration + GPU repack/copy on aux_stream (100% overlapped with Thread 1!).
            let mut gpu_res: Result<(), String> = Ok(());
            let mut prev_pending: Option<(usize, CoalescedReadSpan)> = None;

            let complete_slot = |slot_idx: usize,
                                 done_span: CoalescedReadSpan,
                                 ev: &SendEv|
             -> Result<(), String> {
                rt_bg.api.check(unsafe { (rt_bg.api.hip_event_synchronize)(ev.0) }, "sync s2 slot")?;
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                let mut newly_ready = Vec::new();
                for &(r_idx, _) in &done_span.item_indices {
                    if let StageTag::Stage2Expert(l, e) = reads[r_idx].stage_tag {
                        let prev = pending_counts[l * num_experts + e].fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                        if prev == 1 {
                            newly_ready.push((l, e));
                        }
                    }
                }
                readiness_bg.mark_ready_batch(&newly_ready);
                let _ = tx_free.send(slot_idx);
                Ok(())
            };

            while let Ok(Some((slot, sp))) = rx_full.recv() {
                if sp.item_indices.len() >= jobs_dev[slot].bytes / std::mem::size_of::<Exl3RepackJob>() {
                    let cap = sp.item_indices.len() + 128;
                    if let Err(e) = (|| -> Result<(), String> {
                        jobs_dev[slot] = HipDevBuf::alloc_mapped_uma(rt_bg.api.clone(), cap * std::mem::size_of::<Exl3RepackJob>())?;
                        pref_dev[slot] = HipDevBuf::alloc_mapped_uma(rt_bg.api.clone(), (cap + 1) * 8)?;
                        Ok(())
                    })() {
                        gpu_res = Err(e);
                        break;
                    }
                }
                if let Err(e) = dispatch_items_to_gpu(
                    &rt_bg,
                    &arena_bg,
                    &slabs_guard[slot],
                    &sp.item_indices,
                    &reads,
                    &jobs_dev[slot],
                    &pref_dev[slot],
                    rt_bg.aux_stream,
                )
                .and_then(|_| {
                    rt_bg
                        .api
                        .check(unsafe { (rt_bg.api.hip_event_record)(evs_local[slot].0, rt_bg.aux_stream) }, "rec s2")
                }) {
                    gpu_res = Err(e);
                    break;
                }
                if let Some((pslot, pspan)) = prev_pending.take()
                    && let Err(e) = complete_slot(pslot, pspan, &evs_local[pslot])
                {
                    gpu_res = Err(e);
                    break;
                }
                prev_pending = Some((slot, sp));
            }
            if gpu_res.is_ok()
                && let Some((pslot, pspan)) = prev_pending.take()
            {
                gpu_res = complete_slot(pslot, pspan, &evs_local[pslot]);
            }
            let io_res = io_handle.join().unwrap_or_else(|_| Err("stage2 io thread panicked".into()));
            let res = gpu_res.and(io_res);

            for ev in evs_local {
                unsafe {
                    (rt_bg.api.hip_event_destroy)(ev.0);
                }
            }
            let full_ms = t0.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "LOAD_S2_DONE: full_ms={full_ms:.1} registered_slabs={}/{}",
                arena_bg.registered_slabs(),
                arena_bg.slab_count(),
            );
            if let Ok(mut g) = full_ms_bg.lock() {
                *g = Some(full_ms);
            }
            if res.is_ok()
                && let Some(rp) = warm_ready_path
            {
                let _ = std::fs::write(rp, b"READY\n");
            }
            readiness_bg.mark_all_done(res.err());
        });

        let ngram_path = dir.join("ngram_embedding.safetensors");
        let ple_table = RwLock::new(if ngram_path.exists() {
            Some(Arc::new(PleNgramTable::open(&ngram_path)?))
        } else if dir.join("engram.gguf").exists() {
            // GGUF model dir: uncompressed BF16 engram table, hashing metadata from the body GGUF.
            let body = barekrnl_core::formats::gguf::GgufFile::open(&dir.join("model.gguf"))?;
            Some(Arc::new(PleNgramTable::open_gguf(&dir.join("engram.gguf"), &body)?))
        } else {
            None
        });

        Ok(Self {
            cfg,
            arena,
            embed_tokens_bf16,
            final_hc,
            lm_head,
            ple_table,
            ple_weights,
            layers,
            mtp,
            static_base,
            static_bytes,
            total_gpu_bytes: total_bytes,
            load_ready_ms,
            hint_routers,
            expert_readiness,
            stage2_full_ms,
            stage2_worker: Mutex::new(Some(worker)),
        })
    }
}

fn build_hint_routers_on_gpu(
    rt: &HipRuntime,
    layers: &[Qwen4Layer],
    num_experts: usize,
    hidden: usize,
) -> Result<Arc<CausalHintRouter>, String> {
    let n_layers = layers.len();
    let per_l_i8 = num_experts * 128;
    let per_l_sc = num_experts * 2;
    let i8_dev = HipDevBuf::alloc(rt.api.clone(), n_layers * per_l_i8)?;
    let sc_dev = HipDevBuf::alloc(rt.api.clone(), n_layers * per_l_sc)?;
    for (l, layer) in layers.iter().enumerate() {
        rt.launch_build_rademacher128_hint_router(
            layer.moe.router_f16.ptr,
            i8_dev.ptr + (l * per_l_i8) as u64,
            sc_dev.ptr + (l * per_l_sc) as u64,
            num_experts as i32,
            hidden as i32,
            rt.aux_stream,
        )?;
        rt.launch_quantize_q8_64_i8(
            layer.moe.router_f16.ptr,
            layer.moe.router_q8.data_i8.ptr,
            layer.moe.router_q8.scales_f16.ptr,
            (num_experts + 1) as i32,
            hidden as i32,
            rt.aux_stream,
        )?;
    }
    rt.sync_aux_stream()?;
    let mut raw_i8 = vec![0u8; n_layers * per_l_i8];
    let mut raw_sc_bytes = vec![0u8; n_layers * per_l_sc];
    i8_dev.download(&mut raw_i8)?;
    sc_dev.download(&mut raw_sc_bytes)?;
    let raw_sc: Vec<u16> = raw_sc_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    Ok(Arc::new(CausalHintRouter::from_raw_bytes(
        n_layers,
        num_experts,
        hidden,
        &raw_i8,
        &raw_sc,
    )))
}

fn load_preproc_config(dir: &Path, vis: Option<&Qwen4VisionConfig>) -> Qwen4PreprocessorConfig {
    let mut out = Qwen4PreprocessorConfig::default();
    if let Some(v) = vis {
        out.patch_size = v.patch_size;
        out.temporal_patch_size = v.temporal_patch_size;
        out.merge_size = v.spatial_merge_size;
    }
    let path = dir.join("preprocessor_config.json");
    if let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        if let Some(sz) = v.get("size") {
            if let Some(se) = sz.get("shortest_edge").and_then(|x| x.as_u64()) {
                out.min_pixels = se as usize;
            }
            if let Some(le) = sz.get("longest_edge").and_then(|x| x.as_u64()) {
                // Cap default image area to 2560x1440 matching Crucible serve_api/vision.py.
                out.max_pixels = (le as usize).min(2560 * 1440);
            }
        }
        if let Some(ps) = v.get("patch_size").and_then(|x| x.as_u64()) {
            out.patch_size = ps as usize;
        }
        if let Some(tps) = v.get("temporal_patch_size").and_then(|x| x.as_u64()) {
            out.temporal_patch_size = tps as usize;
        }
        if let Some(ms) = v.get("merge_size").and_then(|x| x.as_u64()) {
            out.merge_size = ms as usize;
        }
        if let Some(arr) = v.get("image_mean").and_then(|x| x.as_array())
            && arr.len() == 3
        {
            for i in 0..3 {
                if let Some(f) = arr[i].as_f64() {
                    out.image_mean[i] = f as f32;
                }
            }
        }
        if let Some(arr) = v.get("image_std").and_then(|x| x.as_array())
            && arr.len() == 3
        {
            for i in 0..3 {
                if let Some(f) = arr[i].as_f64() {
                    out.image_std[i] = f as f32;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod dtype_conv_tests {
    use super::*;

    #[test]
    fn parses_qwen4_vision_and_mrope_config() {
        let raw = r#"{
          "architectures": ["Qwen4ExpForConditionalGeneration"],
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "hidden_size": 2048,
            "hc_count": 4,
            "hc_lowrank": 64,
            "head_dim": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "num_hidden_layers": 40,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "indexer_budget": 4096,
            "indexer_compress_ratio": 16,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "rope_parameters": {
              "mrope_interleaved": true,
              "mrope_section": [11, 11, 10],
              "partial_rotary_factor": 0.25,
              "rope_theta": 10000000
            },
            "vocab_size": 248320,
            "max_position_embeddings": 262144
          },
          "vision_config": {
            "depth": 27,
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_heads": 16,
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048
          }
        }"#;
        let root: Qwen4RootConfig = serde_json::from_str(raw).unwrap();
        let v = root.vision_config.unwrap();
        assert_eq!(v.depth, 27);
        assert_eq!(v.hidden_size, 1152);
        assert_eq!(v.out_hidden_size, 2048);
        assert!(root.text_config.rope_parameters.mrope_interleaved);
        assert_eq!(root.text_config.rope_parameters.mrope_section, vec![11, 11, 10]);
        assert_eq!(root.image_token_id, Some(248056));
    }

    #[test]
    fn converts_bf16_and_f32_to_f16_accurately() {
        let vals = [-0.5039f32, -0.1465f32, 0.0f32, 1.4766f32];
        let bf16_src: Vec<u8> = vals
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
        let mut f16_from_bf16 = vec![0u8; bf16_src.len()];
        convert_bf16_to_f16_bytes(&bf16_src, &mut f16_from_bf16);

        let f32_src: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let mut f16_from_f32 = vec![0u8; vals.len() * 2];
        convert_f32_to_f16_bytes(&f32_src, &mut f16_from_f32);

        for (i, &orig) in vals.iter().enumerate() {
            let v_bf = f16::from_le_bytes([f16_from_bf16[i * 2], f16_from_bf16[i * 2 + 1]]).to_f32();
            let v_f32 = f16::from_le_bytes([f16_from_f32[i * 2], f16_from_f32[i * 2 + 1]]).to_f32();
            assert!(
                (v_bf - orig).abs() < 5e-3,
                "bf16->f16 mismatch at {i}: got {v_bf}, expected ~{orig}"
            );
            assert!(
                (v_f32 - orig).abs() < 1e-3,
                "f32->f16 mismatch at {i}: got {v_f32}, expected ~{orig}"
            );
        }

        let mut roundtrip_bf16 = vec![0u8; f16_from_f32.len()];
        convert_f16_to_bf16_bytes(&f16_from_f32, &mut roundtrip_bf16);
        for (i, &orig) in vals.iter().enumerate() {
            let v_rt = bf16::from_le_bytes([roundtrip_bf16[i * 2], roundtrip_bf16[i * 2 + 1]]).to_f32();
            assert!(
                (v_rt - orig).abs() < 5e-3,
                "f16->bf16 mismatch at {i}: got {v_rt}, expected ~{orig}"
            );
        }
    }
}
