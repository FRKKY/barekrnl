use crate::gpu_runner::{HipDevBuf, HipRuntime};
use crate::hip_ffi::{HIP_MEMCPY_DEVICE_TO_DEVICE, HipApi, HipStream};
use barekrnl_core::formats::safetensors::{SafeTensorEntry, load_safetensors_shard};
use barekrnl_core::mem::uma::UmaSlab;
use barekrnl_core::traits::{DType, UnifiedBuffer};
use half::{bf16, f16};
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashTapMode {
    Mean,
    MeanPrev,
    HcMix,
    HcMixNext,
}

impl DFlashTapMode {
    pub fn from_env() -> Self {
        match std::env::var("BAREKRNL_DFLASH_TAP")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "hc_mix_next" | "hcmix_next" | "mix_next" => Self::HcMixNext,
            "mean" => Self::Mean,
            "mean_prev" | "prev_mean" => Self::MeanPrev,
            "hc_mix" | "hcmix" | "mix" => Self::HcMix,
            _ => Self::HcMixNext,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::MeanPrev => "mean_prev",
            Self::HcMix => "hc_mix",
            Self::HcMixNext => "hc_mix_next",
        }
    }

    pub fn is_post_layer(self) -> bool {
        matches!(self, Self::Mean | Self::MeanPrev)
    }

    pub fn match_tap(self, target_layer_ids: &[usize], layer_idx: usize, is_post_layer: bool) -> Option<usize> {
        if is_post_layer != self.is_post_layer() {
            return None;
        }
        match self {
            Self::Mean | Self::HcMix => target_layer_ids.iter().position(|&t| t == layer_idx),
            Self::MeanPrev => target_layer_ids.iter().position(|&t| t == layer_idx + 1),
            Self::HcMixNext => target_layer_ids.iter().position(|&t| t + 1 == layer_idx),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct RawRopeParams {
    #[serde(default)]
    rope_theta: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawDFlashSubConfig {
    #[serde(default)]
    block_size: Option<usize>,
    #[serde(default)]
    target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    mask_token_id: Option<u32>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default)]
    selector_top_k: Option<usize>,
    #[serde(default)]
    output_multiplier: Option<f32>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDFlashConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_swa")]
    sliding_window: usize,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    vocab_size: usize,
    #[serde(default)]
    block_size: Option<usize>,
    #[serde(default)]
    mask_token_id: Option<u32>,
    #[serde(default)]
    target_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    conv_kernel_size: Option<usize>,
    #[serde(default)]
    conv_group_size: Option<usize>,
    #[serde(default)]
    selector_rank: Option<usize>,
    #[serde(default)]
    selector_top_k: Option<usize>,
    #[serde(default)]
    output_multiplier: Option<f32>,
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    #[serde(default)]
    use_gemma_norm: Option<bool>,
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    dflash_config: Option<RawDFlashSubConfig>,
}

fn default_swa() -> usize {
    2048
}
fn default_eps() -> f32 {
    1e-6
}

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub vocab_size: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub final_logit_softcapping: Option<f32>,
}

impl DFlash2Config {
    pub fn from_json_str(raw_json: &str) -> Result<Self, String> {
        let raw: RawDFlashConfig =
            serde_json::from_str(raw_json).map_err(|e| format!("parse DFlash2 config: {e}"))?;
        if raw.use_gemma_norm.unwrap_or(false) {
            return Err("DFlash2 with use_gemma_norm=true is unsupported".into());
        }
        let sub = raw.dflash_config.unwrap_or_default();
        let block_size = sub.block_size.or(raw.block_size).unwrap_or(8);
        let mask_token_id = sub
            .mask_token_id
            .or(raw.mask_token_id)
            .ok_or_else(|| "DFlash2 config missing mask_token_id".to_string())?;
        let target_layer_ids = sub
            .target_layer_ids
            .or(raw.target_layer_ids)
            .ok_or_else(|| "DFlash2 config missing target_layer_ids".to_string())?;
        if target_layer_ids.is_empty() {
            return Err("DFlash2 config has empty target_layer_ids".into());
        }
        if block_size < 2 {
            return Err(format!("invalid DFlash2 block_size {block_size}"));
        }
        let conv_kernel_size = sub.conv_kernel_size.or(raw.conv_kernel_size).unwrap_or(2);
        let conv_group_size = sub.conv_group_size.or(raw.conv_group_size).unwrap_or(16);
        if conv_group_size == 0 || !raw.hidden_size.is_multiple_of(conv_group_size) {
            return Err(format!(
                "conv_group_size {conv_group_size} must divide hidden_size {}",
                raw.hidden_size
            ));
        }
        let selector_rank = sub.selector_rank.or(raw.selector_rank).unwrap_or(256);
        let selector_top_k = sub.selector_top_k.or(raw.selector_top_k).unwrap_or(16);
        if selector_rank == 0 || selector_rank > 256 || selector_top_k == 0 || selector_top_k > 32 {
            return Err(format!(
                "unsupported DFlash2 selector_rank={selector_rank} selector_top_k={selector_top_k}"
            ));
        }
        let rope_theta = raw
            .rope_parameters
            .as_ref()
            .and_then(|r| r.rope_theta)
            .or(raw.rope_theta)
            .unwrap_or(10_000_000.0);
        let n_chunks = raw.vocab_size.div_ceil(2048);
        if n_chunks * selector_top_k > 2048 {
            return Err(format!(
                "vocab_size {} with top_k {} exceeds stage2 bound (n_chunks={n_chunks})",
                raw.vocab_size, selector_top_k
            ));
        }
        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            sliding_window: raw.sliding_window.max(block_size),
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            vocab_size: raw.vocab_size,
            block_size,
            mask_token_id,
            target_layer_ids,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            output_multiplier: sub
                .output_multiplier
                .or(raw.output_multiplier)
                .unwrap_or(1.0),
            final_logit_softcapping: sub.final_logit_softcapping.or(raw.final_logit_softcapping),
        })
    }
}

pub fn is_dflash2_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let cfg_path = path.join("config.json");
    if !cfg_path.is_file() {
        return false;
    }
    let Ok(raw_text) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    let Ok(raw) = serde_json::from_str::<RawDFlashConfig>(&raw_text) else {
        return false;
    };
    raw.architectures
        .iter()
        .any(|a| a.contains("DFlash2Draft") || a.contains("DFlashDraft"))
        || (raw.dflash_config.is_some() && raw.dflash_config.as_ref().and_then(|d| d.selector_rank).is_some())
}

pub struct DFlash2LayerWeights {
    pub input_ln_f32: HipDevBuf,
    pub post_attn_ln_f32: HipDevBuf,
    pub attn_conv_base_f32: HipDevBuf,
    pub attn_conv_proj_f16: HipDevBuf,
    pub q_proj_f16: HipDevBuf,
    pub k_proj_f16: HipDevBuf,
    pub v_proj_f16: HipDevBuf,
    pub o_proj_f16: HipDevBuf,
    pub q_norm_f32: HipDevBuf,
    pub k_norm_f32: HipDevBuf,
    pub mlp_conv_base_f32: HipDevBuf,
    pub mlp_conv_proj_f16: HipDevBuf,
    pub gate_proj_f16: HipDevBuf,
    pub up_proj_f16: HipDevBuf,
    pub down_proj_f16: HipDevBuf,
}

pub struct DFlash2Model {
    pub cfg: DFlash2Config,
    pub tap_mode: DFlashTapMode,
    pub n_chunks: usize,
    pub fc_w_f16: HipDevBuf,
    pub hidden_norm_f32: HipDevBuf,
    pub final_norm_f32: HipDevBuf,
    pub layers: Vec<DFlash2LayerWeights>,
    pub selector_hidden_proj_f16: HipDevBuf,
    pub selector_pred_cb_f16: HipDevBuf,
    pub selector_succ_cb_f16: HipDevBuf,
}

unsafe impl Send for DFlash2Model {}
unsafe impl Sync for DFlash2Model {}

fn collect_safetensor_entries(dir: &Path) -> Result<HashMap<String, SafeTensorEntry>, String> {
    let mut files = Vec::new();
    let single = dir.join("model.safetensors");
    if single.is_file() {
        files.push(single);
    } else {
        let rd = std::fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))?;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                files.push(p);
            }
        }
        files.sort();
    }
    if files.is_empty() {
        return Err(format!("no .safetensors files found in {}", dir.display()));
    }
    let mut map = HashMap::new();
    for p in files {
        for e in load_safetensors_shard(&p, false)? {
            map.insert(e.name.clone(), e);
        }
    }
    Ok(map)
}

fn find_entry<'a>(
    entries: &'a HashMap<String, SafeTensorEntry>,
    name: &str,
) -> Result<&'a SafeTensorEntry, String> {
    entries
        .get(name)
        .or_else(|| entries.get(&format!("model.{name}")))
        .ok_or_else(|| format!("DFlash2 missing tensor `{name}`"))
}

fn read_entry_bytes(e: &SafeTensorEntry, expected_shape: &[usize]) -> Result<Vec<u8>, String> {
    if e.shape.as_slice() != expected_shape {
        return Err(format!(
            "DFlash2 tensor `{}` shape mismatch: got {:?}, expected {:?}",
            e.name, e.shape, expected_shape
        ));
    }
    let mut f = File::open(&e.shard_path).map_err(|err| format!("open {}: {err}", e.shard_path.display()))?;
    f.seek(SeekFrom::Start(e.file_offset))
        .map_err(|err| err.to_string())?;
    let mut buf = vec![0u8; e.byte_len];
    f.read_exact(&mut buf).map_err(|err| err.to_string())?;
    Ok(buf)
}

fn upload_f32_tensor(
    api: &Arc<HipApi>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    expected_shape: &[usize],
) -> Result<HipDevBuf, String> {
    let e = find_entry(entries, name)?;
    let raw = read_entry_bytes(e, expected_shape)?;
    let count: usize = expected_shape.iter().product();
    let mut host = vec![0.0f32; count];
    match e.dtype {
        DType::F32 => {
            for (i, dst) in host.iter_mut().enumerate() {
                *dst = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
            }
        }
        DType::BF16 => {
            for (i, dst) in host.iter_mut().enumerate() {
                *dst = bf16::from_bits(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])).to_f32();
            }
        }
        DType::F16 => {
            for (i, dst) in host.iter_mut().enumerate() {
                *dst = f16::from_bits(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])).to_f32();
            }
        }
        other => return Err(format!("unsupported dtype {other:?} for `{}`", e.name)),
    }
    let dev = HipDevBuf::alloc(api.clone(), count * 4)?;
    dev.upload(unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, count * 4) })?;
    Ok(dev)
}

fn upload_f16_tensor(
    api: &Arc<HipApi>,
    entries: &HashMap<String, SafeTensorEntry>,
    name: &str,
    expected_shape: &[usize],
) -> Result<HipDevBuf, String> {
    let e = find_entry(entries, name)?;
    let raw = read_entry_bytes(e, expected_shape)?;
    let count: usize = expected_shape.iter().product();
    let dev = HipDevBuf::alloc(api.clone(), count * 2)?;
    if e.dtype == DType::F16 {
        dev.upload(&raw)?;
        return Ok(dev);
    }
    let mut host = vec![0u16; count];
    match e.dtype {
        DType::BF16 => {
            for (i, dst) in host.iter_mut().enumerate() {
                let v = bf16::from_bits(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])).to_f32();
                *dst = f16::from_f32(v).to_bits();
            }
        }
        DType::F32 => {
            for (i, dst) in host.iter_mut().enumerate() {
                let v = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
                *dst = f16::from_f32(v).to_bits();
            }
        }
        other => return Err(format!("unsupported dtype {other:?} for `{}`", e.name)),
    }
    dev.upload(unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, count * 2) })?;
    Ok(dev)
}

impl DFlash2Model {
    pub fn load(api: Arc<HipApi>, dir: &Path) -> Result<Self, String> {
        let cfg_raw = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read DFlash2 config.json: {e}"))?;
        let cfg = DFlash2Config::from_json_str(&cfg_raw)?;
        let entries = collect_safetensor_entries(dir)?;

        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let k_taps = cfg.target_layer_ids.len();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let conv_out = 2 * cfg.conv_kernel_size * (d / cfg.conv_group_size);
        let n_chunks = cfg.vocab_size.div_ceil(2048);

        let fc_w_f16 = upload_f16_tensor(&api, &entries, "fc.weight", &[d, k_taps * d])?;
        let hidden_norm_f32 = upload_f32_tensor(&api, &entries, "hidden_norm.weight", &[d])?;
        let final_norm_f32 = upload_f32_tensor(&api, &entries, "norm.weight", &[d])?;

        let selector_hidden_proj_f16 = upload_f16_tensor(
            &api,
            &entries,
            "candidate_selector.hidden_projection.weight",
            &[cfg.selector_rank, d],
        )?;
        let selector_pred_cb_f16 = upload_f16_tensor(
            &api,
            &entries,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let selector_succ_cb_f16 = upload_f16_tensor(
            &api,
            &entries,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            layers.push(DFlash2LayerWeights {
                input_ln_f32: upload_f32_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.input_layernorm.weight"),
                    &[d],
                )?,
                post_attn_ln_f32: upload_f32_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.post_attention_layernorm.weight"),
                    &[d],
                )?,
                attn_conv_base_f32: upload_f32_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.attention_conv.base_kernel"),
                    &[2, cfg.conv_kernel_size, d],
                )?,
                attn_conv_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.attention_conv.kernel_projection.weight"),
                    &[conv_out, d],
                )?,
                q_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.self_attn.q_proj.weight"),
                    &[q_dim, d],
                )?,
                k_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.self_attn.k_proj.weight"),
                    &[kv_dim, d],
                )?,
                v_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.self_attn.v_proj.weight"),
                    &[kv_dim, d],
                )?,
                o_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.self_attn.o_proj.weight"),
                    &[d, q_dim],
                )?,
                q_norm_f32: upload_f32_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.self_attn.q_norm.weight"),
                    &[cfg.head_dim],
                )?,
                k_norm_f32: upload_f32_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.self_attn.k_norm.weight"),
                    &[cfg.head_dim],
                )?,
                mlp_conv_base_f32: upload_f32_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.mlp_conv.base_kernel"),
                    &[2, cfg.conv_kernel_size, d],
                )?,
                mlp_conv_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.mlp_conv.kernel_projection.weight"),
                    &[conv_out, d],
                )?,
                gate_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.mlp.gate_proj.weight"),
                    &[inter, d],
                )?,
                up_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.mlp.up_proj.weight"),
                    &[inter, d],
                )?,
                down_proj_f16: upload_f16_tensor(
                    &api,
                    &entries,
                    &format!("layers.{l}.mlp.down_proj.weight"),
                    &[d, inter],
                )?,
            });
        }

        let tap_mode = DFlashTapMode::from_env();
        Ok(Self {
            cfg,
            tap_mode,
            n_chunks,
            fc_w_f16,
            hidden_norm_f32,
            final_norm_f32,
            layers,
            selector_hidden_proj_f16,
            selector_pred_cb_f16,
            selector_succ_cb_f16,
        })
    }
}

pub struct DFlash2State {
    pub ctx_len: usize,
    pub aux_cap: usize,
    pub k_ring_f16: Vec<HipDevBuf>,
    pub v_ring_f16: Vec<HipDevBuf>,
    pub aux_buf_f32: HipDevBuf,
    aux_buf_f16: HipDevBuf,
    ctx_proj_f32: HipDevBuf,
    ctx_norm_f16: HipDevBuf,
    k_tmp_f32: HipDevBuf,
    v_tmp_f32: HipDevBuf,
    residual_f32: HipDevBuf,
    h_f32: HipDevBuf,
    h_f16: HipDevBuf,
    h_conv_f32: HipDevBuf,
    h_conv_f16: HipDevBuf,
    conv_coeffs_f32: HipDevBuf,
    q_f32: HipDevBuf,
    attn_out_f32: HipDevBuf,
    attn_out_f16: HipDevBuf,
    proj_out_f32: HipDevBuf,
    mlp_gate_f32: HipDevBuf,
    mlp_up_f32: HipDevBuf,
    mlp_mid_f16: HipDevBuf,
    pub pred_hidden_f16: HipDevBuf,
    block_ids_uma: UmaSlab,
    topk_part_vals: HipDevBuf,
    topk_part_ids: HipDevBuf,
    cand_vals: HipDevBuf,
    cand_ids_uma: UmaSlab,
    h_sel_f32: HipDevBuf,
    rng_u_uma: UmaSlab,
    out_probs_uma: UmaSlab,
    out_ids_uma: UmaSlab,
}

unsafe impl Send for DFlash2State {}

impl DFlash2State {
    pub fn alloc(rt: &HipRuntime, model: &DFlash2Model, init_aux_cap: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let d = cfg.hidden_size;
        let b = cfg.block_size;
        let b_prop = b - 1;
        let k_taps = cfg.target_layer_ids.len();
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let conv_out = 2 * cfg.conv_kernel_size * (d / cfg.conv_group_size);
        let aux_cap = init_aux_cap.max(b).max(16);

        let kv_ring_bytes = cfg.sliding_window * kv_dim * 2;
        let mut k_ring_f16 = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_ring_f16 = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let kr = HipDevBuf::alloc(rt.api.clone(), kv_ring_bytes)?;
            let vr = HipDevBuf::alloc(rt.api.clone(), kv_ring_bytes)?;
            kr.zero()?;
            vr.zero()?;
            k_ring_f16.push(kr);
            v_ring_f16.push(vr);
        }

        let aux_buf_f32 = HipDevBuf::alloc(rt.api.clone(), aux_cap * k_taps * d * 4)?;
        const INGEST_MB: usize = 256;
        let aux_buf_f16 = HipDevBuf::alloc(rt.api.clone(), INGEST_MB * k_taps * d * 2)?;
        let ctx_proj_f32 = HipDevBuf::alloc(rt.api.clone(), INGEST_MB * d * 4)?;
        let ctx_norm_f16 = HipDevBuf::alloc(rt.api.clone(), INGEST_MB * d * 2)?;
        let k_tmp_f32 = HipDevBuf::alloc(rt.api.clone(), INGEST_MB.max(b) * kv_dim * 4)?;
        let v_tmp_f32 = HipDevBuf::alloc(rt.api.clone(), INGEST_MB.max(b) * kv_dim * 4)?;

        let top_k = cfg.selector_top_k;
        Ok(Self {
            ctx_len: 0,
            aux_cap,
            k_ring_f16,
            v_ring_f16,
            aux_buf_f32,
            aux_buf_f16,
            ctx_proj_f32,
            ctx_norm_f16,
            k_tmp_f32,
            v_tmp_f32,
            residual_f32: HipDevBuf::alloc(rt.api.clone(), b * d * 4)?,
            h_f32: HipDevBuf::alloc(rt.api.clone(), b * d * 4)?,
            h_f16: HipDevBuf::alloc(rt.api.clone(), b * d * 2)?,
            h_conv_f32: HipDevBuf::alloc(rt.api.clone(), b * d * 4)?,
            h_conv_f16: HipDevBuf::alloc(rt.api.clone(), b * d * 2)?,
            conv_coeffs_f32: HipDevBuf::alloc(rt.api.clone(), b * conv_out * 4)?,
            q_f32: HipDevBuf::alloc(rt.api.clone(), b * q_dim * 4)?,
            attn_out_f32: HipDevBuf::alloc(rt.api.clone(), b * q_dim * 4)?,
            attn_out_f16: HipDevBuf::alloc(rt.api.clone(), b * q_dim * 2)?,
            proj_out_f32: HipDevBuf::alloc(rt.api.clone(), b * d * 4)?,
            mlp_gate_f32: HipDevBuf::alloc(rt.api.clone(), b * cfg.intermediate_size * 4)?,
            mlp_up_f32: HipDevBuf::alloc(rt.api.clone(), b * cfg.intermediate_size * 4)?,
            mlp_mid_f16: HipDevBuf::alloc(rt.api.clone(), b * cfg.intermediate_size * 2)?,
            pred_hidden_f16: HipDevBuf::alloc(rt.api.clone(), b_prop * d * 2)?,
            block_ids_uma: rt.alloc_mapped_uma_slab(b * 4)?,
            topk_part_vals: HipDevBuf::alloc(rt.api.clone(), b_prop * model.n_chunks * top_k * 4)?,
            topk_part_ids: HipDevBuf::alloc(rt.api.clone(), b_prop * model.n_chunks * top_k * 4)?,
            cand_vals: HipDevBuf::alloc(rt.api.clone(), b_prop * top_k * 4)?,
            cand_ids_uma: rt.alloc_mapped_uma_slab(b_prop * top_k * 4)?,
            h_sel_f32: HipDevBuf::alloc(rt.api.clone(), b_prop * cfg.selector_rank * 4)?,
            rng_u_uma: rt.alloc_mapped_uma_slab(b_prop * 4)?,
            out_probs_uma: rt.alloc_mapped_uma_slab(b_prop * top_k * 4)?,
            out_ids_uma: rt.alloc_mapped_uma_slab(b_prop * 4)?,
        })
    }

    pub fn ensure_aux_cap(&mut self, rt: &HipRuntime, model: &DFlash2Model, needed: usize) -> Result<(), String> {
        if needed <= self.aux_cap {
            return Ok(());
        }
        let d = model.cfg.hidden_size;
        let k_taps = model.cfg.target_layer_ids.len();
        self.aux_buf_f32 = HipDevBuf::alloc(rt.api.clone(), needed * k_taps * d * 4)?;
        self.aux_cap = needed;
        Ok(())
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
    }

    pub fn copy_aux_from_ptr(
        &mut self,
        rt: &HipRuntime,
        model: &DFlash2Model,
        src_ptr: u64,
        m_tokens: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        self.ensure_aux_cap(rt, model, m_tokens)?;
        let k_taps = model.cfg.target_layer_ids.len();
        let d = model.cfg.hidden_size;
        let bytes = m_tokens * k_taps * d * 4;
        rt.api.check(
            unsafe {
                (rt.api.hip_memcpy_async)(
                    self.aux_buf_f32.ptr as *mut c_void,
                    src_ptr as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy dflash aux_from_ptr",
        )
    }

    pub fn copy_aux_to_scratch(
        &mut self,
        rt: &HipRuntime,
        dst_state: &mut DFlash2State,
        m_tokens: usize,
        k_taps: usize,
        d: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        let bytes = m_tokens * k_taps * d * 4;
        rt.api.check(
            unsafe {
                (rt.api.hip_memcpy_async)(
                    dst_state.aux_buf_f32.ptr as *mut c_void,
                    self.aux_buf_f32.ptr as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                )
            },
            "copy dflash aux_buf",
        )
    }

    pub fn warmup_plans(
        &mut self,
        rt: &HipRuntime,
        model: &DFlash2Model,
        stream: HipStream,
    ) -> Result<(), String> {
        self.ensure_aux_cap(rt, model, 256)?;
        self.aux_buf_f32.zero_async(stream)?;
        self.ingest_target_context(rt, model, 1, 0, stream)?;
        self.ingest_target_context(rt, model, 256, 0, stream)?;
        rt.sync_stream_fast()?;
        self.reset();
        Ok(())
    }

    /// Project tapped `[M, K_taps, D]` target features into DFlash2 KV cache `[pos0..pos0+M)`.
    pub fn ingest_target_context(
        &mut self,
        rt: &HipRuntime,
        model: &DFlash2Model,
        m_tokens: usize,
        pos0: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        self.ingest_target_context_slice(rt, model, 0, m_tokens, pos0, stream)
    }

    /// Project tapped `aux_buf_f32[src_tok_off..src_tok_off+m_tokens]` into DFlash2 KV `[pos0..pos0+m_tokens)`.
    pub fn ingest_target_context_slice(
        &mut self,
        rt: &HipRuntime,
        model: &DFlash2Model,
        src_tok_off: usize,
        m_tokens: usize,
        pos0: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if m_tokens == 0 {
            return Ok(());
        }
        if src_tok_off + m_tokens > self.aux_cap {
            return Err(format!(
                "dflash ingest range {}..{} exceeds aux_cap={}",
                src_tok_off,
                src_tok_off + m_tokens,
                self.aux_cap
            ));
        }
        let cfg = &model.cfg;
        let d = cfg.hidden_size;
        let k_taps = cfg.target_layer_ids.len();
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        let mut off = 0usize;
        while off < m_tokens {
            let mb = (m_tokens - off).min(256);
            let aux_ptr = self.aux_buf_f32.ptr + ((src_tok_off + off) * k_taps * d * 4) as u64;
            let total_aux = (mb * k_taps * d) as i32;
            let (mut src, mut dst, mut tot) = (aux_ptr, self.aux_buf_f16.ptr, total_aux);
            let mut c_args = [
                &mut src as *mut _ as *mut c_void,
                &mut dst as *mut _ as *mut c_void,
                &mut tot as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_f32_to_f16",
                ((total_aux as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut c_args,
            )?;

            rt.hipblaslt_gemm_f16(
                model.fc_w_f16.ptr,
                self.aux_buf_f16.ptr,
                self.ctx_proj_f32.ptr,
                mb as i32,
                d as i32,
                (k_taps * d) as i32,
                1,
                0,
                0,
                0,
                true,
                1.0,
                0.0,
                stream,
            )?;

            let (mut xin, mut wf, mut y32, mut y16, mut mi, mut di, mut eps) = (
                self.ctx_proj_f32.ptr,
                model.hidden_norm_f32.ptr,
                0u64,
                self.ctx_norm_f16.ptr,
                mb as i32,
                d as i32,
                cfg.rms_norm_eps,
            );
            let mut rn_args = [
                &mut xin as *mut _ as *mut c_void,
                &mut wf as *mut _ as *mut c_void,
                &mut y32 as *mut _ as *mut c_void,
                &mut y16 as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut di as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_rmsnorm_f32_f16",
                (mb as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut rn_args,
            )?;

            for (i, ly) in model.layers.iter().enumerate() {
                rt.hipblaslt_gemm_f16(
                    ly.k_proj_f16.ptr,
                    self.ctx_norm_f16.ptr,
                    self.k_tmp_f32.ptr,
                    mb as i32,
                    kv_dim as i32,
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
                rt.hipblaslt_gemm_f16(
                    ly.v_proj_f16.ptr,
                    self.ctx_norm_f16.ptr,
                    self.v_tmp_f32.ptr,
                    mb as i32,
                    kv_dim as i32,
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

                let (mut q_opt, mut kp, mut vp, mut qnw, mut knw, mut kr, mut vr) = (
                    0u64,
                    self.k_tmp_f32.ptr,
                    self.v_tmp_f32.ptr,
                    0u64,
                    ly.k_norm_f32.ptr,
                    self.k_ring_f16[i].ptr,
                    self.v_ring_f16[i].ptr,
                );
                let (mut m_i, mut nq_i, mut nkv_i, mut hd_i, mut p0_i, mut swa_i, mut rth, mut eps_f) = (
                    mb as i32,
                    cfg.num_attention_heads as i32,
                    cfg.num_key_value_heads as i32,
                    cfg.head_dim as i32,
                    (pos0 + off) as i32,
                    cfg.sliding_window as i32,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                );
                let mut kv_args = [
                    &mut q_opt as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut qnw as *mut _ as *mut c_void,
                    &mut knw as *mut _ as *mut c_void,
                    &mut kr as *mut _ as *mut c_void,
                    &mut vr as *mut _ as *mut c_void,
                    &mut m_i as *mut _ as *mut c_void,
                    &mut nq_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut p0_i as *mut _ as *mut c_void,
                    &mut swa_i as *mut _ as *mut c_void,
                    &mut rth as *mut _ as *mut c_void,
                    &mut eps_f as *mut _ as *mut c_void,
                ];
                rt.launch_kernel(
                    "dflash_qk_norm_rope_store_f32",
                    (mb as u32, cfg.num_key_value_heads as u32, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    &mut kv_args,
                )?;
            }
            off += mb;
        }

        self.ctx_len = pos0 + m_tokens;
        Ok(())
    }

    fn run_grouped_conv(
        rt: &HipRuntime,
        x_in_ptr: u64,
        coeffs_ptr: u64,
        base_ptr: u64,
        y_f32_opt: u64,
        y_f16_opt: u64,
        b: usize,
        cfg: &DFlash2Config,
        side: i32,
        stream: HipStream,
    ) -> Result<(), String> {
        let (mut xp, mut cp, mut bp, mut y32, mut y16) = (x_in_ptr, coeffs_ptr, base_ptr, y_f32_opt, y_f16_opt);
        let (mut bi, mut bsz, mut di, mut ti, mut gsz, mut s_i) = (
            b as i32,
            cfg.block_size as i32,
            cfg.hidden_size as i32,
            cfg.conv_kernel_size as i32,
            cfg.conv_group_size as i32,
            side,
        );
        let mut args = [
            &mut xp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut y32 as *mut _ as *mut c_void,
            &mut y16 as *mut _ as *mut c_void,
            &mut bi as *mut _ as *mut c_void,
            &mut bsz as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut gsz as *mut _ as *mut c_void,
            &mut s_i as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "dflash_grouped_conv_f32",
            (b as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }

    /// Run 5-layer DFlash2 diffusion block over `[anchor, MASK*7]`, writing the 7 predicted
    /// hidden states into `out_pred_f32_ptr` (`[7, D]`) and `self.pred_hidden_f16` (`[7, D]`).
    pub fn draft_block_hidden(
        &mut self,
        rt: &HipRuntime,
        model: &DFlash2Model,
        embed_bf16_ptr: u64,
        anchor_tok: u32,
        out_pred_f32_ptr: u64,
        stream: HipStream,
    ) -> Result<(), String> {
        let cfg = &model.cfg;
        let b = cfg.block_size;
        let b_prop = b - 1;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let conv_out = 2 * cfg.conv_kernel_size * (d / cfg.conv_group_size);
        let ctx_pos0 = self.ctx_len;

        let ids = unsafe { std::slice::from_raw_parts_mut(self.block_ids_uma.host_ptr() as *mut i32, b) };
        ids[0] = anchor_tok as i32;
        for slot in &mut ids[1..] {
            *slot = cfg.mask_token_id as i32;
        }

        let (mut emb_p, mut tok_p, mut h_p, mut di, mut s_one) = (
            embed_bf16_ptr,
            self.block_ids_uma.dev_ptr(),
            self.residual_f32.ptr,
            d as i32,
            1i32,
        );
        let mut e_args = [
            &mut emb_p as *mut _ as *mut c_void,
            &mut tok_p as *mut _ as *mut c_void,
            &mut h_p as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut s_one as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "embed_tokens_m_f32",
            ((d as u32).div_ceil(256), 1, b as u32),
            (256, 1, 1),
            0,
            stream,
            &mut e_args,
        )?;

        let attn_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        for (i, ly) in model.layers.iter().enumerate() {
            // 1. Input RMSNorm
            let (mut xin, mut wf, mut y32, mut y16, mut bi, mut d_i, mut eps) = (
                self.residual_f32.ptr,
                ly.input_ln_f32.ptr,
                self.h_f32.ptr,
                self.h_f16.ptr,
                b as i32,
                d as i32,
                cfg.rms_norm_eps,
            );
            let mut rn_args = [
                &mut xin as *mut _ as *mut c_void,
                &mut wf as *mut _ as *mut c_void,
                &mut y32 as *mut _ as *mut c_void,
                &mut y16 as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_rmsnorm_f32_f16",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut rn_args,
            )?;

            // 2. Attention conv prepare (coeffs from h_f16, convolve side 0)
            rt.hipblaslt_gemm_f16(
                ly.attn_conv_proj_f16.ptr,
                self.h_f16.ptr,
                self.conv_coeffs_f32.ptr,
                b as i32,
                conv_out as i32,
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
            Self::run_grouped_conv(
                rt,
                self.h_f32.ptr,
                self.conv_coeffs_f32.ptr,
                ly.attn_conv_base_f32.ptr,
                0,
                self.h_conv_f16.ptr,
                b,
                cfg,
                0,
                stream,
            )?;

            // 3. Q, K, V projections
            for (w_ptr, out_ptr, out_dim) in [
                (ly.q_proj_f16.ptr, self.q_f32.ptr, q_dim),
                (ly.k_proj_f16.ptr, self.k_tmp_f32.ptr, kv_dim),
                (ly.v_proj_f16.ptr, self.v_tmp_f32.ptr, kv_dim),
            ] {
                rt.hipblaslt_gemm_f16(
                    w_ptr,
                    self.h_conv_f16.ptr,
                    out_ptr,
                    b as i32,
                    out_dim as i32,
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
            }

            // 4. QK RMSNorm + NeoX RoPE (do NOT store block K/V to ring)
            let (mut qp, mut kp, mut vp, mut qnw, mut knw, mut kr0, mut vr0) = (
                self.q_f32.ptr,
                self.k_tmp_f32.ptr,
                self.v_tmp_f32.ptr,
                ly.q_norm_f32.ptr,
                ly.k_norm_f32.ptr,
                0u64,
                0u64,
            );
            let (mut b_i, mut nq_i, mut nkv_i, mut hd_i, mut p0_i, mut swa_i, mut rth, mut eps_f) = (
                b as i32,
                cfg.num_attention_heads as i32,
                cfg.num_key_value_heads as i32,
                cfg.head_dim as i32,
                ctx_pos0 as i32,
                cfg.sliding_window as i32,
                cfg.rope_theta,
                cfg.rms_norm_eps,
            );
            let mut qkr_args = [
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut qnw as *mut _ as *mut c_void,
                &mut knw as *mut _ as *mut c_void,
                &mut kr0 as *mut _ as *mut c_void,
                &mut vr0 as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut nq_i as *mut _ as *mut c_void,
                &mut nkv_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut p0_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut rth as *mut _ as *mut c_void,
                &mut eps_f as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_qk_norm_rope_store_f32",
                (b as u32, (cfg.num_attention_heads + cfg.num_key_value_heads) as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut qkr_args,
            )?;

            // 5. Causal SWA GQA attention against cached ctx [0..ctx_pos0) + current block [ctx_pos0..ctx_pos0+B)
            let (mut kr, mut vr, mut ao32, mut ao16, mut ctx_i, mut sc) = (
                self.k_ring_f16[i].ptr,
                self.v_ring_f16[i].ptr,
                self.attn_out_f32.ptr,
                self.attn_out_f16.ptr,
                ctx_pos0 as i32,
                attn_scale,
            );
            let mut att_args = [
                &mut qp as *mut _ as *mut c_void,
                &mut kr as *mut _ as *mut c_void,
                &mut vr as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut ao32 as *mut _ as *mut c_void,
                &mut ao16 as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut ctx_i as *mut _ as *mut c_void,
                &mut swa_i as *mut _ as *mut c_void,
                &mut nq_i as *mut _ as *mut c_void,
                &mut nkv_i as *mut _ as *mut c_void,
                &mut hd_i as *mut _ as *mut c_void,
                &mut sc as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_swa_gqa_f32",
                (b as u32, cfg.num_attention_heads as u32, 1),
                (128, 1, 1),
                0,
                stream,
                &mut att_args,
            )?;

            // 6. o_proj + attention conv side 1 + residual add
            rt.hipblaslt_gemm_f16(
                ly.o_proj_f16.ptr,
                self.attn_out_f16.ptr,
                self.proj_out_f32.ptr,
                b as i32,
                d as i32,
                q_dim as i32,
                1,
                0,
                0,
                0,
                true,
                1.0,
                0.0,
                stream,
            )?;
            Self::run_grouped_conv(
                rt,
                self.proj_out_f32.ptr,
                self.conv_coeffs_f32.ptr,
                ly.attn_conv_base_f32.ptr,
                self.h_conv_f32.ptr,
                0,
                b,
                cfg,
                1,
                stream,
            )?;
            let (mut res_p, mut dl_p, mut tot_bd) =
                (self.residual_f32.ptr, self.h_conv_f32.ptr, (b * d) as i32);
            let mut ra_args = [
                &mut res_p as *mut _ as *mut c_void,
                &mut dl_p as *mut _ as *mut c_void,
                &mut tot_bd as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_residual_add_f32",
                ((tot_bd as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ra_args,
            )?;

            // 7. Post-attention RMSNorm + MLP conv prepare
            let (mut p_wf,) = (ly.post_attn_ln_f32.ptr,);
            let mut mrn_args = [
                &mut res_p as *mut _ as *mut c_void,
                &mut p_wf as *mut _ as *mut c_void,
                &mut y32 as *mut _ as *mut c_void,
                &mut y16 as *mut _ as *mut c_void,
                &mut bi as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_rmsnorm_f32_f16",
                (b as u32, 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut mrn_args,
            )?;
            rt.hipblaslt_gemm_f16(
                ly.mlp_conv_proj_f16.ptr,
                self.h_f16.ptr,
                self.conv_coeffs_f32.ptr,
                b as i32,
                conv_out as i32,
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
            Self::run_grouped_conv(
                rt,
                self.h_f32.ptr,
                self.conv_coeffs_f32.ptr,
                ly.mlp_conv_base_f32.ptr,
                0,
                self.h_conv_f16.ptr,
                b,
                cfg,
                0,
                stream,
            )?;

            // 8. Gate + Up -> SwiGLU -> Down -> MLP conv side 1 -> residual add
            rt.hipblaslt_gemm_f16(
                ly.gate_proj_f16.ptr,
                self.h_conv_f16.ptr,
                self.mlp_gate_f32.ptr,
                b as i32,
                inter as i32,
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
            rt.hipblaslt_gemm_f16(
                ly.up_proj_f16.ptr,
                self.h_conv_f16.ptr,
                self.mlp_up_f32.ptr,
                b as i32,
                inter as i32,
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
            let (mut gp, mut up, mut mp, mut tot_bi) = (
                self.mlp_gate_f32.ptr,
                self.mlp_up_f32.ptr,
                self.mlp_mid_f16.ptr,
                (b * inter) as i32,
            );
            let mut sw_args = [
                &mut gp as *mut _ as *mut c_void,
                &mut up as *mut _ as *mut c_void,
                &mut mp as *mut _ as *mut c_void,
                &mut tot_bi as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(
                "dflash_swiglu_f32_f16",
                ((tot_bi as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut sw_args,
            )?;
            rt.hipblaslt_gemm_f16(
                ly.down_proj_f16.ptr,
                self.mlp_mid_f16.ptr,
                self.proj_out_f32.ptr,
                b as i32,
                d as i32,
                inter as i32,
                1,
                0,
                0,
                0,
                true,
                1.0,
                0.0,
                stream,
            )?;
            Self::run_grouped_conv(
                rt,
                self.proj_out_f32.ptr,
                self.conv_coeffs_f32.ptr,
                ly.mlp_conv_base_f32.ptr,
                self.h_conv_f32.ptr,
                0,
                b,
                cfg,
                1,
                stream,
            )?;
            rt.launch_kernel(
                "dflash_residual_add_f32",
                ((tot_bd as u32).div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                &mut ra_args,
            )?;
        }

        // Final norm on proposal positions [1..B) -> out_pred_f32_ptr & self.pred_hidden_f16.
        let (mut fin_in, mut fnw, mut y32, mut y16, mut bp_i, mut d_i, mut eps) = (
            self.residual_f32.ptr + (d * 4) as u64,
            model.final_norm_f32.ptr,
            out_pred_f32_ptr,
            self.pred_hidden_f16.ptr,
            b_prop as i32,
            d as i32,
            cfg.rms_norm_eps,
        );
        let mut fn_args = [
            &mut fin_in as *mut _ as *mut c_void,
            &mut fnw as *mut _ as *mut c_void,
            &mut y32 as *mut _ as *mut c_void,
            &mut y16 as *mut _ as *mut c_void,
            &mut bp_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "dflash_rmsnorm_f32_f16",
            (b_prop as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut fn_args,
        )
    }

    /// Top-k=16 unary candidate extraction from target `logits_m[0..B_prop, V]` followed by
    /// the low-rank bilinear Markov `CandidateSelector` walk.
    pub fn select_candidates(
        &mut self,
        rt: &HipRuntime,
        model: &DFlash2Model,
        logits_m_ptr: u64,
        anchor_tok: u32,
        temperature: f32,
        rng_u: Option<&[f32]>,
        stream: HipStream,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>), String> {
        let cfg = &model.cfg;
        let b_prop = cfg.block_size - 1;
        let top_k = cfg.selector_top_k;
        let rank = cfg.selector_rank;
        let n_chunks = model.n_chunks;

        let (mut lp, mut pvp, mut pip, mut vs_i, mut nch_i, mut tk_i) = (
            logits_m_ptr,
            self.topk_part_vals.ptr,
            self.topk_part_ids.ptr,
            cfg.vocab_size as i32,
            n_chunks as i32,
            top_k as i32,
        );
        let mut s1_args = [
            &mut lp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut vs_i as *mut _ as *mut c_void,
            &mut nch_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "dflash_topk16_stage1_f32",
            (n_chunks as u32, b_prop as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut s1_args,
        )?;

        let (mut cv_p, mut ci_p, mut omul, mut scap) = (
            self.cand_vals.ptr,
            self.cand_ids_uma.dev_ptr(),
            cfg.output_multiplier,
            cfg.final_logit_softcapping.unwrap_or(0.0),
        );
        let mut s2_args = [
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut cv_p as *mut _ as *mut c_void,
            &mut ci_p as *mut _ as *mut c_void,
            &mut nch_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut omul as *mut _ as *mut c_void,
            &mut scap as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "dflash_topk16_stage2_f32",
            (b_prop as u32, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut s2_args,
        )?;

        rt.hipblaslt_gemm_f16(
            model.selector_hidden_proj_f16.ptr,
            self.pred_hidden_f16.ptr,
            self.h_sel_f32.ptr,
            b_prop as i32,
            rank as i32,
            cfg.hidden_size as i32,
            1,
            0,
            0,
            0,
            true,
            1.0,
            0.0,
            stream,
        )?;

        let sampled = temperature > 0.0;
        let rng_ptr = if sampled {
            let dst = unsafe { std::slice::from_raw_parts_mut(self.rng_u_uma.host_ptr() as *mut f32, b_prop) };
            if let Some(u) = rng_u {
                for i in 0..b_prop {
                    dst[i] = u.get(i).copied().unwrap_or(0.5).clamp(1e-7, 1.0 - 1e-7);
                }
            } else {
                dst.fill(0.5);
            }
            self.rng_u_uma.dev_ptr()
        } else {
            0u64
        };

        let (
            mut hp,
            mut pcb,
            mut scb,
            mut rngp,
            mut anc_i,
            mut bp_i,
            mut rk_i,
            mut temp_f,
            mut opr_p,
            mut oid_p,
        ) = (
            self.h_sel_f32.ptr,
            model.selector_pred_cb_f16.ptr,
            model.selector_succ_cb_f16.ptr,
            rng_ptr,
            anchor_tok as i32,
            b_prop as i32,
            rank as i32,
            if sampled { temperature } else { 0.0 },
            if sampled { self.out_probs_uma.dev_ptr() } else { 0u64 },
            self.out_ids_uma.dev_ptr(),
        );
        let mut sel_args = [
            &mut cv_p as *mut _ as *mut c_void,
            &mut ci_p as *mut _ as *mut c_void,
            &mut hp as *mut _ as *mut c_void,
            &mut pcb as *mut _ as *mut c_void,
            &mut scb as *mut _ as *mut c_void,
            &mut rngp as *mut _ as *mut c_void,
            &mut anc_i as *mut _ as *mut c_void,
            &mut bp_i as *mut _ as *mut c_void,
            &mut tk_i as *mut _ as *mut c_void,
            &mut rk_i as *mut _ as *mut c_void,
            &mut temp_f as *mut _ as *mut c_void,
            &mut opr_p as *mut _ as *mut c_void,
            &mut oid_p as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "dflash_candidate_select_f32",
            (1, 1, 1),
            (256, 1, 1),
            0,
            stream,
            &mut sel_args,
        )?;
        rt.sync_stream_fast()?;

        let out_ids_sl =
            unsafe { std::slice::from_raw_parts(self.out_ids_uma.host_ptr() as *const i32, b_prop) };
        let tokens: Vec<u32> = out_ids_sl.iter().map(|&id| id as u32).collect();

        let q_probs = if sampled {
            let cids =
                unsafe { std::slice::from_raw_parts(self.cand_ids_uma.host_ptr() as *const i32, b_prop * top_k) };
            let cprobs =
                unsafe { std::slice::from_raw_parts(self.out_probs_uma.host_ptr() as *const f32, b_prop * top_k) };
            (0..b_prop)
                .map(|p| {
                    (0..top_k)
                        .map(|k| (cids[p * top_k + k] as u32, cprobs[p * top_k + k]))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok((tokens, q_probs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_radixark_qwen4_dflash2_config() {
        let json = r#"{
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 5,
            "intermediate_size": 6144,
            "rms_norm_eps": 1e-06,
            "use_gemma_norm": false,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "rope_parameters": { "rope_theta": 10000000 },
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "output_multiplier": 1.0,
                "final_logit_softcapping": null
            },
            "architectures": ["DFlash2DraftModel"]
        }"#;
        let cfg = DFlash2Config::from_json_str(json).expect("config parsed");
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 248077);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert_eq!(cfg.rope_theta, 10_000_000.0);
    }

    #[test]
    fn tap_mode_matches_expected_positions() {
        let ids = [19, 23, 27, 31, 35];
        assert_eq!(DFlashTapMode::Mean.match_tap(&ids, 19, true), Some(0));
        assert_eq!(DFlashTapMode::Mean.match_tap(&ids, 19, false), None);
        assert_eq!(DFlashTapMode::MeanPrev.match_tap(&ids, 18, true), Some(0));
        assert_eq!(DFlashTapMode::HcMix.match_tap(&ids, 19, false), Some(0));
        assert_eq!(DFlashTapMode::HcMixNext.match_tap(&ids, 20, false), Some(0));
    }

    #[test]
    fn detects_dflash2_directory_shape() {
        let dir = std::env::temp_dir().join(format!("barekrnl_df2_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":5,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"vocab_size":248320,"architectures":["DFlash2DraftModel"]}"#,
        )
        .unwrap();
        assert!(is_dflash2_dir(&dir));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
