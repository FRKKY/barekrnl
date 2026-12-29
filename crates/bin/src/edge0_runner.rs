use crate::qwen4_runner::{AttnState, GdnLayerState, QsaLayerState};
use barekrnl_amd::{HipDevBuf, HipRuntime};
use barekrnl_core::formats::gguf::{GgmlType, GgufFile, GgufTensorInfo};
use barekrnl_core::formats::ple::PleFp8GgufTable;
use barekrnl_core::formats::strata::{StrataExpertLayer, StrataPack};
use barekrnl_core::mem::uma::UmaSlab;
use barekrnl_core::traits::{QuantFormat, UnifiedBuffer};
use half::{bf16, f16};
use std::fs::File;
use std::os::raw::c_void;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn read_exact_at_chunked(file: &File, dst: *mut u8, file_off: u64, len: usize) -> Result<(), String> {
    if len == 0 {
        return Ok(());
    }
    let n_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16)
        .min(len.div_ceil(4 * 1024 * 1024).max(1));
    let chunk_size = len.div_ceil(n_workers);
    let dst_addr = dst as usize;
    std::thread::scope(|scope| -> Result<(), String> {
        let mut handles = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            let off = w * chunk_size;
            if off >= len {
                break;
            }
            let cur_len = (len - off).min(chunk_size);
            handles.push(scope.spawn(move || -> Result<(), String> {
                let slice = unsafe { std::slice::from_raw_parts_mut((dst_addr + off) as *mut u8, cur_len) };
                file.read_exact_at(slice, file_off + off as u64)
                    .map_err(|e| format!("pread off={} len={cur_len}: {e}", file_off + off as u64))
            }));
        }
        for h in handles {
            h.join().map_err(|_| "pread worker panicked".to_string())??;
        }
        Ok(())
    })
}

fn read_tensor_bytes(file: &File, info: &GgufTensorInfo) -> Result<Vec<u8>, String> {
    // A damaged header can claim any size; check before allocating it.
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    if info.data_offset.checked_add(info.byte_len as u64).is_none_or(|end| end > len) {
        return Err(format!("tensor {} ends past the file", info.name));
    }
    let mut buf = vec![0u8; info.byte_len];
    file.read_exact_at(&mut buf, info.data_offset)
        .map_err(|e| format!("read tensor {}: {e}", info.name))?;
    Ok(buf)
}

fn upload_f32_bytes(rt: &HipRuntime, file: &File, info: &GgufTensorInfo, delta_sub_one: bool) -> Result<HipDevBuf, String> {
    let raw = read_tensor_bytes(file, info)?;
    let n = info.dims.iter().product::<usize>();
    let mut vals = Vec::with_capacity(n);
    match info.ggml_type {
        GgmlType::F32 => {
            for c in raw.chunks_exact(4) {
                let mut v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if delta_sub_one {
                    v -= 1.0;
                }
                vals.push(v);
            }
        }
        GgmlType::BF16 => {
            for c in raw.chunks_exact(2) {
                let mut v = bf16::from_le_bytes([c[0], c[1]]).to_f32();
                if delta_sub_one {
                    v -= 1.0;
                }
                vals.push(v);
            }
        }
        GgmlType::F16 => {
            for c in raw.chunks_exact(2) {
                let mut v = f16::from_le_bytes([c[0], c[1]]).to_f32();
                if delta_sub_one {
                    v -= 1.0;
                }
                vals.push(v);
            }
        }
        other => return Err(format!("upload_f32 unsupported type {other:?} for {}", info.name)),
    }
    let dev = HipDevBuf::alloc(rt.api.clone(), vals.len() * 4)?;
    let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
    dev.upload(bytes)?;
    Ok(dev)
}

fn upload_bf16_bytes(rt: &HipRuntime, file: &File, info: &GgufTensorInfo, delta_sub_one: bool) -> Result<HipDevBuf, String> {
    let raw = read_tensor_bytes(file, info)?;
    let n = info.dims.iter().product::<usize>();
    let mut out = Vec::with_capacity(n * 2);
    match info.ggml_type {
        GgmlType::BF16 if !delta_sub_one => {
            let dev = HipDevBuf::alloc(rt.api.clone(), raw.len())?;
            dev.upload(&raw)?;
            return Ok(dev);
        }
        GgmlType::BF16 => {
            for c in raw.chunks_exact(2) {
                let v = bf16::from_le_bytes([c[0], c[1]]).to_f32() - 1.0;
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        GgmlType::F32 => {
            for c in raw.chunks_exact(4) {
                let mut v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if delta_sub_one {
                    v -= 1.0;
                }
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        other => return Err(format!("upload_bf16 unsupported type {other:?} for {}", info.name)),
    }
    let dev = HipDevBuf::alloc(rt.api.clone(), out.len())?;
    dev.upload(&out)?;
    Ok(dev)
}

fn upload_ssm_a_as_alog_bf16(rt: &HipRuntime, file: &File, info: &GgufTensorInfo) -> Result<HipDevBuf, String> {
    let raw = read_tensor_bytes(file, info)?;
    let n = info.dims.iter().product::<usize>();
    let mut out = Vec::with_capacity(n * 2);
    let to_alog = |v: f32| -> u16 {
        let val = if v < 0.0 { (-v).max(1e-30_f32).ln() } else { v };
        bf16::from_f32(val).to_bits()
    };
    match info.ggml_type {
        GgmlType::F32 => {
            for c in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                out.extend_from_slice(&to_alog(v).to_le_bytes());
            }
        }
        GgmlType::BF16 => {
            for c in raw.chunks_exact(2) {
                let v = bf16::from_le_bytes([c[0], c[1]]).to_f32();
                out.extend_from_slice(&to_alog(v).to_le_bytes());
            }
        }
        GgmlType::F16 => {
            for c in raw.chunks_exact(2) {
                let v = f16::from_le_bytes([c[0], c[1]]).to_f32();
                out.extend_from_slice(&to_alog(v).to_le_bytes());
            }
        }
        other => return Err(format!("upload_ssm_a unsupported type {other:?} for {}", info.name)),
    }
    let dev = HipDevBuf::alloc(rt.api.clone(), out.len())?;
    dev.upload(&out)?;
    Ok(dev)
}

fn upload_f16_bytes(rt: &HipRuntime, file: &File, info: &GgufTensorInfo, delta_sub_one: bool) -> Result<HipDevBuf, String> {
    let raw = read_tensor_bytes(file, info)?;
    let n = info.dims.iter().product::<usize>();
    let mut out = Vec::with_capacity(n * 2);
    match info.ggml_type {
        GgmlType::F16 if !delta_sub_one => {
            let dev = HipDevBuf::alloc(rt.api.clone(), raw.len())?;
            dev.upload(&raw)?;
            return Ok(dev);
        }
        GgmlType::F16 => {
            for c in raw.chunks_exact(2) {
                let v = f16::from_le_bytes([c[0], c[1]]).to_f32() - 1.0;
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
        GgmlType::F32 => {
            for c in raw.chunks_exact(4) {
                let mut v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if delta_sub_one {
                    v -= 1.0;
                }
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
        other => return Err(format!("upload_f16 unsupported type {other:?} for {}", info.name)),
    }
    let dev = HipDevBuf::alloc(rt.api.clone(), out.len())?;
    dev.upload(&out)?;
    Ok(dev)
}

/// The loader multiplies these together; the limits keep every product inside 64 bits.
fn check_sizes(c: &Edge0Cfg) -> Result<(), String> {
    let small = [
        c.hidden_size, c.hc_count, c.hc_lowrank, c.num_attention_heads, c.num_key_value_heads, c.head_dim,
        c.top_k, c.expert_inter, c.shared_inter, c.latent_dim, c.linear_k_heads, c.linear_v_heads,
        c.linear_dk, c.linear_dv, c.indexer_n_heads, c.indexer_head_dim,
    ];
    if small.iter().any(|&v| v == 0 || v > 1 << 16)
        || c.num_hidden_layers > 1024
        || c.latent_groups > 4096
        || c.num_experts.max(c.vocab_size) > 1 << 22
        || c.indexer_budget.max(c.max_position_embeddings) > 1 << 24
    {
        return Err("the model's sizes are zero or implausibly large".into());
    }
    // Fixed scratch arrays inside the kernels: `s_logits`, `s_top_id`, `s_vec`, `s_q`, `s_k`.
    if c.num_experts > 1024
        || c.top_k > 32.min(c.num_experts)
        || c.head_dim > 256
        || c.indexer_n_heads > 4
        || c.indexer_head_dim > 128
        || c.rotary_dim > c.head_dim.min(c.indexer_head_dim)
        || c.linear_dk.max(c.linear_dv) > 128
        || !c.hidden_size.is_multiple_of(32)
        || !c.latent_dim.is_multiple_of(32)
    {
        return Err("the model is larger than the kernels' scratch memory".into());
    }
    Ok(())
}

/// A weight reads `dims[0]` values and writes `dims[1]`; both must fit their buffers,
/// and its type must be one the kernel reads at its real size.
fn check_weight(info: &GgufTensorInfo, max_in: usize, max_out: usize) -> Result<(), String> {
    use GgmlType::*;
    if !matches!(info.ggml_type, F32 | F16 | BF16 | Q8_0 | Q8_1 | Q8_K | Q6_K | Q4_K | IQ4_XS | IQ4_NL | MXFP4 | NVFP4) {
        return Err(format!("tensor {}: type {:?} is not supported", info.name, info.ggml_type));
    }
    let (into, out) = (info.dims.first().copied().unwrap_or(0), info.dims.get(1).copied().unwrap_or(1));
    if into > max_in || out > max_out {
        return Err(format!("tensor {} is {into}x{out}, larger than its buffers ({max_in}x{max_out})", info.name));
    }
    Ok(())
}

/// An uploaded tensor the kernels read `need` values from.
fn tensor<'a>(gguf: &'a GgufFile, name: &str, need: usize) -> Result<&'a GgufTensorInfo, String> {
    let info = gguf.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
    if info.dims.iter().product::<usize>() < need {
        return Err(format!("tensor {name} has fewer than {need} values"));
    }
    Ok(info)
}

#[derive(Clone, Copy)]
pub struct Edge0Cfg {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f32,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_inter: usize,
    pub shared_inter: usize,
    pub latent_dim: usize,
    pub latent_groups: usize,
    pub linear_k_heads: usize,
    pub linear_v_heads: usize,
    pub linear_dk: usize,
    pub linear_dv: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub eos_token_id: u32,
    pub full_attn_interval: usize,
}

#[derive(Clone, Copy)]
struct GgufWeightRef {
    ptr: u64,
    fmt: QuantFormat,
    in_dim: usize,
    out_dim: usize,
}

struct Edge0Hc {
    norm_f32: HipDevBuf,
    down: GgufWeightRef,
    inject: GgufWeightRef,
    up: GgufWeightRef,
}

enum Edge0Attn {
    Gdn {
        qkv_proj: GgufWeightRef,
        z_proj: GgufWeightRef,
        out_proj: GgufWeightRef,
        alpha_proj: GgufWeightRef,
        beta_proj: GgufWeightRef,
        conv1d_bf16: HipDevBuf,
        a_log_bf16: HipDevBuf,
        dt_bias_bf16: HipDevBuf,
        norm_bf16: HipDevBuf,
    },
    Qsa {
        q_proj: GgufWeightRef,
        k_proj: GgufWeightRef,
        v_proj: GgufWeightRef,
        o_proj: GgufWeightRef,
        idx_q_proj: GgufWeightRef,
        idx_k_proj: GgufWeightRef,
        q_norm_bf16: HipDevBuf,
        k_norm_bf16: HipDevBuf,
        idx_q_norm_bf16: HipDevBuf,
        idx_k_norm_bf16: HipDevBuf,
    },
}

struct Edge0Ple {
    target_layer: usize,
    eos_token_id: u32,
    table: PleFp8GgufTable,
    key_proj: GgufWeightRef,
    value_proj: GgufWeightRef,
    conv1d_f16: HipDevBuf,
    norm_conv_f16: HipDevBuf,
    norm_key_f16: HipDevBuf,
    norm_query_f16: HipDevBuf,
}

struct Edge0Layer {
    attn_hc: Edge0Hc,
    ffn_hc: Edge0Hc,
    attn: Edge0Attn,
    router_w: GgufWeightRef,
    shared_gate_inp: GgufWeightRef,
    shared_gate: GgufWeightRef,
    shared_up: GgufWeightRef,
    shared_down: GgufWeightRef,
    expert_slab: UmaSlab,
    expert_meta: StrataExpertLayer,
    d_q8_ptr: u64,
    u_q8_ptr: u64,
    labels_dev: HipDevBuf,
}

pub struct Edge0Model {
    pub rt: Arc<HipRuntime>,
    pub cfg: Edge0Cfg,
    pub pack: StrataPack,
    pub max_context: usize,
    _skeleton_slab: UmaSlab,
    _latent_slab: UmaSlab,
    token_embd_raw: Vec<u8>,
    final_hc: Edge0Hc,
    lm_head: GgufWeightRef,
    ple: Option<Edge0Ple>,
    layers: Vec<Edge0Layer>,
}

impl Edge0Model {
    pub fn load(rt: Arc<HipRuntime>, model_dir: &Path) -> Result<Self, String> {
        let t0 = Instant::now();
        let pack = StrataPack::open(model_dir)?;
        if pack.latent_fmt != 8 {
            return Err(format!(
                "Edge0 loader currently requires latent_dense_q8.bin (got fmt={})",
                pack.latent_fmt
            ));
        }
        let gguf = GgufFile::open(&pack.skeleton_gguf_path)?;
        let sk_file = File::open(&pack.skeleton_gguf_path)
            .map_err(|e| format!("open {}: {e}", pack.skeleton_gguf_path.display()))?;
        let sk_len = sk_file.metadata().map_err(|e| e.to_string())?.len() as usize;
        let data_start = gguf.data_start as usize;
        let payload_len = sk_len.saturating_sub(data_start);
        eprintln!(
            "[edge0] loading {} skeleton={:.2}GiB latent={:.2}GiB experts={:.2}GiB",
            pack.meta.display_name,
            payload_len as f64 / (1024.0 * 1024.0 * 1024.0),
            std::fs::metadata(&pack.latent_dense_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0),
            std::fs::metadata(&pack.experts_bin_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let md_u = |k: &str, dft: usize| -> usize {
            gguf.metadata.get(k).and_then(|v| v.as_usize()).unwrap_or(dft)
        };
        let md_f = |k: &str, dft: f32| -> f32 {
            gguf.metadata.get(k).and_then(|v| v.as_f32()).unwrap_or(dft)
        };
        let mut eos = md_u("tokenizer.ggml.eos_token_id", 248044) as u32;
        if let Some(p_eos) = gguf.metadata.get("qwen4exp.ple.eos_token_id").and_then(|v| v.as_usize()) {
            eos = p_eos as u32;
        }
        let embd_info = gguf.tensors.get("token_embd.weight").ok_or("missing token_embd.weight")?;
        let vocab_size = embd_info.dims.get(1).copied().unwrap_or(248320);

        let cfg = Edge0Cfg {
            hidden_size: md_u("qwen4exp.embedding_length", 2560),
            hc_count: md_u("qwen4exp.hyper_connection.count", 4),
            hc_lowrank: md_u("qwen4exp.hyper_connection.low_rank", 320),
            num_hidden_layers: md_u("qwen4exp.block_count", 48),
            num_attention_heads: md_u("qwen4exp.attention.head_count", 24),
            num_key_value_heads: md_u("qwen4exp.attention.head_count_kv", 2),
            head_dim: md_u("qwen4exp.attention.key_length", 256),
            rotary_dim: md_u("qwen4exp.rope.dimension_count", 64),
            rope_theta: gguf.metadata.get("qwen4exp.rope.freq_base").and_then(|v| v.as_f32()).unwrap_or(10_000_000.0) as f64,
            rms_norm_eps: md_f("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
            num_experts: md_u("qwen4exp.expert_count", 512),
            top_k: md_u("qwen4exp.expert_used_count", 10),
            expert_inter: md_u("qwen4exp.expert_feed_forward_length", 640),
            shared_inter: md_u("qwen4exp.expert_shared_feed_forward_length", 640),
            latent_dim: pack.latent_dim,
            latent_groups: pack.latent_groups,
            linear_k_heads: md_u("qwen4exp.ssm.group_count", 16),
            linear_v_heads: md_u("qwen4exp.ssm.time_step_rank", 48),
            linear_dk: md_u("qwen4exp.ssm.state_size", 128),
            linear_dv: md_u("qwen4exp.ssm.state_size", 128),
            indexer_n_heads: md_u("qwen4exp.attention.indexer.head_count", 4),
            indexer_kv_heads: 1,
            indexer_head_dim: md_u("qwen4exp.attention.indexer.key_length", 128),
            indexer_budget: md_u("qwen4exp.attention.indexer.top_k", 2048),
            indexer_compress_ratio: 4,
            vocab_size,
            max_position_embeddings: md_u("qwen4exp.context_length", 262144),
            eos_token_id: eos,
            full_attn_interval: md_u("qwen4exp.full_attention_interval", 4),
        };
        check_sizes(&cfg)?;
        // What each buffer in `Edge0Session::new` holds, in values.
        let (d, s, low) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        let (z, q_out) = (cfg.linear_v_heads * cfg.linear_dv, cfg.num_attention_heads * cfg.head_dim);
        let qkv = 2 * cfg.linear_k_heads * cfg.linear_dk + z;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let idx = cfg.indexer_head_dim;
        let idx_qk = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * idx;

        let skeleton_slab = rt.alloc_registered_host_slab(payload_len)?;
        read_exact_at_chunked(&sk_file, skeleton_slab.host_ptr(), data_start as u64, payload_len)?;
        let token_embd_raw = read_tensor_bytes(&sk_file, embd_info)?;
        let sk_dev_base = skeleton_slab.dev_ptr();

        let weight_ref = |name: &str, max_in: usize, max_out: usize| -> Result<GgufWeightRef, String> {
            let info = gguf.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
            let rel = (info.data_offset as usize).checked_sub(data_start)
                .ok_or_else(|| format!("tensor {name} before data_start"))?;
            if rel.checked_add(info.byte_len).is_none_or(|end| end > payload_len) {
                return Err(format!("tensor {name} ends past the file"));
            }
            let in_dim = *info.dims.first().ok_or("dim0 missing")?;
            let out_dim = info.dims.get(1).copied().unwrap_or(1);
            check_weight(info, max_in, max_out)?;
            Ok(GgufWeightRef {
                ptr: sk_dev_base + rel as u64,
                fmt: info.ggml_type.to_quant_format(),
                in_dim,
                out_dim,
            })
        };

        let load_hc = |prefix: &str, has_inject: bool| -> Result<Edge0Hc, String> {
            let norm_f32 = upload_f32_bytes(&rt, &sk_file, tensor(&gguf, &format!("{prefix}_norm.weight"), s * d)?, false)?;
            let down = weight_ref(&format!("{prefix}_down.weight"), s * d, low)?;
            let up = weight_ref(&format!("{prefix}_up.weight"), low, s * d)?;
            let inject = if has_inject {
                weight_ref(&format!("{prefix}_inject.weight"), s * d, s)?
            } else {
                down
            };
            Ok(Edge0Hc {
                norm_f32,
                down,
                inject,
                up,
            })
        };

        let final_hc = load_hc("output_hc", false)?;
        let lm_head = weight_ref("output.weight", d, cfg.vocab_size)?;

        let ple = if let Some(ref ple_path) = pack.ple_gguf_path {
            let tbl = PleFp8GgufTable::open(ple_path, &gguf)?;
            let target_layer = gguf
                .metadata
                .get("qwen4exp.ple.layers")
                .and_then(|v| match v {
                    barekrnl_core::formats::gguf::GgufValue::Array(a) => a.first().and_then(|x| x.as_usize()),
                    _ => None,
                })
                .unwrap_or(1);
            let pfx = format!("blk.{target_layer}.ple");
            let conv_i = tensor(&gguf, &format!("{pfx}_conv1d.weight"), 4 * s * d)?;
            let nc_i = tensor(&gguf, &format!("{pfx}_norm_conv.weight"), s * d)?;
            let nk_i = tensor(&gguf, &format!("{pfx}_norm_key.weight"), s * d)?;
            let nq_i = tensor(&gguf, &format!("{pfx}_norm_query.weight"), s * d)?;
            let ple_eos = md_u("qwen4exp.ple.eos_token_id", 248044) as u32;
            Some(Edge0Ple {
                target_layer,
                eos_token_id: ple_eos,
                table: tbl,
                key_proj: weight_ref(&format!("{pfx}_key.weight"), d, s * d)?,
                value_proj: weight_ref(&format!("{pfx}_value.weight"), d, d)?,
                conv1d_f16: upload_f16_bytes(&rt, &sk_file, conv_i, false)?,
                norm_conv_f16: upload_f16_bytes(&rt, &sk_file, nc_i, true)?,
                norm_key_f16: upload_f16_bytes(&rt, &sk_file, nk_i, true)?,
                norm_query_f16: upload_f16_bytes(&rt, &sk_file, nq_i, true)?,
            })
        } else {
            None
        };

        let lat_file = File::open(&pack.latent_dense_path)
            .map_err(|e| format!("open {}: {e}", pack.latent_dense_path.display()))?;
        let lat_len = lat_file.metadata().map_err(|e| e.to_string())?.len() as usize;
        let latent_slab = rt.alloc_registered_host_slab(lat_len)?;
        read_exact_at_chunked(&lat_file, latent_slab.host_ptr(), 0, lat_len)?;
        let lat_dev_base = latent_slab.dev_ptr();

        let d_layer_bytes = (cfg.latent_groups * cfg.latent_dim) * (cfg.hidden_size / 32) * 34;
        let u_layer_bytes = (cfg.latent_groups * cfg.hidden_size) * (cfg.latent_dim / 32) * 34;
        let per_layer_lat = d_layer_bytes + u_layer_bytes;
        if lat_len < cfg.num_hidden_layers * per_layer_lat {
            return Err(format!(
                "latent_dense_q8.bin size {lat_len} < expected {}",
                cfg.num_hidden_layers * per_layer_lat
            ));
        }

        let exp_file = File::open(&pack.experts_bin_path)
            .map_err(|e| format!("open {}: {e}", pack.experts_bin_path.display()))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("blk.{l}");
            let attn_hc = load_hc(&format!("{pfx}.hc_attn"), true)?;
            let ffn_hc = load_hc(&format!("{pfx}.hc_ffn"), true)?;
            let is_qsa = cfg.full_attn_interval > 0 && (l % cfg.full_attn_interval) == (cfg.full_attn_interval - 1);
            let attn = if is_qsa {
                Edge0Attn::Qsa {
                    q_proj: weight_ref(&format!("{pfx}.attn_q.weight"), d, 2 * q_out)?,
                    k_proj: weight_ref(&format!("{pfx}.attn_k.weight"), d, kv)?,
                    v_proj: weight_ref(&format!("{pfx}.attn_v.weight"), d, kv)?,
                    o_proj: weight_ref(&format!("{pfx}.attn_output.weight"), z.max(q_out), d)?,
                    idx_q_proj: weight_ref(&format!("{pfx}.indexer.q_proj.weight"), d, idx_qk)?,
                    idx_k_proj: weight_ref(&format!("{pfx}.indexer.k_proj.weight"), d, idx_qk - cfg.indexer_n_heads * idx)?,
                    q_norm_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.attn_q_norm.weight"), cfg.head_dim)?, true)?,
                    k_norm_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.attn_k_norm.weight"), cfg.head_dim)?, true)?,
                    idx_q_norm_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.indexer.q_norm.weight"), idx)?, true)?,
                    idx_k_norm_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.indexer.k_norm.weight"), idx)?, true)?,
                }
            } else {
                let qkv_proj = weight_ref(&format!("{pfx}.attn_qkv.weight"), d, qkv)?;
                Edge0Attn::Gdn {
                    qkv_proj,
                    z_proj: weight_ref(&format!("{pfx}.attn_gate.weight"), d, z)?,
                    out_proj: weight_ref(&format!("{pfx}.ssm_out.weight"), z.max(q_out), d)?,
                    alpha_proj: weight_ref(&format!("{pfx}.ssm_alpha.weight"), d, cfg.linear_v_heads)?,
                    beta_proj: weight_ref(&format!("{pfx}.ssm_beta.weight"), d, cfg.linear_v_heads)?,
                    conv1d_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.ssm_conv1d.weight"), 4 * qkv_proj.out_dim)?, false)?,
                    a_log_bf16: upload_ssm_a_as_alog_bf16(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.ssm_a"), cfg.linear_v_heads)?)?,
                    dt_bias_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.ssm_dt.bias"), cfg.linear_v_heads)?, false)?,
                    norm_bf16: upload_bf16_bytes(&rt, &sk_file, tensor(&gguf, &format!("{pfx}.ssm_norm.weight"), cfg.linear_dv)?, false)?,
                }
            };

            let expert_meta = *pack
                .expert_layers
                .get(l)
                .ok_or_else(|| format!("missing native_experts layer {l}"))?;
            // The kernel reads three matrices and three f32 scales from each blob.
            let needed = cfg
                .expert_inter
                .checked_mul(cfg.latent_dim)
                .and_then(|n| (n / 64 * 36).checked_mul(3)?.checked_add(12));
            if needed.is_none_or(|n| expert_meta.blob_bytes < n) {
                return Err(format!("layer {l}: expert blobs of {} bytes are too short", expert_meta.blob_bytes));
            }
            let layer_exp_bytes = cfg
                .num_experts
                .checked_mul(expert_meta.blob_bytes)
                .ok_or("expert table size overflows")?;
            let expert_slab = rt.alloc_registered_host_slab(layer_exp_bytes)?;
            read_exact_at_chunked(&exp_file, expert_slab.host_ptr(), expert_meta.offset, layer_exp_bytes)?;

            let lbl_start = l * cfg.num_experts;
            let lbl_slice: Vec<i32> = pack
                .labels
                .get(lbl_start..lbl_start + cfg.num_experts)
                .ok_or("labels.bin is too short")?
                .iter()
                .map(|&g| g.max(0))
                .collect();
            let labels_dev = HipDevBuf::alloc(rt.api.clone(), lbl_slice.len() * 4)?;
            let lbl_bytes = unsafe { std::slice::from_raw_parts(lbl_slice.as_ptr() as *const u8, lbl_slice.len() * 4) };
            labels_dev.upload(lbl_bytes)?;

            let d_q8_ptr = lat_dev_base + (l * per_layer_lat) as u64;
            let u_q8_ptr = d_q8_ptr + d_layer_bytes as u64;
            layers.push(Edge0Layer {
                attn_hc,
                ffn_hc,
                attn,
                router_w: weight_ref(&format!("{pfx}.ffn_gate_inp.weight"), d, cfg.num_experts)?,
                shared_gate_inp: weight_ref(&format!("{pfx}.ffn_gate_inp_shexp.weight"), d, 1)?,
                shared_gate: weight_ref(&format!("{pfx}.ffn_gate_shexp.weight"), d, cfg.shared_inter)?,
                shared_up: weight_ref(&format!("{pfx}.ffn_up_shexp.weight"), d, cfg.shared_inter)?,
                shared_down: weight_ref(&format!("{pfx}.ffn_down_shexp.weight"), cfg.shared_inter, d)?,
                expert_slab,
                expert_meta,
                d_q8_ptr,
                u_q8_ptr,
                labels_dev,
            });
        }
        eprintln!(
            "[edge0] model loaded cleanly in {:.2}s ({} layers, {} experts/layer, latent={})",
            t0.elapsed().as_secs_f64(),
            cfg.num_hidden_layers,
            cfg.num_experts,
            cfg.latent_dim
        );
        Ok(Self {
            rt,
            cfg,
            pack,
            max_context: cfg.max_position_embeddings,
            _skeleton_slab: skeleton_slab,
            _latent_slab: latent_slab,
            token_embd_raw,
            final_hc,
            lm_head,
            ple,
            layers,
        })
    }

    pub(crate) fn embed_row_f32(&self, tok: u32, out: &mut [f32]) {
        let d = self.cfg.hidden_size;
        let row_blocks = d / 32;
        let row_bytes = row_blocks * 34;
        let t = (tok as usize).min(self.cfg.vocab_size.saturating_sub(1));
        let src = &self.token_embd_raw[t * row_bytes..(t + 1) * row_bytes];
        for b in 0..row_blocks {
            let blk = &src[b * 34..(b + 1) * 34];
            let d_sc = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dst = &mut out[b * 32..(b + 1) * 32];
            for j in 0..32 {
                dst[j] = (blk[2 + j] as i8 as f32) * d_sc;
            }
        }
    }
}

pub struct Edge0Slot {
    pub(crate) h_buf: HipDevBuf,
    pub(crate) ple_hist: HipDevBuf,
    pub(crate) attn_states: Vec<AttnState>,
    pub(crate) pos: usize,
    pub(crate) token_history: Vec<u32>,
}

impl Edge0Slot {
    pub fn alloc(model: &Edge0Model, max_seq: usize) -> Result<Self, String> {
        let cfg = &model.cfg;
        let api = &model.rt.api;
        let h_buf = HipDevBuf::alloc(api.clone(), cfg.hc_count * cfg.hidden_size * 4)?;
        h_buf.zero()?;
        let ple_hist = HipDevBuf::alloc(api.clone(), 9 * cfg.hc_count * cfg.hidden_size * 4)?;
        ple_hist.zero()?;
        let mut attn_states = Vec::with_capacity(cfg.num_hidden_layers);
        let qkv_dim = 2 * cfg.linear_k_heads * cfg.linear_dk + cfg.linear_v_heads * cfg.linear_dv;
        for layer in &model.layers {
            match &layer.attn {
                Edge0Attn::Gdn { .. } => {
                    let conv_hist = HipDevBuf::alloc(api.clone(), 3 * qkv_dim * 4)?;
                    let state = HipDevBuf::alloc(api.clone(), cfg.linear_v_heads * cfg.linear_dk * cfg.linear_dv * 4)?;
                    conv_hist.zero()?;
                    state.zero()?;
                    attn_states.push(AttnState::Gdn(GdnLayerState { conv_hist, state }));
                }
                Edge0Attn::Qsa { .. } => {
                    let cr = cfg.indexer_compress_ratio.max(1);
                    let kv_ele = max_seq * cfg.num_key_value_heads * cfg.head_dim;
                    let k_cache = HipDevBuf::alloc(api.clone(), kv_ele * 4)?;
                    let v_cache = HipDevBuf::alloc(api.clone(), kv_ele * 4)?;
                    let idx_k_raw = HipDevBuf::alloc(api.clone(), max_seq * cfg.indexer_head_dim * 4)?;
                    let max_blocks = max_seq.div_ceil(cr);
                    let idx_k_pool = HipDevBuf::alloc(api.clone(), max_blocks * cfg.indexer_head_dim * 4)?;
                    let idx_scores = HipDevBuf::alloc(api.clone(), max_blocks * 4)?;
                    let sel_positions = HipDevBuf::alloc(api.clone(), 16 * (cfg.indexer_budget + cr + 8) * 4)?;
                    let sel_lens = HipDevBuf::alloc(api.clone(), 16 * 4)?;
                    attn_states.push(AttnState::Qsa(Box::new(QsaLayerState {
                        k_cache,
                        v_cache,
                        idx_k_raw,
                        idx_k_pool,
                        idx_scores,
                        sel_positions,
                        sel_lens,
                        capacity: max_seq,
                        qsa_kv_f16: false,
                        sel_rows: 16,
                    })));
                }
            }
        }
        Ok(Self {
            h_buf,
            ple_hist,
            attn_states,
            pos: 0,
            token_history: Vec::with_capacity(1024),
        })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.pos = 0;
        self.token_history.clear();
        self.h_buf.zero()?;
        self.ple_hist.zero()?;
        for st in &self.attn_states {
            match st {
                AttnState::Gdn(g) => {
                    g.conv_hist.zero()?;
                    g.state.zero()?;
                }
                AttnState::Qsa(q) => {
                    q.idx_k_pool.zero()?;
                }
            }
        }
        Ok(())
    }
}

pub struct Edge0Session {
    pub model: Arc<Edge0Model>,
    pub max_seq: usize,
    step_meta_uma: UmaSlab,
    argmax_out_uma: UmaSlab,
    ple_e_uma: UmaSlab,
    embed_tmp_host: Vec<f32>,
    embed_dev: HipDevBuf,
    hc_norm_buf: HipDevBuf,
    hc_down_buf: HipDevBuf,
    hc_inj_buf: HipDevBuf,
    hc_up_buf: HipDevBuf,
    x_buf: HipDevBuf,
    y_buf: HipDevBuf,
    ple_k_buf: HipDevBuf,
    ple_v_buf: HipDevBuf,
    ple_u_buf: HipDevBuf,
    ple_n_buf: HipDevBuf,
    qkv_raw_buf: HipDevBuf,
    qkv_conv_buf: HipDevBuf,
    z_buf: HipDevBuf,
    a_log_buf: HipDevBuf,
    b_log_buf: HipDevBuf,
    attn_out_buf: HipDevBuf,
    q_proj_buf: HipDevBuf,
    q_split_buf: HipDevBuf,
    q_gate_buf: HipDevBuf,
    k_raw_buf: HipDevBuf,
    v_raw_buf: HipDevBuf,
    idx_qk_buf: HipDevBuf,
    idx_q_buf: HipDevBuf,
    qsa_scores_scratch: HipDevBuf,
    router_logits: HipDevBuf,
    sh_gate_logit: HipDevBuf,
    expert_ids: HipDevBuf,
    expert_weights: HipDevBuf,
    shared_weight: HipDevBuf,
    sh_gate_out: HipDevBuf,
    sh_up_out: HipDevBuf,
    sh_down_out: HipDevBuf,
    lat_x_buf: HipDevBuf,
    lat_mid_buf: HipDevBuf,
    lat_y_buf: HipDevBuf,
    moe_out: HipDevBuf,
    logits_buf: HipDevBuf,
    argmax_part_vals: HipDevBuf,
    argmax_part_ids: HipDevBuf,
}

impl Edge0Session {
    pub fn new(model: Arc<Edge0Model>, max_seq: usize) -> Result<Self, String> {
        let rt = &model.rt;
        let cfg = &model.cfg;
        let d = cfg.hidden_size;
        let s = cfg.hc_count;
        let l = cfg.hc_lowrank;
        let qkv_dim = 2 * cfg.linear_k_heads * cfg.linear_dk + cfg.linear_v_heads * cfg.linear_dv;
        let z_dim = cfg.linear_v_heads * cfg.linear_dv;
        let q_proj_dim = cfg.num_attention_heads * 2 * cfg.head_dim;
        let q_out_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
        let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let max_blocks = max_seq.div_ceil(cfg.indexer_compress_ratio.max(1));

        Ok(Self {
            model: model.clone(),
            max_seq,
            step_meta_uma: rt.alloc_registered_host_slab(256)?,
            argmax_out_uma: rt.alloc_registered_host_slab(64)?,
            ple_e_uma: rt.alloc_registered_host_slab((d * 4).max(4096))?,
            embed_tmp_host: vec![0.0f32; d],
            embed_dev: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            hc_norm_buf: HipDevBuf::alloc(rt.api.clone(), s * d * 4)?,
            hc_down_buf: HipDevBuf::alloc(rt.api.clone(), l * 4)?,
            hc_inj_buf: HipDevBuf::alloc(rt.api.clone(), s * 4)?,
            hc_up_buf: HipDevBuf::alloc(rt.api.clone(), s * d * 4)?,
            x_buf: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            y_buf: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            ple_k_buf: HipDevBuf::alloc(rt.api.clone(), s * d * 4)?,
            ple_v_buf: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            ple_u_buf: HipDevBuf::alloc(rt.api.clone(), s * d * 4)?,
            ple_n_buf: HipDevBuf::alloc(rt.api.clone(), s * d * 4)?,
            qkv_raw_buf: HipDevBuf::alloc(rt.api.clone(), qkv_dim * 4)?,
            qkv_conv_buf: HipDevBuf::alloc(rt.api.clone(), qkv_dim * 4)?,
            z_buf: HipDevBuf::alloc(rt.api.clone(), z_dim * 4)?,
            a_log_buf: HipDevBuf::alloc(rt.api.clone(), cfg.linear_v_heads * 4)?,
            b_log_buf: HipDevBuf::alloc(rt.api.clone(), cfg.linear_v_heads * 4)?,
            attn_out_buf: HipDevBuf::alloc(rt.api.clone(), z_dim.max(q_out_dim) * 4)?,
            q_proj_buf: HipDevBuf::alloc(rt.api.clone(), q_proj_dim * 4)?,
            q_split_buf: HipDevBuf::alloc(rt.api.clone(), q_out_dim * 4)?,
            q_gate_buf: HipDevBuf::alloc(rt.api.clone(), q_out_dim * 4)?,
            k_raw_buf: HipDevBuf::alloc(rt.api.clone(), kv_dim * 4)?,
            v_raw_buf: HipDevBuf::alloc(rt.api.clone(), kv_dim * 4)?,
            idx_qk_buf: HipDevBuf::alloc(rt.api.clone(), idx_qk_dim * 4)?,
            idx_q_buf: HipDevBuf::alloc(rt.api.clone(), idx_q_dim * 4)?,
            qsa_scores_scratch: HipDevBuf::alloc(rt.api.clone(), max_blocks.max(16) * 4)?,
            router_logits: HipDevBuf::alloc(rt.api.clone(), cfg.num_experts * 4)?,
            sh_gate_logit: HipDevBuf::alloc(rt.api.clone(), 4)?,
            expert_ids: HipDevBuf::alloc(rt.api.clone(), cfg.top_k * 4)?,
            expert_weights: HipDevBuf::alloc(rt.api.clone(), cfg.top_k * 4)?,
            shared_weight: HipDevBuf::alloc(rt.api.clone(), 4)?,
            sh_gate_out: HipDevBuf::alloc(rt.api.clone(), cfg.shared_inter * 4)?,
            sh_up_out: HipDevBuf::alloc(rt.api.clone(), cfg.shared_inter * 4)?,
            sh_down_out: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            lat_x_buf: HipDevBuf::alloc(rt.api.clone(), cfg.latent_groups * cfg.latent_dim * 4)?,
            lat_mid_buf: HipDevBuf::alloc(rt.api.clone(), cfg.top_k * cfg.expert_inter * 4)?,
            lat_y_buf: HipDevBuf::alloc(rt.api.clone(), cfg.top_k * cfg.latent_dim * 4)?,
            moe_out: HipDevBuf::alloc(rt.api.clone(), d * 4)?,
            logits_buf: HipDevBuf::alloc(rt.api.clone(), cfg.vocab_size * 4)?,
            argmax_part_vals: HipDevBuf::alloc(rt.api.clone(), 128 * 4)?,
            argmax_part_ids: HipDevBuf::alloc(rt.api.clone(), 128 * 4)?,
        })
    }

    fn run_linear(&self, w: &GgufWeightRef, x_dev: u64, y_dev: u64) -> Result<(), String> {
        self.model.rt.launch_gemv_m1(
            w.fmt,
            w.ptr,
            x_dev,
            y_dev,
            w.out_dim as i32,
            w.in_dim as i32,
            self.model.rt.stream,
        )
    }

    fn run_hc_read(&self, hc: &Edge0Hc, h_dev: u64, has_inject: bool) -> Result<(), String> {
        let rt = &self.model.rt;
        let st = rt.stream;
        let cfg = &self.model.cfg;
        let (mut hp, mut np, mut nout, mut di, mut si, mut eps) = (
            h_dev,
            hc.norm_f32.ptr,
            self.hc_norm_buf.ptr,
            cfg.hidden_size as i32,
            cfg.hc_count as i32,
            cfg.rms_norm_eps,
        );
        let mut na = [
            &mut hp as *mut _ as *mut c_void,
            &mut nout as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("edge0_hc_norm_f32_k", (cfg.hc_count as u32, 1, 1), (256, 1, 1), 0, st, &mut na)?;

        self.run_linear(&hc.down, self.hc_norm_buf.ptr, self.hc_down_buf.ptr)?;
        if has_inject {
            self.run_linear(&hc.inject, self.hc_norm_buf.ptr, self.hc_inj_buf.ptr)?;
        }
        let (mut dp, mut ip, mut li, mut hi) = (
            self.hc_down_buf.ptr,
            self.hc_inj_buf.ptr,
            cfg.hc_lowrank as i32,
            if has_inject { 1i32 } else { 0i32 },
        );
        let mut aa = [
            &mut dp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut li as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("edge0_hc_act_f32_k", (1, 1, 1), (512, 1, 1), 0, st, &mut aa)?;

        self.run_linear(&hc.up, self.hc_down_buf.ptr, self.hc_up_buf.ptr)?;

        let (mut up_p, mut x_p) = (self.hc_up_buf.ptr, self.x_buf.ptr);
        let mut ma = [
            &mut up_p as *mut _ as *mut c_void,
            &mut nout as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "edge0_hc_mix_f32_k",
            ((cfg.hidden_size as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            st,
            &mut ma,
        )
    }

    fn run_hc_write(&self, h_dev: u64, y_dev: u64) -> Result<(), String> {
        let rt = &self.model.rt;
        let cfg = &self.model.cfg;
        let (mut hp, mut yp, mut ip, mut di, mut si) = (
            h_dev,
            y_dev,
            self.hc_inj_buf.ptr,
            cfg.hidden_size as i32,
            cfg.hc_count as i32,
        );
        let mut wa = [
            &mut hp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            "hc_write_f32",
            ((cfg.hidden_size as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            rt.stream,
            &mut wa,
        )
    }

    pub fn forward_token(&mut self, slot: &mut Edge0Slot, tok: u32) -> Result<u32, String> {
        let pos = slot.pos;
        if pos >= self.max_seq {
            return Err(format!("pos {pos} >= max_seq {}", self.max_seq));
        }
        let d = self.model.cfg.hidden_size;
        let s = self.model.cfg.hc_count;
        let rt = &self.model.rt;
        let st = rt.stream;

        self.model.embed_row_f32(tok, &mut self.embed_tmp_host);
        let emb_bytes = unsafe { std::slice::from_raw_parts(self.embed_tmp_host.as_ptr() as *const u8, d * 4) };
        self.embed_dev.upload(emb_bytes)?;
        for stream_idx in 0..s {
            rt.api.check(
                unsafe {
                    (rt.api.hip_memcpy_async)(
                        (slot.h_buf.ptr + (stream_idx * d * 4) as u64) as *mut c_void,
                        self.embed_dev.ptr as *const c_void,
                        d * 4,
                        barekrnl_amd::hip_ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
                        st,
                    )
                },
                "edge0 tile embed h_buf",
            )?;
        }

        slot.token_history.push(tok);
        let meta = unsafe { std::slice::from_raw_parts_mut(self.step_meta_uma.host_ptr() as *mut i32, 4) };
        meta[0] = tok as i32;
        meta[1] = pos as i32;

        if let Some(ref ple) = self.model.ple {
            let hlen = slot.token_history.len();
            let u0 = tok;
            let u1 = if hlen >= 2 { slot.token_history[hlen - 2] } else { ple.eos_token_id };
            let u2 = if hlen >= 3 { slot.token_history[hlen - 3] } else { ple.eos_token_id };
            let ple_host = unsafe { std::slice::from_raw_parts_mut(self.ple_e_uma.host_ptr() as *mut f32, d) };
            ple.table.gather_token(u0, u1, u2, ple_host)?;
        }

        for l in 0..self.model.layers.len() {
            if let Some(ref ple) = self.model.ple
                && ple.target_layer == l
            {
                let ple_ptr = self.ple_e_uma.dev_ptr();
                self.run_linear(&ple.key_proj, ple_ptr, self.ple_k_buf.ptr)?;
                self.run_linear(&ple.value_proj, ple_ptr, self.ple_v_buf.ptr)?;
                let (mut pk, mut pv, mut hp, mut nkp, mut nqp, mut ncp, mut up, mut np, mut di, mut eps) = (
                    self.ple_k_buf.ptr,
                    self.ple_v_buf.ptr,
                    slot.h_buf.ptr,
                    ple.norm_key_f16.ptr,
                    ple.norm_query_f16.ptr,
                    ple.norm_conv_f16.ptr,
                    self.ple_u_buf.ptr,
                    self.ple_n_buf.ptr,
                    d as i32,
                    self.model.cfg.rms_norm_eps,
                );
                let mut psu_args = [
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut hp as *mut _ as *mut c_void,
                    &mut nkp as *mut _ as *mut c_void,
                    &mut nqp as *mut _ as *mut c_void,
                    &mut ncp as *mut _ as *mut c_void,
                    &mut up as *mut _ as *mut c_void,
                    &mut np as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                rt.launch_kernel("ple_score_u_f32", (s as u32, 1, 1), (256, 1, 1), 0, st, &mut psu_args)?;
                let (mut ph, mut cw, mut wi, mut mptr) = (
                    slot.ple_hist.ptr,
                    ple.conv1d_f16.ptr,
                    (s * d) as i32,
                    self.step_meta_uma.dev_ptr(),
                );
                let mut pca_args = [
                    &mut hp as *mut _ as *mut c_void,
                    &mut up as *mut _ as *mut c_void,
                    &mut np as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut cw as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void,
                    &mut mptr as *mut _ as *mut c_void,
                ];
                rt.launch_kernel("ple_conv_add_f32", (((s * d) as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, st, &mut pca_args)?;
            }

            let layer = &self.model.layers[l];
            self.run_hc_read(&layer.attn_hc, slot.h_buf.ptr, true)?;

            match (&layer.attn, &slot.attn_states[l]) {
                (
                    Edge0Attn::Gdn {
                        qkv_proj,
                        z_proj,
                        out_proj,
                        alpha_proj,
                        beta_proj,
                        conv1d_bf16,
                        a_log_bf16,
                        dt_bias_bf16,
                        norm_bf16,
                    },
                    AttnState::Gdn(gst),
                ) => {
                    self.run_linear(qkv_proj, self.x_buf.ptr, self.qkv_raw_buf.ptr)?;
                    self.run_linear(z_proj, self.x_buf.ptr, self.z_buf.ptr)?;
                    self.run_linear(alpha_proj, self.x_buf.ptr, self.a_log_buf.ptr)?;
                    self.run_linear(beta_proj, self.x_buf.ptr, self.b_log_buf.ptr)?;

                    let (mut rq, mut cq, mut ch, mut cw, mut cdim, mut mptr) = (
                        self.qkv_raw_buf.ptr,
                        self.qkv_conv_buf.ptr,
                        gst.conv_hist.ptr,
                        conv1d_bf16.ptr,
                        qkv_proj.out_dim as i32,
                        self.step_meta_uma.dev_ptr(),
                    );
                    let mut c_args = [
                        &mut rq as *mut _ as *mut c_void,
                        &mut cq as *mut _ as *mut c_void,
                        &mut ch as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void,
                        &mut cdim as *mut _ as *mut c_void,
                        &mut mptr as *mut _ as *mut c_void,
                    ];
                    rt.launch_kernel("gdn_conv_silu_f32", ((cdim as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, st, &mut c_args)?;

                    let (mut zp, mut ap, mut bp, mut alp, mut dtp, mut np, mut sp, mut op, mut khi, mut vhi, mut dki, mut dvi, mut eps) = (
                        self.z_buf.ptr,
                        self.a_log_buf.ptr,
                        self.b_log_buf.ptr,
                        a_log_bf16.ptr,
                        dt_bias_bf16.ptr,
                        norm_bf16.ptr,
                        gst.state.ptr,
                        self.attn_out_buf.ptr,
                        self.model.cfg.linear_k_heads as i32,
                        self.model.cfg.linear_v_heads as i32,
                        self.model.cfg.linear_dk as i32,
                        self.model.cfg.linear_dv as i32,
                        self.model.cfg.rms_norm_eps,
                    );
                    let mut g_args = [
                        &mut cq as *mut _ as *mut c_void,
                        &mut zp as *mut _ as *mut c_void,
                        &mut ap as *mut _ as *mut c_void,
                        &mut bp as *mut _ as *mut c_void,
                        &mut alp as *mut _ as *mut c_void,
                        &mut dtp as *mut _ as *mut c_void,
                        &mut np as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut khi as *mut _ as *mut c_void,
                        &mut vhi as *mut _ as *mut c_void,
                        &mut dki as *mut _ as *mut c_void,
                        &mut dvi as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ];
                    rt.launch_kernel("edge0_gdn_step_full_f32", (self.model.cfg.linear_v_heads as u32, 1, 1), (128, 1, 1), 0, st, &mut g_args)?;
                    self.run_linear(out_proj, self.attn_out_buf.ptr, self.y_buf.ptr)?;
                }
                (
                    Edge0Attn::Qsa {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        idx_q_proj,
                        idx_k_proj,
                        q_norm_bf16,
                        k_norm_bf16,
                        idx_q_norm_bf16,
                        idx_k_norm_bf16,
                    },
                    AttnState::Qsa(qst),
                ) => {
                    self.run_linear(q_proj, self.x_buf.ptr, self.q_proj_buf.ptr)?;
                    self.run_linear(k_proj, self.x_buf.ptr, self.k_raw_buf.ptr)?;
                    self.run_linear(v_proj, self.x_buf.ptr, self.v_raw_buf.ptr)?;
                    self.run_linear(idx_q_proj, self.x_buf.ptr, self.idx_qk_buf.ptr)?;
                    let idx_k_dst = self.idx_qk_buf.ptr + (self.model.cfg.indexer_n_heads * self.model.cfg.indexer_head_dim * 4) as u64;
                    self.run_linear(idx_k_proj, self.x_buf.ptr, idx_k_dst)?;

                    let cfg = &self.model.cfg;
                    let prep_gx = (cfg.num_attention_heads + cfg.num_key_value_heads + cfg.indexer_n_heads + 1) as u32;
                    let (mut qp, mut kr, mut vr, mut iqk, mut qn, mut kn, mut iqn, mut ikn) = (
                        self.q_proj_buf.ptr,
                        self.k_raw_buf.ptr,
                        self.v_raw_buf.ptr,
                        self.idx_qk_buf.ptr,
                        q_norm_bf16.ptr,
                        k_norm_bf16.ptr,
                        idx_q_norm_bf16.ptr,
                        idx_k_norm_bf16.ptr,
                    );
                    let (mut qo, mut go, mut iqo, mut kc, mut vc, mut ikrc, mut ikpc) = (
                        self.q_split_buf.ptr,
                        self.q_gate_buf.ptr,
                        self.idx_q_buf.ptr,
                        qst.k_cache.ptr,
                        qst.v_cache.ptr,
                        qst.idx_k_raw.ptr,
                        qst.idx_k_pool.ptr,
                    );
                    let (mut nqi, mut nkvi, mut hdi, mut ihi, mut ihdi, mut rdi, mut rth, mut mptr, mut cri, mut eps) = (
                        cfg.num_attention_heads as i32,
                        cfg.num_key_value_heads as i32,
                        cfg.head_dim as i32,
                        cfg.indexer_n_heads as i32,
                        cfg.indexer_head_dim as i32,
                        cfg.rotary_dim as i32,
                        cfg.rope_theta,
                        self.step_meta_uma.dev_ptr(),
                        cfg.indexer_compress_ratio as i32,
                        cfg.rms_norm_eps,
                    );
                    let mut p_args = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kr as *mut _ as *mut c_void,
                        &mut vr as *mut _ as *mut c_void,
                        &mut iqk as *mut _ as *mut c_void,
                        &mut qn as *mut _ as *mut c_void,
                        &mut kn as *mut _ as *mut c_void,
                        &mut iqn as *mut _ as *mut c_void,
                        &mut ikn as *mut _ as *mut c_void,
                        &mut qo as *mut _ as *mut c_void,
                        &mut go as *mut _ as *mut c_void,
                        &mut iqo as *mut _ as *mut c_void,
                        &mut kc as *mut _ as *mut c_void,
                        &mut vc as *mut _ as *mut c_void,
                        &mut ikrc as *mut _ as *mut c_void,
                        &mut ikpc as *mut _ as *mut c_void,
                        &mut nqi as *mut _ as *mut c_void,
                        &mut nkvi as *mut _ as *mut c_void,
                        &mut hdi as *mut _ as *mut c_void,
                        &mut ihi as *mut _ as *mut c_void,
                        &mut ihdi as *mut _ as *mut c_void,
                        &mut rdi as *mut _ as *mut c_void,
                        &mut rth as *mut _ as *mut c_void,
                        &mut mptr as *mut _ as *mut c_void,
                        &mut cri as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ];
                    rt.launch_kernel("qsa_prep_cache_f32", (prep_gx, 1, 1), (256, 1, 1), 0, st, &mut p_args)?;

                    let cr = cfg.indexer_compress_ratio.max(1);
                    let max_blocks = cfg.indexer_budget / cr;
                    let max_blocks_stride = self.max_seq.div_ceil(cr);
                    let sel_stride = cfg.indexer_budget + cr + 8;
                    let (mut gsc, mut sp_ptr, mut sl_ptr, mut mpos_idx, mut mbb, mut mbs, mut sstr) = (
                        self.qsa_scores_scratch.ptr,
                        qst.sel_positions.ptr,
                        qst.sel_lens.ptr,
                        1i32,
                        max_blocks as i32,
                        max_blocks_stride as i32,
                        sel_stride as i32,
                    );
                    let mut sel_args = [
                        &mut iqo as *mut _ as *mut c_void,
                        &mut ikpc as *mut _ as *mut c_void,
                        &mut gsc as *mut _ as *mut c_void,
                        &mut sp_ptr as *mut _ as *mut c_void,
                        &mut sl_ptr as *mut _ as *mut c_void,
                        &mut mptr as *mut _ as *mut c_void,
                        &mut mpos_idx as *mut _ as *mut c_void,
                        &mut ihi as *mut _ as *mut c_void,
                        &mut ihdi as *mut _ as *mut c_void,
                        &mut cri as *mut _ as *mut c_void,
                        &mut mbb as *mut _ as *mut c_void,
                        &mut mbs as *mut _ as *mut c_void,
                        &mut sstr as *mut _ as *mut c_void,
                    ];
                    rt.launch_kernel("qsa_select_positions_m_meta_f32", (1, 1, 1), (256, 1, 1), 0, st, &mut sel_args)?;

                    let (mut ao, mut sl, mut fa) = (self.attn_out_buf.ptr, 0i32, 1i32);
                    let mut a_args = [
                        &mut qo as *mut _ as *mut c_void,
                        &mut go as *mut _ as *mut c_void,
                        &mut kc as *mut _ as *mut c_void,
                        &mut vc as *mut _ as *mut c_void,
                        &mut sp_ptr as *mut _ as *mut c_void,
                        &mut ao as *mut _ as *mut c_void,
                        &mut nqi as *mut _ as *mut c_void,
                        &mut nkvi as *mut _ as *mut c_void,
                        &mut hdi as *mut _ as *mut c_void,
                        &mut mptr as *mut _ as *mut c_void,
                        &mut sl as *mut _ as *mut c_void,
                        &mut fa as *mut _ as *mut c_void,
                        &mut sl_ptr as *mut _ as *mut c_void,
                    ];
                    rt.launch_kernel("qsa_attend_gated_f32", (cfg.num_attention_heads as u32, 1, 1), (256, 1, 1), 0, st, &mut a_args)?;
                    self.run_linear(o_proj, self.attn_out_buf.ptr, self.y_buf.ptr)?;
                }
                _ => return Err("Edge0 layer attn/state variant mismatch".into()),
            }
            self.run_hc_write(slot.h_buf.ptr, self.y_buf.ptr)?;

            self.run_hc_read(&layer.ffn_hc, slot.h_buf.ptr, true)?;
            self.run_linear(&layer.router_w, self.x_buf.ptr, self.router_logits.ptr)?;
            self.run_linear(&layer.shared_gate_inp, self.x_buf.ptr, self.sh_gate_logit.ptr)?;
            let (mut rlp, mut sgl, mut eid, mut ewt, mut swt, mut nex, mut tk, mut rsk) = (
                self.router_logits.ptr,
                self.sh_gate_logit.ptr,
                self.expert_ids.ptr,
                self.expert_weights.ptr,
                self.shared_weight.ptr,
                self.model.cfg.num_experts as i32,
                self.model.cfg.top_k as i32,
                1i32,
            );
            let mut rt_args = [
                &mut rlp as *mut _ as *mut c_void,
                &mut sgl as *mut _ as *mut c_void,
                &mut eid as *mut _ as *mut c_void,
                &mut ewt as *mut _ as *mut c_void,
                &mut swt as *mut _ as *mut c_void,
                &mut nex as *mut _ as *mut c_void,
                &mut tk as *mut _ as *mut c_void,
                &mut rsk as *mut _ as *mut c_void,
            ];
            rt.launch_kernel("moe_route_topk_v2_f32", (1, 1, 1), (256, 1, 1), 0, st, &mut rt_args)?;

            // Shared expert: gate, up, SwiGLU, down -> scaled by sigmoid(sh_gate_logit) inside kernel?
            // Note moe_route_topk_v2_f32 already puts `sigmoid(sh_gate_logit)` in `shared_weight`, so run down + scale on sh_down_out!
            self.run_linear(&layer.shared_gate, self.x_buf.ptr, self.sh_gate_out.ptr)?;
            self.run_linear(&layer.shared_up, self.x_buf.ptr, self.sh_up_out.ptr)?;
            rt.launch_swiglu_f32(
                self.sh_gate_out.ptr,
                self.sh_up_out.ptr,
                self.sh_gate_out.ptr,
                self.model.cfg.shared_inter as i32,
                st,
            )?;
            self.run_linear(&layer.shared_down, self.sh_gate_out.ptr, self.sh_down_out.ptr)?;

            let mat_bytes = ((self.model.cfg.expert_inter * self.model.cfg.latent_dim) / 64 * 36) as u64;
            rt.launch_ggml_nvfp4_latent_moe_layer(
                layer.expert_slab.dev_ptr(),
                mat_bytes,
                mat_bytes * 2,
                layer.expert_meta.blob_bytes as u64,
                layer.d_q8_ptr,
                layer.u_q8_ptr,
                layer.labels_dev.ptr,
                self.x_buf.ptr,
                self.expert_ids.ptr,
                self.expert_weights.ptr,
                self.sh_down_out.ptr,
                self.shared_weight.ptr,
                self.lat_x_buf.ptr,
                self.lat_mid_buf.ptr,
                self.lat_y_buf.ptr,
                self.moe_out.ptr,
                self.model.cfg.top_k as i32,
                self.model.cfg.latent_groups as i32,
                self.model.cfg.latent_dim as i32,
                self.model.cfg.expert_inter as i32,
                d as i32,
                1,
                st,
            )?;
            self.run_hc_write(slot.h_buf.ptr, self.moe_out.ptr)?;
        }

        self.run_hc_read(&self.model.final_hc, slot.h_buf.ptr, false)?;
        self.run_linear(&self.model.lm_head, self.x_buf.ptr, self.logits_buf.ptr)?;
        let (mut lp, mut pvp, mut pip, mut vs) = (
            self.logits_buf.ptr,
            self.argmax_part_vals.ptr,
            self.argmax_part_ids.ptr,
            self.model.cfg.vocab_size as i32,
        );
        let mut ap_args = [
            &mut lp as *mut _ as *mut c_void,
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("argmax_partial_f32", (128, 1, 1), (256, 1, 1), 0, st, &mut ap_args)?;
        let (mut out_pair, mut nparts) = (self.argmax_out_uma.dev_ptr(), 128i32);
        let mut af_args = [
            &mut pvp as *mut _ as *mut c_void,
            &mut pip as *mut _ as *mut c_void,
            &mut out_pair as *mut _ as *mut c_void,
            &mut nparts as *mut _ as *mut c_void,
        ];
        rt.launch_kernel("argmax_final_f32", (1, 1, 1), (128, 1, 1), 0, st, &mut af_args)?;
        rt.sync_stream_fast()?;
        slot.pos += 1;
        let out_id = unsafe { *(self.argmax_out_uma.host_ptr() as *const u32) };
        Ok(out_id)
    }

    pub fn download_logits(&self) -> Result<Vec<f32>, String> {
        let mut logits = vec![0.0f32; self.model.cfg.vocab_size];
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(logits.as_mut_ptr() as *mut u8, logits.len() * 4)
        };
        self.logits_buf.download(bytes)?;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_must_fit_the_kernels() {
        let real = Edge0Cfg {
            hidden_size: 2560, hc_count: 4, hc_lowrank: 320, num_hidden_layers: 48, num_attention_heads: 24,
            num_key_value_heads: 2, head_dim: 256, rotary_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6,
            num_experts: 512, top_k: 10, expert_inter: 640, shared_inter: 640, latent_dim: 1792, latent_groups: 64,
            linear_k_heads: 16, linear_v_heads: 48, linear_dk: 128, linear_dv: 128, indexer_n_heads: 4,
            indexer_kv_heads: 1, indexer_head_dim: 128, indexer_budget: 2048, indexer_compress_ratio: 4,
            vocab_size: 248320, max_position_embeddings: 262144, eos_token_id: 0, full_attn_interval: 4,
        };
        assert!(check_sizes(&real).is_ok());
        assert!(check_sizes(&Edge0Cfg { num_experts: 2048, ..real }).is_err());
        assert!(check_sizes(&Edge0Cfg { top_k: 33, ..real }).is_err());
        assert!(check_sizes(&Edge0Cfg { linear_dk: 129, ..real }).is_err());
        assert!(check_sizes(&Edge0Cfg { indexer_n_heads: 5, ..real }).is_err());
        assert!(check_sizes(&Edge0Cfg { hidden_size: 1 << 17, ..real }).is_err());
    }

    #[test]
    fn a_weight_must_fit_its_buffers() {
        let mut info = GgufTensorInfo {
            name: "w".into(),
            dims: vec![64, 8],
            ggml_type: GgmlType::Q8_0,
            data_offset: 0,
            byte_len: 0,
        };
        assert!(check_weight(&info, 64, 8).is_ok());
        assert!(check_weight(&info, 63, 8).is_err());
        assert!(check_weight(&info, 64, 7).is_err());
        info.ggml_type = GgmlType::Q2_K;
        assert!(check_weight(&info, 64, 8).is_err());
    }
}
