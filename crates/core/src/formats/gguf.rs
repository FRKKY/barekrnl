use crate::ir::ModelConfig;
use crate::traits::QuantFormat;
use half::{bf16, f16};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    MXFP4 = 39,
    NVFP4 = 40,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            20 => Ok(Self::IQ4_NL),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            30 => Ok(Self::BF16),
            39 => Ok(Self::MXFP4),
            40 => Ok(Self::NVFP4),
            other => Err(format!("unsupported ggml_type id {other}")),
        }
    }

    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::IQ4_NL | Self::MXFP4 => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q8_K | Self::IQ4_XS => 256,
            Self::NVFP4 => 64,
            _ => 256,
        }
    }

    pub const fn type_size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::I8 => 1,
            Self::I64 | Self::F64 => 8,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
            Self::IQ4_NL => 18,
            Self::IQ4_XS => 136,
            Self::MXFP4 => 17, // 1 byte E8M0 shared exponent + 16 bytes packed E2M1 nibbles
            Self::NVFP4 => 36, // 4 bytes UE4M3 scales + 32 bytes split-half E2M1 nibbles (64 weights)
            _ => 0,
        }
    }

    pub const fn to_quant_format(self) -> QuantFormat {
        match self {
            Self::F32 => QuantFormat::F32,
            Self::F16 => QuantFormat::F16,
            Self::BF16 => QuantFormat::BF16,
            Self::Q8_0 | Self::Q8_1 | Self::Q8_K => QuantFormat::Q8_0,
            Self::Q6_K => QuantFormat::Q6_K,
            Self::Q4_K | Self::Q4_0 | Self::Q4_1 | Self::Q5_K => QuantFormat::Q4_K,
            Self::IQ4_XS | Self::IQ4_NL => QuantFormat::IQ4_XS,
            Self::MXFP4 => QuantFormat::MXFP4,
            Self::NVFP4 => QuantFormat::NVFP4,
            _ => QuantFormat::Q4_K,
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(x) => Some(x as usize),
            Self::I8(x) if x >= 0 => Some(x as usize),
            Self::U16(x) => Some(x as usize),
            Self::I16(x) if x >= 0 => Some(x as usize),
            Self::U32(x) => Some(x as usize),
            Self::I32(x) if x >= 0 => Some(x as usize),
            Self::U64(x) => Some(x as usize),
            Self::I64(x) if x >= 0 => Some(x as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(x) => Some(x),
            Self::F64(x) => Some(x as f32),
            Self::U32(x) => Some(x as f32),
            Self::I32(x) => Some(x as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub data_offset: u64,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub data_start: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

fn read_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("gguf read u8: {e}"))?;
    Ok(b[0])
}
fn read_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| format!("gguf read u16: {e}"))?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("gguf read u32: {e}"))?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| format!("gguf read u64: {e}"))?;
    Ok(u64::from_le_bytes(b))
}
fn read_str(r: &mut impl Read) -> Result<String, String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        return Err(format!("gguf string too large: {len}"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| format!("gguf read str: {e}"))?;
    String::from_utf8(buf).map_err(|e| format!("gguf utf8: {e}"))
}

fn read_val(r: &mut impl Read, ty: u32) -> Result<GgufValue, String> {
    match ty {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_u8(r)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_u16(r)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_u32(r)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(r)?))),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_str(r)?)),
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)? as usize;
            // Real files hold flat arrays; nesting would recurse without a limit.
            if elem_ty == 9 {
                return Err("gguf nested array".into());
            }
            let mut arr = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                arr.push(read_val(r, elem_ty)?);
            }
            Ok(GgufValue::Array(arr))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_u64(r)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(r)?))),
        other => Err(format!("unknown gguf value type {other}")),
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(f);
        let magic = read_u32(&mut r)?;
        if magic != GGUF_MAGIC {
            return Err(format!("invalid GGUF magic 0x{magic:08x} in {}", path.display()));
        }
        let version = read_u32(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = read_u64(&mut r)? as usize;
        let n_kv = read_u64(&mut r)? as usize;

        // The counts are from the file: cap what is reserved up front.
        let mut metadata = HashMap::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let key = read_str(&mut r)?;
            let ty = read_u32(&mut r)?;
            let val = read_val(&mut r, ty)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32)
            .max(1);

        let mut tensors = HashMap::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = read_str(&mut r)?;
            let n_dims = read_u32(&mut r)? as usize;
            if n_dims > 8 {
                return Err(format!("gguf tensor {name}: {n_dims} dimensions"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems = 1usize;
            for _ in 0..n_dims {
                let d = read_u64(&mut r)? as usize;
                n_elems = n_elems.saturating_mul(d);
                dims.push(d);
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut r)?)?;
            let rel_off = read_u64(&mut r)?;
            let bs = ggml_type.block_size();
            let ts = ggml_type.type_size_bytes();
            let n_blocks = n_elems.div_ceil(bs);
            let byte_len = n_blocks
                .checked_mul(ts)
                .ok_or_else(|| format!("gguf tensor {name}: size overflows"))?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    data_offset: rel_off,
                    byte_len,
                },
            );
        }

        let pos = r.stream_position().map_err(|e| format!("gguf seek pos: {e}"))?;
        let align_u64 = alignment as u64;
        let data_start = pos.div_ceil(align_u64) * align_u64;
        // A skeleton may end early, so offsets past the file are the loaders' to refuse.
        for info in tensors.values_mut() {
            info.data_offset = info
                .data_offset
                .checked_add(data_start)
                .ok_or_else(|| format!("gguf tensor {}: offset overflows", info.name))?;
        }

        Ok(Self {
            version,
            alignment,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn infer_model_config(&self) -> ModelConfig {
        let arch_raw = self
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let p = arch_raw;
        let get_u = |suffix: &str| -> Option<usize> {
            self.metadata
                .get(&format!("{p}.{suffix}"))
                .and_then(|v| v.as_usize())
        };
        let get_f = |suffix: &str| -> Option<f32> {
            self.metadata
                .get(&format!("{p}.{suffix}"))
                .and_then(|v| v.as_f32())
        };

        let hidden_size = get_u("embedding_length").unwrap_or(2048);
        let num_hidden_layers = get_u("block_count").unwrap_or(24);
        let num_attention_heads = get_u("attention.head_count").unwrap_or(16);
        let num_key_value_heads =
            get_u("attention.head_count_kv").unwrap_or(num_attention_heads);
        let head_dim = get_u("attention.key_length")
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(128));
        let vocab_size = self
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| match v {
                GgufValue::Array(a) => Some(a.len()),
                _ => None,
            })
            .unwrap_or(32000);

        let arch_name = match arch_raw {
            "qwen3" => "Qwen3ForCausalLM",
            "qwen3moe" => "Qwen3MoeForCausalLM",
            "qwen3next" => "Qwen3NextForCausalLM",
            "qwen2" => "Qwen2ForCausalLM",
            "gemma2" => "Gemma2ForCausalLM",
            "gemma3" => "Gemma3ForCausalLM",
            "deepseek2" => "DeepseekV3ForCausalLM",
            _ => "LlamaForCausalLM",
        }
        .to_string();

        let quant_format = self
            .tensors
            .values()
            .find(|t| t.name.contains("attn_q") || t.name.contains("q_proj") || t.name.contains("ffn_gate"))
            .map(|t| t.ggml_type.to_quant_format())
            .unwrap_or(QuantFormat::Q4_K);

        let tie = !self.tensors.contains_key("output.weight");

        ModelConfig {
            architecture: arch_name,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size: get_u("feed_forward_length").unwrap_or(hidden_size * 4),
            vocab_size,
            max_position_embeddings: get_u("context_length").unwrap_or(32768),
            rms_norm_eps: get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_theta: get_f("rope.freq_base").unwrap_or(10000.0),
            partial_rotary_factor: get_u("rope.dimension_count")
                .map(|d| d as f32 / head_dim.max(1) as f32)
                .unwrap_or(1.0),
            tie_word_embeddings: tie,
            qk_norm: self.tensors.contains_key("blk.0.attn_q_norm.weight") || arch_raw.starts_with("qwen3"),
            sliding_window: get_u("attention.sliding_window"),
            num_experts: get_u("expert_count"),
            num_experts_per_tok: get_u("expert_used_count"),
            moe_intermediate_size: get_u("expert_feed_forward_length"),
            shared_expert_intermediate_size: get_u("expert_shared_feed_forward_length"),
            linear_conv_kernel_dim: get_u("ssm.conv_kernel"),
            linear_key_head_dim: get_u("ssm.state_size"),
            linear_num_value_heads: get_u("ssm.group_count"),
            bos_token_id: self
                .metadata
                .get("tokenizer.ggml.bos_token_id")
                .and_then(|v| v.as_usize())
                .map(|x| x as u32),
            eos_token_ids: self
                .metadata
                .get("tokenizer.ggml.eos_token_id")
                .and_then(|v| v.as_usize())
                .map(|x| vec![x as u32])
                .unwrap_or_else(|| vec![2]),
            quant_format,
            ..ModelConfig::default()
        }
    }
}

/// Exact CPU superblock dequantization matching llama.cpp / OCP MXFP4 specs.
pub fn dequantize_row_to_f32(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<(), String> {
    let n = out.len();
    match ty {
        GgmlType::F32 => {
            if src.len() < n * 4 {
                return Err("F32 src too short".into());
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let b = [src[i * 4], src[i * 4 + 1], src[i * 4 + 2], src[i * 4 + 3]];
                *dst = f32::from_le_bytes(b);
            }
            Ok(())
        }
        GgmlType::F16 => {
            if src.len() < n * 2 {
                return Err("F16 src too short".into());
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *dst = f16::from_bits(u).to_f32();
            }
            Ok(())
        }
        GgmlType::BF16 => {
            if src.len() < n * 2 {
                return Err("BF16 src too short".into());
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *dst = bf16::from_bits(u).to_f32();
            }
            Ok(())
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            if src.len() < nb * 34 {
                return Err("Q8_0 src too short".into());
            }
            for b in 0..nb {
                let blk = &src[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..32 {
                    out[b * 32 + j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
            Ok(())
        }
        GgmlType::Q4_K => {
            let nb = n / 256;
            if src.len() < nb * 144 {
                return Err("Q4_K src too short".into());
            }
            for b in 0..nb {
                let blk = &src[b * 144..(b + 1) * 144];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for j in (0..256).step_by(64) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * (sc1 as f32);
                    let dm1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let dm2 = dmin * (m2 as f32);
                    let q_slice = &qs[j / 2..j / 2 + 32];
                    for l in 0..32 {
                        out[b * 256 + j + l] = d1 * ((q_slice[l] & 0x0F) as f32) - dm1;
                        out[b * 256 + j + l + 32] = d2 * ((q_slice[l] >> 4) as f32) - dm2;
                    }
                    is += 2;
                }
            }
            Ok(())
        }
        GgmlType::Q6_K => {
            let nb = n / 256;
            if src.len() < nb * 210 {
                return Err("Q6_K src too short".into());
            }
            for b in 0..nb {
                let blk = &src[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                for n128 in 0..2 {
                    let qlp = &ql[n128 * 64..];
                    let qhp = &qh[n128 * 32..];
                    let scp = &sc[n128 * 8..];
                    let y = &mut out[b * 256 + n128 * 128..b * 256 + (n128 + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((qlp[l] & 0x0F) | ((qhp[l] & 3) << 4)) as i8 - 32;
                        let q2 = ((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) as i8 - 32;
                        y[l] = d * (scp[is] as i8 as f32) * (q1 as f32);
                        y[l + 32] = d * (scp[is + 2] as i8 as f32) * (q2 as f32);
                        y[l + 64] = d * (scp[is + 4] as i8 as f32) * (q3 as f32);
                        y[l + 96] = d * (scp[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
            Ok(())
        }
        GgmlType::IQ4_XS => {
            const KVALUES_IQ4NL: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            let nb = n / 256;
            if src.len() < nb * 136 {
                return Err("IQ4_XS src too short".into());
            }
            for b in 0..nb {
                let blk = &src[b * 136..(b + 1) * 136];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32)
                        | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * ((ls - 32) as f32);
                    let q_blk = &qs[ib * 16..(ib + 1) * 16];
                    for j in 0..16 {
                        let byte = q_blk[j];
                        out[b * 256 + ib * 32 + j] = dl * (KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32);
                        out[b * 256 + ib * 32 + j + 16] = dl * (KVALUES_IQ4NL[(byte >> 4) as usize] as f32);
                    }
                }
            }
            Ok(())
        }
        GgmlType::MXFP4 => {
            // OCP MXFP4: 1 byte E8M0 shared exponent + 16 bytes packed E2M1 nibbles (32 elements)
            const E2M1_TABLE: [f32; 16] = [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            ];
            let nb = n / 32;
            if src.len() < nb * 17 {
                return Err("MXFP4 src too short".into());
            }
            for b in 0..nb {
                let blk = &src[b * 17..(b + 1) * 17];
                let e8m0 = blk[0];
                let scale = if e8m0 == 255 {
                    0.0
                } else if e8m0 == 0 {
                    f32::from_bits(1u32 << 23) * 0.5 // 2^-127
                } else {
                    f32::from_bits((e8m0 as u32) << 23)
                };
                for j in 0..16 {
                    let byte = blk[1 + j];
                    out[b * 32 + j] = E2M1_TABLE[(byte & 0x0F) as usize] * scale;
                    out[b * 32 + j + 16] = E2M1_TABLE[(byte >> 4) as usize] * scale;
                }
            }
            Ok(())
        }
        other => Err(format!("cpu dequantize unsupported for {other:?}")),
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Write a tiny valid GGUF v3 file (used for unit tests & synthetic golden fixtures).
pub fn write_gguf_v3(
    path: &Path,
    metadata: &[(&str, GgufValue)],
    tensors: &[(&str, &[usize], GgmlType, &[u8])],
) -> Result<(), String> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(
        File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?,
    );
    let write_str = |w: &mut std::io::BufWriter<File>, s: &str| -> Result<(), String> {
        w.write_all(&(s.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(s.as_bytes()).map_err(|e| e.to_string())
    };
    f.write_all(&GGUF_MAGIC.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&3u32.to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&(tensors.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&(metadata.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;

    for (k, v) in metadata {
        write_str(&mut f, k)?;
        match v {
            GgufValue::U32(x) => {
                f.write_all(&4u32.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            GgufValue::F32(x) => {
                f.write_all(&6u32.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&x.to_bits().to_le_bytes()).map_err(|e| e.to_string())?;
            }
            GgufValue::Str(s) => {
                f.write_all(&8u32.to_le_bytes()).map_err(|e| e.to_string())?;
                write_str(&mut f, s)?;
            }
            GgufValue::Array(arr) => {
                f.write_all(&9u32.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&8u32.to_le_bytes()).map_err(|e| e.to_string())?; // string array
                f.write_all(&(arr.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
                for item in arr {
                    write_str(&mut f, item.as_str().unwrap_or(""))?;
                }
            }
            _ => return Err("write_gguf_v3 unsupported metadata variant".into()),
        }
    }

    let mut offset = 0u64;
    for (name, dims, ty, data) in tensors {
        write_str(&mut f, name)?;
        f.write_all(&(dims.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        for &d in *dims {
            f.write_all(&(d as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        }
        f.write_all(&(*ty as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        f.write_all(&offset.to_le_bytes()).map_err(|e| e.to_string())?;
        let aligned = data.len().div_ceil(32) * 32;
        offset += aligned as u64;
    }

    let pos = f.stream_position().map_err(|e| e.to_string())? as usize;
    let pad = pos.div_ceil(32) * 32 - pos;
    if pad > 0 {
        f.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
    }
    for (_, _, _, data) in tensors {
        f.write_all(data).map_err(|e| e.to_string())?;
        let rem = data.len().div_ceil(32) * 32 - data.len();
        if rem > 0 {
            f.write_all(&vec![0u8; rem]).map_err(|e| e.to_string())?;
        }
    }
    f.flush().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(name: &str, body: &[u8]) -> String {
        let path = std::env::temp_dir().join(format!("barekrnl-gguf-{}-{name}", std::process::id()));
        let mut file = GGUF_MAGIC.to_le_bytes().to_vec();
        file.extend(3u32.to_le_bytes());
        file.extend(body);
        std::fs::write(&path, file).unwrap();
        let why = GgufFile::open(&path).err().unwrap_or_default();
        std::fs::remove_file(&path).unwrap();
        why
    }

    fn u64s(values: &[u64]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn counts_from_a_damaged_header_end_in_an_error() {
        assert!(!refused("kv", &u64s(&[0, u64::MAX])).is_empty());
        assert!(!refused("tensors", &u64s(&[u64::MAX, 0])).is_empty());
        let mut dims = u64s(&[1, 0, 1]);
        dims.push(b'a');
        dims.extend(u32::MAX.to_le_bytes());
        assert!(refused("dims", &dims).contains("dimensions"));
        let mut nested = u64s(&[0, 1, 1]);
        nested.push(b'k');
        nested.extend(9u32.to_le_bytes());
        nested.extend(9u32.to_le_bytes());
        nested.extend(u64s(&[1]));
        assert!(refused("nested", &nested).contains("nested"));
    }
}
