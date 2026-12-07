use crate::formats::gguf::GgufFile;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Doubled E2M1 magnitudes mapped to the GGML `block_nvfp4` nibble codebook (`kvalues_fp4`).
const KVALUES_FP4_DOUBLED: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0,
    -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// Returns true if `path` contains a Strata v3 latent-MoE pack (`model.json` + `index.txt` + `native_experts.txt` + `model-skeleton.gguf`).
pub fn is_strata_pack(path: &Path) -> bool {
    path.is_dir()
        && path.join("index.txt").is_file()
        && path.join("native_experts.txt").is_file()
        && path.join("model-skeleton.gguf").is_file()
        && path.join("experts.bin").is_file()
}

/// Bit-exact UE4M3 halved scale decode matching GGML / `strata/iq_kernels.cu` (`0x7F` / `0x00` -> `0.0`).
#[inline]
pub fn ue4m3_to_f32_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as u32;
    let man = (x & 0x7) as u32;
    if exp == 0 {
        (man as f32) * 0.0009765625
    } else {
        f32::from_bits(((exp + 119) << 23) | (man << 20))
    }
}

/// Dequantize a single 36-byte GGML `block_nvfp4` block (4 sub-blocks of 16 weights = 64 floats).
pub fn dequantize_ggml_nvfp4_block(block: &[u8; 36], out: &mut [f32; 64], tensor_scale: f32) {
    for sb in 0..4 {
        let sc = ue4m3_to_f32_half(block[sb]) * tensor_scale;
        let qbase = 4 + sb * 8;
        let obase = sb * 16;
        for k in 0..8 {
            let b = block[qbase + k];
            let lo = (b & 0x0F) as usize;
            let hi = (b >> 4) as usize;
            out[obase + k] = KVALUES_FP4_DOUBLED[lo] * sc;
            out[obase + 8 + k] = KVALUES_FP4_DOUBLED[hi] * sc;
        }
    }
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct StrataModelJson {
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub architecture: String,
    #[serde(default)]
    pub layers: usize,
    #[serde(default)]
    pub experts: usize,
    #[serde(default)]
    pub latent_dim: usize,
    #[serde(default)]
    pub context: usize,
    #[serde(default)]
    pub build: String,
    #[serde(default)]
    pub pack_format: String,
}

#[derive(Debug, Clone)]
pub struct StrataIndexEntry {
    pub name: String,
    pub file_id: u32,
    pub kind: u32,
    pub src_off: u64,
    pub src_bytes: u64,
    pub dst_off: u64,
    pub dst_bytes: u64,
    pub ne0: usize,
    pub ne1: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct StrataExpertLayer {
    pub layer: usize,
    pub gu_type: u32,
    pub d_type: u32,
    pub offset: u64,
    pub blob_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct StrataPack {
    pub root: PathBuf,
    pub meta: StrataModelJson,
    pub skeleton_gguf_path: PathBuf,
    pub dense_bin_path: PathBuf,
    pub experts_bin_path: PathBuf,
    pub latent_dense_path: PathBuf,
    pub latent_fmt: u8,
    pub latent_groups: usize,
    pub latent_dim: usize,
    pub labels_path: PathBuf,
    pub ple_gguf_path: Option<PathBuf>,
    pub tokenizer_dir: PathBuf,
    pub index_entries: HashMap<String, StrataIndexEntry>,
    pub expert_layers: Vec<StrataExpertLayer>,
    pub labels: Vec<i32>,
}

pub fn parse_index_txt(content: &str) -> Result<HashMap<String, StrataIndexEntry>, String> {
    let mut map = HashMap::new();
    for (lineno, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 9 {
            return Err(format!("strata index line {} has {} cols (<9)", lineno + 1, cols.len()));
        }
        let parse_u32 = |s: &str| s.parse::<u32>().map_err(|e| format!("index line {} u32 {s}: {e}", lineno + 1));
        let parse_u64 = |s: &str| s.parse::<u64>().map_err(|e| format!("index line {} u64 {s}: {e}", lineno + 1));
        let parse_usize = |s: &str| s.parse::<usize>().map_err(|e| format!("index line {} usize {s}: {e}", lineno + 1));
        let entry = StrataIndexEntry {
            name: cols[0].to_string(),
            file_id: parse_u32(cols[1])?,
            kind: parse_u32(cols[2])?,
            src_off: parse_u64(cols[3])?,
            src_bytes: parse_u64(cols[4])?,
            dst_off: parse_u64(cols[5])?,
            dst_bytes: parse_u64(cols[6])?,
            ne0: parse_usize(cols[7])?,
            ne1: parse_usize(cols[8])?,
        };
        map.insert(entry.name.clone(), entry);
    }
    Ok(map)
}

pub fn parse_native_experts_txt(content: &str) -> Result<Vec<StrataExpertLayer>, String> {
    let mut layers = Vec::new();
    for (lineno, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() < 5 {
            return Err(format!("native_experts line {} has {} cols (<5)", lineno + 1, cols.len()));
        }
        layers.push(StrataExpertLayer {
            layer: cols[0].parse::<usize>().map_err(|e| format!("line {} layer: {e}", lineno + 1))?,
            gu_type: cols[1].parse::<u32>().map_err(|e| format!("line {} gu_type: {e}", lineno + 1))?,
            d_type: cols[2].parse::<u32>().map_err(|e| format!("line {} d_type: {e}", lineno + 1))?,
            offset: cols[3].parse::<u64>().map_err(|e| format!("line {} offset: {e}", lineno + 1))?,
            blob_bytes: cols[4].parse::<usize>().map_err(|e| format!("line {} blob_bytes: {e}", lineno + 1))?,
        });
    }
    layers.sort_by_key(|l| l.layer);
    Ok(layers)
}

impl StrataPack {
    pub fn open(dir: &Path) -> Result<Self, String> {
        if !is_strata_pack(dir) {
            return Err(format!("not a Strata v3 pack: {}", dir.display()));
        }
        let meta: StrataModelJson = if dir.join("model.json").is_file() {
            let raw = std::fs::read_to_string(dir.join("model.json"))
                .map_err(|e| format!("read model.json: {e}"))?;
            serde_json::from_str(&raw).map_err(|e| format!("parse model.json: {e}"))?
        } else {
            StrataModelJson::default()
        };

        let skeleton_gguf_path = dir.join("model-skeleton.gguf");
        let _sk_hdr = GgufFile::open(&skeleton_gguf_path)?;

        let idx_raw = std::fs::read_to_string(dir.join("index.txt"))
            .map_err(|e| format!("read index.txt: {e}"))?;
        let index_entries = parse_index_txt(&idx_raw)?;

        let nat_raw = std::fs::read_to_string(dir.join("native_experts.txt"))
            .map_err(|e| format!("read native_experts.txt: {e}"))?;
        let expert_layers = parse_native_experts_txt(&nat_raw)?;

        let labels_path = dir.join("labels.bin");
        let labels_bytes = std::fs::read(&labels_path)
            .map_err(|e| format!("read labels.bin: {e}"))?;
        if !labels_bytes.len().is_multiple_of(4) {
            return Err(format!("labels.bin byte len {} not divisible by 4", labels_bytes.len()));
        }
        let labels: Vec<i32> = labels_bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let latent_groups = labels
            .iter()
            .copied()
            .filter(|&v| v >= 0)
            .max()
            .map(|v| (v as usize) + 1)
            .unwrap_or(1);

        let q8_path = dir.join("latent_dense_q8.bin");
        let q4_path = dir.join("latent_dense_q4.bin");
        let (latent_dense_path, latent_fmt) = if q8_path.is_file() {
            (q8_path, 8u8)
        } else if q4_path.is_file() {
            (q4_path, 4u8)
        } else {
            return Err(format!("missing latent_dense_q8.bin / latent_dense_q4.bin in {}", dir.display()));
        };

        let ple_candidate = dir.join("ple-fp8.gguf");
        let ple_gguf_path = if ple_candidate.is_file() {
            Some(ple_candidate)
        } else {
            None
        };
        let tokenizer_dir = if dir.join("tokenizer").join("tokenizer.json").is_file() {
            dir.join("tokenizer")
        } else {
            dir.to_path_buf()
        };
        let latent_dim = if meta.latent_dim > 0 { meta.latent_dim } else { 1792 };

        Ok(Self {
            root: dir.to_path_buf(),
            meta,
            skeleton_gguf_path,
            dense_bin_path: dir.join("dense.bin"),
            experts_bin_path: dir.join("experts.bin"),
            latent_dense_path,
            latent_fmt,
            latent_groups,
            latent_dim,
            labels_path,
            ple_gguf_path,
            tokenizer_dir,
            index_entries,
            expert_layers,
            labels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_strata_index_and_native_experts() {
        let idx = "\
# strata pack index v3
# align 64 pool 1538625024 tensors 2
blk.0.ffn_gate_inp.weight 0 4 1519488512 2621440 1519488512 2621440 2560 512 0 0 1 0 0 0 0 0 0 0
blk.0.attn_qkv.weight 0 0 0 0 13885824 0 2560 10240 8 0 32 0 0 0 0 0 0 0
";
        let entries = parse_index_txt(idx).unwrap();
        assert_eq!(entries.len(), 2);
        let r = &entries["blk.0.ffn_gate_inp.weight"];
        assert_eq!(r.kind, 4);
        assert_eq!(r.src_off, 1519488512);
        assert_eq!((r.ne0, r.ne1), (2560, 512));

        let nat = "\
# strata native experts v6
0 40 40 0 1935376
1 40 40 990912512 1935376
";
        let layers = parse_native_experts_txt(nat).unwrap();
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[1].offset, 990_912_512);
        assert_eq!(layers[1].gu_type, 40);
        assert_eq!(layers[1].blob_bytes, 1_935_376);
    }

    #[test]
    fn test_ggml_nvfp4_dequant_bit_exact() {
        // UE4M3: 0x38 = (7 << 3) | 0 => 2^(7-8) * 1.0 = 0.5 -> times doubled E2M1(2) (=2.0) => 1.0
        let mut blk = [0u8; 36];
        blk[0] = 0x38;
        blk[1] = 0x7F; // NaN -> 0.0
        blk[4] = 0x92; // low=2 (+2 -> 1.0), high=9 (-1 -> -0.5)
        let mut out = [0.0f32; 64];
        dequantize_ggml_nvfp4_block(&blk, &mut out, 2.0);
        assert!((out[0] - 2.0).abs() < 1e-6);
        assert!((out[8] - (-1.0)).abs() < 1e-6);
        assert_eq!(out[16], 0.0);
    }
}
