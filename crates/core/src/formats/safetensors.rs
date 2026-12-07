use crate::traits::DType;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
pub struct SafeTensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[derive(Debug, Clone)]
pub struct SafeTensorEntry {
    pub name: String,
    pub shard_path: PathBuf,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: usize,
}

#[derive(Debug, Deserialize)]
struct SafeTensorsIndex {
    weight_map: HashMap<String, String>,
}

pub fn parse_st_dtype(s: &str, fp8_uz: bool) -> Result<DType, String> {
    match s {
        "F32" => Ok(DType::F32),
        "F16" => Ok(DType::F16),
        "BF16" => Ok(DType::BF16),
        "F8_E4M3" | "E4M3FN" => Ok(if fp8_uz { DType::FP8E4M3FNUZ } else { DType::FP8E4M3FN }),
        "F8_E4M3FNUZ" => Ok(DType::FP8E4M3FNUZ),
        "I8" => Ok(DType::I8),
        "U8" => Ok(DType::U8),
        "I16" => Ok(DType::I16),
        "U16" => Ok(DType::U16),
        "I32" => Ok(DType::I32),
        "U32" => Ok(DType::U32),
        "I64" => Ok(DType::I64),
        other => Err(format!("unsupported SafeTensors dtype {other}")),
    }
}

/// Convert FP8 E4M3FN (IEEE-style, max 448.0) or AMD CDNA E4M3FNUZ (bias 8, max 240.0) to f32.
#[inline]
pub fn fp8_to_f32(b: u8, is_uz: bool) -> f32 {
    if is_uz {
        if b == 0 || b == 0x80 {
            return 0.0;
        }
        let sign = ((b >> 7) as u32) << 31;
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as u32;
        if exp == 0 {
            // subnormal: 2^(1-8) * (mant / 8)
            let v = (mant as f32) * (1.0 / 1024.0);
            if sign != 0 { -v } else { v }
        } else {
            let f_exp = ((exp - 8 + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (mant << 20))
        }
    } else {
        let sign = ((b >> 7) as u32) << 31;
        let exp = ((b >> 3) & 0x0F) as i32;
        let mant = (b & 0x07) as u32;
        if exp == 15 && mant == 7 {
            return f32::NAN;
        }
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            let v = (mant as f32) * (1.0 / 512.0);
            if sign != 0 { -v } else { v }
        } else {
            let f_exp = ((exp - 7 + 127) as u32) << 23;
            f32::from_bits(sign | f_exp | (mant << 20))
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum HeaderEntry {
    Tensor(SafeTensorMeta),
    Metadata(serde::de::IgnoredAny),
}

pub fn load_safetensors_shard(path: &Path, fp8_uz: bool) -> Result<Vec<SafeTensorEntry>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .map_err(|e| format!("read header len {}: {e}", path.display()))?;
    let hdr_len = u64::from_le_bytes(len_buf) as usize;
    if hdr_len > 256 * 1024 * 1024 {
        return Err(format!("safetensors header too large: {hdr_len}"));
    }
    let mut hdr_buf = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_buf)
        .map_err(|e| format!("read header {}: {e}", path.display()))?;
    let raw_map: HashMap<String, HeaderEntry> =
        serde_json::from_slice(&hdr_buf).map_err(|e| format!("parse safetensors header: {e}"))?;

    let data_base = 8u64 + hdr_len as u64;
    let mut entries = Vec::with_capacity(raw_map.len());
    for (name, val) in raw_map {
        let HeaderEntry::Tensor(meta) = val else {
            continue;
        };
        if name == "__metadata__" {
            continue;
        }
        let dtype = parse_st_dtype(&meta.dtype, fp8_uz)?;
        let byte_len = meta.data_offsets[1].saturating_sub(meta.data_offsets[0]);
        entries.push(SafeTensorEntry {
            name,
            shard_path: path.to_path_buf(),
            dtype,
            shape: meta.shape,
            file_offset: data_base + meta.data_offsets[0] as u64,
            byte_len,
        });
    }
    Ok(entries)
}

pub fn discover_safetensors(dir_or_file: &Path, fp8_uz: bool) -> Result<HashMap<String, SafeTensorEntry>, String> {
    let mut out = HashMap::new();
    if dir_or_file.is_file() {
        for e in load_safetensors_shard(dir_or_file, fp8_uz)? {
            out.insert(e.name.clone(), e);
        }
        return Ok(out);
    }

    let index_path = dir_or_file.join("model.safetensors.index.json");
    if index_path.exists() {
        let raw = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("read {}: {e}", index_path.display()))?;
        let idx: SafeTensorsIndex =
            serde_json::from_str(&raw).map_err(|e| format!("parse index.json: {e}"))?;
        let mut shards: Vec<PathBuf> = idx
            .weight_map
            .values()
            .map(|f| dir_or_file.join(f))
            .collect();
        shards.sort();
        shards.dedup();
        for sp in shards {
            for e in load_safetensors_shard(&sp, fp8_uz)? {
                out.insert(e.name.clone(), e);
            }
        }
        return Ok(out);
    }

    let single = dir_or_file.join("model.safetensors");
    if single.exists() {
        for e in load_safetensors_shard(&single, fp8_uz)? {
            out.insert(e.name.clone(), e);
        }
        return Ok(out);
    }

    Err(format!("no safetensors found in {}", dir_or_file.display()))
}

pub fn write_safetensors(
    path: &Path,
    tensors: &[(&str, &str, &[usize], &[u8])],
) -> Result<(), String> {
    use std::io::Write;
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dtype, shape, data) in tensors {
        let end = off + data.len();
        hdr.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": *dtype,
                "shape": *shape,
                "data_offsets": [off, end],
            }),
        );
        off = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).map_err(|e| e.to_string())?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut f = std::io::BufWriter::new(
        File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?,
    );
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    f.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
    for (_, _, _, data) in tensors {
        f.write_all(data).map_err(|e| e.to_string())?;
    }
    f.flush().map_err(|e| e.to_string())
}
