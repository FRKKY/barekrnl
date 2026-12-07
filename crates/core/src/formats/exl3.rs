use crate::formats::safetensors::{SafeTensorEntry, discover_safetensors, load_safetensors_shard};
use half::f16;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub const EXL3_MUL1_MARKER: u32 = 0x83DC_D12D;
pub const EXL3_MUL24_MARKER: u32 = 0x00DC_D12D;
pub const EXL3_MCG_MARKER: u32 = 0xCBAC_1FED;
pub const HADAMARD_128_NORM: f32 = 0.088_388_35;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Exl3Codebook {
    Mul1 = 0,
    Mul24 = 1,
    Mcg = 2,
    Legacy3Inst = 3,
}

impl Exl3Codebook {
    pub fn from_markers(mul1_bytes: Option<&[u8]>, mcg_bytes: Option<&[u8]>) -> Result<Self, String> {
        if let Some(raw) = mul1_bytes {
            if raw.len() < 4 {
                return Err("EXL3 .mul1 scalar truncated".into());
            }
            let marker = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            return match marker {
                EXL3_MUL1_MARKER => Ok(Self::Mul1),
                EXL3_MUL24_MARKER => Ok(Self::Mul24),
                other => Err(format!(
                    "unsupported EXL3 .mul1 marker 0x{other:08X} (expected 0x{EXL3_MUL1_MARKER:08X} or 0x{EXL3_MUL24_MARKER:08X})"
                )),
            };
        }
        if let Some(raw) = mcg_bytes {
            if raw.len() < 4 {
                return Err("EXL3 .mcg scalar truncated".into());
            }
            let marker = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            return if marker == EXL3_MCG_MARKER {
                Ok(Self::Mcg)
            } else {
                Err(format!("unsupported EXL3 .mcg marker 0x{marker:08X}"))
            };
        }
        Ok(Self::Legacy3Inst)
    }
}

#[inline]
pub fn exl3_codebook_value(cb: Exl3Codebook, state: u16) -> f32 {
    let s = state as u32;
    match cb {
        Exl3Codebook::Mul1 | Exl3Codebook::Mul24 => {
            let mult = if cb == Exl3Codebook::Mul1 {
                EXL3_MUL1_MARKER
            } else {
                EXL3_MUL24_MARKER
            };
            let p = s.wrapping_mul(mult);
            let b = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + ((p >> 24) & 0xFF);
            let h = (1024 + b) as f64;
            let inv = f16::from_bits(0x1eee).to_f64();
            let bias = f16::from_bits(0xc931).to_f64();
            f16::from_f64(h.mul_add(inv, bias)).to_f32()
        }
        Exl3Codebook::Mcg | Exl3Codebook::Legacy3Inst => {
            let p = if cb == Exl3Codebook::Mcg {
                s.wrapping_mul(EXL3_MCG_MARKER)
            } else {
                s.wrapping_mul(89_226_354).wrapping_add(64_248_484)
            };
            let u = (p & 0x8fff_8fff) ^ 0x3b60_3b60;
            let lo = f16::from_bits(u as u16).to_f32();
            let hi = f16::from_bits((u >> 16) as u16).to_f32();
            f16::from_f32(lo + hi).to_f32()
        }
    }
}

/// Exact normalized 128-point natural-order Walsh-Hadamard transform (involution up to rounding).
pub fn hadamard_128_f32(v: &mut [f32]) {
    assert!(v.len().is_multiple_of(128), "Hadamard-128 length must be a multiple of 128");
    for block in v.as_chunks_mut::<128>().0 {
        let mut step = 1usize;
        while step < 128 {
            let stride = step * 2;
            let mut base = 0usize;
            while base < 128 {
                for j in 0..step {
                    let a = block[base + j];
                    let b = block[base + j + step];
                    block[base + j] = a + b;
                    block[base + j + step] = a - b;
                }
                base += stride;
            }
            step = stride;
        }
        for val in block.iter_mut() {
            *val *= HADAMARD_128_NORM;
        }
    }
}

/// Bit-exact CPU oracle for EXL3 matvec: `y = H_O(W_hat^T * round_f16(H_I(round_f16(x) * suh))) * svh`.
#[allow(clippy::too_many_arguments)]
pub fn exl3_matvec_cpu(
    trellis_bytes: &[u8],
    suh_bytes: Option<&[u8]>,
    svh_bytes: Option<&[u8]>,
    in_dim: usize,
    out_dim: usize,
    k2: usize,
    cb: Exl3Codebook,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), String> {
    if !in_dim.is_multiple_of(128) || !out_dim.is_multiple_of(128) {
        return Err(format!("EXL3 dims ({in_dim}, {out_dim}) must be multiples of 128"));
    }
    if x.len() < in_dim || out.len() < out_dim {
        return Err("EXL3 x/out buffer too short".into());
    }
    let in_tiles = in_dim / 16;
    let out_tiles = out_dim / 16;
    let tile_bytes = 16 * k2;
    let expected_bytes = in_tiles * out_tiles * tile_bytes;
    if trellis_bytes.len() < expected_bytes {
        return Err(format!(
            "EXL3 trellis bytes {} < expected {expected_bytes}",
            trellis_bytes.len()
        ));
    }

    // 1. Input Hadamard transform matching EXL3_FORMAT.md rounding boundaries.
    let mut xh = vec![0.0f32; in_dim];
    for (i, dst) in xh.iter_mut().enumerate() {
        let xr = f16::from_f32(x[i]).to_f32();
        *dst = if let Some(suh) = suh_bytes {
            let s = f16::from_le_bytes([suh[i * 2], suh[i * 2 + 1]]).to_f32();
            f16::from_f32(xr * s).to_f32()
        } else {
            xr
        };
    }
    hadamard_128_f32(&mut xh);
    for val in &mut xh {
        *val = f16::from_f32(*val).to_f32();
    }

    // 2. Trellis tile decoding + FP32 matvec.
    out[..out_dim].fill(0.0);
    let bit_len = 128 * k2;
    let n_words = 4 * k2;
    for a in 0..in_tiles {
        for b in 0..out_tiles {
            let off = (a * out_tiles + b) * tile_bytes;
            let tile = &trellis_bytes[off..off + tile_bytes];
            for i in 0..256 {
                let e_i = (i + 1) * (k2 / 2) + if k2 % 2 == 1 { i.div_ceil(2) } else { 0 };
                let e = e_i + bit_len;
                let s = e - 16;
                let q0 = (s / 32) % n_words;
                let q1 = ((e - 1) / 32) % n_words;
                let shift = ((e - 1) / 32 + 1) * 32 - e;
                let w_a = u32::from_le_bytes([
                    tile[q0 * 4],
                    tile[q0 * 4 + 1],
                    tile[q0 * 4 + 2],
                    tile[q0 * 4 + 3],
                ]);
                let w_b = u32::from_le_bytes([
                    tile[q1 * 4],
                    tile[q1 * 4 + 1],
                    tile[q1 * 4 + 2],
                    tile[q1 * 4 + 3],
                ]);
                let state = ((((w_a as u64) << 32) | (w_b as u64)) >> shift) as u16;
                let w = exl3_codebook_value(cb, state);
                let t = i / 8;
                let j = i % 8;
                let (r, c) = if cb == Exl3Codebook::Mul24 {
                    (8 * (t / 16) + j, t % 16)
                } else {
                    (2 * (t % 4) + (j & 1) + 8 * ((j >> 1) & 1), (t / 4) + 8 * (j >> 2))
                };
                out[16 * b + c] += w * xh[16 * a + r];
            }
        }
    }

    // 3. Output Hadamard transform + svh scale.
    hadamard_128_f32(&mut out[..out_dim]);
    if let Some(svh) = svh_bytes {
        for (i, val) in out[..out_dim].iter_mut().enumerate() {
            let s = f16::from_le_bytes([svh[i * 2], svh[i * 2 + 1]]).to_f32();
            *val *= s;
        }
    }
    Ok(())
}

/// Repack checkpoint EXL3 trellis tiles from row-major `[in_tiles, out_tiles, tile_bytes]`
/// to column-block-major `[out_tiles, in_tiles, tile_bytes]` so each GPU wave streams contiguous weights.
pub fn repack_exl3_col_major(
    trellis_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    k2: usize,
) -> Result<Vec<u8>, String> {
    if !in_dim.is_multiple_of(16) || !out_dim.is_multiple_of(16) {
        return Err("EXL3 repack dims must be multiples of 16".into());
    }
    let in_tiles = in_dim / 16;
    let out_tiles = out_dim / 16;
    let tile_bytes = 16 * k2;
    let expected = in_tiles * out_tiles * tile_bytes;
    if trellis_bytes.len() < expected {
        return Err(format!(
            "EXL3 trellis bytes {} < expected {expected}",
            trellis_bytes.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for b in 0..out_tiles {
        for a in 0..in_tiles {
            let src_off = (a * out_tiles + b) * tile_bytes;
            let dst_off = (b * in_tiles + a) * tile_bytes;
            dst[dst_off..dst_off + tile_bytes]
                .copy_from_slice(&trellis_bytes[src_off..src_off + tile_bytes]);
        }
    }
    Ok(dst)
}

/// Repack checkpoint EXL3 trellis tiles into front-tile order `[b / 8][a][b % 8][tile_bytes]`
/// so all 8 waves of a 256-thread workgroup stream contiguous DRAM bursts per K step.
pub fn repack_exl3_front8(
    trellis_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    k2: usize,
) -> Result<Vec<u8>, String> {
    if !in_dim.is_multiple_of(16) || !out_dim.is_multiple_of(128) {
        return Err("EXL3 front8 repack requires in_dim % 16 == 0 and out_dim % 128 == 0".into());
    }
    let in_tiles = in_dim / 16;
    let out_tiles = out_dim / 16;
    let b_groups = out_tiles / 8;
    let tile_bytes = 16 * k2;
    let expected = in_tiles * out_tiles * tile_bytes;
    if trellis_bytes.len() < expected {
        return Err(format!(
            "EXL3 trellis bytes {} < expected {expected}",
            trellis_bytes.len()
        ));
    }
    let mut dst = vec![0u8; expected];
    for bg in 0..b_groups {
        for a in 0..in_tiles {
            for bl in 0..8 {
                let b = bg * 8 + bl;
                let src_off = (a * out_tiles + b) * tile_bytes;
                let dst_off = (((bg * in_tiles + a) * 8) + bl) * tile_bytes;
                dst[dst_off..dst_off + tile_bytes]
                    .copy_from_slice(&trellis_bytes[src_off..src_off + tile_bytes]);
            }
        }
    }
    Ok(dst)
}

#[inline]
pub fn split_for_row_tiles(a_tiles: usize, target: usize) -> usize {
    for d in 1..=a_tiles {
        if a_tiles.is_multiple_of(d) && (a_tiles / d) <= target {
            return d;
        }
    }
    a_tiles.max(1)
}

/// Split policy per dense decode group (`DecodeTarget` = `{160, 80, 40, 20}`, threshold `900` waves),
/// with exact 40-CU item alignment (`items = split_k * (out_dim / 128) % 40 == 0`) for isolated projections
/// that keep `a_tiles / split_k` as a multiple of 8 (`front_fits_shape`) with `span >= 32`.
pub fn front_group_splits(io: &[(usize, usize)]) -> Vec<usize> {
    let mut target = 20usize;
    for t in [160usize, 80, 40, 20] {
        let waves: usize = io
            .iter()
            .map(|&(in_dim, out_dim)| (out_dim / 16) * split_for_row_tiles(in_dim / 16, t))
            .sum();
        target = t;
        if waves >= 900 {
            break;
        }
    }
    let mut splits: Vec<usize> = io
        .iter()
        .map(|&(in_dim, _)| split_for_row_tiles(in_dim / 16, target))
        .collect();
    if io.len() == 1 {
        let (in_dim, out_dim) = io[0];
        let a_tiles = in_dim / 16;
        let b_groups = out_dim / 128;
        let cur_sk = splits[0];
        let cur_items = cur_sk * b_groups;
        if b_groups > 0 && !cur_items.is_multiple_of(40) && cur_items < 800 {
            let mut best = cur_sk;
            for sk in 1..=a_tiles {
                if a_tiles.is_multiple_of(sk)
                    && (a_tiles / sk).is_multiple_of(8)
                    && (a_tiles / sk) >= 32
                    && (sk * b_groups).is_multiple_of(40)
                    && (sk * b_groups) >= 120
                {
                    best = sk;
                    if sk * b_groups >= 160 {
                        break;
                    }
                }
            }
            splits[0] = best;
        }
    }
    splits
}

/// Checks whether a dense matrix `[a_tiles*16, b_tiles*16]` with split `split_k` fits `front4x8` + split-aligned WHT-128.
#[inline]
pub fn front_fits_shape(a_tiles: usize, b_tiles: usize, split_k: usize) -> bool {
    split_k > 0
        && a_tiles.is_multiple_of(split_k)
        && (a_tiles / split_k).is_multiple_of(8)
        && b_tiles.is_multiple_of(8)
}

/// Repack checkpoint EXL3 trellis tiles `[a][b][T]` into `front4x8` split order
/// `((a2 / 4) * items + s * (B / 8) + b / 8) * 32 + (b % 8) * 4 + (a2 % 4)`
/// so two 128-bit loader waves stream `ChunkBytes(K)` contiguously into `LdsStreamRing<3, 2, 8>`.
pub fn repack_exl3_front4x8(
    trellis_bytes: &[u8],
    in_dim: usize,
    out_dim: usize,
    k2: usize,
    split_k: usize,
) -> Result<Vec<u8>, String> {
    if !in_dim.is_multiple_of(16) || !out_dim.is_multiple_of(128) {
        return Err("EXL3 front4x8 repack requires in_dim % 16 == 0 and out_dim % 128 == 0".into());
    }
    let a_tiles = in_dim / 16;
    let b_tiles = out_dim / 16;
    if !front_fits_shape(a_tiles, b_tiles, split_k) {
        return Err(format!(
            "EXL3 front4x8 split mismatch: A={a_tiles}, B={b_tiles}, S={split_k}"
        ));
    }
    let tile_bytes = 16 * k2;
    let expected = a_tiles * b_tiles * tile_bytes;
    if trellis_bytes.len() < expected {
        return Err(format!(
            "EXL3 trellis bytes {} < expected {expected}",
            trellis_bytes.len()
        ));
    }
    let span = a_tiles / split_k;
    let b_groups = b_tiles / 8;
    let items = split_k * b_groups;
    let mut dst = vec![0u8; expected];
    for a in 0..a_tiles {
        let s = a / span;
        let a2 = a % span;
        for b in 0..b_tiles {
            let dst_tile =
                ((a2 / 4) * items + s * b_groups + (b / 8)) * 32 + (b % 8) * 4 + (a2 % 4);
            let src_off = (a * b_tiles + b) * tile_bytes;
            let dst_off = dst_tile * tile_bytes;
            dst[dst_off..dst_off + tile_bytes]
                .copy_from_slice(&trellis_bytes[src_off..src_off + tile_bytes]);
        }
    }
    Ok(dst)
}

#[derive(Debug, Clone, Deserialize)]
pub struct Exl3QuantConfig {
    #[serde(default)]
    pub quant_method: String,
    #[serde(default)]
    pub bits: f32,
    #[serde(default)]
    pub head_dim: usize,
    #[serde(default)]
    pub out_group_size: usize,
}

#[derive(Debug, Clone)]
pub struct Exl3TensorGroup {
    pub prefix: String,
    pub trellis_packed: SafeTensorEntry,
    pub suh: Option<SafeTensorEntry>,
    pub svh: Option<SafeTensorEntry>,
    pub su: Option<SafeTensorEntry>,
    pub sv: Option<SafeTensorEntry>,
    pub bias: Option<SafeTensorEntry>,
    pub mcg: Option<SafeTensorEntry>,
    pub mul1: Option<SafeTensorEntry>,
}

#[derive(Debug, Clone)]
pub struct Exl3Package {
    pub quant_config: Option<Exl3QuantConfig>,
    pub groups: HashMap<String, Exl3TensorGroup>,
    pub host_ngram_table: HashMap<String, SafeTensorEntry>,
}

pub fn read_safetensor_bytes(entry: &SafeTensorEntry) -> Result<Vec<u8>, String> {
    let mut f = File::open(&entry.shard_path)
        .map_err(|e| format!("open {}: {e}", entry.shard_path.display()))?;
    f.seek(SeekFrom::Start(entry.file_offset))
        .map_err(|e| format!("seek {}: {e}", entry.shard_path.display()))?;
    let mut buf = vec![0u8; entry.byte_len];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read {}: {e}", entry.shard_path.display()))?;
    Ok(buf)
}

#[derive(Debug, Deserialize)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

/// Fast single-group reader that parses only the shard(s) containing `prefix.*` (or first EXL3 `.trellis` prefix if None).
pub fn load_exl3_group_fast(dir: &Path, target_prefix: Option<&str>) -> Result<Exl3TensorGroup, String> {
    let index_path = dir.join("model.safetensors.index.json");
    if !index_path.exists() {
        let pkg = load_exl3_metadata(dir)?;
        return if let Some(p) = target_prefix {
            pkg.groups.get(p).cloned().ok_or_else(|| format!("EXL3 group {p} not found"))
        } else {
            pkg.groups.into_values().next().ok_or_else(|| "no EXL3 trellis groups found".into())
        };
    }

    let raw = std::fs::read_to_string(&index_path)
        .map_err(|e| format!("read {}: {e}", index_path.display()))?;
    let idx: IndexFile = serde_json::from_str(&raw).map_err(|e| format!("parse index: {e}"))?;
    let prefix = if let Some(p) = target_prefix {
        p.to_string()
    } else {
        let mut candidates: Vec<&String> = idx
            .weight_map
            .keys()
            .filter(|k| k.ends_with(".trellis"))
            .collect();
        candidates.sort();
        candidates
            .first()
            .and_then(|k| k.strip_suffix(".trellis"))
            .ok_or("no .trellis tensor in model.safetensors.index.json")?
            .to_string()
    };

    let want: Vec<String> = [
        "trellis", "suh", "svh", "su", "sv", "bias", "mcg", "mul1",
    ]
    .iter()
    .map(|suf| format!("{prefix}.{suf}"))
    .collect();

    let mut shards = HashSet::new();
    for w in &want {
        if let Some(f) = idx.weight_map.get(w) {
            shards.insert(dir.join(f));
        }
    }
    let mut found = HashMap::new();
    for sp in shards {
        for e in load_safetensors_shard(&sp, false)? {
            if let Some((p, suf)) = e.name.rsplit_once('.')
                && p == prefix
            {
                found.insert(suf.to_string(), e);
            }
        }
    }
    let trellis = found
        .remove("trellis")
        .ok_or_else(|| format!("missing {prefix}.trellis"))?;
    Ok(Exl3TensorGroup {
        prefix,
        trellis_packed: trellis,
        suh: found.remove("suh"),
        svh: found.remove("svh"),
        su: found.remove("su"),
        sv: found.remove("sv"),
        bias: found.remove("bias"),
        mcg: found.remove("mcg"),
        mul1: found.remove("mul1"),
    })
}

pub fn load_exl3_metadata(dir: &Path) -> Result<Exl3Package, String> {
    let qcfg_path = dir.join("quantization_config.json");
    let quant_config = if qcfg_path.exists() {
        let raw = std::fs::read_to_string(&qcfg_path)
            .map_err(|e| format!("read {}: {e}", qcfg_path.display()))?;
        serde_json::from_str::<Exl3QuantConfig>(&raw).ok()
    } else {
        None
    };

    let all = discover_safetensors(dir, false)?;
    let mut by_prefix: HashMap<String, HashMap<String, SafeTensorEntry>> = HashMap::new();
    for (name, entry) in all {
        if let Some((prefix, suffix)) = name.rsplit_once('.') {
            by_prefix
                .entry(prefix.to_string())
                .or_default()
                .insert(suffix.to_string(), entry);
        }
    }

    let mut groups = HashMap::new();
    for (prefix, parts) in by_prefix {
        if let Some(trellis) = parts.get("trellis").cloned() {
            groups.insert(
                prefix.clone(),
                Exl3TensorGroup {
                    prefix,
                    trellis_packed: trellis,
                    suh: parts.get("suh").cloned(),
                    svh: parts.get("svh").cloned(),
                    su: parts.get("su").cloned(),
                    sv: parts.get("sv").cloned(),
                    bias: parts.get("bias").cloned(),
                    mcg: parts.get("mcg").cloned(),
                    mul1: parts.get("mul1").cloned(),
                },
            );
        }
    }

    let mut host_ngram_table = HashMap::new();
    let ngram_path = dir.join("ngram_embedding.safetensors");
    if ngram_path.exists() {
        for e in load_safetensors_shard(&ngram_path, false)? {
            host_ngram_table.insert(e.name.clone(), e);
        }
    }

    Ok(Exl3Package {
        quant_config,
        groups,
        host_ngram_table,
    })
}
