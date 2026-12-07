use crate::formats::exl3::{Exl3Codebook, exl3_codebook_value};
use crate::formats::safetensors::{SafeTensorMeta, load_safetensors_shard};
use half::f16;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// Zero-copy mmap reader for host PLE hashed n-gram embedding table (`ngram_embedding.safetensors`).
pub struct PleNgramTable {
    mmap: Mmap,
    trellis_offset: usize,
    row_stride_bytes: usize,
    rows: usize,
    cols: usize,
    k_bits: usize,
    num_heads: usize,
    head_dim: usize,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    multipliers: [u64; 3],
    head_bias: Vec<f32>,
}

impl PleNgramTable {
    pub fn open(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        if mmap.len() < 8 {
            return Err("ngram_embedding.safetensors too short".into());
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_base = 8 + hdr_len;
        if mmap.len() < data_base {
            return Err("ngram_embedding.safetensors header truncated".into());
        }
        let entries: HashMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..data_base])
            .map_err(|e| format!("parse ngram_embedding header: {e}"))?;

        let find_entry = |suffix: &str| -> Result<(String, SafeTensorMeta), String> {
            for (k, v) in &entries {
                if k != "__metadata__" && k.ends_with(suffix) {
                    let meta: SafeTensorMeta =
                        serde_json::from_value(v.clone()).map_err(|e| format!("{k}: {e}"))?;
                    return Ok((k.clone(), meta));
                }
            }
            Err(format!("missing *{suffix} in {}", path.display()))
        };

        let (_, bias_m) = find_entry("head_bias")?;
        let (_, off_m) = find_entry("head_offsets")?;
        let (_, voc_m) = find_entry("head_vocab_sizes")?;
        let (_, mul_m) = find_entry("layer_multipliers")?;
        let (_, tr_m) = find_entry("trellis")?;

        let num_heads = *bias_m.shape.first().ok_or("head_bias missing dim 0")?;
        let head_dim = *bias_m.shape.get(1).ok_or("head_bias missing dim 1")?;

        let read_i64_vec = |m: &SafeTensorMeta| -> Vec<u64> {
            let s = &mmap[data_base + m.data_offsets[0]..data_base + m.data_offsets[1]];
            s.as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as u64)
                .collect()
        };
        let head_offsets = read_i64_vec(&off_m);
        let head_vocab_sizes = read_i64_vec(&voc_m);
        let mul_vec = read_i64_vec(&mul_m);
        if mul_vec.len() < 3 {
            return Err("layer_multipliers len < 3".into());
        }
        let multipliers = [mul_vec[0], mul_vec[1], mul_vec[2]];

        let bias_bytes = &mmap[data_base + bias_m.data_offsets[0]..data_base + bias_m.data_offsets[1]];
        let head_bias: Vec<f32> = bias_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect();

        let rows = *tr_m.shape.first().ok_or("trellis missing dim 0")?;
        let cols = *tr_m.shape.get(1).ok_or("trellis missing dim 1")?;
        if cols < 11 || !(cols - 1).is_multiple_of(10) {
            return Err(format!("unexpected PLE trellis width {cols}"));
        }
        let k_bits = (cols - 1) / 10;
        let _ = load_safetensors_shard;

        Ok(Self {
            mmap,
            trellis_offset: data_base + tr_m.data_offsets[0],
            row_stride_bytes: cols * 2,
            rows,
            cols,
            k_bits,
            num_heads,
            head_dim,
            head_offsets,
            head_vocab_sizes,
            multipliers,
            head_bias,
        })
    }

    pub fn embed_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[inline]
    fn read_row_u16(&self, row: usize, idx: usize) -> u16 {
        let base = self.trellis_offset + row * self.row_stride_bytes + idx * 2;
        u16::from_le_bytes([self.mmap[base], self.mmap[base + 1]])
    }

    #[inline]
    fn row_symbol(&self, row: usize, jj: isize) -> u32 {
        let words = 10 * self.k_bits;
        let j = jj.rem_euclid(self.head_dim as isize) as usize;
        let bit = j * self.k_bits;
        let w = bit >> 4;
        let sh = bit & 15;
        let mut v = self.read_row_u16(row, 1 + w) as u32;
        if w + 1 < words {
            v |= (self.read_row_u16(row, 2 + w) as u32) << 16;
        }
        (v >> sh) & ((1u32 << self.k_bits) - 1)
    }

    #[inline]
    fn row_state(&self, row: usize, i: usize) -> u16 {
        let ii = i as isize;
        let s0 = self.row_symbol(row, ii);
        let s1 = self.row_symbol(row, ii - 1);
        let st = match self.k_bits {
            5 => {
                let s2 = self.row_symbol(row, ii - 2);
                let s3 = self.row_symbol(row, ii - 3);
                s0 | (s1 << 5) | (s2 << 10) | ((s3 & 1) << 15)
            }
            6 => {
                let s2 = self.row_symbol(row, ii - 2);
                s0 | (s1 << 6) | ((s2 & 15) << 12)
            }
            8 => s0 | (s1 << 8),
            k => (s0 | (s1 << k)) & 0xFFFF,
        };
        st as u16
    }

    fn resolve_head_rows(
        &self,
        u0: u32,
        u1: u32,
        u2: u32,
        advise: bool,
        head_rows: &mut [usize; 64],
    ) -> Result<usize, String> {
        let expected = self.embed_dim();
        let m = self.multipliers;
        let hash2 = (u0 as u64).wrapping_mul(m[0]) ^ (u1 as u64).wrapping_mul(m[1]);
        let hash3 = hash2 ^ (u2 as u64).wrapping_mul(m[2]);

        if self.num_heads > head_rows.len() {
            return Err(format!("PLE num_heads {} > 64", self.num_heads));
        }
        for (h, slot) in head_rows[..self.num_heads].iter_mut().enumerate() {
            let vocab = self.head_vocab_sizes[h];
            let offset = self.head_offsets[h];
            let hash = if h < self.num_heads / 2 { hash2 } else { hash3 };
            let row = ((hash % vocab) + offset) as usize;
            if row >= self.rows || self.cols == 0 {
                return Err(format!("PLE row {row} out of range {}", self.rows));
            }
            *slot = row;
            if advise {
                let byte_off = self.trellis_offset + row * self.row_stride_bytes;
                let _ = self.mmap.advise_range(memmap2::Advice::WillNeed, byte_off, self.row_stride_bytes);
            }
        }
        Ok(expected)
    }

    /// Gather `[num_heads * head_dim]` PLE embedding for `(u0=tok[t], u1=tok[t-1], u2=tok[t-2])`.
    pub fn gather_token(&self, u0: u32, u1: u32, u2: u32, out: &mut [f32]) -> Result<(), String> {
        let mut head_rows = [0usize; 64];
        let expected = self.resolve_head_rows(u0, u1, u2, true, &mut head_rows)?;
        if out.len() < expected {
            return Err(format!("PLE out len {} < {expected}", out.len()));
        }

        let mut local = [0.0f32; 4096];
        let buf = if expected <= local.len() {
            &mut local[..expected]
        } else {
            return Err(format!("PLE embed_dim {expected} > 4096"));
        };
        for (h, &row) in head_rows[..self.num_heads].iter().enumerate() {
            let scale = f16::from_bits(self.read_row_u16(row, 0)).to_f32();
            let dst = &mut buf[h * self.head_dim..(h + 1) * self.head_dim];
            let bias_base = h * self.head_dim;
            for (d, val) in dst.iter_mut().enumerate() {
                let state = self.row_state(row, d);
                let cb = exl3_codebook_value(Exl3Codebook::Mul1, state);
                let raw = f16::from_f32(cb * scale + self.head_bias[bias_base + d]).to_f32();
                *val = raw;
            }
        }
        out[..expected].copy_from_slice(buf);
        Ok(())
    }

    fn gather_token_no_advise_impl(
        &self,
        u0: u32,
        u1: u32,
        u2: u32,
        mut out_f32: Option<&mut [f32]>,
        out_f16: &mut [u16],
    ) -> Result<(), String> {
        let mut head_rows = [0usize; 64];
        let expected = self.resolve_head_rows(u0, u1, u2, false, &mut head_rows)?;
        if out_f32.as_ref().is_some_and(|s| s.len() < expected) || out_f16.len() < expected {
            return Err(format!(
                "PLE out len ({}, {}) < {expected}",
                out_f32.as_ref().map_or(expected, |s| s.len()),
                out_f16.len()
            ));
        }
        for (h, &row) in head_rows[..self.num_heads].iter().enumerate() {
            let scale = f16::from_bits(self.read_row_u16(row, 0)).to_f32();
            let base = h * self.head_dim;
            let dst16 = &mut out_f16[base..base + self.head_dim];
            if let Some(ref mut f32_slice) = out_f32 {
                let dst32 = &mut f32_slice[base..base + self.head_dim];
                for (d, (v32, v16)) in dst32.iter_mut().zip(dst16.iter_mut()).enumerate() {
                    let state = self.row_state(row, d);
                    let cb = exl3_codebook_value(Exl3Codebook::Mul1, state);
                    let hval = f16::from_f32(cb * scale + self.head_bias[base + d]);
                    *v32 = hval.to_f32();
                    *v16 = hval.to_bits();
                }
            } else {
                for (d, v16) in dst16.iter_mut().enumerate() {
                    let state = self.row_state(row, d);
                    let cb = exl3_codebook_value(Exl3Codebook::Mul1, state);
                    let hval = f16::from_f32(cb * scale + self.head_bias[base + d]);
                    *v16 = hval.to_bits();
                }
            }
        }
        Ok(())
    }

    /// Gather `[num_heads * head_dim]` PLE embedding directly into FP32 + FP16 outputs without `madvise`.
    pub fn gather_token_pair_no_advise(
        &self,
        u0: u32,
        u1: u32,
        u2: u32,
        out_f32: &mut [f32],
        out_f16: &mut [u16],
    ) -> Result<(), String> {
        self.gather_token_no_advise_impl(u0, u1, u2, Some(out_f32), out_f16)
    }

    /// Gather `[num_heads * head_dim]` PLE embedding directly into FP16 output without `madvise`.
    pub fn gather_token_f16_no_advise(
        &self,
        u0: u32,
        u1: u32,
        u2: u32,
        out_f16: &mut [u16],
    ) -> Result<(), String> {
        self.gather_token_no_advise_impl(u0, u1, u2, None, out_f16)
    }
}

#[inline]
pub fn decode_fp8_e4m3fn(b: u8) -> f32 {
    if (b & 0x7F) == 0 || (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 0x7) as f32;
    if exp == 0 {
        sign * (man / 8.0) * 2.0f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
    }
}

/// Zero-copy mmap reader for FP8 E4M3FN GGUF PLE table (`ple-fp8.gguf` in Edge0 Strata v3 packs).
pub struct PleFp8GgufTable {
    mmap: Mmap,
    data_offset: usize,
    rows: usize,
    head_dim: usize,
    num_heads: usize,
    scale: f32,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    multipliers: [u64; 3],
}

impl PleFp8GgufTable {
    pub fn open(ple_gguf_path: &Path, skeleton: &crate::formats::gguf::GgufFile) -> Result<Self, String> {
        let ple_gguf = crate::formats::gguf::GgufFile::open(ple_gguf_path)?;
        let scale = ple_gguf
            .metadata
            .get("strata.ple.scale")
            .and_then(|v| v.as_f32())
            .unwrap_or(1.0);
        let tensor = ple_gguf
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or("missing per_layer_token_embd.weight in ple-fp8.gguf")?;
        let head_dim = *tensor.dims.first().ok_or("PLE missing head_dim")?;
        let rows = tensor.dims.get(1).copied().unwrap_or(1);
        let read_u64_arr = |k: &str| -> Result<Vec<u64>, String> {
            match skeleton.metadata.get(k) {
                Some(crate::formats::gguf::GgufValue::Array(arr)) => arr
                    .iter()
                    .map(|v| v.as_usize().map(|u| u as u64).ok_or_else(|| format!("non-int in {k}")))
                    .collect(),
                _ => Err(format!("missing array metadata {k}")),
            }
        };
        let head_offsets = read_u64_arr("qwen4exp.ple.head_offsets")?;
        let head_vocab_sizes = read_u64_arr("qwen4exp.ple.head_vocab_sizes")?;
        let mult_v = read_u64_arr("qwen4exp.ple.layer_multipliers")?;
        if mult_v.len() < 3 {
            return Err("qwen4exp.ple.layer_multipliers len < 3".into());
        }
        let num_heads = head_offsets.len().min(head_vocab_sizes.len());
        let f = File::open(ple_gguf_path).map_err(|e| format!("open {}: {e}", ple_gguf_path.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", ple_gguf_path.display()))?;
        let needed = (tensor.data_offset as usize) + rows.saturating_mul(head_dim);
        if mmap.len() < needed {
            return Err(format!("ple-fp8.gguf truncated: {} < {needed}", mmap.len()));
        }
        Ok(Self {
            mmap,
            data_offset: tensor.data_offset as usize,
            rows,
            head_dim,
            num_heads,
            scale,
            head_offsets,
            head_vocab_sizes,
            multipliers: [mult_v[0], mult_v[1], mult_v[2]],
        })
    }

    pub fn embed_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    pub fn gather_token(&self, u0: u32, u1: u32, u2: u32, out: &mut [f32]) -> Result<(), String> {
        let expected = self.embed_dim();
        if out.len() < expected {
            return Err(format!("PLE FP8 out len {} < {expected}", out.len()));
        }
        let m = self.multipliers;
        let hash2 = (u0 as u64).wrapping_mul(m[0]) ^ (u1 as u64).wrapping_mul(m[1]);
        let hash3 = hash2 ^ (u2 as u64).wrapping_mul(m[2]);
        for h in 0..self.num_heads {
            let vocab = self.head_vocab_sizes[h];
            let offset = self.head_offsets[h];
            let hash = if h < self.num_heads / 2 { hash2 } else { hash3 };
            let row = ((hash % vocab) + offset) as usize;
            if row >= self.rows {
                return Err(format!("PLE FP8 row {row} >= {}", self.rows));
            }
            let src = &self.mmap[self.data_offset + row * self.head_dim..self.data_offset + (row + 1) * self.head_dim];
            let dst = &mut out[h * self.head_dim..(h + 1) * self.head_dim];
            for (d, &b) in src.iter().enumerate() {
                dst[d] = decode_fp8_e4m3fn(b) * self.scale;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_fp8_e4m3fn() {
        assert_eq!(decode_fp8_e4m3fn(0x00), 0.0);
        assert_eq!(decode_fp8_e4m3fn(0x7F), 0.0);
        assert!((decode_fp8_e4m3fn(0x38) - 1.0).abs() < 1e-6);
        assert!((decode_fp8_e4m3fn(0xC0) - (-2.0)).abs() < 1e-6);
    }
}
