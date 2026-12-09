use crate::formats::exl3::{Exl3Codebook, exl3_codebook_value};
use crate::formats::safetensors::{SafeTensorMeta, load_safetensors_shard};
use half::f16;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::OnceLock;

#[inline]
fn mul1_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = Vec::with_capacity(65536);
        for s in 0..=u16::MAX {
            v.push(exl3_codebook_value(Exl3Codebook::Mul1, s));
        }
        v.into_boxed_slice().try_into().expect("mul1 lut 65536")
    })
}

/// Zero-copy mmap reader for host PLE hashed n-gram embedding table (`ngram_embedding.safetensors`).
pub struct PleNgramTable {
    mmap: Mmap,
    /// Per-shard `(data_offset_bytes, num_rows)` supporting both single `*.trellis` and `*.shard_N.trellis`.
    shards: Vec<(usize, usize)>,
    shard_rows: usize,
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
    /// Rows are raw BF16 `[head_dim]` (GGUF `per_layer_token_embd.weight`), no trellis, no bias.
    bf16_raw: bool,
    /// Raw rows are GGUF Q8_0 blocks (f16 scale + 32 x i8) instead of BF16.
    q8_0: bool,
}

impl PleNgramTable {
    /// Open an uncompressed BF16 or Q8_0 GGUF engram table; hashing metadata comes from the body GGUF (`qwen4exp.ple.*`).
    pub fn open_gguf(engram: &Path, body: &crate::formats::gguf::GgufFile) -> Result<Self, String> {
        use crate::formats::gguf::{GgmlType, GgufFile, GgufValue};
        let g = GgufFile::open(engram)?;
        let t = g
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| format!("missing per_layer_token_embd.weight in {}", engram.display()))?;
        let q8_0 = t.ggml_type == GgmlType::Q8_0;
        if !(q8_0 || t.ggml_type == GgmlType::BF16) || t.dims.len() != 2 {
            return Err(format!("engram tensor must be 2-D BF16 or Q8_0, got {:?} {:?}", t.ggml_type, t.dims));
        }
        let (head_dim, rows) = (t.dims[0], t.dims[1]);
        if q8_0 && !head_dim.is_multiple_of(32) {
            return Err(format!("Q8_0 engram row width {head_dim} is not a multiple of 32"));
        }
        // Q8_0 block = f16 scale + 32 x i8 = 34 bytes; rows are whole blocks.
        let row_stride_bytes = if q8_0 { head_dim / 32 * 34 } else { head_dim * 2 };
        let arr = |k: &str| -> Result<Vec<u64>, String> {
            match body.metadata.get(k) {
                Some(GgufValue::Array(a)) => a
                    .iter()
                    .map(|v| v.as_usize().map(|u| u as u64).ok_or_else(|| format!("non-int in {k}")))
                    .collect(),
                _ => Err(format!("missing array metadata {k}")),
            }
        };
        let head_offsets = arr("qwen4exp.ple.head_offsets")?;
        let head_vocab_sizes = arr("qwen4exp.ple.head_vocab_sizes")?;
        let mul = arr("qwen4exp.ple.layer_multipliers")?;
        let num_heads = head_offsets.len();
        if mul.len() < 3 || num_heads == 0 || num_heads != head_vocab_sizes.len() || head_dim == 0 {
            return Err("bad qwen4exp.ple.* metadata".into());
        }
        let f = File::open(engram).map_err(|e| format!("open {}: {e}", engram.display()))?;
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {}: {e}", engram.display()))?;
        let off = t.data_offset as usize;
        let need = rows
            .checked_mul(row_stride_bytes)
            .and_then(|b| b.checked_add(off))
            .ok_or("engram size overflow")?;
        if mmap.len() < need {
            return Err(format!("{} truncated: {} < {need}", engram.display(), mmap.len()));
        }
        Ok(Self {
            mmap,
            shards: vec![(off, rows)],
            shard_rows: rows,
            row_stride_bytes,
            rows,
            cols: head_dim,
            k_bits: 0,
            num_heads,
            head_dim,
            head_offsets,
            head_vocab_sizes,
            multipliers: [mul[0], mul[1], mul[2]],
            head_bias: Vec::new(),
            bf16_raw: true,
            q8_0,
        })
    }

    /// Element `d` of a raw BF16 or Q8_0 row, rounded to f16 (same output precision as the trellis path).
    #[inline]
    fn bf16_at(&self, row: usize, d: usize) -> f16 {
        if self.q8_0 {
            let base = self.row_byte_offset(row) + d / 32 * 34;
            let scale = f16::from_bits(u16::from_le_bytes([self.mmap[base], self.mmap[base + 1]])).to_f32();
            return f16::from_f32(scale * (self.mmap[base + 2 + d % 32] as i8) as f32);
        }
        f16::from_f32(half::bf16::from_bits(self.read_row_u16(row, d)).to_f32())
    }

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

        let (bias_key, bias_m) = find_entry("head_bias")?;
        let (_, off_m) = find_entry("head_offsets")?;
        let (_, voc_m) = find_entry("head_vocab_sizes")?;
        let (_, mul_m) = find_entry("layer_multipliers")?;
        let prefix = bias_key.strip_suffix("head_bias").unwrap_or("");

        // Locate either unsharded `<prefix>trellis` or sequential `<prefix>shard_{0..S-1}.trellis`.
        let mut shard_metas: Vec<SafeTensorMeta> = Vec::new();
        let single_key = format!("{prefix}trellis");
        if let Some(v) = entries.get(&single_key) {
            let meta: SafeTensorMeta =
                serde_json::from_value(v.clone()).map_err(|e| format!("{single_key}: {e}"))?;
            shard_metas.push(meta);
        } else {
            let mut s_idx = 0usize;
            while let Some(v) = entries.get(&format!("{prefix}shard_{s_idx}.trellis")) {
                let meta: SafeTensorMeta = serde_json::from_value(v.clone())
                    .map_err(|e| format!("{prefix}shard_{s_idx}.trellis: {e}"))?;
                shard_metas.push(meta);
                s_idx += 1;
            }
            if shard_metas.is_empty() {
                let (_, m) = find_entry("trellis")?;
                shard_metas.push(m);
            }
        }

        let num_heads = *bias_m.shape.first().ok_or("head_bias missing dim 0")?;
        let head_dim = *bias_m.shape.get(1).ok_or("head_bias missing dim 1")?;
        if head_dim == 0 || !head_dim.is_multiple_of(16) {
            return Err(format!("unexpected PLE head_dim {head_dim} (expected multiple of 16)"));
        }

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
        let head_bias: Vec<f32> = if bias_m.dtype == "BF16" {
            bias_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect()
        } else {
            bias_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect()
        };

        let shard_rows = *shard_metas[0].shape.first().ok_or("trellis missing dim 0")?;
        let cols = *shard_metas[0].shape.get(1).ok_or("trellis missing dim 1")?;
        let words_per_bit = head_dim / 16;
        if shard_rows == 0 || cols <= 1 || !(cols - 1).is_multiple_of(words_per_bit) {
            return Err(format!(
                "unexpected PLE trellis shape ({shard_rows}, {cols}) for head_dim={head_dim}"
            ));
        }
        let k_bits = (cols - 1) / words_per_bit;
        if !(1..=8).contains(&k_bits) {
            return Err(format!("unsupported PLE k_bits={k_bits} (expected 1..=8)"));
        }

        let mut total_rows = 0usize;
        let mut shards = Vec::with_capacity(shard_metas.len());
        for (idx, m) in shard_metas.iter().enumerate() {
            let sr = *m.shape.first().ok_or("shard missing dim 0")?;
            let sc = *m.shape.get(1).ok_or("shard missing dim 1")?;
            if sc != cols || sr == 0 || (idx + 1 < shard_metas.len() && sr != shard_rows) || sr > shard_rows {
                return Err(format!(
                    "inconsistent PLE shard {idx} shape ({sr}, {sc}) vs ({shard_rows}, {cols})"
                ));
            }
            shards.push((data_base + m.data_offsets[0], sr));
            total_rows += sr;
        }
        let _ = load_safetensors_shard;

        Ok(Self {
            mmap,
            shards,
            shard_rows,
            row_stride_bytes: cols * 2,
            rows: total_rows,
            cols,
            k_bits,
            num_heads,
            head_dim,
            head_offsets,
            head_vocab_sizes,
            multipliers,
            head_bias,
            bf16_raw: false,
            q8_0: false,
        })
    }

    pub fn embed_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[inline]
    fn row_byte_offset(&self, row: usize) -> usize {
        let s_idx = row / self.shard_rows;
        let local = row - s_idx * self.shard_rows;
        self.shards[s_idx].0 + local * self.row_stride_bytes
    }

    #[inline]
    fn read_row_u16(&self, row: usize, idx: usize) -> u16 {
        let base = self.row_byte_offset(row) + idx * 2;
        u16::from_le_bytes([self.mmap[base], self.mmap[base + 1]])
    }

    #[inline]
    fn row_symbol(&self, row: usize, jj: isize) -> u32 {
        let words = self.cols - 1;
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
        let mut st = 0u32;
        let mut shift = 0usize;
        let mut back = 0isize;
        while shift < 16 {
            st |= self.row_symbol(row, ii - back) << shift;
            shift += self.k_bits;
            back += 1;
        }
        (st & 0xFFFF) as u16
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
                let byte_off = self.row_byte_offset(row);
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
            if self.bf16_raw {
                for (d, val) in buf[h * self.head_dim..(h + 1) * self.head_dim].iter_mut().enumerate() {
                    *val = self.bf16_at(row, d).to_f32();
                }
                continue;
            }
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
            let base = h * self.head_dim;
            if self.bf16_raw {
                for d in 0..self.head_dim {
                    let hval = self.bf16_at(row, d);
                    out_f16[base + d] = hval.to_bits();
                    if let Some(ref mut f32_slice) = out_f32 {
                        f32_slice[base + d] = hval.to_f32();
                    }
                }
                continue;
            }
            let scale = f16::from_bits(self.read_row_u16(row, 0)).to_f32();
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

    #[inline]
    fn decode_row_f16_into(&self, h: usize, row: usize, syms_buf: &mut [u32], dst16: &mut [u16]) {
        if self.bf16_raw {
            for (d, v) in dst16[..self.head_dim].iter_mut().enumerate() {
                *v = self.bf16_at(row, d).to_bits();
            }
            return;
        }
        let lut = mul1_lut();
        let hd = self.head_dim;
        let k_bits = self.k_bits;
        let mask = (1u32 << k_bits) - 1;
        let words = self.cols - 1;
        let row_bytes = &self.mmap[self.row_byte_offset(row)..self.row_byte_offset(row) + self.cols * 2];
        let scale = f16::from_le_bytes([row_bytes[0], row_bytes[1]]).to_f32();
        let wbytes = &row_bytes[2..];
        for (j, sym) in syms_buf[..hd].iter_mut().enumerate() {
            let bit = j * k_bits;
            let w = bit >> 4;
            let sh = bit & 15;
            let w0 = u16::from_le_bytes([wbytes[w * 2], wbytes[w * 2 + 1]]) as u32;
            let v = if w + 1 < words {
                w0 | ((u16::from_le_bytes([wbytes[(w + 1) * 2], wbytes[(w + 1) * 2 + 1]]) as u32) << 16)
            } else {
                w0
            };
            *sym = (v >> sh) & mask;
        }
        let bias = &self.head_bias[h * hd..(h + 1) * hd];
        let steps = 16usize.div_ceil(k_bits);
        for d in 0..hd {
            let mut st = 0u32;
            for back in 0..steps {
                let idx = (d + hd - back) % hd;
                st |= syms_buf[idx] << (back * k_bits);
            }
            let cb = lut[(st & 0xFFFF) as usize];
            dst16[d] = f16::from_f32(cb * scale + bias[d]).to_bits();
        }
    }

    fn gather_batch_no_advise_impl(
        &self,
        triples: &[(u32, u32, u32)],
        mut out_f32: Option<&mut [f32]>,
        out_f16: &mut [u16],
    ) -> Result<(), String> {
        let expected = self.embed_dim();
        let n = triples.len();
        if out_f16.len() < n * expected || out_f32.as_ref().is_some_and(|s| s.len() < n * expected) {
            return Err(format!("PLE batch out len < {}", n * expected));
        }
        if n == 0 {
            return Ok(());
        }
        if expected > 4096 {
            return Err(format!("PLE embed_dim {expected} > 4096"));
        }
        const CACHE_SLOTS: usize = 512;
        const CACHE_MASK: usize = CACHE_SLOTS - 1;
        let hd = self.head_dim;
        let mut cache_tags = [u64::MAX; CACHE_SLOTS];
        let mut cache_vals = vec![0u16; CACHE_SLOTS * hd];
        let mut syms_vec = vec![0u32; hd];
        let mut local16 = [0u16; 4096];
        let mut local32 = [0.0f32; 4096];
        let mut head_rows = [0usize; 64];

        for (m, &(u0, u1, u2)) in triples.iter().enumerate() {
            self.resolve_head_rows(u0, u1, u2, false, &mut head_rows)?;
            for (h, &row) in head_rows[..self.num_heads].iter().enumerate() {
                let tag = ((h as u64) << 40) | (row as u64);
                let slot = ((row ^ (h.wrapping_mul(131))) & CACHE_MASK) as usize;
                let s_rng = slot * hd..(slot + 1) * hd;
                if cache_tags[slot] != tag {
                    self.decode_row_f16_into(h, row, &mut syms_vec, &mut cache_vals[s_rng.clone()]);
                    cache_tags[slot] = tag;
                }
                local16[h * hd..(h + 1) * hd].copy_from_slice(&cache_vals[s_rng]);
            }
            let rng = m * expected..(m + 1) * expected;
            out_f16[rng.clone()].copy_from_slice(&local16[..expected]);
            if let Some(ref mut f32_slice) = out_f32 {
                for (dst, &bits) in local32[..expected].iter_mut().zip(local16[..expected].iter()) {
                    *dst = f16::from_bits(bits).to_f32();
                }
                f32_slice[rng].copy_from_slice(&local32[..expected]);
            }
        }
        Ok(())
    }

    /// Batch gather `[(u0, u1, u2)]` PLE embeddings into FP16 output using LUT + direct-mapped row cache.
    pub fn gather_batch_f16_no_advise(
        &self,
        triples: &[(u32, u32, u32)],
        out_f16: &mut [u16],
    ) -> Result<(), String> {
        self.gather_batch_no_advise_impl(triples, None, out_f16)
    }

    /// Batch gather `[(u0, u1, u2)]` PLE embeddings into FP32 + FP16 outputs using LUT + direct-mapped row cache.
    pub fn gather_batch_pair_no_advise(
        &self,
        triples: &[(u32, u32, u32)],
        out_f32: &mut [f32],
        out_f16: &mut [u16],
    ) -> Result<(), String> {
        self.gather_batch_no_advise_impl(triples, Some(out_f32), out_f16)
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

    /// `PLE_EXL3=<ngram_embedding.safetensors> PLE_BF16=<engram.gguf> PLE_BODY=<model.gguf> cargo test -p barekrnl-core bf16_engram -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bf16_engram_matches_exl3_trellis() {
        let e = PleNgramTable::open(Path::new(&std::env::var("PLE_EXL3").unwrap())).unwrap();
        let body = crate::formats::gguf::GgufFile::open(Path::new(&std::env::var("PLE_BODY").unwrap())).unwrap();
        let b = PleNgramTable::open_gguf(Path::new(&std::env::var("PLE_BF16").unwrap()), &body).unwrap();
        assert_eq!(e.embed_dim(), b.embed_dim());
        assert_eq!((&e.head_offsets, &e.head_vocab_sizes, e.multipliers), (&b.head_offsets, &b.head_vocab_sizes, b.multipliers));
        let n = e.embed_dim();
        let (mut x, mut y, mut y16) = (vec![0f32; n], vec![0f32; n], vec![0u16; n]);
        let mut min_cos = 1f64;
        for i in 0..200u32 {
            let (u0, u1, u2) = (i * 1237 % 248000, i * 7919 % 248000, i * 104729 % 248000);
            e.gather_token(u0, u1, u2, &mut x).unwrap();
            b.gather_token(u0, u1, u2, &mut y).unwrap();
            b.gather_batch_f16_no_advise(&[(u0, u1, u2)], &mut y16).unwrap();
            assert!(y.iter().zip(&y16).all(|(a, &q)| *a == f16::from_bits(q).to_f32()));
            let (mut d, mut xx, mut yy) = (0f64, 0f64, 0f64);
            for (a, c) in x.iter().zip(&y) {
                d += (*a as f64) * (*c as f64);
                xx += (*a as f64).powi(2);
                yy += (*c as f64).powi(2);
            }
            min_cos = min_cos.min(d / (xx.sqrt() * yy.sqrt()).max(1e-30));
        }
        println!("bf16 engram vs exl3 trellis: min_cos={min_cos:.6} over 200 trigrams");
        assert!(min_cos > 0.95, "min_cos {min_cos}");
    }

    /// `PLE_Q8=<Q8_0 engram.gguf> PLE_BF16=<BF16 engram.gguf> PLE_BODY=<model.gguf> cargo test -p barekrnl-core q8_engram -- --ignored --nocapture`
    /// unsloth publishes relative RMSE 0.0053 for the Q8_0 table against BF16.
    #[test]
    #[ignore]
    fn q8_engram_matches_bf16() {
        let body = crate::formats::gguf::GgufFile::open(Path::new(&std::env::var("PLE_BODY").unwrap())).unwrap();
        let q = PleNgramTable::open_gguf(Path::new(&std::env::var("PLE_Q8").unwrap()), &body).unwrap();
        let b = PleNgramTable::open_gguf(Path::new(&std::env::var("PLE_BF16").unwrap()), &body).unwrap();
        assert!(q.q8_0 && !b.q8_0);
        let n = b.embed_dim();
        let (mut x, mut y) = (vec![0f32; n], vec![0f32; n]);
        let (mut err, mut reference) = (0f64, 0f64);
        for i in 0..2000u32 {
            let (u0, u1, u2) = (i * 1237 % 248000, i * 7919 % 248000, i * 104729 % 248000);
            b.gather_token(u0, u1, u2, &mut x).unwrap();
            q.gather_token(u0, u1, u2, &mut y).unwrap();
            for (a, c) in x.iter().zip(&y) {
                err += ((*a - *c) as f64).powi(2);
                reference += (*a as f64).powi(2);
            }
        }
        let rel_rmse = (err / reference.max(1e-30)).sqrt();
        println!("q8_0 engram vs bf16: rel_rmse={rel_rmse:.6} over 2000 trigrams");
        assert!(rel_rmse < 0.01, "rel_rmse {rel_rmse}");
    }

    #[test]
    fn test_decode_fp8_e4m3fn() {
        assert_eq!(decode_fp8_e4m3fn(0x00), 0.0);
        assert_eq!(decode_fp8_e4m3fn(0x7F), 0.0);
        assert!((decode_fp8_e4m3fn(0x38) - 1.0).abs() < 1e-6);
        assert!((decode_fp8_e4m3fn(0xC0) - (-2.0)).abs() < 1e-6);
    }

    #[test]
    fn test_sharded_ple_head128_w65_and_head256_k4() {
        use std::io::Write;
        for (head_dim, k_bits, num_shards, shard_rows) in [(128usize, 8usize, 2usize, 4usize), (256, 4, 1, 8)] {
            let num_heads = 2usize;
            let cols = 1 + (head_dim / 16) * k_bits;
            let mut body = Vec::<u8>::new();
            let mut hdr = serde_json::Map::new();
            let mut push_t = |name: &str, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
                let start = body.len();
                body.extend_from_slice(bytes);
                let end = body.len();
                hdr.insert(
                    name.to_string(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
                );
            };
            let bias = vec![0u8; num_heads * head_dim * 2];
            push_t("m.head_bias", "F16", vec![num_heads, head_dim], &bias);
            let mut offs = Vec::new();
            let mut vocs = Vec::new();
            for h in 0..num_heads {
                let rows_per_h = (num_shards * shard_rows) / num_heads;
                offs.extend_from_slice(&((h * rows_per_h) as i64).to_le_bytes());
                vocs.extend_from_slice(&(rows_per_h as i64).to_le_bytes());
            }
            push_t("m.head_offsets", "I64", vec![num_heads], &offs);
            push_t("m.head_vocab_sizes", "I64", vec![num_heads], &vocs);
            let mults: Vec<u8> = [3u64, 5u64, 7u64].iter().flat_map(|v| v.to_le_bytes()).collect();
            push_t("m.layer_multipliers", "I64", vec![3], &mults);
            for s in 0..num_shards {
                let mut tr = Vec::with_capacity(shard_rows * cols * 2);
                for r in 0..shard_rows {
                    tr.extend_from_slice(&f16::from_f32(1.0).to_le_bytes());
                    for _ in 1..cols {
                        tr.extend_from_slice(&((s * 17 + r * 3 + 1) as u16).to_le_bytes());
                    }
                }
                let tname = if num_shards == 1 {
                    "m.trellis".to_string()
                } else {
                    format!("m.shard_{s}.trellis")
                };
                push_t(&tname, "I16", vec![shard_rows, cols], &tr);
            }
            let hbytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
            let tmp = std::env::temp_dir().join(format!("ple_test_h{head_dim}_k{k_bits}.safetensors"));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
                f.write_all(&hbytes).unwrap();
                f.write_all(&body).unwrap();
            }
            let tbl = PleNgramTable::open(&tmp).unwrap();
            let mut out = vec![0.0f32; tbl.embed_dim()];
            tbl.gather_token(5, 7, 11, &mut out).unwrap();
            assert_eq!(out.len(), num_heads * head_dim);

            let triples = vec![(5, 7, 11), (13, 17, 19), (5, 7, 11), (2, 3, 5), (13, 17, 19)];
            let d = tbl.embed_dim();
            let mut ref_f16 = vec![0u16; triples.len() * d];
            let mut ref_f32 = vec![0.0f32; triples.len() * d];
            let mut ref_only_f16 = vec![0u16; triples.len() * d];
            for (i, &(u0, u1, u2)) in triples.iter().enumerate() {
                tbl.gather_token_pair_no_advise(u0, u1, u2, &mut ref_f32[i * d..(i + 1) * d], &mut ref_f16[i * d..(i + 1) * d]).unwrap();
                tbl.gather_token_f16_no_advise(u0, u1, u2, &mut ref_only_f16[i * d..(i + 1) * d]).unwrap();
            }
            let mut batch_f16 = vec![0u16; triples.len() * d];
            let mut batch_f32 = vec![0.0f32; triples.len() * d];
            let mut batch_only_f16 = vec![0u16; triples.len() * d];
            tbl.gather_batch_pair_no_advise(&triples, &mut batch_f32, &mut batch_f16).unwrap();
            tbl.gather_batch_f16_no_advise(&triples, &mut batch_only_f16).unwrap();
            assert_eq!(batch_f16, ref_f16);
            assert_eq!(batch_only_f16, ref_only_f16);
            assert_eq!(
                batch_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let _ = std::fs::remove_file(&tmp);
        }
    }
}
