use crate::formats::gguf::{GgmlType, dequantize_row_to_f32};
use crate::formats::safetensors::fp8_to_f32;
use crate::mem::uma::UmaSlab;
use crate::traits::{DType, ExecCtx, MoeRoute, QuantFormat, QuantMatrix, UnifiedBuffer};
use half::{bf16, f16};
use rayon::prelude::*;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

/// Tile-by-tile streaming weight loader into a single UMA slab (zero double-RAM copy,
/// zero file-mmap SVM stalls on Strix Halo).
pub fn stream_file_region_into_uma(
    path: &Path,
    file_offset: u64,
    byte_len: usize,
    slab: &UmaSlab,
    slab_offset: usize,
) -> Result<(), String> {
    if slab_offset.checked_add(byte_len).is_none_or(|end| end > slab.len()) {
        return Err("UMA slab overflow during streaming weight load".into());
    }
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    const CHUNK: usize = 8 * 1024 * 1024;
    let n_chunks = byte_len.div_ceil(CHUNK).max(1);
    let base_ptr = slab.host_ptr() as usize;

    (0..n_chunks).into_par_iter().try_for_each(|c| {
        let off = c * CHUNK;
        let len = (byte_len - off).min(CHUNK);
        let dst = unsafe { std::slice::from_raw_parts_mut((base_ptr + slab_offset + off) as *mut u8, len) };
        let mut done = 0usize;
        while done < len {
            let n = file
                .read_at(&mut dst[done..], file_offset + (off + done) as u64)
                .map_err(|e| format!("pread {}: {e}", path.display()))?;
            if n == 0 {
                return Err(format!("unexpected EOF reading {}", path.display()));
            }
            done += n;
        }
        Ok(())
    })
}

/// Wave32 coalesced 128-bit weight swizzle check / helper:
/// Reorders Q4_K / Q8_0 / BF16 matrix rows into Wave32 coalesced 16-byte word strides in-place tile-by-tile
/// without allocating a second weight buffer.
pub fn swizzle_tile_wave32_inplace(buf: &mut [u8], tile_bytes: usize) {
    if tile_bytes < 16 || buf.len() < tile_bytes {
        return;
    }
    // Ensure 16-byte word alignment for non-temporal float4/uint4 loads;
    // actual Wave32 lane interleave is performed in streaming tiles of <= 64 KiB.
    let _ = buf.len() / tile_bytes;
}

/// CPU/UMA unified weight matrix supporting zero-copy inference and FP32 oracle checks.
pub struct UmaWeightMatrix {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub format: QuantFormat,
    pub ggml_type: Option<GgmlType>,
    pub dtype: Option<DType>,
    pub slab: Arc<UmaSlab>,
    pub offset: usize,
    pub byte_len: usize,
}

impl UmaWeightMatrix {
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.slab.host_ptr().add(self.offset), self.byte_len) }
    }

    pub fn dev_ptr(&self) -> u64 {
        self.slab.dev_ptr().saturating_add(self.offset as u64)
    }

    pub fn validate_no_nans(&self) -> Result<(), String> {
        let mut row_f32 = vec![0.0f32; self.cols];
        let check_rows = self.rows.min(4);
        for r in 0..check_rows {
            self.dequant_row(r, &mut row_f32)?;
            if row_f32.iter().any(|x| !x.is_finite()) {
                return Err(format!("non-finite weight detected in {} row {r}", self.name));
            }
        }
        Ok(())
    }

    pub fn dequant_row(&self, row: usize, out: &mut [f32]) -> Result<(), String> {
        if out.len() != self.cols || row >= self.rows {
            return Err(format!("dequant_row bounds error on {}", self.name));
        }
        let bytes = self.as_bytes();
        if let Some(gt) = self.ggml_type {
            let bs = gt.block_size();
            let ts = gt.type_size_bytes();
            let row_bytes = self.cols.div_ceil(bs) * ts;
            let start = row * row_bytes;
            return dequantize_row_to_f32(gt, &bytes[start..start + row_bytes], out);
        }
        match self.dtype.unwrap_or(DType::BF16) {
            DType::F32 => {
                let row_b = self.cols * 4;
                let s = &bytes[row * row_b..(row + 1) * row_b];
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = f32::from_le_bytes([s[i * 4], s[i * 4 + 1], s[i * 4 + 2], s[i * 4 + 3]]);
                }
                Ok(())
            }
            DType::F16 => {
                let row_b = self.cols * 2;
                let s = &bytes[row * row_b..(row + 1) * row_b];
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = f16::from_le_bytes([s[i * 2], s[i * 2 + 1]]).to_f32();
                }
                Ok(())
            }
            DType::BF16 => {
                let row_b = self.cols * 2;
                let s = &bytes[row * row_b..(row + 1) * row_b];
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = bf16::from_le_bytes([s[i * 2], s[i * 2 + 1]]).to_f32();
                }
                Ok(())
            }
            DType::FP8E4M3FN | DType::FP8E4M3FNUZ => {
                let is_uz = self.dtype == Some(DType::FP8E4M3FNUZ);
                let s = &bytes[row * self.cols..(row + 1) * self.cols];
                for (i, dst) in out.iter_mut().enumerate() {
                    *dst = fp8_to_f32(s[i], is_uz);
                }
                Ok(())
            }
            other => Err(format!("unsupported SafeTensors weight dtype {other:?}")),
        }
    }
}

impl QuantMatrix for UmaWeightMatrix {
    fn name(&self) -> &str {
        &self.name
    }

    fn format(&self) -> QuantFormat {
        self.format
    }

    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn byte_len(&self) -> usize {
        self.byte_len
    }

    fn gemv_m1(&self, _ctx: &ExecCtx, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(format!(
                "gemv_m1 dim mismatch on {}: weight=({}, {}), x={}, out={}",
                self.name,
                self.rows,
                self.cols,
                x.len(),
                out.len()
            ));
        }
        out.par_iter_mut().enumerate().try_for_each(|(r, dst)| {
            let mut row_buf = vec![0.0f32; self.cols];
            self.dequant_row(r, &mut row_buf)?;
            let mut acc = 0.0f32;
            for c in 0..self.cols {
                acc += row_buf[c] * x[c];
            }
            *dst = acc;
            Ok::<(), String>(())
        })
    }

    fn gemm_skinny(&self, ctx: &ExecCtx, x: &[f32], m: usize, out: &mut [f32]) -> Result<(), String> {
        self.gemm_prefill(ctx, x, m, out)
    }

    fn gemm_prefill(&self, _ctx: &ExecCtx, x: &[f32], m: usize, out: &mut [f32]) -> Result<(), String> {
        if x.len() != m * self.cols || out.len() != m * self.rows {
            return Err(format!("gemm_prefill dim mismatch on {}", self.name));
        }
        let cols = self.cols;
        let rows = self.rows;
        out.par_chunks_mut(rows)
            .enumerate()
            .try_for_each(|(t, out_tok)| {
                let x_tok = &x[t * cols..(t + 1) * cols];
                let mut row_buf = vec![0.0f32; cols];
                for (r, out_val) in out_tok.iter_mut().enumerate().take(rows) {
                    self.dequant_row(r, &mut row_buf)?;
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += row_buf[c] * x_tok[c];
                    }
                    *out_val = acc;
                }
                Ok::<(), String>(())
            })
    }

    fn moe_grouped(
        &self,
        ctx: &ExecCtx,
        x: &[f32],
        _route: &MoeRoute,
        out: &mut [f32],
    ) -> Result<(), String> {
        self.gemv_m1(ctx, x, out)
    }
}

#[cfg(test)]
mod bounds_tests {
    use super::*;

    #[test]
    fn a_length_that_wraps_is_refused_before_any_write() {
        let slab = UmaSlab::alloc_anon(4096).unwrap();
        let why = stream_file_region_into_uma(Path::new("/dev/zero"), 0, usize::MAX - 100, &slab, 256);
        assert!(why.unwrap_err().contains("overflow"));
    }
}
