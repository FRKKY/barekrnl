use crate::gpu_runner::{HipDevBuf, HipRuntime};
use crate::hip_ffi::HipStream;
use crate::qwen4_model::GpuExl3Weight;
use barekrnl_core::formats::ModelFormatKind;
use barekrnl_core::traits::QuantFormat;
use std::os::raw::c_void;
use std::sync::Arc;

/// Quantization-agnostic dense projection contract decoupled from EXL3.
pub trait DenseLinearWeight: Send + Sync {
    fn format(&self) -> QuantFormat;
    fn dims(&self) -> (usize, usize);
    fn gemm_m(
        &self,
        rt: &HipRuntime,
        x_m_dev: u64,
        y_m_dev: u64,
        m_toks: usize,
        stream: HipStream,
    ) -> Result<(), String>;
}

/// Quantization-agnostic grouped MoE projection contract.
pub trait GroupedMoEWeight: Send + Sync {
    fn format(&self) -> QuantFormat;
    fn dims(&self) -> (usize, usize, usize);
    fn grouped_gemm_m(
        &self,
        rt: &HipRuntime,
        expert_ptrs_dev: u64,
        expert_ids_dev: u64,
        expert_weights_dev: u64,
        tok_ids_dev: u64,
        x_m_dev: u64,
        y_out_m_dev: u64,
        n_pairs: usize,
        stream: HipStream,
    ) -> Result<(), String>;
}

/// Format-level quantization backend abstraction (EXL3, GGUF, SafeTensors).
pub trait QuantBackend: Send + Sync {
    fn kind(&self) -> ModelFormatKind;
    fn name(&self) -> &str;
    fn supports_format(&self, fmt: QuantFormat) -> bool;
}

/// Row-major quantized dense weight backed by Wave32 `tile_loaders.hsaco` kernels.
pub struct TileDenseWeight {
    pub data: Arc<HipDevBuf>,
    pub format: QuantFormat,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_stride_bytes: usize,
}

impl TileDenseWeight {
    pub fn row_bytes_for(fmt: QuantFormat, in_dim: usize) -> Result<usize, String> {
        match fmt {
            QuantFormat::Q8_0 => Ok(in_dim.div_ceil(32) * 34),
            QuantFormat::Q4_K => Ok(in_dim.div_ceil(256) * 144),
            QuantFormat::Q6_K => Ok(in_dim.div_ceil(256) * 210),
            QuantFormat::F16 | QuantFormat::BF16 => Ok(in_dim * 2),
            QuantFormat::FP8E4M3FN | QuantFormat::FP8E4M3FNUZ => Ok(in_dim),
            other => Err(format!("TileDenseWeight unsupported format {other:?}")),
        }
    }

    fn kernel_name(fmt: QuantFormat) -> Result<&'static str, String> {
        match fmt {
            QuantFormat::Q8_0 => Ok("tile_gemm_m8_q8_0_f32"),
            QuantFormat::Q4_K => Ok("tile_gemm_m8_q4_k_f32"),
            QuantFormat::Q6_K => Ok("tile_gemm_m8_q6_k_f32"),
            QuantFormat::F16 => Ok("tile_gemm_m8_f16_f32"),
            QuantFormat::BF16 => Ok("tile_gemm_m8_bf16_f32"),
            QuantFormat::FP8E4M3FN => Ok("tile_gemm_m8_fp8_fn_f32"),
            QuantFormat::FP8E4M3FNUZ => Ok("tile_gemm_m8_fp8_fnuz_f32"),
            other => Err(format!("no tile_gemm kernel for {other:?}")),
        }
    }
}

impl DenseLinearWeight for TileDenseWeight {
    fn format(&self) -> QuantFormat {
        self.format
    }

    fn dims(&self) -> (usize, usize) {
        (self.in_dim, self.out_dim)
    }

    fn gemm_m(
        &self,
        rt: &HipRuntime,
        x_m_dev: u64,
        y_m_dev: u64,
        m_toks: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if m_toks == 0 {
            return Ok(());
        }
        let kname = Self::kernel_name(self.format)?;
        let gx = (self.out_dim as u32).div_ceil(8);
        let mut od = self.out_dim as i32;
        let mut id = self.in_dim as i32;
        let mut rsb = self.row_stride_bytes as i32;
        let mut wp = self.data.ptr;

        let mut offset = 0usize;
        while offset < m_toks {
            let chunk = (m_toks - offset).min(8);
            let mut xp = x_m_dev + (offset * self.in_dim * 4) as u64;
            let mut yp = y_m_dev + (offset * self.out_dim * 4) as u64;
            let mut mi = chunk as i32;
            let mut args = [
                &mut wp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut od as *mut _ as *mut c_void,
                &mut id as *mut _ as *mut c_void,
                &mut rsb as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
            ];
            rt.launch_kernel(kname, (gx, 1, 1), (256, 1, 1), 0, stream, &mut args)?;
            offset += chunk;
        }
        Ok(())
    }
}

/// EXL3 wrapper implementing the unified `DenseLinearWeight` trait.
pub struct Exl3LinearWeight {
    pub weight: Arc<GpuExl3Weight>,
    pub xh_f16_scratch: u64,
    pub partial_scratch: u64,
}

impl DenseLinearWeight for Exl3LinearWeight {
    fn format(&self) -> QuantFormat {
        QuantFormat::EXL3
    }

    fn dims(&self) -> (usize, usize) {
        (self.weight.in_dim, self.weight.out_dim)
    }

    fn gemm_m(
        &self,
        rt: &HipRuntime,
        x_m_dev: u64,
        y_m_dev: u64,
        m_toks: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        let w = &self.weight;
        for m in 0..m_toks {
            let x_ptr = x_m_dev + (m * w.in_dim * 4) as u64;
            let y_ptr = y_m_dev + (m * w.out_dim * 4) as u64;
            rt.launch_exl3_matvec_mode(
                w.trellis.ptr,
                w.suh.as_ref().map_or(0, |b| b.ptr),
                w.svh.as_ref().map_or(0, |b| b.ptr),
                x_ptr,
                self.xh_f16_scratch,
                self.partial_scratch,
                y_ptr,
                w.in_dim as i32,
                w.out_dim as i32,
                w.k2 as i32,
                w.cb_id,
                w.split_k as i32,
                w.is_front,
                stream,
            )?;
        }
        Ok(())
    }
}

/// Grouped MoE weight backed by Wave32 `tile_moe_grouped_*` kernels.
pub struct TileGroupedMoEWeight {
    pub format: QuantFormat,
    pub num_experts: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_stride_bytes: usize,
}

impl TileGroupedMoEWeight {
    fn kernel_name(fmt: QuantFormat) -> Result<&'static str, String> {
        match fmt {
            QuantFormat::Q8_0 => Ok("tile_moe_grouped_q8_0_f32"),
            QuantFormat::Q4_K => Ok("tile_moe_grouped_q4_k_f32"),
            QuantFormat::Q6_K => Ok("tile_moe_grouped_q6_k_f32"),
            QuantFormat::F16 => Ok("tile_moe_grouped_f16_f32"),
            QuantFormat::BF16 => Ok("tile_moe_grouped_bf16_f32"),
            QuantFormat::FP8E4M3FN => Ok("tile_moe_grouped_fp8_fn_f32"),
            other => Err(format!("no tile_moe_grouped kernel for {other:?}")),
        }
    }
}

impl GroupedMoEWeight for TileGroupedMoEWeight {
    fn format(&self) -> QuantFormat {
        self.format
    }

    fn dims(&self) -> (usize, usize, usize) {
        (self.num_experts, self.in_dim, self.out_dim)
    }

    fn grouped_gemm_m(
        &self,
        rt: &HipRuntime,
        expert_ptrs_dev: u64,
        expert_ids_dev: u64,
        expert_weights_dev: u64,
        tok_ids_dev: u64,
        x_m_dev: u64,
        y_out_m_dev: u64,
        n_pairs: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if n_pairs == 0 {
            return Ok(());
        }
        let kname = Self::kernel_name(self.format)?;
        let (mut ep, mut ei, mut ew, mut ti) =
            (expert_ptrs_dev, expert_ids_dev, expert_weights_dev, tok_ids_dev);
        let (mut xp, mut yp) = (x_m_dev, y_out_m_dev);
        let (mut od, mut id, mut rsb, mut np) = (
            self.out_dim as i32,
            self.in_dim as i32,
            self.row_stride_bytes as i32,
            n_pairs as i32,
        );
        let mut args = [
            &mut ep as *mut _ as *mut c_void,
            &mut ei as *mut _ as *mut c_void,
            &mut ew as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut yp as *mut _ as *mut c_void,
            &mut od as *mut _ as *mut c_void,
            &mut id as *mut _ as *mut c_void,
            &mut rsb as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
        ];
        rt.launch_kernel(
            kname,
            ((self.out_dim as u32).div_ceil(8), n_pairs as u32, 1),
            (256, 1, 1),
            0,
            stream,
            &mut args,
        )
    }
}

pub struct Exl3Backend;
impl QuantBackend for Exl3Backend {
    fn kind(&self) -> ModelFormatKind {
        ModelFormatKind::Exl3
    }
    fn name(&self) -> &str {
        "exl3"
    }
    fn supports_format(&self, fmt: QuantFormat) -> bool {
        fmt == QuantFormat::EXL3
    }
}

pub struct GgufBackend;
impl QuantBackend for GgufBackend {
    fn kind(&self) -> ModelFormatKind {
        ModelFormatKind::Gguf
    }
    fn name(&self) -> &str {
        "gguf"
    }
    fn supports_format(&self, fmt: QuantFormat) -> bool {
        matches!(
            fmt,
            QuantFormat::Q8_0 | QuantFormat::Q4_K | QuantFormat::Q6_K | QuantFormat::F16 | QuantFormat::BF16
        )
    }
}

/// Batched NVFP4 bit-plane dense linear weight backed by `nvfp4_bpsp_gemm_m_k` / `nvfp4_bpsp_gemv_k`.
pub struct Nvfp4DenseWeight {
    pub plane_h: Arc<HipDevBuf>,
    pub plane_l: Arc<HipDevBuf>,
    pub scales_e4m3: Arc<HipDevBuf>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub use_plane_l: bool,
}

impl DenseLinearWeight for Nvfp4DenseWeight {
    fn format(&self) -> QuantFormat {
        QuantFormat::MXFP4
    }

    fn dims(&self) -> (usize, usize) {
        (self.in_dim, self.out_dim)
    }

    fn gemm_m(
        &self,
        rt: &HipRuntime,
        x_m_dev: u64,
        y_m_dev: u64,
        m_toks: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if m_toks == 0 {
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < m_toks {
            let chunk = (m_toks - offset).min(8);
            let xp = x_m_dev + (offset * self.in_dim * 4) as u64;
            let yp = y_m_dev + (offset * self.out_dim * 4) as u64;
            if chunk == 1 {
                rt.launch_nvfp4_bpsp_gemv(
                    self.plane_h.ptr,
                    self.plane_l.ptr,
                    self.scales_e4m3.ptr,
                    xp,
                    yp,
                    self.out_dim as i32,
                    self.in_dim as i32,
                    self.use_plane_l,
                    stream,
                )?;
            } else {
                rt.launch_nvfp4_bpsp_gemm_m(
                    self.plane_h.ptr,
                    self.plane_l.ptr,
                    self.scales_e4m3.ptr,
                    xp,
                    yp,
                    self.out_dim as i32,
                    self.in_dim as i32,
                    self.use_plane_l,
                    chunk as i32,
                    stream,
                )?;
            }
            offset += chunk;
        }
        Ok(())
    }
}

pub struct Nvfp4Backend;
impl QuantBackend for Nvfp4Backend {
    fn kind(&self) -> ModelFormatKind {
        ModelFormatKind::Nvfp4
    }
    fn name(&self) -> &str {
        "nvfp4"
    }
    fn supports_format(&self, fmt: QuantFormat) -> bool {
        matches!(fmt, QuantFormat::MXFP4 | QuantFormat::FP8E4M3FN)
    }
}

pub struct SafeTensorsBackend;
impl QuantBackend for SafeTensorsBackend {
    fn kind(&self) -> ModelFormatKind {
        ModelFormatKind::SafeTensors
    }
    fn name(&self) -> &str {
        "safetensors"
    }
    fn supports_format(&self, fmt: QuantFormat) -> bool {
        matches!(
            fmt,
            QuantFormat::F16 | QuantFormat::BF16 | QuantFormat::FP8E4M3FN | QuantFormat::FP8E4M3FNUZ
        )
    }
}

/// Unified dense linear weight abstraction across EXL3, tile-quantized GGUF/SafeTensors, and NVFP4.
pub enum QuantWeight {
    Exl3(Exl3LinearWeight),
    Tile(TileDenseWeight),
    Nvfp4(Nvfp4DenseWeight),
}

impl DenseLinearWeight for QuantWeight {
    fn format(&self) -> QuantFormat {
        match self {
            Self::Exl3(w) => w.format(),
            Self::Tile(w) => w.format(),
            Self::Nvfp4(w) => w.format(),
        }
    }

    fn dims(&self) -> (usize, usize) {
        match self {
            Self::Exl3(w) => w.dims(),
            Self::Tile(w) => w.dims(),
            Self::Nvfp4(w) => w.dims(),
        }
    }

    fn gemm_m(
        &self,
        rt: &HipRuntime,
        x_m_dev: u64,
        y_m_dev: u64,
        m_toks: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        match self {
            Self::Exl3(w) => w.gemm_m(rt, x_m_dev, y_m_dev, m_toks, stream),
            Self::Tile(w) => w.gemm_m(rt, x_m_dev, y_m_dev, m_toks, stream),
            Self::Nvfp4(w) => w.gemm_m(rt, x_m_dev, y_m_dev, m_toks, stream),
        }
    }
}

/// Returns the registered `QuantBackend` handler for a model format kind.
pub fn backend_for_kind(kind: ModelFormatKind) -> Box<dyn QuantBackend> {
    match kind {
        ModelFormatKind::Exl3 => Box::new(Exl3Backend),
        ModelFormatKind::Gguf => Box::new(GgufBackend),
        ModelFormatKind::Nvfp4 => Box::new(Nvfp4Backend),
        ModelFormatKind::SafeTensors => Box::new(SafeTensorsBackend),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_dispatch_covers_all_quant_formats() {
        let exl3 = backend_for_kind(ModelFormatKind::Exl3);
        assert_eq!(exl3.name(), "exl3");
        assert!(exl3.supports_format(QuantFormat::EXL3));

        let gguf = backend_for_kind(ModelFormatKind::Gguf);
        assert_eq!(gguf.name(), "gguf");
        for fmt in [
            QuantFormat::Q8_0,
            QuantFormat::Q4_K,
            QuantFormat::Q6_K,
            QuantFormat::F16,
            QuantFormat::BF16,
        ] {
            assert!(gguf.supports_format(fmt), "gguf missing {fmt:?}");
        }

        let st = backend_for_kind(ModelFormatKind::SafeTensors);
        assert_eq!(st.name(), "safetensors");
        for fmt in [
            QuantFormat::F16,
            QuantFormat::BF16,
            QuantFormat::FP8E4M3FN,
            QuantFormat::FP8E4M3FNUZ,
        ] {
            assert!(st.supports_format(fmt), "safetensors missing {fmt:?}");
        }

        let nvfp4 = backend_for_kind(ModelFormatKind::Nvfp4);
        assert_eq!(nvfp4.name(), "nvfp4");
        assert!(nvfp4.supports_format(QuantFormat::MXFP4));
        assert!(nvfp4.supports_format(QuantFormat::FP8E4M3FN));
    }

    #[test]
    fn tile_row_bytes_match_ggml_and_fp_layouts() {
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::Q8_0, 256).unwrap(), 8 * 34);
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::Q4_K, 256).unwrap(), 144);
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::Q6_K, 256).unwrap(), 210);
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::F16, 256).unwrap(), 512);
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::BF16, 256).unwrap(), 512);
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::FP8E4M3FN, 256).unwrap(), 256);
        assert_eq!(TileDenseWeight::row_bytes_for(QuantFormat::FP8E4M3FNUZ, 256).unwrap(), 256);
    }
}
