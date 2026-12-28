//! The matrix products of a pass, and views of its F32 scratch as F16.

use barekrnl_hip::{DeviceSlice, DeviceSliceMut, F16, Stream};
use barekrnl_nemochonk_kernels as k;
use barekrnl_nemochonk_kernels::sizes;

use crate::device_weights::{Columns, Dense, DenseValues, Q8};
use crate::error::{Error, Result, launched};

pub(crate) use sizes::{EPILOGUE_ADD as ADD, EPILOGUE_RELU2 as RELU2, EPILOGUE_STORE as STORE};

/// Rows of activations and the values from one to the next.
pub(crate) type In<'a, T = f32> = (DeviceSlice<'a, T>, usize);
pub(crate) type Out<'a, T = f32> = (DeviceSliceMut<'a, T>, usize);

/// What a pass is: its products and the kernels around them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Prompt rows, through GEMMs on F16 activations.
    Prompt,
    /// Decode and verification rows, through GEMVs.
    Step,
}

fn misaligned() -> Error {
    Error::Failed("nemochonk: misaligned scratch".into())
}

/// F32 scratch that holds F16 values.
pub(crate) fn f16(x: DeviceSlice<'_, f32>) -> Result<DeviceSlice<'_, F16>> {
    x.cast().ok_or_else(misaligned)
}

pub(crate) fn f16_mut(x: DeviceSliceMut<'_, f32>) -> Result<DeviceSliceMut<'_, F16>> {
    x.cast().ok_or_else(misaligned)
}

/// F16 rows as the F32 values `copy_regions` moves.
pub(crate) fn halves(x: DeviceSlice<'_, F16>) -> Result<DeviceSlice<'_, f32>> {
    x.cast().ok_or_else(misaligned)
}

pub(crate) fn halves_mut(x: DeviceSliceMut<'_, F16>) -> Result<DeviceSliceMut<'_, f32>> {
    x.cast().ok_or_else(misaligned)
}

/// An output a launch writes as F16 if `half`, else as F32.
pub(crate) type Output<'a> = (
    Option<DeviceSliceMut<'a, f32>>,
    Option<DeviceSliceMut<'a, F16>>,
);

pub(crate) fn output(x: DeviceSliceMut<'_, f32>, half: bool) -> Result<Output<'_>> {
    Ok(if half {
        (None, Some(f16_mut(x)?))
    } else {
        (Some(x), None)
    })
}

impl Q8<'_> {
    /// `y = W x` for `rows` rows as `kind` computes it (`Mm`).
    pub fn mm(
        self,
        stream: &Stream,
        kind: Kind,
        x: In<'_>,
        y: Out<'_>,
        rows: usize,
        epilogue: u32,
    ) -> Result<()> {
        let launch = match kind {
            Kind::Prompt => k::gemm_q8,
            Kind::Step => k::gemv_q8,
        };
        let ((x, ldx), (y, ldy)) = (x, y);
        launched(launch(
            stream,
            self.qs,
            self.d,
            self.n as u32,
            self.k as u32,
            self.ldq as u32,
            x,
            ldx as u32,
            y,
            ldy as u32,
            rows as u32,
            epilogue,
        ))
    }

    /// The prompt GEMM on F16 activations.
    pub fn gemm16(
        self,
        stream: &Stream,
        (x, ldx): In<'_, F16>,
        (y, ldy): Out<'_>,
        rows: usize,
        epilogue: u32,
    ) -> Result<()> {
        launched(k::gemm_q8_f16x(
            stream,
            self.qs,
            self.d,
            self.n as u32,
            self.k as u32,
            self.ldq as u32,
            x,
            ldx as u32,
            y,
            ldy as u32,
            rows as u32,
            epilogue,
        ))
    }

    /// The prompt GEMM from and to F16 activations.
    pub fn gemm16_to16(
        self,
        stream: &Stream,
        (x, ldx): In<'_, F16>,
        (y, ldy): Out<'_, F16>,
        rows: usize,
        epilogue: u32,
    ) -> Result<()> {
        launched(k::gemm_q8_f16xy(
            stream,
            self.qs,
            self.d,
            self.n as u32,
            self.k as u32,
            self.ldq as u32,
            x,
            ldx as u32,
            y,
            ldy as u32,
            rows as u32,
            epilogue,
        ))
    }

    /// The prompt GEMM to F16 activations.
    pub fn gemm_to16(
        self,
        stream: &Stream,
        (x, ldx): In<'_>,
        (y, ldy): Out<'_, F16>,
        rows: usize,
    ) -> Result<()> {
        launched(k::gemm_q8_f16y(
            stream,
            self.qs,
            self.d,
            self.n as u32,
            self.k as u32,
            self.ldq as u32,
            x,
            ldx as u32,
            y,
            ldy as u32,
            rows as u32,
        ))
    }
}

impl Dense<'_> {
    /// `y = W x` into rows of `n` (`GemvDense`, and `GemmBf16Split` if
    /// `split` and the weights are BF16).
    pub fn mm(
        self,
        stream: &Stream,
        split: bool,
        (x, ldx): In<'_>,
        y: DeviceSliceMut<'_, f32>,
        rows: usize,
    ) -> Result<()> {
        let (n, cols, ldx, rows) = (self.n as u32, self.k as u32, ldx as u32, rows as u32);
        launched(match self.w {
            DenseValues::Bf16(w) if split => {
                k::gemm_bf16_split(stream, w, n, cols, x, ldx, y, n, rows)
            }
            DenseValues::Bf16(w) => k::gemv_dense_bf16(stream, w, n, cols, x, ldx, y, n, rows),
            DenseValues::F32(w) => k::gemv_dense(stream, w, n, cols, x, ldx, y, n, rows),
        })
    }
}

impl Columns {
    /// `y = W x` that skips zero inputs, for at most
    /// [`sizes::COL_GEMV_ROWS`] rows (`ColGemvQ8`).
    pub fn mm(
        &self,
        stream: &Stream,
        (x, ldx): In<'_>,
        (y, ldy): Out<'_>,
        rows: usize,
        scratch: DeviceSliceMut<'_, f32>,
    ) -> Result<()> {
        launched(k::col_gemv_q8(
            stream,
            self.qs.view(),
            self.d.view(),
            self.n as u32,
            self.k as u32,
            x,
            ldx as u32,
            y,
            ldy as u32,
            rows as u32,
            scratch,
        ))
    }
}
