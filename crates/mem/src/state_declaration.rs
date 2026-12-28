//! The session state a model declares and the core allocates
//! (`src/mem/state_declaration.{hpp,cpp}`).

use crate::account::RegionShape;
use crate::ledger::PAGE_BYTES;

/// How a buffer of session state takes memory (`StateKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateKind {
    /// Rows that grow with the context: full or compressed K/V, indexer keys,
    /// MTP K/V, scratch whose size follows the depth. One fixed address for
    /// the whole context, pages mapped as rows are written, charged to the
    /// session's [`crate::StateAccount`] (`tokens_per_row` tokens per row).
    Context,
    /// Rows at a fixed address, backed whole when the session is created:
    /// small row buffers whose pages checkpoints share like the K/V's.
    Whole,
    /// State of a fixed size per session (recurrent, convolution, rings,
    /// control blocks, draft rows): one device allocation, zeroed.
    Fixed,
}

/// One declared buffer (`StateBuffer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateBuffer {
    pub kind: StateKind,
    /// [`StateKind::Fixed`]: one row of the buffer's bytes.
    pub shape: RegionShape,
    pub tokens_per_row: usize,
}

/// Index of a buffer in its declaration, in the order it was declared
/// (`StateBufferId`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StateBufferId(usize);

impl StateBufferId {
    pub const fn index(self) -> usize {
        self.0
    }
}

/// How [`StateDeclaration`] counts a region's bytes (`StateBytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StateBytes {
    /// Its size: what it allocates without demand mapping.
    Size,
    /// Its whole 2 MiB pages: what it reserves and its account charges at
    /// full context where state is demand-mapped.
    Pages,
}

/// A shape a declaration refuses (C++ throws `std::invalid_argument`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeError {
    /// No row bytes, no rows or no segments.
    NoRows,
    /// A segment's rows reach into the next segment.
    SegmentsOverlap,
    /// The span does not fit the address space (C++ computes it modulo
    /// 2^64).
    TooLarge,
    /// The span leaves less than a 2 MiB page of the address space above
    /// it, which a session's region needs.
    NoPageHeadroom,
}

impl std::fmt::Display for ShapeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoRows => "state buffer without rows",
            Self::SegmentsOverlap => "state buffer segments overlap",
            Self::TooLarge => "state buffer larger than the address space",
            Self::NoPageHeadroom => "state buffer span leaves no page headroom",
        })
    }
}

impl std::error::Error for ShapeError {}

fn check_shape(shape: &RegionShape) -> Result<(), ShapeError> {
    if shape.row_bytes == 0 || shape.rows == 0 || shape.segments == 0 {
        return Err(ShapeError::NoRows);
    }
    // Compare in rows to avoid overflowing rows * row_bytes.
    if shape.segment_stride != 0 && shape.rows > shape.segment_stride / shape.row_bytes {
        return Err(ShapeError::SegmentsOverlap);
    }
    // Match the session's region (`checked_shape` in `region.rs`).
    let Some(span) = shape.checked_span_bytes() else {
        return Err(ShapeError::TooLarge);
    };
    if span > usize::MAX - PAGE_BYTES {
        return Err(ShapeError::NoPageHeadroom);
    }
    Ok(())
}

/// The state one session of a model holds, declared by the model and
/// allocated by the core (`StateDeclaration`; the core's `SessionState`
/// lives with the device backend). The same declaration gives the bytes a
/// runner claims (`per_request_state_bytes` and the demand-mapped state
/// bytes), so a claim cannot drift from what sessions allocate. A fixed
/// buffer counts its bytes, at least one. Rollback rows, checkpoints and
/// other state a model allocates itself are not part of a declaration; the
/// model adds their bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateDeclaration {
    margin_tokens: usize,
    buffers: Vec<StateBuffer>,
}

impl StateDeclaration {
    /// `margin_tokens`: tokens the model backs past a frontier (a tile of
    /// rows read past the last written one), charged with every need.
    pub fn new(margin_tokens: usize) -> Self {
        Self { margin_tokens, buffers: Vec::new() }
    }

    /// A [`StateKind::Context`] buffer of `shape.rows` rows of
    /// `tokens_per_row` tokens (zero reads as one).
    pub fn context(
        &mut self,
        shape: RegionShape,
        tokens_per_row: usize,
    ) -> Result<StateBufferId, ShapeError> {
        check_shape(&shape)?;
        Ok(self.push(StateBuffer {
            kind: StateKind::Context,
            shape,
            tokens_per_row: tokens_per_row.max(1),
        }))
    }

    /// A [`StateKind::Whole`] buffer.
    pub fn whole(&mut self, shape: RegionShape) -> Result<StateBufferId, ShapeError> {
        check_shape(&shape)?;
        Ok(self.push(StateBuffer { kind: StateKind::Whole, shape, tokens_per_row: 1 }))
    }

    /// A [`StateKind::Fixed`] buffer of `bytes`, at least one.
    pub fn fixed(&mut self, bytes: usize) -> StateBufferId {
        self.push(StateBuffer {
            kind: StateKind::Fixed,
            shape: RegionShape::new(bytes.max(1), 1),
            tokens_per_row: 1,
        })
    }

    fn push(&mut self, buffer: StateBuffer) -> StateBufferId {
        self.buffers.push(buffer);
        StateBufferId(self.buffers.len() - 1)
    }

    pub fn buffers(&self) -> &[StateBuffer] {
        &self.buffers
    }

    /// The buffer `id`; `None` for an id of another declaration.
    pub fn buffer(&self, id: StateBufferId) -> Option<&StateBuffer> {
        self.buffers.get(id.0)
    }

    pub fn margin_tokens(&self) -> usize {
        self.margin_tokens
    }

    /// Whether any buffer grows with the context.
    pub fn has_context(&self) -> bool {
        self.buffers.iter().any(|b| b.kind == StateKind::Context)
    }

    /// Bytes of buffer `id`; `None` for an id of another declaration.
    pub fn buffer_bytes(&self, id: StateBufferId, count: StateBytes) -> Option<usize> {
        self.buffer(id).map(|buffer| buffer_bytes(buffer, count))
    }

    /// Bytes of every buffer.
    pub fn bytes(&self, count: StateBytes) -> usize {
        self.sum(count, |_| true)
    }

    /// Bytes of the [`StateKind::Context`] buffers: what a session maps only
    /// as it writes rows, where state is demand-mapped (otherwise every
    /// buffer is allocated whole, and a runner claims none as
    /// demand-mapped).
    pub fn context_bytes(&self, count: StateBytes) -> usize {
        self.sum(count, |b| b.kind == StateKind::Context)
    }

    fn sum(&self, count: StateBytes, filter: impl Fn(&StateBuffer) -> bool) -> usize {
        self.buffers
            .iter()
            .filter(|b| filter(b))
            .fold(0usize, |bytes, b| bytes.saturating_add(buffer_bytes(b, count)))
    }
}

fn buffer_bytes(buffer: &StateBuffer, count: StateBytes) -> usize {
    if buffer.kind == StateKind::Fixed {
        return buffer.shape.row_bytes;
    }
    match count {
        StateBytes::Pages => buffer.shape.page_bytes(buffer.shape.rows),
        StateBytes::Size => buffer.shape.span_bytes(),
    }
}
