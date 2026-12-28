//! The scratch of a pass (`Engine::Scratch`): row buffers for the resident
//! prompt width, the wide prompt width and the decode batch, and the work
//! areas the prompt widths share.

use std::ops::Range;
use std::sync::Arc;

use barekrnl_hip::scratch_arena::{self, ScratchArena, TransientHold};
use barekrnl_hip::{
    DeviceBuffer, DeviceIndices, IndexSlice, IndexSliceMut, IndexSpec, PinnedBuffer, Stream,
};
use barekrnl_nemochonk_kernels::sizes;

use crate::config::Config;
use crate::error::{Error, Result, fail};

use super::ops::Kind;

pub(crate) const EMBD: usize = sizes::EMBD;
pub(crate) const VOCAB: usize = Config::VOCAB as usize;

/// Strides of the matrix inputs and outputs, padded off multiples of 256
/// values so the rows of a GEMM tile do not share cache sets and DRAM
/// channels: the reads and updates (`kLdE`, `kLdU`), the hidden layer of an
/// FFN, the normed latent, and the attention's and the recurrence's outputs.
pub(crate) const LD: usize = sizes::act_stride(EMBD);
pub(crate) const LD_HID: usize = sizes::act_stride(Config::DENSE_FF as usize);
pub(crate) const LD_LAT: usize = sizes::act_stride(sizes::LATENT);
pub(crate) const LD_Q: usize = sizes::act_stride(sizes::Q);
pub(crate) const LD_GDP: usize = sizes::act_stride(sizes::GDP_OUT);

/// Most rows one prompt pass runs, and those that use resident scratch.
pub const PASS_ROWS: usize = 32_768;
pub const NARROW_PASS_ROWS: usize = 4096;
/// Most rows a session verifies at once: the token and its drafts.
pub const MAX_VERIFY_ROWS: usize = 8;
/// Most rows, and most sessions, of a decode or verification batch.
pub const MAX_BATCH_ROWS: usize = 16;
pub const MAX_BATCH: usize = 8;

/// Addresses for the wide row set, and the memory a wide pass needs beyond
/// it (its K/V pages).
const WIDE_ARENA_BYTES: usize = 24 << 30;
const WIDE_SPARE: usize = 512 << 20;

/// A part of the phase buffer: values from `at` on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Span {
    at: usize,
    len: usize,
}

impl Span {
    pub fn all(self) -> Range<usize> {
        self.from(0)
    }

    /// The part from value `first` on.
    pub fn from(self, first: usize) -> Range<usize> {
        self.at + first..self.at + self.len
    }
}

/// Hands out parts of one buffer in turn, each at 256 bytes.
#[derive(Default)]
struct Carve(usize);

impl Carve {
    fn take(&mut self, len: usize) -> Span {
        let at = self.0;
        self.0 += len.next_multiple_of(64);
        Span { at, len }
    }
}

/// What a mixer keeps in the phase buffer, per row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MixerSpans {
    /// The fused projection: `[18528]` of a GDP block, `[4736]` of an
    /// attention block.
    pub proj: Span,
    pub conv: Span,
    pub beta: Span,
    pub g: Span,
    /// The mixer's output before its projection.
    pub o: Span,
    pub idx_k: Span,
    pub idx_x: Span,
    pub idx_q: Span,
    pub idx_w: Span,
}

/// What an FFN keeps there. No mixer is live at the same time: its update is
/// complete before the block's FFN starts, and the MTP block follows the
/// same order.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FfnSpans {
    pub router: Span,
    pub weights: Span,
    pub latent: Span,
    /// The experts' hidden values: F16 in prompt passes.
    pub h: Span,
    pub slots: Span,
    pub hid: Span,
    pub normed: Span,
}

/// The buffers the layers of a pass work in.
pub(crate) struct Work {
    /// The mixer's input, the routed experts' and the FFN's `[rows][LD]`.
    pub xa: DeviceBuffer<f32>,
    pub xs: DeviceBuffer<f32>,
    pub xf: DeviceBuffer<f32>,
    /// What the mixer and the FFN add to the streams `[rows][LD]`. The MTP
    /// block, which has no streams, keeps its input in `fed` until its FFN
    /// and its residual in `mixed`.
    pub mixed: DeviceBuffer<f32>,
    pub fed: DeviceBuffer<f32>,
    pub phase: DeviceBuffer<f32>,
    pub mixer: MixerSpans,
    pub ffn: FfnSpans,
    pub selection: Selection,
    /// The experts each row routes to.
    pub ids: DeviceIndices,
}

/// The keys each row of a pass attends to, once a context has more than
/// [`sizes::TOP_KEYS`].
pub(crate) struct Selection {
    /// `[rows][2048]`; the wide set's only while its pages are mapped.
    keys: Option<DeviceIndices>,
    count: DeviceIndices,
}

impl Selection {
    fn new(stream: &Stream, rows: usize) -> Result<Self> {
        Ok(Self {
            keys: None,
            count: indices(stream, rows, sizes::COUNT_BOUND as usize)?,
        })
    }

    fn map(&mut self, stream: &Stream, max_context: usize) -> Result<()> {
        let len = self.count.len() * sizes::TOP_KEYS;
        self.keys = Some(indices(stream, len, max_context)?);
        Ok(())
    }

    fn bytes(&self) -> usize {
        self.count.len() * sizes::TOP_KEYS * size_of::<u32>()
    }

    /// The keys of the rows `[first, end)` and how many each has.
    pub fn rows(&self, first: usize, end: usize) -> Result<(IndexSlice<'_>, IndexSlice<'_>)> {
        let Some(keys) = &self.keys else {
            return fail("wide prefill scratch not mapped");
        };
        let of_rows = first * sizes::TOP_KEYS..end * sizes::TOP_KEYS;
        Ok((keys.slice(of_rows), self.count.slice(first..end)))
    }

    pub fn rows_mut(
        &mut self,
        first: usize,
        end: usize,
    ) -> Result<(IndexSliceMut<'_>, IndexSliceMut<'_>)> {
        let Some(keys) = &mut self.keys else {
            return fail("wide prefill scratch not mapped");
        };
        let of_rows = first * sizes::TOP_KEYS..end * sizes::TOP_KEYS;
        Ok((keys.slice_mut(of_rows), self.count.slice_mut(first..end)))
    }
}

/// The row buffers of passes up to `rows` rows.
pub(crate) struct Rows {
    pub rows: usize,
    pub host_tokens: PinnedBuffer<u32>,
    pub tokens: DeviceIndices,
    /// `[rows][3][3072]`
    pub streams: DeviceBuffer<f32>,
    /// The head's inputs `[1 + rows][3072]`, row r of the pass at 1 + r: row
    /// 0 takes the hidden before the pass. A step's rows have
    /// [`MAX_VERIFY_ROWS`] more for a later lane's.
    pub hidden: DeviceBuffer<f32>,
    pub work: Work,
}

pub(crate) fn index_spec(bound: usize) -> Result<IndexSpec> {
    match u32::try_from(bound) {
        Ok(bound) => Ok(IndexSpec::below(bound).signed()),
        Err(_) => fail("an index bound past 32 bits"),
    }
}

pub(crate) fn indices(stream: &Stream, len: usize, bound: usize) -> Result<DeviceIndices> {
    Ok(stream.zeroed_indices_with(stream.alloc_persistent(len)?, index_spec(bound)?)?)
}

impl Rows {
    /// Rows for passes of `kind`; `alloc` makes the row buffers.
    fn new(
        stream: &Stream,
        kind: Kind,
        rows: usize,
        alloc: &dyn Fn(usize) -> Result<DeviceBuffer<f32>>,
    ) -> Result<Self> {
        let mut carve = Carve::default();
        let mut take = |per_row: usize| carve.take(rows * per_row);
        let mixer = MixerSpans {
            proj: take(sizes::GDP_ROWS),
            conv: take(sizes::GDP_CHANNELS),
            beta: take(sizes::GDP_BETAS),
            g: take(sizes::GDP_HEADS),
            o: take(LD_Q),
            idx_k: take(sizes::INDEXER_DIM),
            idx_x: take(EMBD),
            idx_q: take(sizes::INDEXER_Q),
            idx_w: take(sizes::INDEXER_HEADS),
        };
        let mixer_len = std::mem::take(&mut carve).0;
        let mut take = |per_row: usize| carve.take(rows * per_row);
        let ffn = FfnSpans {
            router: take(sizes::EXPERTS),
            weights: take(sizes::SLOTS),
            latent: take(sizes::LATENT),
            h: take(match kind {
                Kind::Prompt => sizes::H_ROW / 2,
                Kind::Step => sizes::H_ROW,
            }),
            slots: take(sizes::YSLOT_ROW),
            hid: take(LD_HID),
            normed: take(LD_LAT),
        };
        let spare = if kind == Kind::Step {
            MAX_VERIFY_ROWS
        } else {
            0
        };
        Ok(Self {
            rows,
            host_tokens: PinnedBuffer::zeroed(rows)?,
            tokens: indices(stream, rows, VOCAB)?,
            streams: alloc(rows * sizes::STREAM_FLOATS)?,
            hidden: alloc((1 + rows + spare) * EMBD)?,
            work: Work {
                xa: alloc(rows * LD)?,
                xs: alloc(rows * LD)?,
                xf: alloc(rows * LD)?,
                mixed: alloc(rows * LD)?,
                fed: alloc(rows * LD)?,
                phase: alloc(mixer_len.max(carve.0))?,
                mixer,
                ffn,
                selection: Selection::new(stream, rows)?,
                ids: indices(stream, rows * sizes::SLOTS, sizes::EXPERTS)?,
            },
        })
    }

    /// Resident rows.
    pub fn resident(stream: &Stream, kind: Kind, rows: usize, max_context: usize) -> Result<Self> {
        let mut made = Self::new(stream, kind, rows, &|len| Ok(stream.alloc_persistent(len)?))?;
        made.work.selection.map(stream, max_context)?;
        Ok(made)
    }

    /// Puts `tokens` on the device (`CopyTokens`).
    pub fn upload_tokens(&mut self, stream: &Stream, tokens: &[i32]) -> Result<()> {
        let host = self.host_tokens.host_mut()?;
        let Some(front) = host.get_mut(..tokens.len()) else {
            return fail("more tokens than the pass has rows");
        };
        for (to, &token) in std::iter::zip(front, tokens) {
            // A negative ID is above every bound, so the upload refuses it.
            *to = token as u32;
        }
        Ok(stream.upload_indices_async(&mut self.host_tokens, tokens.len(), &mut self.tokens)?)
    }
}

/// The scores of an indexer pass, their top-k scratch, and a step's
/// attention scratch: at least 256 MiB, and at least one row of scores over
/// the whole context.
pub(crate) fn score_buffer(stream: &Stream, max_context: usize) -> Result<DeviceBuffer<f32>> {
    Ok(stream.alloc_persistent(((256 << 20) / size_of::<f32>()).max(max_context))?)
}

/// The row set of wide prompt passes: addresses whose pages are mapped only
/// while such passes run (`PrefillPassRows`).
pub(crate) struct Wide {
    arena: Arc<ScratchArena>,
    set: usize,
    pub rows: Rows,
    max_context: usize,
}

impl Wide {
    /// `None` where memory is not demand-mapped: every pass is narrow then.
    pub fn new(stream: &Stream, max_context: usize) -> Result<Option<Self>> {
        let Some(arena) = scratch_arena::reserve(WIDE_ARENA_BYTES) else {
            return Ok(None);
        };
        let set = arena.start_set();
        let rows = Rows::new(stream, Kind::Prompt, PASS_ROWS, &|len| {
            Ok(scratch_arena::take(&arena, stream, len.max(64))?)
        })?;
        Ok(Some(Self {
            arena,
            set,
            rows,
            max_context,
        }))
    }

    /// Whether a wide pass could run now (`WideFits`): the set and what the
    /// pass maps itself fit the device heap after the state promised to
    /// sessions, and leave the host its free floor.
    pub fn fits(&self) -> bool {
        if self.mapped() {
            return true;
        }
        let bytes = self.arena.set_transient_bytes(self.set)
            + self.rows.work.selection.bytes()
            + WIDE_SPARE;
        barekrnl_hip::device_memory().is_ok_and(|(free, _)| free >= bytes)
            && barekrnl_mem::host_available_bytes()
                >= barekrnl_mem::host_free_floor_bytes().saturating_add(bytes as u64)
    }

    fn mapped(&self) -> bool {
        self.arena.transient_mapped() && self.rows.work.selection.keys.is_some()
    }

    /// Maps the set if memory allows; false: the pass runs narrow.
    pub fn acquire(&mut self, stream: &Stream) -> bool {
        if self.mapped() {
            return true;
        }
        self.arena.finish_release();
        if !self.fits() || self.arena.map_transient_set(self.set).is_err() {
            return false;
        }
        let mapped = self
            .rows
            .work
            .selection
            .map(stream, self.max_context)
            .is_ok();
        if !mapped {
            self.release();
        }
        mapped
    }

    /// Gives the pages back, unless a pass holds them.
    pub fn release(&mut self) {
        if self.arena.holds() == 0 {
            self.rows.work.selection.keys = None;
            let _ = self.arena.release_transient();
        }
    }

    /// Keeps the pages mapped while the hold lives.
    pub fn hold(&self) -> Result<TransientHold> {
        self.arena
            .hold()
            .filter(|_| self.mapped())
            .ok_or_else(|| Error::Failed("nemochonk: wide prefill scratch not mapped".into()))
    }
}
