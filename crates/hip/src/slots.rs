//! Per-slot K/V caches and histories that kernels find through a device
//! table of entries (Gufo's `SlotEntry` tables), so that one captured graph
//! serves every session.
//!
//! A [`SlotTable`] is one session's table: per slot, the device addresses of
//! its K and V caches and its history and the caches' rows, written once
//! when the table is made. The table owns the buffers it points to, so an
//! entry lives exactly as long as the memory it names, and it records their
//! byte extents ([`SlotExtents`]), which launch contracts compare with what
//! a kernel touches.
//!
//! A [`SlotBatch`] is a step's table at a fixed address: each row's index
//! among its session's rows, then the entries of each row's session, row
//! after row. [`SlotBatch::fill`] writes it with one stream-ordered copy
//! from a pinned shadow, without waiting, and returns the [`SlotStep`] that
//! launches take. The step borrows the batch and the sessions mutably until
//! it is dropped, so a kernel reads only entries of live sessions, written
//! by the fill of its own step (the copy and the launches are ordered by
//! the stream), and a session's buffers are freed only after the work that
//! reads them (frees follow the stream). Tables, batches and launches stay
//! on the sessions' home stream, never a fork's side, which would reach
//! buffers the fork does not hold. A launch records the batch, never a
//! session's buffers: a graph captured on one step validates and replays on
//! another of the same geometry, filled before the replay.

use std::marker::PhantomData;
use std::sync::Arc;

use crate::error::{HipError, LaunchError};
use crate::memory::{
    Allocation, DeviceBuffer, DeviceCopy, DeviceSlice, DeviceSliceMut, PinnedBuffer,
};
use crate::stream::Stream;

/// Bytes of one entry: `{ K* k; K* v; H* history; i32 rows; i32 pad }`
/// (`fast::SlotEntry` of Inkling 2).
pub const SLOT_ENTRY_BYTES: usize = 32;
const ENTRY_WORDS: usize = SLOT_ENTRY_BYTES / 8;

/// The buffers of one slot: K and V caches of `rows` rows (position `p`
/// lives in row `p % rows`) and a history.
pub struct Slot<K: DeviceCopy, H: DeviceCopy> {
    pub k: DeviceBuffer<K>,
    pub v: DeviceBuffer<K>,
    pub history: DeviceBuffer<H>,
    pub rows: u32,
}

/// The K and V caches of one slot whose history lies in the table's
/// shared buffer ([`SlotTable::with_histories`]).
pub struct SlotCaches<K: DeviceCopy> {
    pub k: DeviceBuffer<K>,
    pub v: DeviceBuffer<K>,
    pub rows: u32,
}

/// Where a table's histories live: a buffer per slot, or one buffer that
/// holds `each` elements of every slot in slot order.
enum Histories<H: DeviceCopy> {
    PerSlot(Vec<DeviceBuffer<H>>),
    Shared {
        buffer: DeviceBuffer<H>,
        each: usize,
    },
}

impl<H: DeviceCopy> Histories<H> {
    fn on_stream(&self, stream: &Stream) -> bool {
        match self {
            Self::PerSlot(histories) => histories.iter().all(|h| on_stream(h, stream)),
            Self::Shared { buffer, .. } => on_stream(buffer, stream),
        }
    }

    fn get(&self, slot: usize) -> DeviceSlice<'_, H> {
        match self {
            Self::PerSlot(histories) => histories[slot].as_slice(),
            Self::Shared { buffer, each } => buffer.slice(slot * each..(slot + 1) * each),
        }
    }

    fn get_mut(&mut self, slot: usize) -> DeviceSliceMut<'_, H> {
        match self {
            Self::PerSlot(histories) => histories[slot].as_mut_slice(),
            Self::Shared { buffer, each } => buffer.slice_mut(slot * *each..(slot + 1) * *each),
        }
    }
}

/// Byte extents every slot of a table (or of a step's sessions) covers:
/// `row_bytes` of each K and V cache row, `history_bytes` of a history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotExtents {
    pub row_bytes: usize,
    pub history_bytes: usize,
}

impl SlotExtents {
    /// The extents of slots given as (K bytes, V bytes, history bytes,
    /// rows): each cache's bytes over its rows, the least of them.
    fn covered(
        slots: impl IntoIterator<Item = (usize, usize, usize, u32)>,
    ) -> Result<Self, HipError> {
        let mut least: Option<Self> = None;
        for (k, v, history, rows) in slots {
            if rows == 0 || i32::try_from(rows).is_err() {
                return Err(HipError::refused("slot rows must lie in 1..=i32::MAX"));
            }
            let slot = Self {
                row_bytes: k.min(v) / rows as usize,
                history_bytes: history,
            };
            least = Some(least.map_or(slot, |least| least.least(slot)));
        }
        least.ok_or(HipError::refused("a slot table needs at least one slot"))
    }

    fn least(self, other: Self) -> Self {
        Self {
            row_bytes: self.row_bytes.min(other.row_bytes),
            history_bytes: self.history_bytes.min(other.history_bytes),
        }
    }

    /// `needed` fits within these extents, else the error naming `param`.
    fn require(self, param: &'static str, needed: Self) -> Result<(), LaunchError> {
        for (required, actual) in [
            (needed.row_bytes, self.row_bytes),
            (needed.history_bytes, self.history_bytes),
        ] {
            if actual < required {
                return Err(LaunchError::ExtentTooShort {
                    param,
                    required,
                    actual,
                });
            }
        }
        Ok(())
    }
}

/// The entry of a slot, as the device reads it (little-endian words).
fn entry_words(k: usize, v: usize, history: usize, rows: u32) -> [u64; ENTRY_WORDS] {
    [k as u64, v as u64, history as u64, u64::from(rows)]
}

/// Whether memory may be reached through slot entries on `stream`: memory
/// of that home stream, not shared, lent or handed over to a fork (a fork's
/// side stream would reach session buffers the fork does not hold).
fn home_only<T>(view: &DeviceSlice<'_, T>, stream: &Stream) -> bool {
    let home = Some(stream.id());
    view.allocation().home_stream() == home && view.home_stream() == home
}

fn on_stream<T: DeviceCopy>(buffer: &DeviceBuffer<T>, stream: &Stream) -> bool {
    home_only(&buffer.as_slice(), stream)
}

/// One session's slot table: the device entries of its slots and the
/// buffers they name, which the table owns. The entries never change.
pub struct SlotTable<K: DeviceCopy, H: DeviceCopy> {
    storage: DeviceBuffer<u64>,
    caches: Vec<SlotCaches<K>>,
    histories: Histories<H>,
    /// The entries as written, for the shadows of steps.
    words: Vec<[u64; ENTRY_WORDS]>,
    extents: SlotExtents,
}

impl<K: DeviceCopy, H: DeviceCopy> SlotTable<K, H> {
    /// Writes the entries of `slots` to the front of `storage` (at least
    /// [`SLOT_ENTRY_BYTES`] per slot, 8-byte aligned) in the order of
    /// `stream`, and waits. Every buffer must belong to `stream` (a
    /// session's state of that home stream).
    pub fn new(
        stream: &Stream,
        storage: DeviceBuffer<u8>,
        slots: Vec<Slot<K, H>>,
    ) -> Result<Self, HipError> {
        let (caches, histories) = slots
            .into_iter()
            .map(
                |Slot {
                     k,
                     v,
                     history,
                     rows,
                 }| (SlotCaches { k, v, rows }, history),
            )
            .unzip();
        Self::build(stream, storage, caches, Histories::PerSlot(histories))
    }

    /// As [`new`](Self::new), with every slot's history in one buffer of
    /// histories of equal length in slot order, which a copy may move whole
    /// ([`shared_histories`](Self::shared_histories)).
    pub fn with_histories(
        stream: &Stream,
        storage: DeviceBuffer<u8>,
        caches: Vec<SlotCaches<K>>,
        histories: DeviceBuffer<H>,
    ) -> Result<Self, HipError> {
        let n = caches.len();
        if n == 0 || !histories.len().is_multiple_of(n) {
            return Err(HipError::refused("histories do not divide among the slots"));
        }
        let each = histories.len() / n;
        Self::build(
            stream,
            storage,
            caches,
            Histories::Shared {
                buffer: histories,
                each,
            },
        )
    }

    fn build(
        stream: &Stream,
        storage: DeviceBuffer<u8>,
        caches: Vec<SlotCaches<K>>,
        histories: Histories<H>,
    ) -> Result<Self, HipError> {
        let mut storage = storage.reinterpret::<u64>()?;
        let foreign = !on_stream(&storage, stream)
            || !histories.on_stream(stream)
            || caches
                .iter()
                .any(|c| !on_stream(&c.k, stream) || !on_stream(&c.v, stream));
        if foreign {
            return Err(HipError::refused("slot table of buffers of another stream"));
        }
        let extents = SlotExtents::covered(caches.iter().enumerate().map(|(i, c)| {
            let history = histories.get(i).len() * size_of::<H>();
            (byte_len(&c.k), byte_len(&c.v), history, c.rows)
        }))?;
        let words: Vec<[u64; ENTRY_WORDS]> = caches
            .iter()
            .enumerate()
            .map(|(i, c)| {
                entry_words(
                    c.k.as_slice().address(),
                    c.v.as_slice().address(),
                    histories.get(i).address(),
                    c.rows,
                )
            })
            .collect();
        let len = words.len() * ENTRY_WORDS;
        if storage.len() < len {
            return Err(HipError::refused(
                "slot table storage holds too few entries",
            ));
        }
        stream.upload(words.as_flattened(), storage.slice_mut(0..len))?;
        Ok(Self {
            storage,
            caches,
            histories,
            words,
            extents,
        })
    }

    /// Slots of the table.
    pub fn len(&self) -> usize {
        self.caches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.caches.is_empty()
    }

    /// What every slot covers.
    pub fn extents(&self) -> SlotExtents {
        self.extents
    }

    /// Rows of slot `slot`'s caches; panics out of range, like indexing.
    pub fn rows(&self, slot: usize) -> u32 {
        self.caches[slot].rows
    }

    /// Slot `slot`'s K cache, for its state region and read views.
    pub fn k(&self, slot: usize) -> &DeviceBuffer<K> {
        &self.caches[slot].k
    }

    pub fn v(&self, slot: usize) -> &DeviceBuffer<K> {
        &self.caches[slot].v
    }

    pub fn history(&self, slot: usize) -> DeviceSlice<'_, H> {
        self.histories.get(slot)
    }

    /// Every slot's history in slot order, when the table holds them in one
    /// buffer ([`with_histories`](Self::with_histories)).
    pub fn shared_histories(&self) -> Option<DeviceSlice<'_, H>> {
        match &self.histories {
            Histories::PerSlot(_) => None,
            Histories::Shared { buffer, .. } => Some(buffer.as_slice()),
        }
    }

    pub fn shared_histories_mut(&mut self) -> Option<DeviceSliceMut<'_, H>> {
        match &mut self.histories {
            Histories::PerSlot(_) => None,
            Histories::Shared { buffer, .. } => Some(buffer.as_mut_slice()),
        }
    }

    /// Written views of slot `slot`'s buffers (the buffers themselves stay
    /// where the entry points).
    pub fn slot_mut(&mut self, slot: usize) -> SlotViews<'_, K, H> {
        let caches = &mut self.caches[slot];
        SlotViews {
            k: caches.k.as_mut_slice(),
            v: caches.v.as_mut_slice(),
            history: self.histories.get_mut(slot),
        }
    }

    /// Written views of every slot's history, in slot order, for copies
    /// that fill several slots at once.
    pub fn histories_mut(&mut self) -> Vec<DeviceSliceMut<'_, H>> {
        match &mut self.histories {
            Histories::PerSlot(histories) => histories
                .iter_mut()
                .map(DeviceBuffer::as_mut_slice)
                .collect(),
            Histories::Shared { buffer, each } => {
                let mut rest = buffer.as_mut_slice();
                let mut out = Vec::with_capacity(self.caches.len());
                for _ in 0..self.caches.len() {
                    let (head, tail) = rest.split_at(*each);
                    out.push(head);
                    rest = tail;
                }
                out
            }
        }
    }

    /// The device entries, for a launch that reads or writes the slots
    /// through them.
    pub fn entries(&mut self) -> SlotEntries<'_> {
        SlotEntries {
            storage: self.storage.slice(0..self.words.len() * ENTRY_WORDS),
            len: self.caches.len(),
            extents: self.extents,
            _write: PhantomData,
        }
    }
}

fn byte_len<T: DeviceCopy>(buffer: &DeviceBuffer<T>) -> usize {
    buffer.len() * size_of::<T>()
}

/// Written views of one slot's buffers.
pub struct SlotViews<'a, K, H> {
    pub k: DeviceSliceMut<'a, K>,
    pub v: DeviceSliceMut<'a, K>,
    pub history: DeviceSliceMut<'a, H>,
}

/// A session table's device entries for one launch; it borrows the table
/// mutably, so the launch may write the slots.
pub struct SlotEntries<'a> {
    storage: DeviceSlice<'a, u64>,
    len: usize,
    extents: SlotExtents,
    _write: PhantomData<&'a mut ()>,
}

impl SlotEntries<'_> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn extents(&self) -> SlotExtents {
        self.extents
    }

    /// A launch on `stream` that reads the first `entries` entries and
    /// `needed` of each slot's buffers.
    pub fn require(
        &self,
        stream: &Stream,
        param: &'static str,
        entries: usize,
        needed: SlotExtents,
    ) -> Result<(), LaunchError> {
        if !home_only(&self.storage, stream) {
            return Err(LaunchError::ForeignStream { param });
        }
        if self.len < entries {
            return Err(LaunchError::ExtentTooShort {
                param,
                required: entries,
                actual: self.len,
            });
        }
        self.extents.require(param, needed)
    }

    /// The first entry's device address, for the generated FFI call.
    #[doc(hidden)]
    pub fn as_ptr(&self) -> *const std::ffi::c_void {
        self.storage.as_ptr().cast()
    }

    #[doc(hidden)]
    pub fn allocation(&self) -> &Arc<Allocation> {
        self.storage.allocation()
    }

    #[doc(hidden)]
    pub fn address(&self) -> usize {
        self.storage.address()
    }

    /// Bytes of the entries.
    #[doc(hidden)]
    pub fn bytes(&self) -> usize {
        self.len * SLOT_ENTRY_BYTES
    }
}

/// Which sessions a launch's step must hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotSessions {
    Any,
    /// Every row a session of its own (kernels that write each row's
    /// session state).
    Distinct,
    /// All rows one session.
    One,
}

/// What a kernel reads of a step: rows `first .. first + rows`, from entry
/// `entry` of each row, whose row is `stride` entries apart in its table;
/// `extents` of each slot it reaches; which `sessions` the step holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotNeeds {
    pub stride: usize,
    pub entry: usize,
    pub first: usize,
    pub rows: usize,
    pub extents: SlotExtents,
    pub sessions: SlotSessions,
}

/// The geometry a step records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StepShape {
    rows: usize,
    stride: usize,
    sessions: usize,
    extents: SlotExtents,
}

impl StepShape {
    fn require(&self, param: &'static str, needs: &SlotNeeds) -> Result<(), LaunchError> {
        if needs.stride != self.stride {
            return Err(LaunchError::InvalidArgument {
                param,
                reason: "the kernel's row stride differs from the slot batch's",
            });
        }
        if needs.entry >= self.stride {
            return Err(LaunchError::InvalidArgument {
                param,
                reason: "entry beyond a row of the slot batch",
            });
        }
        let end = needs
            .first
            .checked_add(needs.rows)
            .ok_or(LaunchError::ExtentOverflow { param })?;
        if end > self.rows {
            return Err(LaunchError::ExtentTooShort {
                param,
                required: end,
                actual: self.rows,
            });
        }
        self.extents.require(param, needs.extents)?;
        let sessions = match needs.sessions {
            SlotSessions::Any => true,
            SlotSessions::Distinct => self.sessions == self.rows,
            SlotSessions::One => self.sessions == 1,
        };
        if !sessions {
            return Err(LaunchError::InvalidArgument {
                param,
                reason: match needs.sessions {
                    SlotSessions::Distinct => "the kernel needs a session per row",
                    _ => "the kernel needs the rows of one session",
                },
            });
        }
        Ok(())
    }
}

/// Words of the row indices of `rows` rows (two `i32` per word).
fn index_words(rows: usize) -> usize {
    rows.div_ceil(2)
}

/// Writes each row's index among its session's rows (`counts` rows per
/// session, in order) into `words`, zero past them; false when they
/// exceed `words`.
fn write_row_indices(counts: &[usize], words: &mut [u64]) -> bool {
    words.fill(0);
    let mut row = 0usize;
    for &count in counts {
        for j in 0..count {
            let Some(word) = words.get_mut(row / 2) else {
                return false;
            };
            // `j` is below the batch's rows, which fit an i32.
            *word |= u64::from(j as u32) << (32 * (row % 2));
            row += 1;
        }
    }
    true
}

/// A step's slot table at a fixed device address, written from a pinned
/// shadow (see the module documentation).
pub struct SlotBatch {
    device: DeviceBuffer<u64>,
    shadow: PinnedBuffer<u64>,
    rows: usize,
    stride: usize,
}

impl SlotBatch {
    /// A batch of `rows` rows of `stride` entries on `stream`, zeroed.
    pub fn new(stream: &Stream, rows: usize, stride: usize) -> Result<Self, HipError> {
        if rows == 0 || stride == 0 || i32::try_from(rows).is_err() {
            return Err(HipError::refused(
                "slot batch needs rows (at most i32::MAX) and entries",
            ));
        }
        let words = rows
            .checked_mul(stride)
            .and_then(|entries| entries.checked_mul(ENTRY_WORDS))
            .and_then(|words| words.checked_add(index_words(rows)))
            .ok_or(HipError::refused("slot batch size overflow"))?;
        let mut device = stream.alloc_persistent::<u64>(words)?;
        stream.fill_bytes(device.as_mut_slice(), 0)?;
        let shadow = PinnedBuffer::zeroed(words)?;
        Ok(Self {
            device,
            shadow,
            rows,
            stride,
        })
    }

    /// Most rows of a step.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Entries of each row.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The step of `sessions` (a table and its rows each, rows of a session
    /// consecutive, sessions in order): their entries and row indices,
    /// copied in the order of `stream` (the batch's) without waiting for the
    /// copy. Every table needs `stride` entries and buffers of `stream`.
    pub fn fill<'a, K: DeviceCopy, H: DeviceCopy>(
        &'a mut self,
        stream: &Stream,
        sessions: impl IntoIterator<Item = (&'a mut SlotTable<K, H>, usize)>,
    ) -> Result<SlotStep<'a>, HipError> {
        if !on_stream(&self.device, stream) {
            return Err(HipError::refused("slot batch of another stream"));
        }
        let indices = index_words(self.rows);
        let shadow = self.shadow.host_mut()?;
        let mut counts = Vec::new();
        let mut extents: Option<SlotExtents> = None;
        let mut row = 0usize;
        for (table, count) in sessions {
            if count == 0 || table.len() != self.stride {
                return Err(HipError::refused(
                    "a session of no rows, or of another table width",
                ));
            }
            let foreign = !on_stream(&table.storage, stream)
                || !table.histories.on_stream(stream)
                || table
                    .caches
                    .iter()
                    .any(|c| !on_stream(&c.k, stream) || !on_stream(&c.v, stream));
            if foreign {
                return Err(HipError::refused("slot table of buffers of another stream"));
            }
            let end = row
                .checked_add(count)
                .filter(|&end| end <= self.rows)
                .ok_or(HipError::refused("more rows than the slot batch holds"))?;
            let entries = table.words.as_flattened();
            for r in row..end {
                let at = indices + r * self.stride * ENTRY_WORDS;
                shadow[at..at + entries.len()].copy_from_slice(entries);
            }
            extents = Some(extents.map_or(table.extents, |e| e.least(table.extents)));
            counts.push(count);
            row = end;
        }
        let extents = extents.ok_or(HipError::refused("a step needs a session"))?;
        if !write_row_indices(&counts, &mut shadow[..indices]) {
            return Err(HipError::refused("more rows than the slot batch holds"));
        }
        let len = indices + row * self.stride * ENTRY_WORDS;
        stream.upload_async_front(&mut self.shadow, len, self.device.slice_mut(0..len))?;
        Ok(SlotStep {
            table: self.device.as_slice(),
            indices,
            shape: StepShape {
                rows: row,
                stride: self.stride,
                sessions: counts.len(),
                extents,
            },
            _sessions: PhantomData,
        })
    }
}

/// One filled step of a [`SlotBatch`]: launches read the batch only through
/// it, while it keeps the batch and its sessions borrowed.
pub struct SlotStep<'a> {
    table: DeviceSlice<'a, u64>,
    /// Words of row indices before the entries.
    indices: usize,
    shape: StepShape,
    _sessions: PhantomData<&'a mut ()>,
}

impl SlotStep<'_> {
    /// Rows of the step.
    pub fn rows(&self) -> usize {
        self.shape.rows
    }

    /// Sessions of the step.
    pub fn sessions(&self) -> usize {
        self.shape.sessions
    }

    /// Entries of each row.
    pub fn stride(&self) -> usize {
        self.shape.stride
    }

    /// What every slot of every session covers.
    pub fn extents(&self) -> SlotExtents {
        self.shape.extents
    }

    /// A launch on `stream` that reads `needs` of this step.
    pub fn require(
        &self,
        stream: &Stream,
        param: &'static str,
        needs: &SlotNeeds,
    ) -> Result<(), LaunchError> {
        if !home_only(&self.table, stream) {
            return Err(LaunchError::ForeignStream { param });
        }
        self.shape.require(param, needs)
    }

    /// Device address of entry `entry` of row `first`.
    #[doc(hidden)]
    pub fn entries_address(&self, first: usize, entry: usize) -> usize {
        self.table.address()
            + 8 * self.indices
            + (first * self.shape.stride + entry) * SLOT_ENTRY_BYTES
    }

    /// The same as a pointer, for the generated FFI call.
    #[doc(hidden)]
    pub fn entries_ptr(&self, first: usize, entry: usize) -> *const std::ffi::c_void {
        self.table
            .as_ptr()
            .cast::<u8>()
            .wrapping_add(self.entries_address(first, entry) - self.table.address())
            .cast()
    }

    /// Device address of row `first`'s index among its session's rows
    /// (`i32` values from there on).
    #[doc(hidden)]
    pub fn row_index_address(&self, first: usize) -> usize {
        self.table.address() + 4 * first
    }

    #[doc(hidden)]
    pub fn row_index_ptr(&self, first: usize) -> *const i32 {
        self.table.as_ptr().cast::<i32>().wrapping_add(first)
    }

    #[doc(hidden)]
    pub fn allocation(&self) -> &Arc<Allocation> {
        self.table.allocation()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: SlotExtents = SlotExtents {
        row_bytes: 0,
        history_bytes: 0,
    };

    #[test]
    fn entries_follow_the_slot_entry_layout() {
        // k, v, history, then rows in the low half of the last word (the
        // pad above it zero).
        assert_eq!(
            entry_words(0x1000, 0x2000, 0x3000, 7),
            [0x1000, 0x2000, 0x3000, 7]
        );
        assert_eq!(entry_words(1, 2, 3, i32::MAX as u32)[3], 0x7FFF_FFFF);
    }

    #[test]
    fn extents_are_the_least_any_slot_covers() {
        let extents =
            SlotExtents::covered([(4096 * 10, 4096 * 12, 500, 2), (2048 * 3, 2048 * 3, 800, 3)])
                .unwrap();
        // 40960 / 2 and 6144 / 3 bytes per row; histories of 500 and 800.
        assert_eq!(
            extents,
            SlotExtents {
                row_bytes: 2048,
                history_bytes: 500
            }
        );
        // A cache that is no whole number of rows rounds its row down.
        let ragged = SlotExtents::covered([(2049, 4000, 1, 2)]).unwrap();
        assert_eq!(ragged.row_bytes, 1024);
        assert!(SlotExtents::covered([(1, 1, 1, 0)]).is_err());
        assert!(SlotExtents::covered([(1, 1, 1, 1 << 31)]).is_err());
        assert!(SlotExtents::covered(std::iter::empty()).is_err());
    }

    #[test]
    fn row_indices_count_within_each_session() {
        let mut words = [u64::MAX; 3];
        assert!(write_row_indices(&[1, 3, 1], &mut words));
        // Rows 0..5: 0 | 0, 1 | 2, 0 | (zero).
        assert_eq!(words, [0, 1 | (2 << 32), 0]);
        assert!(!write_row_indices(&[4, 3], &mut words));
    }

    fn shape(rows: usize, sessions: usize) -> StepShape {
        StepShape {
            rows,
            stride: 48,
            sessions,
            extents: SlotExtents {
                row_bytes: 2048,
                history_bytes: 79_872,
            },
        }
    }

    fn needs(first: usize, rows: usize, sessions: SlotSessions) -> SlotNeeds {
        SlotNeeds {
            stride: 48,
            entry: 47,
            first,
            rows,
            extents: SlotExtents {
                row_bytes: 2048,
                history_bytes: 79_872,
            },
            sessions,
        }
    }

    #[test]
    fn steps_admit_the_rows_entries_and_extents_they_hold() {
        let step = shape(4, 2);
        assert!(
            step.require("slots", &needs(0, 4, SlotSessions::Any))
                .is_ok()
        );
        assert!(
            step.require("slots", &needs(3, 1, SlotSessions::Any))
                .is_ok()
        );
        assert_eq!(
            step.require("slots", &needs(2, 3, SlotSessions::Any)),
            Err(LaunchError::ExtentTooShort {
                param: "slots",
                required: 5,
                actual: 4
            })
        );
        assert!(matches!(
            step.require("slots", &needs(usize::MAX, 2, SlotSessions::Any)),
            Err(LaunchError::ExtentOverflow { .. })
        ));
        let mut wide = needs(0, 1, SlotSessions::Any);
        wide.stride = 64;
        assert!(matches!(
            step.require("slots", &wide),
            Err(LaunchError::InvalidArgument { .. })
        ));
        let mut past = needs(0, 1, SlotSessions::Any);
        past.entry = 48;
        assert!(matches!(
            step.require("slots", &past),
            Err(LaunchError::InvalidArgument { .. })
        ));
        let mut deep = needs(0, 1, SlotSessions::Any);
        deep.extents.history_bytes = 79_876;
        assert_eq!(
            step.require("slots", &deep),
            Err(LaunchError::ExtentTooShort {
                param: "slots",
                required: 79_876,
                actual: 79_872
            })
        );
        let mut rows = needs(0, 1, SlotSessions::Any);
        rows.extents = NONE;
        assert!(step.require("slots", &rows).is_ok());
    }

    #[test]
    fn steps_check_how_rows_map_to_sessions() {
        assert!(
            shape(3, 3)
                .require("slots", &needs(0, 3, SlotSessions::Distinct))
                .is_ok()
        );
        assert!(
            shape(3, 2)
                .require("slots", &needs(0, 1, SlotSessions::Distinct))
                .is_err()
        );
        assert!(
            shape(3, 1)
                .require("slots", &needs(0, 3, SlotSessions::One))
                .is_ok()
        );
        assert!(
            shape(3, 2)
                .require("slots", &needs(0, 3, SlotSessions::One))
                .is_err()
        );
        // One row is its own session either way.
        assert!(
            shape(1, 1)
                .require("slots", &needs(0, 1, SlotSessions::Distinct))
                .is_ok()
        );
    }

    #[test]
    fn index_words_hold_two_rows_each() {
        assert_eq!(index_words(1), 1);
        assert_eq!(index_words(64), 32);
        assert_eq!(index_words(65), 33);
    }
}

#[cfg(all(test, feature = "gpu"))]
#[allow(clippy::unwrap_used)]
mod gpu_tests {
    use super::*;
    use crate::F16;

    fn slot(stream: &Stream, rows: u32, history: usize) -> Slot<F16, f32> {
        Slot {
            k: stream.alloc::<F16>(rows as usize * 1024).unwrap(),
            v: stream.alloc::<F16>(rows as usize * 1024).unwrap(),
            history: stream.alloc::<f32>(history).unwrap(),
            rows,
        }
    }

    fn table(stream: &Stream, slots: usize, rows: u32) -> SlotTable<F16, f32> {
        let storage = stream.alloc::<u8>(slots * SLOT_ENTRY_BYTES).unwrap();
        let slots = (0..slots).map(|_| slot(stream, rows, 19_968)).collect();
        SlotTable::new(stream, storage, slots).unwrap()
    }

    fn download(stream: &Stream, slice: DeviceSlice<'_, u64>) -> Vec<u64> {
        let mut words = vec![0u64; slice.len()];
        stream.download(slice, &mut words).unwrap();
        words
    }

    #[test]
    fn a_table_names_its_buffers_and_extents() {
        let stream = Stream::new().unwrap();
        let mut table = table(&stream, 3, 5);
        assert_eq!(
            table.extents(),
            SlotExtents {
                row_bytes: 2048,
                history_bytes: 79_872
            }
        );
        let words = download(&stream, table.storage.slice(0..3 * ENTRY_WORDS));
        for slot in 0..3 {
            let expected = entry_words(
                table.k(slot).as_slice().address(),
                table.v(slot).as_slice().address(),
                table.history(slot).address(),
                5,
            );
            assert_eq!(
                words[slot * ENTRY_WORDS..(slot + 1) * ENTRY_WORDS],
                expected
            );
        }
        let entries = table.entries();
        let needed = SlotExtents {
            row_bytes: 2048,
            history_bytes: 79_872,
        };
        assert!(entries.require(&stream, "table", 3, needed).is_ok());
        assert!(entries.require(&stream, "table", 4, needed).is_err());
        let other = Stream::new().unwrap();
        assert_eq!(
            entries.require(&other, "table", 3, needed),
            Err(LaunchError::ForeignStream { param: "table" })
        );
    }

    #[test]
    fn shared_histories_lie_in_slot_order() {
        let stream = Stream::new().unwrap();
        let caches = (0..3)
            .map(|_| SlotCaches {
                k: stream.alloc::<F16>(1024).unwrap(),
                v: stream.alloc::<F16>(1024).unwrap(),
                rows: 1,
            })
            .collect();
        let histories = stream.alloc::<f32>(3 * 19_968).unwrap();
        let storage = stream.alloc::<u8>(3 * SLOT_ENTRY_BYTES).unwrap();
        let mut table = SlotTable::with_histories(&stream, storage, caches, histories).unwrap();
        assert_eq!(
            table.extents(),
            SlotExtents {
                row_bytes: 2048,
                history_bytes: 79_872
            }
        );
        let base = table.shared_histories().unwrap().address();
        let words = download(&stream, table.storage.slice(0..3 * ENTRY_WORDS));
        for slot in 0..3 {
            assert_eq!(table.history(slot).address(), base + slot * 79_872);
            assert_eq!(words[slot * ENTRY_WORDS + 2], (base + slot * 79_872) as u64);
            assert_eq!(table.slot_mut(slot).history.len(), 19_968);
        }
        let pieces = table.histories_mut();
        assert_eq!(pieces.len(), 3);
        assert!(pieces.iter().all(|piece| piece.len() == 19_968));
        let uneven = stream.alloc::<f32>(5).unwrap();
        let caches = (0..2)
            .map(|_| SlotCaches {
                k: stream.alloc::<F16>(1024).unwrap(),
                v: stream.alloc::<F16>(1024).unwrap(),
                rows: 1,
            })
            .collect();
        let storage = stream.alloc::<u8>(2 * SLOT_ENTRY_BYTES).unwrap();
        assert!(SlotTable::with_histories(&stream, storage, caches, uneven).is_err());
    }

    #[test]
    fn a_table_refuses_buffers_of_another_stream_and_short_storage() {
        let stream = Stream::new().unwrap();
        let other = Stream::new().unwrap();
        let storage = stream.alloc::<u8>(SLOT_ENTRY_BYTES).unwrap();
        assert!(SlotTable::new(&stream, storage, vec![slot(&other, 1, 3)]).is_err());
        let short = stream.alloc::<u8>(SLOT_ENTRY_BYTES).unwrap();
        let two = vec![slot(&stream, 1, 3), slot(&stream, 1, 3)];
        assert!(SlotTable::new(&stream, short, two).is_err());
    }

    #[test]
    fn a_step_copies_each_rows_session_and_its_row_index() {
        let stream = Stream::new().unwrap();
        let mut first = table(&stream, 2, 4);
        let mut second = table(&stream, 2, 4);
        let expected: Vec<Vec<u64>> = [&first, &second]
            .iter()
            .map(|t| t.words.as_flattened().to_vec())
            .collect();
        let mut batch = SlotBatch::new(&stream, 5, 2).unwrap();
        let step = batch
            .fill(&stream, [(&mut first, 1), (&mut second, 3)])
            .unwrap();
        assert_eq!((step.rows(), step.sessions(), step.stride()), (4, 2, 2));
        let words = download(&stream, step.table);
        // Row indices 0 | 0, 1 | 2, (none): three words for five rows.
        assert_eq!(words[..3], [0, 1 | (2 << 32), 0]);
        let row = |r: usize| &words[3 + r * 2 * ENTRY_WORDS..3 + (r + 1) * 2 * ENTRY_WORDS];
        assert_eq!(row(0), expected[0]);
        for r in 1..4 {
            assert_eq!(row(r), expected[1]);
        }
        assert_eq!(
            step.entries_address(1, 1) - step.table.address(),
            3 * 8 + 3 * 32
        );
        assert_eq!(step.row_index_address(3) - step.table.address(), 12);
        let needs = SlotNeeds {
            stride: 2,
            entry: 1,
            first: 0,
            rows: 4,
            extents: SlotExtents {
                row_bytes: 2048,
                history_bytes: 0,
            },
            sessions: SlotSessions::Any,
        };
        assert!(step.require(&stream, "slots", &needs).is_ok());
        assert!(
            step.require(
                &stream,
                "slots",
                &SlotNeeds {
                    sessions: SlotSessions::Distinct,
                    ..needs
                }
            )
            .is_err()
        );
    }

    #[test]
    fn a_step_refuses_too_many_rows_and_other_widths() {
        let stream = Stream::new().unwrap();
        let mut narrow = table(&stream, 1, 1);
        let mut wide = table(&stream, 2, 1);
        let mut batch = SlotBatch::new(&stream, 2, 2).unwrap();
        assert!(batch.fill(&stream, [(&mut narrow, 1)]).is_err());
        assert!(batch.fill(&stream, [(&mut wide, 3)]).is_err());
        assert!(batch.fill(&stream, [(&mut wide, 0)]).is_err());
        assert!(batch.fill::<F16, f32>(&stream, []).is_err());
    }
}
