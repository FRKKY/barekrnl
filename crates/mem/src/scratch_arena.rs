//! Pass scratch at fixed addresses whose pages past a resident width take
//! memory only while a wider pass needs them (Gufo's
//! `src/core/hip/scratch_arena.{hpp,cpp}`, #1265 with #1308's remap barrier
//! and #1928's sets), without HIP: the device calls are a
//! [`ScratchBackend`], which barekrnl-hip implements.
//!
//! Buffers are carved at their widest size, so kernel arguments and captured
//! graphs never change. Resident ranges (what narrow passes touch) are backed
//! for the arena's life; [`ScratchArena::map_transient_set`] backs the other
//! carved pages of one set, and [`ScratchArena::release_transient`] returns
//! those pages to the driver, not to the state page pool, so the memory is
//! free again for the RAM cache and the rest of the host. Sets
//! ([`ScratchArena::start_set`]) carve the same buffers at several widths in
//! their own addresses, so a pass maps only the width it needs: creating
//! pages costs the driver about 11 ms per GiB. Unlike regions, the arena
//! promises nothing to the [`crate::StateLedger`]: a caller maps transient
//! pages only when the host has them to spare.
//!
//! Released transient pages leave their addresses dirty: the device goes on
//! reaching the old pages, which the driver has freed, until the
//! [`RemapBarrier`] settled, so mapping them again settles it before any
//! pass uses the rows (about 0.07 ms with the HIP backend's translation
//! flush, once per wide pass).
//!
//! Rust only: a pass that uses the transient pages holds them
//! ([`ScratchArena::hold`]); a release refuses while a hold exists, so the
//! thread that releases at idle needs no lock of the model that runs the
//! passes.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::address_space;
use crate::ledger::PAGE_BYTES;
use crate::remap_barrier::RemapBarrier;

/// The device side of a [`ScratchArena`]: reserved addresses in whole
/// pages, and runs of pages mapped into them, each one allocation of the
/// driver (`hipMemCreate` of the run's size).
pub trait ScratchBackend: Send + Sync + 'static {
    /// Reserved device addresses of whole pages. The backend keeps what it
    /// needs to refuse a run over pages mapped already.
    type Range: Send + Sync;
    /// One allocation mapped at a run of pages of a range, readable and
    /// writable by the device.
    type Run: Send;

    /// Reserves `pages` pages of addresses, aligned to a page.
    fn reserve(&self, pages: usize) -> Option<Self::Range>;

    /// The device address of the range's first byte.
    fn address(&self, range: &Self::Range) -> usize;

    /// Allocates `pages` pages as one allocation and maps it at page
    /// `first` of `range` with device access; `None` when the driver has no
    /// memory, or a page of the run is mapped already, and then nothing is
    /// left mapped.
    fn map_run(&self, range: &Self::Range, first: usize, pages: usize) -> Option<Self::Run>;

    /// Unmaps `runs` and frees their memory after the device's work in
    /// flight. `Err` hands every run back untouched when that cannot happen
    /// now (barekrnl-hip: this thread captures a graph); `Ok` once no run is
    /// mapped any more for the arena (a backend may keep one it failed to
    /// unmap mapped for good, never reachable again). A backend may free the
    /// memory later, on a thread of its own
    /// ([`finish_release`](Self::finish_release)).
    fn unmap_runs(&self, range: &Self::Range, runs: Vec<Self::Run>) -> Result<(), Vec<Self::Run>>;

    /// Waits until the memory of the runs [`unmap_runs`](Self::unmap_runs)
    /// let go of is free (`FinishRelease`); at once for a backend that frees
    /// it there.
    fn finish_release(&self, range: &Self::Range) {
        let _ = range;
    }

    /// The arena ends: unmaps and frees `runs`, once nothing uses them, and
    /// drops `range`. A backend may do it later, on another thread (barekrnl-hip:
    /// through its queue of deferred frees, after a device synchronisation
    /// outside any capture).
    fn release(&self, range: Self::Range, runs: Vec<Self::Run>);
}

/// Why a [`ScratchArena`] call did not carve or map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScratchError {
    /// The reservation is used up, or transient pages are mapped.
    Exhausted,
    /// Another set's transient pages are mapped (or left over from a release
    /// the backend refused), or the set does not exist.
    OtherSet,
    /// A resident range lies outside the carved buffers, or transient pages
    /// are mapped.
    OutsideArena,
    /// The driver had no page, or a page could not be mapped.
    MapFailed,
    /// The remap barrier refused to settle (this thread captures a graph):
    /// transient pages are mapped but not published until a later
    /// [`ScratchArena::map_transient`] settles; resident pages are not
    /// mapped.
    SettleRefused,
}

impl std::fmt::Display for ScratchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Exhausted => "scratch arena exhausted",
            Self::OtherSet => "another scratch set is mapped, or no such set",
            Self::OutsideArena => "scratch resident range is outside the arena",
            Self::MapFailed => "scratch page mapping failed",
            Self::SettleRefused => "scratch remap barrier refused on a capturing thread",
        })
    }
}

impl std::error::Error for ScratchError {}

struct State<R> {
    used_pages: usize,
    /// One flag per page of the reservation.
    resident: Vec<bool>,
    resident_pages: usize,
    resident_runs: Vec<R>,
    transient_runs: Vec<R>,
    transient_mapped: bool,
    /// The first page of each set ([`ScratchArena::start_set`]).
    set_first: Vec<usize>,
    /// The set whose transient runs are mapped (or left over), while any
    /// are.
    mapped_set: usize,
    /// Every transient run is mapped, but the barrier over the released
    /// addresses was refused: nothing is published until a settle succeeds.
    awaiting_settle: bool,
    /// [`RemapBarrier::stamp`] of the last release that unmapped transient
    /// pages; before the first, the stamp the addresses were reserved with
    /// ([`address_space::freed_at`]). Pages mapped while it is not clean
    /// settle first.
    released_at: u64,
    /// Passes that use the transient pages now ([`ScratchArena::hold`]).
    holds: usize,
}

/// Pass scratch of one reservation; see the module documentation.
pub struct ScratchArena<B: ScratchBackend> {
    backend: Arc<B>,
    /// `None` only while the arena drops.
    range: Option<B::Range>,
    base: usize,
    pages: usize,
    state: Mutex<State<B::Run>>,
}

impl<B: ScratchBackend> std::fmt::Debug for ScratchArena<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScratchArena")
            .field("base", &self.base)
            .field("pages", &self.pages)
            .finish_non_exhaustive()
    }
}

/// Pages of `bytes`, rounded up.
fn pages_of(bytes: usize) -> usize {
    bytes.div_ceil(PAGE_BYTES)
}

/// Whether transient pages are mapped (published, waiting for a settle, or
/// left over from a release the backend refused): nothing is carved or made
/// resident then.
fn transient_busy<R>(state: &State<R>) -> bool {
    state.transient_mapped || !state.transient_runs.is_empty()
}

/// The pages of `set`: up to the next set's first, the last one up to the
/// carved end.
fn set_pages<R>(state: &State<R>, set: usize) -> Option<std::ops::Range<usize>> {
    let first = *state.set_first.get(set)?;
    Some(first..state.set_first.get(set + 1).copied().unwrap_or(state.used_pages))
}

/// Bytes of the pages of `set` that are not resident.
fn set_transient_bytes<R>(state: &State<R>, set: usize) -> usize {
    set_pages(state, set)
        .map_or(0, |pages| state.resident[pages].iter().filter(|&&resident| !resident).count())
        * PAGE_BYTES
}

impl<B: ScratchBackend> ScratchArena<B> {
    /// Reserves `capacity` bytes of addresses, rounded up to whole pages
    /// (`Reserve`). `None` for no capacity or when the backend reserves
    /// nothing: callers then allocate their narrow scratch whole. Whether
    /// device memory is demand-mapped at all is the backend owner's check.
    pub fn reserve(backend: &Arc<B>, capacity: usize) -> Option<Self> {
        if capacity == 0 {
            return None;
        }
        let pages = pages_of(capacity);
        pages.checked_mul(PAGE_BYTES)?;
        let range = backend.reserve(pages)?;
        // The addresses may have had another owner's pages, which the device
        // reaches until a barrier: the first pages mapped here settle first.
        let released_at = address_space::freed_at();
        let base = backend.address(&range);
        Some(Self {
            backend: Arc::clone(backend),
            range: Some(range),
            base,
            pages,
            state: Mutex::new(State {
                used_pages: 0,
                resident: vec![false; pages],
                resident_pages: 0,
                resident_runs: Vec::new(),
                transient_runs: Vec::new(),
                transient_mapped: false,
                set_first: vec![0],
                mapped_set: 0,
                awaiting_settle: false,
                released_at,
                holds: 0,
            }),
        })
    }

    fn state(&self) -> MutexGuard<'_, State<B::Run>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The device address of the reservation's first byte.
    pub fn base(&self) -> usize {
        self.base
    }

    /// Bytes of the reservation.
    pub fn capacity_bytes(&self) -> usize {
        self.pages * PAGE_BYTES
    }

    /// The backend's range, for its own checks of carved addresses.
    pub fn range(&self) -> Option<&B::Range> {
        self.range.as_ref()
    }

    /// Carves `bytes` at a page boundary and backs its first `resident`
    /// bytes now (`Take`); returns the device address. Refused when the
    /// reservation is used up or transient pages are mapped. A resident
    /// range that cannot be mapped fails the call, and its pages stay
    /// carved.
    pub fn take(&self, bytes: usize, resident: usize) -> Result<usize, ScratchError> {
        let pages = pages_of(bytes.max(1));
        let mut state = self.state();
        if transient_busy(&state) || pages > self.pages - state.used_pages {
            return Err(ScratchError::Exhausted);
        }
        let address = self.base + state.used_pages * PAGE_BYTES;
        state.used_pages += pages;
        if resident != 0 {
            self.map_resident_locked(&mut state, address, resident.min(pages * PAGE_BYTES))?;
        }
        Ok(address)
    }

    /// Backs `[address, address + bytes)` for the arena's life, for buffers
    /// carved together (sub-buffers of one [`ScratchArena::take`]); refused
    /// outside the carved buffers and while transient pages are mapped
    /// (`MapResident`). Runs the remap barrier first where other pages left
    /// these addresses ([`ScratchError::SettleRefused`] when it cannot).
    pub fn map_resident(&self, address: usize, bytes: usize) -> Result<(), ScratchError> {
        let mut state = self.state();
        self.map_resident_locked(&mut state, address, bytes)
    }

    fn map_resident_locked(
        &self,
        state: &mut State<B::Run>,
        address: usize,
        bytes: usize,
    ) -> Result<(), ScratchError> {
        if bytes == 0 {
            return Ok(());
        }
        let carved = self.base + state.used_pages * PAGE_BYTES;
        let end = address.checked_add(bytes);
        if transient_busy(state) || address < self.base || end.is_none_or(|end| end > carved) {
            return Err(ScratchError::OutsideArena);
        }
        let range = self.range.as_ref().ok_or(ScratchError::MapFailed)?;
        let offset = address - self.base;
        let first = offset / PAGE_BYTES;
        let end = pages_of(offset + bytes);
        // Pages mapped where another owner or a wide pass left pages reach
        // the device only after a barrier. At load.
        if state.resident[first..end].contains(&false)
            && !RemapBarrier::clean(state.released_at)
            && !RemapBarrier::settle()
        {
            return Err(ScratchError::SettleRefused);
        }
        let mut p = first;
        while p < end {
            if state.resident[p] {
                p += 1;
                continue;
            }
            let mut q = p;
            while q < end && !state.resident[q] {
                q += 1;
            }
            let run = self.backend.map_run(range, p, q - p).ok_or(ScratchError::MapFailed)?;
            state.resident_runs.push(run);
            state.resident[p..q].fill(true);
            state.resident_pages += q - p;
            p = q;
        }
        Ok(())
    }

    /// Starts a transient set (`StartSet`): pages carved from here until the
    /// next call belong to it; pages carved before the first call form set
    /// 0. Returns the new set's index (the last one while nothing was carved
    /// into it).
    pub fn start_set(&self) -> usize {
        let mut state = self.state();
        let used = state.used_pages;
        if state.set_first.last() != Some(&used) {
            state.set_first.push(used);
        }
        state.set_first.len() - 1
    }

    /// Bytes [`ScratchArena::map_transient_set`] maps for `set`: its carved
    /// pages that are not resident; zero for no such set.
    pub fn set_transient_bytes(&self, set: usize) -> usize {
        set_transient_bytes(&self.state(), set)
    }

    /// The most any one set maps.
    pub fn transient_bytes(&self) -> usize {
        let state = self.state();
        (0..state.set_first.len()).map(|set| set_transient_bytes(&state, set)).max().unwrap_or(0)
    }

    pub fn resident_bytes(&self) -> usize {
        self.state().resident_pages * PAGE_BYTES
    }

    pub fn transient_mapped(&self) -> bool {
        self.state().transient_mapped
    }

    /// The set whose transient pages are mapped (`mapped_set`); `None`
    /// while none are.
    pub fn mapped_set(&self) -> Option<usize> {
        let state = self.state();
        state.transient_mapped.then_some(state.mapped_set)
    }

    /// [`map_transient_set`](Self::map_transient_set) of set 0, every
    /// carved page where no set was started.
    pub fn map_transient(&self) -> Result<(), ScratchError> {
        self.map_transient_set(0)
    }

    /// Backs every carved page of `set` (`MapTransient`); at once when they
    /// are mapped already, refused ([`ScratchError::OtherSet`], nothing
    /// changed) while another set's are or for no such set. On failure
    /// nothing stays mapped beyond the resident pages. Addresses a release
    /// or an earlier owner left dirty settle the [`RemapBarrier`] before
    /// this returns: call it on the thread that runs the passes, between
    /// their launches. A settle the barrier refuses (this thread captures a
    /// graph) publishes nothing ([`ScratchError::SettleRefused`]): the pages
    /// stay mapped for the next call, which settles first.
    pub fn map_transient_set(&self, set: usize) -> Result<(), ScratchError> {
        // The driver creates no page while it frees the last set's. Not
        // under the lock: the backend's release may wait for a capture.
        self.finish_release();
        let mut state = self.state();
        if transient_busy(&state) && state.mapped_set != set {
            return Err(ScratchError::OtherSet);
        }
        if state.transient_mapped {
            return Ok(());
        }
        let pages = set_pages(&state, set).ok_or(ScratchError::OtherSet)?;
        let range = self.range.as_ref().ok_or(ScratchError::MapFailed)?;
        if !state.awaiting_settle {
            state.mapped_set = set;
            let (mut p, end) = (pages.start, pages.end);
            while p < end {
                if state.resident[p] {
                    p += 1;
                    continue;
                }
                let mut q = p;
                while q < end && !state.resident[q] {
                    q += 1;
                }
                let Some(run) = self.backend.map_run(range, p, q - p) else {
                    // Nothing beyond the resident pages stays mapped; a
                    // backend that cannot unmap now keeps the runs for the
                    // next release.
                    let _ = self.release_locked(&mut state);
                    return Err(ScratchError::MapFailed);
                };
                state.transient_runs.push(run);
                p = q;
            }
        }
        // The addresses had other pages until the last release (or another
        // owner, before the arena), and the device goes on reaching those,
        // which the driver has freed, until the barrier settled: wait for
        // that before a pass uses the rows.
        if !state.transient_runs.is_empty()
            && !RemapBarrier::clean(state.released_at)
            && !RemapBarrier::settle()
        {
            state.awaiting_settle = true;
            return Err(ScratchError::SettleRefused);
        }
        state.awaiting_settle = false;
        state.transient_mapped = true;
        Ok(())
    }

    /// Unmaps and frees the transient pages (`ReleaseTransient`), after the
    /// device's work in flight; nothing when none are mapped. Refused (false)
    /// while a pass holds them ([`ScratchArena::hold`]) or when the backend
    /// cannot unmap now; true when no transient page is mapped afterwards.
    /// The backend may free their memory on a thread of its own: freeing
    /// the 4.6 GiB of a Qwen4-35B-A3B wide set takes the driver about 7 ms
    /// ([`finish_release`](Self::finish_release)).
    pub fn release_transient(&self) -> bool {
        let mut state = self.state();
        if state.holds != 0 {
            return false;
        }
        self.release_locked(&mut state)
    }

    fn release_locked(&self, state: &mut State<B::Run>) -> bool {
        if state.transient_runs.is_empty() {
            state.transient_mapped = false;
            state.awaiting_settle = false;
            return true;
        }
        let Some(range) = self.range.as_ref() else {
            return false;
        };
        let stamp = RemapBarrier::stamp();
        let runs = std::mem::take(&mut state.transient_runs);
        match self.backend.unmap_runs(range, runs) {
            Ok(()) => {
                state.released_at = stamp;
                state.transient_mapped = false;
                state.awaiting_settle = false;
                true
            }
            Err(runs) => {
                // Nothing changed: still mapped, or still partly mapped
                // after a failed map (the next release retries).
                state.transient_runs = runs;
                false
            }
        }
    }

    /// Waits until the pages the last release let go of are free
    /// (`FinishRelease`), before measuring free memory; mapping waits for
    /// them itself.
    pub fn finish_release(&self) {
        if let Some(range) = self.range.as_ref() {
            self.backend.finish_release(range);
        }
    }

    /// Keeps the transient pages mapped while the returned hold lives: a
    /// pass that uses them takes one first. `None` when they are not mapped.
    pub fn hold(self: &Arc<Self>) -> Option<TransientHold<B>> {
        let mut state = self.state();
        if !state.transient_mapped {
            return None;
        }
        state.holds += 1;
        Some(TransientHold { arena: Arc::clone(self) })
    }

    /// Holds that exist now.
    pub fn holds(&self) -> usize {
        self.state().holds
    }
}

impl<B: ScratchBackend> Drop for ScratchArena<B> {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let mut runs = std::mem::take(&mut state.resident_runs);
        runs.append(&mut state.transient_runs);
        if let Some(range) = self.range.take() {
            self.backend.release(range, runs);
        }
    }
}

/// The transient pages of a [`ScratchArena`] stay mapped while this lives.
pub struct TransientHold<B: ScratchBackend> {
    arena: Arc<ScratchArena<B>>,
}

impl<B: ScratchBackend> TransientHold<B> {
    pub fn arena(&self) -> &Arc<ScratchArena<B>> {
        &self.arena
    }
}

impl<B: ScratchBackend> std::fmt::Debug for TransientHold<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TransientHold").field("arena", &self.arena).finish()
    }
}

impl<B: ScratchBackend> Drop for TransientHold<B> {
    fn drop(&mut self) {
        let mut state = self.arena.state();
        state.holds = state.holds.saturating_sub(1);
    }
}
