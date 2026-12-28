//! One buffer of session state at a fixed address, backed by pages as rows
//! are written (Gufo's `src/core/hip/state_region.{hpp,cpp}` at
//! gufo-org/gufo#1429), and the pages it shares with checkpoints and the
//! sessions that restore them ([`SharedPage`]).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use crate::account::{RegionShape, StateAccount};
use crate::address_space;
use crate::backend::StateBackend;
use crate::ledger::{PAGE_BYTES, StateLedger, round_up_to_page};
use crate::page_pool::{CopySource, PageKeep, PagePool};
use crate::remap_barrier::{DeviceWorkScope, RemapBarrier};
use crate::shared_page::SharedPage;

/// Why a region could not be created or backed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionError {
    /// No rows, or a span past the address space.
    InvalidShape,
    /// The whole allocation of a region without demand mapping failed.
    AllocationFailed,
    /// No page left, or the session's account cannot charge one more.
    Exhausted,
    /// The driver refused to map a page.
    MapFailed,
    /// The driver refused to make mapped pages accessible.
    AccessFailed,
    /// Clearing recycled pages failed.
    ClearFailed,
    /// The remap barrier, or a page copy or clear after it, failed
    /// (`kNotSettled`): the rows of the write or restore are not to be used.
    SettleFailed,
}

impl std::fmt::Display for RegionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidShape => "invalid state region shape",
            Self::AllocationFailed => "state region allocation failed",
            Self::Exhausted => "state memory exhausted",
            Self::MapFailed => "state page map failed",
            Self::AccessFailed => "state page access failed",
            Self::ClearFailed => "state page clear failed",
            Self::SettleFailed => {
                "state pages not settled: the remap barrier or a page copy failed"
            }
        })
    }
}

impl std::error::Error for RegionError {}

/// The stride and bytes of `shape` (`CheckedShape`), with room to round the
/// bytes up to a page.
fn checked_shape(shape: &RegionShape) -> Option<(usize, usize)> {
    if shape.row_bytes == 0 || shape.rows == 0 || shape.segments == 0 {
        return None;
    }
    let run = shape.rows.checked_mul(shape.row_bytes)?;
    let stride = if shape.segment_stride != 0 { shape.segment_stride } else { run };
    if stride < run {
        return None;
    }
    let bytes = (shape.segments - 1).checked_mul(stride)?.checked_add(run)?;
    (bytes <= usize::MAX - PAGE_BYTES).then_some((stride, bytes))
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

struct Mapped<B: StateBackend> {
    pool: Arc<PagePool<B>>,
    /// `None` only while the region drops. Shared with the copies and
    /// clears the pool queues into it, which the region drops before it
    /// unmaps a page.
    range: Option<Arc<B::Range>>,
    pages: usize,
    reserved_bytes: usize,
    /// The first byte, for the pool's registry.
    base: usize,
}

enum Memory<B: StateBackend> {
    Mapped(Mapped<B>),
    Whole { backend: Arc<B>, whole: B::Whole },
}

struct Pages<B: StateBackend> {
    mapped: Vec<bool>,
    /// [`RemapBarrier::stamp`] of the moment each page's address last lost a
    /// mapping; 0 for an address that never had one.
    unmapped_at: Vec<u64>,
    /// Set for a page that has, or had, another user; `None` for a page
    /// only this region ever used.
    shared: Vec<Option<Arc<SharedPage<B>>>>,
    /// For a page this region wrote itself: the byte, from the region's
    /// start, up to which others share its rows; the region goes on writing
    /// past it in place. A page mapped from a checkpoint
    /// ([`Region::restore`]) is shared whole and `written_here` is false: any
    /// write replaces it.
    shared_until: Vec<usize>,
    written_here: Vec<bool>,
    requested_rows: usize,
    /// Recycled pages a failed call mapped but did not clear: the next call
    /// clears them before it publishes their rows.
    uncleared: Vec<usize>,
    /// Pages a failed call mapped but could not make accessible: the next
    /// call does that before it publishes their rows (Rust only; Gufo #1531
    /// gives them back).
    unaccessed: Vec<usize>,
    /// [`Region::ensure`] mapped a page at a dirty address and no settle
    /// answered it yet: no row of it is published before one does (Rust
    /// only).
    remap_owed: bool,
}

/// One buffer at a fixed address for its whole size, backed by physical
/// pages from the front of each segment as rows are written (`Region`). The
/// address never changes, so captured graphs and kernel arguments stay
/// valid, and growth copies nothing.
///
/// Every writer backs its rows first: [`Region::ensure`] before the write,
/// at one choke point per model, including cache restores. Reads past the
/// backed rows fault, so a model maps a tile's worth of rows past its
/// frontier.
///
/// Rows are append-only, so a page of written rows can serve several users
/// at once: this region, the RAM cache that retains the rows for a
/// checkpoint ([`Region::share`]), and regions that restore the checkpoint
/// by mapping the page instead of copying it ([`Region::restore`]). A user
/// that must write shared rows calls [`Region::prepare_write`] first. Only
/// regions whose pages belong to one segment each share pages, and only
/// where the cache may hold device pages
/// ([`StateLedger::lending_enabled`]).
///
/// Without a page pool the region allocates its full size, zeroed, and
/// [`Region::ensure`] only clamps.
pub struct Region<B: StateBackend> {
    id: u64,
    shape: RegionShape,
    stride: usize,
    bytes: usize,
    memory: Memory<B>,
    account: Option<Arc<StateAccount>>,
    tokens_per_row: usize,
    pages: Mutex<Pages<B>>,
    /// Pages belong to one segment each: one segment, or segments that
    /// start on a page. Only such a region shares pages.
    shareable: bool,
    /// Bytes from a segment's start below which a page may be shared: the
    /// lock-free test of [`Region::prepare_write`].
    shared_end: AtomicUsize,
    backed_rows: AtomicUsize,
    mapped_bytes: AtomicUsize,
}

impl<B: StateBackend> std::fmt::Debug for Region<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Region")
            .field("id", &self.id)
            .field("shape", &self.shape)
            .field("bytes", &self.bytes)
            .field("demand_mapped", &self.demand_mapped())
            .field("backed_rows", &self.backed_rows())
            .field("mapped_bytes", &self.mapped_bytes())
            .finish_non_exhaustive()
    }
}

impl<B: StateBackend> Pages<B> {
    fn new(pages: usize, requested_rows: usize) -> Self {
        Self {
            mapped: vec![false; pages],
            unmapped_at: vec![0; pages],
            shared: (0..pages).map(|_| None).collect(),
            shared_until: vec![0; pages],
            written_here: vec![false; pages],
            requested_rows,
            uncleared: Vec::new(),
            unaccessed: Vec::new(),
            remap_owed: false,
        }
    }

    /// Whether another user shares page `p` (`SharedWithOthers`). New users
    /// come only through [`Region::share`] and from existing users, so a
    /// sole owner under the region's lock stays one.
    fn shared_with_others(&self, p: usize) -> bool {
        self.shared[p].as_ref().is_some_and(|page| Arc::strong_count(page) > 1)
    }
}

impl<B: StateBackend> Region<B> {
    /// A demand-mapped region from `pool` when there is one and it can
    /// reserve the addresses, else the whole buffer from `backend`, zeroed
    /// like the pages and the buffers regions replace (`Region::Create`).
    /// With `account`, the region's pages are charged to that session, and
    /// its rows are `tokens_per_row` tokens each.
    pub fn create(
        pool: Option<&Arc<PagePool<B>>>,
        backend: &Arc<B>,
        home: &B::Home,
        shape: RegionShape,
        account: Option<&Arc<StateAccount>>,
        tokens_per_row: usize,
    ) -> Result<Arc<Self>, RegionError> {
        if let Some(pool) = pool
            && let Some(region) = Self::demand_mapped_in(pool, shape, account, tokens_per_row)?
        {
            return Ok(region);
        }
        Self::whole(backend, home, shape)
    }

    /// A demand-mapped region of `pool`; `None` when the addresses cannot be
    /// reserved.
    pub fn demand_mapped_in(
        pool: &Arc<PagePool<B>>,
        shape: RegionShape,
        account: Option<&Arc<StateAccount>>,
        tokens_per_row: usize,
    ) -> Result<Option<Arc<Self>>, RegionError> {
        let (stride, bytes) = checked_shape(&shape).ok_or(RegionError::InvalidShape)?;
        let backend = pool.backend();
        let pages = round_up_to_page(bytes) / PAGE_BYTES;
        let Some(range) = backend.reserve(pages) else {
            return Ok(None);
        };
        // The addresses may have had another owner's pages, which the device
        // reaches until a barrier (`ReserveAddresses`). Sessions are created
        // at load and between requests, never mid-pass.
        if !RemapBarrier::clean(address_space::freed_at()) && !RemapBarrier::settle() {
            return Err(RegionError::SettleFailed);
        }
        let base = backend.address(&range);
        let reserved_bytes = shape.page_bytes(shape.rows);
        let tokens_per_row = tokens_per_row.max(1);
        let region = Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            stride,
            bytes,
            memory: Memory::Mapped(Mapped {
                pool: pool.clone(),
                range: Some(Arc::new(range)),
                pages,
                reserved_bytes,
                base,
            }),
            account: account.cloned(),
            tokens_per_row,
            pages: Mutex::new(Pages::new(pages, 0)),
            // Pages belong to one segment each when segments start on a
            // page.
            shareable: shape.segments == 1 || stride.is_multiple_of(PAGE_BYTES),
            shared_end: AtomicUsize::new(0),
            backed_rows: AtomicUsize::new(0),
            mapped_bytes: AtomicUsize::new(0),
        });
        pool.register_region(base, bytes, Arc::downgrade(&region));
        StateLedger::process().add_reserved(reserved_bytes);
        pool.warm(reserved_bytes);
        if let Some(account) = account {
            let weak: Weak<Self> = Arc::downgrade(&region);
            let backend = backend.clone();
            account.add_region(
                shape,
                tokens_per_row,
                Some(Arc::new(move |rows| {
                    if let Some(region) = weak.upgrade() {
                        region.trim_to(rows);
                        // The trim may hold the last handle, as a map-ahead
                        // job may.
                        if let Some(region) = Arc::into_inner(region) {
                            backend.release_region(region);
                        }
                    }
                })),
            );
        }
        Ok(Some(region))
    }

    /// The whole buffer of `shape` from `backend`, zeroed, with every row
    /// backed.
    pub fn whole(
        backend: &Arc<B>,
        home: &B::Home,
        shape: RegionShape,
    ) -> Result<Arc<Self>, RegionError> {
        let (stride, bytes) = checked_shape(&shape).ok_or(RegionError::InvalidShape)?;
        let whole = backend.allocate_whole(home, bytes).ok_or(RegionError::AllocationFailed)?;
        Ok(Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            shape,
            stride,
            bytes,
            memory: Memory::Whole { backend: backend.clone(), whole },
            account: None,
            tokens_per_row: 1,
            pages: Mutex::new(Pages::new(0, shape.rows)),
            shareable: false,
            shared_end: AtomicUsize::new(0),
            backed_rows: AtomicUsize::new(shape.rows),
            mapped_bytes: AtomicUsize::new(bytes),
        }))
    }

    /// A process-unique id.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The device address of the first byte.
    pub fn address(&self) -> usize {
        match &self.memory {
            Memory::Mapped(mapped) => mapped.base,
            Memory::Whole { backend, whole } => backend.whole_address(whole),
        }
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn shape(&self) -> &RegionShape {
        &self.shape
    }

    pub fn demand_mapped(&self) -> bool {
        matches!(self.memory, Memory::Mapped(_))
    }

    /// The pool of a demand-mapped region.
    pub fn pool(&self) -> Option<&Arc<PagePool<B>>> {
        match &self.memory {
            Memory::Mapped(mapped) => Some(&mapped.pool),
            Memory::Whole { .. } => None,
        }
    }

    /// The reserved addresses of a demand-mapped region.
    pub fn range(&self) -> Option<&B::Range> {
        match &self.memory {
            Memory::Mapped(mapped) => mapped.range.as_deref(),
            Memory::Whole { .. } => None,
        }
    }

    /// The allocation of a region without demand mapping.
    pub fn whole_memory(&self) -> Option<&B::Whole> {
        match &self.memory {
            Memory::Whole { whole, .. } => Some(whole),
            Memory::Mapped(_) => None,
        }
    }

    /// The allocation of a region without demand mapping, while nothing
    /// else holds the region.
    pub fn whole_memory_mut(&mut self) -> Option<&mut B::Whole> {
        match &mut self.memory {
            Memory::Whole { whole, .. } => Some(whole),
            Memory::Mapped(_) => None,
        }
    }

    pub fn account(&self) -> Option<&Arc<StateAccount>> {
        self.account.as_ref()
    }

    /// Rows backed in every segment; lock-free.
    pub fn backed_rows(&self) -> usize {
        self.backed_rows.load(Ordering::Acquire)
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes.load(Ordering::Relaxed)
    }

    fn lock(&self) -> MutexGuard<'_, Pages<B>> {
        self.pages.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Backs rows `[0, rows)` of every segment now. Rows past the shape
    /// clamp. Lock-free when they are already backed.
    pub fn ensure(&self, rows: usize) -> Result<(), RegionError> {
        let rows = rows.min(self.shape.rows);
        if self.backed_rows() >= rows {
            return Ok(());
        }
        let Memory::Mapped(mapped) = &self.memory else {
            return Ok(());
        };
        let mut pages = self.lock();
        if self.backed_rows() >= rows {
            return Ok(());
        }
        self.map_pages(mapped, &mut pages, rows, false)
    }

    /// [`Region::ensure`] for map-ahead: backs at most
    /// [`Region::ahead_limit`] rows, read under the region's lock, so a
    /// session trimmed meanwhile (trimming lowers the need first) is not
    /// mapped again.
    pub fn ensure_ahead(&self, rows: usize) -> bool {
        let Memory::Mapped(mapped) = &self.memory else {
            return true;
        };
        let mut pages = self.lock();
        let rows = self.ahead_limit(rows);
        if self.backed_rows() >= rows {
            return true;
        }
        self.map_pages(mapped, &mut pages, rows, true).is_ok()
    }

    /// Asks the pool thread to back rows `[0, rows)`. Returns at once.
    /// While sessions share their state, only rows the account's need
    /// covers are mapped ahead.
    pub fn map_ahead(self: &Arc<Self>, rows: usize) {
        let rows = self.ahead_limit(rows);
        if let Memory::Mapped(mapped) = &self.memory
            && rows > self.backed_rows()
        {
            mapped.pool.map_ahead(self, rows);
        }
    }

    /// `rows` clamped to what map-ahead may back: the session's need, which
    /// may have fallen since a job was queued (a trimmed session).
    pub fn ahead_limit(&self, rows: usize) -> usize {
        let rows = rows.min(self.shape.rows);
        // Only sessions that share their state claim a need; the others map
        // ahead freely, as without accounts.
        match &self.account {
            Some(account) if StateLedger::process().promise_cap() != 0 => rows
                .min(account.rows_for(account.need_tokens(), self.tokens_per_row, self.shape.rows)),
            _ => rows,
        }
    }

    /// Unmaps every page that rows `[0, rows)` of no segment use. Unmapping
    /// waits for all in-flight GPU work on the device: call it only where
    /// nothing reads or writes this region. Pages return to the pool (a
    /// shared page to its other users); rows backed again later map new
    /// pages at these addresses behind the remap barrier.
    pub fn trim_to(&self, rows: usize) {
        let Memory::Mapped(mapped) = &self.memory else {
            return;
        };
        let rows = rows.min(self.shape.rows);
        let mut pages = self.lock();
        let mut release = vec![true; mapped.pages];
        if rows != 0 {
            for segment in 0..self.shape.segments {
                let start = segment * self.stride;
                let end = (start + rows * self.shape.row_bytes).div_ceil(PAGE_BYTES);
                for keep in &mut release[start / PAGE_BYTES..end] {
                    *keep = false;
                }
            }
        }
        if !release.iter().zip(&pages.mapped).any(|(&release, &mapped)| release && mapped) {
            return;
        }
        RemapBarrier::hold();
        self.unmap_marked(mapped, &mut pages, &release);
        RemapBarrier::release();
        // Pages that went need no clear or access any more.
        let Pages { mapped: still_mapped, uncleared, unaccessed, .. } = &mut *pages;
        uncleared.retain(|&p| still_mapped[p]);
        unaccessed.retain(|&p| still_mapped[p]);
        pages.requested_rows = pages.requested_rows.min(rows);
        self.backed_rows.store(self.backed_rows().min(rows), Ordering::Release);
        self.settle_shared_end(&pages);
    }

    // Shared pages.

    /// Page `page` as a shared page, for a user of bytes below `end_byte`
    /// of the region (`Region::Share`). `None` when the region cannot share
    /// it; the user then copies the rows. The region keeps writing rows at
    /// or past `end_byte` in place.
    pub fn share(&self, page: usize, end_byte: usize) -> Option<Arc<SharedPage<B>>> {
        let Memory::Mapped(mapped) = &self.memory else {
            return None;
        };
        if !self.shareable || !StateLedger::process().lending_enabled() {
            return None;
        }
        let range = mapped.range.as_ref()?;
        let mut pages = self.lock();
        if page >= mapped.pages
            || !pages.mapped[page]
            || end_byte > (page + 1).checked_mul(PAGE_BYTES)?
        {
            return None;
        }
        if pages.shared[page].is_none() {
            let handle = mapped.pool.backend().share_mapped(range, page)?;
            pages.shared[page] = Some(SharedPage::new(mapped.pool.clone(), handle));
        }
        pages.shared_until[page] = pages.shared_until[page].max(end_byte);
        let end = end_byte.saturating_sub(self.segment_start(page));
        if end > self.shared_end.load(Ordering::Relaxed) {
            self.shared_end.store(end, Ordering::Release);
        }
        pages.shared[page].clone()
    }

    /// Before writing rows `[first_row, end_row)`: every page of those rows
    /// that others share becomes private to the region (`PrepareWrite`).
    /// Rows below `kept_rows` hold data the caller still needs (when
    /// appending, the rows before `first_row`; when rewriting rows in place,
    /// all of them): a page that holds any is copied, the others are
    /// replaced by cleared pages. Lock-free when no page of the region can
    /// be shared. Replacing a page unmaps it, which waits for in-flight GPU
    /// work: call it on the thread that runs the model, between its
    /// launches. A replaced page reaches the device, and gets its copy or is
    /// cleared, only in [`Region::settle_remaps`]: call that once after
    /// `prepare_write` on every region of the write and before launching it.
    pub fn prepare_write(
        &self,
        first_row: usize,
        end_row: usize,
        kept_rows: usize,
    ) -> Result<(), RegionError> {
        let Memory::Mapped(mapped) = &self.memory else {
            return Ok(());
        };
        if first_row >= end_row {
            return Ok(());
        }
        let row_bytes = self.shape.row_bytes;
        let first_byte = first_row.saturating_mul(row_bytes);
        if first_byte >= self.shared_end.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut pages = self.lock();
        let end_row = end_row.min(self.shape.rows);
        let kept_bytes = kept_rows.min(self.shape.rows) * row_bytes;
        let end_byte = end_row * row_bytes;
        let mut replaced = false;
        // One wait for scratch addresses for the whole write, not one per
        // run.
        let mut patience = PagePool::<B>::ALIAS_WAIT;
        // Only regions whose pages belong to one segment each share any.
        if self.shareable {
            for segment in 0..self.shape.segments {
                let start = segment * self.stride;
                let last = mapped.pages.min((start + end_byte).div_ceil(PAGE_BYTES));
                let mut p = (start + first_byte) / PAGE_BYTES;
                while p < last {
                    if !Self::must_replace(&mut pages, p, start + first_byte) {
                        p += 1;
                        continue;
                    }
                    // One run of neighbours that are all copied or all
                    // cleared.
                    let copy = p * PAGE_BYTES < start + kept_bytes;
                    // Copy runs as long as the scratch addresses allow:
                    // fewer while some are stuck, which a settle within this
                    // write may make them.
                    let copy_run = if copy { mapped.pool.copy_run_limit().max(1) } else { 0 };
                    let mut end = p + 1;
                    while end < last
                        && Self::must_replace(&mut pages, end, start + first_byte)
                        && (end * PAGE_BYTES < start + kept_bytes) == copy
                        && (!copy || end - p < copy_run)
                    {
                        end += 1;
                    }
                    let done = self
                        .replace_run(mapped, &mut pages, p, end - p, copy, &mut patience)
                        .inspect_err(|_| {
                            // No settle_remaps follows a write that failed:
                            // the holds before its unmaps end here.
                            RemapBarrier::release_all();
                        })?;
                    replaced = true;
                    p += done;
                }
            }
        }
        if replaced
            || self.shared_end.load(Ordering::Relaxed) <= end_byte.div_ceil(PAGE_BYTES) * PAGE_BYTES
        {
            self.settle_shared_end(&pages);
        }
        Ok(())
    }

    /// Before a restore brings rows `[0, rows)` (`Region::Restore`): page
    /// `p` maps `plan[p]` where that is set (rows restored without a copy),
    /// and every other page of those rows is private to the region or
    /// unmapped, so a load may write it. Pages past the rows stay as they
    /// are. Returns, per page of `plan`, whether the region now maps the
    /// planned page; a page that could not be mapped, or the device not
    /// given access to, is left for a copy.
    /// Rows are backed afterwards only as far as [`Region::backed_rows`]
    /// says: [`Region::ensure`] before loading. Same thread rule as
    /// [`Region::prepare_write`], and [`Region::settle_remaps`] once after
    /// `restore` on every region of the restore, before anything reads,
    /// loads or maps the rows ahead. An empty plan only releases what
    /// others share.
    pub fn restore(&self, plan: &[Option<Arc<SharedPage<B>>>], rows: usize) -> Vec<bool> {
        let mut adopted = vec![false; plan.len()];
        let Memory::Mapped(mapped) = &self.memory else {
            return adopted;
        };
        let Some(range) = mapped.range.as_ref() else {
            return adopted;
        };
        let backend = mapped.pool.backend();
        let mut pages = self.lock();
        let rows = rows.min(self.shape.rows);
        // Whether page `p` holds any of rows [0, rows) of its segment. A
        // region that shares no page has none to release or map.
        let row_bytes = rows * self.shape.row_bytes;
        let written =
            |p: usize| self.shareable && p * PAGE_BYTES - self.segment_start(p) < row_bytes;
        let mut drop = vec![false; mapped.pages];
        let mut dropped = false;
        for p in 0..mapped.pages {
            if !pages.mapped[p] || !written(p) {
                continue;
            }
            let want = plan.get(p).and_then(Option::as_ref);
            match want {
                // Already here: the checkpoint came from this page.
                Some(want)
                    if pages.shared[p].as_ref().is_some_and(|own| Arc::ptr_eq(own, want)) =>
                {
                    adopted[p] = true;
                }
                Some(_) => {
                    drop[p] = true;
                    dropped = true;
                }
                None if pages.shared_with_others(p) => {
                    drop[p] = true;
                    dropped = true;
                }
                None => {}
            }
        }
        if dropped {
            // As in replace_run: held until the caller's settle_remaps.
            RemapBarrier::hold();
            self.unmap_marked(mapped, &mut pages, &drop);
        }
        // Dropped addresses get pages again as the restore's loads arrive:
        // the caller's barrier makes them clean now, so the pool's thread
        // can back them ahead instead of each load doing it behind the
        // model's work.
        let mut remapped = dropped;
        // Pages the device got no access to: given back below, for the
        // loads.
        let mut refused = Vec::new();
        let (mut run_begin, mut run_end) = (0usize, 0usize);
        let flush = |begin: &mut usize, end: &mut usize, refused: &mut Vec<bool>| {
            if *end != *begin && !backend.set_access(range, *begin, *end - *begin) {
                refused.resize(mapped.pages, false);
                refused[*begin..*end].fill(true);
            }
            *begin = 0;
            *end = 0;
        };
        for (p, want) in plan.iter().enumerate().take(mapped.pages) {
            let Some(want) = want else {
                continue;
            };
            if pages.mapped[p] || !written(p) {
                continue;
            }
            if let Some(account) = &self.account
                && !account.on_map(PAGE_BYTES)
            {
                continue;
            }
            let mapped_here =
                want.handle().is_some_and(|handle| backend.map(range, p, handle).is_ok());
            if !mapped_here {
                if let Some(account) = &self.account {
                    account.on_unmap(PAGE_BYTES);
                }
                continue;
            }
            if !RemapBarrier::clean(pages.unmapped_at[p]) {
                remapped = true;
            }
            pages.shared[p] = Some(want.clone());
            pages.shared_until[p] = (p + 1) * PAGE_BYTES;
            pages.written_here[p] = false;
            want.add_region();
            pages.mapped[p] = true;
            self.mapped_bytes.fetch_add(PAGE_BYTES, Ordering::Relaxed);
            adopted[p] = true;
            if run_end != p {
                flush(&mut run_begin, &mut run_end, &mut refused);
            }
            if run_end == run_begin {
                run_begin = p;
            }
            run_end = p + 1;
        }
        flush(&mut run_begin, &mut run_end, &mut refused);
        if !refused.is_empty() {
            // As above: held until the caller's settle_remaps, whose barrier
            // then also cleans these addresses for the loads.
            RemapBarrier::hold();
            self.unmap_marked(mapped, &mut pages, &refused);
            remapped = true;
            for (adopted, &refused) in adopted.iter_mut().zip(&refused) {
                *adopted &= !refused;
            }
        }
        if remapped {
            RemapBarrier::note_remap();
        }
        let backed = self.mapped_prefix_rows(&pages);
        pages.requested_rows = backed;
        self.backed_rows.store(backed, Ordering::Release);
        self.shared_end.store(self.shared_end_of(&pages), Ordering::Release);
        adopted
    }

    /// After [`Region::prepare_write`] or [`Region::restore`] remapped
    /// pages: lets the device reach them ([`RemapBarrier`]), then fills or
    /// clears the replaced pages (`SettleRemaps`). One call serves every
    /// region of the device; without remaps it costs two atomic reads.
    /// [`RegionError::SettleFailed`] when the barrier or a page copy failed,
    /// also one this thread queued that another call ran and gave up
    /// ([`PagePool::settle_remaps`]): then the rows of the write or restore
    /// are not to be used, and every
    /// later write or restore must settle again before the device uses
    /// them, as each one's own call does. Same thread rule as
    /// [`Region::prepare_write`].
    pub fn settle_remaps(&self) -> Result<(), RegionError> {
        let Memory::Mapped(mapped) = &self.memory else {
            return Ok(());
        };
        if mapped.pool.settle_remaps() { Ok(()) } else { Err(RegionError::SettleFailed) }
    }

    /// Drops the copies and clears still queued into this region's pages,
    /// also those a running settle took, waiting only for those it launched
    /// already (Rust only). For the owner that lets the region go: barekrnl-hip
    /// calls it before it hands the last handle to its queue of deferred
    /// frees, so the region's drop there finds no work into its pages.
    pub fn drop_queued_work(&self) {
        let Memory::Mapped(mapped) = &self.memory else {
            return;
        };
        if let Some(range) = &mapped.range {
            mapped.pool.drop_fixups(range, 0, mapped.pages);
        }
    }

    /// Pages this region maps that another user shares.
    pub fn shared_pages(&self) -> usize {
        let pages = self.lock();
        (0..pages.mapped.len()).filter(|&p| pages.mapped[p] && pages.shared_with_others(p)).count()
    }

    /// Whether a write starting at `first_byte` must first replace page `p`
    /// (`MustReplace`): others use the page, and the write is not this
    /// region appending past the rows they share.
    fn must_replace(pages: &mut Pages<B>, p: usize, first_byte: usize) -> bool {
        if !pages.mapped[p] || pages.shared[p].is_none() {
            return false;
        }
        if !pages.shared_with_others(p) {
            // The last other user left: the page is this region's alone
            // again.
            pages.written_here[p] = true;
            pages.shared_until[p] = p * PAGE_BYTES;
            return false;
        }
        !pages.written_here[p] || first_byte.max(p * PAGE_BYTES) < pages.shared_until[p]
    }

    /// First byte of the segment page `p` lies in, in a region whose pages
    /// belong to one segment each (`SegmentStart`).
    fn segment_start(&self, p: usize) -> usize {
        if self.shape.segments == 1 { 0 } else { p * PAGE_BYTES / self.stride * self.stride }
    }

    /// Bytes from its segment's start at which the last page others share
    /// ends, over all segments; 0 without one (`SharedEnd`).
    fn shared_end_of(&self, pages: &Pages<B>) -> usize {
        let count = pages.mapped.len();
        if self.shape.segments == 1 {
            return (0..count)
                .rev()
                .find(|&p| pages.mapped[p] && pages.shared_with_others(p))
                .map_or(0, |p| (p + 1) * PAGE_BYTES);
        }
        (0..count)
            .filter(|&p| pages.mapped[p] && pages.shared_with_others(p))
            .map(|p| (p + 1) * PAGE_BYTES - self.segment_start(p))
            .max()
            .unwrap_or(0)
    }

    /// Lowers `shared_end` to the end of the last page others still share
    /// (`SettleSharedEnd`).
    fn settle_shared_end(&self, pages: &Pages<B>) {
        let end = self.shared_end.load(Ordering::Relaxed).min(self.shared_end_of(pages));
        self.shared_end.store(end, Ordering::Release);
    }

    /// Rows of every segment that the mapped pages cover from its start
    /// (`MappedPrefixRows`).
    fn mapped_prefix_rows(&self, pages: &Pages<B>) -> usize {
        let mut backed = self.shape.rows;
        for segment in 0..self.shape.segments {
            let start = segment * self.stride;
            let last = (start + self.shape.rows * self.shape.row_bytes).div_ceil(PAGE_BYTES);
            let mut p = start / PAGE_BYTES;
            while p < last && pages.mapped[p] {
                p += 1;
            }
            backed = backed.min(if p * PAGE_BYTES > start {
                self.covered_rows(p * PAGE_BYTES, segment)
            } else {
                0
            });
        }
        backed
    }

    /// Replaces pages `[first, first + count)`, all shared with others, by
    /// pages of the region's own: copies of them (`copy`) or cleared pages
    /// (`ReplaceRun`). Returns the pages it replaced from `first`: fewer
    /// copies than `count` when too few scratch addresses could be had.
    /// `patience` is what is left of the write's wait for scratch addresses
    /// ([`PagePool::aliases_for_copy`]).
    fn replace_run(
        &self,
        mapped: &Mapped<B>,
        pages: &mut Pages<B>,
        first: usize,
        mut count: usize,
        copy: bool,
        patience: &mut Duration,
    ) -> Result<usize, RegionError> {
        let pool = &mapped.pool;
        let backend = pool.backend();
        let Some(range) = mapped.range.as_ref() else {
            return Err(RegionError::MapFailed);
        };
        let ledger = StateLedger::process();
        // Kept until the copy ran: the other users may let go of the page.
        // Declared before the sources, which drop first: an alias given back
        // on the way out holds its page until it is unmapped.
        let mut old: Vec<Option<Arc<SharedPage<B>>>> = vec![None; count];
        let mut fresh = Vec::with_capacity(count);
        for _ in 0..count {
            match pool.acquire() {
                Some(page) => fresh.push(page),
                None => {
                    for (page, _) in fresh {
                        pool.release(page);
                    }
                    return Err(RegionError::Exhausted);
                }
            }
        }
        // A copy reads the shared pages through a second mapping, since
        // their addresses here take the new pages now. The copy itself, like
        // a clear, waits for the barrier: until then these addresses still
        // reach the shared pages.
        let mut sources: Vec<Option<CopySource<'_, B>>> = Vec::new();
        if copy {
            let handles = (first..first + count)
                .map_while(|p| pages.shared[p].as_ref().and_then(|page| page.handle()))
                .collect::<Vec<_>>();
            if handles.len() == count {
                sources =
                    pool.aliases_for_copy(handles, Some(patience)).into_iter().map(Some).collect();
            }
            if sources.is_empty() {
                // Any it mapped came back: no copy read them, and this
                // region holds their pages until they are unmapped, now.
                RemapBarrier::hold();
                pool.unmap_done_aliases();
                RemapBarrier::release();
                for (page, _) in fresh {
                    pool.release(page);
                }
                return Err(RegionError::SettleFailed);
            }
            // Fewer when too few scratch addresses could be had: stuck ones,
            // also those the settle it ran made stuck, or others' still held
            // once the wait ran out. The run goes on shorter.
            for (page, _) in fresh.drain(sources.len()..) {
                pool.release(page);
            }
            count = sources.len();
            old.truncate(count);
        }
        // Until the caller's settle_remaps: an unmap waits for device work
        // in flight, other threads' included.
        RemapBarrier::hold();
        let unmapped = backend.unmap(range, first, count);
        if unmapped.len() != count {
            // The driver kept the shared pages mapped: nothing changed. The
            // aliases go back with the sources.
            drop(sources);
            pool.unmap_done_aliases();
            for (page, _) in fresh {
                pool.release(page);
            }
            return Err(RegionError::MapFailed);
        }
        // The region's handles of the shared pages go; their own handles
        // keep them.
        drop(unmapped);
        let stamp = RemapBarrier::stamp();
        let mut ok = true;
        let mut recycled = vec![false; count];
        for (k, (page, reused)) in fresh.into_iter().enumerate() {
            let p = first + k;
            recycled[k] = reused;
            old[k] = pages.shared[p].take();
            if let Some(old) = &old[k] {
                old.remove_region();
            }
            pages.unmapped_at[p] = stamp;
            match backend.map(range, p, page) {
                Ok(()) => {
                    pages.written_here[p] = true;
                    pages.shared_until[p] = p * PAGE_BYTES;
                    ledger.add_mapped(PAGE_BYTES);
                }
                Err(page) => {
                    // The page stays unmapped; the rows from here on are no
                    // longer backed.
                    ok = false;
                    if let Some(source) = sources.get_mut(k).and_then(Option::take) {
                        // Its alias still maps the old page.
                        source.give_back(old[k].take().map(|old| old as PageKeep));
                    }
                    pool.release(page);
                    pages.mapped[p] = false;
                    self.mapped_bytes.fetch_sub(PAGE_BYTES, Ordering::Relaxed);
                    if let Some(account) = &self.account {
                        account.on_unmap(PAGE_BYTES);
                    }
                }
            }
        }
        // The new pages reach the device, and get their copies, in the
        // caller's settle_remaps, before it launches the write.
        RemapBarrier::note_remap();
        // Make the pages that did map accessible, one call per run. The
        // device may not reach a run whose access change failed: it goes
        // back (Gufo #1531 gives the whole run back after any failure).
        let mut refused = vec![false; mapped.pages];
        let mut p = first;
        while p < first + count {
            if !pages.mapped[p] {
                p += 1;
                continue;
            }
            let mut end = p + 1;
            while end < first + count && pages.mapped[end] {
                end += 1;
            }
            if !backend.set_access(range, p, end - p) {
                refused[p..end].fill(true);
                ok = false;
            }
            p = end;
        }
        if !ok {
            // Their aliases still map the old pages.
            for p in first..first + count {
                if refused[p]
                    && let Some(source) = sources.get_mut(p - first).and_then(Option::take)
                {
                    source.give_back(old[p - first].take().map(|old| old as PageKeep));
                }
            }
            // Still within this thread's hold.
            self.unmap_marked(mapped, pages, &refused);
            // The rows from the first page that went are no longer backed.
            let backed = self.backed_rows().min(self.mapped_prefix_rows(pages));
            pages.requested_rows = pages.requested_rows.min(backed);
            self.backed_rows.store(backed, Ordering::Release);
        }
        // Queued only now that the device may reach the new pages: another
        // thread's settle_remaps may run the work at once. Pages that stay
        // mapped after a failure get theirs too.
        for k in 0..count {
            let p = first + k;
            if !pages.mapped[p] {
                continue;
            }
            if let Some(source) = sources.get_mut(k).and_then(Option::take) {
                pool.queue_copy(range, p, source, old[k].take().map(|old| old as PageKeep));
            } else if !copy && recycled[k] {
                // Cleared like any recycled page: tile reads masked past a
                // frontier must never meet NaN patterns.
                pool.queue_clear(range, p);
            }
        }
        if ok { Ok(count) } else { Err(RegionError::MapFailed) }
    }

    /// Unmaps every mapped page marked in `release`, one call per run, and
    /// gives each page up (`UnmapMarked`): a private page back to the pool,
    /// a shared one to its other users. Queued copies and clears into these
    /// pages are dropped first. A run the backend refuses to unmap stays
    /// mapped.
    fn unmap_marked(&self, mapped: &Mapped<B>, pages: &mut Pages<B>, release: &[bool]) {
        let Some(range) = mapped.range.as_ref() else {
            return;
        };
        let backend = mapped.pool.backend();
        let mut p = 0;
        while p < mapped.pages {
            if !release[p] || !pages.mapped[p] {
                p += 1;
                continue;
            }
            let mut end = p + 1;
            while end < mapped.pages && release[end] && pages.mapped[end] {
                end += 1;
            }
            // Copies or clears still queued for these pages would land in
            // whatever the addresses map next.
            mapped.pool.drop_fixups(range, p, end);
            // One call for the run: each call waits for in-flight GPU work.
            let unmapped = backend.unmap(range, p, end - p);
            if unmapped.len() == end - p {
                // The device may go on reaching the old pages through these
                // addresses until it has been idle (RemapBarrier).
                let stamp = RemapBarrier::stamp();
                for (q, page) in (p..end).zip(unmapped) {
                    pages.unmapped_at[q] = stamp;
                    self.release_page(mapped, pages, q, page);
                }
            }
            p = end;
        }
    }

    /// Gives up page `p`, whose address was just unmapped (`ReleasePage`):
    /// a shared page stays with its other users and returns to the pool
    /// with the last of them; a private one returns now.
    fn release_page(&self, mapped: &Mapped<B>, pages: &mut Pages<B>, p: usize, page: B::Page) {
        if let Some(shared) = pages.shared[p].take() {
            shared.remove_region();
            // This region's handle goes; the shared page keeps its own.
            drop(page);
        } else {
            mapped.pool.release(page);
            StateLedger::process().remove_mapped(PAGE_BYTES);
        }
        pages.mapped[p] = false;
        self.mapped_bytes.fetch_sub(PAGE_BYTES, Ordering::Relaxed);
        if let Some(account) = &self.account {
            account.on_unmap(PAGE_BYTES);
        }
    }

    /// Rows of segment `segment` that pages ending at `pages_end_bytes` cover.
    fn covered_rows(&self, pages_end_bytes: usize, segment: usize) -> usize {
        let start = segment * self.stride;
        self.shape.rows.min(pages_end_bytes.saturating_sub(start) / self.shape.row_bytes)
    }

    fn map_pages(
        &self,
        mapped: &Mapped<B>,
        pages: &mut Pages<B>,
        rows: usize,
        ahead: bool,
    ) -> Result<(), RegionError> {
        let backend = mapped.pool.backend();
        let Some(range) = mapped.range.as_ref() else {
            return Err(RegionError::MapFailed);
        };
        let ledger = StateLedger::process();
        // Pages mapped since the last hipMemSetAccess, made accessible in one
        // call per run; a run the backend refuses stays owed.
        let (mut run_begin, mut run_end) = (0usize, 0usize);
        let flush = |begin: &mut usize, end: &mut usize, unaccessed: &mut Vec<usize>| {
            let ok = *end == *begin || backend.set_access(range, *begin, *end - *begin);
            if !ok {
                unaccessed.extend(*begin..*end);
            }
            *begin = 0;
            *end = 0;
            ok
        };
        // Pages an earlier call mapped but could not clear or make
        // accessible come first.
        let mut recycled = std::mem::take(&mut pages.uncleared);
        let mut unaccessed = std::mem::take(&mut pages.unaccessed);
        let mut backed = self.shape.rows;
        // Every return after a page was mapped keeps what is still owed:
        // the clears of recycled pages, the access of pages that did not get
        // it, and the barrier of remapped ones. None of their rows is
        // published before.
        macro_rules! fail {
            ($error:expr) => {{
                pages.uncleared = recycled;
                pages.unaccessed = unaccessed;
                return Err($error);
            }};
        }
        if !unaccessed.is_empty() {
            let mut owed = std::mem::take(&mut unaccessed);
            owed.sort_unstable();
            let mut i = 0;
            while i < owed.len() {
                let mut j = i + 1;
                while j < owed.len() && owed[j] == owed[j - 1] + 1 {
                    j += 1;
                }
                let (mut begin, mut end) = (owed[i], owed[j - 1] + 1);
                let _ = flush(&mut begin, &mut end, &mut unaccessed);
                i = j;
            }
            if !unaccessed.is_empty() {
                fail!(RegionError::AccessFailed);
            }
        }
        for segment in 0..self.shape.segments {
            let start = segment * self.stride;
            let first = (start + pages.requested_rows * self.shape.row_bytes) / PAGE_BYTES;
            let mut end = (start + rows * self.shape.row_bytes).div_ceil(PAGE_BYTES);
            for p in first..end {
                if pages.mapped[p] {
                    continue;
                }
                // An address that lost a page since the device was last idle
                // reaches its new page only after the barrier. The writer runs
                // it below; the pool's thread, beside running work, stops here
                // and leaves the rest to the writer.
                let dirty = !RemapBarrier::clean(pages.unmapped_at[p]);
                if dirty && ahead {
                    end = p;
                    break;
                }
                // A session under a capped budget maps only what it may
                // charge.
                if let Some(account) = &self.account
                    && !account.on_map(PAGE_BYTES)
                {
                    let _ = flush(&mut run_begin, &mut run_end, &mut unaccessed);
                    fail!(RegionError::Exhausted);
                }
                let Some((page, reused)) = mapped.pool.acquire() else {
                    if let Some(account) = &self.account {
                        account.on_unmap(PAGE_BYTES);
                    }
                    let _ = flush(&mut run_begin, &mut run_end, &mut unaccessed);
                    fail!(RegionError::Exhausted);
                };
                if let Err(page) = backend.map(range, p, page) {
                    mapped.pool.release(page);
                    if let Some(account) = &self.account {
                        account.on_unmap(PAGE_BYTES);
                    }
                    let _ = flush(&mut run_begin, &mut run_end, &mut unaccessed);
                    fail!(RegionError::MapFailed);
                }
                pages.mapped[p] = true;
                pages.written_here[p] = true;
                pages.shared_until[p] = p * PAGE_BYTES;
                if dirty {
                    RemapBarrier::note_remap();
                    pages.remap_owed = true;
                }
                if reused {
                    recycled.push(p);
                }
                ledger.add_mapped(PAGE_BYTES);
                self.mapped_bytes.fetch_add(PAGE_BYTES, Ordering::Relaxed);
                if run_end != p && !flush(&mut run_begin, &mut run_end, &mut unaccessed) {
                    fail!(RegionError::AccessFailed);
                }
                if run_end == run_begin {
                    run_begin = p;
                }
                run_end = p + 1;
            }
            backed = backed.min(self.covered_rows((end * PAGE_BYTES).max(start), segment));
        }
        if !flush(&mut run_begin, &mut run_end, &mut unaccessed) {
            fail!(RegionError::AccessFailed);
        }
        // Remapped pages, also those of an earlier call whose settle was
        // refused (this thread captured a graph), publish no row before the
        // barrier ran. The pool's thread never runs it: it goes on only once
        // nothing is left to settle. Only the barrier counts here: work
        // another call gave up fails its owner's settle_remaps.
        if pages.remap_owed {
            let settled = if ahead { mapped.pool.settled() } else { mapped.pool.settle_barrier() };
            if !settled {
                fail!(RegionError::SettleFailed);
            }
            pages.remap_owed = false;
        }
        // New pages are zero, as the zero-filled buffers they replace were. A
        // recycled page holds another region's rows, possibly of another
        // type: tile reads masked past a frontier must never meet NaN
        // patterns there.
        if !recycled.is_empty() {
            // Device work of this thread's own when it is the pool's.
            let _work = DeviceWorkScope::new();
            if !backend.clear(range, &recycled) {
                fail!(RegionError::ClearFailed);
            }
        }
        pages.requested_rows = backed;
        self.backed_rows.store(backed, Ordering::Release);
        Ok(())
    }
}

impl<B: StateBackend> Drop for Region<B> {
    fn drop(&mut self) {
        let Memory::Mapped(mapped) = &self.memory else {
            return;
        };
        mapped.pool.unregister_region(mapped.base);
        let mut pages = std::mem::replace(
            self.pages.get_mut().unwrap_or_else(PoisonError::into_inner),
            Pages::new(0, 0),
        );
        // Unmapping waits for all in-flight GPU work on the device; regions
        // end with their sessions, at shutdown or between requests, never
        // mid-pass.
        let all = vec![true; mapped.pages];
        self.unmap_marked(mapped, &mut pages, &all);
        // Runs the backend refused to unmap go with the range.
        let ledger = StateLedger::process();
        for p in 0..pages.mapped.len() {
            if !pages.mapped[p] {
                continue;
            }
            match pages.shared[p].take() {
                Some(shared) => shared.remove_region(),
                None => ledger.remove_mapped(PAGE_BYTES),
            }
            if let Some(account) = &self.account {
                account.on_unmap(PAGE_BYTES);
            }
        }
        ledger.remove_reserved(mapped.reserved_bytes);
        // The backend frees the addresses, raising the stamp of ranges given
        // back with the last unmap's (`address_space::given_back`).
        if let Memory::Mapped(mapped) = &mut self.memory {
            drop(mapped.range.take());
        }
    }
}
