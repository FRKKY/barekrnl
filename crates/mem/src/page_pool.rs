//! Physical pages of one device, made ahead of use (Gufo's
//! `src/core/hip/state_page_pool.{hpp,cpp}` at gufo-org/gufo#1429), with the
//! RAM cache's lending and the work that must follow the remap barrier when
//! regions replace shared pages: copies read through scratch aliases, and
//! clears. As of gufo-org/gufo#1531, a failed copy or clear fails the next
//! settle of the thread that queued it, and a scratch alias whose unmap the
//! driver refused stays out of use, with its page, until an unmap succeeds.
//! As of gufo-org/gufo#1562, threads share the pool without racing or
//! stalling: a write takes its scratch aliases for a run at once, waiting a
//! bounded time for other threads' (see [`PagePool::aliases_for_copy`]); a
//! region that unmaps pages cancels the work into them that a settle took,
//! waiting only for work that settle launched; a settle waits for another
//! thread's only where that one may run its work; and the barrier alone
//! serves maps, parks and captures ([`PagePool::settle_barrier`]). As of
//! gufo-org/gufo#1363, reclaim stops while the page cache it evicted is
//! read back, and warm-up pages past the high watermark need twice the free
//! floor; the refault window is checked at the pool's existing wakes, not
//! on a timer of its own.

use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::backend::{PageFixup, StateBackend};
use crate::ledger::{PAGE_BYTES, StateLedger, host_free_floor_bytes};
use crate::region::Region;
use crate::remap_barrier::RemapBarrier;

/// Whether `bytes` of pages can be made from free 2 MiB blocks without
/// reclaim ([`crate::can_create_pages_without_reclaim`] on a real host).
pub type MayCreate = Box<dyn Fn(u64) -> bool + Send + Sync>;

/// MemAvailable ([`crate::host_available_bytes`] on a real host).
pub type HostAvailable = Box<dyn Fn() -> u64 + Send + Sync>;

/// The host's cumulative refaulted file bytes
/// ([`crate::host_refaulted_file_bytes`] on a real host); `None` means no
/// counter, and so no brake on reclaim.
pub type Refaulted = Box<dyn Fn() -> Option<u64> + Send + Sync>;

/// Something that holds pool pages it can give up: the RAM cache, whose
/// payloads live in pool pages (`PageLender`). [`PageLender::lend`] frees up
/// to `pages` of them (evicting what they held) and appends handles of
/// them; they stay mapped where the lender keeps them, unused until
/// [`PageLender::take_back`]. The pool maps them into regions as they are,
/// so lending a page is a map, never an unmap: no device drain and no page
/// creation under memory pressure.
pub trait PageLender<P>: Send + Sync {
    fn lend(&self, pages: usize, out: &mut Vec<P>) -> usize;

    /// A lent page a region no longer maps. `Err` when the lender cannot
    /// take it (it is shutting down); the pool then keeps the page.
    fn take_back(&self, page: P) -> Result<(), P>;
}

/// What [`PagePool::stats`] reports (`PagePoolStats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PagePoolStats {
    pub free_pages: usize,
    pub pages_in_use: usize,
    /// Pages created on a caller's thread because the pool was empty.
    pub created_on_demand: usize,
    /// Pages created by the pool thread.
    pub created_ahead: usize,
    /// Background creations skipped because the host was below its floor.
    pub skipped_below_floor: usize,
    /// Pages created beyond the free 2 MiB blocks, by reclaim.
    pub created_by_reclaim: usize,
    /// Times reclaim stopped because the page cache it evicted was read back.
    pub reclaim_brakes: usize,
    /// Pages the RAM cache lent to regions, and pages back with it.
    pub lent: usize,
    pub returned: usize,
    /// Copies and clears queued, or taken by a [`PagePool::settle_remaps`]
    /// that has not finished them.
    pub fixups: usize,
    /// Scratch aliases mapped as copy sources, until a settle unmaps them,
    /// and the source pages held until then.
    pub aliases: usize,
    pub held_sources: usize,
    /// [`PagePool::aliases_for_copy`] calls waiting for other threads'
    /// aliases now (`alias_waits`).
    pub alias_waits: usize,
}

/// What keeps a page alive until the work that reads it is done (Gufo's
/// `std::shared_ptr<void> keep`): a region's replaced shared page.
pub type PageKeep = Arc<dyn Any + Send + Sync>;

/// A scratch address of the pool (`Alias`): handed out by
/// [`PagePool::aliases_for_copy`], read by a queued copy, or done (its copy ran
/// or was dropped, or it came back) and waiting for a settle to unmap it,
/// with the page it maps held until then. Stuck: the driver refused its
/// unmap. It is never handed out again while mapped; a settle that runs
/// work, [`PagePool::unmap_done_aliases`] or [`PagePool::release_free`]
/// tries the unmap again. The fast paths do not wait for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AliasState {
    Free,
    Held,
    Queued,
    Done,
    Stuck,
}

struct Alias<P> {
    state: AliasState,
    keep: Option<PageKeep>,
    /// The driver's id of the page it maps ([`StateBackend::page_key`]),
    /// and that page when it came back to the pool meanwhile
    /// ([`PagePool::release`]): released once the alias is unmapped, and
    /// counted as neither mapped nor pooled until then (`handle`,
    /// `release`).
    key: Option<usize>,
    release: Option<P>,
}

impl<P> Alias<P> {
    /// Done or stuck, holding no page of its own, and its mapped page not
    /// come back yet: [`PagePool::release`] looks for these (`Bare`).
    fn bare(&self) -> bool {
        matches!(self.state, AliasState::Done | AliasState::Stuck)
            && self.keep.is_none()
            && self.release.is_none()
    }
}

/// One page of work after the barrier (`Fixup`): a copy from a scratch
/// alias, or a clear.
struct Fixup<B: StateBackend> {
    destination: Arc<B::Range>,
    page: usize,
    /// The scratch slot of a copy's source; `None` for a clear.
    source: Option<usize>,
    keep: Option<PageKeep>,
    /// The thread that queued it: its next [`PagePool::settle_remaps`]
    /// fails when the work is given up after it failed, and waits for it
    /// while it runs.
    owner: Arc<QueuedWorkOwner>,
}

/// The copies and clears one thread queued on a pool (`QueuedWorkOwner`):
/// how many have not run, been given up or dropped yet, and whether one was
/// given up since that thread last learned of it.
#[derive(Default)]
struct QueuedWorkOwner {
    open: AtomicUsize,
    failed: AtomicBool,
}

/// Per pool, the copies and clears this thread queued (`QueuedWork`):
/// `owner` counts those left and is marked when another thread's
/// [`PagePool::settle_remaps`] gave some up, and `since_settle` is set while
/// some may be left, so the fast path of a thread with none left reads no
/// atomic. The work holds `owner`, so a thread that ends first leaves
/// nothing dangling. Pools are told apart by an id, not their address: one
/// dropped (tests) leaves only its entry.
struct QueuedWork {
    pool: u64,
    owner: Arc<QueuedWorkOwner>,
    since_settle: bool,
}

thread_local! {
    static QUEUED_WORK: RefCell<Vec<QueuedWork>> = const { RefCell::new(Vec::new()) };
}

/// Counts work this thread queues on pool `pool` now and returns its owner
/// (`QueuedWorkOn` and `CountQueued`).
fn count_queued(pool: u64) -> Arc<QueuedWorkOwner> {
    QUEUED_WORK.with(|work| {
        let mut work = work.borrow_mut();
        let index = match work.iter().position(|work| work.pool == pool) {
            Some(index) => index,
            None => {
                work.push(QueuedWork { pool, owner: Arc::default(), since_settle: false });
                work.len() - 1
            }
        };
        work[index].since_settle = true;
        work[index].owner.open.fetch_add(1, Ordering::AcqRel);
        work[index].owner.clone()
    })
}

/// Work of `owner` that ran, was given up or dropped: none of it is left to
/// wait for (`WorkDone`). Under the fixups' lock, after marking it failed.
fn work_done(owner: &QueuedWorkOwner) {
    owner.open.fetch_sub(1, Ordering::AcqRel);
}

/// Whether none of the work this thread queued on pool `pool` is left
/// (`QueuedWorkDone`).
fn queued_work_done(pool: u64) -> bool {
    QUEUED_WORK.with(|work| {
        work.borrow()
            .iter()
            .find(|work| work.pool == pool)
            .is_none_or(|work| !work.since_settle || work.owner.open.load(Ordering::Acquire) == 0)
    })
}

/// Whether work this thread queued on pool `pool` was given up; clears that
/// (`TakeQueuedWorkFailure`). With `all_done`, none of that work is left
/// (read after `unfinished` or the owner's count: work given up is marked
/// before either drops), and later work starts afresh.
fn take_queued_work_failure(pool: u64, all_done: bool) -> bool {
    QUEUED_WORK.with(|work| {
        let mut work = work.borrow_mut();
        let Some(work) = work.iter_mut().find(|work| work.pool == pool) else {
            return false;
        };
        if !work.since_settle {
            return false;
        }
        if all_done {
            work.since_settle = false;
        }
        work.owner.failed.swap(false, Ordering::AcqRel)
    })
}

/// The ids of [`PagePool`]s, for [`QueuedWork`].
static NEXT_POOL: AtomicU64 = AtomicU64::new(1);

/// The key of a destination range: its address, while a fixup holds it.
fn range_key<R>(range: &Arc<R>) -> usize {
    Arc::as_ptr(range).cast::<()>() as usize
}

/// Work a settle took and has neither finished nor queued again
/// (`taken_`), in the order of that settle's own list: its destination
/// (range key, page) and owner. [`PagePool::drop_fixups`] cancels it, and
/// that settle launches it no more; launched: that settle runs it now.
struct Taken {
    key: usize,
    page: usize,
    owner: Arc<QueuedWorkOwner>,
    cancelled: bool,
    launched: bool,
}

struct Fixups<B: StateBackend> {
    queued: Vec<Fixup<B>>,
    taken: Vec<Taken>,
    /// The scratch addresses, reserved at the first alias.
    scratch: Option<Arc<B::Range>>,
    aliases: Vec<Alias<B::Page>>,
    /// [`PagePool::aliases_for_copy`] calls waiting on `alias_change`.
    alias_waits: usize,
}

impl<B: StateBackend> Fixups<B> {
    /// The done and the stuck aliases (`DoneAliases`).
    fn done(&self) -> Vec<bool> {
        self.aliases
            .iter()
            .map(|alias| matches!(alias.state, AliasState::Done | AliasState::Stuck))
            .collect()
    }

    fn free_slots(&self) -> usize {
        self.aliases.iter().filter(|alias| alias.state == AliasState::Free).count()
    }

    /// The scratch addresses not stuck (`UsableSlots`).
    fn usable_slots(&self) -> usize {
        self.aliases.iter().filter(|alias| alias.state != AliasState::Stuck).count()
    }

    /// Lets go of a copy or clear that will not run (`Forget`): the alias of
    /// a copy still maps its source page and holds that page until it is
    /// unmapped; another page it held goes into `released`.
    fn forget(&mut self, fixup: &mut Fixup<B>, released: &mut Vec<PageKeep>) {
        if let Some(slot) = fixup.source
            && let Some(alias) = self.aliases.get_mut(slot)
            && alias.state == AliasState::Queued
        {
            alias.state = AliasState::Done;
            alias.keep = fixup.keep.take();
        } else if let Some(keep) = fixup.keep.take() {
            released.push(keep);
        }
    }

    /// Frees the slots marked in `unmapped`, moving what they held into
    /// `freed`, and marks the others of `tried` stuck, keeping what they
    /// hold (`FreeAliases`).
    fn free(&mut self, tried: &[bool], unmapped: &[bool], freed: &mut Freed<'_, B>) {
        for ((alias, &tried), &unmapped) in self.aliases.iter_mut().zip(tried).zip(unmapped) {
            if !tried {
                continue;
            }
            if !unmapped {
                // Still mapped: alias_for_copy would map over it. It keeps
                // what it holds.
                alias.state = AliasState::Stuck;
                continue;
            }
            if let Some(keep) = alias.keep.take() {
                freed.sources.push(keep);
            }
            if let Some(page) = alias.release.take() {
                freed.pages.push(page);
            }
            alias.key = None;
            alias.state = AliasState::Free;
        }
    }
}

/// What [`Fixups::free`] lets go, released when this drops, after the
/// caller's locks (`Freed`): what the aliases held, the pages that came
/// back to the pool while an alias mapped them, and work that will not run
/// (it holds its destination range). Declare it before the guards.
struct Freed<'a, B: StateBackend> {
    pool: &'a PagePool<B>,
    sources: Vec<PageKeep>,
    pages: Vec<B::Page>,
    work: Vec<Fixup<B>>,
}

impl<'a, B: StateBackend> Freed<'a, B> {
    fn new(pool: &'a PagePool<B>) -> Self {
        Self { pool, sources: Vec::new(), pages: Vec::new(), work: Vec::new() }
    }
}

impl<B: StateBackend> Drop for Freed<'_, B> {
    fn drop(&mut self) {
        self.work.clear();
        // A source's last reference may send its page back to the pool or
        // to a lender.
        self.sources.clear();
        for page in self.pages.drain(..) {
            self.pool.release(page);
        }
    }
}

type Lender<B> = Weak<dyn PageLender<<B as StateBackend>::Page>>;

/// Lenders, and the lender each lent page belongs to, by page key. Never
/// locked together with the pool's state or during a call into a lender.
struct Lenders<B: StateBackend> {
    list: Vec<Lender<B>>,
    homes: HashMap<usize, Lender<B>>,
}

struct Job<B: StateBackend> {
    region: Weak<Region<B>>,
    rows: usize,
}

struct PoolState<B: StateBackend> {
    free: Vec<B::Page>,
    /// Pages that held another region's rows: cleared before a region uses
    /// them.
    recycled: Vec<B::Page>,
    /// Map-ahead requests by region id; requests for one region coalesce.
    jobs: BTreeMap<u64, Job<B>>,
    busy: bool,
    stop: bool,
    refilling: bool,
    /// Pages still owed to the warm-up at load, in bytes.
    warm_bytes: usize,
    in_use: usize,
    created_on_demand: usize,
    created_ahead: usize,
    skipped_below_floor: usize,
    created_by_reclaim: usize,
    reclaim_brakes: usize,
    /// The open refault window: bytes reclaimed in it (zero: none open),
    /// the refault counter at its start, when it opened and when it was
    /// last checked.
    window_reclaimed: u64,
    window_refault_base: u64,
    window_start: Instant,
    window_checked: Instant,
    reclaim_paused_until: Option<Instant>,
    /// Pages a refault brake outside the pool thread took from the free
    /// pages; the pool thread gives them back (a release may wait for the
    /// device). Not pooled any more.
    surplus: Vec<B::Page>,
    lent: usize,
    returned: usize,
}

impl<B: StateBackend> PoolState<B> {
    fn pooled(&self) -> usize {
        self.free.len() + self.recycled.len()
    }

    /// Refill from the low to the high watermark, plus any warm-up still
    /// owed, but never beyond the pages regions may still map: demand
    /// mapping must not commit more than allocating every region whole did.
    fn target_free_pages(&mut self) -> usize {
        let free = self.pooled();
        if free < PagePool::<B>::LOW_PAGES {
            self.refilling = true;
        } else if free >= PagePool::<B>::HIGH_PAGES {
            self.refilling = false;
        }
        let unmapped = StateLedger::process().unmapped_bytes() / PAGE_BYTES;
        let watermark =
            if self.refilling { PagePool::<B>::HIGH_PAGES } else { PagePool::<B>::LOW_PAGES };
        unmapped.min(watermark.max(free + self.warm_bytes / PAGE_BYTES))
    }
}

/// Physical 2 MiB pages of one device, created ahead of use and never freed
/// while serving (`PagePool`). hipMemCreate costs 50-80 us idle and
/// 150-310 ms under memory pressure; mapping a pooled page costs about 8 us.
/// Releasing a mapping waits for all in-flight GPU work, so pages go back to
/// the pool, not to the driver.
///
/// One thread per pool creates pages while free host pages stay above the
/// background floor, and maps rows ahead of each region's frontier, so the
/// scheduler normally finds its rows mapped and makes no device call. Below
/// the floor it takes pages the RAM cache lends ([`PageLender`]) before it
/// creates any: a new page then comes from reclaim and compaction. Reclaim
/// stops for a while once the cache it evicted is read back (workingset
/// refaults): that cache held files in use, and the pool then gives back its
/// pages beyond the high watermark. Cache no one reads again stays evicted.
/// The pool never holds more free pages than regions have promised but not
/// mapped: with demand mapping, the host never commits more than it did
/// with all state allocated up front.
///
/// The thread holds the pool: [`PagePool::stop`] ends it, after which the
/// pool drops with its last holder.
pub struct PagePool<B: StateBackend> {
    backend: Arc<B>,
    may_create: MayCreate,
    host_available: HostAvailable,
    floor_bytes: u64,
    refaulted: Option<Refaulted>,
    state: Mutex<PoolState<B>>,
    wake: Condvar,
    idle: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
    lenders: Mutex<Lenders<B>>,
    /// One [`PagePool::settle_remaps`] at a time; never held with `state`.
    settle: SettleLock,
    /// Held while a settle marks the work it took launched and runs it: a
    /// region that cancels launched work waits for it before it unmaps the
    /// pages ([`PagePool::drop_fixups`]). Taken before `fixups`.
    launch: Mutex<()>,
    fixups: Mutex<Fixups<B>>,
    /// Wakes [`PagePool::aliases_for_copy`] when an alias comes back, is
    /// queued or freed; with `fixups`.
    alias_change: Condvar,
    /// The done aliases, stored with `unfinished` (`done_aliases_`).
    done_aliases: AtomicUsize,
    /// Queued and taken fixups and done aliases (`unfinished_`): zero only
    /// when a settle has no copy or clear to finish and no alias to unmap
    /// but stuck ones. The fast paths of [`PagePool::settle_remaps`] and
    /// [`PagePool::drop_fixups`] read it.
    unfinished: AtomicUsize,
    /// The bare aliases ([`Alias::bare`]), stored with `unfinished`:
    /// [`PagePool::release`] looks for one that maps its page only while
    /// there are any (`bare_aliases_`).
    bare_aliases: AtomicUsize,
    /// This pool's id in each thread's [`QueuedWork`].
    id: u64,
    /// Demand-mapped regions of this pool by base address, with their
    /// bytes (`Region::Find`'s registry: every demand-mapped region of the
    /// device comes from its pool).
    regions: Mutex<BTreeMap<usize, Registered<B>>>,
}

/// The settle lock (`settle_mutex_`, a timed mutex): a flag under a mutex,
/// so that a write may wait for another thread's settle a bounded time
/// ([`SettleLock::lock_within`]) without polling.
#[derive(Default)]
struct SettleLock {
    state: Mutex<SettleState>,
    free: Condvar,
}

#[derive(Default)]
struct SettleState {
    busy: bool,
    waiting: usize,
}

/// A held [`SettleLock`].
struct SettleGuard<'a>(&'a SettleLock);

impl SettleLock {
    fn state(&self) -> MutexGuard<'_, SettleState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock(&self) -> SettleGuard<'_> {
        let mut state = self.state();
        state.waiting += 1;
        while state.busy {
            state = self.free.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.waiting -= 1;
        state.busy = true;
        SettleGuard(self)
    }

    fn try_lock(&self) -> Option<SettleGuard<'_>> {
        let mut state = self.state();
        if state.busy {
            return None;
        }
        state.busy = true;
        Some(SettleGuard(self))
    }

    /// The lock, or `None` once `patience` ran out first.
    fn lock_within(&self, patience: Duration) -> Option<SettleGuard<'_>> {
        let deadline = Instant::now() + patience;
        let mut state = self.state();
        state.waiting += 1;
        while state.busy {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                state.waiting -= 1;
                return None;
            }
            state = self.free.wait_timeout(state, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        state.waiting -= 1;
        state.busy = true;
        Some(SettleGuard(self))
    }
}

impl Drop for SettleGuard<'_> {
    fn drop(&mut self) {
        let waiting = {
            let mut state = self.0.state();
            state.busy = false;
            state.waiting
        };
        if waiting != 0 {
            self.0.free.notify_one();
        }
    }
}

/// A scratch address that maps a page a second time, as the source of a
/// copy (`CopySource`, from [`PagePool::aliases_for_copy`]).
/// [`PagePool::queue_copy`] takes it; one that drops unqueued is given back.
/// A settle unmaps it once its copy ran, was dropped or it came back.
#[must_use = "an alias dropped unqueued is given back"]
pub struct CopySource<'a, B: StateBackend> {
    pool: &'a PagePool<B>,
    slot: Option<usize>,
}

impl<B: StateBackend> CopySource<'_, B> {
    /// The scratch slot: the page of the pool's scratch range that maps the
    /// source.
    pub fn slot(&self) -> usize {
        self.slot.unwrap_or(usize::MAX)
    }

    /// The device address of the alias (`data`): the page of the pool's
    /// scratch range at its slot.
    pub fn address(&self) -> usize {
        let fixups = self.pool.fixups();
        match (&fixups.scratch, self.slot) {
            (Some(scratch), Some(slot)) => self.pool.backend.address(scratch) + slot * PAGE_BYTES,
            _ => 0,
        }
    }

    /// Gives the alias back now, for no copy to read (`Return`); `keep`
    /// holds the page it maps until a settle or
    /// [`PagePool::unmap_done_aliases`] unmaps it.
    pub fn give_back(mut self, keep: Option<PageKeep>) {
        if let Some(slot) = self.slot.take() {
            self.pool.return_alias(slot, keep);
        }
    }
}

impl<B: StateBackend> std::fmt::Debug for CopySource<'_, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CopySource").field("slot", &self.slot).finish()
    }
}

impl<B: StateBackend> Drop for CopySource<'_, B> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            self.pool.return_alias(slot, None);
        }
    }
}

/// A region in the pool's registry: its bytes and a handle that does not
/// keep it.
type Registered<B> = (usize, Weak<Region<B>>);

impl<B: StateBackend> PagePool<B> {
    /// Free pages kept for map-ahead and first writes.
    pub const LOW_PAGES: usize = 256;
    pub const HIGH_PAGES: usize = 512;
    /// The working set created at load: 8 GiB, about 200 ms. Pages beyond
    /// the high watermark are made only while the host keeps twice its free
    /// floor: a 100+ GiB model on a 128 GiB host leaves too little.
    pub const WARM_CAP_BYTES: usize = 8 << 30;
    /// Pages taken from lenders per pass: 128 MiB, a bounded eviction.
    pub const BORROW_BATCH_PAGES: usize = 64;
    /// Scratch addresses for copy sources (`kScratchPages`).
    pub const SCRATCH_PAGES: usize = 64;
    /// How long a write waits, in all, for other threads' scratch addresses
    /// and the settles after its first that free them (`kAliasWait`): they
    /// queue them once their unmap returned, which waits for the device's
    /// work in flight.
    pub const ALIAS_WAIT: Duration = Duration::from_millis(250);
    /// Refaults are checked at most this often while pages made by reclaim
    /// may still be given back, for at most [`Self::REFAULT_WINDOW`] after
    /// the first of them (`kRefaultCheck`, `kRefaultWindow`). Gufo checks
    /// on a timer of this period; here the pool checks at the wakes it
    /// already has (see [`PagePool::check_refaults`]).
    pub const REFAULT_CHECK: Duration = Duration::from_millis(250);
    pub const REFAULT_WINDOW: Duration = Duration::from_secs(600);
    /// Reclaim stops once the refaulted bytes reach a quarter of the bytes
    /// reclaimed (at least [`Self::REFAULT_MIN_BYTES`], at most
    /// [`Self::REFAULT_CAP_BYTES`]), for [`Self::RECLAIM_PAUSE`].
    pub const REFAULT_MIN_BYTES: u64 = 32 << 20;
    pub const REFAULT_CAP_BYTES: u64 = 512 << 20;
    pub const RECLAIM_PAUSE: Duration = Duration::from_secs(60);

    /// A pool over `backend` and its thread. `may_create(bytes)`: pages can
    /// be made from free 2 MiB blocks without reclaim; `host_available`
    /// reads MemAvailable; below `floor_bytes` of it no page comes from
    /// reclaim. `refaulted` reads the host's cumulative refaulted file
    /// bytes; `None`, or one returning nothing, means no brake on reclaim.
    pub fn new(
        backend: Arc<B>,
        may_create: MayCreate,
        host_available: HostAvailable,
        floor_bytes: u64,
        refaulted: Option<Refaulted>,
    ) -> std::io::Result<Arc<Self>> {
        let now = Instant::now();
        let pool = Arc::new(Self {
            backend,
            may_create,
            host_available,
            floor_bytes,
            refaulted,
            state: Mutex::new(PoolState {
                free: Vec::new(),
                recycled: Vec::new(),
                jobs: BTreeMap::new(),
                busy: false,
                stop: false,
                refilling: false,
                warm_bytes: 0,
                in_use: 0,
                created_on_demand: 0,
                created_ahead: 0,
                skipped_below_floor: 0,
                created_by_reclaim: 0,
                reclaim_brakes: 0,
                window_reclaimed: 0,
                window_refault_base: 0,
                window_start: now,
                window_checked: now,
                reclaim_paused_until: None,
                surplus: Vec::new(),
                lent: 0,
                returned: 0,
            }),
            wake: Condvar::new(),
            idle: Condvar::new(),
            thread: Mutex::new(None),
            lenders: Mutex::new(Lenders { list: Vec::new(), homes: HashMap::new() }),
            settle: SettleLock::default(),
            launch: Mutex::new(()),
            fixups: Mutex::new(Fixups {
                queued: Vec::new(),
                taken: Vec::new(),
                scratch: None,
                aliases: (0..Self::SCRATCH_PAGES)
                    .map(|_| Alias {
                        state: AliasState::Free,
                        keep: None,
                        key: None,
                        release: None,
                    })
                    .collect(),
                alias_waits: 0,
            }),
            alias_change: Condvar::new(),
            done_aliases: AtomicUsize::new(0),
            unfinished: AtomicUsize::new(0),
            bare_aliases: AtomicUsize::new(0),
            id: NEXT_POOL.fetch_add(1, Ordering::Relaxed),
            regions: Mutex::new(BTreeMap::new()),
        });
        let runner = pool.clone();
        let thread = std::thread::Builder::new()
            .name("gufo-state-pages".into())
            .spawn(move || runner.run())?;
        *pool.thread.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread);
        Ok(pool)
    }

    pub fn backend(&self) -> &Arc<B> {
        &self.backend
    }

    fn lock(&self) -> MutexGuard<'_, PoolState<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A page from the pool, else a new one created here; `None` when the
    /// driver has no memory left. The flag is set when the page held another
    /// region's rows: new pages are zero, recycled ones are not.
    pub fn acquire(&self) -> Option<(B::Page, bool)> {
        {
            let mut state = self.lock();
            let recycled = !state.recycled.is_empty();
            let page = if recycled { state.recycled.pop() } else { state.free.pop() };
            if let Some(page) = page {
                StateLedger::process().remove_pooled(PAGE_BYTES);
                state.in_use += 1;
                if state.pooled() < Self::LOW_PAGES {
                    self.wake.notify_one();
                }
                return Some((page, recycled));
            }
            state.created_on_demand += 1;
        }
        self.wake.notify_one();
        let page = self.backend.create_page()?;
        self.lock().in_use += 1;
        Some((page, false))
    }

    /// Returns a page no region maps any more; a page a lender lent goes
    /// back to it. One a scratch alias still maps
    /// ([`PagePool::alias_for_copy`]) comes back once that alias is
    /// unmapped.
    pub fn release(&self, page: B::Page) {
        // A done or stuck alias that holds no page of its own and still maps
        // this one (its unmap refused, or not run yet) keeps it: it comes
        // back once the alias is unmapped (Fixups::free). Such an alias was
        // given back before its page's last holder let go.
        let page = match self.keep_for_bare_alias(page) {
            Ok(()) => return,
            Err(page) => page,
        };
        let page = match self.return_home(page) {
            Ok(()) => {
                let mut state = self.lock();
                state.in_use = state.in_use.saturating_sub(1);
                return;
            }
            Err(page) => page,
        };
        {
            let mut state = self.lock();
            state.recycled.push(page);
            StateLedger::process().add_pooled(PAGE_BYTES);
            state.in_use = state.in_use.saturating_sub(1);
        }
        self.wake.notify_one();
    }

    /// Gives `page` to the bare alias that maps it, if any (the first part
    /// of `Release`).
    fn keep_for_bare_alias(&self, page: B::Page) -> Result<(), B::Page> {
        if self.bare_aliases.load(Ordering::Acquire) == 0 {
            return Err(page);
        }
        let Some(key) = self.backend.page_key(&page) else {
            return Err(page);
        };
        let mut fixups = self.fixups();
        let Some(alias) =
            fixups.aliases.iter_mut().find(|alias| alias.bare() && alias.key == Some(key))
        else {
            return Err(page);
        };
        alias.release = Some(page);
        // Neither mapped nor pooled meanwhile: no region can take it, so it
        // does not lower the outstanding bytes.
        self.count_fixups(&fixups);
        Ok(())
    }

    /// Maps `rows` of `region` on the pool thread. Requests for the same
    /// region coalesce; the larger target wins.
    pub fn map_ahead(&self, region: &Arc<Region<B>>, rows: usize) {
        {
            let mut state = self.lock();
            let job = state
                .jobs
                .entry(region.id())
                .or_insert_with(|| Job { region: Arc::downgrade(region), rows });
            job.rows = job.rows.max(rows);
        }
        self.wake.notify_one();
    }

    /// Creates up to `bytes` more pages ahead of use, while the host stays
    /// above the floor. Called when regions are reserved, so the expected
    /// working set is created at load, before memory fragments.
    pub fn warm(&self, bytes: usize) {
        {
            let mut state = self.lock();
            state.warm_bytes = Self::WARM_CAP_BYTES.min(state.warm_bytes.saturating_add(bytes));
        }
        self.wake.notify_one();
    }

    /// Blocks until queued map-ahead work has finished. For tests.
    pub fn drain(&self) {
        let state = self.lock();
        let _state = self
            .idle
            .wait_while(state, |state| !state.jobs.is_empty() || state.busy)
            .unwrap_or_else(PoisonError::into_inner);
    }

    /// Stops the pool thread; pages stay where they are. At process exit,
    /// and before a pool may drop.
    pub fn stop(&self) {
        self.lock().stop = true;
        self.wake.notify_all();
        let thread = self.thread.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(thread) = thread
            && thread.thread().id() != std::thread::current().id()
        {
            let _ = thread.join();
        }
    }

    pub fn stats(&self) -> PagePoolStats {
        let (fixups, aliases, held_sources, alias_waits) = {
            let fixups = self.fixups();
            (
                fixups.queued.len() + fixups.taken.len(),
                fixups.aliases.iter().filter(|alias| alias.state != AliasState::Free).count(),
                fixups
                    .aliases
                    .iter()
                    .filter(|alias| alias.keep.is_some() || alias.release.is_some())
                    .count(),
                fixups.alias_waits,
            )
        };
        let state = self.lock();
        PagePoolStats {
            free_pages: state.pooled(),
            pages_in_use: state.in_use,
            created_on_demand: state.created_on_demand,
            created_ahead: state.created_ahead,
            skipped_below_floor: state.skipped_below_floor,
            created_by_reclaim: state.created_by_reclaim,
            reclaim_brakes: state.reclaim_brakes,
            lent: state.lent,
            returned: state.returned,
            fixups,
            aliases,
            held_sources,
            alias_waits,
        }
    }

    /// A new page for a lender, never one of the free pages (the regions'
    /// working set; a restore right after load that found them gone made
    /// its pages on the scheduler thread). Made from free 2 MiB blocks above
    /// the free floor, or, with `may_reclaim` (while loading, when a
    /// compaction stall costs nothing), by reclaim while MemAvailable stays
    /// above the background floor and reclaim is not paused by refaults
    /// (`AcquireForLender`).
    pub fn acquire_for_lender(&self, may_reclaim: bool) -> Option<B::Page> {
        if (self.may_create)(PAGE_BYTES as u64) {
            return self.backend.create_page();
        }
        if !may_reclaim {
            return None;
        }
        {
            let mut state = self.lock();
            // Each reclaim evaluates the open refault window first (Gufo
            // leaves this to its pool thread's timer): a page is never made
            // by reclaim once its refaults are due to stop it.
            let now = Instant::now();
            let surplus = self.check_refaults(&mut state, now);
            if !surplus.is_empty() {
                state.surplus.extend(surplus);
                self.wake.notify_one();
            }
            if !self.may_reclaim(&state, now) {
                return None;
            }
        }
        let page = self.backend.create_page()?;
        self.note_reclaimed(&mut self.lock(), Instant::now());
        Some(page)
    }

    /// Whether a page may be made by reclaim now: MemAvailable above the
    /// floor and no refault pause (`MayReclaim`). With the pool lock.
    fn may_reclaim(&self, state: &PoolState<B>, now: Instant) -> bool {
        state.reclaim_paused_until.is_none_or(|until| now >= until)
            && (self.host_available)() >= self.floor_bytes.saturating_add(PAGE_BYTES as u64)
    }

    /// Counts a page made by reclaim, opening a refault window
    /// (`NoteReclaimed`). With the pool lock.
    fn note_reclaimed(&self, state: &mut PoolState<B>, now: Instant) {
        state.created_by_reclaim += 1;
        let Some(refaulted) = &self.refaulted else {
            return;
        };
        if state.window_reclaimed == 0 {
            let Some(base) = refaulted() else {
                return;
            };
            state.window_refault_base = base;
            state.window_start = now;
            state.window_checked = now;
        }
        state.window_reclaimed += PAGE_BYTES as u64;
    }

    /// Closes or brakes the open refault window, at most once per
    /// [`Self::REFAULT_CHECK`], and returns the pages beyond the high
    /// watermark to give back after a brake (`CheckRefaults`). With the
    /// pool lock. Gufo checks on a 250 ms timer for the window's ten
    /// minutes; here every wake the pool already has checks it (its thread's
    /// loop: each job, each page it makes, its one-second idle wait and its
    /// waits below the floor) and each reclaim for a lender, so a brake
    /// comes within a second instead of 250 ms, and no timer wakes the CPU
    /// for it.
    fn check_refaults(&self, state: &mut PoolState<B>, now: Instant) -> Vec<B::Page> {
        let mut surplus = Vec::new();
        let Some(refaulted) = &self.refaulted else {
            return surplus;
        };
        if state.window_reclaimed == 0
            || now.saturating_duration_since(state.window_checked) < Self::REFAULT_CHECK
        {
            return surplus;
        }
        state.window_checked = now;
        let total = refaulted();
        let read_back = total.map_or(0, |total| total.saturating_sub(state.window_refault_base));
        if read_back
            < (state.window_reclaimed / 4).clamp(Self::REFAULT_MIN_BYTES, Self::REFAULT_CAP_BYTES)
        {
            // Cache not read back within the window was cold: its pages
            // stay.
            if total.is_none()
                || now.saturating_duration_since(state.window_start) >= Self::REFAULT_WINDOW
            {
                state.window_reclaimed = 0;
            }
            return surplus;
        }
        // The evicted cache held files in use: stop evicting more, and give
        // back the pages made from it beyond the high watermark so they can
        // return.
        state.reclaim_brakes += 1;
        state.reclaim_paused_until = Some(now + Self::RECLAIM_PAUSE);
        state.warm_bytes = 0;
        let mut pages = state.window_reclaimed / PAGE_BYTES as u64;
        while pages > 0 && state.pooled() > Self::HIGH_PAGES {
            let page =
                if state.recycled.is_empty() { state.free.pop() } else { state.recycled.pop() };
            if let Some(page) = page {
                StateLedger::process().remove_pooled(PAGE_BYTES);
                surplus.push(page);
            }
            pages -= 1;
        }
        state.window_reclaimed = 0;
        surplus
    }

    /// Takes back a page that is mapped nowhere (any more) and was not
    /// acquired through [`PagePool::acquire`]; it is cleared before a region
    /// uses it (`Recycle`).
    pub fn recycle(&self, page: B::Page) {
        {
            let mut state = self.lock();
            state.recycled.push(page);
            StateLedger::process().add_pooled(PAGE_BYTES);
        }
        self.wake.notify_one();
    }

    fn lenders(&self) -> MutexGuard<'_, Lenders<B>> {
        self.lenders.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Registers a lender; its pages may be lent to regions. A call already
    /// in progress keeps the lender alive; pages it lent stay with the pool.
    pub fn add_lender(&self, lender: &Arc<dyn PageLender<B::Page>>) {
        self.lenders().list.push(Arc::downgrade(lender));
    }

    /// Forgets the lender at `lender` (its address) and the pages it lent:
    /// they stay with the regions, then with the pool.
    pub fn remove_lender(&self, lender: *const ()) {
        let mut lenders = self.lenders();
        let gone =
            |weak: &Lender<B>| weak.strong_count() == 0 || weak.as_ptr().cast::<()>() == lender;
        lenders.list.retain(|weak| !gone(weak));
        lenders.homes.retain(|_, weak| !gone(weak));
    }

    /// Records that the page with `key` belongs to `lender`: when a region
    /// releases it, it returns there instead of to the free pages.
    pub fn set_home(&self, key: usize, lender: &Arc<dyn PageLender<B::Page>>) {
        self.lenders().homes.insert(key, Arc::downgrade(lender));
    }

    /// Forgets the lender of a page about to leave its lender for good, so
    /// a later page with the same key never goes there.
    pub fn clear_home(&self, key: usize) {
        self.lenders().homes.remove(&key);
    }

    /// Sends a page with a home back to it. Called without the pool lock.
    fn return_home(&self, page: B::Page) -> Result<(), B::Page> {
        let home = {
            let mut lenders = self.lenders();
            if lenders.homes.is_empty() {
                return Err(page);
            }
            let Some(key) = self.backend.page_key(&page) else {
                return Err(page);
            };
            let Some(weak) = lenders.homes.get(&key) else {
                return Err(page);
            };
            match weak.upgrade() {
                Some(home) => home,
                None => {
                    lenders.homes.remove(&key);
                    return Err(page);
                }
            }
        };
        home.take_back(page)?;
        self.lock().returned += 1;
        Ok(())
    }

    /// Takes up to `pages` pages from lenders into the free pages now
    /// (`Borrow`). The pool thread does this while the host is below its
    /// floor; callers must not hold a lender's locks.
    pub fn borrow(&self, pages: usize) -> usize {
        let lenders: Vec<_> = self.lenders().list.iter().filter_map(Weak::upgrade).collect();
        let mut handles = Vec::new();
        for lender in &lenders {
            if handles.len() >= pages {
                break;
            }
            lender.lend(pages - handles.len(), &mut handles);
        }
        drop(lenders);
        let count = handles.len();
        if count == 0 {
            return 0;
        }
        // A lent page holds the cache's bytes: it joins the recycled pages,
        // which a region clears before use.
        {
            let mut state = self.lock();
            state.recycled.extend(handles);
            state.lent += count;
        }
        StateLedger::process().add_pooled(count * PAGE_BYTES);
        self.wake.notify_one();
        count
    }

    /// Borrows when fewer than `pages` are free and the host is near its
    /// floor. Pool thread only, without the pool lock.
    fn borrow_below_floor(&self, pages: usize) {
        if self.lock().pooled() >= pages {
            return;
        }
        if !(self.may_create)((pages * PAGE_BYTES) as u64) {
            self.borrow(pages.max(Self::BORROW_BATCH_PAGES));
        }
    }

    /// Gives up to `bytes` of free pages back to the driver, and so to the
    /// host, and returns the bytes released; the pool makes pages again as
    /// regions need them. Pages that stuck scratch aliases keep come back
    /// first where their unmap now succeeds. Releasing may wait for the
    /// device: call it only while no GPU work is in flight.
    pub fn release_free(&self, bytes: usize) -> usize {
        // Pages that done or stuck aliases keep come back once those are
        // unmapped: try that first. No device work is in flight, so the
        // unmap does not wait.
        if self.fixups().done().contains(&true) {
            // As the park's sweep: other threads' device work is held back.
            RemapBarrier::hold();
            self.unmap_done_aliases();
            RemapBarrier::release();
        }
        let mut released = 0;
        while released < bytes {
            let page = {
                let mut state = self.lock();
                let page =
                    if state.recycled.is_empty() { state.free.pop() } else { state.recycled.pop() };
                let Some(page) = page else {
                    break;
                };
                StateLedger::process().remove_pooled(PAGE_BYTES);
                page
            };
            // A page the cache lent goes back to it; the cache gives up its
            // own.
            if let Err(page) = self.return_home(page) {
                drop(page);
                released += PAGE_BYTES;
            }
        }
        released
    }

    fn fixups(&self) -> MutexGuard<'_, Fixups<B>> {
        self.fixups.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn settle_lock(&self) -> SettleGuard<'_> {
        self.settle.lock()
    }

    /// Stores `unfinished` and `bare_aliases` (`CountFixups`), under the
    /// fixups' lock.
    /// Wakes the [`PagePool::aliases_for_copy`] calls waiting for an alias
    /// to change.
    fn count_fixups(&self, fixups: &Fixups<B>) {
        let done = fixups.aliases.iter().filter(|alias| alias.state == AliasState::Done).count();
        self.done_aliases.store(done, Ordering::Release);
        self.unfinished.store(fixups.queued.len() + fixups.taken.len() + done, Ordering::Release);
        let bare = fixups.aliases.iter().filter(|alias| alias.bare()).count();
        self.bare_aliases.store(bare, Ordering::Release);
        if fixups.alias_waits != 0 {
            self.alias_change.notify_all();
        }
    }

    // Remaps and what must follow them. Memory mapped at an address that
    // just lost a mapping is not reachable there until the barrier ran
    // (RemapBarrier): a page that replaces another is filled or cleared only
    // after it. Regions queue that work here; settle_remaps runs the barrier
    // once for everything queued, then the work.

    /// Maps `pages` (handles of shared pages, at most
    /// [`PagePool::copy_run_limit`]) a second time, at scratch addresses, as
    /// the sources of copies queued with [`PagePool::queue_copy`], in order
    /// (`AliasesForCopy`): as many as scratch addresses can be had, all taken
    /// at once; none when the driver refuses a map or the barrier fails.
    /// With too few free it runs the queued copies, which frees theirs, and
    /// asks for no more than the stuck addresses leave, also those that
    /// settle made stuck. It then waits for other threads to give theirs
    /// back or queue them, after it ended this thread's
    /// [`RemapBarrier::hold`]s, and settles again for those queued, out of
    /// `patience` ([`PagePool::ALIAS_WAIT`] when `None`; a write passes one
    /// for all its runs), and takes those free once that ran out. Its first
    /// settle, which may wait for another thread's, is not part of that. A
    /// later one is: it waits for another thread's only while `patience`
    /// lasts and some aliases are free to take instead, otherwise to the
    /// end.
    pub fn aliases_for_copy(
        &self,
        pages: Vec<B::Page>,
        patience: Option<&mut Duration>,
    ) -> Vec<CopySource<'_, B>> {
        let mut sources = Vec::new();
        if pages.is_empty() || pages.len() > Self::SCRATCH_PAGES {
            return sources;
        }
        // Free slots taken all at once: a thread that kept some while it
        // waited for more could wait for one that does the same.
        let mut slots = Vec::with_capacity(pages.len());
        let mut want = pages.len();
        // For other threads' aliases, and the settles after the first.
        let mut own = Self::ALIAS_WAIT;
        let left = patience.unwrap_or(&mut own);
        let mut settled = false;
        let scratch = loop {
            let bounded;
            {
                let mut fixups = self.fixups();
                if fixups.scratch.is_none() {
                    // Whatever these addresses had before, an alias reaches
                    // its page only after a barrier anyway (below).
                    let Some(range) = self.backend.reserve(Self::SCRATCH_PAGES) else {
                        return sources;
                    };
                    fixups.scratch = Some(Arc::new(range));
                }
                // After a settle that freed too few: stuck ones never come
                // back for good, so the run goes on shorter; other threads
                // hold the rest. Wait for one to come back or be queued,
                // which a settle frees, and once the wait ran out go on with
                // those free.
                if settled && fixups.free_slots() < want {
                    want = want.min(fixups.usable_slots());
                    if fixups.free_slots() < want && !left.is_zero() {
                        // Nothing to hold back for while this thread waits:
                        // its next unmap holds again.
                        drop(fixups);
                        RemapBarrier::release_all();
                        fixups = self.fixups();
                        let start = Instant::now();
                        fixups.alias_waits += 1;
                        // Also when another thread's settle made one stuck
                        // meanwhile, which leaves too few for good.
                        fixups = self
                            .alias_change
                            .wait_timeout_while(fixups, *left, |fixups| {
                                fixups.free_slots() < want
                                    && fixups.usable_slots() >= want
                                    && !fixups.aliases.iter().any(|alias| {
                                        matches!(alias.state, AliasState::Queued | AliasState::Done)
                                    })
                            })
                            .unwrap_or_else(PoisonError::into_inner)
                            .0;
                        fixups.alias_waits -= 1;
                        *left = left.saturating_sub(start.elapsed());
                        want = want.min(fixups.usable_slots());
                    }
                    // Once the wait ran out, only those free count: aliases
                    // queued or given back since the last settle are for the
                    // next call. With one thread asking, its first settle
                    // freed all of its own, so only another thread's come
                    // back this late.
                    if left.is_zero() {
                        want = want.min(fixups.free_slots());
                    }
                    if want == 0 {
                        return sources;
                    }
                }
                if fixups.free_slots() >= want {
                    for (slot, alias) in fixups.aliases.iter_mut().enumerate() {
                        if slots.len() == want {
                            break;
                        }
                        if alias.state == AliasState::Free {
                            alias.state = AliasState::Held;
                            slots.push(slot);
                        }
                    }
                    break fixups.scratch.clone();
                }
                // With none free, giving up on another thread's settle
                // leaves nothing to take: the write would fail where that
                // settle frees its aliases. Those free now stay free while
                // this thread waits only because one thread per process asks
                // for aliases: the one that runs the model, drafters
                // included. With two models in a process, the other one's
                // thread could take them while a restore holds the settle
                // lock, and this call would end with none.
                bounded = settled && fixups.free_slots() > 0;
            }
            // The aliases of queued copies go once those ran, done ones at
            // once. Settles after the first count against the wait: each
            // follows a wake for an alias queued or given back, which a
            // thread that holds another meanwhile may keep doing. With some
            // free, they wait for another thread's settle only while the
            // wait lasts; those free are taken then.
            let start = Instant::now();
            if !self.settle(false, bounded.then_some(*left)) {
                return sources;
            }
            if settled {
                *left = left.saturating_sub(start.elapsed());
            }
            settled = true;
        };
        let Some(scratch) = scratch else {
            return sources;
        };
        let mut mapped = true;
        let mut pages = pages.into_iter();
        for &slot in &slots {
            let Some(page) = pages.next() else {
                break;
            };
            if mapped {
                let key = self.backend.page_key(&page);
                if self.backend.map(&scratch, slot, page).is_ok() {
                    let accessible = self.backend.set_access(&scratch, slot, 1);
                    let mut fixups = self.fixups();
                    fixups.aliases[slot].key = key;
                    if accessible {
                        sources.push(CopySource { pool: self, slot: Some(slot) });
                        continue;
                    }
                    // Unmapped by the next settle, with the others.
                    mapped = false;
                    fixups.aliases[slot].state = AliasState::Done;
                    self.count_fixups(&fixups);
                    continue;
                }
            }
            // This one and those after it map nothing: free again.
            mapped = false;
            let mut fixups = self.fixups();
            fixups.aliases[slot].state = AliasState::Free;
            self.count_fixups(&fixups);
        }
        if !mapped {
            // Given back, for the next settle to unmap.
            sources.clear();
            return sources;
        }
        // The scratch addresses had other pages until an earlier settle:
        // they reach these only after the next, which runs before the
        // copies.
        RemapBarrier::note_remap();
        sources
    }

    /// The most copies one [`PagePool::aliases_for_copy`] call can serve:
    /// the scratch addresses whose unmap the driver did not refuse
    /// (`CopyRunLimit`).
    pub fn copy_run_limit(&self) -> usize {
        self.fixups().usable_slots()
    }

    /// [`PagePool::aliases_for_copy`] for one page (`AliasForCopy`); `None`
    /// when it fails.
    pub fn alias_for_copy(&self, page: B::Page) -> Option<CopySource<'_, B>> {
        self.aliases_for_copy(vec![page], None).pop()
    }

    /// Gives back an alias no copy will read ([`CopySource::give_back`],
    /// `ReturnAlias`); `keep` holds the page it maps until a settle or
    /// [`PagePool::unmap_done_aliases`] unmaps it. Ignored for a slot that
    /// is not a handed-out alias.
    fn return_alias(&self, slot: usize, keep: Option<PageKeep>) {
        let mut fixups = self.fixups();
        let Some(alias) = fixups.aliases.get_mut(slot) else {
            return;
        };
        if alias.state != AliasState::Held {
            return;
        }
        alias.state = AliasState::Done;
        alias.keep = keep;
        self.count_fixups(&fixups);
    }

    /// Unmaps the aliases given back or of dropped copies now, without a
    /// barrier: the device never read them (`UnmapDoneAliases`); the stuck
    /// ones too, whose pages come back once that succeeds. Call it
    /// within this thread's [`RemapBarrier::hold`]: an unmap waits for
    /// device work in flight.
    pub fn unmap_done_aliases(&self) {
        // Released after the locks, as in settle_remaps.
        let mut freed = Freed::new(self);
        let _settle = self.settle_lock();
        let (scratch, unmap) = {
            let fixups = self.fixups();
            (fixups.scratch.clone(), fixups.done())
        };
        let Some(scratch) = scratch else {
            return;
        };
        if !unmap.contains(&true) {
            return;
        }
        let unmapped = self.unmap_aliases(&scratch, &unmap);
        let mut fixups = self.fixups();
        fixups.free(&unmap, &unmapped, &mut freed);
        self.count_fixups(&fixups);
    }

    /// After the barrier: copies the page `source` maps (`keep` holds it
    /// until then) to page `page` of `destination` (`QueueCopy`).
    pub fn queue_copy(
        &self,
        destination: &Arc<B::Range>,
        page: usize,
        mut source: CopySource<'_, B>,
        keep: Option<PageKeep>,
    ) {
        // A fixup without a source is a clear: the page would lose its rows.
        let Some(slot) = source.slot.take() else {
            debug_assert!(false, "queue_copy needs a CopySource that holds an alias");
            return;
        };
        let mut fixups = self.fixups();
        fixups.queued.push(Fixup {
            destination: destination.clone(),
            page,
            source: Some(slot),
            keep,
            owner: count_queued(self.id),
        });
        if let Some(alias) = fixups.aliases.get_mut(slot)
            && alias.state == AliasState::Held
        {
            alias.state = AliasState::Queued;
        }
        self.count_fixups(&fixups);
    }

    /// After the barrier: clears page `page` of `destination` (`QueueClear`).
    pub fn queue_clear(&self, destination: &Arc<B::Range>, page: usize) {
        let mut fixups = self.fixups();
        fixups.queued.push(Fixup {
            destination: destination.clone(),
            page,
            source: None,
            keep: None,
            owner: count_queued(self.id),
        });
        self.count_fixups(&fixups);
    }

    /// Forgets the queued copies and clears into pages `[first, end)` of
    /// `range` (`DropFixups`): a region calls it for the pages it unmaps. A
    /// settle that runs some of them now skips those it has not launched
    /// yet. It waits for none of that call, only for a copy or clear into
    /// these pages it launched already.
    pub fn drop_fixups(&self, range: &Arc<B::Range>, first: usize, end: usize) {
        // Zero only when no settle runs work it took either.
        if self.unfinished.load(Ordering::Acquire) == 0 {
            return;
        }
        let key = range_key(range);
        // Released after the lock: the last reference to a page sends it
        // back to the pool or to a lender.
        let mut freed = Freed::new(self);
        let mut launched = false;
        {
            let mut fixups = self.fixups();
            let (gone, kept): (Vec<_>, Vec<_>) =
                std::mem::take(&mut fixups.queued).into_iter().partition(|fixup| {
                    Arc::ptr_eq(&fixup.destination, range) && (first..end).contains(&fixup.page)
                });
            fixups.queued = kept;
            for mut fixup in gone {
                fixups.forget(&mut fixup, &mut freed.sources);
                work_done(&fixup.owner);
                freed.work.push(fixup);
            }
            // A settle runs these: it launches them no more, and lets go of
            // them when it ends.
            for taken in &mut fixups.taken {
                if taken.key == key && (first..end).contains(&taken.page) && !taken.cancelled {
                    taken.cancelled = true;
                    launched |= taken.launched;
                    work_done(&taken.owner);
                }
            }
            self.count_fixups(&fixups);
        }
        // One it launched already ends before the caller unmaps these pages:
        // the settle holds `launch` until its copies and clears are done.
        if launched {
            drop(self.launch.lock().unwrap_or_else(PoisonError::into_inner));
        }
    }

    /// Unmaps the aliases marked in `unmap`, one call per run of
    /// neighbours, and returns those that are unmapped (`UnmapAliases`);
    /// their handles go. A run whose unmap fails is tried again page by
    /// page, and a page the driver says has nothing mapped any more counts
    /// as unmapped ([`StateBackend::unmap_page`]).
    fn unmap_aliases(&self, scratch: &B::Range, unmap: &[bool]) -> Vec<bool> {
        let mut unmapped = vec![false; unmap.len()];
        let mut unmap_pages = |first: usize, end: usize| {
            let done = if end - first == 1 {
                self.backend.unmap_page(scratch, first).is_some()
            } else {
                self.backend.unmap(scratch, first, end - first).len() == end - first
            };
            if done {
                unmapped[first..end].fill(true);
            }
            done
        };
        let mut slot = 0;
        while slot < unmap.len() {
            if !unmap[slot] {
                slot += 1;
                continue;
            }
            let mut end = slot + 1;
            while end < unmap.len() && unmap[end] {
                end += 1;
            }
            // One call per run: each waits for device work in flight. A
            // run's failed unmap may have unmapped some of its pages.
            if !unmap_pages(slot, end) && end - slot > 1 {
                for one in slot..end {
                    unmap_pages(one, one + 1);
                }
            }
            slot = end;
        }
        unmapped
    }

    /// Runs the barrier when a remap waits for one
    /// ([`RemapBarrier::pending`]) or work is queued, then the queued work,
    /// and waits for it (`SettleRemaps`). While another thread's call runs,
    /// it waits for that call only when that may run this thread's work, a
    /// remap is pending or an alias waits to be unmapped: other threads'
    /// work is theirs to wait for. False when the barrier failed (or was
    /// refused on a thread that captures a graph), and then no queued work
    /// runs and it waits for the next call, or when a copy or a clear it ran
    /// failed, and then that work is given up. Work given up in another call
    /// (another thread's) fails this thread's next call, when this thread
    /// queued any of it. Ends this thread's [`RemapBarrier::hold`]s. Call it
    /// after a batch of [`Region::prepare_write`] or [`Region::restore`]
    /// calls and before the device uses those rows, on the thread that runs
    /// the model, between its launches. With no remap pending, no work
    /// queued or running in any thread and no alias left to unmap, it costs
    /// two atomic reads and a look at this thread's list of pools.
    pub fn settle_remaps(&self) -> bool {
        let settled = self.settle(true, None);
        // The holds before this thread's unmaps end here, also where another
        // thread's barrier answered its remaps and none ran here.
        RemapBarrier::release_all();
        settled
    }

    /// For a call within a map, a park or a cache capture that needs only
    /// the barrier (a region that maps a dirty address; `SettleBarrier`):
    /// runs it when a remap waits for one ([`RemapBarrier::pending`]), and
    /// none of the queued work, which waits for its owners'
    /// [`PagePool::settle_remaps`]. False only when the barrier failed. Same
    /// thread rule; two atomic reads when nothing waits.
    pub fn settle_barrier(&self) -> bool {
        // Queued work waits for its owners' settle_remaps, as another
        // model's copies would within this model's capture. Their call runs
        // a barrier of its own before the work anyway.
        !RemapBarrier::pending() || RemapBarrier::settle()
    }

    /// [`PagePool::settle_remaps`] with `report` (`Settle`). Without, for
    /// [`PagePool::aliases_for_copy`]: it waits for another thread's call,
    /// up to `patience` when given (true then, with nothing run, once that
    /// ran out), runs every queued copy and reports nothing.
    fn settle(&self, report: bool, patience: Option<Duration>) -> bool {
        // Work another thread's call runs counts as unfinished: it may be
        // this thread's, so this call waits for it below. So does a done
        // alias (its copy dropped, or given back): a barrier another caller
        // runs directly unmaps none, and aliases_for_copy needs a free one.
        if self.unfinished.load(Ordering::Acquire) == 0 && !RemapBarrier::pending() {
            return !report || !take_queued_work_failure(self.id, true);
        }
        // Released after the locks and the aliases: a copy may hold the
        // last reference to its source page, which goes back to the pool or
        // to a lender.
        let mut work: Vec<Fixup<B>>;
        let mut freed = Freed::new(self);
        // Another model's thread may be settling: its barrier does not cover
        // what this thread remapped after it began, and it may run this
        // thread's work. Otherwise what it runs is other threads' to wait
        // for: with no remap pending and no alias to unmap, this call has
        // nothing to do.
        let _settle = match self.settle.try_lock() {
            Some(guard) => guard,
            None => {
                if report
                    && !RemapBarrier::pending()
                    && self.done_aliases.load(Ordering::Acquire) == 0
                    && queued_work_done(self.id)
                {
                    return !take_queued_work_failure(self.id, true);
                }
                match patience {
                    None => self.settle.lock(),
                    Some(patience) => match self.settle.lock_within(patience) {
                        Some(guard) => guard,
                        // Nothing ran here: aliases_for_copy takes the
                        // aliases free now.
                        None => return true,
                    },
                }
            }
        };
        // The aliases this call unmaps: those done or stuck now, and those
        // its copies read once they ran. An alias handed out and not queued
        // yet stays mapped: a region between aliases_for_copy and queue_copy
        // queues its copy later.
        let (scratch, mut unmap, copied) = {
            let mut fixups = self.fixups();
            // Still unfinished, and visible to drop_fixups, until it ran or
            // is queued again. drop_fixups marks entries cancelled, under
            // the lock.
            work = std::mem::take(&mut fixups.queued);
            fixups.taken = work
                .iter()
                .map(|fixup| Taken {
                    key: range_key(&fixup.destination),
                    page: fixup.page,
                    owner: fixup.owner.clone(),
                    cancelled: false,
                    launched: false,
                })
                .collect();
            let mut copied = vec![false; Self::SCRATCH_PAGES];
            for slot in work.iter().filter_map(|fixup| fixup.source) {
                if let Some(copied) = copied.get_mut(slot) {
                    *copied = true;
                }
            }
            (fixups.scratch.clone(), fixups.done(), copied)
        };
        let any = !work.is_empty();
        if (RemapBarrier::pending() || any) && !RemapBarrier::settle() {
            // The device may still reach the old pages: nothing runs through
            // them. Other threads' regions queued some of this work, and
            // their own call must still find it, so it waits, with the
            // aliases its copies read, for the next barrier that succeeds.
            // What a region dropped meanwhile goes (drop_fixups). The done
            // aliases go now: the device never read them, and an unmap needs
            // no barrier.
            let mut unmapped = vec![false; unmap.len()];
            if let Some(scratch) = &scratch
                && unmap.contains(&true)
            {
                RemapBarrier::hold();
                unmapped = self.unmap_aliases(scratch, &unmap);
                RemapBarrier::release();
            }
            let mut fixups = self.fixups();
            let taken = std::mem::take(&mut fixups.taken);
            let newer = std::mem::take(&mut fixups.queued);
            let mut kept = Vec::with_capacity(work.len() + newer.len());
            for (mut fixup, taken) in work.into_iter().zip(taken) {
                if taken.cancelled {
                    fixups.forget(&mut fixup, &mut freed.sources);
                    freed.work.push(fixup);
                } else {
                    kept.push(fixup);
                }
            }
            kept.extend(newer);
            fixups.queued = kept;
            fixups.free(&unmap, &unmapped, &mut freed);
            self.count_fixups(&fixups);
            // This call fails anyway: work given up before is reported with
            // it. This thread's work may wait here still, for a later call
            // to report.
            if report {
                let _ = take_queued_work_failure(self.id, false);
            }
            return false;
        }
        for (unmap, &copied) in unmap.iter_mut().zip(&copied) {
            *unmap |= copied;
        }
        let unmapping = unmap.contains(&true);
        // The copies read aliases this thread unmaps right after: other
        // threads' device work stays held back until both are done.
        let held = any || unmapping;
        if held {
            RemapBarrier::hold();
        }
        let mut ok = true;
        if any {
            // Marked and launched with `launch` held: a region that cancels
            // the work after this waits for it before it unmaps the pages.
            let _launch = self.launch.lock().unwrap_or_else(PoisonError::into_inner);
            let live: Vec<bool> = {
                let mut fixups = self.fixups();
                fixups
                    .taken
                    .iter_mut()
                    .map(|taken| {
                        taken.launched = !taken.cancelled;
                        taken.launched
                    })
                    .collect()
            };
            let fixups: Option<Vec<PageFixup<'_, B::Range>>> = work
                .iter()
                .zip(&live)
                .filter(|&(_, &live)| live)
                .map(|(fixup, _)| match fixup.source {
                    Some(source_page) => scratch.as_deref().map(|source| PageFixup::Copy {
                        destination: &*fixup.destination,
                        page: fixup.page,
                        source,
                        source_page,
                    }),
                    None => Some(PageFixup::Clear {
                        destination: &*fixup.destination,
                        page: fixup.page,
                    }),
                })
                .collect();
            ok = fixups.is_some_and(|fixups| self.backend.fix_pages(&fixups));
        }
        // Idle here: nothing reads these aliases any more.
        let mut unmapped = vec![false; unmap.len()];
        if let Some(scratch) = &scratch
            && unmapping
        {
            unmapped = self.unmap_aliases(scratch, &unmap);
        }
        {
            // Done, or a copy failed and the work is given up: callers
            // waiting for it may go on, and those whose work this was fail
            // their next call. Dropped work counted as done when it was
            // dropped.
            let mut fixups = self.fixups();
            let taken = std::mem::take(&mut fixups.taken);
            for (fixup, taken) in work.iter_mut().zip(&taken) {
                if !taken.cancelled {
                    if !ok {
                        fixup.owner.failed.store(true, Ordering::Relaxed);
                    }
                    work_done(&fixup.owner);
                }
                // A stuck alias still maps the page its copy read: it keeps
                // it.
                if let Some(slot) = fixup.source
                    && unmap.get(slot) == Some(&true)
                    && unmapped.get(slot) == Some(&false)
                    && let Some(alias) = fixups.aliases.get_mut(slot)
                    && alias.keep.is_none()
                {
                    alias.keep = fixup.keep.take();
                }
            }
            fixups.free(&unmap, &unmapped, &mut freed);
            self.count_fixups(&fixups);
        }
        if held {
            RemapBarrier::release();
        }
        // None of this thread's work is left: this call ran or gave up what
        // it took, and another call that held some ended before this one
        // began.
        !report || (!take_queued_work_failure(self.id, true) && ok)
    }

    /// Whether nothing waits for [`PagePool::settle_remaps`]: no remap
    /// pending, no copy or clear queued or running, no alias left to unmap.
    /// Two atomic reads; never runs a barrier (the pool's thread asks it).
    pub fn settled(&self) -> bool {
        self.unfinished.load(Ordering::Acquire) == 0 && !RemapBarrier::pending()
    }

    /// Records a demand-mapped region of this pool for
    /// [`PagePool::find_region`].
    pub(crate) fn register_region(&self, base: usize, bytes: usize, region: Weak<Region<B>>) {
        self.regions.lock().unwrap_or_else(PoisonError::into_inner).insert(base, (bytes, region));
    }

    pub(crate) fn unregister_region(&self, base: usize) {
        self.regions.lock().unwrap_or_else(PoisonError::into_inner).remove(&base);
    }

    /// The demand-mapped region of this pool whose range holds `address`
    /// (`Region::Find`), or `None`. A region leaves the registry before its
    /// addresses go. The caller hands a handle that turns out to be the
    /// region's last to [`StateBackend::release_region`].
    pub fn find_region(&self, address: usize) -> Option<Arc<Region<B>>> {
        let regions = self.regions.lock().unwrap_or_else(PoisonError::into_inner);
        let (&base, (bytes, region)) = regions.range(..=address).next_back()?;
        if address - base >= *bytes {
            return None;
        }
        region.upgrade()
    }

    fn run(self: Arc<Self>) {
        let ledger = StateLedger::process();
        let mut state = self.lock();
        while !state.stop {
            let mut surplus = std::mem::take(&mut state.surplus);
            surplus.extend(self.check_refaults(&mut state, Instant::now()));
            if !surplus.is_empty() {
                drop(state);
                // A page the cache lent goes back to it; the others to the
                // driver.
                for page in surplus {
                    if let Err(page) = self.return_home(page) {
                        drop(page);
                    }
                }
                state = self.lock();
                continue;
            }
            if let Some((_, job)) = state.jobs.pop_first() {
                state.busy = true;
                drop(state);
                if let Some(region) = job.region.upgrade() {
                    // A few pages per segment at a time, so a writer that
                    // needs the region now never waits for the whole window.
                    let step = (4 * PAGE_BYTES / region.shape().row_bytes.max(1)).max(1);
                    let mut rows = region.backed_rows();
                    while rows < region.ahead_limit(job.rows) {
                        // Below the floor, take the cache's lent pages before
                        // the region would create new ones from compaction.
                        self.borrow_below_floor(4 * region.shape().segments);
                        if !region.ensure_ahead(job.rows.min(rows.saturating_add(step))) {
                            break;
                        }
                        // No further: the next address needs the remap
                        // barrier, which the writer runs (Region::ensure).
                        if region.backed_rows() == rows {
                            break;
                        }
                        rows = region.backed_rows();
                    }
                    // The session may have ended meanwhile: the job then holds
                    // the region's last handle, which the backend releases.
                    if let Some(region) = Arc::into_inner(region) {
                        self.backend.release_region(region);
                    }
                }
                state = self.lock();
                state.busy = false;
                // Drain() waits for the map-ahead work only, not for pages
                // the pool still wants to create.
                if state.jobs.is_empty() {
                    self.idle.notify_all();
                }
                continue;
            }
            let free = state.pooled();
            if free < state.target_free_pages() {
                // Free 2 MiB blocks first: a page made from them costs no
                // reclaim. Warm-up pages past the high watermark also leave
                // the free floor free a second time: on a 128 GiB host whose
                // model left 25 GB free, an 8 GiB warm-up from free blocks
                // alone brought memory pressure (PSI full 28%) and compaction
                // stalls into serving.
                let mut create = (self.may_create)(if free >= Self::HIGH_PAGES {
                    (PAGE_BYTES as u64).saturating_add(host_free_floor_bytes())
                } else {
                    PAGE_BYTES as u64
                });
                if !create && free < Self::LOW_PAGES {
                    // Otherwise take pages the RAM cache borrowed from the
                    // promised state: a map, no new memory. Only up to the
                    // low watermark: pages beyond it would sit idle here
                    // while the cache could serve them.
                    drop(state);
                    let borrowed =
                        self.borrow(Self::BORROW_BATCH_PAGES.min(Self::LOW_PAGES - free));
                    state = self.lock();
                    if borrowed != 0 || state.pooled() > free {
                        continue;
                    }
                }
                // Pages from reclaim (possibly compaction) only for the
                // warm-up at load, or when writers would otherwise make them
                // on their own threads, never below the floor of
                // MemAvailable, and not while the cache evicted last is
                // being read back (check_refaults).
                let mut by_reclaim = false;
                if !create
                    && (state.warm_bytes > 0 || free < Self::LOW_PAGES)
                    && self.may_reclaim(&state, Instant::now())
                {
                    create = true;
                    by_reclaim = true;
                }
                if !create {
                    // Writers take pooled or on-demand pages. Look again
                    // once memory may have freed.
                    state.skipped_below_floor += 1;
                    state.warm_bytes = 0;
                    // Nothing more this thread can do until memory frees:
                    // drain() must not wait for a refill that may never
                    // come.
                    self.idle.notify_all();
                    state = self
                        .wake
                        .wait_timeout_while(state, Duration::from_millis(250), |state| {
                            !(state.stop || !state.jobs.is_empty() || state.pooled() < free)
                        })
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                    continue;
                }
                drop(state);
                let page = self.backend.create_page();
                state = self.lock();
                let Some(page) = page else {
                    state.warm_bytes = 0;
                    self.idle.notify_all();
                    state = self
                        .wake
                        .wait_timeout_while(state, Duration::from_millis(250), |state| {
                            !(state.stop || !state.jobs.is_empty())
                        })
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                    continue;
                };
                state.free.push(page);
                ledger.add_pooled(PAGE_BYTES);
                state.created_ahead += 1;
                if by_reclaim {
                    self.note_reclaimed(&mut state, Instant::now());
                }
                state.warm_bytes = state.warm_bytes.saturating_sub(PAGE_BYTES);
                continue;
            }
            state.warm_bytes = 0;
            // Pages of released regions that no region promises any more go
            // back to the driver, on this thread only: a release may wait for
            // the device.
            let keep = ledger.unmapped_bytes() / PAGE_BYTES;
            if state.jobs.is_empty() && free > keep {
                let page =
                    if state.recycled.is_empty() { state.free.pop() } else { state.recycled.pop() };
                if page.is_some() {
                    ledger.remove_pooled(PAGE_BYTES);
                }
                drop(state);
                // A page the cache lent goes back to it: the cache still maps
                // it, so releasing it to the driver would free nothing.
                if let Some(page) = page
                    && let Err(page) = self.return_home(page)
                {
                    drop(page);
                }
                state = self.lock();
                continue;
            }
            self.idle.notify_all();
            // Regions notify when they reserve or release; the timeout covers
            // mapped bytes that change the target without a notification.
            // Gufo shortens this wait to its 250 ms refault check while a
            // refault window is open, and wakes it when one opens; this pool
            // keeps its one-second wait and checks the window when it ends,
            // as at every other wake (check_refaults): no timer of its own,
            // since CPU wakeups cost the GPU clock on gfx1151.
            state = self
                .wake
                .wait_timeout_while(state, Duration::from_secs(1), |state| {
                    !(state.stop
                        || !state.jobs.is_empty()
                        || state.pooled() < state.target_free_pages())
                })
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        drop(state);
        self.idle.notify_all();
    }
}

impl<B: StateBackend> Drop for PagePool<B> {
    fn drop(&mut self) {
        let state = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        StateLedger::process().remove_pooled(state.pooled() * PAGE_BYTES);
    }
}
