//! Session pages with more than one user (Gufo's
//! `src/core/hip/state_shared_page.{hpp,cpp}`, v0.36.0 = gufo-org/gufo#1429).
//!
//! Rows that grow with the context are append-only: once written, a row
//! never changes. A page full of written rows can therefore serve the
//! session that wrote it, the RAM cache that retains the rows for a
//! checkpoint, and other sessions that restore that checkpoint
//! ([`SharedPage`]). The checkpoint keeps the page, not a copy: the cache
//! maps it a second time in the [`PagePark`], an address range of its own,
//! and its payload points there ([`ParkedRows`]). A restore maps the pages
//! the checkpoint fills completely into the session ([`RestorePlan`],
//! [`Region::restore`]); a session that writes shared rows takes a page of
//! its own first ([`Region::prepare_write`]).

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::address_space;
use crate::backend::StateBackend;
use crate::ledger::{PAGE_BYTES, StateLedger};
use crate::page_pool::PagePool;
use crate::region::Region;
use crate::remap_barrier::RemapBarrier;
use crate::shared_rows::{SharedRows, SharedRowsView};

struct Users<P> {
    /// The page's own handle; `None` only while it drops.
    page: Option<P>,
    regions: usize,
    holders: usize,
}

/// One physical page with more than one user (`SharedPage`): the region
/// that wrote its rows, the RAM cache that retains them for a checkpoint,
/// and regions that restored the checkpoint by mapping the page. Rows are
/// append-only, so the users only read what they share; a region that must
/// write shared rows takes a private copy first
/// ([`Region::prepare_write`]). The page returns to the pool with its last
/// user.
///
/// The state ledger counts the page once: as mapped while any region maps
/// it, else as cache memory (lendable) while the cache holds it.
///
/// Every address that maps the page holds a handle of its own
/// ([`StateBackend::share_page`]), so the driver releases the page only once
/// no address maps it, whatever the pool does with this handle.
pub struct SharedPage<B: StateBackend> {
    pool: Arc<PagePool<B>>,
    users: Mutex<Users<B::Page>>,
}

impl<B: StateBackend> std::fmt::Debug for SharedPage<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let users = self.users();
        f.debug_struct("SharedPage")
            .field("regions", &users.regions)
            .field("holders", &users.holders)
            .finish_non_exhaustive()
    }
}

impl<B: StateBackend> SharedPage<B> {
    /// `page`, a handle of a page one region maps, which the ledger already
    /// counts.
    pub(crate) fn new(pool: Arc<PagePool<B>>, page: B::Page) -> Arc<Self> {
        Arc::new(Self {
            pool,
            users: Mutex::new(Users { page: Some(page), regions: 1, holders: 0 }),
        })
    }

    fn users(&self) -> MutexGuard<'_, Users<B::Page>> {
        self.users.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A further handle of the page, for another address that maps it;
    /// `None` where the backend cannot share pages.
    pub fn handle(&self) -> Option<B::Page> {
        let users = self.users();
        self.pool.backend().share_page(users.page.as_ref()?)
    }

    /// Regions that map the page now.
    pub fn regions(&self) -> usize {
        self.users().regions
    }

    /// Holds of the cache (parked addresses) on the page now.
    pub fn holders(&self) -> usize {
        self.users().holders
    }

    /// A region mapped the page.
    pub fn add_region(&self) {
        let mut users = self.users();
        users.regions += 1;
        if users.regions != 1 {
            return;
        }
        let ledger = StateLedger::process();
        if users.holders != 0 {
            ledger.remove_lendable(PAGE_BYTES);
        }
        ledger.add_mapped(PAGE_BYTES);
    }

    /// A region unmapped the page.
    pub fn remove_region(&self) {
        let mut users = self.users();
        users.regions = users.regions.saturating_sub(1);
        if users.regions != 0 {
            return;
        }
        let ledger = StateLedger::process();
        ledger.remove_mapped(PAGE_BYTES);
        if users.holders != 0 {
            ledger.add_lendable(PAGE_BYTES);
        }
    }

    /// The cache took a hold on the page.
    pub fn add_holder(&self) {
        let mut users = self.users();
        users.holders += 1;
        if users.holders == 1 && users.regions == 0 {
            StateLedger::process().add_lendable(PAGE_BYTES);
        }
    }

    /// The cache dropped a hold on the page.
    pub fn remove_holder(&self) {
        let mut users = self.users();
        users.holders = users.holders.saturating_sub(1);
        if users.holders == 0 && users.regions == 0 {
            StateLedger::process().remove_lendable(PAGE_BYTES);
        }
    }
}

impl<B: StateBackend> Drop for SharedPage<B> {
    fn drop(&mut self) {
        // No region maps it and the cache no longer holds it. A park
        // address may still map it until the next sweep; the pool clears a
        // page before a region uses it again.
        let page = self.users.get_mut().unwrap_or_else(PoisonError::into_inner).page.take();
        if let Some(page) = page {
            self.pool.release(page);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParkSlot {
    /// Unmapped: free for a page once clean.
    Clean,
    Live,
    /// Its page left; mapped until the next sweep.
    Stale,
}

/// What [`PagePark::stats`] reports (`PageParkStats`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageParkStats {
    /// Pages parked now, and in all.
    pub parked: usize,
    pub parked_total: usize,
    /// Addresses whose page left and that [`PagePark::sweep`] has not
    /// unmapped yet.
    pub stale: usize,
    /// Address space reserved for the park, in pages.
    pub reserved: usize,
}

struct ParkState<B: StateBackend> {
    chunks: Vec<Arc<B::Range>>,
    bases: Vec<usize>,
    /// Per chunk, the stamp of the ranges given back before it was reserved
    /// ([`address_space::freed_at`]): its addresses are new to the park, but
    /// not to the device until a barrier after it.
    chunk_freed_at: Vec<u64>,
    slots: Vec<ParkSlot>,
    parked: Vec<Weak<ParkedPage<B>>>,
    /// Unmapped addresses, oldest first, with the [`RemapBarrier::stamp`]
    /// of their unmap: one is used again once it is clean, or before when
    /// the park has no other, with [`PagePark::park`]'s barrier.
    clean: VecDeque<(usize, u64)>,
    stale: Vec<usize>,
    /// The slot of each parked page, by the page's address.
    by_page: HashMap<usize, usize>,
    next: usize,
    live: usize,
    total: usize,
}

/// The key of a shared page in the park: its address, while parked.
fn page_key<B: StateBackend>(page: &Arc<SharedPage<B>>) -> usize {
    Arc::as_ptr(page).cast::<()>() as usize
}

/// Where the RAM cache reads the session pages it retains (`PagePark`): a
/// device address range of its own in which a shared page is mapped a
/// second time. The address stays valid while the session that wrote the
/// page keeps running, rewinds (it then copies the page it writes) or is
/// given to another conversation, so a checkpoint's rows cost no copy and no
/// second page.
///
/// The device reaches a page parked at an address only after a barrier has
/// run since that address lost its last page ([`RemapBarrier`]): until then
/// it would still reach the page that left. [`PagePark::park`] takes
/// addresses whose barrier ran where it has them, and runs one itself
/// otherwise. Mapping never waits for the device; unmapping does. A parked
/// page that is released keeps its mapping until [`PagePark::sweep`], which
/// the owner calls only where no GPU work is in flight (measured on
/// gfx1151: one unmap call beside running kernels waits for them to end,
/// 0.02 s to several seconds; idle it takes about 1 us per page).
pub struct PagePark<B: StateBackend> {
    pool: Arc<PagePool<B>>,
    state: Mutex<ParkState<B>>,
    me: Weak<Self>,
}

impl<B: StateBackend> std::fmt::Debug for PagePark<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagePark").field("stats", &self.stats()).finish_non_exhaustive()
    }
}

/// A shared page at its address in the park (`ParkedPage`). Keeps the page
/// and the address until dropped.
pub struct ParkedPage<B: StateBackend> {
    park: Arc<PagePark<B>>,
    slot: usize,
    address: usize,
    page: Arc<SharedPage<B>>,
}

impl<B: StateBackend> std::fmt::Debug for ParkedPage<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParkedPage")
            .field("address", &format_args!("{:#x}", self.address))
            .field("slot", &self.slot)
            .finish_non_exhaustive()
    }
}

impl<B: StateBackend> ParkedPage<B> {
    /// The device address of the page in the park.
    pub fn address(&self) -> usize {
        self.address
    }

    pub fn page(&self) -> &Arc<SharedPage<B>> {
        &self.page
    }
}

impl<B: StateBackend> Drop for ParkedPage<B> {
    fn drop(&mut self) {
        self.park.release(self.slot, page_key(&self.page));
        self.page.remove_holder();
    }
}

impl<B: StateBackend> PagePark<B> {
    /// Address space taken at a time: 16 GiB (`kChunkPages`).
    pub const CHUNK_PAGES: usize = 8192;
    /// At most 1 TiB of addresses (`kMaxChunks`); a park that is full parks
    /// nothing more until [`PagePark::sweep`].
    pub const MAX_CHUNKS: usize = 64;

    /// A park over `pool`'s pages. The process has one per device, and only
    /// where regions are demand-mapped and the cache may hold device pages
    /// ([`StateLedger::lending_enabled`]; `PagePark::ForDevice`).
    pub fn new(pool: Arc<PagePool<B>>) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            pool,
            state: Mutex::new(ParkState {
                chunks: Vec::new(),
                bases: Vec::new(),
                chunk_freed_at: Vec::new(),
                slots: Vec::new(),
                parked: Vec::new(),
                clean: VecDeque::new(),
                stale: Vec::new(),
                by_page: HashMap::new(),
                next: 0,
                live: 0,
                total: 0,
            }),
            me: me.clone(),
        })
    }

    pub fn pool(&self) -> &Arc<PagePool<B>> {
        &self.pool
    }

    fn lock(&self) -> MutexGuard<'_, ParkState<B>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `page` at its park address, mapped there now if it was not, and
    /// readable by the device: a remap barrier still pending, for this
    /// address or another, runs first ([`PagePool::settle_barrier`]). One
    /// page has one address however often it is parked. `None` when the
    /// driver refuses the mapping, the address space is used up or that
    /// barrier fails (`Park`). Call it as [`PagePool::settle_remaps`]: on the
    /// thread that runs the model, between its launches.
    pub fn park(&self, page: &Arc<SharedPage<B>>) -> Option<Arc<ParkedPage<B>>> {
        let parked = self.park_locked(page)?;
        // The cache reads a payload on other threads too (a disk write's
        // staging copy, a restore by copy), with no barrier of their own:
        // the device must reach this page before it is returned. Two atomic
        // reads when nothing waits. A refused page goes stale with its
        // address, for the sweep.
        self.pool.settle_barrier().then_some(parked)
    }

    /// [`PagePark::park`] under the park's lock, without the barrier.
    fn park_locked(&self, page: &Arc<SharedPage<B>>) -> Option<Arc<ParkedPage<B>>> {
        let me = self.me.upgrade()?;
        let backend = self.pool.backend();
        let key = page_key(page);
        let mut state = self.lock();
        if let Some(&slot) = state.by_page.get(&key)
            && let Some(parked) = state.parked[slot].upgrade()
        {
            return Some(parked);
        }
        let handle = page.handle()?;
        // The address unmapped longest ago, if the device has been idle
        // since; else a new one, while the range has any.
        let room = state.next != state.chunks.len() * Self::CHUNK_PAGES
            || state.chunks.len() != Self::MAX_CHUNKS;
        let reuse =
            state.clean.front().is_some_and(|&(_, stamp)| RemapBarrier::clean(stamp) || !room);
        let slot = if reuse {
            let (slot, stamp) = state.clean.pop_front()?;
            // Out of addresses: park()'s barrier makes this one reach the
            // page.
            if !RemapBarrier::clean(stamp) {
                RemapBarrier::note_remap();
            }
            slot
        } else {
            if state.next == state.chunks.len() * Self::CHUNK_PAGES {
                if state.chunks.len() == Self::MAX_CHUNKS {
                    return None;
                }
                let range = backend.reserve(Self::CHUNK_PAGES)?;
                let freed_at = address_space::freed_at();
                let base = backend.address(&range);
                state.chunks.push(Arc::new(range));
                state.bases.push(base);
                state.chunk_freed_at.push(freed_at);
                let slots = state.chunks.len() * Self::CHUNK_PAGES;
                state.slots.resize(slots, ParkSlot::Clean);
                state.parked.resize_with(slots, Weak::new);
            }
            let slot = state.next;
            state.next += 1;
            // Another owner's pages may have left it: park()'s barrier makes
            // it reach this one.
            if !RemapBarrier::clean(state.chunk_freed_at[slot / Self::CHUNK_PAGES]) {
                RemapBarrier::note_remap();
            }
            slot
        };
        let (chunk, index) = (slot / Self::CHUNK_PAGES, slot % Self::CHUNK_PAGES);
        let range = state.chunks[chunk].clone();
        if backend.map(&range, index, handle).is_err() {
            // First in line again, once the device has been idle.
            state.clean.push_front((slot, RemapBarrier::stamp()));
            return None;
        }
        if !backend.set_access(&range, index, 1) {
            // Mapped but unusable: unmapped by the next sweep.
            state.slots[slot] = ParkSlot::Stale;
            state.stale.push(slot);
            return None;
        }
        page.add_holder();
        let address = state.bases[chunk] + index * PAGE_BYTES;
        let parked = Arc::new(ParkedPage { park: me, slot, address, page: page.clone() });
        state.slots[slot] = ParkSlot::Live;
        state.parked[slot] = Arc::downgrade(&parked);
        state.by_page.insert(key, slot);
        state.live += 1;
        state.total += 1;
        Some(parked)
    }

    /// A parked page that left (`Release`).
    fn release(&self, slot: usize, key: usize) {
        let mut state = self.lock();
        // The page may have been parked again at another address meanwhile.
        if state.by_page.get(&key) == Some(&slot) {
            state.by_page.remove(&key);
        }
        state.slots[slot] = ParkSlot::Stale;
        state.parked[slot] = Weak::new();
        state.stale.push(slot);
        state.live = state.live.saturating_sub(1);
    }

    /// The slot of `address`, if it lies in the park's range.
    fn slot_of(state: &ParkState<B>, address: usize) -> Option<usize> {
        let span = Self::CHUNK_PAGES * PAGE_BYTES;
        state.bases.iter().enumerate().find_map(|(chunk, &base)| {
            let offset = address.checked_sub(base).filter(|&offset| offset < span)?;
            Some(chunk * Self::CHUNK_PAGES + offset / PAGE_BYTES)
        })
    }

    /// The parked page whose range holds `address`, or `None` (`Find`).
    pub fn find(&self, address: usize) -> Option<Arc<ParkedPage<B>>> {
        let state = self.lock();
        let slot = Self::slot_of(&state, address)?;
        if state.slots[slot] != ParkSlot::Live {
            return None;
        }
        state.parked[slot].upgrade()
    }

    /// Whether `address` lies in the park's address range (`Contains`).
    pub fn contains(&self, address: usize) -> bool {
        Self::slot_of(&self.lock(), address).is_some()
    }

    /// The chunk of addresses that holds `address` and its offset there,
    /// for checking copies.
    pub fn range_of(&self, address: usize) -> Option<(Arc<B::Range>, usize)> {
        let state = self.lock();
        let span = Self::CHUNK_PAGES * PAGE_BYTES;
        state.bases.iter().enumerate().find_map(|(chunk, &base)| {
            let offset = address.checked_sub(base).filter(|&offset| offset < span)?;
            Some((state.chunks[chunk].clone(), offset))
        })
    }

    /// Unmaps the addresses released pages left behind and returns how
    /// many (`Sweep`). Call only where no GPU work is in flight. A run the
    /// driver refuses to unmap stays for the next sweep.
    pub fn sweep(&self) -> usize {
        let backend = self.pool.backend();
        let mut state = self.lock();
        if state.stale.is_empty() {
            return 0;
        }
        let mut stale = std::mem::take(&mut state.stale);
        stale.sort_unstable();
        stale.dedup();
        // An unmap waits for device work in flight: hold other threads'
        // back.
        RemapBarrier::hold();
        let stamp = RemapBarrier::stamp();
        let mut swept = 0;
        let mut kept = Vec::new();
        // One call per run of neighbours: every call waits for the device.
        let mut i = 0;
        while i < stale.len() {
            let mut j = i + 1;
            while j < stale.len()
                && stale[j] == stale[j - 1] + 1
                && stale[j] / Self::CHUNK_PAGES == stale[i] / Self::CHUNK_PAGES
            {
                j += 1;
            }
            let chunk = stale[i] / Self::CHUNK_PAGES;
            let range = state.chunks[chunk].clone();
            let unmapped = backend.unmap(&range, stale[i] % Self::CHUNK_PAGES, j - i);
            if unmapped.len() == j - i {
                for &slot in &stale[i..j] {
                    state.slots[slot] = ParkSlot::Clean;
                    state.clean.push_back((slot, stamp));
                }
                swept += j - i;
            } else {
                kept.extend_from_slice(&stale[i..j]);
            }
            drop(unmapped);
            i = j;
        }
        state.stale = kept;
        RemapBarrier::release();
        swept
    }

    pub fn stats(&self) -> PageParkStats {
        let state = self.lock();
        PageParkStats {
            parked: state.live,
            parked_total: state.total,
            stale: state.stale.len(),
            reserved: state.chunks.len() * Self::CHUNK_PAGES,
        }
    }
}

/// [`SharedRows`] on a park (`ParkedRows`): a row range within one page of
/// a demand-mapped region of the park's pool is shared by parking that
/// page. The device backend installs it as the factory where pages can be
/// shared.
pub struct ParkedRows<B: StateBackend> {
    park: Arc<PagePark<B>>,
}

impl<B: StateBackend> ParkedRows<B> {
    pub fn new(park: Arc<PagePark<B>>) -> Self {
        Self { park }
    }

    pub fn park(&self) -> &Arc<PagePark<B>> {
        &self.park
    }
}

impl<B: StateBackend> SharedRows for ParkedRows<B> {
    fn share(&self, address: usize, bytes: usize) -> Option<SharedRowsView> {
        if bytes == 0 {
            return None;
        }
        let pool = self.park.pool();
        let region = pool.find_region(address)?;
        let offset = address - region.address();
        let in_page = offset % PAGE_BYTES;
        // One owner per payload: rows that cross a page are copied.
        let shared = if in_page + bytes > PAGE_BYTES {
            None
        } else {
            region.share(offset / PAGE_BYTES, offset + bytes)
        };
        // The session may have ended meanwhile: this handle is then the
        // region's last, which the backend releases.
        if let Some(region) = Arc::into_inner(region) {
            pool.backend().release_region(region);
        }
        let parked = self.park.park(&shared?)?;
        let data = parked.address() + in_page;
        Some(SharedRowsView::new(data, bytes, parked))
    }

    fn contains(&self, address: usize) -> bool {
        self.park.contains(address)
    }

    fn sweep(&self) {
        let _ = self.park.sweep();
    }

    fn free_pages(&self) -> usize {
        self.park.pool().stats().free_pages
    }

    fn release_free(&self, bytes: usize) -> usize {
        self.park.pool().release_free(bytes)
    }

    fn settle_remaps(&self) -> bool {
        self.park.pool().settle_barrier()
    }
}

/// What a restore takes from a resident checkpoint for one region
/// (`RestorePlan`): told where the checkpoint keeps its rows, it maps every
/// page of the region that those rows fill completely ([`Region::restore`])
/// and leaves the rest to be loaded.
pub struct RestorePlan<'a, B: StateBackend> {
    region: &'a Region<B>,
    park: Option<&'a PagePark<B>>,
    parked: Option<Arc<ParkedPage<B>>>,
    pages: Vec<Option<Arc<SharedPage<B>>>>,
    /// Bytes of each page that the checkpoint keeps where the region
    /// expects them, and pages with rows that are elsewhere.
    covered: Vec<usize>,
    mixed: Vec<bool>,
}

impl<'a, B: StateBackend> RestorePlan<'a, B> {
    /// Without `park` the plan maps nothing: [`RestorePlan::apply`] then
    /// only releases what others share among the rows the restore brings.
    pub fn new(region: &'a Region<B>, park: Option<&'a PagePark<B>>) -> Self {
        Self {
            region,
            park,
            parked: None,
            pages: Vec::new(),
            covered: Vec::new(),
            mixed: Vec::new(),
        }
    }

    /// The checkpoint keeps the bytes that belong at `offset` of the region
    /// at `[address, address + bytes)` (`Add`). Rows of one page follow each
    /// other.
    pub fn add(&mut self, offset: usize, address: usize, bytes: usize) {
        let Some(park) = self.park else {
            return;
        };
        if bytes == 0 {
            return;
        }
        let page = offset / PAGE_BYTES;
        let in_page = offset % PAGE_BYTES;
        if in_page + bytes > PAGE_BYTES {
            return;
        }
        if self.pages.is_empty() {
            let pages = self.region.bytes().div_ceil(PAGE_BYTES);
            self.pages.resize_with(pages, || None);
            self.covered.resize(pages, 0);
            self.mixed.resize(pages, false);
        }
        if page >= self.pages.len() {
            return;
        }
        // Chunks of one page follow each other: look the page up once.
        let current = self.parked.as_ref().is_some_and(|parked| {
            (parked.address()..parked.address() + PAGE_BYTES).contains(&address)
        });
        if !current {
            self.parked = park.find(address);
        }
        // The rows must sit in the page where the region expects them.
        let Some(parked) = &self.parked else {
            self.mixed[page] = true;
            return;
        };
        if address - parked.address() != in_page
            || self.pages[page].as_ref().is_some_and(|planned| !Arc::ptr_eq(planned, parked.page()))
        {
            self.mixed[page] = true;
            return;
        }
        self.pages[page] = Some(parked.page().clone());
        self.covered[page] += bytes;
    }

    /// [`Region::restore`] for rows `[0, rows)` with the pages that are
    /// complete (`Apply`). Per page of the region, whether it now maps the
    /// checkpoint's page.
    pub fn apply(mut self, rows: usize) -> Vec<bool> {
        // Only pages the checkpoint fills: a page it ends in is loaded, so
        // the region writes its later rows to a page of its own.
        for ((page, &covered), &mixed) in self.pages.iter_mut().zip(&self.covered).zip(&self.mixed)
        {
            if mixed || covered != PAGE_BYTES {
                *page = None;
            }
        }
        self.parked = None;
        self.region.restore(&self.pages, rows)
    }
}
