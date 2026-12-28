//! The RAM cache's range of state pages over a device backend (Gufo's
//! `VmmLendableRange` in `src/core/hip/state_lendable_range.cpp`): pages
//! come from the state pool, are mapped for the device and the CPU at one
//! address, and are lent to regions when the host is at its floor.
//!
//! Under host pressure the cache gives whole free pages back to the driver
//! ([`LendableRange::decommit`], Gufo #1275) and commits new ones at the
//! same addresses later. Such an address is dirty until the remap barrier
//! ran: a commit there notes the remap ([`RemapBarrier::note_remap`]), and
//! the cache settles before the device writes a capture into it. A page
//! index whose mapping failed after it was made, or whose decommit could not
//! unmap it, is retired.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::address_space;
use crate::backend::{LendBackend, ViewDecommit, ViewMapError};
use crate::ledger::{PAGE_BYTES, StateLedger, round_up_to_page};
use crate::lendable::{Decommitted, LendableRange, RestorePage, SelectPages};
use crate::page_pool::{PageLender, PagePool};
use crate::remap_barrier::RemapBarrier;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageState {
    /// No page: the address never had one, or a decommit gave it back.
    Absent,
    Committed,
    /// Mapped into a region too, until it comes back.
    Lent,
    /// A mapping failed after it was made, or a decommit could not unmap
    /// the page: never used again.
    Retired,
}

struct Pages {
    state: Vec<PageState>,
    /// [`RemapBarrier::stamp`] of each page's last decommit; before the
    /// first, the stamp the range was reserved with
    /// ([`address_space::freed_at`]).
    unmapped_at: Vec<u64>,
    /// Page index by page key, for pages that come back.
    index: HashMap<usize, usize>,
}

struct Owner {
    select: SelectPages,
    restore: RestorePage,
}

/// A fixed range of whole state pages that RAM-cache payloads live in
/// ([`LendableRange`]), its pages from `pool` and mapped through the
/// backend's view. It lends committed pages to the pool's regions
/// ([`PageLender`]) as its owner selects them, and takes them back when a
/// region releases them.
pub struct LendingRange<B: LendBackend> {
    pool: Arc<PagePool<B>>,
    view: B::View,
    pages: usize,
    address: usize,
    state: Mutex<Pages>,
    owner: Mutex<Option<Arc<Owner>>>,
    me: Weak<Self>,
}

impl<B: LendBackend> std::fmt::Debug for LendingRange<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LendingRange")
            .field("address", &self.address)
            .field("pages", &self.pages)
            .finish_non_exhaustive()
    }
}

/// Pages one commit lane maps before another lane starts
/// (`kPagesPerThread`): exporting and mapping a page for the CPU costs
/// about 0.15 ms, so 17 GB of cache took 0.9 s at load on one thread.
const PAGES_PER_LANE: usize = 8;

impl<B: LendBackend> LendingRange<B> {
    /// A range of at least `bytes` over `pool`'s pages, registered as its
    /// lender, or `None` when the backend cannot reserve a view
    /// (`CreateVmmLendableRange`). The caller checked that the pool's pages
    /// can be exported for the CPU.
    pub fn create(pool: &Arc<PagePool<B>>, bytes: usize) -> Option<Arc<Self>> {
        if bytes == 0 {
            return None;
        }
        let pages = round_up_to_page(bytes) / PAGE_BYTES;
        let backend = pool.backend();
        let view = backend.reserve_view(pages)?;
        // The addresses may have had another owner's pages: every page
        // starts with the stamp of the ranges given back before it.
        let freed_at = address_space::freed_at();
        let address = backend.view_address(&view);
        let range = Arc::new_cyclic(|me| Self {
            pool: pool.clone(),
            view,
            pages,
            address,
            state: Mutex::new(Pages {
                state: vec![PageState::Absent; pages],
                unmapped_at: vec![freed_at; pages],
                index: HashMap::new(),
            }),
            owner: Mutex::new(None),
            me: me.clone(),
        });
        let lender: Arc<dyn PageLender<B::Page>> = range.clone();
        pool.add_lender(&lender);
        Some(range)
    }

    /// The backend's view: the device and CPU mappings of the pages.
    pub fn view(&self) -> &B::View {
        &self.view
    }

    pub fn pool(&self) -> &Arc<PagePool<B>> {
        &self.pool
    }

    /// Pages committed and not lent now.
    pub fn committed_pages(&self) -> usize {
        self.lock().state.iter().filter(|&&state| state == PageState::Committed).count()
    }

    /// Pages lent to regions now.
    pub fn lent_pages(&self) -> usize {
        self.lock().state.iter().filter(|&&state| state == PageState::Lent).count()
    }

    fn lock(&self) -> MutexGuard<'_, Pages> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Calls into the owner hold no lock here: an eviction may wait for the
    /// cache's lock while that holder returns a page to this range.
    fn owner(&self) -> Option<Arc<Owner>> {
        self.owner.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn lender(&self) -> Option<Arc<dyn PageLender<B::Page>>> {
        self.me.upgrade().map(|me| me as Arc<dyn PageLender<B::Page>>)
    }
}

impl<B: LendBackend> LendableRange for LendingRange<B> {
    fn address(&self) -> usize {
        self.address
    }

    fn bytes(&self) -> usize {
        self.pages * PAGE_BYTES
    }

    fn page_bytes(&self) -> usize {
        PAGE_BYTES
    }

    fn commit(&self, first: usize, count: usize, may_reclaim: bool) -> bool {
        if first > self.pages || count > self.pages - first {
            return false;
        }
        let backend = self.pool.backend();
        let mut pages = self.lock();
        // Pages first, in order, then their mappings in parallel.
        let mut wanted = Vec::new();
        let mut complete = true;
        for p in first..first + count {
            match pages.state[p] {
                PageState::Absent => {}
                PageState::Committed | PageState::Lent => continue,
                // An index whose page could not be mapped or unmapped backs
                // nothing again.
                PageState::Retired => {
                    complete = false;
                    break;
                }
            }
            let Some(page) = self.pool.acquire_for_lender(may_reclaim) else {
                complete = false;
                break;
            };
            wanted.push((p, backend.page_key(&page), page));
        }
        let expected = wanted.len();
        // Eight lanes while loading; two while serving, beside running work.
        let lanes = (wanted.len() / PAGES_PER_LANE).clamp(1, if may_reclaim { 8 } else { 2 });
        type Lane<P> = Vec<(usize, Option<usize>, P)>;
        let mut slots: Vec<Lane<B::Page>> = (0..lanes).map(|_| Vec::new()).collect();
        for (i, item) in wanted.into_iter().enumerate() {
            slots[i % lanes].push(item);
        }
        let map_lane = |lane: Lane<B::Page>| {
            lane.into_iter()
                .map(|(p, key, page)| (p, key, backend.map_view(&self.view, p, page)))
                .collect::<Vec<_>>()
        };
        let mut results = Vec::new();
        std::thread::scope(|scope| {
            let mut lanes = slots.into_iter();
            let own = lanes.next().unwrap_or_default();
            let mut workers = Vec::new();
            for lane in lanes {
                // A lane whose worker could not start drops its pages (back
                // to the driver; the commit is then incomplete).
                let builder = std::thread::Builder::new().name("gufo-lend-map".into());
                if let Ok(worker) = builder.spawn_scoped(scope, || map_lane(lane)) {
                    workers.push(worker);
                }
            }
            results.extend(map_lane(own));
            for worker in workers {
                if let Ok(lane) = worker.join() {
                    results.extend(lane);
                }
            }
        });
        if results.len() != expected {
            complete = false;
        }
        let ledger = StateLedger::process();
        let lender = self.lender();
        for (p, key, result) in results {
            match result {
                Ok(()) => {
                    pages.state[p] = PageState::Committed;
                    ledger.add_lendable(PAGE_BYTES);
                    // A page committed where another was decommitted, or
                    // where another owner left pages: the cache settles
                    // before the device writes a capture there.
                    if !RemapBarrier::clean(pages.unmapped_at[p]) {
                        RemapBarrier::note_remap();
                    }
                    // Lent pages find their way back by key.
                    if let (Some(key), Some(lender)) = (key, lender.as_ref()) {
                        pages.index.insert(key, p);
                        self.pool.set_home(key, lender);
                    }
                }
                Err(error) => {
                    complete = false;
                    match error {
                        ViewMapError::Refused(page) => self.pool.recycle(page),
                        ViewMapError::Unusable(page) => {
                            pages.state[p] = PageState::Retired;
                            self.pool.recycle(page);
                        }
                        // The view keeps the page.
                        ViewMapError::Retained => pages.state[p] = PageState::Retired,
                    }
                }
            }
        }
        complete
    }

    fn set_owner(&self, select: SelectPages, restore: RestorePage) {
        *self.owner.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(Arc::new(Owner { select, restore }));
    }

    fn clear_owner(&self) {
        *self.owner.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// The backend unmaps the committed pages among `pages` (the CPU view
    /// first) and they go back to the driver; a later commit backs their
    /// addresses again behind the remap barrier. No lock of this range is
    /// held meanwhile: the backend may wait for the device and for graph
    /// captures, and pages that regions release return here. A page lent
    /// meanwhile, or in use by a host access, stays as it is.
    fn decommit(&self, pages: &[usize]) -> Decommitted {
        let candidates: Vec<usize> = {
            let state = self.lock();
            let mut candidates: Vec<usize> = pages
                .iter()
                .copied()
                .filter(|&p| state.state.get(p) == Some(&PageState::Committed))
                .collect();
            candidates.sort_unstable();
            candidates.dedup();
            candidates
        };
        if candidates.is_empty() {
            return Decommitted::default();
        }
        let backend = self.pool.backend();
        let results = backend.decommit_view(&self.view, &candidates);
        // The device may still reach the old pages through these addresses
        // until the barrier; a stamp taken after the unmaps covers them.
        let stamp = RemapBarrier::stamp();
        let ledger = StateLedger::process();
        let mut result = Decommitted::default();
        let mut released = Vec::new();
        {
            let mut state = self.lock();
            for (&p, outcome) in candidates.iter().zip(results) {
                match outcome {
                    ViewDecommit::Released(page) => {
                        if let Some(key) = backend.page_key(&page) {
                            state.index.remove(&key);
                            // A later page with the same key never goes here.
                            self.pool.clear_home(key);
                        }
                        state.state[p] = PageState::Absent;
                        state.unmapped_at[p] = stamp;
                        ledger.remove_lendable(PAGE_BYTES);
                        result.released.push(p);
                        released.push(page);
                    }
                    ViewDecommit::Retired => {
                        state.state[p] = PageState::Retired;
                        ledger.remove_lendable(PAGE_BYTES);
                        result.retired.push(p);
                    }
                    ViewDecommit::Kept => {}
                }
            }
        }
        // To the driver, and so to the host (`hipMemRelease`).
        drop(released);
        result
    }
}

impl<B: LendBackend> PageLender<B::Page> for LendingRange<B> {
    fn lend(&self, pages: usize, out: &mut Vec<B::Page>) -> usize {
        let Some(owner) = self.owner() else {
            return 0;
        };
        let mut chosen = Vec::new();
        (owner.select)(pages, &mut chosen);
        let backend = self.pool.backend();
        let mut refused = Vec::new();
        let mut lent = 0;
        {
            let mut state = self.lock();
            for p in chosen {
                // Not committed here (an owner's mistake): the owner gets it
                // back at once, so nothing stays reserved for it; a page lent
                // already is restored when it comes back.
                match state.state.get(p) {
                    Some(PageState::Committed) => {}
                    Some(PageState::Lent) => continue,
                    _ => {
                        refused.push(p);
                        continue;
                    }
                }
                // The view refuses a page with a host access in use: the
                // owner gets it back at once.
                match backend.lend_view(&self.view, p) {
                    Some(page) => {
                        state.state[p] = PageState::Lent;
                        out.push(page);
                        StateLedger::process().remove_lendable(PAGE_BYTES);
                        lent += 1;
                    }
                    None => refused.push(p),
                }
            }
        }
        for p in refused {
            (owner.restore)(p);
        }
        lent
    }

    fn take_back(&self, page: B::Page) -> Result<(), B::Page> {
        let backend = self.pool.backend();
        let Some(key) = backend.page_key(&page) else {
            return Err(page);
        };
        let p = {
            let mut state = self.lock();
            let Some(&p) = state.index.get(&key) else {
                return Err(page);
            };
            if state.state[p] != PageState::Lent {
                return Err(page);
            }
            backend.take_back_view(&self.view, p, page)?;
            state.state[p] = PageState::Committed;
            StateLedger::process().add_lendable(PAGE_BYTES);
            p
        };
        if let Some(owner) = self.owner() {
            (owner.restore)(p);
        }
        Ok(())
    }
}

impl<B: LendBackend> Drop for LendingRange<B> {
    fn drop(&mut self) {
        self.pool.remove_lender((self as *const Self).cast::<()>());
        // Lent pages stay with the regions that map them; the pool keeps
        // them after. Committed pages go back to the pool once unmapped.
        let backend = self.pool.backend();
        let pages = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        let committed = pages.state.iter().filter(|&&state| state == PageState::Committed).count();
        StateLedger::process().remove_lendable(committed * PAGE_BYTES);
        // The backend unmaps once the device is idle and no capture runs,
        // possibly later on another thread; the pages then go to the pool.
        let pool = self.pool.clone();
        backend.release_view(
            &self.view,
            Box::new(move |pages| {
                for page in pages {
                    pool.recycle(page);
                }
            }),
        );
    }
}

/// Whether `/proc/self/maps` text lists mappings that cover every byte of
/// `[address, address + bytes)` without a gap, each an anonymous
/// inaccessible private reservation (`---p`, inode 0), as the device runtime
/// reserves its address range for the CPU (`IsAddressRangeReserved`,
/// stricter): a fixed CPU mapping over the range then replaces only that
/// reservation, never memory of anything else. Mappings are listed in
/// address order; a malformed line answers false.
pub fn maps_cover(maps: &str, address: usize, bytes: usize) -> bool {
    let Some(end) = address.checked_add(bytes) else {
        return false;
    };
    let mut next = address;
    for line in maps.lines() {
        if next >= end {
            break;
        }
        let mut fields = line.split_whitespace();
        let Some((lo, hi)) =
            fields.next().and_then(|range| range.split_once('-')).and_then(|(lo, hi)| {
                Some((usize::from_str_radix(lo, 16).ok()?, usize::from_str_radix(hi, 16).ok()?))
            })
        else {
            return false;
        };
        if hi <= next {
            continue;
        }
        if lo > next {
            return false;
        }
        // Permissions, offset, device, inode.
        let perms = fields.next();
        let inode = fields.nth(2);
        if perms != Some("---p") || inode != Some("0") {
            return false;
        }
        next = hi;
    }
    next >= end
}

#[cfg(test)]
mod tests {
    use super::maps_cover;

    const MAPS: &str = "\
7f0000000000-7f0000200000 ---p 00000000 00:00 0
7f0000200000-7f0000600000 ---p 00000000 00:00 0
7f0000800000-7f0000a00000 rw-s 00000000 00:0f 12 /dmabuf:
7f0000a00000-7f0000a01000 ---p 00000000 103:03 3938747 /usr/lib/libx.so
7f0000b00000-7f0000b01000 rw-p 00000000 00:00 0
";

    #[test]
    fn covers_runs_of_adjacent_reservations() {
        assert!(maps_cover(MAPS, 0x7f00_0000_0000, 0x60_0000));
        assert!(maps_cover(MAPS, 0x7f00_0010_0000, 0x20_0000));
        assert!(maps_cover(MAPS, 0x7f00_0000_0000, 0));
    }

    #[test]
    fn refuses_gaps_unmapped_ends_and_other_mappings() {
        assert!(!maps_cover(MAPS, 0x7f00_0000_0000, 0x80_0000));
        assert!(!maps_cover(MAPS, 0x7f00_0060_0000, 0x20_0000));
        assert!(!maps_cover(MAPS, 0x7f00_0090_0000, 0x20_0000));
        assert!(!maps_cover(MAPS, usize::MAX - 1, 4));
        assert!(!maps_cover("garbage\n", 0x1000, 0x1000));
        // A mapping that is not an anonymous inaccessible reservation: a
        // dma-buf view, file pages, writable anonymous memory.
        assert!(!maps_cover(MAPS, 0x7f00_0080_0000, 0x20_0000));
        assert!(!maps_cover(MAPS, 0x7f00_00a0_0000, 0x1000));
        assert!(!maps_cover(MAPS, 0x7f00_00b0_0000, 0x1000));
    }
}
