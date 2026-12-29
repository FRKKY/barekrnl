//! The device primitives demand-mapped state needs: Gufo's HIP calls in
//! `src/core/hip/state_page_pool.cpp`, `state_region.cpp` and
//! `state_shared_page.cpp`, behind a trait so the policy
//! ([`crate::PagePool`], [`crate::Region`], [`crate::PagePark`]) stays safe
//! and runs on the host with a fake. barekrnl-hip implements it.

/// Physical pages, reserved device address ranges and the mappings between
/// them, plus the whole allocations regions fall back to.
///
/// A range owns the pages mapped into it: [`StateBackend::map`] takes a page
/// and [`StateBackend::unmap`] gives it back, so a page is never released
/// while mapped. An address that lost its mapping is dirty until the device
/// has been idle and its translations are flushed ([`crate::RemapBarrier`]):
/// the backend maps it again, and the policy runs the barrier before the
/// device uses it.
pub trait StateBackend: Send + Sync + 'static {
    /// One physical page of [`crate::PAGE_BYTES`]; dropping it releases it to
    /// the driver.
    type Page: Send;
    /// A reserved range of device addresses in whole pages. Dropping it
    /// unmaps what is still mapped and gives the addresses back.
    type Range: Send + Sync;
    /// A region's whole allocation where state is not demand-mapped.
    type Whole: Send + Sync;
    /// What a whole allocation belongs to (barekrnl-hip: the model's stream).
    type Home: ?Sized;

    /// A new page, or `None` when the driver has no memory left.
    fn create_page(&self) -> Option<Self::Page>;

    /// The driver's id of `page`, the same for every handle of one page: how
    /// the pool finds the lender a page returns to
    /// ([`crate::PagePool::set_home`]). `None` (the default) for a backend
    /// whose pages are never lent.
    fn page_key(&self, page: &Self::Page) -> Option<usize> {
        let _ = page;
        None
    }

    /// Reserves `pages` pages of addresses, aligned to a page.
    fn reserve(&self, pages: usize) -> Option<Self::Range>;

    /// The device address of the range's first byte.
    fn address(&self, range: &Self::Range) -> usize;

    /// Maps `page` at page `index` of `range`; on failure the page comes
    /// back. Refused for a mapped index; a dirty one is mapped again, and
    /// the caller runs the remap barrier before the device uses it.
    fn map(&self, range: &Self::Range, index: usize, page: Self::Page) -> Result<(), Self::Page>;

    /// Lets the device read and write pages `[first, first + count)`, all
    /// mapped (`hipMemSetAccess`, one call per run).
    fn set_access(&self, range: &Self::Range, first: usize, count: usize) -> bool;

    /// Unmaps pages `[first, first + count)`, all mapped, in one call and
    /// returns their pages; nothing when any of them is not mapped. Waits
    /// for the device's work in flight: call it only where nothing reads or
    /// writes these pages.
    fn unmap(&self, range: &Self::Range, first: usize, count: usize) -> Vec<Self::Page>;

    /// Unmaps page `index` of `range`, mapped, as [`StateBackend::unmap`]
    /// does a run of one, and returns its page. A page the driver says has
    /// nothing mapped any more counts as unmapped: a run's failed unmap may
    /// have unmapped some of its pages, and the driver refuses to unmap
    /// those again (Gufo #1531, for the page pool's scratch aliases). The
    /// default unmaps a run of one.
    fn unmap_page(&self, range: &Self::Range, index: usize) -> Option<Self::Page> {
        self.unmap(range, index, 1).pop()
    }

    /// Zeroes `pages` of `range`, all mapped and accessible, and waits for
    /// it, on a stream of the backend's own.
    fn clear(&self, range: &Self::Range, pages: &[usize]) -> bool;

    /// `bytes` of zeroed memory of `home`, the clear finished before it
    /// returns, so any stream may write it at once (Gufo #1311).
    fn allocate_whole(&self, home: &Self::Home, bytes: usize) -> Option<Self::Whole>;

    /// The device address of a whole allocation's first byte.
    fn whole_address(&self, whole: &Self::Whole) -> usize;

    /// Releases a region whose last handle the page pool's thread (a
    /// map-ahead job), an account's trim or a checkpoint's share held when
    /// everything else let it go. Dropping it unmaps its pages, which waits
    /// for the device's work: a backend whose unmaps must not run beside
    /// other work (barekrnl-hip: beside a graph capture) defers it. The default
    /// drops it here.
    fn release_region(&self, region: crate::Region<Self>)
    where
        Self: Sized,
    {
        drop(region);
    }

    /// A second handle of the page mapped at page `index` of `range`, for
    /// another address that maps the same page (Gufo's `SharedPage`: the
    /// park a checkpoint reads it from, a session that restores the
    /// checkpoint, the scratch alias a copy reads it through). The page is
    /// released only once every handle is gone. `None` where the index has
    /// no page, or for a backend whose pages cannot be shared (the
    /// default): regions then share no page and the cache copies rows.
    fn share_mapped(&self, range: &Self::Range, index: usize) -> Option<Self::Page> {
        let _ = (range, index);
        None
    }

    /// A second handle of `page`, as [`StateBackend::share_mapped`];
    /// `None` by default.
    fn share_page(&self, page: &Self::Page) -> Option<Self::Page> {
        let _ = page;
        None
    }

    /// Runs `fixups` in order on a stream of the backend's own and waits
    /// for them, also after one failed: copies still queued read their
    /// sources. False when one failed or reached a page of a range that is
    /// not mapped and accessible (that one is not run). The page pool runs
    /// them after the remap barrier ([`crate::PagePool::settle_remaps`]).
    /// The default runs none and fails unless there are none.
    fn fix_pages(&self, fixups: &[PageFixup<'_, Self::Range>]) -> bool {
        fixups.is_empty()
    }
}

/// One page of work that must follow the remap barrier: a page that
/// replaced a shared one gets its copy, or is cleared (Gufo's
/// `PagePool::Fixup`).
#[derive(Debug)]
pub enum PageFixup<'a, R> {
    /// Copies page `source_page` of `source` (a scratch alias of the shared
    /// page) to page `page` of `destination`.
    Copy { destination: &'a R, page: usize, source: &'a R, source_page: usize },
    /// Zeroes page `page` of `destination`.
    Clear { destination: &'a R, page: usize },
}

/// The device side of a lendable range ([`crate::LendingRange`]): reserved
/// addresses whose pages the device and the CPU map at the same address, so
/// RAM-cache payloads in them serve host copies, kernels and transfers
/// through one pointer (Gufo's `state_lendable_range.cpp` and
/// `platform/pages_posix.cpp`). The view itself refuses everything that
/// would let the host touch a page the device may write for a session: a
/// lent page has no host access until it is taken back, and a page with a
/// host access in use is not lent.
pub trait LendBackend: StateBackend {
    /// A reserved range of addresses, the CPU's view of its pages included.
    type View: Send + Sync;

    /// Reserves `pages` pages of device addresses that the CPU may map too:
    /// `None` when the runtime did not reserve the same range for the CPU,
    /// where a fixed CPU mapping could replace something else.
    fn reserve_view(&self, pages: usize) -> Option<Self::View>;

    /// The address of the view's first byte, for the device and the CPU.
    fn view_address(&self, view: &Self::View) -> usize;

    /// Maps `page` at page `index` for the device and for the CPU, and
    /// faults the CPU side in: an index that never had a page, or one whose
    /// page [`LendBackend::decommit_view`] gave back (the caller then runs
    /// the remap barrier before the device uses the address). On failure
    /// the index is unusable for good unless the error says otherwise
    /// ([`ViewMapError`]).
    fn map_view(
        &self,
        view: &Self::View,
        index: usize,
        page: Self::Page,
    ) -> Result<(), ViewMapError<Self::Page>>;

    /// A second handle of the page mapped at `index`, for a region; the
    /// index is lent until [`LendBackend::take_back_view`]. `None` when the
    /// index has no page, is lent already, or a host access uses it.
    fn lend_view(&self, view: &Self::View, index: usize) -> Option<Self::Page>;

    /// Takes back the page lent from `index`, which no region maps any
    /// more; `Err` returns a page that is not the one lent there.
    fn take_back_view(
        &self,
        view: &Self::View,
        index: usize,
        page: Self::Page,
    ) -> Result<(), Self::Page>;

    /// Gives the pages mapped at `indices` back: the CPU view first, then
    /// the device mapping, one [`ViewDecommit`] per index in order. Only a
    /// page that is mapped here, not lent, and free of host accesses goes.
    /// Unmapping waits until no device work is in flight: call it only
    /// while the device is idle (beside running work it waited 0.05-15 s
    /// per page). A backend whose unmaps must not run beside a graph
    /// capture waits for captures to end first.
    fn decommit_view(&self, view: &Self::View, indices: &[usize]) -> Vec<ViewDecommit<Self::Page>>;

    /// Unmaps every page of the view, the CPU side first, and hands the
    /// pages not lent to `done`; lent pages stay with the regions that map
    /// them. Unmapping waits for the device, so a backend may do it later,
    /// on another thread, once no graph capture runs; a view a host access
    /// still uses keeps its pages mapped for good (`done` gets none). Once,
    /// when the range ends.
    fn release_view(&self, view: &Self::View, done: ReleasedPages<Self::Page>);
}

/// Receives the pages a released view gave back ([`LendBackend::release_view`]).
pub type ReleasedPages<P> = Box<dyn FnOnce(Vec<P>) + Send>;

/// Why [`LendBackend::map_view`] did not map a page.
#[derive(Debug)]
pub enum ViewMapError<P> {
    /// Nothing was mapped: the page comes back, and the index may be
    /// mapped later.
    Refused(P),
    /// The index cannot take a page (it had one, or the page is mapped
    /// elsewhere): the page comes back, and the index stays unused.
    Unusable(P),
    /// The page was mapped for the device but not for the CPU: the view
    /// keeps it at the index for good (unmapping beside running work is not
    /// worth a retry), and the index stays unused.
    Retained,
}

/// What [`LendBackend::decommit_view`] did with one index.
#[derive(Debug)]
pub enum ViewDecommit<P> {
    /// Unmapped for the CPU and the device: the page comes back, and the
    /// address is dirty until the remap barrier.
    Released(P),
    /// Still mapped and usable as before: not mapped here, lent, in use, or
    /// the device unmap failed and the CPU view came back.
    Kept,
    /// The device unmap failed and the CPU view could not come back: the
    /// view keeps the page at the index for good, and nothing may use it.
    Retired,
}
