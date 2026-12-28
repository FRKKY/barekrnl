//! Virtual memory management for demand-mapped session state: the HIP calls
//! of Gufo's `src/core/hip/state_page_pool.cpp` and `state_region.cpp`
//! behind [`barekrnl_mem::StateBackend`]. The policy (which rows get pages, the
//! pool's thread, the ledger, accounts) is barekrnl-mem's; this module holds
//! only the primitives: physical pages ([`PhysicalPage`]), reserved address
//! ranges that own the pages mapped into them ([`VirtualRange`]), the clear
//! of recycled pages, and the whole allocation a region falls back to. A
//! session's declared state becomes device buffers over its regions
//! ([`SessionState`]).
//!
//! An address that lost its mapping keeps reaching the old page from the
//! device until the device has been idle and its translations are flushed
//! ([`barekrnl_mem::RemapBarrier`], [`flush_translations`]); a write through it
//! would land in memory the driver may have given to another owner. A range
//! maps such an address again (a trimmed region grows back) and frees its
//! addresses when it ends, as Gufo's: barekrnl-mem's policy runs the barrier
//! before the device uses a remapped address, and a region created where
//! another gave its addresses back settles first (the RAM cache's view
//! alike, [`crate::lendable`]). The barrier's kernel-read probes
//! (`remap_probe`, built for the GPU tests) check that it holds on a host.
//! Demand mapping itself is off until a caller asks for it
//! ([`enable_demand_mapping`]); regions then allocate their whole size, as
//! before.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use barekrnl_mem::{
    LendBackend, PAGE_BYTES, PageFixup, PagePark, PagePool, ParkedRows, Region, RegionError,
    RegionShape, ReleasedPages, RemapBarrier, SharedRows, StateAccount, StateBackend,
    StateBufferId, StateDeclaration, StateKind, StateLedger, ViewDecommit, ViewMapError,
    background_floor_bytes, can_create_pages_without_reclaim, heap_covers_host,
    host_available_bytes, host_refaulted_file_bytes, host_total_bytes, set_shared_rows_factory,
};

use crate::error::{HipError, check};
use crate::lendable::LendableView;
use crate::memory::{DeviceBuffer, DeviceCopy};
use crate::stream::{Stream, StreamInner};
use crate::sys;

/// Gufo uses device 0 only.
const DEVICE: i32 = 0;

/// Whether pages are created exportable as dma-bufs, which lending them to
/// the RAM cache needs ([`lending_supported`]). Set once, before the pool
/// creates its first page.
static EXPORTABLE: AtomicBool = AtomicBool::new(false);

/// Pinned device pages of device 0 (`DeviceProp`), exportable as a file
/// descriptor when `exportable`.
fn page_prop_of(exportable: bool) -> sys::HipMemAllocationProp {
    sys::HipMemAllocationProp {
        kind: sys::HIP_MEM_ALLOCATION_TYPE_PINNED,
        requested_handle_types: if exportable {
            sys::HIP_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        } else {
            sys::HIP_MEM_HANDLE_TYPE_NONE
        },
        location: sys::HipMemLocation {
            kind: sys::HIP_MEM_LOCATION_TYPE_DEVICE,
            id: DEVICE,
        },
        win32_handle_meta_data: std::ptr::null_mut(),
        alloc_flags: sys::HipMemAllocFlags::default(),
    }
}

/// The pool's page properties: exportable once lending is supported.
pub(crate) fn page_prop() -> sys::HipMemAllocationProp {
    page_prop_of(EXPORTABLE.load(Ordering::Acquire))
}

/// Read-write access for device 0.
pub(crate) fn access() -> sys::HipMemAccessDesc {
    sys::HipMemAccessDesc {
        location: sys::HipMemLocation {
            kind: sys::HIP_MEM_LOCATION_TYPE_DEVICE,
            id: DEVICE,
        },
        flags: sys::HIP_MEM_ACCESS_FLAGS_PROT_READ_WRITE,
    }
}

/// Whether device 0 supports virtual memory management with a granularity
/// that divides [`PAGE_BYTES`] (`SupportsDemandMapping`). On this platform
/// device pages are host RAM, which the ledger's outstanding bytes assume.
pub fn demand_mapping_supported() -> bool {
    if crate::stream::require_build_runtime().is_err() {
        return false;
    }
    let mut supported = 0;
    // SAFETY: a valid out-pointer and attribute.
    let status = unsafe {
        sys::hipDeviceGetAttribute(
            &mut supported,
            sys::HIP_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
            DEVICE,
        )
    };
    if status != sys::HIP_SUCCESS || supported == 0 {
        return false;
    }
    let mut granularity = 0;
    let prop = page_prop();
    // SAFETY: valid out-pointer and property struct.
    let status = unsafe {
        sys::hipMemGetAllocationGranularity(
            &mut granularity,
            &prop,
            sys::HIP_MEM_ALLOCATION_GRANULARITY_MINIMUM,
        )
    };
    status == sys::HIP_SUCCESS && granularity != 0 && PAGE_BYTES.is_multiple_of(granularity)
}

/// One physical page of [`PAGE_BYTES`]. A page the RAM cache lends has two
/// handles, one for each address that maps it ([`crate::lendable`]); the
/// last handle's drop releases it to the driver. A [`VirtualRange`] owns
/// the handles mapped into it, so a page is never released while mapped.
#[derive(Debug)]
pub struct PhysicalPage {
    handle: Arc<PageHandle>,
}

/// The driver's handle of one page, released once by the last
/// [`PhysicalPage`].
#[derive(Debug)]
struct PageHandle(NonNull<c_void>);

// SAFETY: the handle is an opaque driver id that any thread may map or
// release; this type releases it exactly once.
unsafe impl Send for PageHandle {}
// SAFETY: as above; shared handles only read the id.
unsafe impl Sync for PageHandle {}

impl PhysicalPage {
    pub(crate) fn create_with(prop: &sys::HipMemAllocationProp) -> Result<Self, HipError> {
        let mut handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer and property struct; the size is the
        // page size, a multiple of the granularity
        // (demand_mapping_supported).
        let status = unsafe { sys::hipMemCreate(&mut handle, PAGE_BYTES, prop, 0) };
        check(status, "hipMemCreate")?;
        let handle = NonNull::new(handle).ok_or(HipError::refused("hipMemCreate returned null"))?;
        Ok(Self {
            handle: Arc::new(PageHandle(handle)),
        })
    }

    fn create() -> Result<Self, HipError> {
        Self::create_with(&page_prop())
    }

    /// The driver handle, for mapping and exporting.
    pub(crate) fn raw(&self) -> sys::HipMemHandle {
        self.handle.0.as_ptr()
    }

    /// The same page for a second address; the page is released when both
    /// handles are gone.
    pub(crate) fn share(&self) -> Self {
        Self {
            handle: self.handle.clone(),
        }
    }

    /// Whether `other` is a handle of the same page.
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.handle, &other.handle)
    }

    /// Whether this is the page's only handle: no range or view maps it
    /// (each mapping holds one), and none can be made (only a holder
    /// shares).
    pub(crate) fn unique(&self) -> bool {
        Arc::strong_count(&self.handle) == 1
    }

    /// The driver's id of the page, the same for all its handles.
    pub fn key(&self) -> usize {
        self.raw() as usize
    }
}

impl Drop for PageHandle {
    fn drop(&mut self) {
        // SAFETY: the handle came from hipMemCreate and is released once, by
        // the last handle; no range maps it (a mapped page holds a handle).
        unsafe {
            let _ = sys::hipMemRelease(self.0.as_ptr());
        }
    }
}

#[derive(Debug)]
enum Slot {
    /// The address never had a page.
    Never,
    Mapped {
        page: PhysicalPage,
        accessible: bool,
    },
    /// The address lost its page: dirty until the remap barrier ran after
    /// `at`, [`RemapBarrier::stamp`] taken once the unmap returned.
    Unmapped { at: u64 },
}

/// Reserved device addresses of whole pages, and the pages mapped into
/// them. The host never dereferences these addresses; the device reaches a
/// page only after it is mapped and made accessible.
#[derive(Debug)]
pub struct VirtualRange {
    base: NonNull<c_void>,
    slots: Mutex<Vec<Slot>>,
}

// SAFETY: `base` is a device address the host never dereferences; the
// mappings behind it change only under `slots`.
unsafe impl Send for VirtualRange {}
// SAFETY: as above.
unsafe impl Sync for VirtualRange {}

impl VirtualRange {
    fn reserve(pages: usize) -> Result<Self, HipError> {
        let bytes = pages
            .checked_mul(PAGE_BYTES)
            .filter(|&bytes| bytes != 0)
            .ok_or(HipError::refused("address range size"))?;
        let mut base = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; no fixed address is requested.
        let status = unsafe {
            sys::hipMemAddressReserve(&mut base, bytes, PAGE_BYTES, std::ptr::null_mut(), 0)
        };
        check(status, "hipMemAddressReserve")?;
        let base =
            NonNull::new(base).ok_or(HipError::refused("hipMemAddressReserve returned null"))?;
        Ok(Self {
            base,
            slots: Mutex::new((0..pages).map(|_| Slot::Never).collect()),
        })
    }

    fn slots(&self) -> MutexGuard<'_, Vec<Slot>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The device address of the first byte.
    pub fn address(&self) -> usize {
        self.base.as_ptr() as usize
    }

    pub fn pages(&self) -> usize {
        self.slots().len()
    }

    /// Pages mapped now.
    pub fn mapped_pages(&self) -> usize {
        self.slots()
            .iter()
            .filter(|slot| matches!(slot, Slot::Mapped { .. }))
            .count()
    }

    /// The device address of page `index`; inside the reservation for
    /// `index` up to the page count.
    fn page_address(&self, index: usize) -> *mut c_void {
        self.base.as_ptr().wrapping_byte_add(index * PAGE_BYTES)
    }

    fn map(&self, index: usize, page: PhysicalPage) -> Result<(), PhysicalPage> {
        let mut slots = self.slots();
        match slots.get(index) {
            Some(Slot::Never | Slot::Unmapped { .. }) => {}
            _ => return Err(page),
        }
        // SAFETY: page `index` lies inside this reservation and has no
        // mapping; the page is a live handle of one page. An address that had
        // one reaches the old page from the device until the remap barrier,
        // which the caller runs before the device uses it.
        let status =
            unsafe { sys::hipMemMap(self.page_address(index), PAGE_BYTES, 0, page.raw(), 0) };
        if check(status, "hipMemMap").is_err() {
            return Err(page);
        }
        slots[index] = Slot::Mapped {
            page,
            accessible: false,
        };
        Ok(())
    }

    fn set_access(&self, first: usize, count: usize) -> bool {
        let mut slots = self.slots();
        let Some(run) = first
            .checked_add(count)
            .and_then(|end| slots.get_mut(first..end))
        else {
            return false;
        };
        if count == 0 || !run.iter().all(|slot| matches!(slot, Slot::Mapped { .. })) {
            return count == 0;
        }
        let desc = access();
        // SAFETY: the run lies inside this reservation and every page of it
        // is mapped; one descriptor.
        let status =
            unsafe { sys::hipMemSetAccess(self.page_address(first), count * PAGE_BYTES, &desc, 1) };
        if check(status, "hipMemSetAccess").is_err() {
            return false;
        }
        for slot in run {
            if let Slot::Mapped { accessible, .. } = slot {
                *accessible = true;
            }
        }
        true
    }

    /// Unmaps a run of mapped pages in one call; nothing when any page of it
    /// is not mapped or the driver refuses.
    fn unmap(&self, first: usize, count: usize) -> Vec<PhysicalPage> {
        let mut slots = self.slots();
        Self::unmap_locked(self.base, &mut slots, first, count)
    }

    fn unmap_locked(
        base: NonNull<c_void>,
        slots: &mut [Slot],
        first: usize,
        count: usize,
    ) -> Vec<PhysicalPage> {
        let Some(run) = first
            .checked_add(count)
            .and_then(|end| slots.get_mut(first..end))
        else {
            return Vec::new();
        };
        if count == 0 || !run.iter().all(|slot| matches!(slot, Slot::Mapped { .. })) {
            return Vec::new();
        }
        // SAFETY: the run lies inside this reservation and every page of it
        // is mapped. HIP waits for the device's work in flight first.
        let status = unsafe {
            sys::hipMemUnmap(
                base.as_ptr().wrapping_byte_add(first * PAGE_BYTES),
                count * PAGE_BYTES,
            )
        };
        if check(status, "hipMemUnmap").is_err() {
            return Vec::new();
        }
        let at = RemapBarrier::stamp();
        run.iter_mut()
            .filter_map(
                |slot| match std::mem::replace(slot, Slot::Unmapped { at }) {
                    Slot::Mapped { page, .. } => Some(page),
                    _ => None,
                },
            )
            .collect()
    }

    /// Unmaps page `index`, mapped, and returns its page; also when the
    /// driver refuses because nothing is mapped there any more and says so
    /// when asked for the page's access (Gufo #1531's `UnmapAliases`): a
    /// run's failed unmap may have unmapped some of its pages. Any other
    /// answer leaves it mapped.
    fn unmap_page(&self, index: usize) -> Option<PhysicalPage> {
        let mut slots = self.slots();
        let slot = slots.get_mut(index)?;
        if !matches!(slot, Slot::Mapped { .. }) {
            return None;
        }
        let address = self.page_address(index);
        // SAFETY: page `index` lies inside this reservation and is mapped
        // as far as this range knows. HIP waits for the device's work in
        // flight first.
        let status = unsafe { sys::hipMemUnmap(address, PAGE_BYTES) };
        if let Err(err) = check(status, "hipMemUnmap") {
            // hipErrorInvalidValue on ROCm 10.1, for the unmap and the
            // question alike.
            let not_mapped = |code: i32| {
                code == sys::HIP_ERROR_INVALID_VALUE || code == sys::HIP_ERROR_NOT_MAPPED
            };
            if !not_mapped(err.code) {
                return None;
            }
            let mut flags = 0u64;
            let location = access().location;
            // SAFETY: valid out-pointer and location; the address lies
            // inside this reservation.
            let answer = unsafe { sys::hipMemGetAccess(&mut flags, &location, address) };
            match check(answer, "hipMemGetAccess") {
                Err(err) if not_mapped(err.code) => {}
                _ => return None,
            }
        }
        match std::mem::replace(
            slot,
            Slot::Unmapped {
                at: RemapBarrier::stamp(),
            },
        ) {
            Slot::Mapped { page, .. } => Some(page),
            _ => None,
        }
    }

    /// The range locked: no page maps or unmaps while it lives. For the GPU
    /// tests' kernel checks.
    #[cfg(feature = "gpu")]
    pub(crate) fn locked(&self) -> LockedRange<'_> {
        LockedRange(self.slots())
    }

    /// A second handle of the page mapped at `index`, for another address.
    fn share(&self, index: usize) -> Option<PhysicalPage> {
        match self.slots().get(index) {
            Some(Slot::Mapped { page, .. }) => Some(page.share()),
            _ => None,
        }
    }

    /// Whether bytes `[offset, offset + len)` lie in mapped, accessible
    /// pages.
    fn accessible(slots: &[Slot], offset: usize, len: usize) -> bool {
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if len == 0 {
            return offset <= slots.len() * PAGE_BYTES;
        }
        slots
            .get(offset / PAGE_BYTES..end.div_ceil(PAGE_BYTES))
            .is_some_and(|pages| {
                pages.iter().all(|slot| {
                    matches!(
                        slot,
                        Slot::Mapped {
                            accessible: true,
                            ..
                        }
                    )
                })
            })
    }
}

/// A [`VirtualRange`] whose mappings stay as they are while this lives.
#[cfg(feature = "gpu")]
pub(crate) struct LockedRange<'a>(MutexGuard<'a, Vec<Slot>>);

#[cfg(feature = "gpu")]
impl LockedRange<'_> {
    /// Whether bytes `[offset, offset + len)` lie in mapped, accessible
    /// pages.
    pub(crate) fn reaches(&self, offset: usize, len: usize) -> bool {
        VirtualRange::accessible(&self.0, offset, len)
    }
}

impl Drop for VirtualRange {
    fn drop(&mut self) {
        let base = self.base;
        let slots = self.slots.get_mut().unwrap_or_else(PoisonError::into_inner);
        // Pages a region left mapped: unmapped run by run, then released.
        let mut p = 0;
        while p < slots.len() {
            if !matches!(slots[p], Slot::Mapped { .. }) {
                p += 1;
                continue;
            }
            let mut end = p + 1;
            while end < slots.len() && matches!(slots[end], Slot::Mapped { .. }) {
                end += 1;
            }
            drop(Self::unmap_locked(base, slots, p, end - p));
            p = end;
        }
        // The addresses go back once no page is mapped; a run the driver
        // refused to unmap keeps them reserved for the process. The next
        // reservation may get them: the stamp of ranges given back rises
        // first to this range's last unmap (`FreeAddresses`), and whoever
        // maps pages there runs the remap barrier first unless one ran since.
        if slots
            .iter()
            .all(|slot| !matches!(slot, Slot::Mapped { .. }))
        {
            let unmapped_at = slots
                .iter()
                .filter_map(|slot| match slot {
                    Slot::Unmapped { at } => Some(*at),
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            barekrnl_mem::address_space::given_back(unmapped_at);
            // SAFETY: the whole reservation, with no page mapped any more.
            unsafe {
                let _ = sys::hipMemAddressFree(base.as_ptr(), slots.len() * PAGE_BYTES);
            }
        }
    }
}

/// The device side of barekrnl-mem's regions and page pool on device 0. Clears,
/// the page copies after the remap barrier and checking copies run on a
/// stream of its own, one at a time.
pub struct HipStateBackend {
    stream: Arc<StreamInner>,
    copies: Mutex<()>,
    /// One [`StateBackend::fix_pages`] at a time: it locks several ranges,
    /// and only it does.
    fixing: Mutex<()>,
}

impl std::fmt::Debug for HipStateBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HipStateBackend")
            .field("stream", &self.stream.id)
            .finish()
    }
}

impl HipStateBackend {
    fn new() -> Result<Self, HipError> {
        let stream = Stream::new()?;
        Ok(Self {
            stream: stream.inner().clone(),
            copies: Mutex::new(()),
            fixing: Mutex::new(()),
        })
    }

    fn copies(&self) -> MutexGuard<'_, ()> {
        self.copies.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Copies bytes `[offset, offset + host.len())` of `range` to the host
    /// and waits; refused unless every byte lies in a mapped, accessible
    /// page. For checks and tests: models read state with kernels.
    pub fn download(
        &self,
        range: &VirtualRange,
        offset: usize,
        host: &mut [u8],
    ) -> Result<(), HipError> {
        let slots = range.slots();
        if !VirtualRange::accessible(&slots, offset, host.len()) {
            return Err(HipError::refused("copy outside the mapped state pages"));
        }
        if host.is_empty() {
            return Ok(());
        }
        let _copies = self.copies();
        // SAFETY: the source bytes lie in mapped, accessible pages of the
        // range, which stay mapped while `slots` is held; `host` holds
        // `host.len()` bytes and stays borrowed until the stream is
        // synchronised below.
        let status = unsafe {
            sys::hipMemcpyAsync(
                host.as_mut_ptr().cast(),
                range.base.as_ptr().wrapping_byte_add(offset),
                host.len(),
                sys::HIP_MEMCPY_DEVICE_TO_HOST,
                self.stream.raw,
            )
        };
        check(status, "hipMemcpyAsync D2H")?;
        self.synchronize()
    }

    /// Copies `host` into bytes `[offset, offset + host.len())` of `range`
    /// and waits; refused unless every byte lies in a mapped, accessible
    /// page. For checks and tests.
    pub fn upload(&self, range: &VirtualRange, offset: usize, host: &[u8]) -> Result<(), HipError> {
        let slots = range.slots();
        if !VirtualRange::accessible(&slots, offset, host.len()) {
            return Err(HipError::refused("copy outside the mapped state pages"));
        }
        if host.is_empty() {
            return Ok(());
        }
        let _copies = self.copies();
        // SAFETY: as in download, with the device bytes as destination.
        let status = unsafe {
            sys::hipMemcpyAsync(
                range.base.as_ptr().wrapping_byte_add(offset),
                host.as_ptr().cast(),
                host.len(),
                sys::HIP_MEMCPY_HOST_TO_DEVICE,
                self.stream.raw,
            )
        };
        check(status, "hipMemcpyAsync H2D")?;
        self.synchronize()
    }

    fn synchronize(&self) -> Result<(), HipError> {
        // SAFETY: a live stream of this backend.
        check(
            unsafe { sys::hipStreamSynchronize(self.stream.raw) },
            "hipStreamSynchronize",
        )
    }
}

/// The allocation of a region without demand mapping: exact device memory
/// of its home stream, cleared, that only the buffer over the region reaches
/// ([`SessionState`]), so no second handle aliases it.
pub struct WholeAllocation {
    buffer: DeviceBuffer<u8>,
}

impl WholeAllocation {
    /// The device address of the first byte.
    pub fn address(&self) -> usize {
        self.buffer.as_slice().address()
    }

    pub fn bytes(&self) -> usize {
        self.buffer.len()
    }
}

impl StateBackend for HipStateBackend {
    type Page = PhysicalPage;
    type Range = VirtualRange;
    type Whole = WholeAllocation;
    type Home = Stream;

    fn create_page(&self) -> Option<PhysicalPage> {
        PhysicalPage::create()
            .inspect_err(|e| eprintln!("no state page: {e}"))
            .ok()
    }

    fn page_key(&self, page: &PhysicalPage) -> Option<usize> {
        Some(page.key())
    }

    fn reserve(&self, pages: usize) -> Option<VirtualRange> {
        VirtualRange::reserve(pages).ok()
    }

    fn address(&self, range: &VirtualRange) -> usize {
        range.address()
    }

    fn map(
        &self,
        range: &VirtualRange,
        index: usize,
        page: PhysicalPage,
    ) -> Result<(), PhysicalPage> {
        range.map(index, page)
    }

    fn set_access(&self, range: &VirtualRange, first: usize, count: usize) -> bool {
        range.set_access(first, count)
    }

    fn unmap(&self, range: &VirtualRange, first: usize, count: usize) -> Vec<PhysicalPage> {
        range.unmap(first, count)
    }

    fn unmap_page(&self, range: &VirtualRange, index: usize) -> Option<PhysicalPage> {
        range.unmap_page(index)
    }

    fn clear(&self, range: &VirtualRange, pages: &[usize]) -> bool {
        let slots = range.slots();
        if !pages.iter().all(|&p| {
            p.checked_mul(PAGE_BYTES)
                .is_some_and(|offset| VirtualRange::accessible(&slots, offset, PAGE_BYTES))
        }) {
            return false;
        }
        let _copies = self.copies();
        for &p in pages {
            // SAFETY: page `p` is mapped and accessible (checked above) and
            // stays so while `slots` is held.
            let status = unsafe {
                sys::hipMemsetAsync(range.page_address(p), 0, PAGE_BYTES, self.stream.raw)
            };
            if check(status, "hipMemsetAsync").is_err() {
                // Wait for the clears queued so far before giving up.
                let _ = self.synchronize();
                return false;
            }
        }
        self.synchronize().is_ok()
    }

    fn allocate_whole(&self, home: &Stream, bytes: usize) -> Option<WholeAllocation> {
        let mut buffer = home.alloc_persistent::<u8>(bytes).ok()?;
        // Finish the clear before another stream can write (Gufo #1311).
        home.fill_bytes(buffer.as_mut_slice(), 0).ok()?;
        home.synchronize().ok()?;
        Some(WholeAllocation { buffer })
    }

    fn whole_address(&self, whole: &WholeAllocation) -> usize {
        whole.address()
    }

    /// The last handle of a region the pool's thread, a trim or a
    /// checkpoint's share held: its unmaps wait for the device's work, so it
    /// goes through the queue of deferred frees, after a device
    /// synchronisation outside any capture, like a region its buffer
    /// released.
    fn release_region(&self, region: StateRegion) {
        // Outside the queue's gate, which a settle running them may wait
        // for.
        region.drop_queued_work();
        crate::deferred::defer(crate::deferred::Deferred::Region(Arc::new(region)));
    }

    fn share_mapped(&self, range: &VirtualRange, index: usize) -> Option<PhysicalPage> {
        range.share(index)
    }

    fn share_page(&self, page: &PhysicalPage) -> Option<PhysicalPage> {
        Some(page.share())
    }

    /// The copies and clears after the remap barrier, on this backend's
    /// stream (Gufo's `SettleRemaps` on the pool's zero stream). Every range
    /// they reach stays locked, so no page they touch is unmapped, until the
    /// stream has finished; a fixup outside mapped, accessible pages is
    /// refused and ends the batch.
    fn fix_pages(&self, fixups: &[PageFixup<'_, VirtualRange>]) -> bool {
        if fixups.is_empty() {
            return true;
        }
        let _fixing = self.fixing.lock().unwrap_or_else(PoisonError::into_inner);
        let mut ranges: Vec<&VirtualRange> = Vec::new();
        for fixup in fixups {
            let (destination, source) = match *fixup {
                PageFixup::Copy {
                    destination,
                    source,
                    ..
                } => (destination, Some(source)),
                PageFixup::Clear { destination, .. } => (destination, None),
            };
            for range in std::iter::once(destination).chain(source) {
                if !ranges.iter().any(|&seen| std::ptr::eq(seen, range)) {
                    ranges.push(range);
                }
            }
        }
        let locked: Vec<(&VirtualRange, MutexGuard<'_, Vec<Slot>>)> =
            ranges.iter().map(|&range| (range, range.slots())).collect();
        let reaches = |range: &VirtualRange, page: usize| {
            locked.iter().any(|(locked, slots)| {
                std::ptr::eq(*locked, range)
                    && page
                        .checked_mul(PAGE_BYTES)
                        .is_some_and(|offset| VirtualRange::accessible(slots, offset, PAGE_BYTES))
            })
        };
        let _copies = self.copies();
        let mut ok = true;
        for fixup in fixups {
            let status = match *fixup {
                PageFixup::Copy {
                    destination,
                    page,
                    source,
                    source_page,
                } => {
                    if !reaches(destination, page) || !reaches(source, source_page) {
                        ok = false;
                        break;
                    }
                    // SAFETY: both pages are mapped and accessible (checked
                    // above) and stay mapped while their ranges are locked,
                    // which they are until the stream is synchronised below.
                    unsafe {
                        sys::hipMemcpyAsync(
                            destination.page_address(page),
                            source.page_address(source_page),
                            PAGE_BYTES,
                            sys::HIP_MEMCPY_DEVICE_TO_DEVICE,
                            self.stream.raw,
                        )
                    }
                }
                PageFixup::Clear { destination, page } => {
                    if !reaches(destination, page) {
                        ok = false;
                        break;
                    }
                    // SAFETY: as above, for the one destination page.
                    unsafe {
                        sys::hipMemsetAsync(
                            destination.page_address(page),
                            0,
                            PAGE_BYTES,
                            self.stream.raw,
                        )
                    }
                }
            };
            if check(status, "page fixup").is_err() {
                ok = false;
                break;
            }
        }
        // Wait even after a failure: queued copies still read their sources.
        self.synchronize().is_ok() && ok
    }
}

impl LendBackend for HipStateBackend {
    type View = Arc<LendableView>;

    fn reserve_view(&self, pages: usize) -> Option<Arc<LendableView>> {
        LendableView::reserve(pages)
    }

    fn view_address(&self, view: &Arc<LendableView>) -> usize {
        view.address()
    }

    fn map_view(
        &self,
        view: &Arc<LendableView>,
        index: usize,
        page: PhysicalPage,
    ) -> Result<(), ViewMapError<PhysicalPage>> {
        view.map(index, page)
    }

    fn lend_view(&self, view: &Arc<LendableView>, index: usize) -> Option<PhysicalPage> {
        view.lend(index)
    }

    fn take_back_view(
        &self,
        view: &Arc<LendableView>,
        index: usize,
        page: PhysicalPage,
    ) -> Result<(), PhysicalPage> {
        view.take_back(index, page)
    }

    fn decommit_view(
        &self,
        view: &Arc<LendableView>,
        indices: &[usize],
    ) -> Vec<ViewDecommit<PhysicalPage>> {
        view.decommit(indices)
    }

    /// Through the queue of deferred frees: unmapping waits for the device,
    /// and the range may end on a thread that holds the queue's gate (a
    /// region freed there returned its last page) or captures.
    fn release_view(&self, view: &Arc<LendableView>, done: ReleasedPages<PhysicalPage>) {
        view.release_later(done);
    }
}

/// Whether state pages may be lent to the RAM cache here, probed once
/// (`PagePool` constructor): the GPU heap covers host memory
/// ([`heap_covers_host`]), so borrowed pages do not compete for a heap
/// smaller than the host, and pages export as dma-bufs the CPU can map
/// (`SupportsExport`). Pages created from then on are exportable.
pub fn lending_supported() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        if !demand_mapping_supported() {
            return false;
        }
        let heap_total = crate::stream::device_memory_raw().map_or(0, |(_, total)| total);
        let supported = heap_covers_host(heap_total as u64, host_total_bytes())
            && crate::lendable::supports_export(&page_prop_of(true));
        if supported {
            EXPORTABLE.store(true, Ordering::Release);
        }
        supported
    })
}

/// barekrnl-mem's page pool on device 0.
pub type StatePool = PagePool<HipStateBackend>;
/// barekrnl-mem's region on device 0.
pub type StateRegion = Region<HipStateBackend>;
/// barekrnl-mem's park of shared pages on device 0.
pub type StatePark = PagePark<HipStateBackend>;

static PARK: OnceLock<Arc<StatePark>> = OnceLock::new();

/// The process's park of shared pages (`PagePark::ForDevice`): `None` where
/// regions are not demand-mapped, or where the cache may not hold device
/// pages ([`lending_supported`]): the cache then copies rows as before.
pub fn state_park() -> Option<Arc<StatePark>> {
    let pool = state_pool()?;
    if !StateLedger::process().lending_enabled() {
        return None;
    }
    Some(PARK.get_or_init(|| PagePark::new(pool)).clone())
}

/// The cache's view of the process's park (barekrnl-mem's [`ParkedRows`]),
/// installed as the shared-rows factory by [`state_pool`]. Its sweep and
/// its release of free pages unmap or release pages, which waits for the
/// device: they run only with no graph capture in the process (the queue
/// of deferred frees' gate) and are skipped on a thread that captures.
struct HipParkedRows(ParkedRows<HipStateBackend>);

impl SharedRows for HipParkedRows {
    fn share(&self, address: usize, bytes: usize) -> Option<barekrnl_mem::SharedRowsView> {
        self.0.share(address, bytes)
    }

    fn contains(&self, address: usize) -> bool {
        self.0.contains(address)
    }

    fn sweep(&self) {
        // Nothing to unmap: no gate.
        if self.0.park().stats().stale == 0 {
            return;
        }
        let Ok(_exclusive) = crate::deferred::exclusive("park sweep") else {
            return;
        };
        self.0.sweep();
    }

    fn free_pages(&self) -> usize {
        self.0.free_pages()
    }

    fn release_free(&self, bytes: usize) -> usize {
        let Ok(_exclusive) = crate::deferred::exclusive("state page release") else {
            return 0;
        };
        self.0.release_free(bytes)
    }

    fn settle_remaps(&self) -> bool {
        self.0.settle_remaps()
    }
}

/// The shared-rows factory (`CreateParkedRows`).
fn parked_rows() -> Option<Arc<dyn SharedRows>> {
    let park = state_park()?;
    Some(Arc::new(HipParkedRows(ParkedRows::new(park))))
}

static DEMAND_MAPPING: AtomicBool = AtomicBool::new(false);

/// Lets regions take pages as rows are written where the device supports
/// it, from now on. Off by default: regions allocate their whole size.
pub fn enable_demand_mapping() {
    DEMAND_MAPPING.store(true, Ordering::Release);
}

/// The process's backend: created once, kept for the process.
pub fn state_backend() -> Result<Arc<HipStateBackend>, HipError> {
    static BACKEND: Mutex<Option<Arc<HipStateBackend>>> = Mutex::new(None);
    let mut backend = BACKEND.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(backend) = backend.as_ref() {
        return Ok(backend.clone());
    }
    let created = Arc::new(HipStateBackend::new()?);
    *backend = Some(created.clone());
    Ok(created)
}

static POOL: OnceLock<Option<Arc<StatePool>>> = OnceLock::new();

/// The process's page pool, or `None` while demand mapping is off or where
/// the device has no virtual memory management (`PagePool::ForDevice`).
/// Pools live for the process; their threads stop at exit, before the HIP
/// runtime's teardown.
pub fn state_pool() -> Option<Arc<StatePool>> {
    if !DEMAND_MAPPING.load(Ordering::Acquire) {
        return None;
    }
    POOL.get_or_init(|| {
        if !demand_mapping_supported() {
            return None;
        }
        let backend = state_backend().ok()?;
        // Before the pool's first page: lent pages must be exportable.
        let lending = lending_supported();
        let pool = PagePool::new(
            backend,
            Box::new(can_create_pages_without_reclaim),
            Box::new(host_available_bytes),
            background_floor_bytes(host_total_bytes()),
            Some(Box::new(host_refaulted_file_bytes)),
        )
        .ok()?;
        // Only now may the RAM cache borrow outstanding state, and keep the
        // session pages of its checkpoints instead of copies.
        if lending {
            StateLedger::process().enable_lending();
            set_shared_rows_factory(Some(parked_rows));
        }
        install_remap_drain();
        // SAFETY: registers a function without arguments that only stops
        // the pool thread. Registered after the HIP runtime initialised
        // (demand_mapping_supported), so it runs before the runtime's
        // teardown.
        unsafe {
            libc::atexit(stop_pool_at_exit);
        }
        Some(pool)
    })
    .clone()
}

/// Whether state regions take pages as rows are written (`DemandMapped`).
pub fn demand_mapped() -> bool {
    state_pool().is_some()
}

/// Lets the remap barrier wait for the whole device (`hipDeviceSynchronize`)
/// and flush its translations ([`flush_translations`]) before a remapped
/// address is used; set for the process by the page pool and by the remap
/// probes.
pub fn install_remap_drain() {
    RemapBarrier::set_device_drain(Some(drain_device));
    RemapBarrier::set_translation_flush(Some(flush_translations));
}

/// Waits for all of the device's work, with no graph capture running in the
/// process: a device synchronisation during another thread's capture
/// invalidates that capture (the deferred queue's gate keeps new captures
/// from starting meanwhile and waits for running ones). False, waiting for
/// nothing, on a thread that captures itself: the settle that asked then
/// settles nothing, and the next settle outside a capture does the work
/// ([`RemapBarrier::settle`]).
pub(crate) fn drain_device() -> bool {
    let Ok(_exclusive) = crate::deferred::exclusive("remap device drain") else {
        return false;
    };
    // SAFETY: no arguments; waits for the device's work. No stream of the
    // process captures (the gate), so the synchronisation invalidates no
    // capture.
    unsafe {
        let _ = sys::hipDeviceSynchronize();
    }
    true
}

/// A block the HIP runtime takes from the kernel driver itself rather than
/// from its sub-allocator: 64 KiB blocks do not reach the driver and flush
/// nothing (measured on gfx1151, ROCm 10.1).
const FLUSH_BLOCK_BYTES: usize = 4 << 20;

/// The block the previous [`flush_translations`] allocated, which the next
/// one frees; 0 for none.
static FLUSH_BLOCK: Mutex<usize> = Mutex::new(0);

/// Makes the device drop the address translations it cached for this
/// process: the KFD ioctls behind `hipFree` and behind `hipMalloc` of a
/// [`FLUSH_BLOCK_BYTES`] block each flush the process's GPU TLB, whatever
/// other processes run (`FlushTranslations`, gufo-org/gufo#1429). It frees
/// the block the previous call allocated, then allocates the next one, so a
/// flush does not depend on memory being free at that moment; the process
/// keeps one block.
///
/// `hipMemUnmap` alone does not: the in-tree amdgpu driver updates compute
/// page tables with the CPU where the GPU sees all of its memory (this APU),
/// and before Linux commit 566ed98e48be ("drm/amdgpu: fix TLB invalidation
/// fence handling v4") that path invalidates no TLB (ROCm/TheRock#8744,
/// ROCm/rocm-systems#11693). The cached translations then go only when the
/// device idles, which never happens while another process keeps it busy.
/// Measured on gfx1151 (Linux 7.0, ROCm 10.1), 100 remaps of 9 pages each:
/// with this flush every address reached its new page at once, quiet or
/// beside another process running kernels back to back (0.2 ms); with
/// `hipDeviceSynchronize` and 400 us of idle time 100 of 100 quiet but 20 of
/// 100 beside that process, the other 80 still old after 200 ms.
///
/// Runs with no capture in the process (`hipFree` synchronises the device).
/// False when nothing was flushed: this thread is capturing, or the held
/// block could not be freed (it stays held and nothing is allocated), or
/// none was held and none could be allocated. True does not prove the
/// flush, which depends on how the runtime serves the block; the remap
/// probes check it.
pub fn flush_translations() -> bool {
    let Ok(_exclusive) = crate::deferred::exclusive("remap translation flush") else {
        return false;
    };
    let mut held = FLUSH_BLOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let mut flushed = false;
    if *held != 0 {
        // SAFETY: allocated by an earlier call through hipMalloc, used by
        // nothing, freed once (cleared below on success); no capture runs
        // (exclusive).
        flushed = unsafe { sys::hipFree(*held as *mut c_void) } == sys::HIP_SUCCESS;
        // A block that could not be freed stays held: no second one.
        if flushed {
            *held = 0;
        }
    }
    if *held == 0 {
        // Allocating flushes as well, and gives the next flush its block.
        let mut block = std::ptr::null_mut::<c_void>();
        // SAFETY: valid out-pointer; the block is only ever freed above.
        if unsafe { sys::hipMalloc(&mut block, FLUSH_BLOCK_BYTES) } == sys::HIP_SUCCESS {
            *held = block as usize;
            flushed = true;
        }
    }
    // SAFETY: no arguments; clears a failed call's error.
    unsafe {
        let _ = sys::hipGetLastError();
    }
    flushed
}

extern "C" fn stop_pool_at_exit() {
    if let Some(Some(pool)) = POOL.get() {
        pool.stop();
    }
}

/// A state region of `shape` (`Region::Create`): demand-mapped from the
/// process's pool where there is one, else its whole size on `home`, zeroed
/// and finished before it returns. With `account`, the region's pages are
/// charged to that session, its rows `tokens_per_row` tokens each.
pub fn create_state_region(
    home: &Stream,
    shape: RegionShape,
    account: Option<&Arc<StateAccount>>,
    tokens_per_row: usize,
) -> Result<Arc<StateRegion>, RegionError> {
    let backend = state_backend().map_err(|_| RegionError::AllocationFailed)?;
    Region::create(
        state_pool().as_ref(),
        &backend,
        home,
        shape,
        account,
        tokens_per_row,
    )
}

/// The memory of one session's declared state ([`StateDeclaration`],
/// Gufo's `SessionState`), all of `home`: [`StateKind::Context`] buffers are
/// regions charged to the session's account, [`StateKind::Whole`] buffers
/// regions backed whole, [`StateKind::Fixed`] buffers zeroed device
/// allocations. Every buffer reads zero and its clear has finished when
/// [`SessionState::create`] returns, so any stream may write it at once
/// (Gufo #1311).
///
/// A model takes each buffer once, typed ([`SessionState::take`]). A
/// region's buffer spans the whole declared context, but only the rows its
/// region backed have pages: the model backs rows through
/// [`DeviceBuffer::state_region`] before any launch writes or reads them,
/// and a read past them faults the device. The region goes with the
/// buffer, once no captured graph holds it any more and the device has
/// finished its work.
pub struct SessionState {
    account: Option<Arc<StateAccount>>,
    buffers: Vec<Option<DeviceBuffer<u8>>>,
    allocated_bytes: usize,
}

impl std::fmt::Debug for SessionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionState")
            .field("buffers", &self.buffers.len())
            .field("allocated_bytes", &self.allocated_bytes)
            .finish_non_exhaustive()
    }
}

impl SessionState {
    /// Every buffer of `declaration`, its regions from the process's pool
    /// ([`state_pool`]). The session has an account when it declares a
    /// context buffer and is `charged`.
    pub fn create(
        home: &Stream,
        declaration: &StateDeclaration,
        charged: bool,
    ) -> Result<Self, RegionError> {
        Self::create_in(state_pool().as_ref(), home, declaration, charged)
    }

    /// [`SessionState::create`] with the regions from `pool`, or allocated
    /// whole without one.
    pub fn create_in(
        pool: Option<&Arc<StatePool>>,
        home: &Stream,
        declaration: &StateDeclaration,
        charged: bool,
    ) -> Result<Self, RegionError> {
        let backend = state_backend().map_err(|_| RegionError::AllocationFailed)?;
        let account = (charged && declaration.has_context())
            .then(|| Arc::new(StateAccount::new(declaration.margin_tokens())));
        let mut buffers = Vec::with_capacity(declaration.buffers().len());
        let mut allocated_bytes = 0usize;
        let mut cleared = false;
        for buffer in declaration.buffers() {
            let memory = if buffer.kind == StateKind::Fixed {
                let bytes = buffer.shape.row_bytes;
                let mut fixed = home
                    .alloc_persistent::<u8>(bytes)
                    .map_err(|_| RegionError::AllocationFailed)?;
                home.fill_bytes(fixed.as_mut_slice(), 0)
                    .map_err(|_| RegionError::ClearFailed)?;
                cleared = true;
                allocated_bytes = allocated_bytes.saturating_add(bytes);
                fixed
            } else {
                let context = buffer.kind == StateKind::Context;
                let region = Region::create(
                    pool,
                    &backend,
                    home,
                    buffer.shape,
                    account.as_ref().filter(|_| context),
                    if context { buffer.tokens_per_row } else { 1 },
                )?;
                if !context {
                    region.ensure(buffer.shape.rows)?;
                }
                allocated_bytes = allocated_bytes.saturating_add(region.bytes());
                DeviceBuffer::over_region(home.inner(), region)
                    .map_err(|_| RegionError::AllocationFailed)?
            };
            buffers.push(Some(memory));
        }
        // The fixed buffers' clears run on `home`: they land before any
        // other stream may use the buffers.
        if cleared {
            home.synchronize().map_err(|_| RegionError::ClearFailed)?;
        }
        Ok(Self {
            account,
            buffers,
            allocated_bytes,
        })
    }

    /// Buffer `id` as `T` values, once; refused for a buffer taken already,
    /// an id of another declaration, or bytes that are no whole number of
    /// aligned `T`.
    pub fn take<T: DeviceCopy>(&mut self, id: StateBufferId) -> Result<DeviceBuffer<T>, HipError> {
        self.buffers
            .get_mut(id.index())
            .and_then(Option::take)
            .ok_or(HipError::refused("state buffer taken or not declared"))?
            .reinterpret()
    }

    /// Whether every region not taken yet maps pages as rows are written:
    /// false when one could not reserve its addresses and allocated its
    /// whole size instead.
    pub fn demand_mapped(&self) -> bool {
        self.buffers.iter().flatten().all(|buffer| {
            buffer
                .state_region()
                .is_none_or(|region| region.demand_mapped())
        })
    }

    /// Charges the context regions' pages; `None` without context buffers
    /// or when created uncharged.
    pub fn account(&self) -> Option<&Arc<StateAccount>> {
        self.account.as_ref()
    }

    /// Bytes allocated: each region's size and each fixed buffer's bytes,
    /// as [`StateDeclaration::bytes`] counts them without demand mapping.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;

    /// A page a run's failed unmap already unmapped counts as unmapped
    /// (Gufo #1531's `PartlyUnmappedRunFreesItsAliases`): the driver
    /// refuses to unmap it again and to tell its access, as for any address
    /// with nothing mapped. An unmap whose check reports another error
    /// stands for that run: the page stays mapped as far as the range
    /// knows, while the driver unmapped it.
    #[test]
    fn a_page_the_driver_unmapped_counts_as_unmapped() {
        if !demand_mapping_supported() {
            return;
        }
        let range = VirtualRange::reserve(2).expect("range");
        for index in 0..2 {
            let page = PhysicalPage::create().expect("page");
            assert!(range.map(index, page).is_ok());
        }
        assert!(range.set_access(0, 2));
        // hipErrorUnknown, after the real unmap.
        crate::fault::inject("hipMemUnmap", 999);
        assert!(range.unmap_page(0).is_none());
        assert_eq!(range.mapped_pages(), 2);
        // The driver's own answers now.
        assert!(range.unmap_page(0).is_some());
        assert!(range.unmap_page(1).is_some());
        assert_eq!(range.mapped_pages(), 0);
    }
}
