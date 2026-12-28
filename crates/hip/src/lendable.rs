//! The RAM cache's state pages: device pages the CPU maps at their device
//! address (Gufo's `src/core/hip/state_lendable_range.cpp` and the
//! `MapDeviceFileAt`, `IsAddressRangeReserved` and `UnmapDeviceFileAt` of
//! `src/core/platform/pages_posix.cpp`). barekrnl-mem's
//! [`LendingRange`](barekrnl_mem::LendingRange) decides which pages are
//! committed and lent; this module holds the view behind it
//! ([`LendableView`]) and the cache memory over it.
//!
//! The device runtime reserves every device address range for the CPU too
//! (an inaccessible mapping at the same address). A view maps each page for
//! the device (`hipMemMap`), exports it as a dma-buf and maps that for the
//! CPU over the runtime's reservation (`mmap` with `MAP_FIXED`), so one
//! pointer serves host copies, kernels and transfers. Upstream measured CPU
//! reads at 28 GB/s and writes at 26 GB/s, device copies at 107 GB/s.
//!
//! The view is what keeps host references sound: the host reads or writes
//! a page only under an access ([`LendableView::access`]) that requires the
//! page to be mapped here and not lent, and a page is lent to a session (the
//! device then writes it through the session's region) only while no access
//! uses it. Pages are unmapped only with no graph capture running: when the
//! cache gives a free page back under host pressure
//! ([`LendableView::decommit`], Gufo #1275) and when the range ends, through
//! the queue of deferred frees. A decommitted address takes a new page when
//! the cache grows again, and barekrnl-mem's range notes the remap, so the cache
//! runs the remap barrier before the device writes there. An address whose
//! mapping failed after it was made keeps its page for good, and the view
//! never gives its addresses back.

use std::ffi::c_void;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use barekrnl_mem::{PAGE_BYTES, ReleasedPages, ViewDecommit, ViewMapError};

use crate::error::{HipError, check};
use crate::sys;
use crate::vmm::PhysicalPage;

enum Slot {
    /// The address never had a page.
    Never,
    /// A mapper claimed the address; nothing else touches it meanwhile.
    Mapping,
    /// Mapped for the device and the CPU.
    Mapped(PhysicalPage),
    /// Mapped here and lent to a region: no host access until taken back.
    Lent(PhysicalPage),
    /// Mapped for the device without a CPU view (a mapping failed after
    /// `hipMemMap`, or a decommit could not unmap it): kept for good, never
    /// used, never released.
    Retained(PhysicalPage),
    /// The address lost its page (a decommit, or the range's end): the
    /// device may reach the old page through it until the remap barrier.
    Unmapped,
}

/// Host and transfer accesses to byte ranges of a view: reads share, writes
/// are exclusive. Only the cache memory registers them (feature `cache`).
#[derive(Default)]
#[allow(dead_code)]
struct Accesses {
    list: Vec<(usize, usize, bool, u64)>,
    next: u64,
}

struct Inner {
    slots: Vec<Slot>,
    accesses: Accesses,
}

/// A reserved device address range whose pages the device and the CPU map
/// at the same address.
pub struct LendableView {
    base: NonNull<c_void>,
    pages: usize,
    inner: Mutex<Inner>,
}

// SAFETY: `base` is an address range this view reserved; the mappings
// behind it change only under `inner`, and the host dereferences them only
// under an access registered there.
unsafe impl Send for LendableView {}
// SAFETY: as above.
unsafe impl Sync for LendableView {}

impl std::fmt::Debug for LendableView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LendableView")
            .field("address", &self.address())
            .field("pages", &self.pages)
            .finish_non_exhaustive()
    }
}

fn base_page_size() -> usize {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(page)
        .ok()
        .filter(|&page| page > 0)
        .unwrap_or(4096)
}

/// Exports `page` as a dma-buf file descriptor the caller owns.
fn export(page: &PhysicalPage) -> Result<OwnedFd, HipError> {
    let mut fd: libc::c_int = -1;
    // SAFETY: with the POSIX handle type the export writes one `int`, here
    // `fd`; the page is a live handle created exportable.
    let status = unsafe {
        sys::hipMemExportToShareableHandle(
            (&raw mut fd).cast(),
            page.raw(),
            sys::HIP_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
            0,
        )
    };
    check(status, "hipMemExportToShareableHandle")?;
    if fd < 0 {
        return Err(HipError::refused("export returned no file descriptor"));
    }
    // SAFETY: the export created this descriptor for the caller; nothing
    // else owns or closes it.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Whether pages of `prop` export as file descriptors (`SupportsExport`):
/// one page created, exported and released. The driver may refuse.
pub(crate) fn supports_export(prop: &sys::HipMemAllocationProp) -> bool {
    PhysicalPage::create_with(prop)
        .ok()
        .is_some_and(|page| export(&page).is_ok())
}

impl LendableView {
    /// Reserves `pages` pages of device addresses, or `None` when the runtime
    /// did not reserve the same range for the CPU (`IsAddressRangeReserved`):
    /// a fixed CPU mapping must never replace anything else.
    pub(crate) fn reserve(pages: usize) -> Option<Arc<Self>> {
        let bytes = pages.checked_mul(PAGE_BYTES).filter(|&bytes| bytes != 0)?;
        let mut base = std::ptr::null_mut();
        // SAFETY: a valid out-pointer; no fixed address is requested.
        let status = unsafe {
            sys::hipMemAddressReserve(&mut base, bytes, PAGE_BYTES, std::ptr::null_mut(), 0)
        };
        check(status, "hipMemAddressReserve").ok()?;
        let base = NonNull::new(base)?;
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        if !barekrnl_mem::maps_cover(&maps, base.as_ptr() as usize, bytes) {
            // SAFETY: the reservation made above; nothing was ever mapped in
            // it, so no translation of it exists.
            unsafe {
                let _ = sys::hipMemAddressFree(base.as_ptr(), bytes);
            }
            return None;
        }
        Some(Arc::new(Self {
            base,
            pages,
            inner: Mutex::new(Inner {
                slots: (0..pages).map(|_| Slot::Never).collect(),
                accesses: Accesses::default(),
            }),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The address of the first byte, for the device and the CPU.
    pub fn address(&self) -> usize {
        self.base.as_ptr() as usize
    }

    pub fn bytes(&self) -> usize {
        self.pages * PAGE_BYTES
    }

    fn page_address(&self, index: usize) -> *mut c_void {
        self.base.as_ptr().wrapping_byte_add(index * PAGE_BYTES)
    }

    /// Maps `page` at `index` for the device, then for the CPU, and faults
    /// the CPU side in. Only a page no range or view maps (its only handle)
    /// at an address that never had one or whose page a decommit gave back
    /// (the caller runs the remap barrier before the device uses it). A
    /// failure after `hipMemMap` keeps the page there for good: unmapping
    /// would wait for the device beside running work and captures.
    pub(crate) fn map(
        &self,
        index: usize,
        page: PhysicalPage,
    ) -> Result<(), ViewMapError<PhysicalPage>> {
        if !page.unique() {
            return Err(ViewMapError::Unusable(page));
        }
        // What the slot was: it returns there when nothing gets mapped.
        let had = {
            let mut inner = self.lock();
            match inner.slots.get_mut(index) {
                Some(slot @ (Slot::Never | Slot::Unmapped)) => {
                    std::mem::replace(slot, Slot::Mapping)
                }
                _ => return Err(ViewMapError::Unusable(page)),
            }
        };
        let address = self.page_address(index);
        // SAFETY: page `index` lies inside this reservation and has no
        // mapping (claimed by this thread, so no other thread maps it); the
        // page is a live handle. Where the address had a page, the device
        // may reach the old one until the remap barrier, which the caller
        // runs before the device uses the address.
        let status = unsafe { sys::hipMemMap(address, PAGE_BYTES, 0, page.raw(), 0) };
        if check(status, "hipMemMap").is_err() {
            self.lock().slots[index] = had;
            return Err(ViewMapError::Refused(page));
        }
        let desc = crate::vmm::access();
        // SAFETY: the page just mapped at `address`; one descriptor.
        let status = unsafe { sys::hipMemSetAccess(address, PAGE_BYTES, &desc, 1) };
        let viewed = check(status, "hipMemSetAccess")
            .and_then(|()| export(&page))
            .and_then(|fd| map_cpu_view(address, fd));
        let mut inner = self.lock();
        match viewed {
            Ok(()) => {
                inner.slots[index] = Slot::Mapped(page);
                Ok(())
            }
            Err(_) => {
                inner.slots[index] = Slot::Retained(page);
                Err(ViewMapError::Retained)
            }
        }
    }

    /// A second handle of the page at `index` for a region; the index is
    /// lent from now on. `None` unless it is mapped, not lent, and no access
    /// uses it.
    pub(crate) fn lend(&self, index: usize) -> Option<PhysicalPage> {
        let mut inner = self.lock();
        let start = index.checked_mul(PAGE_BYTES)?;
        if inner.accesses.overlaps(start, start + PAGE_BYTES) {
            return None;
        }
        let slot = inner.slots.get_mut(index)?;
        if !matches!(slot, Slot::Mapped(_)) {
            return None;
        }
        let Slot::Mapped(page) = std::mem::replace(slot, Slot::Unmapped) else {
            return None;
        };
        let lent = page.share();
        *slot = Slot::Lent(page);
        Some(lent)
    }

    /// The page lent from `index` is back, mapped by no region any more.
    pub(crate) fn take_back(&self, index: usize, page: PhysicalPage) -> Result<(), PhysicalPage> {
        let mut inner = self.lock();
        let Some(slot) = inner.slots.get_mut(index) else {
            return Err(page);
        };
        if !matches!(slot, Slot::Lent(own) if own.same(&page)) {
            return Err(page);
        }
        if let Slot::Lent(own) = std::mem::replace(slot, Slot::Unmapped) {
            *slot = Slot::Mapped(own);
        }
        // The region's handle goes; this view's handle keeps the page.
        drop(page);
        Ok(())
    }

    /// Unmaps every page through the queue of deferred frees, after a
    /// device synchronisation and with no graph capture running, and hands
    /// the pages not lent to `done` (`release_view`). Never waits here: the
    /// range may end on a thread that holds the queue's gate or captures.
    pub(crate) fn release_later(self: &Arc<Self>, done: ReleasedPages<PhysicalPage>) {
        let view = self.clone();
        crate::deferred::defer(crate::deferred::Deferred::Release(Box::new(move || {
            done(view.release_now());
        })));
    }

    /// Gives back the pages at `indices` (`Decommit`), one result per index
    /// in order: a page mapped here, not lent, and free of accesses loses
    /// its CPU view, then its device mapping, and comes back for the caller
    /// to release; anything else is kept. Waits until no graph capture runs
    /// and keeps captures from starting meanwhile (the queue of deferred
    /// frees' gate): an unmap waits for the device's work in flight. A
    /// failed device unmap gets its CPU view back; without one the page
    /// stays mapped for the device for good (retired). Refused, keeping
    /// everything, on a thread that captures.
    pub(crate) fn decommit(&self, indices: &[usize]) -> Vec<ViewDecommit<PhysicalPage>> {
        let Ok(_exclusive) = crate::deferred::exclusive("state page decommit") else {
            return indices.iter().map(|_| ViewDecommit::Kept).collect();
        };
        let mut inner = self.lock();
        indices
            .iter()
            .map(|&index| self.decommit_one(&mut inner, index))
            .collect()
    }

    fn decommit_one(&self, inner: &mut Inner, index: usize) -> ViewDecommit<PhysicalPage> {
        if index >= self.pages {
            return ViewDecommit::Kept;
        }
        let start = index * PAGE_BYTES;
        if inner.accesses.overlaps(start, start + PAGE_BYTES) {
            return ViewDecommit::Kept;
        }
        let page = match std::mem::replace(&mut inner.slots[index], Slot::Unmapped) {
            Slot::Mapped(page) => page,
            other => {
                inner.slots[index] = other;
                return ViewDecommit::Kept;
            }
        };
        let address = self.page_address(index);
        // The CPU view first, then the device mapping: the page's memory goes
        // back to the driver only once both are gone.
        unmap_cpu_view(address);
        // SAFETY: the page mapped at `address`, not lent (no region maps
        // it); no access uses it and none, and no lend, can start (the
        // view's lock); no graph capture runs (the gate); HIP waits for the
        // device's work in flight first. The device may reach the old page
        // through this address until the remap barrier: nothing uses the
        // address until a new page is mapped here, and the cache settles
        // before its first device write there (barekrnl-mem's range notes the
        // remap).
        let status = unsafe { sys::hipMemUnmap(address, PAGE_BYTES) };
        if check(status, "hipMemUnmap").is_ok() {
            return ViewDecommit::Released(page);
        }
        // Still mapped for the device: the CPU view back, or the page stays
        // for good, unused.
        match export(&page).and_then(|fd| map_cpu_view(address, fd)) {
            Ok(()) => {
                inner.slots[index] = Slot::Mapped(page);
                ViewDecommit::Kept
            }
            Err(_) => {
                inner.slots[index] = Slot::Retained(page);
                ViewDecommit::Retired
            }
        }
    }

    /// Unmaps every page, the CPU view first, and returns the pages not
    /// lent; lent pages stay with their regions. Only from the queue of
    /// deferred frees (under its gate: the device was synchronised and no
    /// capture runs). A view an access still uses keeps everything mapped.
    fn release_now(&self) -> Vec<PhysicalPage> {
        let mut inner = self.lock();
        if !inner.accesses.list.is_empty() {
            return Vec::new();
        }
        let mut returned = Vec::new();
        for index in 0..self.pages {
            let (page, lent) = match std::mem::replace(&mut inner.slots[index], Slot::Unmapped) {
                Slot::Mapped(page) => (page, false),
                Slot::Lent(page) => (page, true),
                other => {
                    inner.slots[index] = other;
                    continue;
                }
            };
            let address = self.page_address(index);
            unmap_cpu_view(address);
            // SAFETY: the page mapped at `address`; no access uses it
            // (checked above, under the lock) and no lend can start. The
            // device was synchronised and nothing captures (the deferred
            // queue's gate); HIP waits for the device's work first.
            let status = unsafe { sys::hipMemUnmap(address, PAGE_BYTES) };
            if check(status, "hipMemUnmap").is_err() {
                // Still mapped for the device: the handle is never released.
                std::mem::forget(page);
                continue;
            }
            if !lent {
                returned.push(page);
            }
        }
        returned
    }

    /// Registers a host or transfer access of bytes `[offset, offset +
    /// len)`: `None` unless every page they touch is mapped here and not
    /// lent, and no conflicting access is in use.
    #[allow(dead_code)]
    fn access(&self, offset: usize, len: usize, write: bool) -> Option<u64> {
        let end = offset.checked_add(len).filter(|&end| end <= self.bytes())?;
        let mut inner = self.lock();
        let pages = if len == 0 {
            0..0
        } else {
            offset / PAGE_BYTES..end.div_ceil(PAGE_BYTES)
        };
        if !inner.slots[pages]
            .iter()
            .all(|slot| matches!(slot, Slot::Mapped(_)))
        {
            return None;
        }
        inner.accesses.acquire(offset, end, write)
    }

    #[allow(dead_code)]
    fn release_access(&self, id: u64) {
        self.lock().accesses.release(id);
    }
}

impl Accesses {
    fn overlaps(&self, start: usize, end: usize) -> bool {
        self.list.iter().any(|&(s, e, _, _)| s < end && start < e)
    }

    #[allow(dead_code)]
    fn acquire(&mut self, start: usize, end: usize, write: bool) -> Option<u64> {
        let conflict = self
            .list
            .iter()
            .any(|&(s, e, w, _)| s < end && start < e && (w || write));
        if conflict {
            return None;
        }
        self.next += 1;
        self.list.push((start, end, write, self.next));
        Some(self.next)
    }

    #[allow(dead_code)]
    fn release(&mut self, id: u64) {
        self.list.retain(|&(_, _, _, access)| access != id);
    }
}

impl Drop for LendableView {
    fn drop(&mut self) {
        // Pages still mapped here (a refused release) stay mapped for the
        // process: their handles are never released. The addresses stay
        // reserved, so nothing else is ever mapped there.
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        for slot in inner.slots.drain(..) {
            if let Slot::Mapped(page) | Slot::Lent(page) | Slot::Retained(page) = slot {
                std::mem::forget(page);
            }
        }
    }
}

/// Maps the dma-buf `fd` of one page read-write at `address` over the
/// runtime's reservation, closes it, and faults the page in for reads and
/// writes (`MapDeviceFileAt`): the driver fills the page table on fault, a
/// few pages at a time, and `MAP_POPULATE` does not apply. Upstream: on 128
/// MiB the first CPU read took 13.3 ms instead of 5.1 ms and the first write
/// 6.7 ms instead of 2.3 ms; rewriting one byte per page with itself costs
/// about 5 ms per 128 MiB.
fn map_cpu_view(address: *mut c_void, fd: OwnedFd) -> Result<(), HipError> {
    // SAFETY: `address` is a page of a view's reservation that the runtime
    // also reserved for the CPU (an anonymous inaccessible mapping, checked
    // when the view was reserved, or the one a decommit put back); the view
    // owns the range exclusively and has claimed this page, so the fixed
    // mapping replaces only that reservation and no reference to memory
    // there exists.
    let mapped = unsafe {
        libc::mmap(
            address,
            PAGE_BYTES,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd.as_raw_fd(),
            0,
        )
    };
    drop(fd);
    if mapped != address {
        restore_cpu_reservation(address);
        return Err(HipError::refused("mmap of a state page failed"));
    }
    let page = base_page_size();
    for offset in (0..PAGE_BYTES).step_by(page) {
        // SAFETY: inside the read-write mapping just created; volatile
        // accesses make no reference. No host access reaches the page
        // before the slot is published as mapped, and no device work writes
        // it: the page had no other handle (`map`), so no range or view maps
        // it, and a region that mapped it before unmapped it, which returns
        // only after the device's work on it finished.
        unsafe {
            let byte = address.cast::<u8>().add(offset);
            byte.write_volatile(byte.read_volatile());
        }
    }
    Ok(())
}

/// After a failed fixed mapping at `address`: maps an inaccessible
/// reservation there again where the failure left a hole, never over
/// anything (`MAP_FIXED_NOREPLACE`, Linux 4.17+): Linux may have removed
/// the runtime's reservation before the new mapping failed, and a hole
/// inside the device's address range could take an unrelated CPU mapping.
/// Where the reservation is still there the call fails with `EEXIST`, as
/// wanted; a range only partly left is not repaired (it fails as well).
fn restore_cpu_reservation(address: *mut c_void) {
    // SAFETY: an anonymous inaccessible mapping that replaces nothing
    // (`MAP_FIXED_NOREPLACE`); it covers only this view's own page.
    let restored = unsafe {
        libc::mmap(
            address,
            PAGE_BYTES,
            libc::PROT_NONE,
            libc::MAP_PRIVATE
                | libc::MAP_ANONYMOUS
                | libc::MAP_FIXED_NOREPLACE
                | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    // A kernel without the flag treats the address as a hint: undo a
    // mapping placed elsewhere.
    if restored != libc::MAP_FAILED && restored != address {
        // SAFETY: the mapping just created above, which nothing references.
        unsafe {
            libc::munmap(restored, PAGE_BYTES);
        }
    }
}

/// Replaces the CPU view of the page at `address` with an inaccessible
/// reservation, as the device runtime left the range (`UnmapDeviceFileAt`).
/// `MAP_FIXED`: it replaces the view's own dma-buf mapping.
fn unmap_cpu_view(address: *mut c_void) {
    // SAFETY: `address` is a page of a view's reservation mapped by this
    // view, under its lock with no access to the page in use, so no
    // reference to it exists; the anonymous inaccessible mapping replaces
    // only that page.
    unsafe {
        libc::mmap(
            address,
            PAGE_BYTES,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED | libc::MAP_NORESERVE,
            -1,
            0,
        );
    }
}
