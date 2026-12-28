//! The RAM cache's range of state pages that sessions may borrow
//! (`src/mem/lendable.{hpp,cpp}`).

use std::sync::{Arc, PoisonError, RwLock};

/// Appends up to `pages` page indices the owner gave up, evicting what they
/// held if it must, and returns how many it appended. The owner must not
/// use them until they are restored (`LendableRange::Select`).
pub type SelectPages = Arc<dyn Fn(usize, &mut Vec<usize>) -> usize + Send + Sync>;

/// A lent page is back, still mapped, holding a session's old bytes
/// (`LendableRange::Restore`).
pub type RestorePage = Arc<dyn Fn(usize) + Send + Sync>;

/// What [`LendableRange::decommit`] did with the pages passed in: pages
/// given back to the driver, and pages it could not unmap and retired.
/// Retired pages have no CPU view any more and must never be used or
/// committed again. Every other page passed in stays committed.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Decommitted {
    pub released: Vec<usize>,
    pub retired: Vec<usize>,
}

/// A fixed range of whole state pages that RAM-cache payloads live in
/// (`LendableRange`). The CPU and the GPU use the same address, and pages
/// are committed as the cache grows. When a session needs a page and the
/// host is at its floor, the state pool asks the owner for pages it no
/// longer uses and maps them into the session as they are: a map, never an
/// unmap or a new page, so reclaiming the cache costs no device drain and no
/// compaction. A lent page stays mapped here, unused, until it comes back.
///
/// The device backend implements it and hands the cache its memory views;
/// this trait is the bookkeeping the cache's backing pool drives.
pub trait LendableRange: Send + Sync {
    /// The range's first byte, the same address for the CPU and the GPU.
    fn address(&self) -> usize;

    fn bytes(&self) -> usize;

    fn page_bytes(&self) -> usize;

    /// Backs pages `[first, first + count)`. New pages come from free host
    /// memory above the floor, or, with `may_reclaim` (while loading, before
    /// serving: a compaction stall then costs nothing), from MemAvailable.
    /// False leaves the rest unbacked: the host is near its floor, or the
    /// driver refused.
    fn commit(&self, first: usize, count: usize, may_reclaim: bool) -> bool;

    /// Nothing is lent until the owner is set. No lock is held while the
    /// functions run, and a call may still be in progress after clearing,
    /// so they must stay safe on their own (hold weak references). Lent
    /// pages stay with the sessions that map them.
    fn set_owner(&self, select: SelectPages, restore: RestorePage);

    fn clear_owner(&self);

    /// Gives committed pages back to the driver, and so to the host;
    /// [`LendableRange::commit`] can back released pages again. The owner
    /// must not use them meanwhile. Unmapping waits until no GPU work is in
    /// flight, so call it only while the device is idle: beside running
    /// work it waited 0.05-15 s per page.
    fn decommit(&self, pages: &[usize]) -> Decommitted;
}

/// Creates a range of at least the given bytes, or `None` when pages cannot
/// be lent here (`LendableRangeFactory`).
pub type LendableRangeFactory = fn(usize) -> Option<Arc<dyn LendableRange>>;

static FACTORY: RwLock<Option<LendableRangeFactory>> = RwLock::new(None);

/// Installed by the state backend for the process; `None` without one
/// (`SetLendableRangeFactory`).
pub fn set_lendable_range_factory(factory: Option<LendableRangeFactory>) {
    *FACTORY.write().unwrap_or_else(PoisonError::into_inner) = factory;
}

/// A range of at least `bytes`, or `None` when pages cannot be lent here
/// (no backend, no virtual memory management, or no CPU view of device
/// pages) (`CreateLendableRange`).
pub fn create_lendable_range(bytes: usize) -> Option<Arc<dyn LendableRange>> {
    let create = *FACTORY.read().unwrap_or_else(PoisonError::into_inner);
    create.and_then(|create| create(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A range that commits every page and lends none.
    struct FakeRange {
        bytes: usize,
    }

    impl LendableRange for FakeRange {
        fn address(&self) -> usize {
            0x1000_0000
        }

        fn bytes(&self) -> usize {
            self.bytes
        }

        fn page_bytes(&self) -> usize {
            crate::PAGE_BYTES
        }

        fn commit(&self, _first: usize, _count: usize, _may_reclaim: bool) -> bool {
            true
        }

        fn set_owner(&self, _select: SelectPages, _restore: RestorePage) {}

        fn clear_owner(&self) {}

        fn decommit(&self, pages: &[usize]) -> Decommitted {
            Decommitted { released: pages.to_vec(), retired: Vec::new() }
        }
    }

    fn fake(bytes: usize) -> Option<Arc<dyn LendableRange>> {
        Some(Arc::new(FakeRange { bytes: crate::round_up_to_page(bytes) }))
    }

    #[test]
    fn factory_creates_ranges_once_installed() {
        assert!(create_lendable_range(1 << 20).is_none(), "no backend, no range");
        set_lendable_range_factory(Some(fake));
        let range = create_lendable_range(3 << 20).expect("installed factory");
        assert_eq!(range.bytes(), 2 * crate::PAGE_BYTES);
        assert_eq!(range.decommit(&[1]).released, [1]);
        set_lendable_range_factory(None);
        assert!(create_lendable_range(1 << 20).is_none());
    }
}
