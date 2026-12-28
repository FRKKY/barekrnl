//! What the RAM cache needs to keep rows in the session pages that hold them
//! instead of a copy (`src/mem/shared_rows.{hpp,cpp}`).

use std::any::Any;
use std::sync::{Arc, PoisonError, RwLock};

/// Rows a session wrote, kept in their page (C++ the `shared_ptr<const
/// void>` that `SharedRows::Share` returns). The owner holds the page while
/// any clone of the view lives; [`SharedRowsView::address`] is where the
/// cache reads the rows from now on, whatever the session does. That
/// address is readable by the device only.
#[derive(Clone)]
pub struct SharedRowsView {
    address: usize,
    bytes: usize,
    owner: Arc<dyn Any + Send + Sync>,
}

impl std::fmt::Debug for SharedRowsView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedRowsView")
            .field("address", &format_args!("{:#x}", self.address))
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl SharedRowsView {
    /// `bytes` at `address`, kept by `owner`.
    pub fn new(address: usize, bytes: usize, owner: Arc<dyn Any + Send + Sync>) -> Self {
        Self { address, bytes, owner }
    }

    pub fn address(&self) -> usize {
        self.address
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// What holds the page; the backend downcasts it.
    pub fn owner(&self) -> &Arc<dyn Any + Send + Sync> {
        &self.owner
    }
}

/// Shared pages of one device (`SharedRows`). The device backend implements
/// it where pages can be shared.
pub trait SharedRows: Send + Sync {
    /// Keeps the rows at `[address, address + bytes)`, which a session wrote
    /// in a demand-mapped region, in their page, readable by the device at
    /// once: a remap barrier still pending runs first, with the page copies
    /// waiting for it ([`crate::PagePool::settle_barrier`]), so call it on the
    /// thread that runs the model, between its launches. `None` when these
    /// rows cannot be shared (they cross a page, the region does not share
    /// pages, or that barrier failed): the caller copies them.
    fn share(&self, address: usize, bytes: usize) -> Option<SharedRowsView>;

    /// Whether `address` is one [`SharedRows::share`] returned.
    fn contains(&self, address: usize) -> bool;

    /// Releases the addresses of owners that are gone. It waits for the
    /// device: call it on the thread that runs the model, between its
    /// launches, or while idle.
    fn sweep(&self);

    /// Free pages in the state pool, where the pages of dropped owners
    /// return.
    fn free_pages(&self) -> usize;

    /// Gives up to `bytes` of the state pool's free pages to the host and
    /// returns the bytes released. Same thread rule as
    /// [`SharedRows::sweep`].
    fn release_free(&self, bytes: usize) -> usize;

    /// Lets the device reach memory mapped where other memory was unmapped
    /// ([`crate::PagePool::settle_barrier`]); false when it could not. Two
    /// atomic reads when nothing waits.
    fn settle_remaps(&self) -> bool;
}

/// The current device's shared rows, or `None` (`SharedRowsFactory`).
pub type SharedRowsFactory = fn() -> Option<Arc<dyn SharedRows>>;

static FACTORY: RwLock<Option<SharedRowsFactory>> = RwLock::new(None);

/// Installed by the state backend where pages can be shared
/// (`SetSharedRowsFactory`).
pub fn set_shared_rows_factory(factory: Option<SharedRowsFactory>) {
    *FACTORY.write().unwrap_or_else(PoisonError::into_inner) = factory;
}

/// The current device's shared rows; `None` where the cache copies or
/// borrows (`CreateSharedRows`).
pub fn create_shared_rows() -> Option<Arc<dyn SharedRows>> {
    let create = *FACTORY.read().unwrap_or_else(PoisonError::into_inner);
    create.and_then(|create| create())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shares rows that stay within one 2 MiB page.
    struct FakeRows;

    impl SharedRows for FakeRows {
        fn share(&self, address: usize, bytes: usize) -> Option<SharedRowsView> {
            let page = crate::PAGE_BYTES;
            let end = address.checked_add(bytes)?;
            (bytes != 0 && address / page == (end - 1) / page)
                .then(|| SharedRowsView::new(address, bytes, Arc::new(address / page)))
        }

        fn contains(&self, _address: usize) -> bool {
            false
        }

        fn sweep(&self) {}

        fn free_pages(&self) -> usize {
            0
        }

        fn release_free(&self, _bytes: usize) -> usize {
            0
        }

        fn settle_remaps(&self) -> bool {
            true
        }
    }

    fn fake() -> Option<Arc<dyn SharedRows>> {
        Some(Arc::new(FakeRows))
    }

    #[test]
    fn factory_creates_shared_rows_once_installed() {
        assert!(create_shared_rows().is_none(), "no backend: the cache copies");
        set_shared_rows_factory(Some(fake));
        let rows = create_shared_rows().expect("installed factory");
        let view = rows.share(3 << 20, 4096).expect("rows within one page");
        assert_eq!((view.address(), view.bytes()), (3 << 20, 4096));
        assert_eq!(view.owner().downcast_ref::<usize>(), Some(&1));
        assert!(rows.share((4 << 20) - 1, 2).is_none(), "rows across a page");
        set_shared_rows_factory(None);
        assert!(create_shared_rows().is_none());
    }
}
