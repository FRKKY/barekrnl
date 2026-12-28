//! Gufo's demand-mapped state memory (`src/mem`, v0.36.0) in Rust: the
//! bookkeeping, without HIP.
//!
//! Sessions reserve their whole context as device addresses, but only the
//! rows they write take 2 MiB pages. The [`StateLedger`] counts what regions
//! promised, mapped and pooled, so every budget sized from free memory can
//! subtract the promise not committed yet ([`less_outstanding`]); the host
//! floors ([`host_free_floor_bytes`], [`can_create_pages_without_reclaim`])
//! say when a page may be made without reclaim and compaction. A model
//! declares its session state ([`StateDeclaration`]); a [`StateAccount`]
//! charges one session's pages, under the promise cap that [`fit_sessions`]
//! sets when more sessions are configured than fit, and a
//! [`StateReservation`] holds a request's budget before it lands on a
//! session. The [`RemapBarrier`] says when a device address that lost its
//! mapping may be mapped and used again.
//!
//! A [`Region`] is one buffer of session state at a fixed address whose
//! pages a [`PagePool`] maps as rows are written, or its whole allocation
//! where state is not demand-mapped. The device calls behind them are a
//! [`StateBackend`] (barekrnl-hip implements it), which also installs the
//! barrier's device drain. A [`LendingRange`] holds the RAM cache's payloads
//! in pool pages that the device and the CPU map at one address (the
//! backend's [`LendBackend`] view) and lends them to regions when the host
//! is at its floor ([`PageLender`]). A checkpoint keeps the session pages
//! its rows live in instead of a copy ([`SharedPage`], mapped a second time
//! in the [`PagePark`]; [`ParkedRows`] is the cache's view of it), a restore
//! maps them back into a session ([`RestorePlan`]), and a session that
//! writes shared rows takes a page of its own first
//! ([`Region::prepare_write`]). Pitched copies over a region
//! stay inside its pages ([`page_pieces`]). A [`ScratchArena`] holds pass
//! scratch whose wide rows take pages only while a wide pass runs. This crate
//! holds no `unsafe` code and no device calls.

#![forbid(unsafe_code)]

pub mod account;
pub mod address_space;
pub mod backend;
pub mod ledger;
pub mod lendable;
pub mod lending;
pub mod page_pool;
pub mod page_split;
pub mod region;
pub mod remap_barrier;
pub mod scratch_arena;
pub mod shared_page;
pub mod shared_rows;
pub mod state_declaration;

pub use account::{
    FitKind, RegionShape, SessionFit, StateAccount, StateReservation, TrimRows, fit_sessions,
};
pub use backend::{
    LendBackend, PageFixup, ReleasedPages, StateBackend, ViewDecommit, ViewMapError,
};
pub use ledger::{
    DEFAULT_HOST_RESERVE_BYTES, PAGE_BYTES, StateLedger, StateMemoryTotals, background_floor_bytes,
    can_create_pages_without_reclaim, heap_covers_host, host_available_bytes, host_floor_bytes,
    host_free_bytes, host_free_floor_bytes, host_refaulted_file_bytes, host_reserve_bytes,
    host_reserve_configured, host_total_bytes, less_outstanding, parse_buddyinfo_page_blocks,
    parse_meminfo_available, parse_meminfo_free, parse_vmstat_counter, round_up_to_page,
    set_host_reserve_bytes,
};
pub use lendable::{
    Decommitted, LendableRange, LendableRangeFactory, RestorePage, SelectPages,
    create_lendable_range, set_lendable_range_factory,
};
pub use lending::{LendingRange, maps_cover};
pub use page_pool::{
    CopySource, HostAvailable, MayCreate, PageKeep, PageLender, PagePool, PagePoolStats, Refaulted,
};
pub use page_split::{PagePiece, page_pieces};
pub use region::{Region, RegionError};
pub use remap_barrier::{DeviceWorkScope, RemapBarrier, RemapCounts};
pub use scratch_arena::{ScratchArena, ScratchBackend, ScratchError, TransientHold};
pub use shared_page::{PagePark, PageParkStats, ParkedPage, ParkedRows, RestorePlan, SharedPage};
pub use shared_rows::{
    SharedRows, SharedRowsFactory, SharedRowsView, create_shared_rows, set_shared_rows_factory,
};
pub use state_declaration::{
    ShapeError, StateBuffer, StateBufferId, StateBytes, StateDeclaration, StateKind,
};
