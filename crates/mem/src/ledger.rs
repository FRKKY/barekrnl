//! The process's account of demand-mapped state and the host's free-memory
//! floors (`src/mem/ledger.{hpp,cpp}`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

/// One physical page of demand-mapped state (`kPageBytes`). A single size
/// keeps the pool free of external fragmentation, and 2 MiB pages read as
/// fast as hipMalloc memory (64 KiB pages lose a third of random-gather
/// bandwidth on gfx1151).
pub const PAGE_BYTES: usize = 2 << 20;

const GIB: u64 = 1 << 30;

/// `bytes` rounded up to whole pages (`RoundUpToPage`); saturates at the
/// last whole page of the address space.
pub const fn round_up_to_page(bytes: usize) -> usize {
    let pages = bytes.div_ceil(PAGE_BYTES);
    if pages > usize::MAX / PAGE_BYTES {
        usize::MAX / PAGE_BYTES * PAGE_BYTES
    } else {
        pages * PAGE_BYTES
    }
}

/// What [`StateLedger::totals`] reports (`StateMemoryTotals`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateMemoryTotals {
    /// Bytes promised to state regions at their full size, at most the
    /// promise cap.
    pub reserved_bytes: usize,
    /// Bytes of those regions backed by physical pages.
    pub mapped_bytes: usize,
    /// Physical pages created ahead of use and not mapped yet.
    pub pooled_bytes: usize,
    /// Promised bytes the host has not committed yet: reserved minus mapped
    /// minus pooled, less what the RAM cache borrowed; never negative.
    pub outstanding_bytes: usize,
    /// RAM-cache pages that are state pool pages, which the cache lends back
    /// to regions on demand.
    pub lendable_bytes: usize,
    /// The part of them beyond the cache's own grant, which only exists
    /// because it borrowed promised but unwritten state; at most the
    /// uncommitted promise.
    pub borrowed_bytes: usize,
}

/// Process-wide account of demand-mapped state (`StateLedger`). Sessions
/// promise their full context when created, but only the rows they write
/// take physical pages. Every budget sized from free memory (the RAM cache
/// grant, admission, deferred scratch) subtracts the outstanding bytes, so
/// it sees the same memory it would have seen with the state committed up
/// front: the pages a session may still grow into are never handed to
/// another owner, and the unwritten rows stay free for the kernel instead.
///
/// The RAM cache is the one exception. Its payloads live in pool pages, and
/// it may grow past its own grant into the promised but unwritten state:
/// when a region needs a page and the host is at its floor, the pool takes a
/// page from the cache (evicting what it held) instead of creating one. The
/// borrowed bytes already stand for that promise, so they are not
/// outstanding a second time: every other budget sees what it saw before.
///
/// Counters are relaxed atomics, as upstream's: each figure is read on its
/// own, and a total may mix moments.
#[derive(Debug)]
pub struct StateLedger {
    reserved: AtomicUsize,
    mapped: AtomicUsize,
    pooled: AtomicUsize,
    lendable: AtomicUsize,
    lender_grant: AtomicUsize,
    cap: AtomicUsize,
    charged: AtomicUsize,
    lending: AtomicBool,
}

impl Default for StateLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl StateLedger {
    /// An empty ledger; the process uses [`StateLedger::process`].
    pub const fn new() -> Self {
        Self {
            reserved: AtomicUsize::new(0),
            mapped: AtomicUsize::new(0),
            pooled: AtomicUsize::new(0),
            lendable: AtomicUsize::new(0),
            lender_grant: AtomicUsize::new(0),
            cap: AtomicUsize::new(0),
            charged: AtomicUsize::new(0),
            lending: AtomicBool::new(false),
        }
    }

    /// The process's ledger (`StateLedger::Process`).
    pub fn process() -> &'static StateLedger {
        static PROCESS: StateLedger = StateLedger::new();
        &PROCESS
    }

    pub fn add_reserved(&self, bytes: usize) {
        add(&self.reserved, bytes);
    }

    pub fn remove_reserved(&self, bytes: usize) {
        sub(&self.reserved, bytes);
    }

    pub fn add_mapped(&self, bytes: usize) {
        add(&self.mapped, bytes);
    }

    pub fn remove_mapped(&self, bytes: usize) {
        sub(&self.mapped, bytes);
    }

    pub fn add_pooled(&self, bytes: usize) {
        add(&self.pooled, bytes);
    }

    pub fn remove_pooled(&self, bytes: usize) {
        sub(&self.pooled, bytes);
    }

    pub fn add_lendable(&self, bytes: usize) {
        add(&self.lendable, bytes);
    }

    pub fn remove_lendable(&self, bytes: usize) {
        sub(&self.lendable, bytes);
    }

    /// The RAM cache's own grant: lendable bytes up to it are not borrowed.
    pub fn add_lender_grant(&self, bytes: usize) {
        add(&self.lender_grant, bytes);
    }

    pub fn remove_lender_grant(&self, bytes: usize) {
        sub(&self.lender_grant, bytes);
    }

    pub fn lender_grant_bytes(&self) -> usize {
        self.lender_grant.load(Ordering::Relaxed)
    }

    /// Set once a pool can lend RAM-cache pages to regions; only then may
    /// the cache borrow outstanding state.
    pub fn enable_lending(&self) {
        self.lending.store(true, Ordering::Relaxed);
    }

    pub fn lending_enabled(&self) -> bool {
        self.lending.load(Ordering::Relaxed)
    }

    /// Caps the bytes sessions may charge ([`crate::StateAccount`]), and the
    /// promise every other budget sees, at `bytes`: set when more sessions
    /// are configured at full context than fit (Gufo #715). Zero removes the
    /// cap.
    pub fn set_promise_cap(&self, bytes: usize) {
        self.cap.store(bytes, Ordering::Relaxed);
    }

    pub fn promise_cap(&self) -> usize {
        self.cap.load(Ordering::Relaxed)
    }

    /// Charges `bytes` to the sessions' total unless that passes the cap.
    #[must_use]
    pub fn try_charge(&self, bytes: usize) -> bool {
        let cap = self.cap.load(Ordering::Relaxed);
        self.charged
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                if cap != 0 && (current > cap || bytes > cap - current) {
                    None
                } else {
                    current.checked_add(bytes)
                }
            })
            .is_ok()
    }

    pub fn uncharge(&self, bytes: usize) {
        sub(&self.charged, bytes);
    }

    pub fn charged_bytes(&self) -> usize {
        self.charged.load(Ordering::Relaxed)
    }

    /// Bytes sessions may still charge; the maximum without a cap.
    pub fn chargeable_bytes(&self) -> usize {
        let cap = self.cap.load(Ordering::Relaxed);
        if cap == 0 {
            return usize::MAX;
        }
        cap.saturating_sub(self.charged.load(Ordering::Relaxed))
    }

    pub fn totals(&self) -> StateMemoryTotals {
        let reserved_bytes = self.capped_reserved();
        let mapped_bytes = self.mapped.load(Ordering::Relaxed);
        let pooled_bytes = self.pooled.load(Ordering::Relaxed);
        let lendable_bytes = self.lendable.load(Ordering::Relaxed);
        let committed = mapped_bytes.saturating_add(pooled_bytes);
        let promised = reserved_bytes.saturating_sub(committed);
        let grant = self.lender_grant.load(Ordering::Relaxed);
        let borrowed_bytes = lendable_bytes.saturating_sub(grant).min(promised);
        StateMemoryTotals {
            reserved_bytes,
            mapped_bytes,
            pooled_bytes,
            outstanding_bytes: promised - borrowed_bytes,
            lendable_bytes,
            borrowed_bytes,
        }
    }

    /// Outstanding bytes the RAM cache may borrow: zero unless pages can be
    /// lent back to regions.
    pub fn borrowable_bytes(&self) -> usize {
        if self.lending_enabled() { self.outstanding_bytes() } else { 0 }
    }

    pub fn outstanding_bytes(&self) -> usize {
        self.totals().outstanding_bytes
    }

    /// Reserved bytes not mapped yet, pooled or not: what the pool may still
    /// create pages for without committing more than the regions promised.
    pub fn unmapped_bytes(&self) -> usize {
        self.capped_reserved().saturating_sub(self.mapped.load(Ordering::Relaxed))
    }

    fn capped_reserved(&self) -> usize {
        let cap = self.cap.load(Ordering::Relaxed);
        let reserved = self.reserved.load(Ordering::Relaxed);
        if cap != 0 { reserved.min(cap) } else { reserved }
    }
}

fn add(value: &AtomicUsize, bytes: usize) {
    value.fetch_add(bytes, Ordering::Relaxed);
}

fn sub(value: &AtomicUsize, bytes: usize) {
    value.fetch_sub(bytes, Ordering::Relaxed);
}

/// `available` less the state the host has promised but not committed
/// (`LessOutstanding`).
pub fn less_outstanding(available: u64) -> u64 {
    let outstanding = StateLedger::process().outstanding_bytes();
    available.saturating_sub(u64::try_from(outstanding).unwrap_or(u64::MAX))
}

/// `wanted` minus CmaFree from /proc/meminfo text, in bytes: free CMA pages
/// count as free or available but hold only movable pages, never GPU
/// memory.
fn parse_meminfo(meminfo: &str, wanted: &str) -> Option<u64> {
    let mut value_kib = None;
    let mut cma_free_kib = 0;
    for line in meminfo.lines() {
        let mut fields = line.split_whitespace();
        let (Some(key), Some(kib)) = (fields.next(), fields.next()) else {
            continue;
        };
        let Ok(kib) = kib.parse::<u64>() else {
            continue;
        };
        if key == wanted {
            value_kib = Some(kib);
        } else if key == "CmaFree:" {
            cma_free_kib = kib;
        }
    }
    value_kib.map(|kib| kib.saturating_sub(cma_free_kib).saturating_mul(1024))
}

fn read_meminfo(wanted: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo(&text, wanted)
}

/// MemAvailable minus CmaFree from /proc/meminfo text, in bytes
/// (`ParseMeminfoAvailable`). Free CMA pages count as available but hold
/// only movable pages, never GPU memory.
pub fn parse_meminfo_available(meminfo: &str) -> Option<u64> {
    parse_meminfo(meminfo, "MemAvailable:")
}

/// MemFree minus CmaFree from /proc/meminfo text, in bytes
/// (`ParseMeminfoFree`).
pub fn parse_meminfo_free(meminfo: &str) -> Option<u64> {
    parse_meminfo(meminfo, "MemFree:")
}

/// Free host pages, without the page cache MemAvailable also counts
/// (`HostFreeBytes`): MemFree minus CmaFree where /proc/meminfo exists, else
/// [`host_available_bytes`]. A 2 MiB page made beyond them comes from
/// reclaim and compaction, and compaction that touches GPU-visible pages
/// evicts the process's GPU queues (measured upstream: 2,335 compaction
/// stalls and 4.6 s of evictions with MemAvailable at 20 GB but 2-4 GB
/// free). Serving creates state pages only above the floor of these.
pub fn host_free_bytes() -> u64 {
    read_meminfo("MemFree:").unwrap_or_else(host_available_bytes)
}

/// Bytes in free blocks of at least [`PAGE_BYTES`] from /proc/buddyinfo
/// text (order 9 and up with 4 KiB pages), over all zones
/// (`ParseBuddyinfoPageBlocks`).
pub fn parse_buddyinfo_page_blocks(buddyinfo: &str) -> Option<u64> {
    // "Node 0, zone   Normal  c0 c1 ... c10": counts of free blocks by order.
    const ORDER: usize = 9; // 2 MiB with 4 KiB pages
    let mut bytes = 0u64;
    let mut any = false;
    for line in buddyinfo.lines() {
        let Some(zone) = line.find("zone") else {
            continue;
        };
        let mut fields = line[zone + 4..].split_whitespace();
        let _name = fields.next();
        for (order, field) in fields.enumerate() {
            let Ok(count) = field.parse::<u64>() else {
                break;
            };
            if order >= ORDER {
                let block = u32::try_from(order)
                    .ok()
                    .and_then(|order| 1u64.checked_shl(order))
                    .and_then(|blocks| blocks.checked_mul(4096))
                    .unwrap_or(u64::MAX);
                bytes = bytes.saturating_add(count.saturating_mul(block));
            }
        }
        any = true;
    }
    any.then_some(bytes)
}

/// Default host RAM the cache leaves to the OS and other processes
/// (`kDefaultHostReserveBytes`).
pub const DEFAULT_HOST_RESERVE_BYTES: u64 = 4 * GIB;

/// The configured reserve (`detail::ConfiguredHostReserve`); `None` means
/// unset. The reserve changes at startup: one lock keeps its presence and
/// all 64 value bits together, so readers see a coherent setting during
/// reconfiguration and `u64::MAX` is a value like any other.
static CONFIGURED_HOST_RESERVE: Mutex<Option<u64>> = Mutex::new(None);

fn configured_host_reserve() -> Option<u64> {
    *CONFIGURED_HOST_RESERVE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether `--cache-ram-reserve-bytes` set the reserve
/// (`HostReserveConfigured`).
pub fn host_reserve_configured() -> bool {
    configured_host_reserve().is_some()
}

/// Host RAM the cache leaves to the OS and other processes
/// (`HostReserveBytes`): `--cache-ram-reserve-bytes`, or
/// [`DEFAULT_HOST_RESERVE_BYTES`].
pub fn host_reserve_bytes() -> u64 {
    configured_host_reserve().unwrap_or(DEFAULT_HOST_RESERVE_BYTES)
}

/// Sets the process reserve before a model loads (`SetHostReserveBytes`).
/// `None` restores the default.
pub fn set_host_reserve_bytes(bytes: Option<u64>) {
    *CONFIGURED_HOST_RESERVE.lock().unwrap_or_else(PoisonError::into_inner) = bytes;
}

/// Free pages state memory leaves while serving (`HostFreeFloorBytes`): the
/// background floor plus the larger of 4 GiB and [`host_reserve_bytes`]. A
/// smaller reserve keeps the 4 GiB: the floor guards free pages against
/// compaction, not the reserve. Disk-tier writes fill free pages with page
/// cache (7-8 GB in a round of four agents), and with 7-9 GB free the
/// kernel's page migration evicted the GPU queues for about 1 s per round
/// (11-15 GB free: none). The background floor is read once per process.
/// Saturates at `u64::MAX`, which a reserve of `u64::MAX` reaches.
pub fn host_free_floor_bytes() -> u64 {
    static BACKGROUND: OnceLock<u64> = OnceLock::new();
    let background = *BACKGROUND.get_or_init(host_floor_bytes);
    DEFAULT_HOST_RESERVE_BYTES.max(host_reserve_bytes()).saturating_add(background)
}

/// Whether `bytes` of 2 MiB pages can be made from free blocks as they are
/// (`CanCreatePagesWithoutReclaim`): free pages stay above
/// [`host_free_floor_bytes`] and free 2 MiB blocks cover them with a margin.
/// Free pages alone are not enough: fragmented, they still need compaction
/// (measured with 7-9 GB free: hundreds of compaction stalls and GPU queue
/// evictions). Without /proc/buddyinfo, free pages decide.
pub fn can_create_pages_without_reclaim(bytes: u64) -> bool {
    // Blocks to spare beyond the request: 512 MiB.
    const MARGIN: u64 = 256 * PAGE_BYTES as u64;
    let floor = host_free_floor_bytes();
    let free = host_free_bytes();
    if free < floor || free - floor < bytes {
        return false;
    }
    let Ok(text) = std::fs::read_to_string("/proc/buddyinfo") else {
        return true;
    };
    parse_buddyinfo_page_blocks(&text)
        .is_none_or(|blocks| blocks >= MARGIN && blocks - MARGIN >= bytes)
}

/// Host memory the kernel can hand out without reclaiming anything that
/// matters (`HostAvailableBytes`): MemAvailable minus CmaFree where
/// /proc/meminfo exists, else the free physical memory `sysinfo` reports
/// (`platform::AvailableMemoryBytes`). Not reduced by outstanding state.
pub fn host_available_bytes() -> u64 {
    read_meminfo("MemAvailable:").unwrap_or_else(|| {
        let info = rustix::system::sysinfo();
        info.freeram.saturating_mul(u64::from(info.mem_unit))
    })
}

/// The counter `name` from /proc/vmstat text, e.g.
/// `workingset_refault_file` (`ParseVmstatCounter`): the first line that
/// is the name and a space, read as its leading digits. `None` when no line
/// names it or its value does not parse.
pub fn parse_vmstat_counter(vmstat: &str, name: &str) -> Option<u64> {
    let line = vmstat.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix(' '))?;
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    line[..digits].parse().ok()
}

/// Bytes of file pages the kernel read back soon after evicting them
/// (`workingset_refault_file` times the page size), cumulative since boot
/// (`HostRefaultedFileBytes`). Reclaim that evicts page cache still in use
/// shows up here within a second or two; cache no one reads again never
/// does. `None` without /proc/vmstat.
pub fn host_refaulted_file_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/vmstat").ok()?;
    let pages = parse_vmstat_counter(&text, "workingset_refault_file")?;
    let page = u64::try_from(rustix::param::page_size()).unwrap_or(4096);
    Some(pages.saturating_mul(page))
}

/// Physical memory of this host in whole OS pages, as
/// `sysconf(_SC_PHYS_PAGES)` times the page size
/// (`platform::QueryHostMemory`).
pub fn host_total_bytes() -> u64 {
    let info = rustix::system::sysinfo();
    let bytes = info.totalram.saturating_mul(u64::from(info.mem_unit));
    let page = u64::try_from(rustix::param::page_size()).unwrap_or(1).max(1);
    bytes / page * page
}

/// Free host memory below which no 2 MiB page is created in the background
/// (`BackgroundFloorBytes`). Creating order-9 pages with a few GiB free
/// forces direct compaction, and every compaction pass that touches
/// GPU-visible pages evicts all of the process's GPU queues: prefill ran
/// 10-100x slower for seconds at a time with 3.3 GB free on a 125 GB host.
/// One sixteenth of RAM, 4-8 GiB.
pub fn background_floor_bytes(total_bytes: u64) -> u64 {
    (total_bytes / 16).clamp(4 * GIB, 8 * GIB)
}

/// [`background_floor_bytes`] of this host's physical memory
/// (`HostFloorBytes`).
pub fn host_floor_bytes() -> u64 {
    background_floor_bytes(host_total_bytes())
}

/// Whether the GPU heap (`heap_total_bytes`, from hipMemGetInfo; on Linux
/// the GTT limit) reaches host memory less its background floor
/// (`HeapCoversHost`). State pages the RAM cache borrows are charged to this
/// heap; the pinned host pages it otherwise uses are not. With a GTT limit
/// below host memory the heap runs out first, and borrowed pages are pages
/// graphs and scratch allocations cannot get (measured upstream: 100 GiB
/// heap on 128 GiB, Flash-Next graph instantiation out of memory with 18 MB
/// of heap left).
pub fn heap_covers_host(heap_total_bytes: u64, host_total_bytes: u64) -> bool {
    host_total_bytes != 0
        && heap_total_bytes.saturating_add(background_floor_bytes(host_total_bytes))
            >= host_total_bytes
}
