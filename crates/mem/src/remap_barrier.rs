//! When a remapped device address reaches its new memory
//! (`src/mem/remap_barrier.{hpp,cpp}`).
//!
//! hipMemUnmap followed by hipMemMap with another handle returns at once,
//! but the device keeps the translation it cached for an address it has
//! used: kernels, runtime copies and copy-engine copies through that address
//! go on reading and writing the OLD page, with no error. The cached
//! translation goes only when the process's device work has been idle for a
//! moment; nothing else drops it (measured upstream on gfx1151, ROCm 10.1,
//! Linux 7.3.3 with the MES scheduler: idle 150 us, every address new in
//! 3,000 remaps; no idle, 15% new; another thread running kernels back to
//! back, still old after 200 ms. A second unmap, an access change,
//! hipDeviceSynchronize, or freeing and reserving the address change
//! nothing).
//!
//! The cause is the kernel driver: where the GPU sees all of its memory
//! (this APU), the in-tree amdgpu driver updates compute page tables with
//! the CPU and, before Linux commit 566ed98e48be, invalidates no TLB after
//! an unmap (ROCm/TheRock#8744). The idle time is not enough beside another
//! process: while it keeps the GPU busy the translations stay (upstream's
//! own `idle2.hip` on this host: 20 of 100 batches new after 400 us idle,
//! the other 80 still old after 500 ms). So a settle has the device backend
//! flush the process's translations ([`RemapBarrier::set_translation_flush`];
//! the HIP backend frees a block through the kernel driver, which flushes
//! them: 100 of 100 new, quiet or beside that process, for kernels and the
//! copy engine alike), and fails when it cannot (gufo-org/gufo#1429). Where
//! it flushes, the idle time goes (Rust only; [`RemapBarrier::settle`]).
//!
//! So an address that lost a mapping is *dirty* until its translations are
//! flushed (or, without a flush, the device has been idle), and mapping memory at a dirty
//! address needs [`RemapBarrier::settle`] before the device uses the address
//! again. An address keeps the stamp of the moment it lost its mapping; a
//! settle that began after that moment makes it clean, and a clean address
//! can be mapped and used at once, as one that was never mapped can
//! (upstream on gfx1151, quiet or beside that process: 60 of 60 batches of
//! fresh addresses correct at once, with existing or new handles).

use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// A thread that holds other threads' device work back: its
/// [`RemapBarrier::hold`] calls not yet ended, and when its hold ends
/// whatever happens, in nanoseconds since [`base`] (a hold nobody follows
/// with a settle must not stop other threads).
#[derive(Clone, Copy)]
struct ThreadHold {
    thread: u64,
    depth: u32,
    until: u64,
}

/// The threads that hold now, a running settle's included, in the first
/// `holding` places, and the thread of that settle ([`thread_token`]; 0 for
/// none). Fixed places: neither a hold nor a settle allocates.
struct Gate {
    holds: [ThreadHold; RemapBarrier::HOLDERS],
    holding: usize,
    settler: u64,
}

impl Gate {
    fn held(&self) -> &[ThreadHold] {
        &self.holds[..self.holding]
    }

    fn held_mut(&mut self) -> &mut [ThreadHold] {
        &mut self.holds[..self.holding]
    }

    /// Keeps the holds `drop` does not match, in order.
    fn drop_holds(&mut self, drop: impl Fn(&ThreadHold) -> bool) {
        let mut kept = 0;
        for i in 0..self.holding {
            if !drop(&self.holds[i]) {
                self.holds[kept] = self.holds[i];
                kept += 1;
            }
        }
        self.holding = kept;
    }

    /// Until when other threads hold `me` back, as of `now`: the latest end
    /// of the holds that do, or 0 when none does. A thread that holds itself
    /// waits only for a settle another thread runs: two holds must not keep
    /// each other's threads back until they run out.
    fn end_for(&self, me: u64, now: u64) -> u64 {
        let (mut mine, mut others, mut settle) = (false, 0, 0);
        for hold in self.held() {
            if hold.until <= now {
                continue;
            }
            if hold.thread == me {
                mine = true;
            } else {
                others = others.max(hold.until);
                if hold.thread == self.settler {
                    settle = hold.until;
                }
            }
        }
        if mine { settle } else { others }
    }
}

const NO_HOLD: ThreadHold = ThreadHold { thread: 0, depth: 0, until: 0 };

thread_local! {
    /// Whether this thread may hold: set when it begins a hold, cleared
    /// when its hold ends.
    static MAY_HOLD: Cell<bool> = const { Cell::new(false) };
}

/// The process's barrier state. Statics are never destroyed: regions and
/// leases may still call during exit.
struct State {
    /// Stamps handed out now, and the last stamp a finished settle covers.
    epoch: AtomicU64,
    clean: AtomicU64,
    /// `note_remap` calls, and how many of them a finished settle answered.
    notes: AtomicU64,
    answered: AtomicU64,
    /// Device work other threads bracket: scopes open now, and scopes ever
    /// opened (to tell whether one opened during an idle wait).
    open: AtomicI64,
    entered: AtomicU64,
    /// How many threads hold now ([`Gate`]'s count), and the latest end of
    /// any hold, for [`RemapBarrier::enter`] to read first.
    holders: AtomicUsize,
    gate_until: AtomicU64,
    /// Waits for all device work; false when it may not here (this thread
    /// captures a graph) and nothing was waited for.
    drain: Mutex<Option<fn() -> bool>>,
    /// Drops the translations the device cached for this process; false
    /// when it could not.
    flush: Mutex<Option<fn() -> bool>>,
    settles: AtomicU64,
    unquiet: AtomicU64,
    unflushed: AtomicU64,
    undrained: AtomicU64,
    micros: AtomicU64,
    /// One settle at a time; `gate_changed` wakes the threads `enter` or a
    /// first hold held back.
    settle_mutex: Mutex<()>,
    gate: Mutex<Gate>,
    gate_changed: Condvar,
}

static STATE: State = State {
    epoch: AtomicU64::new(1),
    clean: AtomicU64::new(0),
    notes: AtomicU64::new(0),
    answered: AtomicU64::new(0),
    open: AtomicI64::new(0),
    entered: AtomicU64::new(0),
    holders: AtomicUsize::new(0),
    gate_until: AtomicU64::new(0),
    drain: Mutex::new(None),
    flush: Mutex::new(None),
    settles: AtomicU64::new(0),
    unquiet: AtomicU64::new(0),
    unflushed: AtomicU64::new(0),
    undrained: AtomicU64::new(0),
    micros: AtomicU64::new(0),
    settle_mutex: Mutex::new(()),
    gate: Mutex::new(Gate { holds: [NO_HOLD; RemapBarrier::HOLDERS], holding: 0, settler: 0 }),
    gate_changed: Condvar::new(),
};

/// The steady clock's origin for `gate_until`.
fn base() -> Instant {
    static BASE: OnceLock<Instant> = OnceLock::new();
    *BASE.get_or_init(Instant::now)
}

fn now_ns() -> u64 {
    u64::try_from(base().elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn hold_limit_ns() -> u64 {
    u64::try_from(RemapBarrier::HOLD_LIMIT.as_nanos()).unwrap_or(u64::MAX)
}

/// A process-unique id of the calling thread, never 0 (C++ compares
/// `std::thread::id`).
fn thread_token() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static TOKEN: u64 = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    TOKEN.with(|token| *token)
}

fn gate(s: &State) -> MutexGuard<'_, Gate> {
    s.gate.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Whether another thread holds this one back now. Two atomic reads while
/// nobody holds.
fn gated(s: &State) -> bool {
    if s.holders.load(Ordering::Acquire) == 0 {
        return false;
    }
    let now = now_ns();
    if now >= s.gate_until.load(Ordering::Acquire) {
        return false;
    }
    gate(s).end_for(thread_token(), now) > now
}

/// Starts or renews this thread's hold, for [`RemapBarrier::HOLD_LIMIT`]
/// from now, `depth` more [`RemapBarrier::hold`] calls deep, and drops the
/// holds that ran out; `settle` marks it as the running settle's. True when
/// this thread held nothing before. With every place taken, a new hold waits
/// until one ends or runs out.
fn begin_hold(s: &State, depth: u32, settle: bool) -> bool {
    let me = thread_token();
    let mut gate = gate(s);
    let (now, found) = loop {
        let now = now_ns();
        gate.drop_holds(|hold| hold.until <= now);
        let found = gate.held().iter().position(|hold| hold.thread == me);
        if found.is_some() || gate.holding < RemapBarrier::HOLDERS {
            break (now, found);
        }
        let earliest = gate.held().iter().map(|hold| hold.until).min().unwrap_or(now);
        gate = s
            .gate_changed
            .wait_timeout(gate, Duration::from_nanos(earliest.saturating_sub(now)))
            .unwrap_or_else(PoisonError::into_inner)
            .0;
    };
    let until = now.saturating_add(hold_limit_ns());
    let first = found.is_none();
    let index = found.unwrap_or_else(|| {
        let index = gate.holding;
        gate.holds[index] = ThreadHold { thread: me, depth: 0, until };
        gate.holding += 1;
        index
    });
    let mine = &mut gate.held_mut()[index];
    mine.depth += depth;
    mine.until = until;
    if settle {
        gate.settler = me;
    }
    MAY_HOLD.with(|may| may.set(true));
    // Before the count: a thread that reads the count reads this end too.
    if until > s.gate_until.load(Ordering::Relaxed) {
        s.gate_until.store(until, Ordering::Release);
    }
    s.holders.store(gate.holding, Ordering::Release);
    first
}

/// Ends this thread's hold, all of its [`RemapBarrier::hold`] calls, and
/// wakes the threads held back.
fn end_hold(s: &State) {
    let me = thread_token();
    {
        let mut gate = gate(s);
        gate.drop_holds(|hold| hold.thread == me);
        if gate.settler == me {
            gate.settler = 0;
        }
        s.holders.store(gate.holding, Ordering::Release);
    }
    MAY_HOLD.with(|may| may.set(false));
    s.gate_changed.notify_all();
}

fn wait_for_others(s: &State, patience: Duration) {
    let end = Instant::now() + patience;
    while s.open.load(Ordering::Acquire) > 0 && Instant::now() < end {
        std::thread::yield_now();
    }
}

fn spin_for(time: Duration) {
    // A sleep would round up by the timer slack, and a yield is enough to
    // let the threads that were held back reach their wait.
    let end = Instant::now() + time;
    while Instant::now() < end {
        std::thread::yield_now();
    }
}

/// Settle calls, those that gave up waiting for a quiet device, those that
/// failed because their translation flush did, those that could not drain
/// the device and settled nothing, and the time all of them took
/// (`RemapBarrier::Counts`, without `undrained`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemapCounts {
    pub settles: u64,
    pub unquiet: u64,
    pub unflushed: u64,
    pub undrained: u64,
    pub micros: u64,
}

/// The process's remap barrier (`RemapBarrier`); see the module
/// documentation.
#[derive(Debug)]
pub struct RemapBarrier;

impl RemapBarrier {
    /// Idle time that drops the cached translations (`kIdleMicros`): the
    /// largest time any remap needed was under 200 us (copy engine: 2 of 30
    /// old at 100 us, 0 of 400 at 200 us). Kept only where no translation
    /// flush is installed ([`RemapBarrier::settle`]).
    pub const IDLE_MICROS: u64 = 400;
    /// The longest a hold or a settle keeps other threads waiting
    /// (`kHoldLimit`).
    pub const HOLD_LIMIT: Duration = Duration::from_millis(25);
    /// Threads that hold at once, a settle's included (`kHolders`).
    pub const HOLDERS: usize = 64;
    /// Flush attempts per settle, 1 ms apart (`kFlushAttempts`): an
    /// allocation that failed may succeed once memory another thread frees
    /// has returned.
    pub const FLUSH_ATTEMPTS: u32 = 3;

    /// The stamp for an address that loses its mapping now; never 0.
    pub fn stamp() -> u64 {
        STATE.epoch.load(Ordering::Acquire)
    }

    /// Whether an address with this stamp (0: never mapped) can be mapped
    /// and used without a settle.
    pub fn clean(stamp: u64) -> bool {
        stamp <= STATE.clean.load(Ordering::Acquire)
    }

    /// Memory was mapped at an address that is not clean:
    /// [`RemapBarrier::settle`] must run before the device uses the
    /// address.
    pub fn note_remap() {
        STATE.notes.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether a [`RemapBarrier::note_remap`] still waits for its settle.
    pub fn pending() -> bool {
        STATE.notes.load(Ordering::Acquire) > STATE.answered.load(Ordering::Acquire)
    }

    /// Waits for the device's work and flushes the process's translations
    /// where the backend installed a flush, else keeps the device idle for
    /// [`RemapBarrier::IDLE_MICROS`]: every address stamped before the call
    /// is clean afterwards, and every note before it is answered. Call it on
    /// the thread that runs the model, between its launches: nothing it
    /// launched may be relied on to be still running. Threads that submit
    /// device work on their own bracket it with [`RemapBarrier::enter`] and
    /// [`RemapBarrier::leave`]; settle waits for them and holds new ones
    /// back, for a bounded time. Device work this cannot see (another
    /// model's thread in the same process) is detected only when it is still
    /// running at the second drain.
    ///
    /// Rust only: with a flush the idle time goes. The flush drops the
    /// translations whatever else runs on the device, which the idle time
    /// does only on a quiet one; a settle then takes about 0.07 ms instead
    /// of 0.48 ms on gfx1151 (kernels and copy engine: every remapped address
    /// new after the flush alone, quiet and beside another process; Gufo's
    /// barrier, #1429 included, keeps the idle time).
    ///
    /// Returns false, settling nothing, when the device drain may not wait
    /// on this thread ([`RemapBarrier::set_device_drain`]: it captures a
    /// graph), or when the flush failed [`RemapBarrier::FLUSH_ATTEMPTS`]
    /// times: the device may still reach the old pages there. No address is
    /// clean and no note answered then, so the caller lets the device use
    /// none of the remapped addresses and reports the failure; a later
    /// settle tries again.
    #[must_use = "false: the remapped addresses may not be used yet"]
    pub fn settle() -> bool {
        let s = &STATE;
        let _settle = s.settle_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        begin_hold(s, 0, true);
        // Pairs with the fence in enter(), as in hold().
        fence(Ordering::SeqCst);
        // What this call covers: addresses stamped and remaps noted before
        // it. A thread that unmaps or maps during the settle gets the next
        // stamp and waits for the next call.
        let covered = s.epoch.fetch_add(1, Ordering::AcqRel);
        let noted = s.notes.load(Ordering::Acquire);
        // Bounded: a scope this thread opened itself, or one that never
        // closes, must not hang the model. The drain below still covers
        // their kernels.
        let start = Instant::now();
        let deadline = start + Duration::from_millis(20);
        let drain = *s.drain.lock().unwrap_or_else(PoisonError::into_inner);
        let flush = *s.flush.lock().unwrap_or_else(PoisonError::into_inner);
        let quiet = loop {
            wait_for_others(s, Duration::from_millis(2));
            let mark = s.entered.load(Ordering::Acquire);
            if let Some(drain) = drain
                && !drain()
            {
                // Nothing was waited for: settle nothing.
                s.undrained.fetch_add(1, Ordering::Relaxed);
                end_hold(s);
                return false;
            }
            // The idle time drops the translations only where nothing else
            // uses the device; the flush below drops them in any case.
            if flush.is_none() {
                spin_for(Duration::from_micros(Self::IDLE_MICROS));
            }
            // Work nobody bracketed shows only while it runs: a wait that
            // does not return at once found some. The same thread may drain
            // as it did above.
            let before = Instant::now();
            if let Some(drain) = drain {
                let _ = drain();
            }
            let quiet = before.elapsed() < Duration::from_micros(100)
                && s.entered.load(Ordering::Acquire) == mark
                && s.open.load(Ordering::Acquire) <= 0;
            if quiet || Instant::now() >= deadline {
                break quiet;
            }
        };
        // After the snapshot above: every remap it covers is in the page
        // tables, so translations the device caches after the flush are the
        // new ones. The idle time alone does not drop them while another
        // process keeps the device busy, so without the flush nothing it
        // covers is clean.
        let mut flushed = true;
        if let Some(flush) = flush {
            flushed = flush();
            for _ in 1..Self::FLUSH_ATTEMPTS {
                if flushed {
                    break;
                }
                spin_for(Duration::from_millis(1));
                flushed = flush();
            }
        }
        s.settles.fetch_add(1, Ordering::Relaxed);
        if !quiet {
            s.unquiet.fetch_add(1, Ordering::Relaxed);
        }
        if !flushed {
            s.unflushed.fetch_add(1, Ordering::Relaxed);
        }
        let micros = u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
        s.micros.fetch_add(micros, Ordering::Relaxed);
        if flushed {
            s.clean.store(covered, Ordering::Release);
            s.answered.store(noted, Ordering::Release);
        }
        // This thread's holds end with it; other threads' go on.
        end_hold(s);
        flushed
    }

    /// Before a batch of unmaps on the thread that will settle: holds other
    /// threads' device work back from now on, after a short wait for what
    /// they have in flight. An unmap waits for device work in flight, and a
    /// disk write's copies running beside a request that replaced one page
    /// per buffer stalled it for 290 ms. Holds belong to their thread and
    /// count: [`RemapBarrier::release`] ends one hold of this thread, a
    /// settle on this thread all of them, and other threads' calls none.
    /// Without either a hold ends [`RemapBarrier::HOLD_LIMIT`] after this
    /// thread's last hold. A thread that holds itself is held back only by
    /// another thread's settle. Neither call allocates: with
    /// [`RemapBarrier::HOLDERS`] threads holding, another thread's first
    /// hold or settle waits until one of their holds ends or runs out.
    pub fn hold() {
        let s = &STATE;
        if !begin_hold(s, 1, false) {
            return;
        }
        // Pairs with the fence in enter(): either this thread sees the
        // scope's count or that thread sees the hold. Release/acquire alone
        // lets both loads run before the other thread's store is visible.
        fence(Ordering::SeqCst);
        // Their work in flight ends within a piece; an unmap behind it would
        // wait for all of it.
        wait_for_others(s, Duration::from_millis(2));
    }

    /// Ends one [`RemapBarrier::hold`] of this thread; no effect on another
    /// thread's.
    pub fn release() {
        let s = &STATE;
        let me = thread_token();
        {
            let mut gate = gate(s);
            let Some(mine) = gate.held_mut().iter_mut().find(|hold| hold.thread == me) else {
                return;
            };
            if mine.depth > 1 {
                mine.depth -= 1;
                return;
            }
        }
        end_hold(s);
    }

    /// Ends every hold of this thread, as a settle does, for a thread whose
    /// remaps another thread's settle answered (`ReleaseAll`). A
    /// thread-local read when this thread holds nothing.
    pub fn release_all() {
        if MAY_HOLD.with(Cell::get) {
            end_hold(&STATE);
        }
    }

    /// Before device work a thread submits and waits for on its own (a disk
    /// write's staging copy, a restore's copies beside decoders, a page
    /// clear on the page pool's thread). Waits while a settle or another
    /// thread's hold runs, at most until its limit; a thread that holds
    /// itself waits only for another thread's settle.
    pub fn enter() {
        let s = &STATE;
        let me = thread_token();
        loop {
            if gated(s) {
                // Until the holds that keep this thread back end, or run
                // out: a renewed one has a later end by the time the wait
                // returns.
                let mut gate = gate(s);
                loop {
                    let now = now_ns();
                    let end = gate.end_for(me, now);
                    if end <= now {
                        break;
                    }
                    gate = s
                        .gate_changed
                        .wait_timeout(gate, Duration::from_nanos(end - now))
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                }
            }
            s.open.fetch_add(1, Ordering::AcqRel);
            fence(Ordering::SeqCst);
            // A hold or settle that began between the check and the count
            // has not seen this scope: step back and wait for it.
            if !gated(s) {
                break;
            }
            s.open.fetch_sub(1, Ordering::AcqRel);
        }
        s.entered.fetch_add(1, Ordering::AcqRel);
    }

    /// After device work [`RemapBarrier::enter`] bracketed has finished.
    pub fn leave() {
        STATE.open.fetch_sub(1, Ordering::AcqRel);
    }

    pub fn stats() -> RemapCounts {
        RemapCounts {
            settles: STATE.settles.load(Ordering::Relaxed),
            unquiet: STATE.unquiet.load(Ordering::Relaxed),
            unflushed: STATE.unflushed.load(Ordering::Relaxed),
            undrained: STATE.undrained.load(Ordering::Relaxed),
            micros: STATE.micros.load(Ordering::Relaxed),
        }
    }

    /// The device backend installs how to wait for all device work
    /// (hipDeviceSynchronize), true when it did; `None` removes it. Without
    /// one a settle waits for no device work. A drain that may not wait here
    /// (barekrnl-hip: on a thread that captures a graph, where a device
    /// synchronisation would invalidate the capture) returns false, and the
    /// settle then settles nothing ([`RemapBarrier::settle`]).
    pub fn set_device_drain(drain: Option<fn() -> bool>) {
        *STATE.drain.lock().unwrap_or_else(PoisonError::into_inner) = drain;
    }

    /// The device backend installs how to drop the translations the device
    /// cached for this process (false when it could not); a settle runs it
    /// after its drains, on its own thread, up to
    /// [`RemapBarrier::FLUSH_ATTEMPTS`] times, and keeps no idle time. `None`
    /// removes it: a settle then relies on the idle time alone.
    pub fn set_translation_flush(flush: Option<fn() -> bool>) {
        *STATE.flush.lock().unwrap_or_else(PoisonError::into_inner) = flush;
    }
}

/// [`RemapBarrier::enter`] and [`RemapBarrier::leave`] for a scope
/// (`DeviceWorkScope`).
#[derive(Debug)]
#[must_use = "the scope ends when the guard drops"]
pub struct DeviceWorkScope {
    _private: (),
}

impl DeviceWorkScope {
    pub fn new() -> Self {
        RemapBarrier::enter();
        Self { _private: () }
    }
}

impl Default for DeviceWorkScope {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for DeviceWorkScope {
    fn drop(&mut self) {
        RemapBarrier::leave();
    }
}
