//! Session accounts under the promise cap, reservations ahead of a session,
//! and how many sessions fit (`src/mem/account.{hpp,cpp}`).

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::ledger::{PAGE_BYTES, StateLedger};

/// Rows of state laid out in `segments` equal runs, each starting
/// `segment_stride` bytes after the previous one (`RegionShape`): one
/// segment for a K/V buffer per layer, or one per layer and plane for a
/// layer-major buffer such as Qwen 27B's `[plane][layer][position][width]`.
/// Rows grow from the start of every segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionShape {
    pub row_bytes: usize,
    pub rows: usize,
    pub segments: usize,
    /// Zero means `rows * row_bytes`: segments back to back.
    pub segment_stride: usize,
}

impl Default for RegionShape {
    fn default() -> Self {
        Self { row_bytes: 0, rows: 0, segments: 1, segment_stride: 0 }
    }
}

impl RegionShape {
    /// One segment of `rows` rows of `row_bytes`.
    pub const fn new(row_bytes: usize, rows: usize) -> Self {
        Self { row_bytes, rows, segments: 1, segment_stride: 0 }
    }

    /// The segment stride (`SegmentStride`): `rows * row_bytes` when
    /// `segment_stride` is zero. Saturates for a shape past the address
    /// space.
    pub const fn stride(&self) -> usize {
        if self.segment_stride != 0 {
            self.segment_stride
        } else {
            self.rows.saturating_mul(self.row_bytes)
        }
    }

    /// Bytes of 2 MiB pages that rows `[0, rows)` of every segment cover:
    /// the union of the segments' page ranges (`RegionPageBytes`).
    /// `page_bytes(self.rows)` is what a region promises. Saturates for a
    /// shape past the address space.
    pub fn page_bytes(&self, rows: usize) -> usize {
        let rows = rows.min(self.rows);
        if rows == 0 || self.row_bytes == 0 {
            return 0;
        }
        let stride = self.stride();
        let run = rows.saturating_mul(self.row_bytes);
        let (mut pages, mut previous_end) = (0usize, 0usize);
        for segment in 0..self.segments {
            let start = segment.saturating_mul(stride);
            let first = (start / PAGE_BYTES).max(previous_end);
            let end = start.saturating_add(run).div_ceil(PAGE_BYTES);
            pages = pages.saturating_add(end.saturating_sub(first));
            previous_end = previous_end.max(end);
        }
        pages.saturating_mul(PAGE_BYTES)
    }

    /// Bytes the region spans (`RegionSpanBytes`): every segment's stride
    /// but the last's, plus one segment's rows. What a region allocates
    /// without demand mapping. Saturates for a shape past the address space.
    pub fn span_bytes(&self) -> usize {
        self.checked_span_bytes().unwrap_or(usize::MAX)
    }

    pub(crate) fn checked_span_bytes(&self) -> Option<usize> {
        if self.segments == 0 {
            return Some(0);
        }
        let run = self.rows.checked_mul(self.row_bytes)?;
        let stride = if self.segment_stride != 0 { self.segment_stride } else { run };
        (self.segments - 1).checked_mul(stride)?.checked_add(run)
    }
}

/// How `sessions` fit; see [`fit_sessions`] (`SessionFit::Kind`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FitKind {
    /// Every session fits at full context: no cap, nothing changes.
    #[default]
    Fits,
    /// They do not all fit at full context, but every session's fixed state
    /// does, with room for at least one session at full context: the
    /// sessions share `cap_bytes` of demand-mapped state (Gufo #715).
    Shared,
    /// Not even that: refuse the configuration.
    Refused,
}

/// How `sessions` sessions of `session_bytes` each fit in `capacity`, when
/// `demand_bytes` of each are demand-mapped state (K/V) that takes pages
/// only as the session writes it (`SessionFit`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionFit {
    pub kind: FitKind,
    /// Sessions that fit at full context; zero when none does.
    pub full_sessions: usize,
    /// With [`FitKind::Shared`]: what the demand-mapped state of all
    /// sessions may take together. Normally the memory `full_sessions`
    /// sessions at full context take less the fixed state of all sessions,
    /// so every other budget (the RAM cache, snapshots, scratch) sees what
    /// it would with only them; when that falls short of one full context's
    /// demand-mapped state (such as `full_sessions == 1` with nonzero fixed
    /// state), it floors at `demand_bytes` provided `capacity` holds that
    /// plus all fixed state (Gufo #2114).
    pub cap_bytes: usize,
}

/// `FitSessions`: see [`SessionFit`].
pub fn fit_sessions(
    sessions: usize,
    session_bytes: usize,
    demand_bytes: usize,
    capacity: usize,
) -> SessionFit {
    let mut fit = SessionFit::default();
    if session_bytes == 0 || sessions == 0 {
        return fit;
    }
    fit.full_sessions = capacity / session_bytes;
    if sessions <= fit.full_sessions {
        return fit;
    }
    fit.kind = FitKind::Refused;
    let demand_bytes = demand_bytes.min(session_bytes);
    let fixed = session_bytes - demand_bytes;
    if demand_bytes == 0 || fit.full_sessions == 0 || (fixed != 0 && sessions > capacity / fixed) {
        return fit;
    }
    // Both products are at most `capacity`: the checks above bound them.
    let fixed_all = sessions * fixed;
    if capacity - fixed_all < demand_bytes {
        return fit;
    }
    let held = fit.full_sessions * session_bytes;
    let from_held = held.saturating_sub(fixed_all);
    fit.kind = FitKind::Shared;
    fit.cap_bytes = from_held.max(demand_bytes);
    fit
}

/// Releases a region's pages beyond its first `rows` rows of every segment;
/// see [`StateAccount::add_region`].
pub type TrimRows = Arc<dyn Fn(usize) + Send + Sync>;

struct Member {
    shape: RegionShape,
    tokens_per_row: usize,
    trim: Option<TrimRows>,
}

#[derive(Default)]
struct Inner {
    members: Vec<Member>,
    need: usize,
    mapped: usize,
    charged: usize,
}

/// The state of one session: the regions it writes and the pages it may map
/// (`StateAccount`).
///
/// A session's regions reserve their whole context as addresses, but the
/// pages behind them are charged to the process's state budget
/// ([`StateLedger::process`]) only as far as the session needs them: its
/// **need** (the tokens its current request may write, or the live frontier
/// it keeps between requests), or more when more is mapped. Without a cap on
/// the budget ([`StateLedger::set_promise_cap`]) every charge succeeds and
/// nothing changes. With a cap, the sessions together never charge more
/// than it, so a server may configure more sessions at full context than
/// fit at once (Gufo #715): admission claims a request's tokens before it
/// runs, and the pages of an idle session can be reclaimed for another one.
///
/// Tokens convert to rows per region (`tokens_per_row`: one for K/V, the
/// compression ratio for compressed rows), plus `margin_tokens` the model
/// backs past its frontier (tile-rounded reads).
pub struct StateAccount {
    margin_tokens: usize,
    inner: Mutex<Inner>,
}

impl std::fmt::Debug for StateAccount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.lock();
        f.debug_struct("StateAccount")
            .field("margin_tokens", &self.margin_tokens)
            .field("regions", &inner.members.len())
            .field("need", &inner.need)
            .field("mapped", &inner.mapped)
            .field("charged", &inner.charged)
            .finish()
    }
}

impl Default for StateAccount {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Drop for StateAccount {
    fn drop(&mut self) {
        let charged = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner).charged;
        if charged != 0 {
            StateLedger::process().uncharge(charged);
        }
    }
}

impl StateAccount {
    pub fn new(margin_tokens: usize) -> Self {
        Self { margin_tokens, inner: Mutex::new(Inner::default()) }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A region of this session. `trim(rows)` releases the region's pages
    /// beyond its first `rows` rows of every segment; it is called only by
    /// [`StateAccount::trim_to`], when no work that reads or writes the
    /// region is in flight, and reports its unmaps through
    /// [`StateAccount::on_unmap`].
    pub fn add_region(&self, shape: RegionShape, tokens_per_row: usize, trim: Option<TrimRows>) {
        let mut inner = self.lock();
        inner.members.push(Member { shape, tokens_per_row: tokens_per_row.max(1), trim });
        // A region added after a claim covers the same need: charge its pages
        // too. Regions are added when the session is created, before any
        // claim.
        let _ = self.recharge(&mut inner, None);
    }

    /// Page bytes of every region for its first `tokens` tokens and the
    /// margin; zero for no tokens.
    pub fn bytes_for(&self, tokens: usize) -> usize {
        self.bytes_for_locked(&self.lock(), tokens)
    }

    /// Rows of a region with `tokens_per_row` that `tokens` need, margin
    /// included, clamped to `rows`.
    pub fn rows_for(&self, tokens: usize, tokens_per_row: usize, rows: usize) -> usize {
        if tokens == 0 {
            return 0;
        }
        let tokens_per_row = tokens_per_row.max(1);
        let limit = usize::MAX.saturating_sub(self.margin_tokens).saturating_sub(tokens_per_row);
        let total = tokens.min(limit) + self.margin_tokens;
        rows.min(total.div_ceil(tokens_per_row))
    }

    /// Page bytes of every region at its full size.
    pub fn full_bytes(&self) -> usize {
        let inner = self.lock();
        inner.members.iter().fold(0usize, |bytes, member| {
            bytes.saturating_add(member.shape.page_bytes(member.shape.rows))
        })
    }

    /// Raises the need to `tokens` and charges its pages. False, with the
    /// need unchanged, when the budget cannot charge them. Pages already
    /// covered by `reservation` are taken from it first.
    #[must_use]
    pub fn claim(&self, tokens: usize, reservation: Option<&mut StateReservation>) -> bool {
        let mut inner = self.lock();
        if tokens <= inner.need {
            return true;
        }
        let previous = inner.need;
        inner.need = tokens;
        if self.recharge(&mut inner, reservation) {
            return true;
        }
        inner.need = previous;
        false
    }

    /// Sets the need to `tokens`, lower or not: after a request, the live
    /// frontier the session keeps. Pages mapped beyond it stay charged until
    /// trimmed. Never fails when it lowers the need; a higher need is a
    /// claim and may.
    #[must_use]
    pub fn set_need(&self, tokens: usize) -> bool {
        let mut inner = self.lock();
        let previous = inner.need;
        inner.need = tokens;
        if self.recharge(&mut inner, None) {
            return true;
        }
        inner.need = previous;
        false
    }

    /// Charges `bytes` of newly mapped pages. False when the budget cannot
    /// charge them; the caller does not map them then.
    #[must_use]
    pub fn on_map(&self, bytes: usize) -> bool {
        let mut inner = self.lock();
        let previous = inner.mapped;
        inner.mapped = previous.saturating_add(bytes);
        if self.recharge(&mut inner, None) {
            return true;
        }
        inner.mapped = previous;
        false
    }

    pub fn on_unmap(&self, bytes: usize) {
        let mut inner = self.lock();
        inner.mapped -= bytes.min(inner.mapped);
        let _ = self.recharge(&mut inner, None);
    }

    /// Releases every page beyond what `tokens` need and lowers the need to
    /// it. The caller ensures no in-flight GPU work uses the regions: an
    /// unmap waits for the whole device. Returns the bytes released.
    pub fn trim_to(&self, tokens: usize) -> usize {
        let (before_mapped, trims) = {
            let mut inner = self.lock();
            inner.need = inner.need.min(tokens);
            let _ = self.recharge(&mut inner, None);
            let trims: Vec<(TrimRows, usize)> = inner
                .members
                .iter()
                .filter_map(|member| {
                    let rows = self.rows_for(tokens, member.tokens_per_row, member.shape.rows);
                    member.trim.clone().map(|trim| (trim, rows))
                })
                .collect();
            (inner.mapped, trims)
        };
        // Regions report their unmaps through on_unmap, outside the lock.
        for (trim, rows) in trims {
            trim(rows);
        }
        before_mapped.saturating_sub(self.lock().mapped)
    }

    pub fn need_tokens(&self) -> usize {
        self.lock().need
    }

    pub fn mapped_bytes(&self) -> usize {
        self.lock().mapped
    }

    /// What this session costs the budget: the larger of its need's pages
    /// and its mapped pages.
    pub fn charged_bytes(&self) -> usize {
        self.lock().charged
    }

    /// Mapped bytes past the need: released by `trim_to(need)` without
    /// losing state.
    pub fn tail_bytes(&self) -> usize {
        let inner = self.lock();
        inner.mapped.saturating_sub(self.bytes_for_locked(&inner, inner.need))
    }

    fn bytes_for_locked(&self, inner: &Inner, tokens: usize) -> usize {
        inner.members.iter().fold(0usize, |bytes, member| {
            let rows = self.rows_for(tokens, member.tokens_per_row, member.shape.rows);
            bytes.saturating_add(member.shape.page_bytes(rows))
        })
    }

    /// Moves the budget's charge from `inner.charged` to the current charge:
    /// the larger of the need's pages and the mapped pages.
    fn recharge(&self, inner: &mut Inner, reservation: Option<&mut StateReservation>) -> bool {
        let before = inner.charged;
        let after = self.bytes_for_locked(inner, inner.need).max(inner.mapped);
        let ledger = StateLedger::process();
        if after <= before {
            if after < before {
                ledger.uncharge(before - after);
            }
            inner.charged = after;
            return true;
        }
        let mut delta = after - before;
        let (taken, reservation) = match reservation {
            Some(reservation) => (reservation.take(delta), Some(reservation)),
            None => (0, None),
        };
        delta -= taken;
        if delta != 0 && !ledger.try_charge(delta) {
            // Hand back what the reservation gave: it still covers the
            // request.
            if let Some(reservation) = reservation {
                reservation.return_taken(taken);
            }
            return false;
        }
        inner.charged = after;
        true
    }
}

/// Budget charged ahead of choosing a session (`StateReservation`):
/// admission reserves a request's worst case, then the session it lands on
/// claims from it ([`StateAccount::claim`]). Whatever is left returns to the
/// budget ([`StateLedger::process`]) when the reservation drops.
#[derive(Debug, Default)]
pub struct StateReservation {
    bytes: usize,
    ok: bool,
}

impl Drop for StateReservation {
    fn drop(&mut self) {
        self.release();
    }
}

impl StateReservation {
    /// Charges `bytes`; check with [`StateReservation::ok`].
    pub fn new(bytes: usize) -> Self {
        let ok = bytes == 0 || StateLedger::process().try_charge(bytes);
        Self { bytes: if ok { bytes } else { 0 }, ok }
    }

    /// Whether the budget charged the bytes asked for.
    pub fn ok(&self) -> bool {
        self.ok
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Gives up to `bytes` of the charge to a claim; returns what it gave.
    pub fn take(&mut self, bytes: usize) -> usize {
        let taken = bytes.min(self.bytes);
        self.bytes -= taken;
        taken
    }

    /// Takes back bytes [`StateReservation::take`] gave to a claim that
    /// failed.
    pub fn return_taken(&mut self, bytes: usize) {
        self.bytes += bytes;
    }

    /// Returns the rest of the charge to the budget.
    pub fn release(&mut self) {
        if self.bytes != 0 {
            StateLedger::process().uncharge(self.bytes);
        }
        self.bytes = 0;
    }
}
