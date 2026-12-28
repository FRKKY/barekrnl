//! Device address ranges that pages are mapped into by hand (Gufo's
//! `src/runtime/hip/address_space.hpp`): state regions, the page park, pass
//! scratch, the pool's copy aliases and the RAM cache's lendable range.
//!
//! The driver may hand a range given back to the next reservation in the
//! process, and the device goes on reaching the pages last unmapped there
//! until a remap barrier ([`RemapBarrier`]). So every backend raises one
//! process-wide stamp, which only rises, before it gives a range back
//! ([`given_back`]), and every owner reads it after its reservation
//! ([`freed_at`]): memory mapped in a new range needs a settle before the
//! device uses it unless that stamp is clean ([`RemapBarrier::clean`]).

use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(doc)]
use crate::RemapBarrier;

/// The highest stamp a range was given back with. Only ever raised: ranges
/// given back on two threads may store out of order, and a lower stamp would
/// read clean while the higher one's pages are still reachable.
static FREED_AT: AtomicU64 = AtomicU64::new(0);

/// The stamp of the ranges given back so far, which a range reserved before
/// this call may overlap (0 when none had pages mapped). Read it after the
/// reservation: a range it may reuse was given back before it, with its
/// stamp raised first.
pub fn freed_at() -> u64 {
    FREED_AT.load(Ordering::Acquire)
}

/// Raises the stamp for a range given back now, with nothing mapped in it
/// any more: `unmapped_at` is [`RemapBarrier::stamp`] taken after its last
/// unmap returned, or 0 when no page was mapped in it (what an earlier owner
/// left is in the stamp already). Call it before the range goes back.
pub fn given_back(unmapped_at: u64) {
    FREED_AT.fetch_max(unmapped_at, Ordering::AcqRel);
}
