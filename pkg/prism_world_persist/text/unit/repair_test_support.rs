//! Deterministic fault injection for the atomic repair tests.
//!
//! [`crate::repair`] links to this module under `cfg(test)` and calls
//! [`maybe_fail`] before every mutation it performs. The counter lives in a
//! thread-local cell, so the parallel test harness can arm a failure on one
//! test thread without disturbing a repair running on another.

use std::cell::Cell;
use std::io;

thread_local! {
    /// Mutations still allowed before the injected failure, `None` when disarmed.
    static REMAINING: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Fails the mutation that comes `after` successful mutations.
///
/// `arm(0)` fails the first mutation, `arm(1)` lets one through and fails the
/// second, which is what proves a partly applied plan is rolled back.
pub(crate) fn arm(after: usize) {
    REMAINING.with(|remaining| remaining.set(Some(after)));
}

/// Stops injecting failures.
pub(crate) fn disarm() {
    REMAINING.with(|remaining| remaining.set(None));
}

/// Returns the injected failure, or `Ok` while the armed budget lasts.
pub(crate) fn maybe_fail() -> io::Result<()> {
    let remaining = REMAINING.with(Cell::get);
    match remaining {
        None => Ok(()),
        Some(0) => Err(io::Error::other("injected repair failure")),
        Some(left) => {
            REMAINING.with(|remaining| remaining.set(Some(left - 1)));
            Ok(())
        }
    }
}
