//! Deterministic replay: the property the whole design exists for.
//!
//! A replay is a pure function of `(seed, command log, tick count)`. The log is a
//! sorted slice of `(step, Command)`; a command scheduled for step `s` is applied
//! once, immediately before the state advances from `s` to `s + 1`. Anything
//! scheduled at or before the current step when its turn comes is an error in the
//! caller (see [`is_sorted`]), not something the replay repairs.

use crate::command::{apply, Command};
use crate::hash::{state_digest, Digest64};
use crate::state::EnvironmentState;

/// The result of running a log to completion.
#[derive(Clone, Copy, Debug)]
pub struct Replay {
    /// Final truth.
    pub state: EnvironmentState,
    /// Digest of the final truth (see [`state_digest`]).
    pub digest: u64,
    /// Commands accepted along the way.
    pub applied: u32,
    /// Commands refused (denied claims, bad ranges) — still part of the log.
    pub rejected: u32,
}

/// Whether a log is sorted by step, which [`replay`] requires.
#[must_use]
pub fn is_sorted(log: &[(u64, Command)]) -> bool {
    log.windows(2).all(|w| w[0].0 <= w[1].0)
}

/// Run `log` from a fresh state for `ticks` steps.
///
/// # Panics
///
/// Panics when `log` is not sorted by step. A sorted log is a precondition the
/// caller can check with [`is_sorted`]; silently reordering would make replays
/// non-reproducible, which is worse than a loud failure.
#[must_use]
pub fn replay(seed: u32, log: &[(u64, Command)], ticks: u64) -> Replay {
    assert!(is_sorted(log), "replay log must be sorted by step");
    let mut state = EnvironmentState::new(seed);
    let mut applied = 0u32;
    let mut rejected = 0u32;
    let mut cursor = 0usize;
    while state.step < ticks {
        while cursor < log.len() && log[cursor].0 <= state.step {
            if log[cursor].0 == state.step {
                match apply(&mut state, log[cursor].1) {
                    Ok(()) => applied += 1,
                    Err(_) => rejected += 1,
                }
            }
            cursor += 1;
        }
        state.tick();
    }
    let digest = state_digest(&state);
    Replay {
        state,
        digest,
        applied,
        rejected,
    }
}

/// Record the digest after every step into `out`; returns how many were written.
///
/// A divergence in tick 41 233 is otherwise indistinguishable from a divergence
/// in tick 0, and bisecting by re-running the whole log is how replay bugs turn
/// into multi-day investigations.
pub fn digest_trace(seed: u32, log: &[(u64, Command)], out: &mut [u64]) -> usize {
    assert!(is_sorted(log), "replay log must be sorted by step");
    let mut state = EnvironmentState::new(seed);
    let mut cursor = 0usize;
    let mut written = 0usize;
    while written < out.len() {
        while cursor < log.len() && log[cursor].0 <= state.step {
            if log[cursor].0 == state.step {
                let _ = apply(&mut state, log[cursor].1);
            }
            cursor += 1;
        }
        state.tick();
        out[written] = state_digest(&state);
        written += 1;
    }
    written
}

/// Index of the first mismatching digest, `None` when the traces agree (or when
/// one is a prefix of the other and everything shared matches).
#[must_use]
pub fn first_divergence(expected: &[u64], actual: &[u64]) -> Option<usize> {
    let len = expected.len().min(actual.len());
    let mut i = 0;
    while i < len {
        if expected[i] != actual[i] {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Fold a digest trace into one value, so a trace can be compared in a single
/// assertion message without printing thousands of u64s.
#[must_use]
pub fn trace_digest(trace: &[u64]) -> u64 {
    let mut h = Digest64::new();
    for value in trace {
        h.write_u64(*value);
    }
    h.finish()
}
