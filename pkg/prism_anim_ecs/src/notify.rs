//! Notify markers and the crossing cursor.
//!
//! A notify is a named instant inside a clip that gameplay wants to observe —
//! a footstep, a hit window, a sound cue (design §23.6). The runtime clip table
//! carries no notify channel, so this layer owns the per-clip notify timeline
//! and the cursor that turns it into events.
//!
//! # Invariants
//!
//! - Every notify lives in `[0, duration)`: a notify exactly at `duration` can
//!   never be crossed on a forward pass and is rejected at registration.
//! - A [`NotifyCursor`] emits at most one event per notify per crossing. The
//!   cursor holds the clip-local tick of the previous evaluation, so a crossing
//!   is the half-open interval `(last, local]` on a forward pass.
//! - On a looping clip the pass wraps: `(last, duration]` then `[0, local]`.
//!   The wrapped segment includes tick zero so a notify authored at the clip
//!   start fires once per loop rather than never.
//! - A tick window longer than the whole clip counts as a single pass. This
//!   bounds the events a pathological delta can emit while still firing each
//!   notify once; the frame budget in [`AnimationConfig`](crate::AnimationConfig)
//!   bounds what a single frame may publish.
//! - Priming a cursor never emits: binding a slot mid-clip must not retro-fire
//!   the notifies that were crossed before the binding existed.

use prism_anim_core::Tick;

/// Why a notify exists, which decides whether it may be networked.
///
/// The gameplay/cosmetic split is the §23.6 contract: `Gameplay` notifies are
/// authoritative simulation events that a networked match must replicate, while
/// `Cosmetic` notifies drive local-only presentation and are never networked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NotifyKind {
    /// Authoritative gameplay event (hit windows, footstep contacts, spawns).
    Gameplay,
    /// Presentation-only event (sounds, particles, decals).
    Cosmetic,
}

impl NotifyKind {
    /// Returns `true` when the event must be replicated to remote peers.
    #[must_use]
    pub const fn is_authoritative(self) -> bool {
        matches!(self, Self::Gameplay)
    }
}

/// A named instant inside a clip.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimNotify {
    /// Author-facing name, unique within a clip.
    pub name: Box<str>,
    /// Clip-local instant this notify fires at.
    pub at: Tick,
    /// Whether this notify is gameplay-authoritative.
    pub kind: NotifyKind,
}

impl AnimNotify {
    /// Creates a notify at `at`.
    #[must_use]
    pub fn new(name: impl Into<Box<str>>, at: Tick, kind: NotifyKind) -> Self {
        Self {
            name: name.into(),
            at,
            kind,
        }
    }

    /// Creates a gameplay-authoritative notify at `at`.
    #[must_use]
    pub fn gameplay(name: impl Into<Box<str>>, at: Tick) -> Self {
        Self::new(name, at, NotifyKind::Gameplay)
    }

    /// Creates a presentation-only notify at `at`.
    #[must_use]
    pub fn cosmetic(name: impl Into<Box<str>>, at: Tick) -> Self {
        Self::new(name, at, NotifyKind::Cosmetic)
    }
}

/// Per-clip crossing memory.
///
/// One cursor exists per clip a character currently plays. It is deliberately
/// tiny: the last clip-local tick it saw plus whether it has seen one at all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NotifyCursor {
    last: Tick,
    primed: bool,
}

impl NotifyCursor {
    /// Creates an unprimed cursor.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last: Tick::ZERO,
            primed: false,
        }
    }

    /// Returns `true` once the cursor has seen a clip-local tick.
    #[must_use]
    pub const fn is_primed(self) -> bool {
        self.primed
    }

    /// The last clip-local tick the cursor observed.
    #[must_use]
    pub const fn last(self) -> Tick {
        self.last
    }

    /// Positions the cursor at `local` without emitting anything.
    ///
    /// Binding a slot, jumping to a section or resuming a paused player primes
    /// the cursor so notifies behind the new position do not retro-fire.
    pub fn prime(&mut self, local: Tick) {
        self.last = local;
        self.primed = true;
    }

    /// Forgets the cursor's position, so the next crossing re-primes silently.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Emits every notify crossed between the previous tick and `local`.
    ///
    /// `duration` is the clip length, `looped` selects wrap handling, and
    /// `notifies` must be sorted by [`AnimNotify::at`]. Returns the number of
    /// emitted notifies; the caller owns the emission sink so the event type
    /// stays out of this module.
    pub fn crossed(
        &mut self,
        duration: Tick,
        local: Tick,
        looped: bool,
        notifies: &[AnimNotify],
        mut emit: impl FnMut(&AnimNotify),
    ) -> u32 {
        if duration <= Tick::ZERO {
            return 0;
        }
        let local = clamp_local(local, duration);
        if !self.primed {
            self.prime(local);
            return 0;
        }
        let previous = self.last;
        let mut emitted = 0;
        if local >= previous {
            self.last = local;
            if previous == local && looped {
                return 0;
            }
            emitted += emit_segment(notifies, previous, local, &mut emit);
            return emitted;
        }
        // Wrapped: one pass over the tail, then the head of the fresh loop.
        self.last = local;
        if duration - previous + local >= duration {
            // Degenerate window (delta ≥ clip length): treat as one full pass so
            // a huge delta cannot emit a notify an unbounded number of times.
            emitted += emit_segment_inclusive(notifies, Tick::ZERO, duration, &mut emit);
            return emitted;
        }
        emitted += emit_segment(notifies, previous, duration, &mut emit);
        emitted += emit_segment_inclusive(notifies, Tick::ZERO, local, &mut emit);
        emitted
    }
}

/// Clamps a clip-local tick into `[0, duration]`.
fn clamp_local(local: Tick, duration: Tick) -> Tick {
    if local < Tick::ZERO {
        Tick::ZERO
    } else if local > duration {
        duration
    } else {
        local
    }
}

/// Emits notifies in the half-open interval `(from, to]`.
///
/// The upper bound is inclusive on purpose: a notify that sits exactly on the
/// frame's clip time must fire on that frame, not one frame late.
fn emit_segment(
    notifies: &[AnimNotify],
    from: Tick,
    to: Tick,
    emit: &mut impl FnMut(&AnimNotify),
) -> u32 {
    if to <= from {
        return 0;
    }
    let mut emitted = 0;
    for notify in notifies {
        if notify.at > from && notify.at <= to {
            emit(notify);
            emitted += 1;
        }
    }
    emitted
}

/// Emits notifies in the closed interval `[from, to]`.
fn emit_segment_inclusive(
    notifies: &[AnimNotify],
    from: Tick,
    to: Tick,
    emit: &mut impl FnMut(&AnimNotify),
) -> u32 {
    if to < from {
        return 0;
    }
    let mut emitted = 0;
    for notify in notifies {
        if notify.at >= from && notify.at <= to {
            emit(notify);
            emitted += 1;
        }
    }
    emitted
}

#[cfg(test)]
mod tests {
    use super::*;

    const DURATION: Tick = Tick::new(1_000_000);

    fn notifies() -> Vec<AnimNotify> {
        vec![
            AnimNotify::gameplay("start", Tick::new(100_000)),
            AnimNotify::gameplay("middle", Tick::new(500_000)),
            AnimNotify::cosmetic("late", Tick::new(900_000)),
        ]
    }

    fn cursor_at(local: Tick) -> NotifyCursor {
        let mut cursor = NotifyCursor::new();
        cursor.prime(local);
        cursor
    }

    #[test]
    fn plain_forward_pass_emits_each_notify_once() {
        let mut cursor = cursor_at(Tick::ZERO);
        let mut names = Vec::new();
        let emitted = cursor.crossed(DURATION, Tick::new(1_000_000), false, &notifies(), |n| {
            names.push(n.name.to_string());
        });
        assert_eq!(emitted, 3);
        assert_eq!(names, vec!["start", "middle", "late"]);
    }

    #[test]
    fn crossing_the_same_notify_twice_needs_a_second_pass() {
        let mut cursor = cursor_at(Tick::new(400_000));
        let mut count = 0_u32;
        // Two frames that both stay before `middle` must not fire it twice.
        cursor.crossed(DURATION, Tick::new(450_000), false, &notifies(), |_| {});
        count += cursor.crossed(DURATION, Tick::new(499_999), false, &notifies(), |_| {});
        assert_eq!(count, 0);
        count += cursor.crossed(DURATION, Tick::new(500_000), false, &notifies(), |_| {});
        assert_eq!(count, 1);
        let repeated = cursor.crossed(DURATION, Tick::new(500_000), false, &notifies(), |_| {});
        assert_eq!(
            repeated, 0,
            "the same frame never re-fires a crossed notify"
        );
    }

    #[test]
    fn priming_never_retro_fires() {
        let mut cursor = NotifyCursor::new();
        cursor.prime(Tick::new(600_000));
        let emitted = cursor.crossed(DURATION, Tick::new(700_000), false, &notifies(), |_| {});
        assert_eq!(emitted, 0);
    }

    #[test]
    fn loop_wrap_fires_the_start_notify_once_per_pass() {
        let mut cursor = cursor_at(Tick::new(950_000));
        let mut fired = Vec::new();
        let two = vec![
            AnimNotify::gameplay("start", Tick::ZERO),
            AnimNotify::gameplay("late", Tick::new(950_000)),
        ];
        cursor.crossed(DURATION, Tick::new(50_000), true, &two, |n| {
            fired.push(n.name.to_string());
        });
        assert_eq!(fired, vec!["start"]);
        // A notify exactly at the wrap point is not double-fired.
        cursor.crossed(DURATION, Tick::new(100_000), true, &two, |_| {});
        assert_eq!(fired.len(), 1);
    }

    #[test]
    fn oversized_window_counts_as_one_pass() {
        let mut cursor = cursor_at(Tick::ZERO);
        let mut count = 0;
        count += cursor.crossed(
            DURATION,
            Tick::new(DURATION.raw() * 3),
            true,
            &notifies(),
            |_| {},
        );
        assert_eq!(count, 3);
    }

    #[test]
    fn zero_duration_clip_never_emits() {
        let mut cursor = cursor_at(Tick::ZERO);
        let emitted = cursor.crossed(Tick::ZERO, Tick::new(10), false, &notifies(), |_| {});
        assert_eq!(emitted, 0);
    }
}
