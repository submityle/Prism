//! Notify events published to gameplay.
//!
//! # Invariants
//!
//! - Every event carries a `sequence` number that is unique and increasing
//!   within one frame. The number is assigned by [`AnimationEvents::push`], so
//!   it orders events that cross in the same frame independently of the order
//!   in which the ECS happened to visit the entities.
//! - Each event is published exactly once: the cursor that produced it has
//!   already advanced past the notify's tick, so a re-evaluation of the same
//!   frame cannot produce it twice.
//! - `Prepare` clears the list and resets the sequence counter each frame, so
//!   two identical replays produce byte-identical event lists.
//! - After `Finalize` the list is sorted by `(entity, sequence)`, which is the
//!   deterministic order consumers must rely on.

use prism_ecs::prelude::{Entity, Resource};

use crate::notify::AnimNotify;

/// A notify crossed during the current frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimNotifyEvent {
    /// The entity whose animation crossed the notify.
    pub entity: Entity,
    /// The notify that was crossed.
    pub notify: AnimNotify,
    /// Frame-local monotonic sequence number.
    pub sequence: u32,
}

impl AnimNotifyEvent {
    /// The author-facing notify name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.notify.name
    }

    /// Whether the notify is gameplay-authoritative (§23.6).
    #[must_use]
    pub fn is_authoritative(&self) -> bool {
        self.notify.kind.is_authoritative()
    }
}

/// The frame's notify events.
#[derive(Clone, Debug, Default)]
pub struct AnimationEvents {
    events: Vec<AnimNotifyEvent>,
    next_sequence: u32,
}

impl AnimationEvents {
    /// Creates an empty event list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an event and returns its sequence number.
    pub fn push(&mut self, entity: Entity, notify: AnimNotify) -> u32 {
        let sequence = self.next_sequence;
        self.next_sequence = self.next_sequence.saturating_add(1);
        self.events.push(AnimNotifyEvent {
            entity,
            notify,
            sequence,
        });
        sequence
    }

    /// Clears the list and restarts the sequence counter.
    pub fn clear(&mut self) {
        self.events.clear();
        self.next_sequence = 0;
    }

    /// The events in insertion order.
    #[must_use]
    pub fn as_slice(&self) -> &[AnimNotifyEvent] {
        &self.events
    }

    /// Iterates the events in insertion order.
    pub fn iter(&self) -> std::slice::Iter<'_, AnimNotifyEvent> {
        self.events.iter()
    }

    /// Number of events this frame.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Returns `true` when no event was published.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Sorts the events into the deterministic `(entity, sequence)` order.
    pub fn sort_deterministic(&mut self) {
        self.events
            .sort_by_key(|event| (event.entity, event.sequence));
    }

    /// Drops the newest `excess` events after sorting, returning how many were
    /// dropped. The oldest events survive because a missed notify is more
    /// damaging to gameplay than a late one.
    pub fn truncate_to(&mut self, limit: usize) -> u64 {
        if self.events.len() <= limit {
            return 0;
        }
        let overflow = self.events.len() - limit;
        self.events.truncate(limit);
        u64::try_from(overflow).unwrap_or(u64::MAX)
    }
}

impl Resource for AnimationEvents {}

impl<'a> IntoIterator for &'a AnimationEvents {
    type Item = &'a AnimNotifyEvent;
    type IntoIter = std::slice::Iter<'a, AnimNotifyEvent>;

    fn into_iter(self) -> Self::IntoIter {
        self.events.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prism_anim_core::Tick;

    fn entity(index: u32) -> Entity {
        Entity::from_bits((1_u64 << 32) | u64::from(index)).expect("valid entity bits")
    }

    #[test]
    fn sequence_is_monotonic_per_frame() {
        let mut events = AnimationEvents::new();
        assert_eq!(
            events.push(entity(0), AnimNotify::gameplay("a", Tick::ZERO)),
            0
        );
        assert_eq!(
            events.push(entity(0), AnimNotify::gameplay("b", Tick::ZERO)),
            1
        );
        events.clear();
        assert_eq!(
            events.push(entity(1), AnimNotify::gameplay("c", Tick::ZERO)),
            0
        );
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn sorting_is_deterministic() {
        let mut events = AnimationEvents::new();
        events.push(entity(5), AnimNotify::gameplay("five", Tick::ZERO));
        events.push(entity(1), AnimNotify::gameplay("one", Tick::ZERO));
        events.push(entity(5), AnimNotify::gameplay("five-again", Tick::ZERO));
        events.sort_deterministic();
        let keys: Vec<_> = events.iter().map(|e| (e.entity, e.sequence)).collect();
        assert_eq!(keys, vec![(entity(1), 1), (entity(5), 0), (entity(5), 2)]);
    }

    #[test]
    fn budget_keeps_the_oldest_events() {
        let mut events = AnimationEvents::new();
        for i in 0..5 {
            events.push(entity(0), AnimNotify::gameplay(format!("n{i}"), Tick::ZERO));
        }
        let dropped = events.truncate_to(3);
        assert_eq!(dropped, 2);
        let names: Vec<_> = events.iter().map(AnimNotifyEvent::name).collect();
        assert_eq!(names, vec!["n0", "n1", "n2"]);
    }
}
