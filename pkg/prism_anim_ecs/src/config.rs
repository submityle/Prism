//! Runtime configuration for the animation ECS layer.
//!
//! # Invariants
//!
//! - [`AnimationConfig`] is plain data: reading it never allocates and never
//!   depends on the world, so any system may take it as a shared resource.
//! - Slot capacity is clamped to the runtime's own bound
//!   ([`MAX_SLOTS_PER_CHARACTER`]); a host cannot configure more slots than the
//!   evaluator can represent.
//! - Budgets are advisory caps, never panics. Exceeding one is recorded in
//!   [`AnimationDiagnostics`](crate::AnimationDiagnostics) so tests and
//!   telemetry can see it, while the simulation keeps running.

use prism_anim_core::ids::MAX_SLOTS_PER_CHARACTER;
use prism_anim_runtime::InertializeSettings;
use prism_ecs::prelude::Resource;

/// Tuning for the animation ECS layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationConfig {
    /// Transition settings used when a slot starts a timed transition.
    pub inertialize: InertializeSettings,
    /// Maximum number of simultaneous animation slots per character (≤ 8).
    pub max_slots: u8,
    /// Budget on the number of players evaluated per frame.
    pub max_players: u32,
    /// Budget on the number of notify events a single frame may publish.
    pub max_frame_events: u32,
    /// Budget on the evaluator instructions a single frame may execute.
    pub max_instructions_per_frame: u64,
}

impl Default for AnimationConfig {
    fn default() -> Self {
        Self {
            inertialize: InertializeSettings::default(),
            max_slots: MAX_SLOTS_PER_CHARACTER,
            max_players: 4096,
            max_frame_events: 512,
            max_instructions_per_frame: 65_536,
        }
    }
}

impl AnimationConfig {
    /// Slot capacity clamped to the runtime limit.
    #[must_use]
    pub fn slot_capacity(&self) -> u8 {
        self.max_slots.clamp(1, MAX_SLOTS_PER_CHARACTER)
    }

    /// Builds a configuration whose transitions last `duration_ticks`.
    #[must_use]
    pub fn with_transition_ticks(mut self, duration_ticks: i64) -> Self {
        let duration = prism_anim_core::Tick::new(duration_ticks.max(0));
        self.inertialize.duration = duration;
        self.inertialize.max_duration = duration.max(self.inertialize.max_duration);
        self
    }
}

impl Resource for AnimationConfig {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_matches_runtime_limits() {
        let config = AnimationConfig::default();
        assert_eq!(config.slot_capacity(), MAX_SLOTS_PER_CHARACTER);
        assert_eq!(
            config.inertialize.duration,
            prism_anim_runtime::DEFAULT_DURATION
        );
        assert!(config.max_players > 0);
    }

    #[test]
    fn slot_capacity_is_clamped() {
        let empty = AnimationConfig {
            max_slots: 0,
            ..AnimationConfig::default()
        };
        assert_eq!(empty.slot_capacity(), 1);
        let wide = AnimationConfig {
            max_slots: 255,
            ..AnimationConfig::default()
        };
        assert_eq!(wide.slot_capacity(), MAX_SLOTS_PER_CHARACTER);
    }

    #[test]
    fn transition_ticks_are_applied() {
        let config = AnimationConfig::default().with_transition_ticks(250_000);
        assert_eq!(
            config.inertialize.duration,
            prism_anim_core::Tick::new(250_000)
        );
        assert!(config.inertialize.max_duration >= config.inertialize.duration);
    }
}
