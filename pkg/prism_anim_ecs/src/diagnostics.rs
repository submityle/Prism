//! Counters the layer exposes to tests, telemetry and debugging overlays.
//!
//! # Invariants
//!
//! - Every counter is monotonic for the life of the resource; the only way to
//!   reset them is the explicit [`AnimationDiagnostics::reset`] call, which a
//!   test performs between measured windows.
//! - Nothing in this crate logs. A condition that a caller cares about is
//!   counted here, so a test can assert on it without capturing output.
//! - Counters saturate, so a long session cannot wrap a diagnostic to zero.
//!
//! Frame-level counters (`players_evaluated`, `joint_writes`, `frame_events`)
//! are cleared by the `Prepare` system each frame; lifetime counters
//! (`evaluator_rebuilds`, `missing_assets`, `notify_drops`,
//! `budget_exceedances`) accumulate until an explicit reset.

use prism_ecs::prelude::Resource;

/// Diagnostic counters for the animation ECS layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnimationDiagnostics {
    /// Players evaluated in the current frame.
    pub players_evaluated: u32,
    /// Players skipped because they were inactive or unbound.
    pub players_skipped: u32,
    /// Evaluators rebuilt because the player's plan changed (lifetime).
    pub evaluator_rebuilds: u64,
    /// Handles that did not resolve to an asset (lifetime).
    pub missing_assets: u64,
    /// Notify events dropped by the frame budget (lifetime).
    pub notify_drops: u64,
    /// Frames that exceeded a configured budget (lifetime).
    pub budget_exceedances: u64,
    /// Joint transforms written in the current frame.
    pub joint_writes: u32,
    /// Joints skipped because a simulator owns them (`DrivenBySim`).
    pub sim_driven_skips: u32,
    /// Notify events published in the current frame.
    pub frame_events: u32,
    /// Evaluator instructions executed in the current frame.
    pub instructions: u64,
}

impl AnimationDiagnostics {
    /// Clears the per-frame counters, keeping lifetime counters intact.
    pub fn begin_frame(&mut self) {
        self.players_evaluated = 0;
        self.players_skipped = 0;
        self.joint_writes = 0;
        self.sim_driven_skips = 0;
        self.frame_events = 0;
        self.instructions = 0;
    }

    /// Clears every counter, per-frame and lifetime.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Adds a missing-asset report, saturating.
    pub fn record_missing_asset(&mut self, reports: u64) {
        self.missing_assets = self.missing_assets.saturating_add(reports);
    }

    /// Adds a notify-drop report, saturating.
    pub fn record_notify_drops(&mut self, drops: u64) {
        self.notify_drops = self.notify_drops.saturating_add(drops);
    }

    /// Adds an evaluator rebuild, saturating.
    pub fn record_rebuild(&mut self) {
        self.evaluator_rebuilds = self.evaluator_rebuilds.saturating_add(1);
    }

    /// Records a frame that exceeded a budget, saturating.
    pub fn record_budget_exceedance(&mut self) {
        self.budget_exceedances = self.budget_exceedances.saturating_add(1);
    }
}

impl Resource for AnimationDiagnostics {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn begin_frame_keeps_lifetime_counters() {
        let mut diagnostics = AnimationDiagnostics {
            players_evaluated: 3,
            joint_writes: 9,
            ..AnimationDiagnostics::default()
        };
        diagnostics.record_rebuild();
        diagnostics.record_missing_asset(2);
        diagnostics.record_notify_drops(1);
        diagnostics.record_budget_exceedance();

        diagnostics.begin_frame();

        assert_eq!(diagnostics.players_evaluated, 0);
        assert_eq!(diagnostics.joint_writes, 0);
        assert_eq!(diagnostics.evaluator_rebuilds, 1);
        assert_eq!(diagnostics.missing_assets, 2);
        assert_eq!(diagnostics.notify_drops, 1);
        assert_eq!(diagnostics.budget_exceedances, 1);
    }

    #[test]
    fn counters_saturate() {
        let mut diagnostics = AnimationDiagnostics {
            missing_assets: u64::MAX,
            ..AnimationDiagnostics::default()
        };
        diagnostics.record_missing_asset(1);
        assert_eq!(diagnostics.missing_assets, u64::MAX);
    }

    #[test]
    fn reset_clears_everything() {
        let mut diagnostics = AnimationDiagnostics::default();
        diagnostics.record_rebuild();
        diagnostics.reset();
        assert_eq!(diagnostics, AnimationDiagnostics::default());
    }
}
