//! Schedule wiring: [`AnimationSet`] and [`AnimationPlugin`].
//!
//! # Ordering contract
//!
//! The plugin installs one strict `PostUpdate` chain:
//!
//! ```text
//! Prepare -> Advance -> Evaluate -> Resolve -> Finalize
//! ```
//!
//! `Resolve` is the only writer of joint [`Transform`](prism_transform::Transform)
//! values, so anything that needs propagated world transforms must run after
//! [`AnimationSet::Finalize`]. Transform propagation has no exported system set
//! of its own, so the host states that edge explicitly:
//!
//! ```ignore
//! app.add_systems(
//!     PostUpdate,
//!     prism_transform::ecs::transform_system.after(AnimationSet::Finalize),
//! );
//! ```
//!
//! # Invariants
//!
//! - [`AnimationPlugin::build`] never panics and never overwrites a resource the
//!   host already inserted; a missing resource is created with its default.
//! - The five systems are registered exactly once per `build`, all inside
//!   `PostUpdate`, so the layer works on any schedule that runs `PostUpdate`
//!   once per tick.
//! - Resource defaults make the layer inert rather than broken: with no
//!   [`AnimationAssets`](crate::AnimationAssets) content and no
//!   [`AnimationPlayer`](crate::AnimationPlayer) entities the systems do nothing.

use prism_app::{App, Plugin, PostUpdate};
use prism_ecs::prelude::IntoSystemConfigs;
use prism_ecs::prelude::SystemSet;

use crate::assets::AnimationAssets;
use crate::config::AnimationConfig;
use crate::diagnostics::AnimationDiagnostics;
use crate::events::AnimationEvents;
use crate::systems::{
    apply_slot_commands, begin_frame, evaluate_players, finalize_frame, write_transforms,
};
use crate::time::AnimationTime;

/// Ordered anchors of the animation `PostUpdate` pipeline.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, SystemSet)]
pub enum AnimationSet {
    /// Frame reset: clears the previous frame's events.
    Prepare,
    /// Applies queued gameplay commands to slot state.
    Advance,
    /// Evaluates every player's plan into its pose.
    Evaluate,
    /// Writes joint transforms; the only `Transform` writer of the layer.
    Resolve,
    /// Sorts published events and applies the frame budgets.
    Finalize,
}

/// Production assembly for the animation ECS layer.
///
/// ```ignore
/// app.add_plugins(AnimationPlugin::default());
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct AnimationPlugin {
    config: AnimationConfig,
}

impl AnimationPlugin {
    /// Creates a plugin that installs `config` when the host has not already
    /// inserted its own [`AnimationConfig`].
    #[must_use]
    pub const fn new(config: AnimationConfig) -> Self {
        Self { config }
    }

    /// Configuration this plugin will install.
    #[must_use]
    pub const fn config(&self) -> AnimationConfig {
        self.config
    }
}

impl Plugin for AnimationPlugin {
    fn build(&self, app: &mut App) {
        {
            let world = app.world_mut();
            world.init_resource::<AnimationAssets>();
            world.init_resource::<AnimationEvents>();
            world.init_resource::<AnimationDiagnostics>();
            world.init_resource::<AnimationTime>();
            if !world.contains_resource::<AnimationConfig>() {
                world.insert_resource(self.config);
            }
        }

        app.add_systems(
            PostUpdate,
            (
                begin_frame.in_set(AnimationSet::Prepare),
                apply_slot_commands.in_set(AnimationSet::Advance),
                evaluate_players.in_set(AnimationSet::Evaluate),
                write_transforms.in_set(AnimationSet::Resolve),
                finalize_frame.in_set(AnimationSet::Finalize),
            )
                .chain(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_installs_every_resource_without_host_setup() {
        let mut app = App::new();
        app.add_plugins(AnimationPlugin::default());
        let world = app.world();
        assert!(world.contains_resource::<AnimationAssets>());
        assert!(world.contains_resource::<AnimationEvents>());
        assert!(world.contains_resource::<AnimationDiagnostics>());
        assert!(world.contains_resource::<AnimationTime>());
        assert!(world.contains_resource::<AnimationConfig>());
    }

    #[test]
    fn host_configuration_wins_over_the_plugin_default() {
        let mut app = App::new();
        app.insert_resource(AnimationConfig {
            max_players: 7,
            ..AnimationConfig::default()
        });
        app.add_plugins(AnimationPlugin::default());
        assert_eq!(app.world().resource::<AnimationConfig>().max_players, 7);
    }

    #[test]
    fn plugin_configuration_is_used_when_the_host_has_none() {
        let mut app = App::new();
        app.add_plugins(AnimationPlugin::new(AnimationConfig {
            max_players: 3,
            ..AnimationConfig::default()
        }));
        assert_eq!(app.world().resource::<AnimationConfig>().max_players, 3);
    }
}
