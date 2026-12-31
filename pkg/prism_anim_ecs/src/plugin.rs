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
//! | set | body | face | root motion |
//! | --- | --- | --- | --- |
//! | `Prepare` | `begin_frame` | — | — |
//! | `Advance` | `apply_slot_commands` | — | `extract_root_motion` |
//! | `Evaluate` | `evaluate_players` | `advance_facial_players` | — |
//! | `Resolve` | `write_transforms` | — | `apply_root_motion`, `suppress_root_joints` |
//! | `Finalize` | `finalize_frame` | — | — |
//!
//! Body and face share `Evaluate` and its position in the chain, so in one frame
//! they consume the same [`AnimationTime`](crate::AnimationTime) delta and the
//! face can never drift a frame behind the body it is attached to. Root motion
//! extracts in `Advance` (it needs the same delta) and applies in `Resolve`,
//! after the pose is known and before the joints are written.
//!
//! `Resolve` is the only set that writes a [`Transform`](prism_transform::Transform)
//! — joint transforms through `write_transforms`, the character's own transform
//! through [`apply_root_motion`](crate::apply_root_motion) — so anything that
//! needs propagated world transforms must run after [`AnimationSet::Finalize`].
//! Transform propagation has no exported system set of its own, so the host
//! states that edge explicitly:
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
//! - The nine systems are registered exactly once per `build`, all inside
//!   `PostUpdate`, so the layer works on any schedule that runs `PostUpdate`
//!   once per tick.
//! - Resource defaults make the layer inert rather than broken: with no
//!   [`AnimationAssets`](crate::AnimationAssets) content, no
//!   [`FacialAssets`](crate::FacialAssets) content and no
//!   [`AnimationPlayer`](crate::AnimationPlayer) entities the systems do nothing.

use prism_app::{App, Plugin, PostUpdate};
use prism_ecs::prelude::IntoSystemConfigs;
use prism_ecs::prelude::SystemSet;

use crate::assets::AnimationAssets;
use crate::config::AnimationConfig;
use crate::diagnostics::AnimationDiagnostics;
use crate::events::AnimationEvents;
use crate::facial::{advance_facial_players, FacialAssets};
use crate::root_motion::{apply_root_motion, extract_root_motion, suppress_root_joints};
use crate::systems::{
    apply_slot_commands, begin_frame, evaluate_players, finalize_frame, write_transforms,
};
use crate::time::AnimationTime;

/// Ordered anchors of the animation `PostUpdate` pipeline.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, SystemSet)]
pub enum AnimationSet {
    /// Frame reset: clears the previous frame's events.
    Prepare,
    /// Applies queued gameplay commands to slot state and extracts root motion.
    Advance,
    /// Evaluates every player's plan into its pose, then advances every face.
    Evaluate,
    /// Applies root motion and writes joint transforms: the only `Transform`
    /// writers of the layer.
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
            world.init_resource::<FacialAssets>();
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
                extract_root_motion.in_set(AnimationSet::Advance),
                evaluate_players.in_set(AnimationSet::Evaluate),
                advance_facial_players.in_set(AnimationSet::Evaluate),
                apply_root_motion.in_set(AnimationSet::Resolve),
                suppress_root_joints.in_set(AnimationSet::Resolve),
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
        assert!(world.contains_resource::<FacialAssets>());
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
