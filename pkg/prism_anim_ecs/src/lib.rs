//! `prism_anim_ecs` — the ECS integration layer of Prism's animation engine.
//!
//! The layer turns the pure animation crates into a `PostUpdate` pipeline: it
//! owns registered assets, keeps one compiled-plan evaluator per animated
//! entity, drives clip time from a fixed tick, and writes the result into the
//! entity's joint [`Transform`](prism_transform::Transform) components.
//!
//! # Layers
//!
//! - [`AnimationAssets`] — skeleton, plan and clip storage with typed handles.
//!   Registration validates joint counts, names and cross-references, and a
//!   failed registration leaves the store unchanged.
//! - [`AnimationPlayer`] — one animated entity: skeleton, plan, patch, pose,
//!   history, phases and the joint entities to write.
//! - [`AnimationEvaluator`] — the compiled-plan evaluator, rebuilt only when the
//!   plan handle changes.
//! - [`AnimationSlots`] — up to eight slots that crossfade into the plan's blend
//!   node, plus montage requests, section jumps and notify cursors.
//! - [`AnimationTime`] — the fixed tick the host advances explicitly.
//! - [`AnimationEvents`] / [`AnimationDiagnostics`] — outputs and counters.
//! - [`AnimationPlugin`] — installs resources and the five ordered system sets.
//!
//! # Invariants
//!
//! 1. **Single writer.** [`write_transforms`] is the only system that writes an
//!    animated joint's `Transform`. Nothing else in the crate touches one.
//! 2. **Change-detection friendly.** `Resolve` compares the pose against the
//!    component and skips identical writes, so a static pose does not mark every
//!    joint changed on every frame.
//! 3. **Simulated bones are owned by the simulator.** A joint entity carrying
//!    [`DrivenBySim`] is skipped by `Resolve`.
//! 4. **No wall clock.** Time only enters through [`AnimationTime`], advanced by
//!    the host. Systems never read the system clock, so a replay is
//!    deterministic.
//! 5. **No panics for missing data.** An unknown handle, a clip from another
//!    skeleton or a joint without a `Transform` is counted in
//!    [`AnimationDiagnostics`] and skipped; it never aborts the frame.
//! 6. **Steady-state allocation freedom.** A player evaluates into the pose,
//!    patch and history storage it already owns, and `Advance` drains queued
//!    commands through a `Local` buffer that keeps its capacity, so a frame that
//!    applies commands allocates nothing for the transfer. The remaining
//!    allocations are one-time (the evaluator materialisation) or owned by
//!    `prism_ecs` itself (command queue, schedule scratch), not by this crate.
//! 7. **Deterministic output.** [`finalize_frame`] sorts events by
//!    `(entity, sequence)`, so two worlds fed identical input emit identical
//!    event sequences.
//!
//! # Minimal wiring
//!
//! ```ignore
//! use prism_anim_ecs::prelude::*;
//!
//! let mut app = prism_app::App::new();
//! app.add_plugins(AnimationPlugin::default());
//! app.add_systems(
//!     prism_app::PostUpdate,
//!     prism_transform::ecs::transform_system.after(AnimationSet::Finalize),
//! );
//! ```
//!
//! Hosts that do not use [`prism_app::App`] can drive the same systems directly
//! from a [`prism_ecs::world::World`] with a manually built schedule; the
//! systems only need the resources the plugin installs.
//!
//! # Not implemented here
//!
//! Skinning, LOD selection, root motion extraction and IK solving live in their
//! own crates. The layer exposes the pose and the joint entities; it does not
//! upload anything to a renderer.

#![forbid(unsafe_code)]

extern crate alloc;

pub mod assets;
pub mod components;
pub mod config;
pub mod diagnostics;
pub mod events;
pub mod handle;
pub mod notify;
pub mod plugin;
pub mod slots;
pub mod systems;
pub mod time;

pub use assets::AnimationAssets;
pub use components::{AnimationEvaluator, AnimationPlayer, DrivenBySim};
pub use config::AnimationConfig;
pub use diagnostics::AnimationDiagnostics;
pub use events::{AnimNotifyEvent, AnimationEvents};
pub use handle::{ClipHandle, PlanHandle, SkeletonHandle};
pub use notify::{AnimNotify, NotifyCursor, NotifyKind};
pub use plugin::{AnimationPlugin, AnimationSet};
pub use slots::{AnimationSlots, LoopMode, MontageMode, SlotCommand, SlotState};
pub use systems::{
    apply_slot_commands, begin_frame, ensure_evaluators, evaluate_players, finalize_frame,
    write_transforms,
};
pub use time::{scaled_delta, AnimationTime};

/// Common imports for hosts and tests.
pub mod prelude {
    pub use crate::assets::AnimationAssets;
    pub use crate::components::{AnimationEvaluator, AnimationPlayer, DrivenBySim};
    pub use crate::config::AnimationConfig;
    pub use crate::diagnostics::AnimationDiagnostics;
    pub use crate::events::{AnimNotifyEvent, AnimationEvents};
    pub use crate::handle::{ClipHandle, PlanHandle, SkeletonHandle};
    pub use crate::notify::{AnimNotify, NotifyCursor, NotifyKind};
    pub use crate::plugin::{AnimationPlugin, AnimationSet};
    pub use crate::slots::{AnimationSlots, LoopMode, MontageMode, SlotCommand, SlotState};
    pub use crate::time::AnimationTime;
}
