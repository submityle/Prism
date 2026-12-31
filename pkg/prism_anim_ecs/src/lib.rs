//! `prism_anim_ecs` — the ECS integration layer of Prism's animation engine.
//!
//! The layer turns the pure animation crates into a `PostUpdate` pipeline: it
//! owns registered assets, keeps one compiled-plan evaluator per animated
//! entity, drives clip time from a fixed tick, and writes the result into the
//! entity's joint [`Transform`](prism_transform::Transform) components. It also
//! wires the two libraries that used to sit outside the frame pipeline: root
//! motion extraction ([`RootMotionPlayer`]) and facial animation
//! ([`FacialPlayer`], [`FacialAssets`], [`FacialOutput`]).
//!
//! # Layers
//!
//! - [`AnimationAssets`] — skeleton, plan and clip storage with typed handles.
//!   Registration validates joint counts, names and cross-references, and a
//!   failed registration leaves the store unchanged.
//! - [`FacialAssets`] — the same registry for [`FaceRig`](prism_anim_facial::FaceRig).
//! - [`AnimationPlayer`] — one animated entity: skeleton, plan, patch, pose,
//!   history, phases and the joint entities to write.
//! - [`AnimationEvaluator`] — the compiled-plan evaluator, rebuilt only when the
//!   plan handle changes.
//! - [`AnimationSlots`] — up to eight slots that crossfade into the plan's blend
//!   node, plus montage requests, section jumps and notify cursors.
//! - [`RootMotionPlayer`] / [`RootMotionReport`] — per-frame root displacement
//!   extracted from a clip and applied to the character entity.
//! - [`FacialPlayer`] / [`FacialOutput`] — one face advanced on the same clock
//!   as the body, from a rig, a viseme track, a blink driver, a gaze solver and
//!   a jaw solver.
//! - [`AnimationTime`] — the fixed tick the host advances explicitly.
//! - [`AnimationEvents`] / [`AnimationDiagnostics`] — outputs and counters.
//! - [`AnimationPlugin`] — installs resources and the ordered system sets.
//!
//! # Invariants
//!
//! 1. **One writer set.** `Resolve` is the only place the layer writes a
//!    `Transform`: [`write_transforms`] for animated joints and
//!    [`apply_root_motion`] for the character entity itself. No other system
//!    touches one.
//! 2. **Change-detection friendly.** `Resolve` compares the pose against the
//!    component and skips identical writes, so a static pose does not mark every
//!    joint changed on every frame. A zero root-motion delta is skipped for the
//!    same reason: applying it would only normalise the rotation by a rounding
//!    error.
//! 3. **Simulated bones are owned by the simulator.** A joint entity carrying
//!    [`DrivenBySim`] is skipped by `Resolve`.
//! 4. **The root joint does not double-apply.** A [`RootMotionPlayer`] with
//!    `apply_to_character == true` owns the character `Transform` and has the
//!    root joint of the paired [`AnimationPlayer`] reset to its rest pose before
//!    the joints are written, so a clip may author the root track freely. See
//!    [`root_motion`] for the full contract.
//! 5. **Body and face share one clock.** [`advance_facial_players`] runs inside
//!    `Evaluate`, immediately after [`evaluate_players`], and reads the same
//!    [`AnimationTime`]. A frozen clock therefore freezes both, and the pair
//!    cannot drift a frame apart.
//! 6. **No wall clock.** Time only enters through [`AnimationTime`], advanced by
//!    the host. Systems never read the system clock, so a replay is
//!    deterministic — including the face, whose blink driver is seeded and whose
//!    viseme track is sampled at the player's own tick.
//! 7. **No panics for missing data.** An unknown handle, a clip from another
//!    skeleton or a joint without a `Transform` is counted in
//!    [`AnimationDiagnostics`] and skipped; it never aborts the frame.
//! 8. **Steady-state allocation freedom.** A player evaluates into the pose,
//!    patch and history storage it already owns; a root-motion player extracts
//!    into a preallocated scratch pose; a face solves into a preallocated solver,
//!    additive layer and output buffer. `Advance` drains queued commands through
//!    a `Local` buffer that keeps its capacity. The remaining allocations are
//!    one-time (evaluator and output materialisation, a rig or clip rebind) or
//!    owned by `prism_ecs` itself, not by this crate.
//! 9. **Deterministic output.** [`finalize_frame`] sorts events by
//!    `(entity, sequence)`, so two worlds fed identical input emit identical
//!    event sequences and identical facial weights.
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
//! Skinning, LOD selection and IK solving live in their own crates. The root
//! motion *algorithm* lives in [`prism_anim_runtime`] and the facial *solvers* in
//! [`prism_anim_facial`]; this layer only wires them into the chain and owns the
//! per-entity state. It does not upload anything to a renderer.

#![forbid(unsafe_code)]

extern crate alloc;

pub mod assets;
pub mod components;
pub mod config;
pub mod diagnostics;
pub mod events;
pub mod facial;
pub mod handle;
pub mod notify;
pub mod plugin;
pub mod root_motion;
pub mod slots;
pub mod systems;
pub mod time;

pub use assets::AnimationAssets;
pub use components::{AnimationEvaluator, AnimationPlayer, DrivenBySim};
pub use config::AnimationConfig;
pub use diagnostics::AnimationDiagnostics;
pub use events::{AnimNotifyEvent, AnimationEvents};
pub use facial::{
    advance_facial_players, ensure_facial_outputs, FacialAssets, FacialGaze, FacialOutput,
    FacialPlayer,
};
pub use handle::{ClipHandle, PlanHandle, RigHandle, SkeletonHandle};
pub use notify::{AnimNotify, NotifyCursor, NotifyKind};
pub use plugin::{AnimationPlugin, AnimationSet};
pub use root_motion::{
    apply_root_motion, ensure_root_motion_reports, extract_root_motion, suppress_root_joints,
    RootMotionPlayer, RootMotionReport,
};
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
    pub use crate::facial::{FacialAssets, FacialGaze, FacialOutput, FacialPlayer};
    pub use crate::handle::{ClipHandle, PlanHandle, RigHandle, SkeletonHandle};
    pub use crate::notify::{AnimNotify, NotifyCursor, NotifyKind};
    pub use crate::plugin::{AnimationPlugin, AnimationSet};
    pub use crate::root_motion::{RootMotionPlayer, RootMotionReport};
    pub use crate::slots::{AnimationSlots, LoopMode, MontageMode, SlotCommand, SlotState};
    pub use crate::time::AnimationTime;
}
