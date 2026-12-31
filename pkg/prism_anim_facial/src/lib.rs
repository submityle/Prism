//! `prism_anim_facial` — facial animation for Prism's animation engine.
//!
//! The crate implements design §11 ("面部与形变"): a layered blendshape model
//! with pose-space correctives, jaw/eye bone drivers, deterministic
//! micro-saccades and blinks, and offline phoneme-driven lip-sync.
//!
//! # Pipeline
//!
//! 1. [`rig::FaceRig`] owns the morph-target table (names, stable
//!    [`rig::MorphId`]s, neutral-space per-vertex `Vec3` deltas in `SoA`
//!    planes) plus the optional jaw and eye bones. Registration validates the
//!    asset and reports typed [`error::FaceError`]s instead of panicking.
//! 2. [`blendshape::BlendshapeSolver`] evaluates the layered weight model:
//!    a base layer, additive layers gated by [`mask::TargetMask`], an
//!    override layer, then [`corrective::CorrectiveTable`] rules. The result
//!    is clamped, optionally normalised to `Σ = 1`, and accumulated into a
//!    per-vertex delta buffer and a blended mesh.
//! 3. [`gaze::GazeSolver`], [`blink::BlinkDriver`] and [`jaw::JawSolver`]
//!    produce the bone-space channels; [`viseme::VisemeTrack`] produces the
//!    lip-sync weights those channels are driven from.
//!
//! # Invariants (checked by the test suite)
//!
//! - `#![forbid(unsafe_code)]`; no `unwrap`/`expect`/`panic!` outside tests.
//! - Weight solving, corrective evaluation, viseme sampling and saccade
//!   sampling never allocate: all buffers are sized in a constructor.
//! - A zero weight is a bit-exact no-op: its target is skipped, so a fully
//!   zero weight set reproduces the neutral mesh bit for bit.
//! - Every driver is deterministic. Blink and saccade schedules derive from a
//!   caller-supplied seed and tick, never from wall-clock time or an RNG
//!   dependency.
//! - Face data does not enter the body pose path: the crate exchanges
//!   `Vec3` deltas, [`prism_anim_core::JointIndex`] handles and weights, and
//!   never touches a `Pose`.
//!
//! # Budget
//!
//! Design §11.2 caps the main character's face at 0.25 ms CPU per frame on
//! T0. All per-frame loops in this crate are fixed-order scalar loops over
//! contiguous `f32` planes and touch only the targets whose weight is
//! non-zero.

#![forbid(unsafe_code)]

extern crate alloc;

pub mod blink;
pub mod blendshape;
pub mod corrective;
pub mod error;
pub mod gaze;
pub mod jaw;
pub mod mask;
pub mod rig;
pub mod viseme;
mod util;

pub use blink::BlinkDriver;
pub use blendshape::{AdditiveLayer, BlendInput, BlendedMesh, BlendshapeSolver, OverrideSet};
pub use corrective::{
    CorrectiveRule, CorrectiveTable, DEFAULT_ACTIVATION_BAND, MAX_RBF_PROBES, MAX_RBF_TARGETS,
    RbfCorrective, RbfProbe,
};
pub use error::FaceError;
pub use gaze::{
    EyeAngles, EyeLimits, EyeRig, EyeSide, GazeSolution, GazeSolver, HeadFrame, Saccade,
    SaccadeDriver,
};
pub use jaw::{AmplitudeJaw, JawPose, JawSolver};
pub use mask::TargetMask;
pub use rig::{
    DeltaView, FaceRig, JawBone, MAX_CORRECTIVES, MAX_MORPH_TARGETS, MAX_VERTICES, MorphId,
    MorphTarget,
};
pub use viseme::{
    MAX_ACTIVE_KEYS, MAX_VISEME_KEYS, PHONEME_TABLE, VISEME_COUNT, Viseme, VisemeKey, VisemeTrack,
    VisemeWeights, viseme_for_phoneme,
};
