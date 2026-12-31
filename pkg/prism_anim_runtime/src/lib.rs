//! `prism_anim_runtime` — the L2 evaluation kernel: plans, graphs, blending and
//! inertialization.
//!
//! The crate is the pure-math half of the animation engine's P3 `Evaluate`
//! phase (design §3.2). It consumes a compiled instruction stream plus a small
//! per-frame patch and produces a local-space [`Pose`](prism_anim_core::Pose)
//! that P4 resolves to model space. It never touches the ECS, never reads a
//! wall clock (design §4.4) and never allocates while evaluating.
//!
//! # Modules
//!
//! - [`plan`]: the two-part front end — a [`plan::PlanTemplate`] compiled once
//!   per graph structure and a [`plan::PlanPatch`] rewritten every frame.
//! - [`eval`]: [`eval::Evaluator`], the interpreter that walks the instruction
//!   stream into a double-buffered output pose and feeds the pose history.
//! - [`graph`]: the [`graph::AnimGraph`] authoring surface and its compiler.
//! - [`blend`]: allocation-free pose kernels (weighted blend, additive apply,
//!   joint-mask override, 1D blend space).
//! - [`inertialize`]: the degree-5 decay basis and the [`inertialize::Inertializer`].
//! - [`phase`]: exact rational slot phases, [`phase::PhaseSync`] correction and
//!   montage section jumps.
//! - [`clip`]: [`clip::PoseClip`], the runtime-facing sampled clip.
//!
//! # Invariants
//!
//! - **SSA instruction stream.** Every pose slot is written exactly once, and
//!   reads always precede writes. [`plan::PlanBuilder::finish`] proves both
//!   properties and rejects a plan that violates them.
//! - **Allocation only at plan build.** Building a [`plan::PlanTemplate`], an
//!   [`eval::Evaluator`] or a [`clip::PoseClip`] allocates. Everything on the
//!   evaluation path (sample, blend, additive, mask, inertialize, phase) writes
//!   into preallocated scratch and is therefore allocation free; see the
//!   `no_alloc` integration test (`tests/no_alloc.rs`) for the measured count.
//! - **Determinism.** The instruction stream is linear, every kernel is a
//!   fixed-order scalar loop, and nothing consults hash iteration order, time
//!   or randomness. Re-evaluating the same plan against the same context and
//!   clip data yields a bit-identical pose.
//! - **No panics.** Malformed graphs, dangling clip/mask references, zero joint
//!   counts and out-of-range section indices all surface as
//!   [`AnimError`](prism_anim_core::AnimError) values. There is no `unwrap`,
//!   `expect`, `panic!` or `unsafe` in this crate.
//! - **Integer time.** Time is [`Tick`](prism_anim_core::Tick) everywhere; the
//!   only floats are the interpolation weights derived from it. Slot phases are
//!   exact rationals ([`phase::RationalPhase`]), never accumulated `f32`.
//!
//! # Forward compatibility
//!
//! A graph node whose [`TypeId`](prism_anim_core::TypeId) this build does not
//! know compiles to [`plan::Instr::PassThrough`]: its first input pose is
//! forwarded untouched and the unknown id is recorded in
//! [`plan::PlanTemplate::unknown_type_ids`] for diagnostics (design §21.2,
//! `EXT-01`).
#![forbid(unsafe_code)]

pub mod blend;
pub mod blend_space;
pub mod clip;
pub mod crowd;
pub mod eval;
pub mod graph;
pub mod inertialize;
pub mod lod;
pub mod phase;
pub mod plan;
pub mod root_motion;

pub use blend::{apply_additive, apply_mask, blend_space_weights, blend_two, blend_weighted};
pub use blend_space::{
    BlendSpace2D, BlendSpace2DSample, BlendSpace2DWeights, BlendTriangle, SampleWeight,
};
pub use clip::{Channel, ClipTrack, PoseClip};
pub use crowd::{phase_offset, phase_offsets, PHASE_DENOMINATOR};
pub use eval::{EvalContext, EvalStats, Evaluator};
pub use graph::{AnimGraph, CompiledPlan, FrozenGraph, NodeDef, NodeKind, type_ids};
pub use inertialize::{
    DEFAULT_DURATION, InertializeSettings, Inertializer, basis, basis_derivative,
    basis_second_derivative, decay, decay_derivative, velocity_basis, velocity_basis_derivative,
};
pub use lod::{
    JointLod, LodLevel, LodPolicy, LodState, LodTransition, UroBlend, UroDecision, UroScheduler,
    DESIGN_HYSTERESIS,
};
pub use phase::{PhaseSync, RationalPhase, SlotPhases};
pub use root_motion::{RootMotionDelta, extract, extract_into};
pub use plan::{
    ClipRef, InertializeSlot, IndexSlot, Instr, MaskRef, OperandRange, PatchSlot, PlanBuilder,
    PlanPatch, PlanTemplate, PoseSlot, ScalarRange, SectionRange,
};
