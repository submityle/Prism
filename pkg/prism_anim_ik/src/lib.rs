//! Deterministic, panic-free IK and procedural correction solvers.
//!
//! Implements the procedural half of the animation post chain described in
//! `docs/prism_animation_engine_design_zh.md` §9 (程序化修正与查询契约):
//!
//! | Design node | Type |
//! | --- | --- |
//! | `TwoBoneIK` | [`TwoBoneIk`] |
//! | `FootContact` | [`FootPlacement`] |
//! | `LookAt` / `AimOffset` | [`Aim`] |
//!
//! # Solver order
//!
//! [`TwoBoneIk`] first (fix limb lengths), then [`Aim`] (orient), then
//! [`FootPlacement`] (pin the planted foot), matching the design's post order.
//! Foot placement translates the foot joint, so re-running [`TwoBoneIk`] on
//! `hip -> knee -> ankle` afterwards restores the chain.
//!
//! # Invariants (crate-wide)
//!
//! - **No panics, no `NaN`.** Every solver validates its input and returns
//!   [`IkError`] through [`IkResult`]; out-of-range joints, degenerate bones and
//!   non-finite values are values, not aborts. Downstream `NaN` is worse than a
//!   missing pose, so nothing unvalidated is ever written.
//! - **Deterministic.** The same inputs produce bit-identical outputs (fixed
//!   operation order, no data-dependent reductions, no iteration caps to tune),
//!   which is what makes the post chain replayable in network-synced sessions.
//! - **Author authority.** Corrective nodes only act where the animation says
//!   they may: planted contacts are corrected, airborne ones are left exactly as
//!   authored (design §9.3).
//! - **Rotations only, unless stated.** [`TwoBoneIk::solve_pose`] and
//!   [`Aim::solve_pose`] write local rotations and preserve translation/scale;
//!   [`FootPlacement::apply`] writes a vertical translation by design and says
//!   so in its documentation.
//! - **Typed errors with stable codes.** [`IkError::code`] returns machine-
//!   readable `IK_*` strings and [`IkError`] converts into
//!   [`prism_anim_core::AnimError`] so the runtime degrades a broken solve like a
//!   broken asset.
//!
//! # Example
//!
//! ```
//! use prism_anim_ik::{LimbLengths, TwoBoneIk};
//! use prism_math::Vec3;
//!
//! let lengths = LimbLengths::new(0.5, 0.5).unwrap();
//! let solution = TwoBoneIk::new()
//!     .solve(lengths, Vec3::ZERO, Vec3::new(0.6, 0.4, 0.0), Vec3::Z)
//!     .unwrap();
//! assert!(solution.end_error < 1e-5);
//! ```

#![forbid(unsafe_code)]

pub mod aim;
pub mod error;
pub mod foot;
pub mod math;
pub mod space;
pub mod two_bone;

pub use aim::{Aim, AimSolution};
pub use error::{IkError, IkResult};
pub use foot::{
    ClosureGround, ContactKind, ContactMarker, ContactState, ContactTrack, FlatGround,
    FootCorrection, FootPlacement, FootPlacementConfig, GroundQuery, resolve_state,
};
pub use math::rotation_between;
pub use space::ModelSpace;
pub use two_bone::{BendLimit, IkSolution, LimbLengths, TwoBoneIk};
