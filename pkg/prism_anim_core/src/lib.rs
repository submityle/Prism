//! `prism_anim_core` — the data kernel of Prism's animation engine.
//!
//! This crate owns the types every other `prism_anim_*` crate speaks:
//!
//! - [`ids`]: strongly-typed index newtypes (`JointIndex`, `ClipId`, …).
//! - [`time`]: integer [`time::Tick`] time at [`time::TICKS_PER_SECOND`],
//!   rational playback rates with an exact integer accumulator, and wrapped
//!   [`time::Phase`] arithmetic.
//! - [`skeleton`]: joint hierarchy, rest/bind transforms, LOD joint subsets.
//! - [`pose`]: structure-of-arrays pose storage plus blend/add/sub primitives.
//! - [`mask`]: joint bitmasks for additive layers, slots and LOD filtering.
//! - [`curve`]: sorted keyframe curves (Hermite for vectors, slerp for
//!   quaternions) with explicit cyclic support.
//! - [`history`]: the bounded pose ring that inertialization, URO
//!   interpolation and LOD switches all read from.
//! - [`clip`]: clip headers describing duration, joint count and root motion.
//! - [`error`]: the shared [`AnimError`] failure model.
//!
//! # Invariants
//!
//! - Time never uses floats on the authoritative path: [`Tick`] is `i64` and
//!   playback advances through [`time::PlaybackCursor`] with integer maths
//!   only, so two peers feeding the same rates produce identical ticks.
//! - Poses are `SoA` and allocation happens in [`pose::Pose::new`]; per-frame
//!   operations never allocate.
//! - Every validation entry point returns a typed error instead of panicking;
//!   malformed data must be rejected, not trusted.
//! - Sampling is total: every `sample` call answers a value for any tick,
//!   clamping outside the key range and wrapping for cyclic curves.
//!
//! [`Tick`]: time::Tick
//! [`AnimError`]: error::AnimError
#![forbid(unsafe_code)]

extern crate alloc;

pub mod clip;
pub mod curve;
pub mod error;
pub mod history;
pub mod ids;
pub mod mask;
pub mod pose;
pub mod skeleton;
pub mod time;

pub use clip::{AdditiveMode, ClipHeader, RootMotionMode};
pub use curve::{FloatCurve, HermiteCurve, Key, QuatCurve, QuatKey, SampleValue, Vec3Curve};
pub use error::{AnimError, AnimResult};
pub use history::{HistoryEntry, PoseHistory, HISTORY_DEPTH};
pub use ids::{ClipId, JointIndex, NodeId, SlotIndex, SyncMarkerId, TypeId};
pub use mask::JointMask;
pub use pose::Pose;
pub use skeleton::{Joint, JointLod, JointTransform, Skeleton, SkeletonError};
pub use time::{Phase, PlaybackCursor, Rational, Tick, TICKS_PER_SECOND};
