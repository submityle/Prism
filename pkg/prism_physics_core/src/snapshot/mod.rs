//! Interpolatable simulation-state snapshots and their transport buffers.
//!
//! M2.5 decouples the physics tick rate from the render frame rate. To do that
//! without visual jitter, the renderer never reads live solver state directly;
//! instead the pipeline publishes an immutable [`pose::BodyPose`]-per-body
//! [`StateSnapshot`] after every fixed physics step, and the renderer
//! interpolates between the two most recently published snapshots.
//!
//! - [`pose`] defines the minimal render pose ([`pose::BodyPose`]) and the
//!   [`pose::lerp_pose`] interpolation used to produce a smooth in-between pose.
//! - [`StateSnapshot`] is a slot-indexed, immutable capture of every live
//!   body's pose and velocity, captured from a [`PhysicsWorld`].
//! - [`buffer::TripleBuffer`] is the lock-free-ready three-slot transport that
//!   hands snapshots from the physics writer to the render reader.
//! - [`hash`] hashes a snapshot for online desync detection and localization.
//!
//! # Provenance
//!
//! This module contains **no Unreal Engine source or derived code**. The
//! snapshot/interpolation and triple-buffer patterns are standard, publicly
//! documented real-time-simulation techniques implemented from scratch here.

pub mod buffer;
pub mod hash;
pub mod pose;
pub mod world;
pub mod world_hash;

use crate::state::handle::BodyHandle;
use crate::world::PhysicsWorld;
use glam::{Quat, Vec3};
use pose::BodyPose;

/// An immutable, slot-indexed capture of every live body's render pose and
/// velocity at a single physics step boundary.
///
/// A snapshot is pure data: it borrows nothing from the [`PhysicsWorld`] it was
/// captured from and is cheap to clone, publish through a
/// [`buffer::TripleBuffer`], serialize, or hash. Bodies are addressed by their
/// storage slot; the parallel [`StateSnapshot::generation`] column lets a
/// [`BodyHandle`] be validated so a stale handle to a recycled slot is rejected.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serialize", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serialize", serde(try_from = "RawSnapshotColumns"))]
pub struct StateSnapshot {
    /// Whether each slot held a live body when the snapshot was captured.
    occupied: Vec<bool>,
    /// Generation counter of the body that occupied each slot.
    generations: Vec<u32>,
    /// Render pose (position + orientation) of the body in each slot.
    poses: Vec<BodyPose>,
    /// Linear velocity of the body in each slot (used for hashing/extrapolation).
    linear_velocities: Vec<Vec3>,
    /// Angular velocity of the body in each slot (used for hashing).
    angular_velocities: Vec<Vec3>,
}

/// Maximum number of slots a [`StateSnapshot`] may describe.
///
/// Slot counts come from a `PhysicsWorld` (bounded by body storage) or from
/// untrusted serialized snapshots, so decoded snapshots are capped before any
/// per-slot accessor can be trusted. 4 Mi slots is far beyond any body count the
/// solver can step and keeps five parallel columns comfortably addressable.
pub const MAX_SNAPSHOT_SLOTS: usize = 1 << 22;

/// A snapshot whose columns violate the parallel-column invariants.
///
/// Every column of a [`StateSnapshot`] is indexed by the same slot number, so the
/// five `Vec`s must always share one length. Serialized snapshots are untrusted
/// input (replay files, network transport, rollback buffers), so the decoder
/// re-establishes that invariant instead of trusting the encoded lengths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SnapshotInvariantError {
    /// Two columns disagreed on the slot count.
    ColumnLengthMismatch {
        /// Name of the offending column.
        column: &'static str,
        /// Slot count established by the first column (`occupied`).
        expected: usize,
        /// Slot count actually encoded for `column`.
        actual: usize,
    },
    /// The slot count exceeded [`MAX_SNAPSHOT_SLOTS`].
    TooManySlots {
        /// Encoded slot count.
        slots: usize,
        /// The configured cap.
        max: usize,
    },
}

impl core::fmt::Display for SnapshotInvariantError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            SnapshotInvariantError::ColumnLengthMismatch {
                column,
                expected,
                actual,
            } => write!(
                f,
                "snapshot column `{column}` holds {actual} slots, expected {expected}"
            ),
            SnapshotInvariantError::TooManySlots { slots, max } => {
                write!(f, "snapshot spans {slots} slots, exceeding the cap of {max}")
            }
        }
    }
}

/// Wire shape of a serialized [`StateSnapshot`].
///
/// Kept separate from [`StateSnapshot`] so decoding goes through
/// [`StateSnapshot::from_columns`] and cannot produce a ragged snapshot.
#[cfg(feature = "serialize")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSnapshotColumns {
    occupied: Vec<bool>,
    generations: Vec<u32>,
    poses: Vec<BodyPose>,
    linear_velocities: Vec<Vec3>,
    angular_velocities: Vec<Vec3>,
}

#[cfg(feature = "serialize")]
impl TryFrom<RawSnapshotColumns> for StateSnapshot {
    type Error = SnapshotInvariantError;

    fn try_from(raw: RawSnapshotColumns) -> Result<Self, Self::Error> {
        StateSnapshot::from_columns(
            raw.occupied,
            raw.generations,
            raw.poses,
            raw.linear_velocities,
            raw.angular_velocities,
        )
    }
}

pub use world::{FullStateSnapshot, SnapshotRing};

impl StateSnapshot {
    /// Creates an empty snapshot with no slots.
    #[must_use]
    pub fn new() -> StateSnapshot {
        StateSnapshot::default()
    }

    /// Builds a snapshot from its five parallel slot columns, validating them.
    ///
    /// Use this when reconstructing a snapshot from an external source (decoded
    /// replay data, a hand-written fixture, or a custom deserializer). Every
    /// column must hold exactly one entry per slot, and the slot count must not
    /// exceed [`MAX_SNAPSHOT_SLOTS`]; otherwise a typed
    /// [`SnapshotInvariantError`] is returned and no snapshot is built. This is
    /// the constructor the `serde` path funnels through, so a decoded snapshot
    /// can never be ragged.
    pub fn from_columns(
        occupied: Vec<bool>,
        generations: Vec<u32>,
        poses: Vec<BodyPose>,
        linear_velocities: Vec<Vec3>,
        angular_velocities: Vec<Vec3>,
    ) -> Result<StateSnapshot, SnapshotInvariantError> {
        let slots = occupied.len();
        if slots > MAX_SNAPSHOT_SLOTS {
            return Err(SnapshotInvariantError::TooManySlots {
                slots,
                max: MAX_SNAPSHOT_SLOTS,
            });
        }
        for (column, actual) in [
            ("generations", generations.len()),
            ("poses", poses.len()),
            ("linear_velocities", linear_velocities.len()),
            ("angular_velocities", angular_velocities.len()),
        ] {
            if actual != slots {
                return Err(SnapshotInvariantError::ColumnLengthMismatch {
                    column,
                    expected: slots,
                    actual,
                });
            }
        }
        Ok(StateSnapshot {
            occupied,
            generations,
            poses,
            linear_velocities,
            angular_velocities,
        })
    }

    /// Captures the current pose and velocity of every live body in `world`.
    ///
    /// The snapshot is sized to `world`'s slot count so that a body's slot index
    /// is preserved across captures, which is what lets two successive snapshots
    /// be interpolated slot-by-slot.
    #[must_use]
    pub fn capture(world: &PhysicsWorld) -> StateSnapshot {
        let n = world.bodies.slot_count();
        let mut snap = StateSnapshot {
            occupied: vec![false; n],
            generations: vec![0; n],
            poses: vec![BodyPose::IDENTITY; n],
            linear_velocities: vec![Vec3::ZERO; n],
            angular_velocities: vec![Vec3::ZERO; n],
        };
        for slot in 0..n {
            let Some(handle) = world.bodies.handle_at_slot(slot) else {
                continue;
            };
            snap.occupied[slot] = true;
            snap.generations[slot] = handle.generation();
            let position = world.bodies.position(handle).unwrap_or(Vec3::ZERO);
            let orientation = world.bodies.orientation(handle).unwrap_or(Quat::IDENTITY);
            snap.poses[slot] = BodyPose::new(position, orientation);
            snap.linear_velocities[slot] =
                world.bodies.linear_velocity(handle).unwrap_or(Vec3::ZERO);
            snap.angular_velocities[slot] =
                world.bodies.angular_velocity(handle).unwrap_or(Vec3::ZERO);
        }
        snap
    }

    /// Re-captures `world` into `self` in place, reusing the existing
    /// allocations when the slot count is unchanged.
    ///
    /// This is the allocation-free path used by the fixed-step pipeline's
    /// triple buffer so that steady-state stepping does not allocate.
    pub fn recapture(&mut self, world: &PhysicsWorld) {
        let n = world.bodies.slot_count();
        self.occupied.clear();
        self.generations.clear();
        self.poses.clear();
        self.linear_velocities.clear();
        self.angular_velocities.clear();
        self.occupied.resize(n, false);
        self.generations.resize(n, 0);
        self.poses.resize(n, BodyPose::IDENTITY);
        self.linear_velocities.resize(n, Vec3::ZERO);
        self.angular_velocities.resize(n, Vec3::ZERO);
        for slot in 0..n {
            let Some(handle) = world.bodies.handle_at_slot(slot) else {
                continue;
            };
            self.occupied[slot] = true;
            self.generations[slot] = handle.generation();
            let position = world.bodies.position(handle).unwrap_or(Vec3::ZERO);
            let orientation = world.bodies.orientation(handle).unwrap_or(Quat::IDENTITY);
            self.poses[slot] = BodyPose::new(position, orientation);
            self.linear_velocities[slot] =
                world.bodies.linear_velocity(handle).unwrap_or(Vec3::ZERO);
            self.angular_velocities[slot] =
                world.bodies.angular_velocity(handle).unwrap_or(Vec3::ZERO);
        }
    }

    /// Returns the number of slots this snapshot spans (live and freed).
    #[must_use]
    pub fn slot_count(&self) -> usize {
        self.occupied.len()
    }

    /// Returns `true` if the snapshot spans no slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.occupied.is_empty()
    }

    /// Returns the captured pose for `handle`, or `None` if the handle does not
    /// match a live body in this snapshot.
    #[must_use]
    pub fn pose(&self, handle: BodyHandle) -> Option<BodyPose> {
        let slot = handle.index() as usize;
        // Column-addressed accessors stay total even for a snapshot that did not
        // come through `from_columns`, so a ragged column degrades to `None`
        // instead of panicking inside a render-path query.
        if !self.slot_occupied(slot) || self.generations.get(slot).copied()? != handle.generation() {
            return None;
        }
        self.poses.get(slot).copied()
    }

    /// Returns the captured linear velocity for `handle`, or `None`.
    #[must_use]
    pub fn linear_velocity(&self, handle: BodyHandle) -> Option<Vec3> {
        let slot = handle.index() as usize;
        if !self.slot_occupied(slot) || self.generations.get(slot).copied()? != handle.generation() {
            return None;
        }
        self.linear_velocities.get(slot).copied()
    }

    /// Returns `true` if `slot` held a live body when captured.
    #[must_use]
    pub fn slot_occupied(&self, slot: usize) -> bool {
        slot < self.occupied.len() && self.occupied[slot]
    }

    /// Returns the raw pose stored at `slot` regardless of occupancy.
    ///
    /// This is the slot-addressed accessor used by interpolation and hashing,
    /// which iterate by slot index; prefer [`StateSnapshot::pose`] when you hold
    /// a [`BodyHandle`].
    #[must_use]
    pub fn pose_at_slot(&self, slot: usize) -> Option<BodyPose> {
        (slot < self.poses.len()).then(|| self.poses[slot])
    }

    /// Returns the generation recorded for `slot`, or `None` if out of range.
    #[must_use]
    pub fn generation_at_slot(&self, slot: usize) -> Option<u32> {
        (slot < self.generations.len()).then(|| self.generations[slot])
    }

    /// Returns the linear velocity stored at `slot` regardless of occupancy.
    #[must_use]
    pub fn linear_velocity_at_slot(&self, slot: usize) -> Vec3 {
        self.linear_velocities
            .get(slot)
            .copied()
            .unwrap_or(Vec3::ZERO)
    }

    /// Returns the angular velocity stored at `slot` regardless of occupancy.
    #[must_use]
    pub fn angular_velocity_at_slot(&self, slot: usize) -> Vec3 {
        self.angular_velocities
            .get(slot)
            .copied()
            .unwrap_or(Vec3::ZERO)
    }

    /// Interpolates `self` (the earlier snapshot) toward `target` (the later
    /// snapshot) by `alpha` for the body referenced by `handle`.
    ///
    /// Returns `None` if the body is not live in *both* snapshots (so a body
    /// that spawned or despawned between the two captures is not smeared). This
    /// is the operation the renderer calls each frame to obtain a smooth,
    /// jitter-free pose between two physics steps.
    #[must_use]
    pub fn interpolate(
        &self,
        target: &StateSnapshot,
        handle: BodyHandle,
        alpha: f32,
    ) -> Option<BodyPose> {
        let a = self.pose(handle)?;
        let b = target.pose(handle)?;
        Some(pose::lerp_pose(a, b, alpha))
    }

    /// Writes an interpolated render projection, reusing `output` allocations.
    /// Occupancy and generations come from `self`: births, removals and slot
    /// reuse switch only when the caller selects the next boundary snapshot.
    /// Bodies absent from `target` keep their earlier pose and velocity; they
    /// are never blended with a different occupant of the same slot. This is a
    /// render projection only, not a fractional solver/rollback snapshot.
    pub fn interpolate_into(&self, target: &Self, alpha: f32, output: &mut Self) {
        output.occupied.clone_from(&self.occupied);
        output.generations.clone_from(&self.generations);
        output.poses.clone_from(&self.poses);
        output.linear_velocities.clone_from(&self.linear_velocities);
        output
            .angular_velocities
            .clone_from(&self.angular_velocities);
        let alpha = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for slot in 0..self.slot_count().min(target.slot_count()) {
            // `slot_count()` is the length of `occupied`, which is only guaranteed
            // to match the other columns for snapshots built via `from_columns`;
            // index every column with `get` so a ragged snapshot is skipped
            // rather than panicking in the render path.
            let (Some(&occupied), Some(&target_occupied)) =
                (self.occupied.get(slot), target.occupied.get(slot))
            else {
                continue;
            };
            if !occupied || !target_occupied {
                continue;
            }
            let (Some(&generation), Some(&target_generation)) =
                (self.generations.get(slot), target.generations.get(slot))
            else {
                continue;
            };
            if generation != target_generation {
                continue;
            }
            let (Some(&a), Some(&b)) = (self.poses.get(slot), target.poses.get(slot)) else {
                continue;
            };
            let (Some(&va), Some(&vb)) = (
                self.linear_velocities.get(slot),
                target.linear_velocities.get(slot),
            ) else {
                continue;
            };
            let (Some(&wa), Some(&wb)) = (
                self.angular_velocities.get(slot),
                target.angular_velocities.get(slot),
            ) else {
                continue;
            };
            let (Some(out_pose), Some(out_linear), Some(out_angular)) = (
                output.poses.get_mut(slot),
                output.linear_velocities.get_mut(slot),
                output.angular_velocities.get_mut(slot),
            ) else {
                continue;
            };
            *out_pose = pose::lerp_pose(a, b, alpha);
            *out_linear = va.lerp(vb, alpha);
            *out_angular = wa.lerp(wb, alpha);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::body::BodyDesc;

    #[test]
    fn capture_records_live_body_pose() {
        let mut world = PhysicsWorld::default();
        let h = world.spawn(BodyDesc::dynamic_at(Vec3::new(1.0, 2.0, 3.0)));
        let snap = StateSnapshot::capture(&world);
        let pose = snap.pose(h).expect("live body should be captured");
        assert_eq!(pose.position, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn stale_handle_is_rejected_by_snapshot() {
        let mut world = PhysicsWorld::default();
        let h = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        world.bodies.remove(h);
        let snap = StateSnapshot::capture(&world);
        assert!(snap.pose(h).is_none());
    }

    #[test]
    fn interpolate_returns_lerp_of_two_captures() {
        let mut world = PhysicsWorld::default();
        let h = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        let prev = StateSnapshot::capture(&world);
        world.bodies.set_position(h, Vec3::new(4.0, 0.0, 0.0));
        let curr = StateSnapshot::capture(&world);
        let mid = prev.interpolate(&curr, h, 0.5).expect("body live in both");
        assert_eq!(mid.position, Vec3::new(2.0, 0.0, 0.0));
    }

    #[test]
    fn interpolate_skips_body_not_live_in_both() {
        let mut world = PhysicsWorld::default();
        let a = world.spawn(BodyDesc::dynamic_at(Vec3::ZERO));
        let prev = StateSnapshot::capture(&world);
        let b = world.spawn(BodyDesc::dynamic_at(Vec3::ONE));
        let curr = StateSnapshot::capture(&world);
        // Body b did not exist in prev, so it cannot be interpolated.
        assert!(prev.interpolate(&curr, b, 0.5).is_none());
        // Body a exists in both.
        assert!(prev.interpolate(&curr, a, 0.5).is_some());
    }

    #[test]
    fn recapture_reuses_and_matches_fresh_capture() {
        let mut world = PhysicsWorld::default();
        let h = world.spawn(BodyDesc::dynamic_at(Vec3::new(5.0, 6.0, 7.0)));
        let mut snap = StateSnapshot::new();
        snap.recapture(&world);
        assert_eq!(snap, StateSnapshot::capture(&world));
        assert_eq!(snap.pose(h).unwrap().position, Vec3::new(5.0, 6.0, 7.0));
    }
}
