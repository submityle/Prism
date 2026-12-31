//! Physics-runtime residency: the pose, velocity, and sleep state of every
//! simulated body, as one optional segment of a checkpoint generation.
//!
//! A checkpoint generation carries the world snapshot, optionally a
//! [`SceneResidencySnapshot`], and optionally a
//! [`PhysicsResidencySnapshot`]. The physics segment is the third frame and
//! exists because a restart used to lose the whole rigid-body runtime: the
//! world state and the scene came back, but every body fell back to its
//! authored initial pose, which teleports bodies, re-establishes contacts at
//! the wrong depth, and turns an uninterrupted simulation into a visibly
//! different one.
//!
//! # Identity, not array position
//!
//! A body is identified by [`BodyKey`], the ECS entity id — the same key the
//! scene segment uses in [`EntityBinding`]. Two bodies therefore never align by
//! the order they happen to sit in the payload: the encoder writes bodies in
//! strictly ascending key order and the decoder rebuilds that order, so a
//! permuted or duplicated payload is rejected as [`PhysicsSegmentError::NotCanonical`]
//! or [`PhysicsSegmentError::DuplicateBody`] instead of silently reassigning
//! poses to different entities.
//!
//! When a generation also carries a scene segment, the two are cross-checked:
//! every body key must appear in the scene's entity mapping, and the body count
//! may not exceed the number of mapped entities. A body that no scene tree
//! binds is an inconsistency, not a warning, and is rejected with
//! [`PhysicsSegmentError::UnboundBody`].
//!
//! # Validation before any write
//!
//! [`PhysicsSegmentBudget`] bounds three dimensions — body count, encoded
//! bytes, and validation work — and every check is strict: a value equal to the
//! limit is accepted, one unit above it is rejected. Encoding checks the body
//! count and the work before it writes a byte, checks the frame length before it
//! returns, and the checkpoint store only touches the directory after encoding
//! succeeded, so a rejected segment leaves the checkpoint directory untouched.
//!
//! # The contact cache is deliberately not persisted
//!
//! Warm-start impulses and contact manifolds are cross-tick caches that belong
//! to the physics tick, not to the world: they are rebuilt from the restored
//! poses on the first tick. The restore path therefore guarantees the *input*
//! of that rebuild is exact rather than trying to persist the cache:
//! [`RestoredPhysicsResidency`] returns bytes identical to the state at save
//! time, and [`RestoredPhysicsResidency::compare_to_saved`] reports the
//! quantitative difference (zero for an exact restore) together with the bound
//! an empty cache can move a body in one step. An empty cache over exact poses
//! can cost at most one integrator step of travel; it cannot manufacture a
//! bounce, because nothing in the restore path resets a pose, zeroes a velocity,
//! or re-derives a penetration depth.

use alloc::vec::Vec;
use core::fmt;

use crate::codec::CodecError;
use crate::format::{FormatTag, FormatVersion, UnsupportedVersion, VersionRange};
use crate::scene::{SceneResidencySnapshot, SceneSegmentError};

/// Largest encoded physics segment accepted by [`PhysicsSegmentBudget::DEFAULT`].
pub const MAX_PHYSICS_SEGMENT_BYTES: u64 = 2 * 1024 * 1024;

/// Largest body count accepted by [`PhysicsSegmentBudget::DEFAULT`].
pub const MAX_PHYSICS_BODIES: u32 = 65_536;

/// Largest validation-work count accepted by [`PhysicsSegmentBudget::DEFAULT`].
///
/// One body costs [`PHYSICS_WORK_PER_BODY`] units, so the default work limit is
/// far above the default body limit: it exists to catch a payload that claims a
/// huge count before the decoder walks it, not to bound the body count twice.
pub const MAX_PHYSICS_CHECK_WORK: u64 = 4_000_000;

/// Validation work charged for one body.
///
/// The weight follows the number of independent checks a body passes: identity,
/// eleven finiteness checks, the quaternion norm, the two speed bounds, and the
/// sleep-flag agreement.
pub const PHYSICS_WORK_PER_BODY: u64 = 9;

/// Largest accepted linear speed, in metres per second.
///
/// A body faster than this is not a body any supported scene can produce; it is
/// a corrupt or malicious field, and accepting it would hand the solver a value
/// that makes the first tick diverge.
pub const MAX_LINEAR_SPEED_M_S: f32 = 10_000.0;

/// Largest accepted angular speed, in radians per second.
pub const MAX_ANGULAR_SPEED_RAD_S: f32 = 10_000.0;

/// Tolerance on the squared quaternion norm for a stored orientation.
///
/// The stored quaternion is never renormalized: the bytes are the pose. The
/// tolerance only decides whether the stored value is a usable unit quaternion
/// (`1 ± 2e-3` on the squared norm, i.e. roughly `±1e-3` on the norm).
pub const QUATERNION_NORM_SQUARED_TOLERANCE: f32 = 2.0e-3;

/// Linear speed at or below which a sleeping body is considered quiescent.
pub const SLEEP_LINEAR_SPEED_M_S: f32 = 0.05;

/// Angular speed at or below which a sleeping body is considered quiescent.
pub const SLEEP_ANGULAR_SPEED_RAD_S: f32 = 0.1;

/// Squared linear-speed bound derived from [`MAX_LINEAR_SPEED_M_S`].
const MAX_LINEAR_SPEED_SQUARED: f32 = MAX_LINEAR_SPEED_M_S * MAX_LINEAR_SPEED_M_S;

/// Squared angular-speed bound derived from [`MAX_ANGULAR_SPEED_RAD_S`].
const MAX_ANGULAR_SPEED_SQUARED: f32 = MAX_ANGULAR_SPEED_RAD_S * MAX_ANGULAR_SPEED_RAD_S;

/// Squared linear-speed bound for a sleeping body.
const SLEEP_LINEAR_SPEED_SQUARED: f32 = SLEEP_LINEAR_SPEED_M_S * SLEEP_LINEAR_SPEED_M_S;

/// Squared angular-speed bound for a sleeping body.
const SLEEP_ANGULAR_SPEED_SQUARED: f32 = SLEEP_ANGULAR_SPEED_RAD_S * SLEEP_ANGULAR_SPEED_RAD_S;

/// Identity key of one persisted body.
///
/// The key is the ECS entity id, which is the identifier the scene segment
/// already uses for its [`EntityBinding`] entries. Aligning on the entity — not
/// on the payload index — is what makes a body's pose survive a restart even
/// when the encoded order, the body count, or the set of simulated bodies
/// changes between saves.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BodyKey {
    entity: u64,
}

impl BodyKey {
    /// Creates a body key from an ECS entity id.
    pub const fn new(entity: u64) -> Self {
        Self { entity }
    }

    /// Returns the raw ECS entity id.
    pub const fn entity(self) -> u64 {
        self.entity
    }
}

impl fmt::Display for BodyKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "entity {}", self.entity)
    }
}

/// Pose and velocity of one body, in metres and radians per second.
///
/// The quaternion is stored in `[x, y, z, w]` order, exactly as the physics
/// layer exchanges it, and its bits are preserved: the record is a snapshot of
/// the runtime value, not a re-quantized copy, so restoring it cannot bias a
/// pose by a rounding step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyMotion {
    position: [f32; 3],
    orientation: [f32; 4],
    linear_velocity: [f32; 3],
    angular_velocity: [f32; 3],
}

impl BodyMotion {
    /// Creates a motion record without validating it.
    ///
    /// The constructor is a plain value: validation belongs to
    /// [`PhysicsBody::new`], which is the only way a body enters a snapshot.
    pub const fn new(
        position: [f32; 3],
        orientation: [f32; 4],
        linear_velocity: [f32; 3],
        angular_velocity: [f32; 3],
    ) -> Self {
        Self {
            position,
            orientation,
            linear_velocity,
            angular_velocity,
        }
    }

    /// A body at rest at `position`, with the identity orientation.
    pub const fn at_rest(position: [f32; 3]) -> Self {
        Self::new(position, [0.0, 0.0, 0.0, 1.0], [0.0; 3], [0.0; 3])
    }

    /// Returns the body origin in world metres.
    pub const fn position(self) -> [f32; 3] {
        self.position
    }

    /// Returns the `[x, y, z, w]` orientation quaternion.
    pub const fn orientation(self) -> [f32; 4] {
        self.orientation
    }

    /// Returns the linear velocity in metres per second.
    pub const fn linear_velocity(self) -> [f32; 3] {
        self.linear_velocity
    }

    /// Returns the angular velocity in radians per second.
    pub const fn angular_velocity(self) -> [f32; 3] {
        self.angular_velocity
    }

    /// Returns the squared linear speed, without a square root.
    pub fn linear_speed_squared(self) -> f32 {
        let [x, y, z] = self.linear_velocity;
        x * x + y * y + z * z
    }

    /// Returns the squared angular speed, without a square root.
    pub fn angular_speed_squared(self) -> f32 {
        let [x, y, z] = self.angular_velocity;
        x * x + y * y + z * z
    }

    /// Returns the squared norm of the orientation quaternion.
    pub fn quaternion_norm_squared(self) -> f32 {
        let [x, y, z, w] = self.orientation;
        x * x + y * y + z * z + w * w
    }

    /// Returns whether every stored component is finite.
    pub fn is_finite(self) -> bool {
        self.position.iter().all(|value| value.is_finite())
            && self.orientation.iter().all(|value| value.is_finite())
            && self.linear_velocity.iter().all(|value| value.is_finite())
            && self.angular_velocity.iter().all(|value| value.is_finite())
    }

    /// Returns whether the orientation is a usable unit quaternion.
    ///
    /// The test is on the squared norm against
    /// [`QUATERNION_NORM_SQUARED_TOLERANCE`], so it needs no square root and is
    /// exact for the stored bits rather than for a renormalized copy.
    pub fn is_unit_quaternion(self) -> bool {
        let norm = self.quaternion_norm_squared();
        (1.0 - QUATERNION_NORM_SQUARED_TOLERANCE..=1.0 + QUATERNION_NORM_SQUARED_TOLERANCE)
            .contains(&norm)
    }
}

/// Sleep bookkeeping of one body.
///
/// `quiet_ticks` is the accumulated quiet time the physics tick observed; it is
/// persisted because a body that was one tick away from sleeping must not need
/// the full threshold again after a restart. The flag and the count must agree:
/// a sleeping body has observed at least one quiet tick, and it is quiescent.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct BodySleep {
    sleeping: bool,
    quiet_ticks: u32,
}

impl BodySleep {
    /// Creates a sleep record.
    pub const fn new(sleeping: bool, quiet_ticks: u32) -> Self {
        Self {
            sleeping,
            quiet_ticks,
        }
    }

    /// An awake body that has not observed a quiet tick yet.
    pub const fn awake() -> Self {
        Self::new(false, 0)
    }

    /// A sleeping body with the given accumulated quiet ticks.
    pub const fn asleep(quiet_ticks: u32) -> Self {
        Self::new(true, quiet_ticks)
    }

    /// Returns whether the physics tick considered the body asleep.
    pub const fn sleeping(self) -> bool {
        self.sleeping
    }

    /// Returns the accumulated quiet-tick count.
    pub const fn quiet_ticks(self) -> u32 {
        self.quiet_ticks
    }
}

/// One persisted body: identity, motion, and sleep state.
///
/// Bodies are values that have already passed every single-body check; the
/// collection-level checks (ordering, count, scene alignment) belong to
/// [`PhysicsResidencySnapshot::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsBody {
    key: BodyKey,
    motion: BodyMotion,
    sleep: BodySleep,
}

impl PhysicsBody {
    /// Creates a validated body record.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::InvalidEntity`] for a zero entity id,
    /// [`PhysicsSegmentError::NonFiniteBody`] when any pose or velocity
    /// component is not finite, [`PhysicsSegmentError::NonUnitQuaternion`] when
    /// the orientation is not a unit quaternion within tolerance,
    /// [`PhysicsSegmentError::VelocityExceeded`] when a speed passes its bound,
    /// and [`PhysicsSegmentError::SleepInconsistent`] when a sleeping body is
    /// not quiescent or claims no quiet tick.
    pub fn new(
        key: BodyKey,
        motion: BodyMotion,
        sleep: BodySleep,
    ) -> Result<Self, PhysicsSegmentError> {
        let body = Self { key, motion, sleep };
        body.validate()?;
        Ok(body)
    }

    /// Returns the identity key of the body.
    pub const fn key(self) -> BodyKey {
        self.key
    }

    /// Returns the entity id of the body.
    pub const fn entity(self) -> u64 {
        self.key.entity()
    }

    /// Returns the pose and velocity record.
    pub const fn motion(self) -> BodyMotion {
        self.motion
    }

    /// Returns the sleep bookkeeping.
    pub const fn sleep(self) -> BodySleep {
        self.sleep
    }

    /// Re-checks every single-body invariant.
    ///
    /// The decoder rebuilds bodies through this method, so a hand-built payload
    /// cannot smuggle a value past the constructor checks.
    fn validate(self) -> Result<(), PhysicsSegmentError> {
        let entity = self.key.entity();
        if entity == 0 {
            return Err(PhysicsSegmentError::InvalidEntity(entity));
        }
        if !self.motion.is_finite() {
            return Err(PhysicsSegmentError::NonFiniteBody { entity });
        }
        if !self.motion.is_unit_quaternion() {
            return Err(PhysicsSegmentError::NonUnitQuaternion { entity });
        }
        if self.motion.linear_speed_squared() > MAX_LINEAR_SPEED_SQUARED {
            return Err(PhysicsSegmentError::VelocityExceeded {
                entity,
                kind: VelocityKind::Linear,
            });
        }
        if self.motion.angular_speed_squared() > MAX_ANGULAR_SPEED_SQUARED {
            return Err(PhysicsSegmentError::VelocityExceeded {
                entity,
                kind: VelocityKind::Angular,
            });
        }
        if self.sleep.sleeping() {
            if self.sleep.quiet_ticks() == 0 {
                return Err(PhysicsSegmentError::SleepInconsistent { entity });
            }
            if self.motion.linear_speed_squared() > SLEEP_LINEAR_SPEED_SQUARED
                || self.motion.angular_speed_squared() > SLEEP_ANGULAR_SPEED_SQUARED
            {
                return Err(PhysicsSegmentError::SleepInconsistent { entity });
            }
        }
        Ok(())
    }
}

/// Which velocity bound rejected a body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VelocityKind {
    /// The linear velocity, in metres per second.
    Linear,
    /// The angular velocity, in radians per second.
    Angular,
}

impl fmt::Display for VelocityKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Linear => "linear",
            Self::Angular => "angular",
        })
    }
}

/// The physics runtime of one checkpoint: every simulated body plus the tick it
/// was captured at.
///
/// `sequence` is the checkpoint sequence the segment belongs to and `tick` is
/// the physics tick count at capture time. Both are persisted so a restart can
/// tell "this is the state after tick N" from "this is a pose that happens to
/// look similar", which is what makes the post-restore first tick comparable
/// with the save moment instead of merely plausible.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsResidencySnapshot {
    sequence: u64,
    tick: u64,
    bodies: Vec<PhysicsBody>,
}

/// [`Eq`] is sound for the snapshot because every stored component is validated
/// finite by [`PhysicsBody::new`], so the derived [`PartialEq`] is reflexive
/// over every constructible value.
impl Eq for PhysicsResidencySnapshot {}

impl PhysicsResidencySnapshot {
    /// Creates a validated physics snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::DuplicateBody`] for a repeated key and
    /// [`PhysicsSegmentError::NotCanonical`] when the keys are not strictly
    /// ascending, so the only encoding of a given body set is the canonical
    /// one. Single-body violations are reported by [`PhysicsBody::new`].
    pub fn new(
        sequence: u64,
        tick: u64,
        bodies: Vec<PhysicsBody>,
    ) -> Result<Self, PhysicsSegmentError> {
        let mut previous: Option<BodyKey> = None;
        for body in &bodies {
            if let Some(previous) = previous {
                if body.key == previous {
                    return Err(PhysicsSegmentError::DuplicateBody { key: body.key });
                }
                if body.key < previous {
                    return Err(PhysicsSegmentError::NotCanonical);
                }
            }
            previous = Some(body.key);
        }
        Ok(Self {
            sequence,
            tick,
            bodies,
        })
    }

    /// An empty segment for `sequence` at `tick`.
    pub fn empty(sequence: u64, tick: u64) -> Self {
        Self {
            sequence,
            tick,
            bodies: Vec::new(),
        }
    }

    /// Returns the checkpoint sequence this segment belongs to.
    pub const fn sequence(&self) -> u64 {
        self.sequence
    }

    /// Returns the physics tick count at capture time.
    pub const fn tick(&self) -> u64 {
        self.tick
    }

    /// Returns the bodies in canonical (ascending key) order.
    pub fn bodies(&self) -> &[PhysicsBody] {
        &self.bodies
    }

    /// Returns the body count.
    pub fn body_count(&self) -> u32 {
        u32::try_from(self.bodies.len()).unwrap_or(u32::MAX)
    }

    /// Returns whether the segment carries no body at all.
    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    /// Returns the body with `key`, if the segment carries it.
    pub fn body(&self, key: BodyKey) -> Option<&PhysicsBody> {
        self.bodies
            .binary_search_by(|body| body.key.cmp(&key))
            .ok()
            .map(|index| &self.bodies[index])
    }

    /// Returns the validation work one pass over the segment costs.
    pub fn work(&self) -> u64 {
        u64::try_from(self.bodies.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(PHYSICS_WORK_PER_BODY)
    }

    /// Binds the segment to `replay_sequence` and rejects a stale one.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::StaleSequence`] when the segment belongs
    /// to an older checkpoint, and [`PhysicsSegmentError::SequenceMismatch`]
    /// when it belongs to a newer one: a segment is restored only for exactly
    /// the sequence the replay resumes at.
    pub fn restore(
        &self,
        replay_sequence: u64,
    ) -> Result<RestoredPhysicsResidency, PhysicsSegmentError> {
        if self.sequence < replay_sequence {
            return Err(PhysicsSegmentError::StaleSequence {
                found: self.sequence,
                expected: replay_sequence,
            });
        }
        if self.sequence > replay_sequence {
            return Err(PhysicsSegmentError::SequenceMismatch {
                physics: self.sequence,
                checkpoint: replay_sequence,
            });
        }
        Ok(RestoredPhysicsResidency {
            snapshot: self.clone(),
            replay_sequence,
        })
    }

    /// Cross-checks the body identities against a scene segment's entity mapping.
    ///
    /// The mapping is the set of entities the scene segment binds — every tree
    /// root plus every [`crate::scene::EntityBinding`] entry — so a body is
    /// aligned when its entity appears there, regardless of payload order.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::SequenceMismatch`] when the segment and
    /// the scene disagree on their sequence,
    /// [`PhysicsSegmentError::BodyCountExceeded`] when the segment carries more
    /// bodies than the scene maps entities, and
    /// [`PhysicsSegmentError::UnboundBody`] for the first body whose entity the
    /// scene does not bind.
    pub fn validate_against_scene(
        &self,
        scene: &SceneResidencySnapshot,
    ) -> Result<(), PhysicsSegmentError> {
        if self.sequence != scene.sequence() {
            return Err(PhysicsSegmentError::SequenceMismatch {
                physics: self.sequence,
                checkpoint: scene.sequence(),
            });
        }
        let mapped = scene_entities(scene);
        let bodies = u64::try_from(self.bodies.len()).unwrap_or(u64::MAX);
        let entities = u64::try_from(mapped.len()).unwrap_or(u64::MAX);
        if bodies > entities {
            return Err(PhysicsSegmentError::BodyCountExceeded { bodies, entities });
        }
        for body in &self.bodies {
            if mapped.binary_search(&body.entity()).is_err() {
                return Err(PhysicsSegmentError::UnboundBody {
                    entity: body.entity(),
                });
            }
        }
        Ok(())
    }
}

/// Returns the sorted, deduplicated entities a scene segment maps.
///
/// Tree roots and instance bindings both name entities; a root that is also
/// bound appears once.
fn scene_entities(scene: &SceneResidencySnapshot) -> Vec<u64> {
    let mut entities = Vec::new();
    for tree in scene.trees() {
        if let Some(root) = tree.root() {
            entities.push(root);
        }
        for binding in tree.bindings() {
            entities.push(binding.entity());
        }
    }
    entities.sort_unstable();
    entities.dedup();
    entities
}

/// A physics segment bound to the sequence a replay resumes at.
///
/// The wrapper exists so "decoded but not bound to this replay" cannot be
/// mistaken for "safe to apply": the structure is validated against the
/// replay sequence before it is handed out, exactly like
/// [`crate::scene::RestoredSceneResidency`].
#[derive(Clone, Debug, PartialEq)]
pub struct RestoredPhysicsResidency {
    snapshot: PhysicsResidencySnapshot,
    replay_sequence: u64,
}

impl RestoredPhysicsResidency {
    /// Returns the sequence the replay resumes at.
    pub const fn replay_sequence(&self) -> u64 {
        self.replay_sequence
    }

    /// Returns the sequence the segment was saved at.
    pub const fn sequence(&self) -> u64 {
        self.snapshot.sequence
    }

    /// Returns the physics tick count at capture time.
    pub const fn tick(&self) -> u64 {
        self.snapshot.tick
    }

    /// Returns the restored bodies in canonical order.
    pub fn bodies(&self) -> &[PhysicsBody] {
        &self.snapshot.bodies
    }

    /// Returns one restored body, if present.
    pub fn body(&self, key: BodyKey) -> Option<&PhysicsBody> {
        self.snapshot.body(key)
    }

    /// Returns the underlying segment.
    pub const fn snapshot(&self) -> &PhysicsResidencySnapshot {
        &self.snapshot
    }

    /// Consumes the wrapper and returns the segment.
    pub fn into_snapshot(self) -> PhysicsResidencySnapshot {
        self.snapshot
    }

    /// Measures the restored state against the state recorded at save time.
    ///
    /// This is the continuity evidence for "no first-tick bounce": when the
    /// restored segment and `saved` describe the same save moment, every delta
    /// is zero, which means the first physics tick after the restart integrates
    /// the same pose and velocity an uninterrupted tick would have integrated.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::StaleSequence`] when `saved` is newer than
    /// the restored segment, which would compare a state against its own future.
    pub fn compare_to_saved(
        &self,
        saved: &PhysicsResidencySnapshot,
    ) -> Result<RecoveryContinuity, PhysicsSegmentError> {
        if saved.sequence > self.snapshot.sequence {
            return Err(PhysicsSegmentError::StaleSequence {
                found: self.snapshot.sequence,
                expected: saved.sequence,
            });
        }
        let mut missing = 0_u32;
        let mut extra = 0_u32;
        let mut max_position = 0.0_f32;
        let mut max_orientation = 0.0_f32;
        let mut max_linear = 0.0_f32;
        let mut max_angular = 0.0_f32;
        let mut max_speed = 0.0_f32;
        for body in &saved.bodies {
            match self.snapshot.body(body.key) {
                Some(restored) => {
                    max_position = max_position.max(largest_delta(
                        restored.motion.position,
                        body.motion.position,
                    ));
                    max_orientation = max_orientation.max(largest_delta(
                        restored.motion.orientation,
                        body.motion.orientation,
                    ));
                    max_linear = max_linear.max(largest_delta(
                        restored.motion.linear_velocity,
                        body.motion.linear_velocity,
                    ));
                    max_angular = max_angular.max(largest_delta(
                        restored.motion.angular_velocity,
                        body.motion.angular_velocity,
                    ));
                    max_speed = max_speed.max(restored.motion.linear_speed_squared());
                }
                None => missing = missing.saturating_add(1),
            }
        }
        for body in &self.snapshot.bodies {
            if saved.body(body.key).is_none() {
                extra = extra.saturating_add(1);
            }
        }
        Ok(RecoveryContinuity {
            sequence_delta: self.snapshot.sequence.abs_diff(saved.sequence),
            tick_delta: self.snapshot.tick.abs_diff(saved.tick),
            missing_bodies: missing,
            extra_bodies: extra,
            max_position_delta_m: max_position,
            max_orientation_delta: max_orientation,
            max_linear_velocity_delta_m_s: max_linear,
            max_angular_velocity_delta_rad_s: max_angular,
            max_linear_speed_squared: max_speed,
        })
    }
}

/// Largest absolute component-wise difference between two equal-length vectors.
fn largest_delta<const N: usize>(left: [f32; N], right: [f32; N]) -> f32 {
    let mut largest = 0.0_f32;
    let mut index = 0;
    while index < N {
        let difference = left[index] - right[index];
        if difference < 0.0 {
            largest = largest.max(-difference);
        } else {
            largest = largest.max(difference);
        }
        index += 1;
    }
    largest
}

/// Quantitative continuity between a restored physics state and the save moment.
///
/// Every delta is a maximum absolute difference over the bodies both sides
/// carry, so an exact restore reports zero everywhere and the caller does not
/// have to compare floating-point equality itself.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoveryContinuity {
    sequence_delta: u64,
    tick_delta: u64,
    missing_bodies: u32,
    extra_bodies: u32,
    max_position_delta_m: f32,
    max_orientation_delta: f32,
    max_linear_velocity_delta_m_s: f32,
    max_angular_velocity_delta_rad_s: f32,
    max_linear_speed_squared: f32,
}

impl RecoveryContinuity {
    /// Returns whether the restore is exact: no body difference at all.
    pub fn is_exact(&self) -> bool {
        self.sequence_delta == 0
            && self.tick_delta == 0
            && self.missing_bodies == 0
            && self.extra_bodies == 0
            && self.max_position_delta_m == 0.0
            && self.max_orientation_delta == 0.0
            && self.max_linear_velocity_delta_m_s == 0.0
            && self.max_angular_velocity_delta_rad_s == 0.0
    }

    /// Returns the sequence difference between the two segments.
    pub const fn sequence_delta(&self) -> u64 {
        self.sequence_delta
    }

    /// Returns the physics-tick difference between the two segments.
    pub const fn tick_delta(&self) -> u64 {
        self.tick_delta
    }

    /// Returns how many saved bodies the restored segment does not carry.
    pub const fn missing_bodies(&self) -> u32 {
        self.missing_bodies
    }

    /// Returns how many restored bodies were not part of the saved segment.
    pub const fn extra_bodies(&self) -> u32 {
        self.extra_bodies
    }

    /// Returns the largest per-component position difference, in metres.
    pub const fn max_position_delta_m(&self) -> f32 {
        self.max_position_delta_m
    }

    /// Returns the largest per-component orientation difference.
    pub const fn max_orientation_delta(&self) -> f32 {
        self.max_orientation_delta
    }

    /// Returns the largest per-component linear-velocity difference, in m/s.
    pub const fn max_linear_velocity_delta_m_s(&self) -> f32 {
        self.max_linear_velocity_delta_m_s
    }

    /// Returns the largest per-component angular-velocity difference, in rad/s.
    pub const fn max_angular_velocity_delta_rad_s(&self) -> f32 {
        self.max_angular_velocity_delta_rad_s
    }

    /// Returns the largest squared linear speed among the restored bodies.
    ///
    /// This is the quantity the empty contact cache is bounded by: with the
    /// pose and velocity restored exactly, the first tick can only integrate the
    /// velocity that was already there.
    pub const fn max_linear_speed_squared(&self) -> f32 {
        self.max_linear_speed_squared
    }

    /// Returns the largest distance one body can travel in `step_seconds`.
    ///
    /// An empty contact cache cannot create motion: the first tick integrates
    /// the restored velocity, so the body moves at most `speed * step_seconds`
    /// before any contact is re-solved. The value is the continuity bound the
    /// no-bounce evidence compares against.
    #[cfg(feature = "std")]
    pub fn first_step_travel_bound_m(&self, step_seconds: f32) -> f32 {
        if step_seconds <= 0.0 || !step_seconds.is_finite() {
            return 0.0;
        }
        self.max_linear_speed_squared.max(0.0).sqrt() * step_seconds
    }
}

/// Which budget dimension rejected a physics segment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PhysicsBudgetKind {
    /// The body count.
    Bodies,
    /// The encoded frame length.
    Bytes,
    /// The validation work.
    CheckWork,
}

impl fmt::Display for PhysicsBudgetKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Bodies => "physics bodies",
            Self::Bytes => "physics segment bytes",
            Self::CheckWork => "physics check work",
        })
    }
}

/// Fail-closed limits applied to one physics segment.
///
/// All three comparisons are strict: a usage equal to the limit is accepted and
/// one unit above it is rejected. The checks run before anything is written, so
/// a rejected segment never touches the checkpoint directory.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicsSegmentBudget {
    max_bodies: u32,
    max_bytes: u64,
    max_check_work: u64,
}

impl PhysicsSegmentBudget {
    /// The default limits of a checkpoint generation.
    pub const DEFAULT: Self = Self {
        max_bodies: MAX_PHYSICS_BODIES,
        max_bytes: MAX_PHYSICS_SEGMENT_BYTES,
        max_check_work: MAX_PHYSICS_CHECK_WORK,
    };

    /// Creates an explicit budget.
    pub const fn new(max_bodies: u32, max_bytes: u64, max_check_work: u64) -> Self {
        Self {
            max_bodies,
            max_bytes,
            max_check_work,
        }
    }

    /// Returns the body-count limit.
    pub const fn max_bodies(self) -> u32 {
        self.max_bodies
    }

    /// Returns the encoded-frame byte limit.
    pub const fn max_bytes(self) -> u64 {
        self.max_bytes
    }

    /// Returns the validation-work limit.
    pub const fn max_check_work(self) -> u64 {
        self.max_check_work
    }

    /// Checks the body count against the limit.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::BudgetExceeded`] with
    /// [`PhysicsBudgetKind::Bodies`] when `bodies` is one above the limit.
    pub fn check_counts(self, bodies: u32) -> Result<(), PhysicsSegmentError> {
        if u64::from(bodies) > u64::from(self.max_bodies) {
            return Err(PhysicsSegmentError::BudgetExceeded {
                kind: PhysicsBudgetKind::Bodies,
                used: u64::from(bodies),
                max: u64::from(self.max_bodies),
            });
        }
        Ok(())
    }

    /// Checks one encoded frame length against the byte limit.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::BudgetExceeded`] with
    /// [`PhysicsBudgetKind::Bytes`].
    pub fn check_frame_bytes(self, bytes: u64) -> Result<(), PhysicsSegmentError> {
        if bytes > self.max_bytes {
            return Err(PhysicsSegmentError::BudgetExceeded {
                kind: PhysicsBudgetKind::Bytes,
                used: bytes,
                max: self.max_bytes,
            });
        }
        Ok(())
    }

    /// Checks one validation-work count against the work limit.
    ///
    /// # Errors
    ///
    /// Returns [`PhysicsSegmentError::BudgetExceeded`] with
    /// [`PhysicsBudgetKind::CheckWork`].
    pub fn check_work(self, work: u64) -> Result<(), PhysicsSegmentError> {
        if work > self.max_check_work {
            return Err(PhysicsSegmentError::BudgetExceeded {
                kind: PhysicsBudgetKind::CheckWork,
                used: work,
                max: self.max_check_work,
            });
        }
        Ok(())
    }

    /// Checks the body count and the validation work of one segment.
    ///
    /// The byte dimension is checked by the encoder once the frame length is
    /// known, still before the value leaves the codec.
    ///
    /// # Errors
    ///
    /// Returns the body-count or work rejection, whichever is hit first.
    pub fn check_snapshot(
        self,
        snapshot: &PhysicsResidencySnapshot,
    ) -> Result<(), PhysicsSegmentError> {
        self.check_counts(snapshot.body_count())?;
        self.check_work(snapshot.work())
    }
}

/// Why a physics segment was rejected, written, or read.
///
/// The variants carry the offending identity and integer quantities, never a
/// float, so the error type stays `Eq` and a test can assert on it exactly.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PhysicsSegmentError {
    /// The frame ended before the declared payload did.
    UnexpectedEof,
    /// The frame marker was not the physics marker.
    InvalidMagic,
    /// The frame version is not readable by this build.
    UnsupportedVersion(UnsupportedVersion),
    /// The declared payload length is above the segment byte budget.
    PayloadTooLarge {
        /// Declared payload length in bytes.
        bytes: u64,
        /// Configured maximum in bytes.
        max: u64,
    },
    /// The payload checksum did not match the trailing CRC-32.
    ChecksumMismatch {
        /// Checksum stored in the frame.
        expected: u32,
        /// Checksum computed over the payload.
        actual: u32,
    },
    /// Bytes remained after the last frame the generation declares.
    TrailingBytes,
    /// A length or count did not fit its encoded width.
    LengthOverflow,
    /// A boolean flag byte was neither `0` nor `1`.
    InvalidBoolean(u8),
    /// A body identity was zero.
    InvalidEntity(u64),
    /// A body key appeared twice in one segment.
    DuplicateBody {
        /// The repeated key.
        key: BodyKey,
    },
    /// The bodies were not in strictly ascending key order.
    NotCanonical,
    /// A pose or velocity component was not finite.
    NonFiniteBody {
        /// Entity of the offending body.
        entity: u64,
    },
    /// The orientation was not a unit quaternion within tolerance.
    NonUnitQuaternion {
        /// Entity of the offending body.
        entity: u64,
    },
    /// A velocity passed its physical bound.
    VelocityExceeded {
        /// Entity of the offending body.
        entity: u64,
        /// Which velocity was rejected.
        kind: VelocityKind,
    },
    /// The sleep flag disagreed with the accumulated quiet ticks or the speeds.
    SleepInconsistent {
        /// Entity of the offending body.
        entity: u64,
    },
    /// The segment belonged to a different checkpoint sequence.
    SequenceMismatch {
        /// Sequence stored in the physics segment.
        physics: u64,
        /// Sequence the snapshot or scene frame claims.
        checkpoint: u64,
    },
    /// The segment is older than the replay sequence it was offered for.
    StaleSequence {
        /// Sequence stored in the physics segment.
        found: u64,
        /// Sequence the replay resumes at.
        expected: u64,
    },
    /// One of the three budget dimensions was exceeded.
    BudgetExceeded {
        /// Which dimension rejected the segment.
        kind: PhysicsBudgetKind,
        /// Measured usage.
        used: u64,
        /// Configured maximum.
        max: u64,
    },
    /// A body's entity is not part of the scene segment's entity mapping.
    UnboundBody {
        /// Entity of the offending body.
        entity: u64,
    },
    /// The segment carries more bodies than the scene maps entities.
    BodyCountExceeded {
        /// Body count in the physics segment.
        bodies: u64,
        /// Mapped entity count in the scene segment.
        entities: u64,
    },
    /// A physics segment was offered without the scene segment it must align to.
    ///
    /// Body identity is only provable against the scene's entity mapping, so a
    /// generation that carries bodies but no mapping is refused instead of being
    /// restored onto entities nobody can confirm.
    SceneRequired,
    /// The prefab-override segment that follows this one failed.
    ///
    /// The tail of a generation is split as one sequence of frames, so an
    /// override frame that cannot be delimited is reported through the same
    /// splitter error and is classified like any other damaged tail frame.
    Prefab(crate::prefab::PrefabSegmentError),
    /// The snapshot or scene frame around the physics segment failed.
    Scene(SceneSegmentError),
    /// The snapshot frame or a primitive encoding failed.
    Codec(CodecError),
}

impl fmt::Display for PhysicsSegmentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => formatter.write_str("physics segment ended unexpectedly"),
            Self::InvalidMagic => formatter.write_str("physics segment has an invalid frame marker"),
            Self::UnsupportedVersion(unsupported) => write!(formatter, "{unsupported}"),
            Self::PayloadTooLarge { bytes, max } => write!(
                formatter,
                "physics payload of {bytes} bytes exceeds the {max}-byte budget",
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                formatter,
                "physics payload checksum mismatch: frame says {expected:#010x}, computed {actual:#010x}",
            ),
            Self::TrailingBytes => {
                formatter.write_str("physics segment is followed by unexpected bytes")
            }
            Self::LengthOverflow => formatter.write_str("physics segment length overflowed its width"),
            Self::InvalidBoolean(byte) => {
                write!(formatter, "physics boolean flag {byte} is not 0 or 1")
            }
            Self::InvalidEntity(entity) => {
                write!(formatter, "physics body identity {entity} is not a valid entity")
            }
            Self::DuplicateBody { key } => write!(formatter, "physics body {key} appears twice"),
            Self::NotCanonical => {
                formatter.write_str("physics bodies are not in strictly ascending key order")
            }
            Self::NonFiniteBody { entity } => {
                write!(formatter, "physics body {entity} has a non-finite pose or velocity")
            }
            Self::NonUnitQuaternion { entity } => {
                write!(formatter, "physics body {entity} orientation is not a unit quaternion")
            }
            Self::VelocityExceeded { entity, kind } => {
                write!(formatter, "physics body {entity} {kind} velocity exceeds its bound")
            }
            Self::SleepInconsistent { entity } => write!(
                formatter,
                "physics body {entity} sleep flag disagrees with its quiet ticks or speed",
            ),
            Self::SequenceMismatch { physics, checkpoint } => write!(
                formatter,
                "physics segment covers sequence {physics} but the checkpoint covers {checkpoint}",
            ),
            Self::StaleSequence { found, expected } => write!(
                formatter,
                "physics segment covers sequence {found} but the replay resumes at {expected}",
            ),
            Self::BudgetExceeded { kind, used, max } => {
                write!(formatter, "{kind} budget exceeded: {used} > {max}")
            }
            Self::UnboundBody { entity } => write!(
                formatter,
                "physics body {entity} is not present in the scene segment's entity mapping",
            ),
            Self::BodyCountExceeded { bodies, entities } => write!(
                formatter,
                "physics segment carries {bodies} bodies but the scene maps {entities} entities",
            ),
            Self::SceneRequired => formatter.write_str(
                "physics segment requires a scene segment to prove its body identity",
            ),
            Self::Prefab(error) => write!(formatter, "{error}"),
            Self::Scene(error) => write!(formatter, "{error}"),
            Self::Codec(error) => write!(formatter, "{error:?}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for PhysicsSegmentError {}

impl From<CodecError> for PhysicsSegmentError {
    fn from(error: CodecError) -> Self {
        Self::Codec(error)
    }
}

impl From<SceneSegmentError> for PhysicsSegmentError {
    fn from(error: SceneSegmentError) -> Self {
        Self::Scene(error)
    }
}

impl From<crate::prefab::PrefabSegmentError> for PhysicsSegmentError {
    fn from(error: crate::prefab::PrefabSegmentError) -> Self {
        Self::Prefab(error)
    }
}

/// Builds the version rejection for a physics frame version.
///
/// The function exists so the decoder states the `TooOld` / `FromNewer`
/// distinction in exactly one place: `v2` and above comes from a newer build and
/// is never downgraded, while `v0` and below is older than the first physics
/// layout that was ever written.
pub(crate) fn unsupported_physics_version(
    layout: FormatVersion,
    found: FormatVersion,
) -> PhysicsSegmentError {
    let reason = if found > layout {
        crate::format::VersionRejection::FromNewer
    } else {
        crate::format::VersionRejection::TooOld
    };
    PhysicsSegmentError::UnsupportedVersion(UnsupportedVersion::new(
        FormatTag::Physics,
        found,
        VersionRange::new(layout, layout),
        reason,
    ))
}
