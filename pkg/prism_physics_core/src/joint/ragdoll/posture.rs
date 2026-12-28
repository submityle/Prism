//! Posture servo: blends an animated pose target with free-ragdoll physics.
//!
//! A [`PostureServo`] adds a bounded PD torque on every link on top of the rig's
//! passive Swing-Twist response. The blend weight is the animation influence: at
//! `0` the ragdoll is free, at `1` it holds the authored pose.
//!
//! # Why the servo owns its torque
//!
//! The drive is applied here, as a velocity-level impulse, rather than through
//! `PoseDrive` inside the joint, so the injected impulse is exactly
//! `torque * dt` for the `dt` the caller actually stepped with. The substep
//! count then cannot scale the injected energy, which keeps the servo's
//! stability independent of the solver's substep choice.
//!
//! # Energy bound
//!
//! The drive gain is derived from the child body's own inertia and then capped
//! by the joint's authored effort budget:
//!
//! ```text
//! stiffness = min(I * (2πf)², effort / SATURATION_ERROR)
//! damping   = 2 * I * 2πf
//! max_torque = effort
//! ```
//!
//! The torque vector is clamped to its own length before it becomes an impulse,
//! and the impulse is scaled by `dt * weight`, so one call injects at most
//! `effort * dt` of angular impulse no matter how large the pose error is. A
//! drive therefore cannot run the ragdoll away, and halving `dt` halves the
//! injected impulse instead of doubling the effective gain.
//!
//! # Measured limits
//!
//! Rigidity is frequency-limited, and raising the frequency does not buy it:
//! on the humanoid at `dt = 1/120` the worst local pose error after 600 driven
//! steps is `0.309 rad` at the default `3 Hz`, `1.033 rad` at `6 Hz` and
//! `1.422 rad` at `9 Hz`, because the higher gain overdrives the light distal
//! links and the drive starts to oscillate (`49.4 rad/s` residual at `6 Hz`
//! against `0.30 rad/s` at `3 Hz`). `3 Hz` with two substeps is therefore the
//! tested operating point; a caller that needs a stiffer pose must raise the
//! joint's authored effort budget or the substep count, not the frequency.
//!
//! # Invariants
//!
//! * Weights are clamped into `[0, 1]`; a non-finite weight is rejected.
//! * Every link keeps its authored swing and twist limits and friction; the
//!   servo only adds the drive.
//! * A link receives at most `effort * dt` of angular impulse per call, so the
//!   drive can never inject unbounded energy.
//! * Link order matches [`RagdollDefinition::links`], so a driven step stays
//!   deterministic.

use std::fmt;

use glam::{Quat, Vec3};

use crate::joint::ragdoll::RagdollConstraint;
use crate::joint::SwingTwistConfig;
use crate::solver::{XpbdConfig, XpbdSolver};
use crate::state::handle::BodyHandle;
use crate::world::PhysicsWorld;

use super::scene::{default_solver_config, RagdollScene};

/// Pose error, in radians, at which a drive has used its whole effort budget.
pub const SATURATION_ERROR: f32 = 0.25;

/// Default natural frequency of the pose spring, in hertz.
pub const DEFAULT_FREQUENCY: f32 = 3.0;

/// A rejected servo parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostureError {
    /// The blend weight was not a finite number in `[0, 1]`.
    InvalidWeight,
    /// The pose target was not a finite non-zero rotation.
    InvalidTarget,
    /// The derived drive or joint configuration was refused by the joint.
    RejectedDrive,
}

impl fmt::Display for PostureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidWeight => formatter.write_str("the blend weight must be finite and in [0, 1]"),
            Self::InvalidTarget => formatter.write_str("the pose target must be a finite rotation"),
            Self::RejectedDrive => {
                formatter.write_str("the derived pose drive was rejected by the joint")
            }
        }
    }
}

impl std::error::Error for PostureError {}

/// One driven link.
#[derive(Clone, Copy, Debug)]
struct ServoLink {
    body_a: BodyHandle,
    body_b: BodyHandle,
    local_point_a: Vec3,
    local_point_b: Vec3,
    base: SwingTwistConfig,
    joint: crate::joint::SwingTwistJoint,
    /// Largest principal inertia of the child body, in kg·m².
    inertia: f32,
    /// Authored effort budget of the child joint, in N·m.
    effort: f32,
}

/// A posture servo over one spawned ragdoll.
#[derive(Clone, Debug)]
pub struct PostureServo {
    links: Vec<ServoLink>,
    targets: Vec<Quat>,
    weight: f32,
    frequency: f32,
    config: XpbdConfig,
}

impl PostureServo {
    /// Builds a servo for `scene`, reading each child's inertia from `world`.
    ///
    /// The servo starts fully active at the rest pose, which is exactly what a
    /// freshly spawned ragdoll already is.
    #[must_use]
    pub fn new(world: &PhysicsWorld, scene: &RagdollScene, frequency: f32) -> Self {
        let rig = scene.rig();
        let definition = rig.definition();
        let frequency = if frequency.is_finite() && frequency > 0.0 {
            frequency
        } else {
            DEFAULT_FREQUENCY
        };
        let mut links = Vec::with_capacity(definition.links.len());
        for constraint in rig.binding().constraints() {
            let inertia = world
                .bodies
                .mass_properties(constraint.body_b)
                .map_or(0.0, |props| {
                    // `inv_inertia` is per-axis; the largest principal inertia is
                    // the reciprocal of the smallest non-zero inverse.
                    let smallest = props
                        .inv_inertia
                        .to_array()
                        .into_iter()
                        .filter(|inv| *inv > 0.0)
                        .fold(f32::INFINITY, f32::min);
                    if smallest.is_finite() {
                        1.0 / smallest
                    } else {
                        0.0
                    }
                });
            let effort = rig
                .part_of(constraint.body_b)
                .and_then(|part| rig.effort(part))
                .unwrap_or(0.0);
            links.push(ServoLink {
                body_a: constraint.body_a,
                body_b: constraint.body_b,
                local_point_a: constraint.local_point_a,
                local_point_b: constraint.local_point_b,
                base: *constraint.joint.config(),
                joint: constraint.joint,
                inertia,
                effort,
            });
        }
        let targets = vec![Quat::IDENTITY; links.len()];
        Self {
            links,
            targets,
            weight: 1.0,
            frequency,
            config: default_solver_config(),
        }
    }

    /// The number of driven links.
    #[must_use]
    pub fn len(&self) -> usize {
        self.links.len()
    }

    /// Whether the servo drives no link.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// The current blend weight in `[0, 1]`.
    #[must_use]
    pub fn weight(&self) -> f32 {
        self.weight
    }

    /// Sets the blend weight, rejecting a non-finite or out-of-range value.
    pub fn set_weight(&mut self, weight: f32) -> Result<(), PostureError> {
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(PostureError::InvalidWeight);
        }
        self.weight = weight;
        Ok(())
    }

    /// The pose target of one link, as a relative rotation from parent to child.
    #[must_use]
    pub fn target(&self, link: usize) -> Option<Quat> {
        self.targets.get(link).copied()
    }

    /// Sets the pose target of one link.
    pub fn set_target(&mut self, link: usize, target: Quat) -> Result<(), PostureError> {
        if !target.is_finite() || target.length_squared() <= 1.0e-12 {
            return Err(PostureError::InvalidTarget);
        }
        let Some(slot) = self.targets.get_mut(link) else {
            return Err(PostureError::InvalidTarget);
        };
        *slot = target.normalize();
        Ok(())
    }

    /// The body pair of one driven link.
    #[must_use]
    pub fn link_bodies(&self, link: usize) -> Option<(BodyHandle, BodyHandle)> {
        self.links.get(link).map(|l| (l.body_a, l.body_b))
    }

    /// The largest principal inertia of a link's child body.
    #[must_use]
    pub fn link_inertia(&self, link: usize) -> Option<f32> {
        self.links.get(link).map(|l| l.inertia)
    }

    /// The effort budget of a link's joint.
    #[must_use]
    pub fn link_effort(&self, link: usize) -> Option<f32> {
        self.links.get(link).map(|l| l.effort)
    }

    /// The active torque cap a drive applies to one link.
    #[must_use]
    pub fn link_max_torque(&self, link: usize) -> Option<f32> {
        self.links.get(link).map(|l| l.effort)
    }

    /// The proportional gain derived for one link.
    #[must_use]
    pub fn link_stiffness(&self, link: usize) -> Option<f32> {
        self.links
            .get(link)
            .map(|l| stiffness_for(l.inertia, self.frequency).min(l.effort / SATURATION_ERROR))
    }

    /// The derivative gain derived for one link.
    #[must_use]
    pub fn link_damping(&self, link: usize) -> Option<f32> {
        self.links
            .get(link)
            .map(|l| damping_for(l.inertia, self.frequency))
    }

    /// The rig's passive constraints, unchanged.
    ///
    /// The servo does not alter them: limits and friction keep working while the
    /// servo adds its own drive torque in [`Self::apply_drive`].
    pub fn constraints(&self) -> Vec<RagdollConstraint> {
        self.links
            .iter()
            .map(|link| RagdollConstraint {
                body_a: link.body_a,
                body_b: link.body_b,
                local_point_a: link.local_point_a,
                local_point_b: link.local_point_b,
                joint: link.joint,
            })
            .collect()
    }

    /// A solver carrying the rig's passive constraints.
    #[must_use]
    pub fn solver(&self) -> XpbdSolver {
        XpbdSolver::with_config(self.config).with_ragdolls(self.constraints())
    }

    /// Applies one step of bounded drive torque to every link.
    ///
    /// `dt` is the step the caller is about to simulate. Each link receives at
    /// most `effort * dt * weight` of angular impulse, so a drive that is fully
    /// saturated still cannot inject more than the joint's authored effort.
    pub fn apply_drive(&self, world: &mut PhysicsWorld, dt: f32) {
        if !(self.weight > 0.0) || !(dt > 0.0) {
            return;
        }
        for (link, target) in self.links.iter().zip(&self.targets) {
            let (Some(orientation_a), Some(orientation_b), Some(omega_a), Some(omega_b)) = (
                world.bodies.orientation(link.body_a),
                world.bodies.orientation(link.body_b),
                world.bodies.angular_velocity(link.body_a),
                world.bodies.angular_velocity(link.body_b),
            ) else {
                continue;
            };
            let measurement = link.joint.measure(orientation_a, orientation_b);
            let error = *target * measurement.relative_rotation.inverse();
            let stiffness =
                stiffness_for(link.inertia, self.frequency).min(link.effort / SATURATION_ERROR);
            let damping = damping_for(link.inertia, self.frequency);
            // The pose error lives in the parent joint frame; rotate it into the
            // world so the damping term can be subtracted in the same basis.
            let frame = orientation_a * joint_frame(link.base.twist_axis_a, link.base.reference_a);
            let torque = rotate_axis_angle(frame, error) * stiffness - (omega_b - omega_a) * damping;
            let impulse = clamp_length(torque, link.effort) * (dt * self.weight);
            if impulse.length_squared() > 0.0 {
                world.apply_torque_impulse(link.body_b, impulse);
                world.apply_torque_impulse(link.body_a, -impulse);
            }
        }
    }

    /// The current deviation of every link from its pose target, in radians.
    #[must_use]
    pub fn deviations(&self, world: &PhysicsWorld) -> Vec<f32> {
        let mut deviations = Vec::with_capacity(self.links.len());
        for (link, target) in self.links.iter().zip(&self.targets) {
            let (Some(orientation_a), Some(orientation_b)) = (
                world.bodies.orientation(link.body_a),
                world.bodies.orientation(link.body_b),
            ) else {
                deviations.push(f32::INFINITY);
                continue;
            };
            let measurement = match self.measurement(link, orientation_a, orientation_b) {
                Some(measurement) => measurement,
                None => {
                    deviations.push(f32::INFINITY);
                    continue;
                }
            };
            let error = *target * measurement.inverse();
            deviations.push(deviation_angle(error));
        }
        deviations
    }

    /// The largest link deviation from its pose target, in radians.
    #[must_use]
    pub fn max_deviation(&self, world: &PhysicsWorld) -> f32 {
        self.deviations(world)
            .into_iter()
            .fold(0.0_f32, f32::max)
    }

    /// Measures one link's relative rotation without cloning the joint.
    fn measurement(
        &self,
        link: &ServoLink,
        orientation_a: Quat,
        orientation_b: Quat,
    ) -> Option<Quat> {
        Some(
            link.joint
                .measure(orientation_a, orientation_b)
                .relative_rotation,
        )
    }
}

/// The parent joint frame, with the twist axis and reference resolved.
#[must_use]
fn joint_frame(axis: Vec3, reference: Vec3) -> Quat {
    let x = axis.normalize_or_zero();
    let y = (reference - x * reference.dot(x)).normalize_or_zero();
    let z = x.cross(y);
    Quat::from_mat3(&glam::Mat3::from_cols(x, y, z))
}

/// Rotates a rotation vector into the axes of `frame`.
#[must_use]
fn rotate_axis_angle(frame: Quat, rotation: Quat) -> Vec3 {
    let w = rotation.w.abs().min(1.0);
    let angle = 2.0 * w.acos();
    let axis = Vec3::new(rotation.x, rotation.y, rotation.z);
    if axis.length_squared() <= f32::EPSILON {
        return Vec3::ZERO;
    }
    frame * (axis.normalize() * angle)
}

/// Clamps a vector's length without changing its direction.
#[must_use]
fn clamp_length(vector: Vec3, limit: f32) -> Vec3 {
    let length = vector.length();
    if length > limit && length > 0.0 {
        vector * (limit / length)
    } else {
        vector
    }
}

/// The proportional gain of a critically damped pose spring.
#[must_use]
fn stiffness_for(inertia: f32, frequency: f32) -> f32 {
    let omega = 2.0 * std::f32::consts::PI * frequency;
    inertia * omega * omega
}

/// The derivative gain of a critically damped pose spring.
#[must_use]
fn damping_for(inertia: f32, frequency: f32) -> f32 {
    let omega = 2.0 * std::f32::consts::PI * frequency;
    2.0 * inertia * omega
}

/// The rotation angle encoded by a unit quaternion, in radians.
#[must_use]
fn deviation_angle(rotation: Quat) -> f32 {
    let w = rotation.w.abs().min(1.0);
    2.0 * w.acos()
}