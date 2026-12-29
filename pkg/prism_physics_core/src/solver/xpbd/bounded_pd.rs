//! Once-per-substep explicit generalized-force actuation.
//!
//! All feedback samples precede every actuator write. Impulses are applied
//! before prediction, so both serial and scratch-island velocity recovery see
//! the resulting displacement. This pass is never called by an iteration.

use super::rigid::{inv_inertia_world, inv_mass_world};
use crate::dynamics::assembly::JointLoadAccumulator;
use crate::joint::revolute::unit_axis;
use crate::joint::limits::rotation_vector;
use crate::joint::{
    BoundedPdChart, BoundedPdFailure, BoundedPdLaw, Joint, JointHandle, JointKind, JointStorage,
};
use crate::state::storage::BodyStorage;
use crate::state::view::BodySolverView;
use glam::{DVec3, Quat, Vec3};
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

/// Scalar joint coordinate and its exact world-space velocity Jacobian.
///
/// Shared by every once-per-substep generalized-force pass: explicit
/// [`BoundedPd`](crate::joint::BoundedPd) actuation and passive implicit
/// damping. `linear`/`angular` map a generalized impulse to the endpoint
/// velocity change; `pure_angular_a` is the side-A torque channel used for
/// breakable-load reporting.
pub(super) struct Coordinate {
    pub(super) q: f64,
    pub(super) linear: [DVec3; 2],
    pub(super) angular: [DVec3; 2],
    // Side-A pure torque only. Lever torque belongs to the linear load channel.
    pub(super) pure_angular_a: DVec3,
}

/// Why a scalar joint coordinate could not be built from the current poses.
///
/// Kept free of motor policy: damping composes with legacy family motors while
/// the explicit drive pass rejects them as [`BoundedPdFailure::ConflictingMotor`].
pub(super) enum KinematicsFailure {
    UnsupportedFamily,
    InvalidGeometry,
}

struct Prepared {
    handle: JointHandle,
    slots: [usize; 2],
    linear: [Vec3; 2],
    angular: [Vec3; 2],
    load_linear: Vec3,
    load_angular: Vec3,
    active: bool,
}

/// Anchor-relative chart geometry of a joint driven through a vector law.
///
/// Chart vectors and sampled efforts live in the first anchor frame, which is
/// the frame the reduced-coordinate articulation uses for spherical and fixed
/// joints. Both charts are built from one pose sample, so a pose drive cannot
/// observe the translation chart before and the rotation chart after its own
/// impulse.
struct VectorChart {
    /// World orientation of the first anchor frame.
    frame: Quat,
    /// Lever arms from each body centre to its own anchor point.
    lever: [Vec3; 2],
    /// Rotation-vector chart position and velocity, first anchor frame.
    rotation: (Vec3, Vec3),
    /// Anchor-displacement chart position and velocity, first anchor frame.
    translation: (Vec3, Vec3),
}

/// Disposable solver-owned work buffers. No body/joint references survive a
/// call, and generation validation is rebuilt even when capacity is reused.
#[derive(Default)]
pub(super) struct Scratch {
    valid: Vec<(JointHandle, bool)>,
    prepared: Vec<Prepared>,
    activity: Vec<bool>,
}

/// Truncates recycled buffers without returning their heap.
///
/// Implemented by every pass that keeps solver-owned scratch across substeps;
/// a dropped loan must never leak stale work into another world or step.
pub(super) trait Recyclable: Default {
    fn recycle(&mut self);
}

impl Recyclable for Scratch {
    fn recycle(&mut self) {
        self.valid.clear();
        self.prepared.clear();
        self.activity.clear();
    }
}

/// Exclusive scratch loans keep the existing shared-reference stepping APIs
/// Send + Sync. The mutex is held only while taking/returning the buffers, never
/// during simulation or caller-owned contact generation. A concurrent or
/// reentrant step receives independent scratch rather than sharing feedback.
pub(super) struct ScratchCache<T = Scratch>(Mutex<Option<T>>);

impl<T: Default> Default for ScratchCache<T> {
    fn default() -> Self {
        Self(Mutex::new(Some(T::default())))
    }
}

impl<T: Default> Clone for ScratchCache<T> {
    fn clone(&self) -> Self {
        // Cloning solver configuration must not copy stale work or its heap.
        Self::default()
    }
}

impl<T> core::fmt::Debug for ScratchCache<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("ScratchCache")
    }
}

impl<T: Recyclable> ScratchCache<T> {
    pub(super) fn checkout(&self) -> ScratchLoan<'_, T> {
        let scratch = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        ScratchLoan {
            cache: self,
            scratch,
        }
    }
}

pub(super) struct ScratchLoan<'a, T: Recyclable> {
    cache: &'a ScratchCache<T>,
    scratch: T,
}

impl<T: Recyclable> Deref for ScratchLoan<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.scratch
    }
}

impl<T: Recyclable> DerefMut for ScratchLoan<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.scratch
    }
}

impl<T: Recyclable> Drop for ScratchLoan<'_, T> {
    fn drop(&mut self) {
        // Clear lengths, not capacity. Unwinding a callback cannot leak old
        // activity into another world or make the scratch cache unavailable.
        self.scratch.recycle();
        let mut cached = self.cache.0.lock().unwrap_or_else(|e| e.into_inner());
        if cached.is_none() {
            *cached = Some(core::mem::take(&mut self.scratch));
        }
    }
}

/// Returns slots with nonzero accepted actuation, for pre-predict wake
/// propagation and post-solve sleep inhibition. Stale handles are checked
/// against storage generations before borrowing its slot-only solver view.
pub(super) fn apply<'a>(
    bodies: &mut BodyStorage,
    joints: &mut JointStorage,
    h: f32,
    loads: &mut JointLoadAccumulator,
    scratch: &'a mut Scratch,
) -> &'a [bool] {
    let Scratch {
        valid,
        prepared,
        activity,
    } = scratch;
    valid.clear();
    prepared.clear();
    activity.clear();
    // The ordinary (no explicit drive) solve must not allocate a body-sized
    // activity mask, endpoint list, or preparation buffer every substep.
    let mut has_drive = false;
    for (_, joint) in joints.active_entries_mut() {
        if joint.bounded_pd.is_some() {
            has_drive = true;
        } else {
            joint.bounded_pd_failure = None;
        }
    }
    if !has_drive {
        return activity;
    }
    valid.extend(
        joints
            .active_entries()
            .filter(|(_, joint)| joint.bounded_pd.is_some())
            .map(|(handle, joint)| {
                (
                    handle,
                    joint.anchor_a.body != joint.anchor_b.body
                        && bodies.contains(joint.anchor_a.body)
                        && bodies.contains(joint.anchor_b.body),
                )
            }),
    );
    let view = bodies.solver_view_mut();
    activity.resize(view.slot_count(), false);
    for ((handle, joint), (validated_handle, valid)) in joints
        .active_entries_mut()
        .filter(|(_, joint)| joint.bounded_pd.is_some())
        .zip(valid.iter().copied())
    {
        debug_assert_eq!(handle, validated_handle);
        let Some(policy) = joint.bounded_pd else {
            joint.bounded_pd_failure = None;
            continue;
        };
        let sample = if valid {
            prepare(&view, handle, joint, policy, h)
        } else {
            Err(BoundedPdFailure::InvalidEndpoints)
        };
        match sample {
            Ok(sample) => {
                joint.bounded_pd_failure = None;
                prepared.push(sample);
            }
            Err(error) => joint.bounded_pd_failure = Some(error),
        }
    }
    // Feedback above used exactly the same pre-actuation velocities, even
    // when several motors share a body. Validate both endpoints before any
    // write, including overflow caused by the sum of accepted impulses.
    for sample in prepared.drain(..) {
        let mut linear = [Vec3::ZERO; 2];
        let mut angular = [Vec3::ZERO; 2];
        let mut finite = true;
        for side in 0..2 {
            let slot = sample.slots[side];
            linear[side] = view.linear_velocities[slot] + sample.linear[side];
            angular[side] = view.angular_velocities[slot] + sample.angular[side];
            finite &= linear[side].is_finite() && angular[side].is_finite();
        }
        if !finite {
            joints
                .get_mut(sample.handle)
                .expect("live sampled joint")
                .bounded_pd_failure = Some(BoundedPdFailure::NonFiniteImpulse);
            continue;
        }
        if sample.active {
            loads
                .record_impulse(sample.handle, sample.load_linear, sample.load_angular, h)
                .expect("prepared finite actuator loads share the substep dt");
        }
        for side in 0..2 {
            let slot = sample.slots[side];
            if view.is_dynamic(slot) {
                view.linear_velocities[slot] = linear[side];
                view.angular_velocities[slot] = angular[side];
                if sample.active {
                    activity[slot] = true;
                    view.sleeping[slot] = false;
                    view.sleep_timers[slot] = 0.0;
                }
            }
        }
    }
    activity
}

fn prepare(
    view: &BodySolverView<'_>,
    handle: JointHandle,
    joint: &mut Joint,
    policy: crate::joint::BoundedPd,
    h: f32,
) -> Result<Prepared, BoundedPdFailure> {
    match policy.chart() {
        BoundedPdChart::Scalar => prepare_scalar(view, handle, joint, policy, h),
        BoundedPdChart::Angular | BoundedPdChart::Pose => {
            prepare_vector(view, handle, joint, policy, h)
        }
    }
}

fn prepare_scalar(
    view: &BodySolverView<'_>,
    handle: JointHandle,
    joint: &mut Joint,
    policy: crate::joint::BoundedPd,
    h: f32,
) -> Result<Prepared, BoundedPdFailure> {
    let slots = [
        joint.anchor_a.body.index() as usize,
        joint.anchor_b.body.index() as usize,
    ];
    let coordinate = coordinate(view, joint)?;
    let mut speed = 0.0;
    for (side, &slot) in slots.iter().enumerate() {
        speed += coordinate.linear[side].dot(view.linear_velocities[slot].as_dvec3())
            + coordinate.angular[side].dot(view.angular_velocities[slot].as_dvec3());
    }
    let effort = policy
        .effort(coordinate.q, speed)
        .map_err(BoundedPdFailure::Sample)?;
    let impulse = effort * f64::from(h);
    if !h.is_finite() || h <= 0.0 || !impulse.is_finite() {
        return Err(BoundedPdFailure::NonFiniteImpulse);
    }
    // Reflected rotor inertia is an internal mass on this coordinate, so the
    // same generalized impulse changes the endpoints by `W' / W`, not `1`.
    // The effort cap still acts on the impulse, never on this factor.
    let body_share = joint.joint_armature.map_or(1.0, |armature| {
        if armature.inertia() == 0.0 {
            return 1.0;
        }
        let mut w = 0.0;
        for (side, &slot) in slots.iter().enumerate() {
            if !view.is_dynamic(slot) {
                continue;
            }
            let mass = view.mass_props[slot];
            let orientation = view.orientations[slot];
            w += coordinate.linear[side].dot(
                inv_mass_world(mass.inv_mass, orientation).as_dmat3()
                    * coordinate.linear[side],
            ) + coordinate.angular[side].dot(
                inv_inertia_world(mass.inv_inertia, orientation).as_dmat3()
                    * coordinate.angular[side],
            );
        }
        (1.0 + armature.inertia() * w).recip()
    });
    if !body_share.is_finite() {
        return Err(BoundedPdFailure::NonFiniteImpulse);
    }
    let mut linear = [Vec3::ZERO; 2];
    let mut angular = [Vec3::ZERO; 2];
    for (side, &slot) in slots.iter().enumerate() {
        if !view.is_dynamic(slot) {
            continue;
        }
        let mass = view.mass_props[slot];
        let orientation = view.orientations[slot];
        linear[side] = (inv_mass_world(mass.inv_mass, orientation).as_dmat3()
            * (coordinate.linear[side] * impulse))
            .as_vec3();
        angular[side] = (inv_inertia_world(mass.inv_inertia, orientation).as_dmat3()
            * (coordinate.angular[side] * impulse))
            .as_vec3();
        linear[side] *= body_share as f32;
        angular[side] *= body_share as f32;
    }
    let load_linear = (coordinate.linear[0] * impulse).as_vec3();
    let load_angular = (coordinate.pure_angular_a * impulse).as_vec3();
    if !linear
        .into_iter()
        .chain(angular)
        .chain([load_linear, load_angular])
        .all(Vec3::is_finite)
    {
        return Err(BoundedPdFailure::NonFiniteImpulse);
    }
    Ok(Prepared {
        handle,
        slots,
        linear,
        angular,
        load_linear,
        load_angular,
        active: impulse != 0.0 && slots.into_iter().any(|slot| view.is_dynamic(slot)),
    })
}

/// Samples a three-axis law and distributes its wrench to both endpoints.
///
/// The chart is sampled once, before any actuator write, exactly like the
/// scalar law: one impulse per accepted substep, never per position iteration.
fn prepare_vector(
    view: &BodySolverView<'_>,
    handle: JointHandle,
    joint: &mut Joint,
    policy: crate::joint::BoundedPd,
    h: f32,
) -> Result<Prepared, BoundedPdFailure> {
    let slots = [
        joint.anchor_a.body.index() as usize,
        joint.anchor_b.body.index() as usize,
    ];
    let chart = vector_chart(view, joint)?;
    // A vector law is only meaningful on the family whose chart it samples.
    let (force, torque) = match (policy.law(), &joint.kind) {
        (BoundedPdLaw::Angular(law), JointKind::Spherical(_)) => {
            let target = law
                .retargeted(joint.limits.clamp_spherical_rotation(law.target_position()))
                .map_err(BoundedPdFailure::Sample)?;
            let effort = target
                .effort(chart.rotation.0, chart.rotation.1)
                .map_err(BoundedPdFailure::Sample)?;
            (Vec3::ZERO, effort)
        }
        (
            BoundedPdLaw::Pose {
                translation,
                rotation,
            },
            JointKind::Fixed(_),
        ) => {
            let translation_target = translation
                .retargeted(
                    joint
                        .limits
                        .clamp_fixed_translation(translation.target_position()),
                )
                .map_err(BoundedPdFailure::Sample)?;
            let rotation_target = rotation
                .retargeted(joint.limits.clamp_fixed_rotation(rotation.target_position()))
                .map_err(BoundedPdFailure::Sample)?;
            let force = translation_target
                .effort(chart.translation.0, chart.translation.1)
                .map_err(BoundedPdFailure::Sample)?;
            let torque = rotation_target
                .effort(chart.rotation.0, chart.rotation.1)
                .map_err(BoundedPdFailure::Sample)?;
            (force, torque)
        }
        _ => return Err(BoundedPdFailure::UnsupportedFamily),
    };
    if !h.is_finite() || h <= 0.0 {
        return Err(BoundedPdFailure::NonFiniteImpulse);
    }
    // Generalized force/torque act on B relative to A. The pair is a wrench at
    // the anchor, so side B receives the wrench and side A its negation; the
    // lever arm turns the force into torque about each centre of mass.
    let force_world = chart.frame * force;
    let torque_world = chart.frame * torque;
    let impulse_force = force_world * h;
    let impulse_torque = torque_world * h;
    let mut linear = [Vec3::ZERO; 2];
    let mut angular = [Vec3::ZERO; 2];
    for (side, &slot) in slots.iter().enumerate() {
        if !view.is_dynamic(slot) {
            continue;
        }
        let sign = if side == 0 { -1.0 } else { 1.0 };
        let side_linear = impulse_force * sign;
        let side_angular = impulse_torque * sign + chart.lever[side].cross(side_linear);
        let mass = view.mass_props[slot];
        let orientation = view.orientations[slot];
        linear[side] =
            (inv_mass_world(mass.inv_mass, orientation).as_dmat3() * side_linear.as_dvec3())
                .as_vec3();
        angular[side] =
            (inv_inertia_world(mass.inv_inertia, orientation).as_dmat3() * side_angular.as_dvec3())
                .as_vec3();
    }
    // Reported loads are the impulses on side A; the lever torque already lives
    // in the linear channel, matching `record_impulse`'s convention.
    let load_linear = -impulse_force;
    let load_angular = -impulse_torque;
    if !linear
        .into_iter()
        .chain(angular)
        .chain([load_linear, load_angular])
        .all(Vec3::is_finite)
    {
        return Err(BoundedPdFailure::NonFiniteImpulse);
    }
    let active = (force != Vec3::ZERO || torque != Vec3::ZERO)
        && slots.into_iter().any(|slot| view.is_dynamic(slot));
    Ok(Prepared {
        handle,
        slots,
        linear,
        angular,
        load_linear,
        load_angular,
        active,
    })
}

/// Builds the two vector charts of a spherical or fixed joint from one pose
/// sample. Both charts are expressed in the first anchor frame.
fn vector_chart(
    view: &BodySolverView<'_>,
    joint: &Joint,
) -> Result<VectorChart, BoundedPdFailure> {
    let a = joint.anchor_a;
    let b = joint.anchor_b;
    let slots = [a.body.index() as usize, b.body.index() as usize];
    let orientations = [view.orientations[slots[0]], view.orientations[slots[1]]];
    if !orientations
        .into_iter()
        .chain([a.local_frame, b.local_frame])
        .all(unit_frame)
        || ![
            a.local_point,
            b.local_point,
            view.positions[slots[0]],
            view.positions[slots[1]],
            view.linear_velocities[slots[0]],
            view.linear_velocities[slots[1]],
            view.angular_velocities[slots[0]],
            view.angular_velocities[slots[1]],
        ]
        .into_iter()
        .all(Vec3::is_finite)
    {
        return Err(BoundedPdFailure::InvalidGeometry);
    }
    let frame_a = (orientations[0] * a.local_frame).normalize();
    let frame_b = (orientations[1] * b.local_frame).normalize();
    let inverse_a = frame_a.inverse();
    let lever = [
        orientations[0] * a.local_point,
        orientations[1] * b.local_point,
    ];
    let displacement = (view.positions[slots[1]] + lever[1])
        - (view.positions[slots[0]] + lever[0]);
    let rotation = inverse_a * rotation_vector(frame_b * inverse_a);
    let translation_velocity = inverse_a
        * ((view.linear_velocities[slots[1]]
            + view.angular_velocities[slots[1]].cross(lever[1]))
            - (view.linear_velocities[slots[0]]
                + view.angular_velocities[slots[0]].cross(lever[0])));
    let rotation_velocity = inverse_a
        * (view.angular_velocities[slots[1]] - view.angular_velocities[slots[0]]);
    if !rotation.is_finite()
        || !displacement.is_finite()
        || !translation_velocity.is_finite()
        || !rotation_velocity.is_finite()
    {
        return Err(BoundedPdFailure::InvalidGeometry);
    }
    Ok(VectorChart {
        frame: frame_a,
        lever,
        rotation: (rotation, rotation_velocity),
        translation: (inverse_a * displacement, translation_velocity),
    })
}

fn coordinate(
    view: &BodySolverView<'_>,
    joint: &mut Joint,
) -> Result<Coordinate, BoundedPdFailure> {
    // The XPBD family `Motor` is solved as a position/velocity constraint; an
    // explicit generalized-force drive on the same coordinate would fight it.
    // Passive damping has no such conflict and uses the shared kinematics.
    let conflicting_motor = match joint.kind {
        JointKind::Revolute(params) => params.motor.is_some(),
        JointKind::Prismatic(params) => params.motor.is_some(),
        _ => false,
    };
    if conflicting_motor {
        return Err(BoundedPdFailure::ConflictingMotor);
    }
    coordinate_kinematics(view, joint).map_err(BoundedPdFailure::from)
}

impl From<KinematicsFailure> for BoundedPdFailure {
    fn from(failure: KinematicsFailure) -> Self {
        match failure {
            KinematicsFailure::UnsupportedFamily => BoundedPdFailure::UnsupportedFamily,
            KinematicsFailure::InvalidGeometry => BoundedPdFailure::InvalidGeometry,
        }
    }
}

/// Builds the scalar joint coordinate and its exact world-space velocity
/// Jacobian for a revolute or prismatic joint.
///
/// The caller is responsible for family-specific policy checks; this function
/// only rejects unsupported families and undefined geometry.
pub(super) fn coordinate_kinematics(
    view: &BodySolverView<'_>,
    joint: &mut Joint,
) -> Result<Coordinate, KinematicsFailure> {
    let a = joint.anchor_a;
    let b = joint.anchor_b;
    let slots = [a.body.index() as usize, b.body.index() as usize];
    let orientations = [view.orientations[slots[0]], view.orientations[slots[1]]];
    if !orientations
        .into_iter()
        .chain([a.local_frame, b.local_frame])
        .all(unit_frame)
        || ![
            a.local_point,
            b.local_point,
            view.positions[slots[0]],
            view.positions[slots[1]],
        ]
        .into_iter()
        .all(Vec3::is_finite)
    {
        return Err(KinematicsFailure::InvalidGeometry);
    }
    match joint.kind {
        JointKind::Revolute(params) => {
            let gradient = joint
                .revolute_state
                .observe(params.axis, a, b, orientations)
                .ok_or(KinematicsFailure::InvalidGeometry)?
                .as_dvec3();
            Ok(Coordinate {
                q: joint
                    .revolute_state
                    .angle()
                    .ok_or(KinematicsFailure::InvalidGeometry)?,
                linear: [DVec3::ZERO; 2],
                angular: [-gradient, gradient],
                pure_angular_a: -gradient,
            })
        }
        JointKind::Prismatic(params) => {
            let axis = unit_axis(params.axis).ok_or(KinematicsFailure::InvalidGeometry)?;
            let n = ((orientations[0] * a.local_frame).normalize() * axis).as_dvec3();
            let ra = (orientations[0] * a.local_point).as_dvec3();
            let rb = (orientations[1] * b.local_point).as_dvec3();
            let d =
                view.positions[slots[1]].as_dvec3() + rb - view.positions[slots[0]].as_dvec3() - ra;
            // q = (pB - pA) dot nA. Rotating A rotates nA as well as pA.
            let transport = n.cross(d);
            Ok(Coordinate {
                q: d.dot(n),
                linear: [-n, n],
                angular: [-ra.cross(n) + transport, rb.cross(n)],
                pure_angular_a: transport,
            })
        }
        _ => Err(KinematicsFailure::UnsupportedFamily),
    }
}

fn unit_frame(q: Quat) -> bool {
    q.is_finite() && (q.length_squared() - 1.0).abs() <= 1.0e-4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::{BoundedPd, JointAnchor, JointDesc, PrismaticJoint, RevoluteJoint};
    use crate::state::body::{BodyDesc, SolverMassProperties};

    fn slider(
        a: crate::state::handle::BodyHandle,
        b: crate::state::handle::BodyHandle,
    ) -> JointDesc {
        JointDesc::new(
            JointAnchor::at_center(a),
            JointAnchor::at_center(b),
            JointKind::Prismatic(PrismaticJoint::new(Vec3::X)),
        )
    }

    fn near(a: Vec3, b: Vec3, epsilon: f32) {
        assert!((a - b).length() < epsilon, "{a:?} != {b:?}");
    }

    #[test]
    fn no_pd_returns_an_unallocated_activity_mask_and_preserves_state() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let mut joints = JointStorage::new();
        let handle = joints.insert(slider(a, b));
        joints.get_mut(handle).unwrap().bounded_pd_failure =
            Some(BoundedPdFailure::InvalidGeometry);
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        let activity = apply(&mut bodies, &mut joints, 0.01, &mut loads, &mut scratch);
        assert!(activity.is_empty());
        assert_eq!(scratch.valid.capacity(), 0);
        assert_eq!(scratch.prepared.capacity(), 0);
        assert_eq!(scratch.activity.capacity(), 0);
        assert!(loads.is_empty());
        assert_eq!(bodies.linear_velocity(b), Some(Vec3::ZERO));
        assert_eq!(joints.get(handle).unwrap().bounded_pd_failure, None);
    }

    #[test]
    fn shared_body_feedback_is_frozen_before_any_impulse() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let mut joints = JointStorage::new();
        let policy = BoundedPd::new(0.0, 1.0, 0.0, 1.0, 10.0).unwrap();
        joints.insert(slider(a, b).with_bounded_pd(policy));
        joints.insert(slider(a, b).with_bounded_pd(policy));
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        let activity = apply(&mut bodies, &mut joints, 0.25, &mut loads, &mut scratch);
        near(bodies.linear_velocity(b).unwrap(), Vec3::X * 0.5, 1.0e-7);
        assert!(activity[b.index() as usize]);
        for entry in loads.loads().unwrap() {
            near(entry.load.linear_impulse, -Vec3::X * 0.25, 1.0e-7);
        }
    }

    #[test]
    fn off_manifold_slider_uses_rotated_effective_mass_and_pure_break_torque() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::new(2.0, 3.0, 0.0)));
        bodies.set_orientation(a, Quat::from_rotation_z(core::f32::consts::FRAC_PI_2));
        bodies.set_solver_mass_properties(
            a,
            SolverMassProperties {
                inv_mass: Vec3::new(2.0, 3.0, 4.0),
                inv_inertia: Vec3::new(5.0, 6.0, 7.0),
            },
        );
        let mut desc = slider(a, b);
        desc.anchor_a.local_point = Vec3::X;
        desc.anchor_b.local_point = Vec3::Z;
        let mut joints = JointStorage::new();
        let handle =
            joints.insert(desc.with_bounded_pd(BoundedPd::new(100.0, 0.0, 1.0, 0.0, 2.0).unwrap()));
        let mut loads = JointLoadAccumulator::new();
        apply(
            &mut bodies,
            &mut joints,
            0.25,
            &mut loads,
            &mut Scratch::default(),
        );
        // n = +Y, ra = +Y, rb = +Z, d = (2,2,1).
        // n x d = (1,0,-2); rb x n = -X; impulse = 0.5.
        near(bodies.linear_velocity(a).unwrap(), -Vec3::Y, 2.0e-6);
        near(bodies.linear_velocity(b).unwrap(), Vec3::Y * 0.5, 2.0e-6);
        near(
            bodies.angular_velocity(a).unwrap(),
            Vec3::new(3.0, 0.0, -7.0),
            3.0e-6,
        );
        near(bodies.angular_velocity(b).unwrap(), -Vec3::X * 0.5, 2.0e-6);
        let measured = loads.loads().unwrap();
        assert_eq!(measured[0].joint, handle);
        near(measured[0].load.linear_impulse, -Vec3::Y * 0.5, 2.0e-6);
        near(
            measured[0].load.angular_impulse,
            Vec3::new(0.5, 0.0, -1.0),
            2.0e-6,
        );
    }

    #[test]
    fn scalar_jacobians_match_world_pose_finite_differences() {
        for hinge in [false, true] {
            let mut bodies = BodyStorage::new();
            let a = bodies.insert(BodyDesc::dynamic_at(Vec3::new(-0.3, 0.2, 0.6)));
            let b = bodies.insert(BodyDesc::dynamic_at(Vec3::new(0.7, -0.4, 0.5)));
            let qa = Quat::from_rotation_x(0.4) * Quat::from_rotation_y(-0.3);
            let qb = Quat::from_rotation_z(0.7) * Quat::from_rotation_x(-0.2);
            bodies.set_orientation(a, qa);
            bodies.set_orientation(b, qb);
            let mut desc = slider(a, b);
            desc.anchor_a =
                JointAnchor::new(a, Vec3::new(0.2, 0.4, -0.1), Quat::from_rotation_y(0.2));
            desc.anchor_b =
                JointAnchor::new(b, Vec3::new(-0.1, 0.2, 0.3), Quat::from_rotation_x(-0.3));
            if hinge {
                desc.kind = JointKind::Revolute(RevoluteJoint::new(Vec3::X));
            }
            let mut joints = JointStorage::new();
            let handle = joints.insert(desc);
            let original = joints.get(handle).unwrap().clone();
            let analytic = coordinate(&bodies.solver_view_mut(), &mut original.clone()).unwrap();
            let epsilon = 1.0e-3;
            for (side, handle) in [a, b].into_iter().enumerate() {
                for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                    for angular in [false, true] {
                        let pose = bodies.position(handle).unwrap();
                        let orientation = bodies.orientation(handle).unwrap();
                        let mut samples = [0.0; 2];
                        for (sample, sign) in samples.iter_mut().zip([-1.0, 1.0]) {
                            if angular {
                                bodies.set_orientation(
                                    handle,
                                    Quat::from_scaled_axis(axis * (sign * epsilon)) * orientation,
                                );
                            } else {
                                bodies.set_position(handle, pose + axis * (sign * epsilon));
                            }
                            *sample = coordinate(&bodies.solver_view_mut(), &mut original.clone())
                                .unwrap()
                                .q;
                        }
                        bodies.set_position(handle, pose);
                        bodies.set_orientation(handle, orientation);
                        let numerical = (samples[1] - samples[0]) / (2.0 * f64::from(epsilon));
                        let expected = if angular {
                            analytic.angular[side]
                        } else {
                            analytic.linear[side]
                        }
                        .dot(axis.as_dvec3());
                        assert!((numerical - expected).abs() < 3.0e-4,
                            "hinge={hinge} side={side} angular={angular}: {numerical} != {expected}");
                    }
                }
            }
        }
    }

    #[test]
    fn anchor_lever_torque_is_not_counted_twice_in_break_loads() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::Y));
        let mut desc = slider(a, b);
        desc.anchor_a.local_point = Vec3::Y;
        desc.anchor_b.local_point = Vec3::Z;
        let mut joints = JointStorage::new();
        joints.insert(desc.with_bounded_pd(BoundedPd::new(10.0, 0.0, 1.0, 0.0, 2.0).unwrap()));
        let mut loads = JointLoadAccumulator::new();
        apply(
            &mut bodies,
            &mut joints,
            0.5,
            &mut loads,
            &mut Scratch::default(),
        );
        // A receives +Z lever torque and -Y transport torque, but the
        // break channel records only -Y (the X force accounts for the lever).
        near(
            bodies.angular_velocity(a).unwrap(),
            Vec3::Z - Vec3::Y,
            1.0e-7,
        );
        near(
            loads.loads().unwrap()[0].load.angular_impulse,
            -Vec3::Y,
            1.0e-7,
        );
    }

    #[test]
    fn overflow_is_atomic_for_both_endpoints_and_records_no_load_or_wake() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let b = bodies
            .insert(BodyDesc::dynamic_at(Vec3::ZERO).with_linear_velocity(Vec3::X * f32::MAX));
        let mut joints = JointStorage::new();
        let handle = joints.insert(
            slider(a, b).with_bounded_pd(
                BoundedPd::new(
                    0.0,
                    f64::from(f32::MAX) * 2.0,
                    0.0,
                    1.0,
                    f64::from(f32::MAX),
                )
                .unwrap(),
            ),
        );
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        let active = apply(&mut bodies, &mut joints, 1.0, &mut loads, &mut scratch);
        assert_eq!(
            joints.get(handle).unwrap().bounded_pd_failure,
            Some(BoundedPdFailure::NonFiniteImpulse)
        );
        assert_eq!(bodies.linear_velocity(a), Some(Vec3::ZERO));
        assert_eq!(bodies.linear_velocity(b), Some(Vec3::X * f32::MAX));
        assert!(loads.is_empty());
        assert!(!active.iter().any(|&value| value));
    }

    #[test]
    fn stale_generation_never_actuates_the_replacement_slot() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let mut joints = JointStorage::new();
        let handle = joints
            .insert(slider(a, b).with_bounded_pd(BoundedPd::new(1.0, 0.0, 1.0, 0.0, 1.0).unwrap()));
        let mut scratch = Scratch::default();
        let mut loads = JointLoadAccumulator::new();
        // Reuse scratch that has already accepted this exact joint/slot pair.
        apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        assert!(bodies.linear_velocity(b).unwrap().x > 0.0);
        loads.clear();
        bodies.remove(b);
        let replacement = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        assert_eq!(replacement.index(), b.index());
        apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        assert_eq!(
            joints.get(handle).unwrap().bounded_pd_failure,
            Some(BoundedPdFailure::InvalidEndpoints)
        );
        assert_eq!(bodies.linear_velocity(replacement), Some(Vec3::ZERO));
        assert!(loads.is_empty());
    }

    fn capacities(scratch: &Scratch) -> (usize, usize, usize) {
        (
            scratch.valid.capacity(),
            scratch.prepared.capacity(),
            scratch.activity.capacity(),
        )
    }

    #[test]
    fn scratch_reuses_all_buffers_after_no_drive_and_disabled_intervals() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let mut joints = JointStorage::new();
        let policy = BoundedPd::new(1.0, 0.0, 2.0, 3.0, 0.0).unwrap();
        let handles: Vec<_> = (0..32)
            .map(|_| joints.insert(slider(a, b).with_bounded_pd(policy)))
            .collect();
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        let retained = capacities(&scratch);
        let pointers = (
            scratch.valid.as_ptr(),
            scratch.prepared.as_ptr(),
            scratch.activity.as_ptr(),
        );
        assert!(retained.0 >= handles.len());
        assert!(retained.1 >= handles.len());
        assert!(retained.2 >= 2);
        for _ in 0..16 {
            for &handle in &handles {
                joints.get_mut(handle).unwrap().bounded_pd = None;
            }
            assert!(apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch).is_empty());
            for &handle in &handles {
                let joint = joints.get_mut(handle).unwrap();
                joint.bounded_pd = Some(policy);
                joint.enabled = false;
            }
            assert!(apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch).is_empty());
            for &handle in &handles {
                joints.get_mut(handle).unwrap().enabled = true;
            }
            let activity = apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
            assert_eq!(activity.len(), 2);
            assert!(!activity.iter().any(|&active| active));
            assert_eq!(scratch.valid.len(), handles.len());
            assert!(scratch.prepared.is_empty());
            assert_eq!(capacities(&scratch), retained);
            assert_eq!(
                (
                    scratch.valid.as_ptr(),
                    scratch.prepared.as_ptr(),
                    scratch.activity.as_ptr()
                ),
                pointers,
            );
        }
        assert!(loads.is_empty());
    }

    #[test]
    fn reused_scratch_rebuilds_joint_generations_and_clears_activity() {
        let mut bodies = BodyStorage::new();
        let a = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let b = bodies.insert(BodyDesc::dynamic_at(Vec3::ZERO));
        let mut joints = JointStorage::new();
        let old = joints
            .insert(slider(a, b).with_bounded_pd(BoundedPd::new(1.0, 0.0, 1.0, 0.0, 1.0).unwrap()));
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        assert!(apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch)[b.index() as usize]);
        assert!(joints.remove(old));
        let replacement = joints
            .insert(slider(a, b).with_bounded_pd(BoundedPd::new(1.0, 0.0, 1.0, 0.0, 0.0).unwrap()));
        assert_eq!(replacement.index(), old.index());
        assert_ne!(replacement, old);
        loads.clear();
        let velocity = bodies.linear_velocity(b);
        let activity = apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        assert!(!activity.iter().any(|&active| active));
        assert_eq!(scratch.valid, vec![(replacement, true)]);
        assert_eq!(bodies.linear_velocity(b), velocity);
        assert!(loads.is_empty());
    }

    #[test]
    fn scratch_loans_are_independent_return_on_unwind_and_clone_empty() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<super::super::XpbdSolver>();
        let cache: ScratchCache = ScratchCache::default();
        let mut outer = cache.checkout();
        outer.activity.resize(32, true);
        let retained = outer.activity.as_ptr();
        // Reentry must neither lock the simulation nor share the outer mask.
        let mut nested = cache.checkout();
        assert_eq!(capacities(&nested), (0, 0, 0));
        nested.activity.resize(64, false);
        assert_ne!(nested.activity.as_ptr(), retained);
        assert!(outer.activity.iter().all(|&active| active));
        let clone = cache.clone();
        assert_eq!(capacities(&clone.checkout()), (0, 0, 0));
        drop(outer);
        drop(nested);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut loan = cache.checkout();
            assert_eq!(loan.activity.as_ptr(), retained);
            assert!(loan.activity.is_empty());
            loan.activity.resize(32, true);
            panic!("simulate a caller callback unwinding");
        }));
        assert!(result.is_err());
        let restored = cache.checkout();
        assert!(restored.valid.is_empty());
        assert!(restored.prepared.is_empty());
        assert!(restored.activity.is_empty());
        assert_eq!(restored.activity.as_ptr(), retained);
        assert!(restored.activity.capacity() >= 32);
    }
}
