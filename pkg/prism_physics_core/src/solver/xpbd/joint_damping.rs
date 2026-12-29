//! Once-per-substep implicit viscous damping for scalar joint coordinates.
//!
//! Every enabled [`JointDamping`](crate::joint::JointDamping) policy contributes
//! the physical generalized force `-coefficient * qd` to the same fixed
//! substep. It is integrated with backward Euler, so the discrete equation for
//! one row is `qd_new = qd - h * coefficient * qd_new`; rows that share a body
//! are factored together because the endpoint identity matrices couple them.
//! A joint's reflected inertia (`armature`) is added in parallel to that row's
//! generalized inertia, so the row uses `W' = 1 / (1 / W + armature)` with
//! `W = J M^-1 J^T`; the added diagonal is an exact mass term, not a decay
//! approximation, and it never changes either body's mass properties.
//!
//! # Atomicity
//!
//! A family that has no scalar coordinate (`Spherical`, `Fixed`) cannot carry
//! this policy at all. That is a fact about one joint's authoring, so it is
//! diagnosed on that joint and the remaining rows still solve: a single such
//! joint must not be able to strip damping from every other joint in the world.
//! The diagnostic is `UnsupportedFamily` on that joint; it is the only row that
//! is dropped, and dropping it is what keeps the batch physically meaningful.
//!
//! Every row that *is* a scalar coordinate is validated against the same
//! pre-damping velocities and the whole coupled system is factored before the
//! first body velocity is written. Any rejected row of that kind (stale
//! endpoint, undefined geometry, singular system, non-finite impulse) rejects
//! the entire batch: no body velocity changes and every affected joint carries
//! a diagnostic.
//!
//! # Composition
//!
//! * Sleeping and static endpoints are frozen (infinite mass). This pass never
//!   writes their velocities, never clears a sleeping flag, and never resets a
//!   sleep timer, so damping alone cannot wake an island.
//! * Legacy family `Motor` constraints are position/velocity constraints and do
//!   not conflict with passive damping; an explicit [`BoundedPd`] drive runs
//!   first and damping acts on the velocity it produced.
//! * The coefficient is a physical property: it is never clamped by
//!   `max_effort` and is not a per-substep "uniform decay" shortcut. The decay
//!   still depends on `h`, which is why a step is not bit-identical to two
//!   half-steps.
//!
//! [`BoundedPd`]: crate::joint::BoundedPd

use super::bounded_pd::{coordinate_kinematics, Coordinate, KinematicsFailure, Recyclable};
use super::rigid::{inv_inertia_world, inv_mass_world};
use crate::dynamics::assembly::JointLoadAccumulator;
use crate::joint::{JointArmature, JointDampingFailure, JointHandle, JointStorage};
use crate::state::storage::BodyStorage;
use crate::state::view::BodySolverView;
use glam::{DVec3, Vec3};

/// Disposable work buffers, sized by reuse rather than by allocation.
#[derive(Default)]
pub(super) struct Scratch {
    valid: Vec<(JointHandle, bool)>,
    /// Joints whose family has no scalar coordinate for this policy.
    family_unsupported: Vec<JointHandle>,
    rows: Vec<Row>,
    parent: Vec<usize>,
    members: Vec<usize>,
    slot_owner: Vec<usize>,
    matrix: Vec<f64>,
    rhs: Vec<f64>,
    solution: Vec<f64>,
}

impl Recyclable for Scratch {
    fn recycle(&mut self) {
        self.valid.clear();
        self.family_unsupported.clear();
        self.rows.clear();
        self.parent.clear();
        self.members.clear();
        self.slot_owner.clear();
        self.matrix.clear();
        self.rhs.clear();
        self.solution.clear();
    }
}

/// Exclusive reuse cache shared with the explicit-drive pass.
pub(super) type ScratchCache = super::bounded_pd::ScratchCache<Scratch>;

/// One scalar revolute or prismatic row in the coupled backward-Euler system.
struct Row {
    handle: JointHandle,
    slots: [usize; 2],
    linear: [DVec3; 2],
    angular: [DVec3; 2],
    /// Side-A pure torque; the lever part is reported through `linear[0]`.
    pure_angular_a: DVec3,
    speed: f64,
    damping: f64,
    /// Reflected inertia added to this coordinate's generalized inertia.
    armature: Option<JointArmature>,
    /// Unaugmented `J M^-1 J^T` of this row, captured while factoring so the
    /// body share of the solved impulse can be separated from the rotor's.
    w_ii: f64,
    /// Endpoint is a dynamic, awake body whose velocity this pass may write.
    awake: [bool; 2],
    /// Validation diagnostic for the current batch, if any.
    failure: Option<JointDampingFailure>,
    impulse: f64,
    delta_linear: [Vec3; 2],
    delta_angular: [Vec3; 2],
    load_linear: Vec3,
    load_angular: Vec3,
    active: bool,
}

/// Applies every enabled scalar damping row as one coupled implicit batch.
///
/// Families without a scalar coordinate are diagnosed per joint and skipped;
/// the rest of the batch is still solved and written.
///
/// Returns nothing: passive damping never drives an island awake, so it has no
/// activity mask to propagate.
pub(super) fn apply(
    bodies: &mut BodyStorage,
    joints: &mut JointStorage,
    h: f32,
    loads: &mut JointLoadAccumulator,
    scratch: &mut Scratch,
) {
    let Scratch {
        valid,
        family_unsupported,
        rows,
        parent,
        members,
        slot_owner,
        matrix,
        rhs,
        solution,
    } = scratch;
    valid.clear();
    family_unsupported.clear();
    rows.clear();
    parent.clear();
    members.clear();
    slot_owner.clear();
    matrix.clear();
    rhs.clear();
    solution.clear();

    // A joint whose policy was removed must not keep a stale diagnostic, and a
    // world with no policy must not pay for a solver view or any buffer.
    let mut has_damping = false;
    for (_, joint) in joints.active_entries_mut() {
        if joint.joint_damping.is_some() {
            has_damping = true;
        } else {
            joint.joint_damping_failure = None;
        }
    }
    if !has_damping {
        return;
    }

    // Endpoint identity is validated against storage generations before the
    // slot-indexed solver view exists, so a stale body can never alias a slot.
    valid.extend(
        joints
            .active_entries()
            .filter(|(_, joint)| joint.joint_damping.is_some())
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
    for ((handle, joint), (checked_handle, endpoints_ok)) in joints
        .active_entries_mut()
        .filter(|(_, joint)| joint.joint_damping.is_some())
        .zip(valid.iter().copied())
    {
        debug_assert_eq!(handle, checked_handle);
        let Some(policy) = joint.joint_damping else {
            continue;
        };
        let mut row = Row {
            handle,
            slots: [
                joint.anchor_a.body.index() as usize,
                joint.anchor_b.body.index() as usize,
            ],
            linear: [DVec3::ZERO; 2],
            angular: [DVec3::ZERO; 2],
            pure_angular_a: DVec3::ZERO,
            speed: 0.0,
            damping: policy.coefficient(),
            armature: joint.joint_armature,
            w_ii: 0.0,
            awake: [false; 2],
            failure: None,
            impulse: 0.0,
            delta_linear: [Vec3::ZERO; 2],
            delta_angular: [Vec3::ZERO; 2],
            load_linear: Vec3::ZERO,
            load_angular: Vec3::ZERO,
            active: false,
        };
        if !endpoints_ok {
            row.failure = Some(JointDampingFailure::InvalidEndpoints);
            rows.push(row);
            continue;
        }
        match coordinate_kinematics(&view, joint) {
            Ok(coordinate) => {
                fill(&mut row, coordinate, &view);
                rows.push(row);
            }
            // The family carries no scalar coordinate, so neither the damping
            // row nor its armature can exist. Diagnose this joint instead of
            // letting it reject the rows of unrelated joints.
            Err(KinematicsFailure::UnsupportedFamily) => family_unsupported.push(handle),
            Err(KinematicsFailure::InvalidGeometry) => {
                row.failure = Some(JointDampingFailure::InvalidGeometry);
                rows.push(row);
            }
        }
    }
    for handle in family_unsupported.iter().copied() {
        joints
            .get_mut(handle)
            .expect("live damping joint")
            .joint_damping_failure = Some(JointDampingFailure::UnsupportedFamily);
    }

    // The couplings are quadratic in the coefficient. An absurd authored value
    // must fail closed rather than emit an infinite or NaN velocity.
    let h_valid = h.is_finite() && h > 0.0;
    if !h_valid || rows.iter().any(|row| row.failure.is_some()) {
        for row in rows.iter() {
            let failure = if h_valid {
                row.failure.unwrap_or(JointDampingFailure::BatchRejected)
            } else {
                JointDampingFailure::NonFiniteImpulse
            };
            joints
                .get_mut(row.handle)
                .expect("live damping joint")
                .joint_damping_failure = Some(failure);
        }
        return;
    }

    // A zero coefficient and a fully frozen pair are validated no-ops: they
    // contribute no row to the system and record no load.
    members.extend(
        rows.iter()
            .enumerate()
            .filter(|(_, row)| row.damping > 0.0 && (row.awake[0] || row.awake[1]))
            .map(|(index, _)| index),
    );
    if members.is_empty() {
        for row in rows.iter() {
            joints
                .get_mut(row.handle)
                .expect("live damping joint")
                .joint_damping_failure = None;
        }
        return;
    }

    parent.resize(rows.len(), 0);
    for (index, slot) in parent.iter_mut().enumerate() {
        *slot = index;
    }
    slot_owner.resize(view.slot_count(), usize::MAX);
    for &index in members.iter() {
        for side in 0..2 {
            if !rows[index].awake[side] {
                continue;
            }
            let slot = rows[index].slots[side];
            if slot_owner[slot] == usize::MAX {
                slot_owner[slot] = index;
            } else {
                union(parent, index, slot_owner[slot]);
            }
        }
    }
    for &index in members.iter() {
        debug_assert!(find(parent, index) < rows.len());
    }
    members.sort_by_key(|&index| (find(parent, index), index));

    let mut singular = false;
    let mut non_finite = false;
    let mut start = 0;
    while start < members.len() {
        let root = find(parent, members[start]);
        let mut end = start + 1;
        while end < members.len() && find(parent, members[end]) == root {
            end += 1;
        }
        let component = &members[start..end];
        match solve_component(&view, rows, component, h, matrix, rhs, solution) {
            Ok(()) => {}
            Err(ComponentFailure::Singular) => {
                singular = true;
                break;
            }
            Err(ComponentFailure::NonFinite) => {
                non_finite = true;
                break;
            }
        }
        start = end;
    }

    if singular || non_finite {
        let failure = if singular {
            JointDampingFailure::SingularSystem
        } else {
            JointDampingFailure::NonFiniteImpulse
        };
        // No velocity was written yet, so the rejected batch is fully atomic.
        for row in rows.iter() {
            joints
                .get_mut(row.handle)
                .expect("live damping joint")
                .joint_damping_failure = Some(failure);
        }
        return;
    }

    // Both passes below are ordered by joint slot, never by a hash map, so the
    // same authored world always produces the same floating-point sum order.
    for row in rows.iter() {
        if !row.active {
            continue;
        }
        for side in 0..2 {
            if !row.awake[side] {
                continue;
            }
            let slot = row.slots[side];
            view.linear_velocities[slot] += row.delta_linear[side];
            view.angular_velocities[slot] += row.delta_angular[side];
        }
        loads
            .record_impulse(row.handle, row.load_linear, row.load_angular, h)
            .expect("damping loads share the substep dt");
    }
    for row in rows.iter() {
        joints
            .get_mut(row.handle)
            .expect("live damping joint")
            .joint_damping_failure = None;
    }
}

/// Fills the coordinate, speed and per-endpoint frozen flags of a valid row.
fn fill(row: &mut Row, coordinate: Coordinate, view: &BodySolverView<'_>) {
    row.linear = coordinate.linear;
    row.angular = coordinate.angular;
    row.pure_angular_a = coordinate.pure_angular_a;
    for side in 0..2 {
        let slot = row.slots[side];
        row.awake[side] = view.is_awake_dynamic(slot);
        row.speed += coordinate.linear[side].dot(view.linear_velocities[slot].as_dvec3())
            + coordinate.angular[side].dot(view.angular_velocities[slot].as_dvec3());
    }
    if !row.speed.is_finite()
        || !row.damping.is_finite()
        || row.damping < 0.0
    {
        row.failure = Some(JointDampingFailure::NonFiniteImpulse);
    }
}

enum ComponentFailure {
    Singular,
    NonFinite,
}

/// Factors and solves one connected group of rows.
///
/// `S = I + B W B` with `B = diag(sqrt(h * coefficient))` is symmetric positive
/// definite whenever the inverse masses are finite, so a Cholesky failure means
/// the authored geometry or mass data overflowed rather than a physical
/// singularity. Nothing is written here; impulses and velocity deltas are
/// staged on the rows for the atomic commit.
fn solve_component(
    view: &BodySolverView<'_>,
    rows: &mut [Row],
    component: &[usize],
    h: f32,
    matrix: &mut Vec<f64>,
    rhs: &mut Vec<f64>,
    solution: &mut Vec<f64>,
) -> Result<(), ComponentFailure> {
    let n = component.len();
    let h = f64::from(h);
    matrix.clear();
    matrix.resize(n * n, 0.0);
    rhs.clear();
    rhs.resize(n, 0.0);
    solution.clear();
    solution.resize(n, 0.0);

    for (i, &row_i) in component.iter().enumerate() {
        let b_i = (h * rows[row_i].damping).sqrt();
        let mut w_ii = 0.0;
        for (j, &row_j) in component.iter().enumerate().take(i + 1) {
            let b_j = (h * rows[row_j].damping).sqrt();
            let weight = coupling(view, &rows[row_i], &rows[row_j]);
            // Armature is a mass term on this row's own coordinate only, so it
            // replaces that row's diagonal weight with the parallel sum of the
            // body inertia and the reflected inertia.
            let value = if i == j {
                w_ii = weight;
                let augmented = rows[row_i]
                    .armature
                    .map_or(weight, |armature| armature.effective_inverse_mass(weight));
                1.0 + b_i * b_i * augmented
            } else {
                b_i * b_j * weight
            };
            if !value.is_finite() {
                return Err(ComponentFailure::Singular);
            }
            matrix[i * n + j] = value;
            matrix[j * n + i] = value;
        }
        rows[row_i].w_ii = w_ii;
    }

    // Cholesky in the lower triangle.
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i * n + j];
            for k in 0..j {
                sum -= matrix[i * n + k] * matrix[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(ComponentFailure::Singular);
                }
                matrix[i * n + j] = sum.sqrt();
            } else {
                let pivot = matrix[j * n + j];
                matrix[i * n + j] = sum / pivot;
                if !matrix[i * n + j].is_finite() {
                    return Err(ComponentFailure::Singular);
                }
            }
        }
    }

    for (i, &row) in component.iter().enumerate() {
        rhs[i] = rows[row].speed;
    }
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= matrix[i * n + k] * rhs[k];
        }
        rhs[i] = sum / matrix[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for k in i + 1..n {
            sum -= matrix[k * n + i] * solution[k];
        }
        solution[i] = sum / matrix[i * n + i];
    }

    for (i, &index) in component.iter().enumerate() {
        let row = &mut rows[index];
        let impulse = -h * row.damping * solution[i];
        if !impulse.is_finite() {
            return Err(ComponentFailure::NonFinite);
        }
        row.impulse = impulse;
        row.active = impulse != 0.0;
        // The rotor carries part of the generalized impulse internally; only
        // the remaining body share changes the endpoints' velocities. Without
        // armature this factor is exactly one.
        let body_share = row.armature.map_or(1.0, |armature| {
            if armature.inertia() == 0.0 {
                1.0
            } else {
                (1.0 + armature.inertia() * row.w_ii).recip()
            }
        });
        let body_impulse = impulse * body_share;
        if !body_impulse.is_finite() {
            return Err(ComponentFailure::NonFinite);
        }
        for side in 0..2 {
            if !row.awake[side] {
                continue;
            }
            let slot = row.slots[side];
            let mass = view.mass_props[slot];
            let orientation = view.orientations[slot];
            row.delta_linear[side] = (inv_mass_world(mass.inv_mass, orientation).as_dmat3()
                * (row.linear[side] * body_impulse))
                .as_vec3();
            row.delta_angular[side] = (inv_inertia_world(mass.inv_inertia, orientation).as_dmat3()
                * (row.angular[side] * body_impulse))
                .as_vec3();
        }
        row.load_linear = (row.linear[0] * impulse).as_vec3();
        row.load_angular = (row.pure_angular_a * impulse).as_vec3();
        if !row
            .delta_linear
            .into_iter()
            .chain(row.delta_angular)
            .chain([row.load_linear, row.load_angular])
            .all(Vec3::is_finite)
        {
            return Err(ComponentFailure::NonFinite);
        }
    }
    Ok(())
}

/// Generalized inverse mass `J_i M^-1 J_j` summed over shared awake dynamic
/// endpoints. Sleeping and static endpoints contribute nothing (frozen).
fn coupling(view: &BodySolverView<'_>, a: &Row, b: &Row) -> f64 {
    let mut weight = 0.0;
    for side_a in 0..2 {
        if !a.awake[side_a] {
            continue;
        }
        for side_b in 0..2 {
            if !b.awake[side_b] || a.slots[side_a] != b.slots[side_b] {
                continue;
            }
            let slot = a.slots[side_a];
            let mass = view.mass_props[slot];
            let orientation = view.orientations[slot];
            let inverse_mass = inv_mass_world(mass.inv_mass, orientation).as_dmat3();
            let inverse_inertia = inv_inertia_world(mass.inv_inertia, orientation).as_dmat3();
            weight += a.linear[side_a].dot(inverse_mass * b.linear[side_b])
                + a.angular[side_a].dot(inverse_inertia * b.angular[side_b]);
        }
    }
    weight
}

fn find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let root_a = find(parent, a);
    let root_b = find(parent, b);
    if root_a != root_b {
        // The smaller index wins so the root order matches joint slot order.
        parent[root_a.max(root_b)] = root_a.min(root_b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint::{
        JointAnchor, JointDamping, JointDesc, JointKind, PrismaticJoint, RevoluteJoint,
    };
    use crate::state::body::{BodyDesc, MassProperties};
    use glam::Vec3;

    fn bodies(inertia_z: f32, angular: bool) -> (BodyStorage, crate::state::handle::BodyHandle) {
        let mut bodies = BodyStorage::new();
        let _anchor = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let mut body = BodyDesc::dynamic_at(Vec3::ZERO).with_mass_properties(MassProperties {
            inv_mass: 1.0,
            inv_inertia: Vec3::new(1.0, 1.0, inertia_z),
        });
        if angular {
            body = body.with_angular_velocity(Vec3::Z * 2.0);
        } else {
            body = body.with_linear_velocity(Vec3::X * 4.0);
        }
        let handle = bodies.insert(body);
        (bodies, handle)
    }

    fn insert_hinge(
        joints: &mut JointStorage,
        anchor: crate::state::handle::BodyHandle,
        body: crate::state::handle::BodyHandle,
        coefficient: f64,
    ) -> JointHandle {
        joints.insert(
            JointDesc::new(
                JointAnchor::at_center(anchor),
                JointAnchor::at_center(body),
                JointKind::Revolute(RevoluteJoint::new(Vec3::Z)),
            )
            .with_joint_damping(JointDamping::new(coefficient).unwrap()),
        )
    }

    #[test]
    fn one_revolute_row_solves_the_backward_euler_equation() {
        let mut bodies = BodyStorage::new();
        let anchor = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let body = bodies.insert(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::new(1.0, 1.0, 1.0),
                })
                .with_angular_velocity(Vec3::Z * 2.0),
        );
        let mut joints = JointStorage::new();
        let joint = insert_hinge(&mut joints, anchor, body, 3.0);
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        apply(&mut bodies, &mut joints, 0.05, &mut loads, &mut scratch);
        let expected = 2.0 / (1.0 + 0.05 * 3.0);
        let actual = bodies.angular_velocity(body).unwrap();
        assert!((actual.z - expected as f32).abs() < 1.0e-6, "{actual:?}");
        assert_eq!(actual.x, 0.0);
        assert_eq!(actual.y, 0.0);
        assert!(joints.get(joint).unwrap().joint_damping_failure.is_none());
        assert!(!loads.is_empty());
    }

    #[test]
    fn shared_body_rows_are_coupled() {
        let mut bodies = BodyStorage::new();
        let anchor = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let body = bodies.insert(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::new(1.0, 1.0, 1.0),
                })
                .with_angular_velocity(Vec3::Z * 2.0),
        );
        let mut joints = JointStorage::new();
        insert_hinge(&mut joints, anchor, body, 2.0);
        insert_hinge(&mut joints, anchor, body, 2.0);
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        let expected = 2.0 / (1.0 + 0.1 * 4.0);
        let actual = bodies.angular_velocity(body).unwrap();
        assert!((actual.z - expected as f32).abs() < 1.0e-5, "{actual:?}");
    }

    #[test]
    fn prismatic_uses_translational_mass() {
        let mut bodies = BodyStorage::new();
        let anchor = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let body = bodies.insert(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_mass_properties(MassProperties {
                    inv_mass: 0.25,
                    inv_inertia: Vec3::ONE,
                })
                .with_linear_velocity(Vec3::X * 4.0),
        );
        let mut joints = JointStorage::new();
        joints.insert(
            JointDesc::new(
                JointAnchor::at_center(anchor),
                JointAnchor::at_center(body),
                JointKind::Prismatic(PrismaticJoint::new(Vec3::X)),
            )
            .with_joint_damping(JointDamping::new(2.0).unwrap()),
        );
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        let expected = 4.0 / (1.0 + 0.1 * 2.0 * 0.25);
        let actual = bodies.linear_velocity(body).unwrap();
        assert!((actual.x - expected as f32).abs() < 1.0e-6, "{actual:?}");
    }

    #[test]
    fn sleeping_endpoint_is_frozen_and_never_written() {
        let mut bodies = BodyStorage::new();
        let anchor = bodies.insert(BodyDesc::static_at(Vec3::ZERO));
        let body = bodies.insert(
            BodyDesc::dynamic_at(Vec3::ZERO)
                .with_mass_properties(MassProperties {
                    inv_mass: 1.0,
                    inv_inertia: Vec3::ONE,
                })
                .with_angular_velocity(Vec3::Z * 2.0),
        );
        {
            let mut view = bodies.solver_view_mut();
            view.sleeping[body.index() as usize] = true;
            view.linear_velocities[body.index() as usize] = Vec3::ZERO;
            view.angular_velocities[body.index() as usize] = Vec3::ZERO;
        }
        let mut joints = JointStorage::new();
        let joint = insert_hinge(&mut joints, anchor, body, 100.0);
        let mut loads = JointLoadAccumulator::new();
        let mut scratch = Scratch::default();
        apply(&mut bodies, &mut joints, 0.1, &mut loads, &mut scratch);
        let view = bodies.solver_view_mut();
        assert!(view.sleeping[body.index() as usize]);
        assert_eq!(view.sleep_timers[body.index() as usize], 0.0);
        assert_eq!(view.angular_velocities[body.index() as usize], Vec3::ZERO);
        assert_eq!(view.linear_velocities[body.index() as usize], Vec3::ZERO);
        drop(view);
        assert!(joints.get(joint).unwrap().joint_damping_failure.is_none());
    }
}
