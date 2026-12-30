//! Physical-GPU readback for the SDF sphere-batch impulse-solve kernel.
//!
//! `text/unit/sdf_sphere_solve.rs` proves the ABI packs, the budgets refuse and
//! the shader contains no float scalar. This file proves something the unit
//! tests cannot: that the 320-byte contact records and the 144-byte result
//! records survive a real Metal dispatch, and that what comes back is the
//! arithmetic the CPU solver performs.
//!
//! Three fixtures cover the three regimes of one solve round:
//!
//! * `resting_sphere_on_a_static_plane`: a sphere pressed 2 mm into immovable
//!   ground with no velocity. The impulse channels must stay at exactly zero and
//!   only the Baumgarte position pass may move anything, so a non-zero impulse
//!   here would mean the kernel invented energy from penetration alone.
//! * `two_sphere_penetration`: two movable spheres closing on each other at
//!   2 m/s along the contact normal. The impulse is analytic, `J = |v_rel| /
//!   (inv_mass_a + inv_mass_b) = 2 / 1.5 = 4/3`, because both lever arms are
//!   parallel to the normal and the restitution target is zero.
//! * `ramp_sliding`: a point-mass sphere sliding down a 45 degree slope at 2 m/s
//!   with a 1 m/s approach speed. The normal impulse is analytic (`1.0`), the
//!   static limit `0.6` is below the `2.0` the tangentially unconstrained
//!   candidate would need, so the dynamic branch must run and clamp the tangent
//!   impulse to `mu_dynamic * J = 0.4`. A second, spinning ramp contact carries
//!   an off-normal lever arm and is checked only against the twins, because its
//!   angular feedback has no closed form worth writing down.
//!
//! Every fixture is checked three ways:
//!
//! 1. the readback must equal the integer twin in `text/reference/`
//!    byte for byte (same ABI, same rounding, same order);
//! 2. two dispatches of the same batch must be byte identical;
//! 3. every decoded field must stay inside [`SdfSphereSolveTolerance`] of the
//!    f32 twin, which is the documented CPU-equivalence bound.
//!
//! The workgroup split is covered by `dispatch_ignores_the_workgroup_split`:
//! the same contact is padded with independent copies up to 1, 63, 64, 65, 127
//! and 129 threads, and every copy must come back bit-identical to the
//! single-contact result.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter. `PRISM_REQUIRE_GPU=1` turns the skip into a failure so
//! a CI run cannot silently lose its device coverage.

#![cfg(feature = "gpu")]

#[path = "../reference/sdf_sphere_solve.rs"]
mod reference;

use prism_world_gpu::{
    solve_routed, GpuContext, GpuSdfSphereSolve, SdfSphereSolveBudget, SdfSphereSolveConfig,
    SdfSphereSolveContact, SdfSphereSolveCounters, SdfSphereSolveOutcome, SdfSphereSolveResult,
    SdfSphereSolveResultRecord, SdfSphereSolveTolerance, SDF_SPHERE_SOLVE_RESULT_BYTES,
};

/// The immovable ground body handle shared by the fixtures.
const GROUND: [u32; 2] = [0, 1];

/// A zero 3x3 matrix, used for the immovable bodies' inverse inertia.
const ZERO3: [[f32; 3]; 3] = [[0.0; 3]; 3];

/// Returns a hardware adapter, or `None` when the machine has none.
///
/// A software adapter is refused because llvmpipe-style backends are allowed to
/// differ in ways the tolerance in this file does not model. `PRISM_REQUIRE_GPU`
/// turns the absence into a failed assertion instead of a silent skip.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => {
            eprintln!(
                "[prism_world_gpu::sdf_sphere_solve] {:?}",
                context.evidence()
            );
            Some(context)
        }
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but the only adapter is software: {:?}",
                context.evidence()
            );
            eprintln!(
                "[prism_world_gpu::sdf_sphere_solve] software adapter, skipped: {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but no adapter was found"
            );
            eprintln!("[prism_world_gpu::sdf_sphere_solve] no adapter, skipped");
            None
        }
        Err(error) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "PRISM_REQUIRE_GPU is set but headless acquisition failed: {error}"
            );
            eprintln!("[prism_world_gpu::sdf_sphere_solve] acquisition failed, skipped: {error}");
            None
        }
    }
}

/// A diagonal inverse inertia of `value` on every axis.
fn diagonal(value: f32) -> [[f32; 3]; 3] {
    let mut matrix = ZERO3;
    matrix[0][0] = value;
    matrix[1][1] = value;
    matrix[2][2] = value;
    matrix
}

/// A sphere pressed 2 mm into immovable ground, at rest.
///
/// The effective masses are the host-precomputed ones a real caller would derive
/// from the arms; here they are the closed form for a single dynamic body
/// against an immovable one, which keeps the fixture readable.
fn resting_fixture() -> Vec<SdfSphereSolveContact> {
    vec![SdfSphereSolveContact {
        handles: [GROUND[0], GROUND[1], 1, 1],
        normal: [0.0, 1.0, 0.0],
        basis: [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        radius_a: [0.0; 3],
        radius_b: [0.0, -0.25, 0.0],
        linear_a: [0.0; 3],
        angular_a: [0.0; 3],
        linear_b: [0.0; 3],
        angular_b: [0.0; 3],
        inertia_a: ZERO3,
        inertia_b: diagonal(2.0),
        inverse_mass_a: 0.0,
        inverse_mass_b: 1.0,
        mass_normal: 1.0,
        mass_tangent: [1.0, 1.0],
        restitution_target: 0.0,
        penetration: 0.002,
        static_friction: 0.6,
        dynamic_friction: 0.4,
        warm_normal: 0.0,
        warm_tangent: [0.0, 0.0],
    }]
}

/// Two movable spheres closing head-on along `+X` at 2 m/s.
///
/// Both arms are parallel to the normal, so the angular terms vanish and the
/// impulse is `|v_rel| / (inv_mass_a + inv_mass_b) = 4/3`.
fn penetration_fixture() -> Vec<SdfSphereSolveContact> {
    vec![SdfSphereSolveContact {
        handles: [1, 1, 2, 1],
        normal: [1.0, 0.0, 0.0],
        basis: [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        radius_a: [0.25, 0.0, 0.0],
        radius_b: [-0.25, 0.0, 0.0],
        linear_a: [1.0, 0.0, 0.0],
        angular_a: [0.0; 3],
        linear_b: [-1.0, 0.0, 0.0],
        angular_b: [0.0; 3],
        inertia_a: diagonal(2.0),
        inertia_b: diagonal(1.0),
        inverse_mass_a: 0.5,
        inverse_mass_b: 1.0,
        mass_normal: 2.0 / 3.0,
        mass_tangent: [0.5, 0.5],
        restitution_target: 0.0,
        penetration: 0.01,
        static_friction: 0.6,
        dynamic_friction: 0.4,
        warm_normal: 0.0,
        warm_tangent: [0.0, 0.0],
    }]
}

/// The 45 degree slope frame used by the ramp fixtures.
///
/// `normal`, `basis` are orthonormal by construction: `s = sqrt(0.5)` gives
/// `normal . normal = 2 * s^2 = 1` and `basis0 . basis1 = 0`.
fn ramp_frame() -> ([f32; 3], [[f32; 3]; 2]) {
    let s = core::f32::consts::FRAC_1_SQRT_2;
    ([0.0, s, s], [[1.0, 0.0, 0.0], [0.0, s, -s]])
}

/// A point-mass sphere sliding down the slope: analytic normal and friction
/// impulses, no angular feedback.
fn ramp_point_mass() -> SdfSphereSolveContact {
    let (normal, basis) = ramp_frame();
    let mut linear = [0.0; 3];
    for axis in 0..3 {
        linear[axis] = basis[1][axis] * -2.0 - normal[axis];
    }
    let mut radius_b = [0.0; 3];
    for axis in 0..3 {
        radius_b[axis] = -normal[axis] * 0.25;
    }
    SdfSphereSolveContact {
        handles: [GROUND[0], GROUND[1], 3, 1],
        normal,
        basis,
        radius_a: [0.0; 3],
        radius_b,
        linear_a: [0.0; 3],
        angular_a: [0.0; 3],
        linear_b: linear,
        angular_b: [0.0; 3],
        inertia_a: ZERO3,
        inertia_b: ZERO3,
        inverse_mass_a: 0.0,
        inverse_mass_b: 1.0,
        mass_normal: 1.0,
        mass_tangent: [1.0, 1.0],
        restitution_target: 0.0,
        penetration: 0.02,
        static_friction: 0.6,
        dynamic_friction: 0.4,
        warm_normal: 0.0,
        warm_tangent: [0.0, 0.0],
    }
}

/// A spinning sphere on the same slope: an off-normal lever arm feeds the
/// friction impulse back into the angular channel, so only the twins can say
/// what the answer is.
fn ramp_spinning() -> SdfSphereSolveContact {
    let (_, basis) = ramp_frame();
    let mut contact = ramp_point_mass();
    contact.handles = [GROUND[0], GROUND[1], 4, 1];
    contact.radius_b = [0.0, -0.125, 0.0];
    contact.inertia_b = diagonal(2.0);
    contact.linear_b = [basis[1][0] * -1.5, basis[1][1] * -1.5, basis[1][2] * -1.5];
    contact.penetration = 0.005;
    contact
}

/// One instance of the padding contact: a sphere closing on immovable ground
/// with body handles unique to `index`.
///
/// Only the `(index, generation)` pair of the movable body changes between
/// copies, which is exactly the shape a real batch has, and the immovable ground
/// is legitimately shared by every contact.
fn split_contact(index: u32) -> SdfSphereSolveContact {
    let mut contact = penetration_fixture()[0];
    contact.handles = [GROUND[0], GROUND[1], index, 1];
    contact.inverse_mass_a = 0.0;
    contact.inertia_a = ZERO3;
    contact.linear_a = [0.0; 3];
    contact.mass_normal = 1.0;
    contact.mass_tangent = [1.0, 1.0];
    contact
}

/// The 16 little-endian bytes of result row 0 for [`split_contact`]: the body
/// handles the kernel is expected to echo back untouched.
fn split_handle_bytes(index: u32) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    let words = [GROUND[0], GROUND[1], index, 1];
    for (slot, word) in bytes.chunks_exact_mut(4).zip(words) {
        slot.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Concatenates packed result records into the little-endian byte stream the
/// device writes.
fn bytes_of(records: &[SdfSphereSolveResultRecord]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(records.len() * SDF_SPHERE_SOLVE_RESULT_BYTES as usize);
    for record in records {
        for row in &record.rows {
            for word in row.words() {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
    bytes
}

/// Splits a readback into decoded results.
fn decode(bytes: &[u8]) -> Option<Vec<SdfSphereSolveResult>> {
    let stride = SDF_SPHERE_SOLVE_RESULT_BYTES as usize;
    if stride == 0 || !bytes.len().is_multiple_of(stride) {
        return None;
    }
    let mut results = Vec::with_capacity(bytes.len() / stride);
    for chunk in bytes.chunks_exact(stride) {
        let record = SdfSphereSolveResultRecord::from_le_bytes(chunk)?;
        results.push(SdfSphereSolveResult::from_record(&record));
    }
    Some(results)
}

/// Builds a stage for `contacts`, dispatches twice and returns the first
/// readback after asserting the second is byte identical.
fn dispatch_twice(
    context: &GpuContext,
    contacts: &[SdfSphereSolveContact],
    config: &SdfSphereSolveConfig,
    fixture: &str,
) -> Option<Vec<u8>> {
    let capacity = u32::try_from(contacts.len()).ok()?;
    let budget = SdfSphereSolveBudget::for_contacts(capacity);
    let stage = match GpuSdfSphereSolve::new(context, capacity, &budget) {
        Ok(stage) => stage,
        Err(error) => {
            fail(&format!("{fixture}: stage creation failed: {error}"));
            return None;
        }
    };
    let first = match stage.dispatch_raw(context, contacts, config) {
        Ok(bytes) => bytes,
        Err(error) => {
            fail(&format!("{fixture}: first dispatch failed: {error}"));
            return None;
        }
    };
    let second = match stage.dispatch_raw(context, contacts, config) {
        Ok(bytes) => bytes,
        Err(error) => {
            fail(&format!("{fixture}: second dispatch failed: {error}"));
            return None;
        }
    };
    assert_eq!(
        first, second,
        "{fixture}: two dispatches of the same batch must be byte identical"
    );
    Some(first)
}

/// Asserts one field stays inside its documented bound and returns the diff.
fn compare_field(
    fixture: &str,
    field: &'static str,
    gpu: f32,
    cpu: f32,
    tolerance: &SdfSphereSolveTolerance,
) -> f32 {
    let diff = (gpu - cpu).abs();
    let bound = match tolerance.field(field) {
        Some(bound) => bound,
        None => {
            fail(&format!(
                "{fixture}: no tolerance is defined for field {field}"
            ));
            return diff;
        }
    };
    assert!(
        diff <= bound,
        "{fixture}: {field} differs by {diff} which exceeds the bound {bound} (gpu {gpu}, cpu {cpu})"
    );
    diff
}

/// Compares every decoded field of `gpu` against the f32 twin `cpu`, prints the
/// worst difference per fixture and returns it.
fn compare_with_tolerance(
    fixture: &str,
    gpu: &[SdfSphereSolveResult],
    cpu: &[SdfSphereSolveResult],
    tolerance: &SdfSphereSolveTolerance,
) -> f32 {
    assert_eq!(gpu.len(), cpu.len(), "{fixture}: result count differs");
    let mut worst = 0.0f32;
    let mut worst_field = "none";
    for (index, (gpu_result, cpu_result)) in gpu.iter().zip(cpu.iter()).enumerate() {
        assert_eq!(
            gpu_result.handles, cpu_result.handles,
            "{fixture}: contact {index} handle words were altered by the device"
        );
        let mut record = |field: &'static str, lhs: f32, rhs: f32| {
            let diff = compare_field(fixture, field, lhs, rhs, tolerance);
            if diff > worst {
                worst = diff;
                worst_field = field;
            }
        };
        record(
            "normal_impulse",
            gpu_result.normal_impulse,
            cpu_result.normal_impulse,
        );
        record(
            "tangent_impulse",
            gpu_result.tangent_impulse[0],
            cpu_result.tangent_impulse[0],
        );
        record(
            "tangent_impulse",
            gpu_result.tangent_impulse[1],
            cpu_result.tangent_impulse[1],
        );
        record(
            "max_impulse_delta",
            gpu_result.max_impulse_delta,
            cpu_result.max_impulse_delta,
        );
        for round in 0..usize::try_from(gpu_result.rounds).unwrap_or(0) {
            record(
                "correction",
                gpu_result.corrections[round],
                cpu_result.corrections[round],
            );
        }
        for axis in 0..3 {
            record(
                "linear",
                gpu_result.linear_a[axis],
                cpu_result.linear_a[axis],
            );
            record(
                "linear",
                gpu_result.linear_b[axis],
                cpu_result.linear_b[axis],
            );
            record(
                "angular",
                gpu_result.angular_a[axis],
                cpu_result.angular_a[axis],
            );
            record(
                "angular",
                gpu_result.angular_b[axis],
                cpu_result.angular_b[axis],
            );
        }
    }
    let bound = tolerance.field(worst_field).unwrap_or(0.0);
    eprintln!(
        "[prism_world_gpu::sdf_sphere_solve] {fixture}: worst field {worst_field} diff {worst:.3e} (bound {bound:.3e}, {} contacts)",
        gpu.len()
    );
    worst
}

/// Runs the full three-way check for one fixture: device bytes equal the
/// integer twin, and every field is inside tolerance of the f32 twin.
fn check_fixture(
    context: &GpuContext,
    fixture: &str,
    contacts: &[SdfSphereSolveContact],
    config: &SdfSphereSolveConfig,
) -> Option<Vec<SdfSphereSolveResult>> {
    let device = dispatch_twice(context, contacts, config, fixture)?;
    let twin_records = match reference::solve_fixed(contacts, config) {
        Ok(records) => records,
        Err(error) => {
            fail(&format!("{fixture}: integer twin failed: {error}"));
            return None;
        }
    };
    assert_eq!(
        device,
        bytes_of(&twin_records),
        "{fixture}: the device readback must equal the integer twin byte for byte"
    );
    let decoded = match decode(&device) {
        Some(decoded) => decoded,
        None => {
            fail(&format!(
                "{fixture}: readback was not a whole number of records"
            ));
            return None;
        }
    };
    let float_twin = reference::solve_f32(contacts, config);
    let tolerance = SdfSphereSolveTolerance::derive(config);
    compare_with_tolerance(fixture, &decoded, &float_twin, &tolerance);
    Some(decoded)
}

/// Fails the current test with `message`.
///
/// Workspace rules forbid `panic!` in deliverables, so an unreachable arm has
/// to fail through an assertion. The condition is a run-time `str` check rather
/// than a literal `false`, which keeps `clippy::assertions_on_constants` quiet
/// while a non-empty message still always fails.
fn fail(message: &str) {
    assert!(message.is_empty(), "{message}");
}

/// One fixed-point unit, the resolution every reported difference is subject to.
const UNIT: f32 = 1.0 / 65536.0;

#[test]
fn resting_sphere_on_a_static_plane_moves_nothing() {
    // Invariant: a sphere at rest 2 mm into immovable ground has no velocity to
    // resolve, so both impulse channels must be exactly zero while the
    // Baumgarte pass removes the penetration above the 1 mm slop, strictly
    // decreasing over the three position rounds.
    let Some(context) = context() else {
        return;
    };
    let contacts = resting_fixture();
    let config = SdfSphereSolveConfig::default();
    let Some(results) = check_fixture(&context, "resting", &contacts, &config) else {
        return;
    };
    let result = &results[0];
    assert!(
        result.normal_impulse.abs() <= UNIT,
        "resting: a sphere with no approach velocity must not receive a normal impulse, got {}",
        result.normal_impulse
    );
    assert!(
        result.tangent_impulse[0].abs() <= UNIT && result.tangent_impulse[1].abs() <= UNIT,
        "resting: a sphere with no tangential velocity must not receive a friction impulse, got {:?}",
        result.tangent_impulse
    );
    assert!(
        result.corrections[0] > result.corrections[1]
            && result.corrections[1] > result.corrections[2],
        "resting: each position round corrects less than the previous one, got {:?}",
        result.corrections
    );
    // 0.2 * (0.002 - 0.001) = 0.0002, then 0.2 * 0.0008, then 0.2 * 0.00064.
    assert!(
        (result.corrections[0] - 0.0002).abs() <= 2.0 * UNIT,
        "resting: first correction should be baumgarte * (penetration - slop) = 0.0002, got {}",
        result.corrections[0]
    );
    assert_eq!(
        (result.sweeps, result.rounds),
        (12, 3),
        "resting: the full 4 x 3 iteration budget must run because the kernel never early-exits"
    );
    for axis in 0..3 {
        assert!(
            result.linear_b[axis].abs() <= UNIT,
            "resting: the position pass must not inject linear velocity, got {:?}",
            result.linear_b
        );
    }
}

#[test]
fn two_sphere_penetration_hits_the_analytic_impulse() {
    // Invariant: the normal impulse of two bodies closing at 2 m/s with
    // inverse masses 0.5 and 1.0 and lever arms parallel to the normal is
    // |v_rel| / (inv_a + inv_b) = 4/3, and one sweep is enough to reach it.
    let Some(context) = context() else {
        return;
    };
    let contacts = penetration_fixture();
    let config = SdfSphereSolveConfig::default();
    let Some(results) = check_fixture(&context, "penetration", &contacts, &config) else {
        return;
    };
    let result = &results[0];
    let analytic = 4.0 / 3.0;
    assert!(
        (result.normal_impulse - analytic).abs() <= 4.0 * UNIT,
        "penetration: expected the analytic impulse {analytic}, got {}",
        result.normal_impulse
    );
    assert!(
        result.tangent_impulse[0].abs() <= UNIT && result.tangent_impulse[1].abs() <= UNIT,
        "penetration: a purely normal approach must not produce friction, got {:?}",
        result.tangent_impulse
    );
    // Finite differences over the impulse: body A gains -J * 0.5, body B +J * 1.0.
    let expected_a = 1.0 - analytic * 0.5;
    let expected_b = -1.0 + analytic;
    assert!(
        (result.linear_a[0] - expected_a).abs() <= 8.0 * UNIT,
        "penetration: body A should end at {expected_a}, got {:?}",
        result.linear_a
    );
    assert!(
        (result.linear_b[0] - expected_b).abs() <= 8.0 * UNIT,
        "penetration: body B should end at {expected_b}, got {:?}",
        result.linear_b
    );
    assert!(
        result.linear_a[0] <= result.linear_b[0] + 2.0 * UNIT,
        "penetration: the solver must not leave the pair closing, got a {:?} b {:?}",
        result.linear_a,
        result.linear_b
    );
}

#[test]
fn ramp_sliding_saturates_the_friction_cone() {
    // Invariant: on a 45 degree slope the point mass receives the analytic
    // normal impulse 1.0 (mass_normal 1.0, 1 m/s approach). The tangential
    // candidate needs 2.0, which is above the static limit 0.6 = mu_s * J, so
    // the dynamic branch runs and clamps the impulse to mu_d * J = 0.4. The
    // spinning contact has no closed form and is covered by the twins plus the
    // cone invariant.
    let Some(context) = context() else {
        return;
    };
    let contacts = vec![ramp_point_mass(), ramp_spinning()];
    let config = SdfSphereSolveConfig::default();
    let Some(results) = check_fixture(&context, "ramp", &contacts, &config) else {
        return;
    };
    let point_mass = &results[0];
    assert!(
        (point_mass.normal_impulse - 1.0).abs() <= 4.0 * UNIT,
        "ramp: a 1 m/s approach with unit normal mass gives a normal impulse of 1.0, got {}",
        point_mass.normal_impulse
    );
    assert!(
        (point_mass.tangent_impulse[1] - 0.4).abs() <= 4.0 * UNIT,
        "ramp: dynamic friction must clamp the tangent impulse to mu_d * J = 0.4, got {:?}",
        point_mass.tangent_impulse
    );
    assert!(
        point_mass.tangent_impulse[0].abs() <= 4.0 * UNIT,
        "ramp: the slope-aligned tangent direction carries no impulse, got {:?}",
        point_mass.tangent_impulse
    );
    for (index, result) in results.iter().enumerate() {
        let magnitude = (result.tangent_impulse[0] * result.tangent_impulse[0]
            + result.tangent_impulse[1] * result.tangent_impulse[1])
            .sqrt();
        let static_limit = contacts[index].static_friction * result.normal_impulse;
        assert!(
            magnitude <= static_limit + 8.0 * UNIT,
            "ramp: contact {index} left the friction cone: |t| = {magnitude} > mu_s * J = {static_limit}"
        );
        assert!(
            result.normal_impulse >= 0.0,
            "ramp: the normal impulse must stay non-negative after the clamp, got {}",
            result.normal_impulse
        );
    }
}

#[test]
fn dispatch_ignores_the_workgroup_split() {
    // Invariant: contacts in the SDF sphere path are pairwise independent, so
    // padding a batch with copies that only differ in their body handles may not
    // change any single record. The counts cross the 64-wide workgroup boundary
    // (1, 63, 64, 65, 127, 129), so a kernel that mixed lanes, shared workgroup
    // memory or indexed its output by `workgroup_id` instead of the global
    // invocation id would break here.
    let Some(context) = context() else {
        return;
    };
    let config = SdfSphereSolveConfig::default();
    // The body handle words are echoed back by the kernel, so the single-contact
    // reference carries the same handles as the first contact of every batch.
    let reference = dispatch_twice(&context, &[split_contact(100)], &config, "split/1");
    let Some(reference) = reference else {
        return;
    };
    for count in [1u32, 63, 64, 65, 127, 129] {
        let batch: Vec<SdfSphereSolveContact> =
            (0..count).map(|index| split_contact(100 + index)).collect();
        let Some(bytes) = dispatch_twice(&context, &batch, &config, "split") else {
            return;
        };
        assert_eq!(
            bytes.len(),
            reference.len() * count as usize,
            "split: {count} contacts must write {count} records"
        );
        let handle_bytes = 16;
        for (index, chunk) in bytes.chunks_exact(reference.len()).enumerate() {
            let expected = split_handle_bytes(100 + u32::try_from(index).unwrap_or(0));
            assert_eq!(
                &chunk[..handle_bytes],
                expected.as_slice(),
                "split: contact {index} of {count} did not carry its own body handles, so lanes are mixing records"
            );
            assert_eq!(
                &chunk[handle_bytes..],
                &reference[handle_bytes..],
                "split: contact {index} of {count} solved differently from the single-contact run, so the workgroup split changed the result"
            );
        }
    }
}

#[test]
fn routing_reports_a_gpu_solve_on_hardware() {
    // Invariant: with a hardware adapter present the router must take the GPU
    // route, count exactly one GPU solve and leave the fallback counter at zero,
    // and its decoded results must match the direct stage readback.
    let Some(context) = context() else {
        return;
    };
    let contacts = penetration_fixture();
    let config = SdfSphereSolveConfig::default();
    let budget = SdfSphereSolveBudget::for_contacts(1);
    let mut counters = SdfSphereSolveCounters::default();
    let outcome = match solve_routed(
        Some(&context),
        1,
        &contacts,
        &config,
        &budget,
        &mut counters,
    ) {
        Ok(outcome) => outcome,
        Err(error) => {
            fail(&format!("routing failed on hardware: {error}"));
            return;
        }
    };
    let routed = match outcome {
        SdfSphereSolveOutcome::Gpu { results } => results,
        SdfSphereSolveOutcome::CpuFallback { reason } => {
            fail(&format!(
                "a hardware adapter must not fall back to the CPU path, got {reason}"
            ));
            return;
        }
    };
    assert_eq!(
        (counters.gpu_solves, counters.cpu_fallbacks),
        (1, 0),
        "routing must count one GPU solve and no fallback"
    );
    let direct = dispatch_twice(&context, &contacts, &config, "routing");
    let Some(direct) = direct else {
        return;
    };
    let Some(decoded) = decode(&direct) else {
        fail("routing: direct readback was not a whole number of records");
        return;
    };
    assert_eq!(
        routed.len(),
        decoded.len(),
        "routing: the router and the direct stage must agree on the contact count"
    );
    for (index, (routed_result, direct_result)) in routed.iter().zip(decoded.iter()).enumerate() {
        assert_eq!(
            routed_result.normal_impulse, direct_result.normal_impulse,
            "routing: contact {index} normal impulse differs from the direct dispatch"
        );
        assert_eq!(
            routed_result.tangent_impulse, direct_result.tangent_impulse,
            "routing: contact {index} tangent impulse differs from the direct dispatch"
        );
    }
}
