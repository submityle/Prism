//! Invariants under test for the SDF sphere-batch GPU solve.
//!
//! * The kernel is accepted by the WGSL front end and validator, exposes one
//!   compute entry point at the width this crate dispatches, uses exactly the
//!   three documented bindings, and contains no floating-point scalar at all.
//! * The packed record sizes are the row tables the kernel indexes, so a Rust
//!   struct change that moves a row cannot pass unnoticed.
//! * Packing quantizes to the nearest `Q16.16` unit and fails closed on a
//!   non-finite field, an out-of-range field, a negative quantity, and a
//!   normal/basis frame that is not orthonormal.
//! * Decoding a result record is a pure byte shuffle, and a short byte slice is
//!   rejected rather than partially decoded.
//! * Each of the four budgets rejects its own limit, and the byte totals are the
//!   exact per-record strides.
//! * A missing adapter is reported as a counted CPU fallback, while every
//!   caller mistake stays a hard error that cannot be mistaken for a fallback.
//! * The tolerance derivation grows with the sweep count.

use super::*;
use crate::gpu::WORKGROUP_SIZE;

fn contact() -> SdfSphereSolveContact {
    SdfSphereSolveContact {
        handles: [3, 1, 0, 0],
        normal: [0.0, 1.0, 0.0],
        basis: [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        radius_a: [0.0, -0.25, 0.0],
        radius_b: [0.0, 0.25, 0.0],
        linear_a: [0.0, -1.0, 0.0],
        angular_a: [0.0, 0.0, 0.0],
        linear_b: [0.0, 0.0, 0.0],
        angular_b: [0.0, 0.0, 0.0],
        inertia_a: [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]],
        inertia_b: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        inverse_mass_a: 0.5,
        inverse_mass_b: 0.0,
        mass_normal: 2.0,
        mass_tangent: [2.0, 2.0],
        restitution_target: 0.0,
        penetration: 0.01,
        static_friction: 0.6,
        dynamic_friction: 0.4,
        warm_normal: 0.0,
        warm_tangent: [0.0, 0.0],
    }
}

fn config() -> SdfSphereSolveConfig {
    SdfSphereSolveConfig::default()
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

fn close(left: f32, right: f32, epsilon: f32) -> bool {
    (left - right).abs() <= epsilon
}

/// The shader must parse, validate, and contain no float: a float scalar
/// anywhere in the module would reopen the platform-dependent rounding the
/// fixed-point ABI exists to close.
#[test]
fn kernel_validates_and_contains_no_float_scalar() {
    use wgpu::naga::{AddressSpace, ScalarKind, StorageAccess, TypeInner};
    let source = SDF_SPHERE_SOLVE_WGSL;
    let module = match wgpu::naga::front::wgsl::parse_str(source) {
        Ok(module) => module,
        Err(error) => {
            assert!(
                false,
                "sdf sphere solve kernel does not parse: {}",
                error.emit_to_string(source)
            );
            return;
        }
    };
    if let Err(error) = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    {
        fail(&format!(
            "sdf sphere solve kernel does not validate: {error}"
        ));
        return;
    }
    let [entry] = module.entry_points.as_slice() else {
        fail("the kernel must expose exactly one entry point");
        return;
    };
    assert_eq!(entry.name, SDF_SPHERE_SOLVE_ENTRY);
    assert_eq!(entry.workgroup_size, [SDF_SPHERE_SOLVE_WORKGROUP, 1, 1]);
    assert_eq!(SDF_SPHERE_SOLVE_WORKGROUP, WORKGROUP_SIZE);

    let mut bindings = std::collections::BTreeMap::new();
    for (_, variable) in module.global_variables.iter() {
        if let Some(binding) = variable.binding {
            assert_eq!(binding.group, 0);
            assert!(bindings.insert(binding.binding, variable).is_none());
        }
    }
    assert_eq!(bindings.len(), 3);
    assert_eq!(bindings[&0].space, AddressSpace::Uniform);
    assert_eq!(
        bindings[&1].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD
        }
    );
    assert_eq!(
        bindings[&2].space,
        AddressSpace::Storage {
            access: StorageAccess::LOAD | StorageAccess::STORE,
        }
    );

    let mut floats = 0_usize;
    let mut atomics = 0_usize;
    for (_, ty) in module.types.iter() {
        match ty.inner {
            TypeInner::Scalar(scalar) | TypeInner::Vector { scalar, .. } => {
                if scalar.kind == ScalarKind::Float {
                    floats += 1;
                }
                assert!(scalar.width <= 4);
            }
            TypeInner::Atomic(_) => atomics += 1,
            _ => {}
        }
    }
    assert_eq!(floats, 0, "the kernel must not contain a float scalar");
    assert_eq!(atomics, 0, "the kernel must not need an atomic");
}

/// The packed strides are the row tables the kernel indexes: one record is
/// twenty rows of sixteen bytes in, nine rows out, two uniform rows.
#[test]
fn packed_record_sizes_match_the_kernel_row_tables() {
    assert_eq!(
        core::mem::size_of::<SdfSphereSolveContactRecord>(),
        SDF_SPHERE_SOLVE_CONTACT_BYTES as usize
    );
    assert_eq!(
        core::mem::size_of::<SdfSphereSolveResultRecord>(),
        SDF_SPHERE_SOLVE_RESULT_BYTES as usize
    );
    assert_eq!(
        SDF_SPHERE_SOLVE_CONTACT_BYTES,
        16 * SDF_SPHERE_SOLVE_CONTACT_ROWS as u64
    );
    assert_eq!(
        SDF_SPHERE_SOLVE_RESULT_BYTES,
        16 * SDF_SPHERE_SOLVE_RESULT_ROWS as u64
    );
    assert_eq!(SDF_SPHERE_SOLVE_UNIFORM_BYTES, 2 * 16);
    assert_eq!(SDF_SPHERE_SOLVE_ABI_VERSION, 1);
}

/// Packing rounds to the nearest `Q16.16` unit, keeps the sign, and floats no
/// field across a row boundary.
#[test]
fn packing_quantizes_to_the_nearest_fixed_point_unit() {
    let mut source = contact();
    source.linear_a = [1.5, -2.25, 0.000_007_629_394_531_25];
    let record = match source.encode(0) {
        Ok(record) => record,
        Err(error) => {
            fail(&format!("a well formed contact must pack: {error}"));
            return;
        }
    };
    assert_eq!(record.word(6, 0), Some(98_304));
    assert_eq!(record.word(6, 1), Some(-147_456));
    // Half a unit rounds away from zero, so the smallest representable step up
    // from zero lands on one unit and not on zero.
    assert_eq!(record.word(6, 2), Some(1));
    // Handles are integers and are not quantized at all.
    assert_eq!(record.word(0, 0), Some(3));
    assert_eq!(record.word(0, 3), Some(0));
    // The frame and the masses land in their documented rows.
    assert_eq!(record.word(1, 1), Some(65_536));
    assert_eq!(record.word(2, 0), Some(65_536));
    assert_eq!(record.word(3, 2), Some(65_536));
    assert_eq!(record.word(10, 3), Some(32_768));
    assert_eq!(record.word(13, 3), Some(0));
    assert_eq!(record.word(16, 0), Some(131_072));
    assert_eq!(record.word(17, 0), Some(655));
    assert_eq!(record.word(19, 0), Some(0));
}

/// A non-finite or out-of-range field must be refused, never saturated into a
/// plausible number.
#[test]
fn packing_fails_closed_on_non_finite_and_out_of_range_fields() {
    let mut source = contact();
    source.radius_a[0] = f32::NAN;
    assert_eq!(
        source.encode(7),
        Err(SdfSphereSolveError::NonFiniteField {
            contact: 7,
            field: "radius_a.x",
        })
    );
    source = contact();
    source.linear_b[2] = f32::INFINITY;
    assert_eq!(
        source.encode(0),
        Err(SdfSphereSolveError::NonFiniteField {
            contact: 0,
            field: "linear_b.z",
        })
    );
    source = contact();
    source.warm_normal = SDF_SPHERE_SOLVE_MAX_MAGNITUDE * 2.0;
    assert_eq!(
        source.encode(1),
        Err(SdfSphereSolveError::FieldOutOfRange {
            contact: 1,
            field: "warm_normal",
        })
    );
}

/// A normal/basis frame that is not orthonormal would make the friction cone
/// point somewhere other than the contact plane, so it is a hard error.
#[test]
fn packing_fails_closed_on_a_degenerate_frame() {
    let mut source = contact();
    source.normal = [0.0, 2.0, 0.0];
    assert_eq!(
        source.encode(0),
        Err(SdfSphereSolveError::DegenerateBasis { contact: 0 })
    );
    source = contact();
    source.basis[0] = [0.0, 1.0, 0.0];
    assert_eq!(
        source.encode(2),
        Err(SdfSphereSolveError::DegenerateBasis { contact: 2 })
    );
    source = contact();
    source.basis[1] = [1.0, 0.0, 0.0];
    assert_eq!(
        source.encode(3),
        Err(SdfSphereSolveError::DegenerateBasis { contact: 3 })
    );
}

/// Negative mass, penetration or friction has no physical meaning in this ABI
/// and must not be solved as if it did.
#[test]
fn packing_fails_closed_on_negative_quantities() {
    let mut source = contact();
    source.penetration = -0.001;
    assert_eq!(
        source.encode(5),
        Err(SdfSphereSolveError::NegativeQuantity {
            contact: 5,
            field: "penetration",
        })
    );
    source = contact();
    source.inverse_mass_a = -1.0;
    assert_eq!(
        source.encode(0),
        Err(SdfSphereSolveError::NegativeQuantity {
            contact: 0,
            field: "inverse_mass_a",
        })
    );
    source = contact();
    source.dynamic_friction = -0.1;
    assert_eq!(
        source.encode(0),
        Err(SdfSphereSolveError::NegativeQuantity {
            contact: 0,
            field: "dynamic_friction",
        })
    );
}

/// Decoding is a byte shuffle, and a slice that is not exactly one record is
/// refused instead of half decoded.
#[test]
fn result_decoding_is_a_pure_byte_shuffle() {
    let mut bytes = [0_u8; SDF_SPHERE_SOLVE_RESULT_BYTES as usize];
    let mut put = |row: usize, column: usize, value: i32| {
        let offset = row * 16 + column * 4;
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    };
    put(0, 0, 9);
    put(1, 0, 65_536);
    put(1, 1, -32_768);
    put(2, 3, 1_024);
    put(3, 0, 2_048);
    put(8, 0, 12);
    put(8, 1, 3);
    put(8, 2, 1);
    let record = match SdfSphereSolveResultRecord::from_le_bytes(&bytes) {
        Some(record) => record,
        None => {
            fail("a full record must decode");
            return;
        }
    };
    let result = SdfSphereSolveResult::from_record(&record);
    assert_eq!(result.handles[0], 9);
    assert!(close(result.normal_impulse, 1.0, 1.0e-9));
    assert!(close(result.tangent_impulse[0], -0.5, 1.0e-9));
    assert!(close(result.corrections[3], 1.0 / 64.0, 1.0e-9));
    assert!(close(result.corrections[4], 1.0 / 32.0, 1.0e-9));
    assert_eq!(result.sweeps, 12);
    assert_eq!(result.rounds, 3);
    assert!(result.warm_started);
    assert_eq!(SdfSphereSolveResultRecord::from_le_bytes(&bytes[1..]), None);
}

/// Each of the four budgets rejects its own limit, in the documented order, so
/// a caller can rely on which limit reports first.
#[test]
fn every_budget_limit_fails_closed() {
    let budget = SdfSphereSolveBudget {
        max_spheres: 4,
        max_contacts: 8,
        max_buffer_bytes: 10_000,
        max_dispatch_threads: 64,
    };
    assert_eq!(
        budget.admit(5, 1),
        Err(SdfSphereSolveError::SphereCountExceedsBudget {
            required: 5,
            limit: 4,
        })
    );
    assert_eq!(
        budget.admit(1, 9),
        Err(SdfSphereSolveError::ContactCountExceedsBudget {
            required: 9,
            limit: 8,
        })
    );
    // 65 contacts round up to 128 threads, over the 64 the budget allows.
    let thread_limited = SdfSphereSolveBudget {
        max_spheres: 128,
        max_contacts: 128,
        max_buffer_bytes: 1_000_000,
        max_dispatch_threads: 64,
    };
    assert_eq!(
        thread_limited.admit(1, 65),
        Err(SdfSphereSolveError::DispatchThreadsExceeded {
            required: 128,
            limit: 64,
        })
    );
    let tight = SdfSphereSolveBudget {
        max_spheres: 64,
        max_contacts: 64,
        max_buffer_bytes: 1_000,
        max_dispatch_threads: 128,
    };
    assert_eq!(
        tight.admit(1, 4),
        Err(SdfSphereSolveError::BufferBudgetExceeded {
            required: 4 * 320 + 4 * 144 * 2 + 32,
            limit: 1_000,
        })
    );
    let admitted = match budget.admit(4, 8) {
        Ok(admitted) => admitted,
        Err(error) => {
            fail(&format!("an in-budget batch must be admitted: {error}"));
            return;
        }
    };
    assert_eq!(admitted.contacts, 8 * 320);
    assert_eq!(admitted.results, 8 * 144);
    assert_eq!(admitted.uniforms, 32);
    assert_eq!(admitted.total, 8 * 320 + 8 * 144 * 2 + 32);
    assert_eq!(admitted.threads, 64);
}

/// A batch whose contacts share a movable body cannot be solved one thread per
/// contact without a race, so it is refused before any dispatch.
#[test]
fn independence_rejects_a_shared_movable_body() {
    let world = contact();
    let mut first = contact();
    first.handles = [3, 1, 0, 0];
    let mut second = contact();
    second.handles = [3, 1, 0, 0];
    assert_eq!(
        check_contact_independence(&[first, second]),
        Err(SdfSphereSolveError::SharedMovableBody {
            contact: 1,
            first: 0,
        })
    );
    let mut other = contact();
    other.handles = [4, 1, 0, 0];
    assert_eq!(check_contact_independence(&[first, other]), Ok(()));
    // Two immovable bodies may be shared freely: nothing is written back.
    let mut static_a = world;
    static_a.inverse_mass_a = 0.0;
    static_a.inertia_a = [[0.0; 3]; 3];
    let mut static_b = static_a;
    static_b.handles = [7, 1, 0, 0];
    assert_eq!(check_contact_independence(&[static_a, static_b]), Ok(()));
}

/// A missing adapter is an explicit, counted CPU fallback; a caller mistake is
/// not, so it can never be silently absorbed by the CPU path.
#[test]
fn fallback_is_counted_and_caller_mistakes_are_not_fallbacks() {
    let mut counters = SdfSphereSolveCounters::default();
    let contacts = [contact()];
    let budget = SdfSphereSolveBudget::for_contacts(4);
    let outcome = match solve_routed(None, 1, &contacts, &config(), &budget, &mut counters) {
        Ok(outcome) => outcome,
        Err(error) => {
            fail(&format!(
                "a missing adapter must fall back, not fail: {error}"
            ));
            return;
        }
    };
    assert_eq!(
        outcome,
        SdfSphereSolveOutcome::CpuFallback {
            reason: SdfSphereSolveFallbackReason::NoAdapter,
        }
    );
    assert!(outcome.is_fallback());
    assert!(outcome.results().is_empty());
    assert_eq!(counters.gpu_solves, 0);
    assert_eq!(counters.cpu_fallbacks, 1);
    assert_eq!(counters.total(), 1);
    counters.record(&outcome);
    assert_eq!(counters.cpu_fallbacks, 2);

    // An oversized batch is a hard error on the fallback route too, and it does
    // not touch the counters: nothing was solved anywhere.
    let small = SdfSphereSolveBudget::for_contacts(0);
    assert_eq!(
        solve_routed(None, 2, &contacts, &config(), &small, &mut counters),
        Err(SdfSphereSolveError::SphereCountExceedsBudget {
            required: 2,
            limit: 0,
        })
    );
    assert_eq!(counters.cpu_fallbacks, 2);
    assert_eq!(counters.gpu_solves, 0);

    // A bad input record is likewise a hard error, never a fallback.
    let mut broken = contact();
    broken.normal = [f32::NAN, 1.0, 0.0];
    assert_eq!(
        solve_routed(None, 1, &[broken], &config(), &budget, &mut counters),
        Err(SdfSphereSolveError::NonFiniteField {
            contact: 0,
            field: "normal",
        })
    );
    assert_eq!(counters.cpu_fallbacks, 2);
}

/// An invalid configuration is refused before the adapter is inspected.
#[test]
fn invalid_configuration_is_refused_before_routing() {
    let mut counters = SdfSphereSolveCounters::default();
    let contacts = [contact()];
    let budget = SdfSphereSolveBudget::for_contacts(4);
    let mut broken = config();
    broken.velocity_iterations = 0;
    assert_eq!(
        broken.validate(),
        Err(SdfSphereSolveConfigError::VelocityIterationsOutOfRange {
            value: 0,
            limit: SDF_SPHERE_SOLVE_MAX_VELOCITY_ITERATIONS,
        })
    );
    assert!(matches!(
        solve_routed(None, 1, &contacts, &broken, &budget, &mut counters),
        Err(SdfSphereSolveError::InvalidConfig(_))
    ));
    let mut too_many = config();
    too_many.velocity_iterations = 16;
    too_many.position_rounds = 8;
    assert_eq!(
        too_many.validate(),
        Err(SdfSphereSolveConfigError::IterationBudgetExceeded {
            requested: 128,
            limit: 32,
        })
    );
    let mut negative = config();
    negative.time_step_s = -1.0;
    assert_eq!(
        negative.validate(),
        Err(SdfSphereSolveConfigError::Negative {
            field: "time_step_s",
        })
    );
    assert_eq!(config().validate(), Ok(()));
    assert!(close(config().position_budget_m(), 4.0 / 60.0, 1.0e-6));
    assert_eq!(counters.total(), 0);
}

/// The per-field tolerance is the measured bound the integration test asserts,
/// so it must grow with the sweep budget and cover every field.
#[test]
fn tolerance_derivation_covers_every_field_and_grows_with_sweeps() {
    let base = SdfSphereSolveTolerance::derive(&config());
    let mut doubled = config();
    doubled.velocity_iterations = 8;
    let wider = SdfSphereSolveTolerance::derive(&doubled);
    assert!(base.normal_impulse > 0.0);
    assert!(close(
        wider.normal_impulse,
        2.0 * base.normal_impulse,
        1.0e-9
    ));
    assert!(close(
        wider.tangent_impulse,
        2.0 * base.tangent_impulse,
        1.0e-9
    ));
    assert!(close(
        wider.linear_velocity,
        2.0 * base.linear_velocity,
        1.0e-9
    ));
    // The correction bound follows the rounds, not the sweeps.
    assert!(close(wider.correction, base.correction, 1.0e-9));
    assert_eq!(base.fields().len(), 6);
    for (name, bound) in base.fields() {
        assert_eq!(base.field(name), Some(bound));
        assert!(bound > 0.0, "{name} must have a positive bound");
    }
    assert_eq!(base.field("unknown"), None);
}
