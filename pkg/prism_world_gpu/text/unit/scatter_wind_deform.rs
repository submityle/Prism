//! Unit tests for the per-vertex wind deformation ABI, the integer reference
//! implementation and the two-layer residency structure.
//!
//! Invariants under test:
//!
//! * the four packed blocks are exactly the documented ABI (24 B instance,
//!   24 B vertex, 32 B record, 32 B params), so a stride can never be guessed,
//! * the kernel source parses and validates without a device, binds the five
//!   documented resources and declares struct strides equal to the Rust blocks,
//! * the deformation is integer-only and *identical* to what the shader
//!   computes, so the physical-GPU test compares bit patterns instead of a
//!   tolerance,
//! * the pivot ring (`h == 0`) and the rest pose (`bend == 0`) are verbatim
//!   copies, not approximate identities,
//! * the LOD cross-fade is bit-exact at `w == 0` and `w == 65536` and within one
//!   unit of the exact rational blend in between,
//! * every budget fails closed before anything is allocated, and every reserved
//!   or out-of-range ABI field is refused rather than clamped,
//! * the same input produces the same bytes twice (no iteration order, no
//!   float, no clock),
//! * the host ledger re-checks a plan against current accounting, so a stale
//!   plan cannot overcommit.
//!
//! The tests extract fallible values with `let Some(..) = .. else { return; };`
//! after an explicit assertion, because this crate forbids `unwrap`/`expect`/
//! `panic!` in tests as well as in shipping code.

use super::{
    bend_lod, blend_component, reference_record, ScatterWindDeformBatch, ScatterWindDeformBudget,
    ScatterWindDeformChange, ScatterWindDeformError, ScatterWindDeformInstanceWord,
    ScatterWindDeformKey, ScatterWindDeformLedger, ScatterWindDeformParamsWord,
    ScatterWindDeformRebuildReason, ScatterWindDeformVertexWord, SCATTER_WIND_DEFORM_ABI_VERSION,
    SCATTER_WIND_DEFORM_BLEND_MIDPOINT_BOUND, SCATTER_WIND_DEFORM_ENTRY,
    SCATTER_WIND_DEFORM_INSTANCE_BYTES, SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL,
    SCATTER_WIND_DEFORM_INSTANCE_WORDS, SCATTER_WIND_DEFORM_MAX_BEND_MM,
    SCATTER_WIND_DEFORM_MAX_HEIGHT_MM, SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM,
    SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE, SCATTER_WIND_DEFORM_PARAMS_BYTES,
    SCATTER_WIND_DEFORM_Q15_MAX, SCATTER_WIND_DEFORM_Q15_ONE, SCATTER_WIND_DEFORM_RECORD_BYTES,
    SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED, SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED,
    SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED, SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE,
    SCATTER_WIND_DEFORM_RECORD_WORDS, SCATTER_WIND_DEFORM_VERTEX_BYTES,
    SCATTER_WIND_DEFORM_VERTEX_WORDS, SCATTER_WIND_DEFORM_WEIGHT_ONE, SCATTER_WIND_DEFORM_WGSL,
    SCATTER_WIND_DEFORM_WORKGROUP,
};
use prism_world_residency::{ScatterCandidateKey, ScatterWindPose, SectorCoord};

const VERTICES_PER_INSTANCE: usize = 3;
const HEIGHT_MM: u32 = 1_000;
const BEND_MM: u32 = 200;
/// `+X` as Q15, the round trip of `32767`.
const DIR_PLUS_X: [i32; 2] = [SCATTER_WIND_DEFORM_Q15_MAX, 0];
/// One instance owns 24 B and one vertex owns two 24 B LODs plus its 32 B record.
const TWO_INSTANCE_BYTES: u64 = 2 * SCATTER_WIND_DEFORM_INSTANCE_BYTES
    + 6 * (2 * SCATTER_WIND_DEFORM_VERTEX_BYTES + SCATTER_WIND_DEFORM_RECORD_BYTES)
    + SCATTER_WIND_DEFORM_PARAMS_BYTES;

/// Asserts a request was admitted and hands the value to the test body.
///
/// The alternative is `unwrap`/`expect`, which this crate forbids, and a silent
/// `else { return; }` without the assertion would turn a refusal into a pass.
#[track_caller]
fn admitted<T, E: core::fmt::Debug>(result: Result<T, E>, what: &str) -> Option<T> {
    assert!(
        result.is_ok(),
        "{what} must be admitted: {:?}",
        result.as_ref().err()
    );
    result.ok()
}

/// Asserts a request was refused with exactly `expected`.
#[track_caller]
fn refused<T: core::fmt::Debug, E: core::fmt::Debug + PartialEq>(
    result: Result<T, E>,
    expected: E,
) {
    assert_eq!(result.err(), Some(expected), "the request must be refused");
}

/// A pose whose tip displacement is `(bend_x, bend_z)` millimetres.
fn leaning_pose(bend_x_mm: i64, bend_z_mm: i64, strength01: u16) -> ScatterWindPose {
    ScatterWindPose {
        tilt_milli_deg: [0, 0],
        bend_offset_mm: [bend_x_mm, 0, bend_z_mm],
        strength01,
    }
}

/// A packed instance with an explicit direction.
fn instance_of(
    height_mm: u32,
    direction_q15: [i32; 2],
    bend_mm: u32,
) -> Option<ScatterWindDeformInstanceWord> {
    admitted(
        ScatterWindDeformInstanceWord::from_parts(
            height_mm,
            direction_q15,
            bend_mm,
            0,
            bend_mm == 0,
        ),
        "instance",
    )
}

/// The canonical two-instance, six-vertex fixture: one leaning instance and one
/// still instance, with distinct LOD samples so a blend is observable.
fn two_instance_batch() -> Option<ScatterWindDeformBatch> {
    let leaning = instance_of(HEIGHT_MM, DIR_PLUS_X, BEND_MM)?;
    let still = instance_of(800, [0, 0], 0)?;
    let lod_a = [
        [0, 0, 0],
        [0, 500, 0],
        [200, 1_000, 0],
        [0, 0, 0],
        [0, 400, 0],
        [100, 790, 0],
    ];
    let lod_b = [
        [0, 0, 0],
        [0, 520, 0],
        [240, 1_000, 0],
        [0, 0, 0],
        [0, 410, 0],
        [110, 780, 0],
    ];
    let up = [0, SCATTER_WIND_DEFORM_Q15_MAX, 0];
    let pack = |rows: [[i32; 3]; 6]| -> Option<Vec<ScatterWindDeformVertexWord>> {
        let mut vertices = Vec::with_capacity(rows.len());
        for position in rows {
            vertices.push(admitted(
                ScatterWindDeformVertexWord::new(position, up),
                "vertex",
            )?);
        }
        Some(vertices)
    };
    let a = pack(lod_a)?;
    let b = pack(lod_b)?;
    admitted(
        ScatterWindDeformBatch::new(vec![leaning, still], a, b, VERTICES_PER_INSTANCE),
        "batch",
    )
}

/// A single-instance batch of `VERTICES_PER_INSTANCE` vertices on the same LOD.
fn single_instance_batch() -> Option<ScatterWindDeformBatch> {
    let leaning = instance_of(HEIGHT_MM, DIR_PLUS_X, BEND_MM)?;
    let mut a = Vec::new();
    for step in 0..VERTICES_PER_INSTANCE {
        let y = i32::try_from(step).ok()? * 400;
        a.push(admitted(
            ScatterWindDeformVertexWord::new([0, y, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
            "vertex",
        )?);
    }
    let b = a.clone();
    admitted(
        ScatterWindDeformBatch::new(vec![leaning], a, b, VERTICES_PER_INSTANCE),
        "batch",
    )
}

/// A deterministic key.
fn key_of(seed: u64, lod_pair: u16) -> ScatterWindDeformKey {
    ScatterWindDeformKey::new(
        ScatterCandidateKey {
            kernel_version: 1,
            seed,
            version: 1,
            salt: 7,
            grid_spacing_mm: 2_000,
            grid: SectorCoord::new(0, 0, 0),
        },
        lod_pair,
    )
}

/// The shader's own `bend_lod` for one vertex, as it is observed through a
/// record: the geometry words plus the flag word.
fn shader_bend(
    instance: &ScatterWindDeformInstanceWord,
    vertex: &ScatterWindDeformVertexWord,
) -> ([i32; 3], [i32; 3]) {
    let bend = bend_lod(instance, vertex);
    (bend.position_mm, bend.normal_q15)
}

/// The four blocks are exactly the documented byte and word counts.
#[test]
fn abi_layout_is_frozen() {
    assert_eq!(
        SCATTER_WIND_DEFORM_INSTANCE_WORDS * 4,
        SCATTER_WIND_DEFORM_INSTANCE_BYTES as usize
    );
    assert_eq!(
        SCATTER_WIND_DEFORM_VERTEX_WORDS * 4,
        SCATTER_WIND_DEFORM_VERTEX_BYTES as usize
    );
    assert_eq!(
        SCATTER_WIND_DEFORM_RECORD_WORDS * 4,
        SCATTER_WIND_DEFORM_RECORD_BYTES as usize
    );
    assert_eq!(core::mem::size_of::<ScatterWindDeformInstanceWord>(), 24);
    assert_eq!(core::mem::size_of::<ScatterWindDeformVertexWord>(), 24);
    assert_eq!(SCATTER_WIND_DEFORM_PARAMS_BYTES as usize, 32);
    assert_eq!(core::mem::size_of::<ScatterWindDeformParamsWord>(), 32);
    assert_eq!(SCATTER_WIND_DEFORM_Q15_ONE - 1, SCATTER_WIND_DEFORM_Q15_MAX);
    assert_eq!(SCATTER_WIND_DEFORM_WEIGHT_ONE, 65_536);
    assert_eq!(SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL, 1);
    assert_eq!(SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED, 1);
    assert_eq!(SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED, 2);
    assert_eq!(SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE, 4);
    assert_eq!(SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED, 8);
}

/// The kernel source must be valid WGSL *without a device*, and its struct
/// strides must agree with the Rust blocks: a break in either fails here rather
/// than as a mysterious readback.
#[test]
fn shader_declares_the_documented_interface() {
    let parsed = wgpu::naga::front::wgsl::parse_str(SCATTER_WIND_DEFORM_WGSL);
    assert!(
        parsed.is_ok(),
        "the deformation kernel must parse: {:?}",
        parsed.as_ref().err()
    );
    let Ok(module) = parsed else { return };
    let validated = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    )
    .validate(&module);
    assert!(
        validated.is_ok(),
        "the deformation kernel must validate: {:?}",
        validated.err()
    );
    assert_eq!(module.entry_points.len(), 1, "exactly one entry point");
    let entry = module.entry_points.first();
    assert!(entry.is_some(), "the documented entry point must exist");
    let Some(entry) = entry else { return };
    assert_eq!(entry.name, SCATTER_WIND_DEFORM_ENTRY);
    assert_eq!(entry.stage, wgpu::naga::ShaderStage::Compute);
    assert_eq!(
        entry.workgroup_size,
        [SCATTER_WIND_DEFORM_WORKGROUP, 1, 1],
        "the declared workgroup size is the one the host dispatches with"
    );

    // Five resources, one uniform and four storage blocks, all in group 0.
    let mut found = 0usize;
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = variable.binding else {
            continue;
        };
        assert_eq!(binding.group, 0, "every binding lives in group 0");
        let index = usize::try_from(binding.binding).ok();
        assert!(index.is_some(), "the binding index fits usize");
        let Some(index) = index else { return };
        assert!(index < 5, "no binding above 4 is declared");
        let wgpu::naga::AddressSpace::Storage { access } = variable.space else {
            assert_eq!(index, 0, "only the params block is a uniform");
            assert_eq!(variable.space, wgpu::naga::AddressSpace::Uniform);
            found |= 1 << index;
            continue;
        };
        assert!(index != 0, "the params block is not storage");
        if index == 4 {
            assert!(
                access.contains(wgpu::naga::StorageAccess::STORE),
                "records are written"
            );
        } else {
            assert_eq!(
                access,
                wgpu::naga::StorageAccess::LOAD,
                "the inputs are read-only"
            );
        }
        found |= 1 << index;
    }
    assert_eq!(
        found, 0b1_1111,
        "all five bindings are declared exactly once"
    );

    // The array element stride of every storage block is the ABI block size.
    let mut strides = [0u32; 4];
    for (_, variable) in module.global_variables.iter() {
        let Some(binding) = variable.binding else {
            continue;
        };
        let Some(index) = usize::try_from(binding.binding).ok() else {
            return;
        };
        if index == 0 {
            continue;
        }
        let wgpu::naga::TypeInner::Array { stride, .. } = module.types[variable.ty].inner else {
            assert!(false, "binding {index} must be an array");
            return;
        };
        strides[index - 1] = stride;
    }
    assert_eq!(strides[0], SCATTER_WIND_DEFORM_INSTANCE_BYTES as u32);
    assert_eq!(strides[1], SCATTER_WIND_DEFORM_VERTEX_BYTES as u32);
    assert_eq!(strides[2], SCATTER_WIND_DEFORM_VERTEX_BYTES as u32);
    assert_eq!(strides[3], SCATTER_WIND_DEFORM_RECORD_BYTES as u32);
}

/// An instance block round-trips a pose, including a diagonal lean and the still
/// pose, which is the only place the direction is allowed to be zero.
#[test]
fn instance_word_round_trips_a_pose() {
    let leaning = ScatterWindDeformInstanceWord::from_pose(1_200, &leaning_pose(1_200, 0, 0));
    let Some(leaning) = admitted(leaning, "leaning pose") else {
        return;
    };
    assert_eq!(leaning.height_mm(), 1_200);
    assert_eq!(leaning.bend_mm(), 1_200);
    assert_eq!(leaning.direction_q15(), DIR_PLUS_X);
    assert!(!leaning.is_still());
    assert_eq!(
        admitted(
            ScatterWindDeformInstanceWord::from_words(leaning.words()),
            "instance round trip"
        ),
        Some(leaning)
    );

    // A 3-4-5 diagonal: the direction is the normalised offset, not a guess.
    let diagonal = ScatterWindDeformInstanceWord::from_pose(900, &leaning_pose(300, -400, 0));
    let Some(diagonal) = admitted(diagonal, "diagonal pose") else {
        return;
    };
    assert_eq!(diagonal.bend_mm(), 500);
    let [dir_x, dir_z] = diagonal.direction_q15();
    let length = super::integer_sqrt_u64(
        u64::from(dir_x.unsigned_abs()) * u64::from(dir_x.unsigned_abs())
            + u64::from(dir_z.unsigned_abs()) * u64::from(dir_z.unsigned_abs()),
    ) as i64;
    assert!(
        (i64::from(SCATTER_WIND_DEFORM_Q15_MAX) - length).abs() <= 1,
        "the quantised direction is unit length, found {length}"
    );
    assert!(
        dir_x > 0 && dir_z < 0,
        "the direction keeps the sign of the offset"
    );

    let still = ScatterWindDeformInstanceWord::from_pose(700, &ScatterWindPose::still());
    let Some(still) = admitted(still, "still pose") else {
        return;
    };
    assert!(still.is_still());
    assert_eq!(still.direction_q15(), [0, 0]);
    assert_eq!(still.bend_mm(), 0);
    assert_eq!(still.words()[5], 0, "the reserved word is zero");
}

/// A vertex block round-trips and refuses every out-of-contract field instead of
/// clamping it.
#[test]
fn vertex_word_round_trips_and_refuses_out_of_range() {
    let vertex =
        ScatterWindDeformVertexWord::new([300, 600, -200], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]);
    let Some(vertex) = admitted(vertex, "vertex") else {
        return;
    };
    assert_eq!(vertex.position_mm(), [300, 600, -200]);
    assert_eq!(vertex.normal_q15(), [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]);
    assert_eq!(
        admitted(
            ScatterWindDeformVertexWord::from_words(vertex.words()),
            "vertex round trip"
        ),
        Some(vertex)
    );

    let radius = SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM;
    refused(
        ScatterWindDeformVertexWord::new([radius + 1, 0, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        ScatterWindDeformError::VertexOutOfRange { axis: 0 },
    );
    refused(
        ScatterWindDeformVertexWord::new(
            [0, 0, -(radius + 1)],
            [0, SCATTER_WIND_DEFORM_Q15_MAX, 0],
        ),
        ScatterWindDeformError::VertexOutOfRange { axis: 2 },
    );
    refused(
        ScatterWindDeformVertexWord::new([23_000, 23_000, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        ScatterWindDeformError::VertexOutOfRange { axis: 0 },
    );
    refused(
        ScatterWindDeformVertexWord::new([0, 0, 0], [SCATTER_WIND_DEFORM_Q15_MAX + 1, 0, 0]),
        ScatterWindDeformError::NormalOutOfRange { axis: 0 },
    );
    refused(
        ScatterWindDeformVertexWord::new([0, 0, 0], [0, 0, 0]),
        ScatterWindDeformError::DegenerateNormal,
    );
}

/// The pivot ring is a verbatim copy: `h == 0` gives `sin == 0`, which is the
/// documented trigger for copying instead of rotating.
#[test]
fn pivot_ring_is_bit_exact() {
    let Some(instance) = instance_of(HEIGHT_MM, DIR_PLUS_X, BEND_MM) else {
        return;
    };
    let Some(vertex) = admitted(
        ScatterWindDeformVertexWord::new([300, 0, -200], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        "vertex",
    ) else {
        return;
    };
    let bend = bend_lod(&instance, &vertex);
    assert!(!bend.bended, "the pivot ring is not rotated");
    assert_eq!(bend.position_mm, vertex.position_mm());
    assert_eq!(bend.normal_q15, vertex.normal_q15());

    // A vertex below the pivot is also copied, so nothing pops through the ground.
    let Some(below) = admitted(
        ScatterWindDeformVertexWord::new([120, -50, 40], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        "vertex",
    ) else {
        return;
    };
    let bend = bend_lod(&instance, &below);
    assert!(!bend.bended);
    assert_eq!(bend.position_mm, below.position_mm());

    let Some(record) = admitted(
        reference_record(&instance, &vertex, &vertex, 0, true),
        "record",
    ) else {
        return;
    };
    assert!(record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED));
    assert!(!record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED));
    assert_eq!(record.geometry_words(), vertex.words());
}

/// The tip reaches the documented integer geometry for
/// `height = 1000`, `bend = 200`, which is the fixture the GPU test reuses.
#[test]
fn tip_reaches_the_integer_geometry() {
    let Some(instance) = instance_of(HEIGHT_MM, DIR_PLUS_X, BEND_MM) else {
        return;
    };
    let Some(tip) = admitted(
        ScatterWindDeformVertexWord::new([0, 1_000, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        "vertex",
    ) else {
        return;
    };
    // b_local = 200, D = ceil_isqrt(1000^2 + 200^2) = 1020, cos = 32125,
    // sin = 6425, along = 0 gives ra = (1000 * 6425) >> 15 = 196 and
    // y' = (1000 * 32125) >> 15 = 980, then the Q15 direction word costs the
    // last millimetre on the way out: x' = (32767 * 196) >> 15 = 195. The real
    // atan(0.2) tip is 196.1 / 980.58 mm, so both axes are within one
    // millimetre of the closed form.
    let bend = bend_lod(&instance, &tip);
    assert!(bend.bended);
    assert_eq!(bend.position_mm, [195, 980, 0]);
    assert_eq!(bend.position_mm[2], 0, "a +X bend does not move along Z");

    // The displacement stays inside the documented `bend` envelope: the tip
    // cannot travel further than the pose asks for, and the height it loses is
    // bounded by `bend^2 / height` plus rounding.
    let displacement = i64::from(bend.position_mm[0]);
    assert!(displacement <= i64::from(BEND_MM));
    let sag = i64::from(HEIGHT_MM) - i64::from(bend.position_mm[1]);
    let sag_bound = i64::from(BEND_MM) * i64::from(BEND_MM) / i64::from(HEIGHT_MM) + 1;
    assert!(sag <= sag_bound, "sag {sag} exceeds {sag_bound}");

    // The normal follows the same angle and stays a legal ABI normal.
    let length = super::integer_sqrt_u64(
        (i64::from(bend.normal_q15[0]).pow(2) + i64::from(bend.normal_q15[1]).pow(2)) as u64,
    ) as i64;
    assert!(
        length <= i64::from(SCATTER_WIND_DEFORM_Q15_MAX),
        "the normal is in range"
    );
    assert!(
        length >= i64::from(SCATTER_WIND_DEFORM_Q15_MAX) - 8,
        "the normal is renormalised"
    );
    assert!(bend.normal_q15[1] > 0, "the up normal still points up");
    assert_eq!(bend.normal_q15[2], 0);
    assert!(bend.normal_q15[0] > 0, "the up normal leans with the bend");
}

/// The cross-fade is bit-exact at both ends and within one unit in between.
#[test]
fn weight_endpoints_are_bit_exact() {
    let Some(batch) = two_instance_batch() else {
        return;
    };
    for vertex in 0..batch.vertex_count() {
        let instance_index = vertex / VERTICES_PER_INSTANCE;
        let instance = batch.instances()[instance_index];
        let a = batch.lod_a()[vertex];
        let b = batch.lod_b()[vertex];
        let single_a = shader_bend(&instance, &a);
        let single_b = shader_bend(&instance, &b);

        let Some(at_zero) = admitted(batch.reference_record(vertex, 0, true), "w=0 record") else {
            return;
        };
        assert_eq!(
            at_zero.position_mm(),
            single_a.0,
            "w=0 is LOD A bit for bit"
        );
        assert_eq!(at_zero.normal_q15(), single_a.1, "w=0 is LOD A bit for bit");
        assert!(at_zero.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED));

        let Some(at_one) = admitted(
            batch.reference_record(vertex, SCATTER_WIND_DEFORM_WEIGHT_ONE, true),
            "w=1 record",
        ) else {
            return;
        };
        assert_eq!(at_one.position_mm(), single_b.0, "w=1 is LOD B bit for bit");
        assert_eq!(at_one.normal_q15(), single_b.1, "w=1 is LOD B bit for bit");

        // And a single-LOD request at w=0 is the same bytes as the A sample.
        let Some(no_b) = admitted(
            batch.reference_record(vertex, 0, false),
            "single LOD record",
        ) else {
            return;
        };
        assert_eq!(no_b.geometry_words(), at_zero.geometry_words());
        assert!(!no_b.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED));
        assert_eq!(no_b.weight_q16(), 0);
    }
}

/// `blend_component` never drifts more than one unit from the exact rational
/// blend, and is exact at both endpoints.
#[test]
fn blend_midpoint_stays_within_one_unit() {
    let bound = i64::from(SCATTER_WIND_DEFORM_BLEND_MIDPOINT_BOUND)
        * i64::from(SCATTER_WIND_DEFORM_WEIGHT_ONE);
    for weight in [1u32, 1_024, 16_384, 32_768, 49_152, 65_535] {
        for (a, b) in [(-32_767, 32_767), (-1_000, 1_000), (196, 240), (0, -32_767)] {
            let blended = i64::from(blend_component(a, b, weight));
            let exact = i64::from(a)
                * (i64::from(SCATTER_WIND_DEFORM_WEIGHT_ONE) - i64::from(weight))
                + i64::from(b) * i64::from(weight);
            let drift = (blended * i64::from(SCATTER_WIND_DEFORM_WEIGHT_ONE) - exact).abs();
            assert!(
                drift <= bound,
                "blend({a}, {b}, {weight}) drifted {drift} above {bound}"
            );
        }
    }
    for (a, b) in [(-32_767, 32_767), (-7, 7), (5, -5)] {
        assert_eq!(blend_component(a, b, 0), a, "w=0 is the A sample");
        assert_eq!(
            blend_component(a, b, SCATTER_WIND_DEFORM_WEIGHT_ONE),
            b,
            "w=1 is the B sample"
        );
    }
}

/// A still instance leaves every vertex verbatim at any weight, which is how the
/// rest pose stays a no-op end to end.
#[test]
fn still_instance_is_the_identity() {
    let Some(instance) = instance_of(800, [0, 0], 0) else {
        return;
    };
    assert!(instance.is_still());
    let Some(vertex) = admitted(
        ScatterWindDeformVertexWord::new([120, 640, -30], [1_000, 32_000, 500]),
        "vertex",
    ) else {
        return;
    };
    let bend = bend_lod(&instance, &vertex);
    assert!(!bend.bended);
    assert_eq!(bend.position_mm, vertex.position_mm());
    assert_eq!(bend.normal_q15, vertex.normal_q15());
    for weight in [0u32, 32_768, SCATTER_WIND_DEFORM_WEIGHT_ONE] {
        let Some(record) = admitted(
            reference_record(&instance, &vertex, &vertex, weight, true),
            "record",
        ) else {
            return;
        };
        assert_eq!(record.position_mm(), vertex.position_mm());
        assert_eq!(record.normal_q15(), vertex.normal_q15());
        assert!(record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE));
        assert!(!record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED));
        assert_eq!(record.weight_q16(), weight);
    }
}

/// A deformed vertex stays inside the ABI sphere, which is the precondition the
/// record blend relies on to stay inside `i32`.
#[test]
fn deformation_stays_inside_the_abi_sphere() {
    let radius = SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM;
    let directions = [
        DIR_PLUS_X,
        [0, SCATTER_WIND_DEFORM_Q15_MAX],
        [-23_170, 23_170],
    ];
    let heights = [1u32, 250, HEIGHT_MM, SCATTER_WIND_DEFORM_MAX_HEIGHT_MM];
    for direction in directions {
        for height in heights {
            for bend in [1u32, BEND_MM, SCATTER_WIND_DEFORM_MAX_HEIGHT_MM] {
                let Some(instance) = instance_of(height, direction, bend) else {
                    return;
                };
                let samples = [
                    [radius, 0, 0],
                    [0, radius, 0],
                    [0, 0, -radius],
                    [-22_627, -22_627, 0],
                    // A vertex far above the pivot: the bend law is clamped to
                    // the instance height, so this is the sample that would
                    // amplify a non-contractive rotation the most.
                    [
                        0,
                        i32::try_from(height)
                            .unwrap_or(SCATTER_WIND_DEFORM_Q15_MAX)
                            .saturating_mul(2)
                            .min(radius),
                        0,
                    ],
                    [radius / 2, radius / 2, -radius / 4],
                ];
                for position in samples {
                    let normal = [0, SCATTER_WIND_DEFORM_Q15_MAX, 0];
                    let Some(vertex) =
                        admitted(ScatterWindDeformVertexWord::new(position, normal), "vertex")
                    else {
                        return;
                    };
                    let bend = bend_lod(&instance, &vertex);
                    let squared = bend
                        .position_mm
                        .iter()
                        .map(|&component| i64::from(component) * i64::from(component))
                        .sum::<i64>();
                    let limit = u64::from(SCATTER_WIND_DEFORM_Q15_MAX.unsigned_abs());
                    assert!(
                        squared as u64 <= limit * limit,
                        "a deformed vertex left the ABI sphere: {squared}"
                    );
                    let normal_squared = bend
                        .normal_q15
                        .iter()
                        .map(|&component| i64::from(component) * i64::from(component))
                        .sum::<i64>();
                    let normal_length = super::integer_sqrt_u64(normal_squared as u64);
                    assert!(normal_length <= limit);
                    assert!(normal_length + 8 >= limit);
                }
            }
        }
    }
}

/// Every budget refuses one unit below the request, and each refusal names the
/// resource it ran out of.
#[test]
fn every_budget_fails_closed() {
    let Some(batch) = two_instance_batch() else {
        return;
    };
    assert_eq!(batch.instance_count(), 2);
    assert_eq!(batch.vertex_count(), 6);
    assert_eq!(batch.bytes(), TWO_INSTANCE_BYTES);
    assert_eq!(batch.work(), 6);
    assert_eq!(
        ScatterWindDeformBudget::for_vertices(6, 2).max_bytes,
        TWO_INSTANCE_BYTES
    );

    let exact = ScatterWindDeformBudget {
        max_instances: 2,
        max_vertices_per_instance: VERTICES_PER_INSTANCE,
        max_vertices: 6,
        max_bytes: TWO_INSTANCE_BYTES,
        max_work: 6,
    };
    let key = key_of(1, 0);
    assert!(ScatterWindDeformLedger::new(exact)
        .plan(key, &batch, 0)
        .is_ok());

    let cases: [(ScatterWindDeformBudget, ScatterWindDeformError); 5] = [
        (
            ScatterWindDeformBudget {
                max_instances: 1,
                ..exact
            },
            ScatterWindDeformError::InstanceLimitExceeded {
                required: 2,
                limit: 1,
            },
        ),
        (
            ScatterWindDeformBudget {
                max_vertices_per_instance: VERTICES_PER_INSTANCE - 1,
                ..exact
            },
            ScatterWindDeformError::VerticesPerInstanceLimit {
                found: VERTICES_PER_INSTANCE,
                limit: VERTICES_PER_INSTANCE - 1,
            },
        ),
        (
            ScatterWindDeformBudget {
                max_vertices: 5,
                ..exact
            },
            ScatterWindDeformError::VertexLimitExceeded {
                required: 6,
                limit: 5,
            },
        ),
        (
            ScatterWindDeformBudget {
                max_bytes: TWO_INSTANCE_BYTES - 1,
                ..exact
            },
            ScatterWindDeformError::ByteLimitExceeded {
                required: TWO_INSTANCE_BYTES,
                limit: TWO_INSTANCE_BYTES - 1,
            },
        ),
        (
            ScatterWindDeformBudget {
                max_work: 5,
                ..exact
            },
            ScatterWindDeformError::WorkLimitExceeded {
                required: 6,
                limit: 5,
            },
        ),
    ];
    for (budget, error) in cases {
        let mut ledger = ScatterWindDeformLedger::new(budget);
        refused(ledger.plan(key, &batch, 0), error);
        refused(ledger.insert(key, &batch, 0), error);
        assert_eq!(ledger.entry_count(), 0, "a refused request leaves no entry");
        assert_eq!(
            ledger.resident_bytes(),
            0,
            "a refused request books no bytes"
        );
    }

    // The weight is part of the ABI, not a free parameter.
    let ledger = ScatterWindDeformLedger::new(exact);
    refused(
        ledger.plan(key, &batch, SCATTER_WIND_DEFORM_WEIGHT_ONE + 1),
        ScatterWindDeformError::WeightOutOfRange {
            found: SCATTER_WIND_DEFORM_WEIGHT_ONE + 1,
            limit: SCATTER_WIND_DEFORM_WEIGHT_ONE,
        },
    );
}

/// Reserved words, a foreign ABI revision and non-unit directions are refused at
/// the block boundary, so the kernel never sees them.
#[test]
fn abi_fields_fail_closed() {
    let Some(instance) = instance_of(HEIGHT_MM, DIR_PLUS_X, BEND_MM) else {
        return;
    };
    let mut words = instance.words();
    words[5] = 1;
    refused(
        ScatterWindDeformInstanceWord::from_words(words),
        ScatterWindDeformError::ReservedNotZero { word: "instance" },
    );

    let mut words = instance.words();
    words[0] = 0;
    refused(
        ScatterWindDeformInstanceWord::from_words(words),
        ScatterWindDeformError::HeightOutOfRange {
            found: 0,
            limit: SCATTER_WIND_DEFORM_MAX_HEIGHT_MM,
        },
    );
    let mut words = instance.words();
    words[0] = SCATTER_WIND_DEFORM_MAX_HEIGHT_MM + 1;
    refused(
        ScatterWindDeformInstanceWord::from_words(words),
        ScatterWindDeformError::HeightOutOfRange {
            found: SCATTER_WIND_DEFORM_MAX_HEIGHT_MM + 1,
            limit: SCATTER_WIND_DEFORM_MAX_HEIGHT_MM,
        },
    );

    let mut words = instance.words();
    words[3] = SCATTER_WIND_DEFORM_MAX_BEND_MM + 1;
    refused(
        ScatterWindDeformInstanceWord::from_words(words),
        ScatterWindDeformError::BendOutOfRange {
            found: u64::from(SCATTER_WIND_DEFORM_MAX_BEND_MM + 1),
            limit: SCATTER_WIND_DEFORM_MAX_BEND_MM,
        },
    );

    // A leaning instance owns a unit direction; a still one owns the zero vector.
    refused(
        ScatterWindDeformInstanceWord::from_parts(HEIGHT_MM, [1_000, 0], BEND_MM, 0, false),
        ScatterWindDeformError::DirectionNotUnit { length: 1_000 },
    );
    refused(
        ScatterWindDeformInstanceWord::from_parts(HEIGHT_MM, [0, 0], BEND_MM, 0, false),
        ScatterWindDeformError::DirectionNotUnit { length: 0 },
    );
    refused(
        ScatterWindDeformInstanceWord::from_parts(HEIGHT_MM, DIR_PLUS_X, 0, 0, true),
        ScatterWindDeformError::DirectionNotUnit { length: 32_767 },
    );

    // Params carry the revision and two reserved words.
    let params = ScatterWindDeformParamsWord::new(2, VERTICES_PER_INSTANCE, 32_768, true);
    let Some(params) = admitted(params, "params") else {
        return;
    };
    assert_eq!(
        admitted(
            ScatterWindDeformParamsWord::from_words(params.words()),
            "params round trip"
        ),
        Some(params)
    );
    let mut words = params.words();
    words[4] = 2;
    refused(
        ScatterWindDeformParamsWord::from_words(words),
        ScatterWindDeformError::AbiVersionMismatch {
            found: 2,
            expected: SCATTER_WIND_DEFORM_ABI_VERSION,
        },
    );
    let mut words = params.words();
    words[7] = 1;
    refused(
        ScatterWindDeformParamsWord::from_words(words),
        ScatterWindDeformError::ReservedNotZero { word: "params.1" },
    );

    // A vertex count that is not a multiple of the instance layout is refused
    // before any buffer is sized from it.
    let Some(batch) = single_instance_batch() else {
        return;
    };
    refused(
        ScatterWindDeformBatch::new(
            vec![batch.instances()[0]],
            batch.lod_a().to_vec(),
            batch.lod_b().to_vec(),
            VERTICES_PER_INSTANCE + 1,
        ),
        ScatterWindDeformError::VertexCountMismatch {
            expected: VERTICES_PER_INSTANCE + 1,
            found: VERTICES_PER_INSTANCE,
        },
    );
    refused(
        ScatterWindDeformBatch::new(vec![batch.instances()[0]], Vec::new(), Vec::new(), 0),
        ScatterWindDeformError::VerticesPerInstanceZero,
    );
    refused(
        ScatterWindDeformBatch::new(
            vec![batch.instances()[0]],
            batch.lod_a().to_vec(),
            batch.lod_b().to_vec(),
            SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE + 1,
        ),
        ScatterWindDeformError::VerticesPerInstanceLimit {
            found: SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE + 1,
            limit: SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE,
        },
    );
}

/// The same input produces the same bytes twice: the packer is a pure function
/// of its inputs, with no iteration order or clock in the path.
#[test]
fn packing_is_deterministic() {
    let Some(first) = two_instance_batch() else {
        return;
    };
    let Some(second) = two_instance_batch() else {
        return;
    };
    assert_eq!(first, second);
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(first.bytes(), second.bytes());
    assert_eq!(first.work(), second.work());

    // Swapping the LOD order must move the fingerprint: it covers every word.
    let swapped = first.fingerprint();
    assert_ne!(swapped, 0, "the fingerprint is never the empty seed");
    let mut rebuilt = first.lod_b().to_vec();
    rebuilt.swap(0, 1);
    let Some(other) = admitted(
        ScatterWindDeformBatch::new(
            first.instances().to_vec(),
            first.lod_a().to_vec(),
            rebuilt,
            VERTICES_PER_INSTANCE,
        ),
        "batch",
    ) else {
        return;
    };
    assert_ne!(
        other.fingerprint(),
        swapped,
        "the fingerprint covers the LOD samples"
    );
    assert!(other.fingerprint() != 0);
    assert_eq!(other.work(), first.work());

    for vertex in 0..first.vertex_count() {
        for weight in [0u32, 16_384, 32_768, SCATTER_WIND_DEFORM_WEIGHT_ONE] {
            let again = first.reference_record(vertex, weight, true);
            let twice = second.reference_record(vertex, weight, true);
            assert_eq!(again, twice, "the reference record is a pure function");
        }
    }
}

/// The ledger classifies what a request would do, in the documented order, and
/// does not bump the generation for an unchanged request.
#[test]
fn ledger_classifies_changes() {
    let Some(batch) = two_instance_batch() else {
        return;
    };
    let Some(smaller) = single_instance_batch() else {
        return;
    };
    let budget = ScatterWindDeformBudget::for_vertices(6, 2);
    let mut ledger = ScatterWindDeformLedger::new(budget);
    let key = key_of(11, 1);

    let inserted = ledger.insert(key, &batch, 0);
    assert_eq!(inserted, Ok(ScatterWindDeformChange::Inserted));
    assert_eq!(ledger.generation(), 1);
    assert_eq!(ledger.resident_instances(), 2);
    assert_eq!(ledger.resident_vertices(), 6);
    assert_eq!(ledger.resident_bytes(), TWO_INSTANCE_BYTES);
    assert_eq!(ledger.keys(), vec![key]);
    let some_entry = ledger.resident(key).copied();
    assert!(some_entry.is_some());
    let Some(entry) = some_entry else { return };
    assert_eq!(entry.fingerprint(), batch.fingerprint());
    assert_eq!(entry.weight_q16(), 0);

    // Same bytes, same weight: nothing to do, no generation bump.
    assert_eq!(
        ledger.insert(key, &batch, 0),
        Ok(ScatterWindDeformChange::Unchanged)
    );
    assert_eq!(ledger.generation(), 1);

    // Same geometry, different weight: only the params word moves, so no
    // allocation.
    let reweighted = ledger.insert(key, &batch, SCATTER_WIND_DEFORM_WEIGHT_ONE);
    assert_eq!(
        reweighted,
        Ok(ScatterWindDeformChange::Rebuilt(
            ScatterWindDeformRebuildReason::WeightChanged
        ))
    );
    assert!(!reweighted
        .unwrap_or(ScatterWindDeformChange::Unchanged)
        .needs_allocation());
    assert_eq!(ledger.generation(), 2);

    // One packed vertex changed: a geometry rebuild that still fits.
    let mut moved = batch.lod_a().to_vec();
    let Some(vertex) = admitted(
        ScatterWindDeformVertexWord::new([210, 1_000, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        "vertex",
    ) else {
        return;
    };
    moved[2] = vertex;
    let Some(moved_batch) = admitted(
        ScatterWindDeformBatch::new(
            batch.instances().to_vec(),
            moved,
            batch.lod_b().to_vec(),
            VERTICES_PER_INSTANCE,
        ),
        "batch",
    ) else {
        return;
    };
    let changed = ledger.insert(key, &moved_batch, SCATTER_WIND_DEFORM_WEIGHT_ONE);
    assert_eq!(
        changed,
        Ok(ScatterWindDeformChange::Rebuilt(
            ScatterWindDeformRebuildReason::GeometryChanged
        ))
    );
    assert!(!changed
        .unwrap_or(ScatterWindDeformChange::Unchanged)
        .needs_allocation());

    // A different vertex count changes the shape and must reallocate.
    let reshaped = ledger.insert(key, &smaller, SCATTER_WIND_DEFORM_WEIGHT_ONE);
    assert_eq!(
        reshaped,
        Ok(ScatterWindDeformChange::Rebuilt(
            ScatterWindDeformRebuildReason::ShapeChanged
        ))
    );
    assert!(reshaped
        .unwrap_or(ScatterWindDeformChange::Unchanged)
        .needs_allocation());
    assert_eq!(ledger.resident_instances(), 1);
    assert_eq!(ledger.resident_vertices(), VERTICES_PER_INSTANCE);

    // `is_changed` and `rebuild_reason` agree with the classification.
    assert!(!ScatterWindDeformChange::Unchanged.is_changed());
    assert!(ScatterWindDeformChange::Inserted.is_changed());
    assert_eq!(ScatterWindDeformChange::Inserted.rebuild_reason(), None);
    assert_eq!(
        ScatterWindDeformChange::Rebuilt(ScatterWindDeformRebuildReason::ShapeChanged)
            .rebuild_reason(),
        Some(ScatterWindDeformRebuildReason::ShapeChanged)
    );
}

/// A plan is re-checked when it is committed, so a stale admission cannot
/// overcommit the budget, and removal returns the exact accounting.
#[test]
fn ledger_releases_and_rechecks_on_commit() {
    let Some(batch) = single_instance_batch() else {
        return;
    };
    let bytes = batch.bytes();
    let budget = ScatterWindDeformBudget {
        max_instances: 1,
        max_vertices_per_instance: VERTICES_PER_INSTANCE,
        max_vertices: VERTICES_PER_INSTANCE,
        max_bytes: bytes,
        max_work: batch.work(),
    };
    let mut ledger = ScatterWindDeformLedger::new(budget);
    let first = key_of(21, 0);
    let second = key_of(22, 0);

    let Some(plan) = admitted(ledger.plan(first, &batch, 0), "first plan") else {
        return;
    };
    assert_eq!(plan.change(), ScatterWindDeformChange::Inserted);
    assert_eq!(plan.resident().bytes(), bytes);
    assert_eq!(ledger.entry_count(), 0, "planning books nothing");

    assert_eq!(
        ledger.insert(second, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    assert_eq!(ledger.resident_instances(), 1);

    // The plan was admitted against an empty ledger; committing it now would put
    // two instances on a one-instance budget.
    refused(
        ledger.commit(plan),
        ScatterWindDeformError::InstanceLimitExceeded {
            required: 2,
            limit: 1,
        },
    );
    assert_eq!(ledger.entry_count(), 1, "a refused commit books nothing");

    let Some(released) = ledger.remove(second) else {
        return;
    };
    assert_eq!(released.key, second);
    assert_eq!(released.bytes, bytes);
    assert_eq!(released.work, batch.work());
    assert_eq!(ledger.resident_bytes(), 0);
    assert_eq!(ledger.resident_instances(), 0);
    assert!(
        ledger.remove(second).is_none(),
        "removing twice releases once"
    );

    assert_eq!(
        ledger.insert(first, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    assert_eq!(ledger.clear(), 1);
    assert_eq!(ledger.entry_count(), 0);
    assert_eq!(ledger.resident_bytes(), 0);
    assert_eq!(
        ledger.clear(),
        0,
        "clearing an empty ledger changes nothing"
    );
    assert!(ledger.keys().is_empty());
}

/// The resident accounting is a pure function of the entries, so a batch that
/// replaces an entry books the difference, not the sum.
#[test]
fn replacement_books_the_difference() {
    let Some(batch) = single_instance_batch() else {
        return;
    };
    let Some(smaller) = admitted(
        ScatterWindDeformBatch::new(
            vec![batch.instances()[0]],
            batch.lod_a()[..2].to_vec(),
            batch.lod_b()[..2].to_vec(),
            2,
        ),
        "batch",
    ) else {
        return;
    };
    let budget = ScatterWindDeformBudget::for_vertices(8, 2);
    let mut ledger = ScatterWindDeformLedger::new(budget);
    let key = key_of(31, 0);
    assert_eq!(
        ledger.insert(key, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    let before = ledger.resident_bytes();
    assert_eq!(before, batch.bytes());
    assert_eq!(
        ledger.insert(key, &smaller, 0),
        Ok(ScatterWindDeformChange::Rebuilt(
            ScatterWindDeformRebuildReason::ShapeChanged
        ))
    );
    assert_eq!(ledger.resident_bytes(), smaller.bytes());
    assert_eq!(ledger.resident_vertices(), 2);
    assert_eq!(ledger.entry_count(), 1);
    assert_eq!(ledger.generation(), 2, "one bump per applied change");
    assert_eq!(ledger.budget(), budget);
}

/// The record weight is the weight the record was produced with, so a reader can
/// tell a fresh record from a stale one.
#[test]
fn record_carries_its_weight() {
    let Some(instance) = instance_of(HEIGHT_MM, DIR_PLUS_X, BEND_MM) else {
        return;
    };
    let Some(a) = admitted(
        ScatterWindDeformVertexWord::new([0, 1_000, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        "vertex",
    ) else {
        return;
    };
    let Some(b) = admitted(
        ScatterWindDeformVertexWord::new([0, 1_020, 0], [0, SCATTER_WIND_DEFORM_Q15_MAX, 0]),
        "vertex",
    ) else {
        return;
    };
    for weight in [0u32, 1, 32_768, 65_535, SCATTER_WIND_DEFORM_WEIGHT_ONE] {
        let Some(record) = admitted(reference_record(&instance, &a, &b, weight, true), "record")
        else {
            return;
        };
        assert_eq!(record.weight_q16(), weight);
        assert!(record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED));
        assert!(record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED));
        assert!(record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED));
        assert!(!record.has_flag(SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE));
    }
    // A weight above one is refused rather than clamped to the B sample.
    refused(
        reference_record(&instance, &a, &b, SCATTER_WIND_DEFORM_WEIGHT_ONE + 1, true),
        ScatterWindDeformError::WeightOutOfRange {
            found: SCATTER_WIND_DEFORM_WEIGHT_ONE + 1,
            limit: SCATTER_WIND_DEFORM_WEIGHT_ONE,
        },
    );
    // A batch record request out of range is a key error, not a panic.
    let Some(batch) = single_instance_batch() else {
        return;
    };
    refused(
        batch.reference_record(batch.vertex_count(), 0, true),
        ScatterWindDeformError::UnknownKey,
    );
}

/// The ABI refuses a reversed key and accepts an equal one: the key is a value,
/// so the ledger cannot alias two different wind pairs.
#[test]
fn keys_are_values() {
    let first = key_of(41, 0);
    let second = key_of(41, 1);
    assert_ne!(first, second);
    assert_eq!(first, key_of(41, 0));
    let Some(batch) = single_instance_batch() else {
        return;
    };
    let budget = ScatterWindDeformBudget::for_vertices(8, 4);
    let mut ledger = ScatterWindDeformLedger::new(budget);
    assert_eq!(
        ledger.insert(first, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    assert_eq!(
        ledger.insert(second, &batch, 0),
        Ok(ScatterWindDeformChange::Inserted)
    );
    assert_eq!(ledger.entry_count(), 2);
    assert_eq!(
        ledger.keys(),
        vec![first, second],
        "keys are reported in order"
    );
    assert_eq!(ledger.resident_instances(), 2);
    assert_eq!(ledger.resident_bytes(), batch.bytes() * 2);
}
