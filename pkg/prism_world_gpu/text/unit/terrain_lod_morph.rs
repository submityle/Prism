//! Unit tests for the terrain LOD morph ABI, ladder correspondence and budgets.
//!
//! Invariants under test:
//!
//! * the morph vertex is exactly the documented 64-byte / 16-word ABI, with no
//!   guessed stride and no implicit padding, and the record is 16 bytes;
//! * the kernel type-checks and validates without a device, so a shader break
//!   fails in CI on a machine without a GPU;
//! * the weight crosses the ABI as `level`/`delta` and is bit-identical to the
//!   CPU ladder's `level as f32 / delta as f32`, and the in-segment parameter is
//!   an exact `Q0.32` encoding of `r / 2^delta`;
//! * the band's fine lattice, chord anchors and in-segment steps are the ones
//!   `DcMultiLevelTransition` uses, and the CPU mirror of the shader reproduces
//!   every ladder node of a real CPU sheet *bit for bit*;
//! * every budget, the ratio, the closure, the coordinate domain and the
//!   reserved words fail closed, and a rejected band leaves the batch unchanged.
//!
//! The CPU reference sheet is the shipped `DcMultiLevelTransition`, not a
//! reimplementation: the point of these tests is that the GPU rule and the CPU
//! rule are the same rule.

use prism_world_terrain::{
    DcFaceParam, DcMultiLevelLimits, DcMultiLevelSeam, DcMultiLevelTransition, DcTransitionRail,
    DcTransitionRailVertex, DC_MULTILEVEL_MAX_DELTA,
};

use super::{
    MorphBandShape, MorphLadderWeight, TerrainLodMorphBatch, TerrainLodMorphBudget,
    TerrainLodMorphError, TerrainLodMorphVertex, TERRAIN_LOD_MORPH_ENTRY,
    TERRAIN_LOD_MORPH_MAX_ABS_COORDINATE, TERRAIN_LOD_MORPH_MAX_DELTA, TERRAIN_LOD_MORPH_MAX_RATIO,
    TERRAIN_LOD_MORPH_PARAMS_BYTES, TERRAIN_LOD_MORPH_RECORD_BYTES, TERRAIN_LOD_MORPH_VERTEX_BYTES,
    TERRAIN_LOD_MORPH_VERTEX_WORDS, TERRAIN_LOD_MORPH_WGSL, TERRAIN_LOD_MORPH_WORKGROUP,
};

/// Generous budgets, tightened per test where a budget is the subject.
fn limits() -> DcMultiLevelLimits {
    DcMultiLevelLimits {
        max_delta: TERRAIN_LOD_MORPH_MAX_DELTA,
        max_vertices: 1 << 22,
        max_triangles: 1 << 22,
        max_work_units: 1 << 26,
        max_bytes: 1 << 28,
        max_abs_coordinate: 1.0e6,
    }
}

/// A rail vertex on the `z` axis with a `+y` normal.
fn straight_vertex(x: f32, z: f32, param: DcFaceParam) -> DcTransitionRailVertex {
    DcTransitionRailVertex {
        position: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        face_uv: param,
    }
}

/// Two open rails of `segments` coarse segments subdivided by `2^delta`.
///
/// Mirrors the CPU test fixtures: the coarse rail sits at `x = -0.25`, the fine
/// rail at `x = +0.25`, and both span `z` in `0..=segments`, so the strip is
/// planar and every position is a small exact binary fraction.
fn open_rails(segments: u32, delta: u32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let step = 1u32 << delta;
    let mut coarse = Vec::new();
    for k in 0..=segments {
        let vertex = straight_vertex(-0.25, k as f32, DcFaceParam::new(0, k * step));
        coarse.push(vertex.position);
    }
    let mut fine = Vec::new();
    for j in 0..=segments * step {
        let vertex = straight_vertex(0.25, j as f32 / step as f32, DcFaceParam::new(0, j));
        fine.push(vertex.position);
    }
    (coarse, fine)
}

/// The shipped CPU sheet for the same rails.
fn cpu_sheet(segments: u32, delta: u32) -> DcMultiLevelTransition {
    let step = 1u32 << delta;
    let mut coarse = Vec::new();
    for k in 0..=segments {
        coarse.push(straight_vertex(
            -0.25,
            k as f32,
            DcFaceParam::new(0, k * step),
        ));
    }
    let mut fine = Vec::new();
    for j in 0..=segments * step {
        fine.push(straight_vertex(
            0.25,
            j as f32 / step as f32,
            DcFaceParam::new(0, j),
        ));
    }
    let coarse = DcTransitionRail::open(coarse).expect("coarse rail");
    let fine = DcTransitionRail::open(fine).expect("fine rail");
    let seam = DcMultiLevelSeam::new(0, delta).expect("ladder seam");
    DcMultiLevelTransition::build(seam, &coarse, &fine, limits()).expect("cpu multilevel sheet")
}

/// The shader's arithmetic, repeated on the host with the same operand order.
fn shader_position(vertex: &TerrainLodMorphVertex) -> [f32; 3] {
    let local = vertex.local_parameter();
    let weight = vertex.weight().expect("admitted vertex").weight();
    let anchor = vertex.coarse_a();
    let end = vertex.coarse_b();
    let fine = vertex.fine();
    [0, 1, 2].map(|axis| {
        let chord = anchor[axis] + (end[axis] - anchor[axis]) * local;
        chord + (fine[axis] - chord) * weight
    })
}

/// Bit pattern of one axis, for exactness assertions.
fn bits(position: [f32; 3]) -> [u32; 3] {
    [0, 1, 2].map(|axis| position[axis].to_bits())
}

#[test]
fn vertex_and_record_abi_is_exact() {
    assert_eq!(
        core::mem::size_of::<TerrainLodMorphVertex>() as u64,
        TERRAIN_LOD_MORPH_VERTEX_BYTES
    );
    assert_eq!(
        core::mem::size_of::<TerrainLodMorphVertex>() / 4,
        TERRAIN_LOD_MORPH_VERTEX_WORDS
    );
    assert_eq!(
        core::mem::align_of::<TerrainLodMorphVertex>(),
        4,
        "the ABI is a flat 32-bit word grid, not a SIMD-aligned vertex"
    );
    assert_eq!(
        core::mem::offset_of!(TerrainLodMorphVertex, fine),
        0,
        "fine position owns the first slot"
    );
    assert_eq!(
        core::mem::offset_of!(TerrainLodMorphVertex, coarse_a),
        16,
        "chord start anchor follows one vec4 slot"
    );
    assert_eq!(
        core::mem::offset_of!(TerrainLodMorphVertex, coarse_b),
        32,
        "chord end anchor follows one vec4 slot"
    );
    assert_eq!(
        core::mem::offset_of!(TerrainLodMorphVertex, params),
        48,
        "the parameter slot is the fourth vec4"
    );
    assert_eq!(TERRAIN_LOD_MORPH_RECORD_BYTES, 16, "record is one vec4");
    assert_eq!(TERRAIN_LOD_MORPH_PARAMS_BYTES, 16, "dispatch is one vec4");
}

#[test]
fn kernel_source_validates_without_a_device() {
    let module = wgpu::naga::front::wgsl::parse_str(TERRAIN_LOD_MORPH_WGSL)
        .expect("terrain lod morph WGSL must parse");
    let mut validator = wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::empty(),
    );
    validator
        .validate(&module)
        .expect("terrain lod morph WGSL must validate");
}

#[test]
fn kernel_declares_the_documented_entry_and_workgroup() {
    assert!(TERRAIN_LOD_MORPH_WGSL.contains(TERRAIN_LOD_MORPH_ENTRY));
    let attribute = format!("@workgroup_size({TERRAIN_LOD_MORPH_WORKGROUP})");
    assert!(
        TERRAIN_LOD_MORPH_WGSL.contains(&attribute),
        "kernel must declare {attribute}"
    );
    assert!(
        !TERRAIN_LOD_MORPH_WGSL.contains("fma("),
        "the kernel must keep the two explicit lerp steps"
    );
}

#[test]
fn max_delta_mirrors_the_cpu_ladder_limit() {
    assert_eq!(TERRAIN_LOD_MORPH_MAX_DELTA, DC_MULTILEVEL_MAX_DELTA);
    assert_eq!(TERRAIN_LOD_MORPH_MAX_RATIO, 1 << DC_MULTILEVEL_MAX_DELTA);
}

#[test]
fn weight_is_bit_identical_to_the_cpu_division() {
    for delta in 1..=TERRAIN_LOD_MORPH_MAX_DELTA {
        for level in 0..=delta {
            let weight = MorphLadderWeight::new(level, delta).expect("ladder node");
            let cpu = level as f32 / delta as f32;
            assert_eq!(
                weight.weight().to_bits(),
                cpu.to_bits(),
                "level {level} of delta {delta} must divide exactly like the CPU ladder"
            );
            assert_eq!(weight.ratio(), 1 << delta);
            assert_eq!(weight.is_collapsed(), level == 0);
            assert_eq!(weight.is_fine(), level == delta);
        }
    }
}

#[test]
fn ladder_node_rejects_out_of_contract_deltas() {
    assert_eq!(
        MorphLadderWeight::new(0, 0),
        Err(TerrainLodMorphError::DeltaZero)
    );
    assert_eq!(
        MorphLadderWeight::new(0, TERRAIN_LOD_MORPH_MAX_DELTA + 1),
        Err(TerrainLodMorphError::DeltaTooLarge {
            delta: TERRAIN_LOD_MORPH_MAX_DELTA + 1,
            limit: TERRAIN_LOD_MORPH_MAX_DELTA,
        })
    );
    assert_eq!(
        MorphLadderWeight::new(3, 2),
        Err(TerrainLodMorphError::LevelExceedsDelta { level: 3, delta: 2 })
    );
}

#[test]
fn ratio_must_be_a_power_of_two() {
    for ratio in [0u32, 1, 3, 5, 6, 7, 12, 255] {
        assert_eq!(
            MorphLadderWeight::from_ratio(0, ratio),
            Err(TerrainLodMorphError::RatioNotPowerOfTwo { ratio }),
            "ratio {ratio} is not a 2:1 subdivision"
        );
    }
    assert_eq!(
        MorphLadderWeight::from_ratio(0, 512),
        Err(TerrainLodMorphError::RatioTooLarge {
            ratio: 512,
            limit: TERRAIN_LOD_MORPH_MAX_RATIO,
        })
    );
    for delta in 1..=TERRAIN_LOD_MORPH_MAX_DELTA {
        let weight = MorphLadderWeight::from_ratio(0, 1 << delta).expect("power of two");
        assert_eq!(weight.delta(), delta);
        assert_eq!(weight.ratio(), 1 << delta);
    }
}

#[test]
fn local_step_quantisation_is_exact() {
    for delta in 1..=TERRAIN_LOD_MORPH_MAX_DELTA {
        let weight = MorphLadderWeight::new(0, delta).expect("ladder node");
        let ratio = weight.ratio();
        for step in 0..ratio {
            let vertex =
                TerrainLodMorphVertex::new([0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], step, weight)
                    .expect("admitted vertex");
            assert_eq!(vertex.local_q32(), step << (32 - delta));
            assert_eq!(vertex.local_step(), Some(step));
            let exact = step as f32 / ratio as f32;
            assert_eq!(
                vertex.local_parameter().to_bits(),
                exact.to_bits(),
                "step {step} of delta {delta} must decode to the exact binary fraction"
            );
        }
    }
}

#[test]
fn local_step_beyond_the_ratio_is_rejected() {
    let weight = MorphLadderWeight::new(0, 2).expect("ladder node");
    assert_eq!(
        TerrainLodMorphVertex::new([0.0; 3], [0.0; 3], [0.0; 3], 4, weight),
        Err(TerrainLodMorphError::LocalStepOutOfRange { step: 4, delta: 2 })
    );
}

#[test]
fn band_shape_matches_the_cpu_level_counts() {
    for delta in 1..=4u32 {
        let segments = 3usize;
        let weight = MorphLadderWeight::new(delta, delta).expect("fine node");
        let open = MorphBandShape::open(segments, weight).expect("open band");
        let closed = MorphBandShape::closed(segments, weight).expect("closed band");
        let sheet = cpu_sheet(segments as u32, delta);
        assert_eq!(
            open.fine_segments(),
            sheet.level_segments(delta).expect("level segments")
        );
        assert_eq!(
            open.vertices(),
            sheet.level_vertices(delta).expect("level vertices")
        );
        assert_eq!(closed.vertices(), open.vertices() - 1);
        assert_eq!(open.coarse_segments(), segments);
    }
    assert_eq!(
        MorphBandShape::open(0, MorphLadderWeight::new(0, 1).expect("node")),
        Err(TerrainLodMorphError::BandTooShort { vertices: 0 })
    );
}

#[test]
fn open_band_reproduces_the_cpu_lattice() {
    for delta in 1..=4u32 {
        let segments = 2u32;
        let (coarse, fine) = open_rails(segments, delta);
        let weight = MorphLadderWeight::new(delta, delta).expect("fine node");
        let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 16));
        let pushed = batch
            .push_band(&coarse, &fine, weight)
            .expect("band admitted");
        let ratio = weight.ratio() as usize;
        assert_eq!(pushed, batch.len());
        assert_eq!(pushed, fine.len());
        for (index, vertex) in batch.vertices().iter().enumerate() {
            let segment = index / ratio;
            let step = (index % ratio) as u32;
            assert_eq!(vertex.local_step(), Some(step), "lattice step of {index}");
            assert_eq!(vertex.weight(), Some(weight));
            assert_eq!(vertex.coarse_a(), coarse[segment], "anchor of {index}");
            assert_eq!(
                vertex.coarse_b(),
                coarse[(segment + 1).min(coarse.len() - 1)],
                "chord end of {index}"
            );
            assert_eq!(vertex.fine(), fine[index], "fine target of {index}");
        }
    }
}

#[test]
fn every_ladder_node_matches_the_cpu_sheet_bit_for_bit() {
    for delta in 1..=4u32 {
        let segments = 2u32;
        let (coarse, fine) = open_rails(segments, delta);
        let sheet = cpu_sheet(segments, delta);
        for level in 0..=delta {
            let weight = MorphLadderWeight::new(level, delta).expect("ladder node");
            let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 16));
            batch.push_band(&coarse, &fine, weight).expect("band");
            if level == 0 {
                // Level 0 is the collapsed chord, which the CPU sheet emits as
                // its coarse rail rather than as a generated ring.
                for (index, vertex) in batch.vertices().iter().enumerate() {
                    let ratio = weight.ratio() as usize;
                    let segment = index / ratio;
                    let local = (index % ratio) as f32 / ratio as f32;
                    let anchor = coarse[segment];
                    let end = coarse[(segment + 1).min(coarse.len() - 1)];
                    let expected =
                        [0, 1, 2].map(|axis| anchor[axis] + (end[axis] - anchor[axis]) * local);
                    assert_eq!(bits(shader_position(vertex)), bits(expected));
                }
                continue;
            }
            let offset = sheet.level_vertex_offset(level).expect("level offset");
            let count = sheet.level_vertices(level).expect("level vertices");
            assert!(
                count <= batch.len(),
                "the ladder ring {count} must fit the fine ring {}",
                batch.len()
            );
            assert_eq!(
                (count - 1) << (delta - level),
                batch.len() - 1,
                "the last level-{level} node lands on the last fine lattice slot"
            );
            for vertex_index in 0..count {
                let lattice = vertex_index << (delta - level);
                let expected = sheet.positions()[offset + vertex_index];
                assert_eq!(
                    bits(shader_position(&batch.vertices()[lattice])),
                    bits(expected),
                    "delta {delta} level {level} vertex {vertex_index} diverged from the CPU sheet"
                );
            }
        }
    }
}

#[test]
fn closed_band_wraps_the_last_segment() {
    let delta = 2u32;
    let weight = MorphLadderWeight::new(1, delta).expect("ladder node");
    let coarse = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
    ];
    let fine: Vec<[f32; 3]> = (0..16)
        .map(|index| [0.25, 0.0, index as f32 * 0.25])
        .collect();
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(64));
    let pushed = batch
        .push_closed_band(&coarse, &fine, weight)
        .expect("closed band admitted");
    assert_eq!(pushed, fine.len());
    let ratio = weight.ratio() as usize;
    assert_eq!(batch.vertices()[0].coarse_a(), coarse[0]);
    assert_eq!(batch.vertices()[ratio - 1].coarse_b(), coarse[1]);
    assert_eq!(
        batch.vertices()[3 * ratio].coarse_a(),
        coarse[3],
        "the last segment starts at the last anchor"
    );
    assert_eq!(
        batch.vertices()[4 * ratio - 1].coarse_b(),
        coarse[0],
        "the last segment wraps onto the first anchor"
    );
}

#[test]
fn subdivision_mismatch_is_rejected() {
    let (coarse, fine) = open_rails(2, 2);
    let weight = MorphLadderWeight::new(1, 2).expect("ladder node");
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(64));
    assert_eq!(
        batch.push_band(&coarse, &fine[..fine.len() - 1], weight),
        Err(TerrainLodMorphError::SubdivisionMismatch {
            required: fine.len(),
            actual: fine.len() - 1,
        })
    );
    assert_eq!(
        batch.push_band(&coarse[..1], &fine, weight),
        Err(TerrainLodMorphError::BandTooShort { vertices: 1 })
    );
    let short = vec![[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0]];
    assert_eq!(
        batch.push_closed_band(&short, &fine, weight),
        Err(TerrainLodMorphError::BandTooShort { vertices: 2 })
    );
}

#[test]
fn aliased_rails_are_rejected() {
    let (coarse, _) = open_rails(2, 2);
    let weight = MorphLadderWeight::new(1, 2).expect("ladder node");
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(64));
    assert_eq!(
        batch.push_band(&coarse, &coarse, weight),
        Err(TerrainLodMorphError::RailAliased)
    );
}

#[test]
fn coordinates_outside_the_exact_domain_are_rejected() {
    let weight = MorphLadderWeight::new(0, 1).expect("ladder node");
    assert_eq!(
        TerrainLodMorphVertex::new([f32::NAN, 0.0, 0.0], [0.0; 3], [0.0; 3], 0, weight),
        Err(TerrainLodMorphError::NonFiniteCoordinate { axis: 0 })
    );
    assert_eq!(
        TerrainLodMorphVertex::new(
            [0.0; 3],
            [0.0, TERRAIN_LOD_MORPH_MAX_ABS_COORDINATE * 2.0, 0.0],
            [0.0; 3],
            0,
            weight
        ),
        Err(TerrainLodMorphError::CoordinateOutOfRange { axis: 4 })
    );
    let (coarse, fine) = open_rails(2, 2);
    let band_weight = MorphLadderWeight::new(0, 2).expect("ladder node");
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(64));
    let mut poisoned = fine.clone();
    poisoned[3] = [f32::INFINITY, 0.0, 0.0];
    assert_eq!(
        batch.push_band(&coarse, &poisoned, band_weight),
        Err(TerrainLodMorphError::NonFiniteCoordinate { axis: 0 })
    );
    assert!(batch.is_empty(), "a rejected band must not stage anything");
}

#[test]
fn every_budget_fails_closed() {
    let weight = MorphLadderWeight::new(1, 2).expect("ladder node");
    let (coarse, fine) = open_rails(2, 2);
    let needed = fine.len();

    let mut tiny = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(needed - 1));
    assert_eq!(
        tiny.push_band(&coarse, &fine, weight),
        Err(TerrainLodMorphError::VertexLimitExceeded {
            required: needed,
            limit: needed - 1,
        })
    );

    let mut bytes = TerrainLodMorphBatch::new(TerrainLodMorphBudget {
        max_vertices: needed,
        max_vertex_bytes: (needed as u64 - 1) * TERRAIN_LOD_MORPH_VERTEX_BYTES,
        max_record_bytes: u64::MAX,
    });
    assert_eq!(
        bytes.push_band(&coarse, &fine, weight),
        Err(TerrainLodMorphError::VertexByteBudgetExceeded {
            required: needed as u64 * TERRAIN_LOD_MORPH_VERTEX_BYTES,
            limit: (needed as u64 - 1) * TERRAIN_LOD_MORPH_VERTEX_BYTES,
        })
    );

    let mut records = TerrainLodMorphBatch::new(TerrainLodMorphBudget {
        max_vertices: needed,
        max_vertex_bytes: u64::MAX,
        max_record_bytes: (needed as u64 - 1) * TERRAIN_LOD_MORPH_RECORD_BYTES,
    });
    assert_eq!(
        records.push_band(&coarse, &fine, weight),
        Err(TerrainLodMorphError::RecordByteBudgetExceeded {
            required: needed as u64 * TERRAIN_LOD_MORPH_RECORD_BYTES,
            limit: (needed as u64 - 1) * TERRAIN_LOD_MORPH_RECORD_BYTES,
        })
    );

    for batch in [&tiny, &bytes, &records] {
        assert!(
            batch.is_empty(),
            "a rejected budget must not stage anything"
        );
        assert_eq!(batch.bytes(), 0);
        assert_eq!(batch.record_bytes(), 0);
    }
}

#[test]
fn rejected_band_leaves_earlier_bands_intact() {
    let weight = MorphLadderWeight::new(1, 2).expect("ladder node");
    let (coarse, fine) = open_rails(1, 2);
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(fine.len()));
    assert_eq!(batch.push_band(&coarse, &fine, weight), Ok(fine.len()));
    let before = bytemuck::cast_slice::<TerrainLodMorphVertex, u8>(batch.vertices()).to_vec();
    assert_eq!(
        batch.push_band(&coarse, &fine, weight),
        Err(TerrainLodMorphError::VertexLimitExceeded {
            required: fine.len() * 2,
            limit: fine.len(),
        })
    );
    let after = bytemuck::cast_slice::<TerrainLodMorphVertex, u8>(batch.vertices());
    assert_eq!(before, after, "the admitted band must be byte-identical");
}

#[test]
fn decoded_vertices_revalidate_before_upload() {
    let weight = MorphLadderWeight::new(1, 2).expect("ladder node");
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(8));
    let mut reserved = TerrainLodMorphVertex::new([0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], 0, weight)
        .expect("admitted vertex");
    reserved.params[3] = 7;
    assert_eq!(
        batch.push(reserved),
        Err(TerrainLodMorphError::ReservedWordNotZero { word: 7 })
    );

    let mut padding = TerrainLodMorphVertex::new([0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], 0, weight)
        .expect("admitted vertex");
    padding.fine[3] = 1.0;
    assert_eq!(
        batch.push(padding),
        Err(TerrainLodMorphError::ReservedWordNotZero {
            word: 1.0f32.to_bits()
        })
    );

    let mut quantised = TerrainLodMorphVertex::new([0.0; 3], [0.0; 3], [1.0, 0.0, 0.0], 0, weight)
        .expect("admitted vertex");
    quantised.params[0] = 1;
    assert_eq!(
        batch.push(quantised),
        Err(TerrainLodMorphError::LocalQuantisationNotExact {
            local_q32: 1,
            delta: 2,
        })
    );
    assert!(batch.is_empty());
}

#[test]
fn batch_is_byte_identical_across_rebuilds() {
    let weight = MorphLadderWeight::new(2, 4).expect("ladder node");
    let (coarse, fine) = open_rails(3, 4);
    let mut first = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    let mut second = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    first.push_band(&coarse, &fine, weight).expect("band");
    second.push_band(&coarse, &fine, weight).expect("band");
    let left = bytemuck::cast_slice::<TerrainLodMorphVertex, u8>(first.vertices());
    let right = bytemuck::cast_slice::<TerrainLodMorphVertex, u8>(second.vertices());
    assert_eq!(left, right, "packing must be a pure function of the inputs");
}
