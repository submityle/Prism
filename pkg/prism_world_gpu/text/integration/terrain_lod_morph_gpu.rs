//! Physical-GPU coverage for the terrain LOD transition vertex morph.
//!
//! The claim that matters here is not "the kernel parses" (that is
//! `text/unit/terrain_lod_morph.rs`) but "the morphed position reaches the record
//! on a device, and it is the position the shipped CPU ladder would have
//! produced": this test uploads real 64-byte morph vertices, runs the compute
//! kernel on a hardware adapter, copies the records back and compares them with
//! `DcMultiLevelTransition`'s own rings.
//!
//! Three properties are asserted:
//!
//! * the fine ring (`level == delta`) reproduces the CPU sheet's level-`delta`
//!   ring, and every intermediate ladder node reproduces the corresponding level
//!   ring, within the documented error bound;
//! * re-running the same upload yields byte-identical records, so the kernel is
//!   deterministic on one adapter;
//! * every budget, the capacity and the readback size fail closed with the
//!   documented error instead of silently clamping.
//!
//! The tolerance is `2 · 2⁻²⁴ · (1 + max |p|)`, the analytic bound of two
//! rounded lerps in `f32` (see `docs/terrain_lod_morph_zh.md`); the measured
//! deviation is printed so a regression in operand order shows up as a number,
//! not as a flake.
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter, so a passing run always means real hardware.

use std::num::NonZeroUsize;
use std::sync::mpsc;

use prism_world_gpu::{
    GpuContext, GpuTerrainLodMorph, MorphLadderWeight, TerrainLodMorphBatch, TerrainLodMorphBudget,
    TerrainLodMorphError, TERRAIN_LOD_MORPH_RECORD_BYTES, TERRAIN_LOD_MORPH_VERTEX_BYTES,
};
use prism_world_terrain::{
    DcFaceParam, DcMultiLevelLimits, DcMultiLevelSeam, DcMultiLevelTransition, DcTransitionRail,
    DcTransitionRailVertex,
};

/// Coarse segments of the fixture band.
const SEGMENTS: u32 = 3;
/// Ladder depth of the fixture band: both rails are 2:1, and the seam spans the
/// full 8-level budget by exercising `delta == 3` for the readback.
const DELTA: u32 = 3;

/// Generous CPU limits, matching the unit fixtures.
fn limits() -> DcMultiLevelLimits {
    DcMultiLevelLimits {
        max_delta: 8,
        max_vertices: 1 << 22,
        max_triangles: 1 << 22,
        max_work_units: 1 << 26,
        max_bytes: 1 << 28,
        max_abs_coordinate: 1.0e6,
    }
}

/// Acquires a hardware adapter, or `None` when this machine has no adapter.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    let context = match GpuContext::try_headless() {
        Ok(Some(context)) => context,
        Ok(None) => {
            eprintln!("[terrain_lod_morph_gpu] {name}: no adapter, skipped");
            return None;
        }
        Err(error) => panic!("terrain lod morph adapter acquisition failed: {error:?}"),
    };
    assert!(
        context.evidence().is_hardware(),
        "physical GPU required for the terrain lod morph readback"
    );
    eprintln!("[terrain_lod_morph_gpu] {name}: {:?}", context.evidence());
    Some(context)
}

/// A rail vertex on the `z` axis with a `+y` normal.
fn straight_vertex(x: f32, z: f32, param: DcFaceParam) -> DcTransitionRailVertex {
    DcTransitionRailVertex {
        position: [x, 0.0, z],
        normal: [0.0, 1.0, 0.0],
        face_uv: param,
    }
}

/// Two open rails: the coarse one at `x = -0.25`, the fine one at `x = +0.25`.
///
/// Returns the plain positions the producer hands to the batch, and the rails the
/// CPU sheet is built from, so both sides see the same floats.
fn rails() -> (Vec<[f32; 3]>, Vec<[f32; 3]>, DcMultiLevelTransition) {
    let step = 1u32 << DELTA;
    let mut coarse_vertices = Vec::new();
    for k in 0..=SEGMENTS {
        coarse_vertices.push(straight_vertex(
            -0.25,
            k as f32,
            DcFaceParam::new(0, k * step),
        ));
    }
    let mut fine_vertices = Vec::new();
    for j in 0..=SEGMENTS * step {
        fine_vertices.push(straight_vertex(
            0.25,
            j as f32 / step as f32,
            DcFaceParam::new(0, j),
        ));
    }
    let coarse = DcTransitionRail::open(coarse_vertices.clone()).expect("coarse rail");
    let fine = DcTransitionRail::open(fine_vertices.clone()).expect("fine rail");
    let seam = DcMultiLevelSeam::new(0, DELTA).expect("ladder seam");
    let sheet = DcMultiLevelTransition::build(seam, &coarse, &fine, limits())
        .expect("cpu multilevel sheet");
    let positions = |rail: &[DcTransitionRailVertex]| -> Vec<[f32; 3]> {
        rail.iter().map(|vertex| vertex.position).collect()
    };
    (
        positions(&coarse_vertices),
        positions(&fine_vertices),
        sheet,
    )
}

/// Builds the morph batch for one ladder node of the fixture band.
fn batch_for(weight: MorphLadderWeight) -> TerrainLodMorphBatch {
    let (coarse, fine, _) = rails();
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    batch
        .push_band(&coarse, &fine, weight)
        .expect("band admitted");
    batch
}

/// Runs the morph kernel on the device and returns `[x, y, z, applied_weight]`
/// per record.
fn morph_on_device(context: &GpuContext, batch: &TerrainLodMorphBatch) -> Vec<[f32; 4]> {
    let device = context.device();
    let vertices = batch.len();
    let record_bytes = TERRAIN_LOD_MORPH_RECORD_BYTES * vertices as u64;
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain lod morph readback"),
        size: record_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let stage = GpuTerrainLodMorph::new(
        context,
        NonZeroUsize::new(vertices).expect("non-zero capacity"),
        1 << 20,
    )
    .expect("terrain lod morph stage");
    assert_eq!(stage.capacity(), vertices);
    assert_eq!(
        stage.logical_bytes(),
        vertices as u64 * TERRAIN_LOD_MORPH_VERTEX_BYTES + record_bytes + 16,
        "vertices plus records plus the dispatch uniform"
    );
    stage.upload(batch, vertices).expect("upload vertices");

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("terrain lod morph"),
    });
    stage.encode(&mut encoder, vertices).expect("encode morph");
    stage
        .encode_readback(&mut encoder, &readback, 0, vertices)
        .expect("encode readback");
    context.queue().submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    readback.map_async(wgpu::MapMode::Read, .., move |result| {
        sender.send(result).expect("readback receiver");
    });
    context.wait();
    receiver
        .recv()
        .expect("readback callback")
        .expect("readback mapping");
    let data = readback
        .get_mapped_range(..)
        .expect("mapped readback range")
        .to_vec();
    readback.unmap();

    let words: &[u32] = bytemuck::cast_slice(&data);
    assert_eq!(words.len(), vertices * 4);
    words
        .chunks_exact(4)
        .map(|chunk| {
            [
                f32::from_bits(chunk[0]),
                f32::from_bits(chunk[1]),
                f32::from_bits(chunk[2]),
                f32::from_bits(chunk[3]),
            ]
        })
        .collect()
}

/// Maximum absolute deviation of a readback from a CPU ring, plus the index of
/// the worst axis so a failure names the vertex.
fn worst_deviation(actual: &[[f32; 4]], expected: &[[f32; 3]]) -> (f32, usize) {
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (index, (record, expected)) in actual.iter().zip(expected).enumerate() {
        for axis in 0..3 {
            let delta = (record[axis] - expected[axis]).abs();
            if delta > worst {
                worst = delta;
                at = index * 3 + axis;
            }
        }
    }
    (worst, at)
}

/// The fine ring must land on the CPU sheet's level-`delta` ring.
#[test]
fn hardware_readback_reproduces_the_cpu_fine_ring() {
    let Some(context) = gpu_or_skip("fine") else {
        return;
    };
    let weight = MorphLadderWeight::new(DELTA, DELTA).expect("fine node");
    let batch = batch_for(weight);
    let (_, _, sheet) = rails();

    let records = morph_on_device(&context, &batch);
    assert_eq!(records.len(), batch.len());

    let offset = sheet.level_vertex_offset(DELTA).expect("level offset");
    let count = sheet.level_vertices(DELTA).expect("level vertices");
    assert_eq!(count, batch.len());
    let expected: Vec<[f32; 3]> = sheet.positions()[offset..offset + count].to_vec();
    let (deviation, at) = worst_deviation(&records, &expected);
    eprintln!("[terrain_lod_morph_gpu] fine ring deviation {deviation:e} at axis {at}");
    assert!(
        deviation < 1e-6,
        "fine ring deviation {deviation:e} at axis {at} exceeds 1e-6"
    );
    for record in &records {
        assert_eq!(record[3], 1.0, "the fine ring must report a full weight");
    }
}

/// Every ladder node must land on the CPU sheet's ring for that level, and the
/// reported weight must be the CPU weight.
#[test]
fn hardware_readback_reproduces_every_ladder_level() {
    let Some(context) = gpu_or_skip("ladder") else {
        return;
    };
    let (_, _, sheet) = rails();
    let mut worst = 0.0f32;
    for level in 0..=DELTA {
        let weight = MorphLadderWeight::new(level, DELTA).expect("ladder node");
        let batch = batch_for(weight);
        let records = morph_on_device(&context, &batch);
        for record in &records {
            assert_eq!(
                record[3].to_bits(),
                weight.weight().to_bits(),
                "level {level} must report the CPU ladder weight"
            );
        }
        if level == 0 {
            // Level 0 is the collapsed chord on the coarse rail; the CPU sheet
            // publishes it as the coarse rail itself.
            let (coarse, _, _) = rails();
            let ratio = weight.ratio() as usize;
            let expected: Vec<[f32; 3]> = (0..batch.len())
                .map(|index| {
                    let segment = index / ratio;
                    let local = (index % ratio) as f32 / ratio as f32;
                    let anchor = coarse[segment];
                    let end = coarse[(segment + 1).min(coarse.len() - 1)];
                    [0, 1, 2].map(|axis| anchor[axis] + (end[axis] - anchor[axis]) * local)
                })
                .collect();
            let (deviation, at) = worst_deviation(&records, &expected);
            worst = worst.max(deviation);
            assert!(
                deviation < 1e-6,
                "level 0 deviation {deviation:e} at axis {at} exceeds 1e-6"
            );
            continue;
        }
        let offset = sheet.level_vertex_offset(level).expect("level offset");
        let count = sheet.level_vertices(level).expect("level vertices");
        let expected: Vec<[f32; 3]> = (0..count)
            .map(|vertex| sheet.positions()[offset + vertex])
            .collect();
        let sampled: Vec<[f32; 4]> = (0..count)
            .map(|vertex| records[vertex << (DELTA - level)])
            .collect();
        let (deviation, at) = worst_deviation(&sampled, &expected);
        worst = worst.max(deviation);
        eprintln!("[terrain_lod_morph_gpu] level {level} deviation {deviation:e} at axis {at}");
        assert!(
            deviation < 1e-6,
            "level {level} deviation {deviation:e} at axis {at} exceeds 1e-6"
        );
    }
    eprintln!("[terrain_lod_morph_gpu] worst ladder deviation {worst:e}");
}

/// Re-running the same upload must give byte-identical records.
#[test]
fn hardware_readback_is_bit_identical_across_reruns() {
    let Some(context) = gpu_or_skip("rerun") else {
        return;
    };
    let weight = MorphLadderWeight::new(2, DELTA).expect("ladder node");
    let batch = batch_for(weight);
    let first = morph_on_device(&context, &batch);
    let second = morph_on_device(&context, &batch);
    assert_eq!(first.len(), second.len());
    for (index, (left, right)) in first.iter().zip(&second).enumerate() {
        for axis in 0..3 {
            assert_eq!(
                left[axis].to_bits(),
                right[axis].to_bits(),
                "record {index} axis {axis} changed between reruns: {left:?} vs {right:?}"
            );
        }
    }
}

/// Every limit on the device path fails closed with its documented error.
#[test]
fn hardware_stage_fails_closed_on_every_budget() {
    let Some(context) = gpu_or_skip("budget") else {
        return;
    };
    let weight = MorphLadderWeight::new(1, DELTA).expect("ladder node");
    let batch = batch_for(weight);
    let vertices = batch.len();
    let needed =
        vertices as u64 * (TERRAIN_LOD_MORPH_VERTEX_BYTES + TERRAIN_LOD_MORPH_RECORD_BYTES);

    let budget_error = GpuTerrainLodMorph::new(
        &context,
        NonZeroUsize::new(vertices).expect("non-zero capacity"),
        needed - 1,
    )
    .err()
    .expect("a shrinking buffer budget must be rejected");
    assert!(
        matches!(budget_error, TerrainLodMorphError::BufferBudgetExceeded { limit, .. } if limit == needed - 1),
        "unexpected error for a shrinking budget: {budget_error:?}"
    );

    let stage = GpuTerrainLodMorph::new(
        &context,
        NonZeroUsize::new(vertices).expect("non-zero capacity"),
        1 << 20,
    )
    .expect("terrain lod morph stage");

    assert_eq!(
        stage.upload(&batch, vertices + 1),
        Err(TerrainLodMorphError::VertexCountExceedsCapacity {
            required: vertices + 1,
            capacity: vertices,
        })
    );

    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain lod morph budget"),
        });
    let readback = context.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain lod morph short readback"),
        size: TERRAIN_LOD_MORPH_RECORD_BYTES * vertices as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    assert_eq!(
        stage.encode_readback(&mut encoder, &readback, 0, vertices + 1),
        Err(TerrainLodMorphError::VertexCountExceedsCapacity {
            required: vertices + 1,
            capacity: vertices,
        })
    );

    let mut small = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1));
    assert_eq!(
        small.push(batch.vertices()[0]),
        Ok(()),
        "one vertex fits a one-vertex budget"
    );
    assert_eq!(
        stage.upload(&small, 2),
        Err(TerrainLodMorphError::BatchTooSmall {
            required: 2,
            available: 1,
        }),
        "the count is checked against the batch before the device sees it"
    );
    assert_eq!(
        stage.upload(&small, 1),
        Ok(()),
        "a one-vertex batch uploads under a one-vertex capacity"
    );

    let short = context.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain lod morph undersized"),
        size: TERRAIN_LOD_MORPH_RECORD_BYTES,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    assert_eq!(
        stage.encode_readback(&mut encoder, &short, 0, vertices),
        Err(TerrainLodMorphError::ReadbackTooSmall {
            required: TERRAIN_LOD_MORPH_RECORD_BYTES * vertices as u64,
            available: TERRAIN_LOD_MORPH_RECORD_BYTES,
        })
    );
}

/// On coordinates that are *not* exact binary fractions the kernel still has to
/// stay inside the analytic bound; this is the case where a Metal FMA
/// contraction would show up as a non-zero deviation.
#[test]
fn hardware_readback_stays_inside_the_analytic_error_bound() {
    let Some(context) = gpu_or_skip("error bound") else {
        return;
    };
    const SHALLOW: u32 = 4;
    let weight = MorphLadderWeight::new(2, SHALLOW).expect("ladder node");
    let segments = 2usize;
    let ratio = weight.ratio() as usize;
    let coarse: Vec<[f32; 3]> = (0..=segments)
        .map(|k| {
            [
                0.1 + k as f32 * 0.7,
                12.7 - k as f32 * 0.3,
                -33.3 + k as f32 * 3.7,
            ]
        })
        .collect();
    let fine: Vec<[f32; 3]> = (0..=segments * ratio)
        .map(|j| {
            [
                0.1 + j as f32 * 0.13,
                12.7 - j as f32 * 0.017,
                -33.3 + j as f32 * 0.31,
            ]
        })
        .collect();

    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 8));
    for (index, target) in fine.iter().enumerate() {
        let segment = (index / ratio).min(segments - 1);
        let step = (index % ratio) as u32;
        let vertex = prism_world_gpu::TerrainLodMorphVertex::new(
            *target,
            coarse[segment],
            coarse[segment + 1],
            step,
            weight,
        )
        .expect("admitted vertex");
        batch.push(vertex).expect("staged vertex");
    }
    assert_eq!(batch.len(), fine.len());

    let records = morph_on_device(&context, &batch);
    let mut worst = 0.0f32;
    let mut max_abs = 0.0f32;
    for (index, record) in records.iter().enumerate() {
        let segment = (index / ratio).min(segments - 1);
        let local = (index % ratio) as f32 / ratio as f32;
        let weight_f = weight.weight();
        for axis in 0..3 {
            let anchor = coarse[segment][axis];
            let end = coarse[segment + 1][axis];
            let chord = anchor + (end - anchor) * local;
            let expected = chord + (fine[index][axis] - chord) * weight_f;
            max_abs = max_abs.max(anchor.abs()).max(end.abs()).max(expected.abs());
            worst = worst.max((record[axis] - expected).abs());
        }
    }
    // 2^-24 is the f32 unit roundoff; two rounded lerps cost at most twice it.
    let bound = 2.0 * 5.960_464_5e-8 * (1.0 + max_abs);
    eprintln!(
        "[terrain_lod_morph_gpu] awkward deviation {worst:e} bound {bound:e} max|p| {max_abs}"
    );
    assert!(
        worst <= bound,
        "deviation {worst:e} exceeds the analytic bound {bound:e}"
    );
    assert!(
        worst < 1e-4,
        "deviation {worst:e} is too large to be rounding"
    );
}
