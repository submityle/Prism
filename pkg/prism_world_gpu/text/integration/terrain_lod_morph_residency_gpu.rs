//! Device-side evidence for morph band residency.
//!
//! These tests need a hardware adapter: they prove the claims a host-only test
//! cannot, namely that
//!
//! * re-inserting the same band neither grows the resident footprint nor moves
//!   the generation, and the device records are unchanged;
//! * evicting a band and inserting the same input again reproduces the record
//!   bytes bit for bit;
//! * the band-count and byte budgets reject the one-short case while leaving the
//!   already-resident device band readable and unchanged;
//! * the generation moves only when the records or the shape really change;
//! * an incremental upload of one band leaves a sibling band's records identical.
//!
//! Every test skips (with a message) when no hardware adapter is available, so
//! the suite stays runnable on a GPU-less machine.
#![cfg(feature = "terrain_scatter")]

use std::sync::mpsc;

use prism_world_gpu::{
    GpuContext, MorphLadderWeight, TerrainLodMorphBandKey, TerrainLodMorphBatch,
    TerrainLodMorphBudget, TerrainLodMorphCache, TerrainLodMorphChange,
    TerrainLodMorphRebuildReason, TerrainLodMorphResidencyBudget, TerrainLodMorphResidencyError,
    TERRAIN_LOD_MORPH_RECORD_BYTES,
};
use prism_world_terrain::{CubeFace, TileEdge, TileKey};

/// Coarse segments of the fixture band.
const SEGMENTS: u32 = 3;
/// Ladder depth of the fixture band.
const DELTA: u32 = 3;
/// Vertices of one open band at [`DELTA`].
const BAND_VERTICES: usize = (SEGMENTS as usize) * (1 << DELTA) + 1;
/// Vertices of one open band at `delta = DELTA - 1`.
const NARROW_VERTICES: usize = (SEGMENTS as usize) * (1 << (DELTA - 1)) + 1;
/// Total resident bytes of one band at [`BAND_VERTICES`].
const BAND_BYTES: u64 = (BAND_VERTICES as u64) * (64 + 16) + 16;

/// Returns a hardware context, or skips the test with a message.
fn gpu_or_skip(name: &str) -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Ok(Some(context)) => {
            assert!(
                context.evidence().is_hardware(),
                "{name}: headless context is not a hardware adapter"
            );
            eprintln!(
                "[terrain-lod-morph-residency-gpu] {name}: {:?}",
                context.evidence()
            );
            Some(context)
        }
        Ok(None) => {
            eprintln!("[terrain-lod-morph-residency-gpu] {name}: skipped, no adapter");
            None
        }
        Err(error) => panic!("{name}: headless context failed: {error}"),
    }
}

/// The face owner shared by the fixtures.
fn owner() -> TileKey {
    TileKey::new(CubeFace::PositiveZ, 2, 1, 1).expect("tile address")
}

/// A residency key on the fixture owner.
fn key(edge: TileEdge) -> TerrainLodMorphBandKey {
    TerrainLodMorphBandKey::new(owner(), edge)
}

/// Two open rails of `segments` coarse segments subdivided by `2^delta`.
fn rails(delta: u32, coarse_x: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
    let step = 1u32 << delta;
    let coarse = (0..=SEGMENTS).map(|k| [coarse_x, 0.0, k as f32]).collect();
    let mut fine = Vec::new();
    for j in 0..=SEGMENTS * step {
        fine.push([0.25, 0.0, j as f32 / step as f32]);
    }
    (coarse, fine)
}

/// A band at one ladder node of the fixture rails.
fn band(delta: u32, level: u32, coarse_x: f32) -> TerrainLodMorphBatch {
    let (coarse, fine) = rails(delta, coarse_x);
    let weight = MorphLadderWeight::new(level, delta).expect("ladder node");
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    batch
        .push_band(&coarse, &fine, weight)
        .expect("band admitted");
    batch
}

/// The default fixture band.
fn fixture() -> TerrainLodMorphBatch {
    band(DELTA, DELTA, -0.25)
}

/// A residency budget with room for several fixture bands.
fn generous() -> TerrainLodMorphResidencyBudget {
    TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8)
}

/// Builds a cache on `budget`, panicking like the rest of the suite.
fn cache_at(context: &GpuContext, budget: TerrainLodMorphResidencyBudget) -> TerrainLodMorphCache {
    TerrainLodMorphCache::new(context, budget).expect("cache created")
}

/// Dispatches one band's morph shader and reads its records back as rows.
///
/// Each row is `[x, y, z, weight]` taken straight from the record bit patterns,
/// so a re-read after another mutation proves byte identity and not merely
/// approximate equality.
fn read_records(
    context: &GpuContext,
    cache: &TerrainLodMorphCache,
    key: TerrainLodMorphBandKey,
) -> Vec<[u32; 4]> {
    let band = cache.band(key).expect("resident band");
    let records = band.vertex_count() as u64 * TERRAIN_LOD_MORPH_RECORD_BYTES;
    let staging = context.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain lod morph residency readback"),
        size: records,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = context.device().create_command_encoder(&Default::default());
    let bytes = cache
        .encode_readback(key, &mut encoder, &staging, 0)
        .expect("readback encoded");
    assert_eq!(bytes, records);
    context.queue().submit([encoder.finish()]);

    let (sender, receiver) = mpsc::channel();
    staging.map_async(wgpu::MapMode::Read, .., move |result| {
        let _ = sender.send(result);
    });
    context.wait();
    receiver
        .recv()
        .expect("map callback dropped")
        .expect("readback mapped");
    let data = staging.get_mapped_range(..).expect("mapped range").to_vec();
    staging.unmap();

    let words: Vec<u32> = bytemuck::cast_slice::<u8, u32>(&data).to_vec();
    assert_eq!(words.len() as u64, records / 4);
    words
        .chunks_exact(4)
        .map(|word| [word[0], word[1], word[2], word[3]])
        .collect()
}

#[test]
fn reinserting_the_same_band_is_byte_and_generation_stable() {
    let name = "reinserting_the_same_band_is_byte_and_generation_stable";
    let Some(context) = gpu_or_skip(name) else {
        return;
    };
    let mut cache = cache_at(&context, generous());
    let band = fixture();

    let first = cache
        .insert(key(TileEdge::North), 7, &band)
        .expect("first insert");
    assert_eq!(first, TerrainLodMorphChange::Inserted);
    assert_eq!(cache.resident_bytes(), BAND_BYTES);
    assert_eq!(cache.generation(), 1);
    let records = read_records(&context, &cache, key(TileEdge::North));
    assert_eq!(records.len(), BAND_VERTICES);

    for _ in 0..3 {
        let repeat = cache
            .insert(key(TileEdge::North), 7, &band)
            .expect("repeat insert");
        assert_eq!(repeat, TerrainLodMorphChange::Unchanged);
        assert!(!repeat.needs_allocation());
        assert_eq!(cache.band_count(), 1);
        assert_eq!(cache.resident_bytes(), BAND_BYTES);
        assert_eq!(cache.generation(), 1);
        assert_eq!(
            read_records(&context, &cache, key(TileEdge::North)),
            records
        );
    }
}

#[test]
fn eviction_and_reinsert_reproduces_the_identical_records() {
    let name = "eviction_and_reinsert_reproduces_the_identical_records";
    let Some(context) = gpu_or_skip(name) else {
        return;
    };
    let mut cache = cache_at(&context, generous());
    let band = fixture();
    let key = key(TileEdge::North);

    cache.insert(key, 7, &band).expect("first insert");
    let first = read_records(&context, &cache, key);

    let released = cache.remove(key).expect("band evicted");
    assert_eq!(released.bytes, BAND_BYTES);
    assert!(!cache.contains(key));
    assert_eq!(cache.resident_bytes(), 0);
    assert!(cache.band(key).is_none());
    assert_eq!(cache.generation(), 2);

    cache.insert(key, 7, &band).expect("reinsert");
    assert_eq!(cache.generation(), 3);
    assert_eq!(read_records(&context, &cache, key), first);
}

#[test]
fn band_count_budget_minus_one_rejects_and_preserves_the_device_band() {
    let name = "band_count_budget_minus_one_rejects_and_preserves_the_device_band";
    let Some(context) = gpu_or_skip(name) else {
        return;
    };
    let mut cache = cache_at(
        &context,
        TerrainLodMorphResidencyBudget {
            max_bands: 1,
            ..generous()
        },
    );
    cache
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    let records = read_records(&context, &cache, key(TileEdge::North));

    let error = cache
        .insert(key(TileEdge::East), 7, &fixture())
        .expect_err("band limit");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::BandLimitExceeded {
            required: 2,
            limit: 1,
        }
    );
    assert_eq!(cache.band_count(), 1);
    assert_eq!(cache.generation(), 1);
    assert!(cache.band(key(TileEdge::East)).is_none());
    assert_eq!(
        read_records(&context, &cache, key(TileEdge::North)),
        records
    );
}

#[test]
fn byte_budget_minus_one_rejects_and_preserves_the_device_band() {
    let name = "byte_budget_minus_one_rejects_and_preserves_the_device_band";
    let Some(context) = gpu_or_skip(name) else {
        return;
    };
    let narrow = band(DELTA - 1, DELTA - 1, -0.25);
    let narrow_bytes = NARROW_VERTICES as u64 * (64 + 16) + 16;
    let wide_bytes = BAND_BYTES;
    let mut cache = cache_at(
        &context,
        TerrainLodMorphResidencyBudget {
            max_bytes: wide_bytes + narrow_bytes - 1,
            ..generous()
        },
    );
    cache
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    let records = read_records(&context, &cache, key(TileEdge::North));

    let error = cache
        .insert(key(TileEdge::East), 7, &narrow)
        .expect_err("one byte short");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::ByteBudgetExceeded {
            required: wide_bytes + narrow_bytes,
            limit: wide_bytes + narrow_bytes - 1,
        }
    );
    assert_eq!(cache.resident_bytes(), wide_bytes);
    assert_eq!(cache.generation(), 1);
    assert!(cache.band(key(TileEdge::East)).is_none());
    assert_eq!(
        read_records(&context, &cache, key(TileEdge::North)),
        records
    );
}

#[test]
fn generation_bumps_only_when_the_records_or_the_shape_change() {
    let name = "generation_bumps_only_when_the_records_or_the_shape_change";
    let Some(context) = gpu_or_skip(name) else {
        return;
    };
    let mut cache = cache_at(&context, generous());
    let key = key(TileEdge::North);
    // A weight below one keeps the coarse rail in the morphed position, so a
    // coarse-only geometry change is observable in the records.
    let balanced = band(DELTA, 1, -0.25);
    cache.insert(key, 7, &balanced).expect("first insert");
    let inserted = read_records(&context, &cache, key);

    // Same content: no bump and no device work.
    let unchanged = cache
        .upload_band(key, 7, &band(DELTA, 1, -0.25))
        .expect("identical upload");
    assert_eq!(unchanged, TerrainLodMorphChange::Unchanged);
    assert_eq!(cache.generation(), 1);
    assert_eq!(read_records(&context, &cache, key), inserted);

    // Real geometry change: bump, and the records must actually move.
    let moved = cache
        .upload_band(key, 7, &band(DELTA, 1, -0.75))
        .expect("geometry upload");
    assert_eq!(
        moved,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::GeometryChanged)
    );
    assert_eq!(cache.generation(), 2);
    let moved_records = read_records(&context, &cache, key);
    assert_eq!(moved_records.len(), BAND_VERTICES);
    assert_ne!(moved_records, inserted);

    // Shape change: bump, reallocate, and the record count follows the band.
    let narrowed = cache
        .insert(key, 7, &band(DELTA - 1, DELTA - 1, -0.25))
        .expect("shape rebuild");
    assert_eq!(
        narrowed,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::ShapeChanged)
    );
    assert!(narrowed.needs_allocation());
    assert_eq!(cache.generation(), 3);
    assert_eq!(
        cache.resident_bytes(),
        NARROW_VERTICES as u64 * (64 + 16) + 16
    );
    assert_eq!(read_records(&context, &cache, key).len(), NARROW_VERTICES);
}

#[test]
fn incremental_upload_leaves_the_sibling_band_bit_identical() {
    let name = "incremental_upload_leaves_the_sibling_band_bit_identical";
    let Some(context) = gpu_or_skip(name) else {
        return;
    };
    let mut cache = cache_at(&context, generous());
    let north = key(TileEdge::North);
    let east = key(TileEdge::East);
    cache
        .insert(north, 7, &band(DELTA, 1, -0.25))
        .expect("north insert");
    cache
        .insert(east, 7, &band(DELTA, 1, -0.25))
        .expect("east insert");
    assert_eq!(cache.resident_bytes(), BAND_BYTES * 2);
    let east_records = read_records(&context, &cache, east);
    assert_eq!(read_records(&context, &cache, north), east_records);

    let change = cache
        .upload_band(north, 7, &band(DELTA, 1, -0.75))
        .expect("north upload");
    assert_eq!(
        change,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::GeometryChanged)
    );
    assert_eq!(cache.generation(), 3);

    // The uploaded band moved, the sibling's records and the resident
    // footprint did not.
    assert_ne!(read_records(&context, &cache, north), east_records);
    assert_eq!(read_records(&context, &cache, east), east_records);
    assert_eq!(cache.resident_bytes(), BAND_BYTES * 2);
    assert_eq!(cache.band_count(), 2);
}
