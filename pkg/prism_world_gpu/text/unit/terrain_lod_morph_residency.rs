//! Host-side tests for morph band residency: identity, incremental rebuild,
//! accounting and fail-closed admission.
//!
//! The invariants under test are the ones a GPU cache cannot check cheaply:
//!
//! * the key is the face owner plus the edge, so a LOD or weight change rebuilds
//!   the same entry instead of adding a second one;
//! * an identical re-insert is a no-op: no byte growth, no generation bump;
//! * a rebuild reallocates only when the vertex count changes, and the released
//!   bytes plus the new bytes always equal the resident total;
//! * every limit — band count, one band's vertices and bytes, resident vertices
//!   and bytes — rejects *before* the resident set, the byte counters or the
//!   generation move, including the one-byte-short case;
//! * evicting a band and inserting the same input again restores the identical
//!   vertex bytes, which is the host mirror of the device readback claim.
//!
//! These tests need no adapter, so they run on a machine without a GPU; the
//! device bit-identity claim is in
//! `text/integration/terrain_lod_morph_residency_gpu.rs`.

use super::{
    TerrainLodMorphBandKey, TerrainLodMorphChange, TerrainLodMorphRebuildReason,
    TerrainLodMorphResidency, TerrainLodMorphResidencyBudget, TerrainLodMorphResidencyError,
};
use crate::terrain_lod_morph::{
    MorphLadderWeight, TerrainLodMorphBatch, TerrainLodMorphBudget, TerrainLodMorphVertex,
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
/// Bytes of one band at [`BAND_VERTICES`].
const BAND_BYTES: u64 = (BAND_VERTICES as u64) * (64 + 16) + 16;
/// Bytes of one band at [`NARROW_VERTICES`].
const NARROW_BYTES: u64 = (NARROW_VERTICES as u64) * (64 + 16) + 16;

/// Budget that admits several fixture bands with room to spare.
fn generous() -> TerrainLodMorphResidencyBudget {
    TerrainLodMorphResidencyBudget::for_vertices(1 << 12, 8)
}

/// The face owner shared by most fixtures.
fn owner() -> TileKey {
    TileKey::new(CubeFace::PositiveZ, 2, 1, 1).expect("tile address")
}

/// A residency key on the fixture owner.
fn key(edge: TileEdge) -> TerrainLodMorphBandKey {
    TerrainLodMorphBandKey::new(owner(), edge)
}

/// Two open rails of `segments` coarse segments subdivided by `2^delta`.
///
/// The coarse rail sits at `coarse_x`, the fine rail at `x = +0.25`, and both
/// span `z` in `0..=segments`, so every position is a small exact binary
/// fraction.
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

/// The default fixture band: `delta = 3`, fine node, coarse rail at `-0.25`.
fn fixture() -> TerrainLodMorphBatch {
    band(DELTA, DELTA, -0.25)
}

/// Resident vertex bytes of one band, for byte-identity comparisons.
fn bytes_of(residency: &TerrainLodMorphResidency, key: TerrainLodMorphBandKey) -> Vec<u8> {
    let band: &[TerrainLodMorphVertex] = residency.band(key).expect("resident band").vertices();
    bytemuck::cast_slice(band).to_vec()
}

#[test]
fn key_is_the_owner_edge_pair_and_derives_its_neighbour() {
    let east = key(TileEdge::East);
    assert_eq!(east.owner(), owner());
    assert_eq!(east.edge(), TileEdge::East);
    // The same owner and edge describe the same band regardless of the ladder
    // node the caller stages, which is what keeps a LOD change in place.
    let fine = TerrainLodMorphBandKey::new(owner(), TileEdge::East);
    assert_eq!(east, fine);
    assert_ne!(east, key(TileEdge::West));
    // The neighbour is not stored, it is derived from the key.
    assert_eq!(east.neighbor(), owner().neighbor(TileEdge::East));
    assert_ne!(east.neighbor(), owner());
    assert_eq!(
        east.coarser_neighbor(),
        owner().coarser_neighbor(TileEdge::East)
    );
}

#[test]
fn edge_rank_orders_the_four_edges_densely() {
    let mut ranks: Vec<u8> = TileEdge::ALL
        .iter()
        .map(|edge| key(*edge).edge_rank())
        .collect();
    ranks.sort_unstable();
    assert_eq!(ranks, [0, 1, 2, 3]);
}

#[test]
fn first_insert_accounts_the_full_footprint() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    assert_eq!(residency.generation(), 0);
    assert!(residency.is_empty());

    let change = residency
        .insert(key(TileEdge::North), 1, &fixture())
        .expect("first insert");
    assert_eq!(change, TerrainLodMorphChange::Inserted);
    assert!(change.needs_allocation());
    assert_eq!(residency.band_count(), 1);
    assert_eq!(residency.resident_vertices(), BAND_VERTICES);
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 1);

    let band = residency.band(key(TileEdge::North)).expect("resident");
    assert_eq!(band.vertex_count(), BAND_VERTICES);
    assert_eq!(band.bytes(), BAND_BYTES);
    assert_eq!(band.template_version(), 1);
    assert_eq!(
        band.weight(),
        MorphLadderWeight::new(DELTA, DELTA).expect("node")
    );
}

#[test]
fn identical_reinsert_does_not_grow_bytes_or_generation() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    let band = fixture();
    let first = residency
        .insert(key(TileEdge::North), 7, &band)
        .expect("first insert");
    assert_eq!(first, TerrainLodMorphChange::Inserted);
    let first_bytes = bytes_of(&residency, key(TileEdge::North));

    for _ in 0..4 {
        let repeat = residency
            .insert(key(TileEdge::North), 7, &band)
            .expect("repeat insert");
        assert_eq!(repeat, TerrainLodMorphChange::Unchanged);
        assert!(!repeat.needs_allocation());
        assert_eq!(residency.resident_bytes(), BAND_BYTES);
        assert_eq!(residency.resident_vertices(), BAND_VERTICES);
        assert_eq!(residency.generation(), 1);
        assert_eq!(bytes_of(&residency, key(TileEdge::North)), first_bytes);
    }
}

#[test]
fn geometry_change_rebuilds_the_same_entry_in_place() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    let before = bytes_of(&residency, key(TileEdge::North));

    let moved = band(DELTA, DELTA, -0.75);
    let change = residency
        .insert(key(TileEdge::North), 7, &moved)
        .expect("geometry rebuild");
    assert_eq!(
        change,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::GeometryChanged)
    );
    assert!(!change.needs_allocation());
    assert_eq!(residency.band_count(), 1);
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 2);
    assert_ne!(bytes_of(&residency, key(TileEdge::North)), before);
}

#[test]
fn ladder_change_rebuilds_in_place_and_moves_the_weight() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("fine node");

    let coarse_node = band(DELTA, 1, -0.25);
    let change = residency
        .insert(key(TileEdge::North), 7, &coarse_node)
        .expect("ladder rebuild");
    assert_eq!(
        change,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::LadderChanged)
    );
    assert!(!change.needs_allocation());
    // The key did not move, so the band cannot leak a second resident entry.
    assert_eq!(residency.band_count(), 1);
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(
        residency
            .band(key(TileEdge::North))
            .expect("resident")
            .weight(),
        MorphLadderWeight::new(1, DELTA).expect("coarse node")
    );
    assert_eq!(residency.generation(), 2);
}

#[test]
fn template_change_rebuilds_before_the_ladder_is_consulted() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");

    // Both the template and the ladder move; the template is the outer reason.
    let change = residency
        .insert(key(TileEdge::North), 8, &band(DELTA, 1, -0.25))
        .expect("template rebuild");
    assert_eq!(
        change,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::TemplateChanged)
    );
    assert_eq!(residency.generation(), 2);
    assert_eq!(
        residency
            .band(key(TileEdge::North))
            .expect("resident")
            .template_version(),
        8
    );
}

#[test]
fn shape_change_is_the_only_rebuild_that_reallocates() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");

    let change = residency
        .insert(key(TileEdge::North), 7, &band(DELTA - 1, DELTA - 1, -0.25))
        .expect("shape rebuild");
    assert_eq!(
        change,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::ShapeChanged)
    );
    assert!(change.needs_allocation());
    assert_eq!(residency.band_count(), 1);
    assert_eq!(residency.resident_vertices(), NARROW_VERTICES);
    assert_eq!(residency.resident_bytes(), NARROW_BYTES);
    assert_eq!(residency.generation(), 2);
}

#[test]
fn upload_rejects_an_unknown_band_without_touching_the_set() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    let error = residency
        .upload_band(key(TileEdge::North), 7, &fixture())
        .expect_err("unknown band");
    assert_eq!(error, TerrainLodMorphResidencyError::UnknownBand);
    assert!(residency.is_empty());
    assert_eq!(residency.resident_bytes(), 0);
    assert_eq!(residency.generation(), 0);
}

#[test]
fn upload_rejects_a_shape_change_without_touching_the_set() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    let before = bytes_of(&residency, key(TileEdge::North));

    let error = residency
        .upload_band(key(TileEdge::North), 7, &band(DELTA - 1, DELTA - 1, -0.25))
        .expect_err("shape change");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::ShapeChanged {
            resident: BAND_VERTICES,
            requested: NARROW_VERTICES,
        }
    );
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 1);
    assert_eq!(bytes_of(&residency, key(TileEdge::North)), before);
}

#[test]
fn incremental_upload_of_identical_content_does_not_bump_generation() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");

    for _ in 0..3 {
        let change = residency
            .upload_band(key(TileEdge::North), 7, &fixture())
            .expect("identical upload");
        assert_eq!(change, TerrainLodMorphChange::Unchanged);
        assert_eq!(residency.generation(), 1);
        assert_eq!(residency.resident_bytes(), BAND_BYTES);
    }
}

#[test]
fn incremental_upload_replaces_content_without_growing_the_footprint() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");

    let moved = band(DELTA, DELTA, -0.75);
    let change = residency
        .upload_band(key(TileEdge::North), 7, &moved)
        .expect("content update");
    assert_eq!(
        change,
        TerrainLodMorphChange::Rebuilt(TerrainLodMorphRebuildReason::GeometryChanged)
    );
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 2);
    assert_eq!(
        bytes_of(&residency, key(TileEdge::North)),
        bytemuck::cast_slice::<TerrainLodMorphVertex, u8>(moved.vertices()).to_vec()
    );
}

#[test]
fn band_count_limit_rejects_before_the_second_band_is_accounted() {
    let mut residency = TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget {
        max_bands: 1,
        ..generous()
    });
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    let before = bytes_of(&residency, key(TileEdge::North));

    let error = residency
        .insert(key(TileEdge::East), 7, &fixture())
        .expect_err("band limit");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::BandLimitExceeded {
            required: 2,
            limit: 1,
        }
    );
    assert_eq!(residency.band_count(), 1);
    assert!(!residency.contains(key(TileEdge::East)));
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 1);
    assert_eq!(bytes_of(&residency, key(TileEdge::North)), before);
}

#[test]
fn byte_budget_one_short_rejects_without_mutating_the_set() {
    let mut residency = TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget {
        max_bytes: BAND_BYTES + NARROW_BYTES - 1,
        ..generous()
    });
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    let before = bytes_of(&residency, key(TileEdge::North));

    let error = residency
        .insert(key(TileEdge::East), 7, &band(DELTA - 1, DELTA - 1, -0.25))
        .expect_err("one byte short");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::ByteBudgetExceeded {
            required: BAND_BYTES + NARROW_BYTES,
            limit: BAND_BYTES + NARROW_BYTES - 1,
        }
    );
    assert_eq!(residency.band_count(), 1);
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.resident_vertices(), BAND_VERTICES);
    assert_eq!(residency.generation(), 1);
    assert_eq!(bytes_of(&residency, key(TileEdge::North)), before);
}

#[test]
fn vertex_budget_rejects_before_the_second_band_is_accounted() {
    let mut residency = TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget {
        max_vertices: BAND_VERTICES + NARROW_VERTICES - 1,
        ..generous()
    });
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");

    let error = residency
        .insert(key(TileEdge::East), 7, &band(DELTA - 1, DELTA - 1, -0.25))
        .expect_err("vertex budget");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::VertexBudgetExceeded {
            required: BAND_VERTICES + NARROW_VERTICES,
            limit: BAND_VERTICES + NARROW_VERTICES - 1,
        }
    );
    assert_eq!(residency.resident_vertices(), BAND_VERTICES);
    assert_eq!(residency.generation(), 1);
}

#[test]
fn single_band_vertex_limit_rejects_the_first_insert() {
    let mut residency = TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget {
        max_band_vertices: BAND_VERTICES - 1,
        ..generous()
    });
    let error = residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect_err("per-band vertices");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::BandVertexLimitExceeded {
            required: BAND_VERTICES,
            limit: BAND_VERTICES - 1,
        }
    );
    assert!(residency.is_empty());
    assert_eq!(residency.generation(), 0);
}

#[test]
fn single_band_byte_limit_rejects_the_first_insert() {
    let mut residency = TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget {
        max_band_bytes: BAND_BYTES - 1,
        ..generous()
    });
    let error = residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect_err("per-band bytes");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::BandByteLimitExceeded {
            required: BAND_BYTES,
            limit: BAND_BYTES - 1,
        }
    );
    assert!(residency.is_empty());
    assert_eq!(residency.resident_bytes(), 0);
    assert_eq!(residency.generation(), 0);
}

#[test]
fn eviction_and_reinsert_restores_the_identical_bytes() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    let band = fixture();
    residency
        .insert(key(TileEdge::North), 7, &band)
        .expect("first insert");
    let first = bytes_of(&residency, key(TileEdge::North));

    let released = residency
        .remove(key(TileEdge::North))
        .expect("resident band released");
    assert_eq!(released.key, key(TileEdge::North));
    assert_eq!(released.vertices, BAND_VERTICES);
    assert_eq!(released.bytes, BAND_BYTES);
    assert_eq!(released.template_version, 7);
    assert!(!residency.contains(key(TileEdge::North)));
    assert_eq!(residency.resident_bytes(), 0);
    assert_eq!(residency.generation(), 2);
    assert!(residency.remove(key(TileEdge::North)).is_none());
    assert_eq!(residency.generation(), 2, "a missing band changes nothing");

    let change = residency
        .insert(key(TileEdge::North), 7, &band)
        .expect("reinsert");
    assert_eq!(change, TerrainLodMorphChange::Inserted);
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 3);
    assert_eq!(bytes_of(&residency, key(TileEdge::North)), first);
}

#[test]
fn clear_resets_the_accounting_once() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    residency
        .insert(key(TileEdge::North), 7, &fixture())
        .expect("first insert");
    residency
        .insert(key(TileEdge::East), 7, &fixture())
        .expect("second insert");
    assert_eq!(residency.resident_bytes(), BAND_BYTES * 2);
    assert_eq!(residency.generation(), 2);

    residency.clear();
    assert!(residency.is_empty());
    assert_eq!(residency.resident_bytes(), 0);
    assert_eq!(residency.resident_vertices(), 0);
    assert_eq!(residency.generation(), 3);

    residency.clear();
    assert_eq!(
        residency.generation(),
        3,
        "clearing an empty set changes nothing"
    );
}

#[test]
fn a_batch_spanning_two_ladders_is_rejected() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    let (coarse, fine) = rails(DELTA, -0.25);
    let mut batch = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    batch
        .push_band(
            &coarse,
            &fine,
            MorphLadderWeight::new(1, DELTA).expect("coarse node"),
        )
        .expect("coarse band");
    batch
        .push_band(
            &coarse,
            &fine,
            MorphLadderWeight::new(DELTA, DELTA).expect("fine node"),
        )
        .expect("fine band");

    let error = residency
        .insert(key(TileEdge::North), 7, &batch)
        .expect_err("mixed ladder");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::BandWeightMismatch {
            vertex: BAND_VERTICES,
        }
    );
    assert!(residency.is_empty());
    assert_eq!(residency.generation(), 0);
}

#[test]
fn an_empty_batch_describes_no_band() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    let empty = TerrainLodMorphBatch::new(TerrainLodMorphBudget::for_vertices(1 << 12));
    let error = residency
        .insert(key(TileEdge::North), 7, &empty)
        .expect_err("empty band");
    assert_eq!(error, TerrainLodMorphResidencyError::EmptyBand);
    assert!(residency.is_empty());
}

#[test]
fn resident_bands_iterate_in_owner_then_edge_rank_order() {
    let mut residency = TerrainLodMorphResidency::new(generous());
    for edge in [
        TileEdge::North,
        TileEdge::South,
        TileEdge::East,
        TileEdge::West,
    ] {
        residency.insert(key(edge), 7, &fixture()).expect("insert");
    }
    let ranks: Vec<u8> = residency
        .bands()
        .iter()
        .map(|band| band.key().edge_rank())
        .collect();
    assert_eq!(ranks, [0, 1, 2, 3]);
    assert_eq!(residency.resident_bytes(), BAND_BYTES * 4);
}

#[test]
fn a_plan_that_loses_its_admission_is_rejected_at_commit() {
    let mut residency = TerrainLodMorphResidency::new(TerrainLodMorphResidencyBudget {
        max_bytes: BAND_BYTES * 2 - 1,
        ..generous()
    });
    let first = residency
        .plan(key(TileEdge::North), 7, &fixture())
        .expect("plan admitted");
    let second = residency
        .plan(key(TileEdge::East), 7, &fixture())
        .expect("plan admitted");
    residency.commit(first).expect("first commit");
    // The second plan was admitted against an empty set; committing it now would
    // exceed the budget, so it is rejected instead of corrupting the counters.
    let error = residency.commit(second).expect_err("stale admission");
    assert_eq!(
        error,
        TerrainLodMorphResidencyError::ByteBudgetExceeded {
            required: BAND_BYTES * 2,
            limit: BAND_BYTES * 2 - 1,
        }
    );
    assert_eq!(residency.band_count(), 1);
    assert_eq!(residency.resident_bytes(), BAND_BYTES);
    assert_eq!(residency.generation(), 1);
}
