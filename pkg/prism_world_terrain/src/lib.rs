//! Engine-neutral terrain and planetary core primitives for Prism.
//!
//! The default build owns geometry/data contracts and executable baking kernels,
//! with no engine, operating-system, or GPU dependency (`no_std + alloc`). The
//! optional `mesh` adapter produces native Prism mesh assets at the render edge.
#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

mod bake;
mod coordinates;
mod cube_sphere;
mod dc_incremental;
#[cfg(test)]
#[path = "../text/unit/dc_incremental_tests.rs"]
mod dc_incremental_tests;
mod dc_lod_multilevel;
#[cfg(test)]
#[path = "../text/unit/dc_lod_multilevel_tests.rs"]
mod dc_lod_multilevel_tests;
mod dc_lod_transition;
#[cfg(test)]
#[path = "../text/unit/dc_lod_transition_tests.rs"]
mod dc_lod_transition_tests;
mod dual_contouring;
mod face_geometry_seam;
#[cfg(test)]
#[path = "../text/unit/face_geometry_seam_tests.rs"]
mod face_geometry_seam_tests;
mod face_seam;
mod face_seam_normal_band;
#[cfg(test)]
#[path = "../text/unit/face_seam_normal_band_tests.rs"]
mod face_seam_normal_band_tests;
#[cfg(test)]
#[path = "../text/unit/face_seam_tests.rs"]
mod face_seam_tests;
mod height;
mod heightfield_edit;
#[cfg(test)]
#[path = "../text/unit/heightfield_edit_tests.rs"]
mod heightfield_edit_tests;
mod heightfield_surface;
#[cfg(test)]
mod heightfield_surface_tests;
#[cfg(test)]
#[path = "../text/unit/heightfield_writes_tests.rs"]
mod heightfield_writes_tests;
mod lod;
mod lod_seam;
mod nav;
#[cfg(test)]
#[path = "../text/unit/nav_tests.rs"]
mod nav_tests;
#[cfg(feature = "scatter")]
mod placement_deletion;
mod planet_boundary;
mod planet_mesh;
mod planet_placement;
mod planet_placement_deletion;
mod planet_publication;
mod rebake;
mod region_rebuild;
#[cfg(test)]
#[path = "../text/unit/region_rebuild_tests.rs"]
mod region_rebuild_tests;
mod representation;
mod river_carve;
#[cfg(test)]
#[path = "../text/unit/river_carve_cross_lod_tests.rs"]
mod river_carve_cross_lod_tests;
#[cfg(test)]
#[path = "../text/unit/river_carve_face_tests.rs"]
mod river_carve_face_tests;
#[cfg(test)]
#[path = "../text/unit/river_carve_tests.rs"]
mod river_carve_tests;
#[cfg(feature = "scatter")]
mod scatter_deletion;
#[cfg(feature = "scatter")]
mod scatter_filter;
#[cfg(all(test, feature = "scatter"))]
mod scatter_filter_tests;
#[cfg(feature = "scatter")]
mod scatter_placement;
mod stream_adapter;
mod surface;
mod surface_query;
#[cfg(test)]
#[path = "../text/unit/surface_query_tests.rs"]
mod surface_query_tests;
#[cfg(test)]
mod surface_tests;
mod terrain_collision;
mod terrain_collision_dc;
#[cfg(test)]
#[path = "../text/unit/terrain_collision_dc_tests.rs"]
mod terrain_collision_dc_tests;
mod terrain_collision_lod;
#[cfg(test)]
#[path = "../text/unit/terrain_collision_lod_tests.rs"]
mod terrain_collision_lod_tests;
mod terrain_collision_switch;
#[cfg(test)]
#[path = "../text/unit/terrain_collision_switch_tests.rs"]
mod terrain_collision_switch_tests;
#[cfg(test)]
#[path = "../text/unit/terrain_collision_tests.rs"]
mod terrain_collision_tests;
mod terrain_lod_audit;
#[cfg(test)]
#[path = "../text/unit/terrain_lod_audit_tests.rs"]
mod terrain_lod_audit_tests;
mod terrain_lod_select;
#[cfg(test)]
#[path = "../text/unit/terrain_lod_select_tests.rs"]
mod terrain_lod_select_tests;
mod terrain_material;
#[cfg(test)]
#[path = "../text/unit/terrain_material_tests.rs"]
mod terrain_material_tests;
mod terrain_representation_transition;
#[cfg(test)]
#[path = "../text/unit/terrain_representation_transition_tests.rs"]
mod terrain_representation_transition_tests;
mod tile;
mod volume_bake;
mod voxel;

pub use bake::{
    BakeError, BakeLimits, GridChange, HeightfieldImportError, HeightfieldMesh, HeightfieldTile,
    SampleBounds,
};
pub use coordinates::{
    CoordinateError, FixedPoint3, I64Point, VerifiedLocalPoint, FIXED_FRAC_BITS, FIXED_SCALE,
};
pub use cube_sphere::{
    direction_to_face_uv, face_uv_to_direction, CubeFace, CubeSphereError, FaceUv, UnitDirection,
};
pub use dc_incremental::{
    DcBrickAssembly, DcBrickBlock, DcBrickId, DcBrickLayout, DcBrickQuad, DcBrickStore,
    DcIncrementalError, DcIncrementalLimits, DcIncrementalOutput, DcIncrementalStats,
    DcReextractPlan,
};
pub use dc_lod_multilevel::{
    DcMultiLevelError, DcMultiLevelLimits, DcMultiLevelScratch, DcMultiLevelSeam,
    DcMultiLevelStats, DcMultiLevelTransition, DC_MULTILEVEL_MAX_DELTA,
};
pub use dc_lod_transition::{
    DcFaceParam, DcLodTransition, DcTransitionError, DcTransitionLimits, DcTransitionRail,
    DcTransitionRailVertex, DcTransitionScratch, DcTransitionSeam, DcTransitionStats,
    DC_TRANSITION_LOD_RATIO,
};
pub use dual_contouring::{
    DualContouringCellRegion, DualContouringError, DualContouringGeometry, DualContouringLimits,
    DualContouringMesh, DualContouringStats,
};
pub use face_geometry_seam::{
    seam_band_shared_vertices, seam_band_triangles, seam_band_triangles_per_cell,
    seam_band_vertices, seam_lattice, stitch_face_corner, stitch_face_seam, FaceGeometrySeamError,
    FaceSeamCornerWeld, SeamAlignment, SeamAtlasUv, SeamLink, SeamSide,
};
pub use face_seam::{
    bridge_face_seam, face_seam_neighbor, weld_face_seam, FaceAxis, FaceEdge, FaceSeamError,
    FaceSeamLimits, FaceSeamNeighbor, FaceSeamRow, FaceSeamStats, FaceSeamVertex, FaceSeamWeld,
    SeamOrientation, SeamParam, FACE_SEAM_MAX_DELTA, FACE_SEAM_MAX_LOD, FACE_SEAM_PARAM_BITS,
    FACE_SEAM_PARAM_ONE,
};
pub use face_seam_normal_band::{
    smooth_face_seam_normals, smooth_face_seam_normals_into, FaceSeamBandSide, FaceSeamBandVertex,
    FaceSeamNormalBand, FaceSeamNormalBandError, FaceSeamNormalBandLimits, FaceSeamNormalBandStats,
    FACE_SEAM_NORMAL_BAND_MAX_WIDTH, FACE_SEAM_NORMAL_BAND_MIN_SEAM_COS,
};
pub use height::{DeterministicHeightSampler, HeightSample, HeightSampleValue, HeightSampler};
pub use heightfield_edit::{
    HeightEditBrickId, HeightEditBrickLayout, HeightEditBrickPlan, HeightEditBrickRef,
    HeightEditBrush, HeightEditCommit, HeightEditError, HeightEditFalloff, HeightEditFootprint,
    HeightEditInvalidation, HeightEditLattice, HeightEditLimits, HeightEditOp, HeightEditPlan,
    HeightEditRevert, HeightEditSampleWindow, HeightEditSampleWrite, HeightEditSeamRef,
    HeightEditShape, HeightEditStats, HeightEditTilePlan, HeightfieldEditStore,
    HEIGHT_EDIT_BRICK_SAMPLES, HEIGHT_EDIT_DEFAULT_UNDO_BYTES, HEIGHT_EDIT_VERSION,
    HEIGHT_EDIT_WEIGHT_ONE,
};
pub use heightfield_surface::{
    HeightfieldQueryError, HeightfieldSurfaceSample, PlanarHeightfieldEmbedding,
    PlanarHeightfieldSurface, HEIGHTFIELD_SURFACE_VERSION,
};
pub use lod::{evaluate_lod, LodError, LodEvaluation, LodMetric};
pub use lod_seam::{
    HeightfieldLodSeamPlan, HeightfieldLodSeamState, LodSeamCost, LodSeamCoverage, LodSeamEdgeMode,
    LodSeamError, LodSeamLimits, LodSeamMorphVertex, LodSeamNeighbor, LodSeamNeighborMetadata,
    LodSeamTransitionEdge, LodSeamVertex, HEIGHTFIELD_LOD_SEAM_VERSION,
};
pub use nav::{
    build_nav_grid, nav_build_bytes, nav_build_work, nav_height_mm_from_metres,
    nav_query_scratch_bytes, path_on_grid, smooth_path, NavBuildLimits, NavBuildStats, NavCell,
    NavError, NavGrid, NavInstallReceipt, NavLattice, NavPath, NavQueryLimits, NavRegion,
    NavRequest, NavRuntime, NavSource, NAV_BUILD_WORK_PER_CELL, NAV_BUILD_WORK_PER_SAMPLE,
    NAV_CELL_BYTES, NAV_DIAGONAL_COST, NAV_EXPAND_WORK, NAV_MAX_ABS_HEIGHT_MM, NAV_MAX_LEVEL,
    NAV_MAX_SLOPE_Q10, NAV_MAX_SPACING_MM, NAV_NODE_BYTES, NAV_NO_COMPONENT, NAV_NO_PARENT,
    NAV_PATH_CELL_BYTES, NAV_ROUGH_MULTIPLIER, NAV_SAMPLE_BYTES, NAV_SLOPE_SCALE,
    NAV_STRAIGHT_COST, NAV_UNION_BYTES, NAV_VERSION,
};
#[cfg(feature = "scatter")]
pub use placement_deletion::{
    filter_heightfield_placement, DeletionFilteredHeightfieldPlacement,
    HeightfieldPlacementDeletionBudget, HeightfieldPlacementDeletionError,
    HeightfieldPlacementDeletionSet, HEIGHTFIELD_PLACEMENT_DELETION_VERSION,
};
pub use planet_boundary::{
    validate_planet_heightfield_edge, validate_planet_heightfield_lod_edge,
    PlanetHeightfieldBoundaryError,
};
pub use planet_mesh::{
    PlanetHeightfieldBoundarySamples, PlanetHeightfieldMesh, PlanetHeightfieldNeighbor,
    PlanetHeightfieldNormalNeighborhood, PlanetMeshConfig,
};
pub use planet_placement::{
    estimate_planet_placement_work, place_on_planet_heightfield, planet_placement_rank,
    PlanetPlacementBudget, PlanetPlacementConfig, PlanetPlacementError, PlanetPlacementKey,
    PlanetPlacementOutput, PlanetPlacementPoint, PlanetPlacementRegion, PLANET_PLACEMENT_VERSION,
};
pub use planet_placement_deletion::{
    filter_planet_placement, DeletionFilteredPlanetPlacement, PlanetPlacementDeletionBudget,
    PlanetPlacementDeletionError, PlanetPlacementDeletionSet, PLANET_PLACEMENT_DELETION_VERSION,
};
pub use planet_publication::{
    PlanetMeshPublication, PlanetMeshPublicationDelta, PlanetMeshPublicationError,
    PlanetMeshPublicationLimits, PlanetMeshPublicationReceipt, PlanetMeshPublicationTransaction,
    PublishedPlanetHeightfieldMesh, PLANET_MESH_PUBLICATION_VERSION,
};
pub use rebake::{
    DirtyRegion, RebakeBudget, RebakeError, RebakePlan, RebakePlanner, RebakeRequest, RebakeTask,
};
pub use region_rebuild::{
    admit_rebuild, rebuild_regions, BrickRebuild, RebuildDimension, RebuildLimits, RebuildPlan,
    RebuildStage, RegionRebuildError, RegionRebuildReport, RegionRebuildState, SeamDeferrals,
    StageError, StageOutcome, StagePlan, BRICK_REBUILD_WORK_PER_SAMPLE,
    COLLISION_BUILD_WORK_PER_SAMPLE, NAV_REBUILD_WORK_PER_SAMPLE, REGION_REBUILD_STAGES,
    REGION_REBUILD_VERSION, SEAM_WELD_WORK_PER_SAMPLE, TILE_REBUILD_WORK_PER_SAMPLE,
};
pub use representation::{
    HeightfieldSpec, RepresentationChoice, RepresentationError, RepresentationKind,
    RepresentationQuery, RepresentationSpec, RepresentationWork, SdfSpec,
    TerrainRepresentationSelector, VoxelSpec,
};
pub use river_carve::{
    apply_carve, prepare_carve, revert_carve, CarveBounds, CarveCommit, CarveError, CarveFacePoint,
    CarveFaceReach, CarveLedger, CarveLimits, CarvePlan, CarveReach, CarveRequest, CarveRevert,
    CarveSample, CarveSampleKind, CARVE_CROSS_LOD_MAX_DELTA, CARVE_ORDER_DEPTH_MM, CARVE_ORDER_MAX,
    RIVER_CARVE_VERSION,
};
#[cfg(feature = "scatter")]
pub use scatter_deletion::{filter_heightfield_scatter, DeletionFilteredHeightfieldScatter};
#[cfg(feature = "scatter")]
pub use scatter_filter::{
    scatter_with_heightfield, scatter_with_indexed_heightfield, HeightfieldScatterBudget,
    HeightfieldScatterCacheKey, HeightfieldScatterError, HeightfieldScatterFilters,
    HeightfieldScatterOutput, HEIGHTFIELD_SCATTER_FILTER_VERSION,
};
#[cfg(feature = "scatter")]
pub use scatter_placement::{
    estimate_heightfield_placement_work, scatter_on_heightfield, HeightfieldPlacementBudget,
    HeightfieldPlacementCacheKey, HeightfieldPlacementConfig, HeightfieldPlacementError,
    HeightfieldPlacementFilters, HeightfieldPlacementKey, HeightfieldPlacementOutput,
    HeightfieldPlacementPoint, HeightfieldPlacementRegion, HeightfieldPlacementWork,
    HEIGHTFIELD_PLACEMENT_VERSION,
};
pub use stream_adapter::{TerrainStreamAdapter, TerrainStreamConfig, TerrainStreamError};
pub use surface::{SdfSurfaceMesh, SurfaceCost, SurfaceError, SurfaceGeometry, SurfaceLimits};
pub use surface_query::{
    HeightfieldLattice, SurfaceClosestPoint, SurfaceHeightSample, SurfaceHeightSource,
    SurfaceQuery, SurfaceQueryError, SurfaceQueryLimits, SurfaceQueryWork, SurfaceRay,
    SurfaceRayHit, HEIGHT_INTERPOLATION_ULPS, LATTICE_UNIFORMITY_RELATIVE, RAY_EDGE_SLACK_ULPS,
    RAY_T_BUCKET_RELATIVE, SURFACE_QUERY_VERSION,
};
pub use terrain_collision::{
    export_collision, CollisionExportLimits, CollisionExportStats, CollisionFormat,
    CollisionHeightSample, CollisionHeightSource, CollisionHeightfieldPatch, CollisionRange,
    CollisionRayHit, CollisionSeam, CollisionSeamKind, CollisionSeamReceipt, TerrainCollision,
    TerrainCollisionError, TERRAIN_COLLISION_VERSION,
};
pub use terrain_collision_dc::{
    build_dc_collision_lod, dc_collision_pool_fingerprint, DcCollisionClosestPoint,
    DcCollisionLodError, DcCollisionLodLimits, DcCollisionLodReceipt, DcCollisionLodRepresentation,
    DcCollisionLodState, DcCollisionLodStats, DC_COLLISION_TRIANGLE_BYTES,
    DC_COLLISION_VERTEX_BYTES, TERRAIN_COLLISION_DC_VERSION,
};
pub use terrain_collision_lod::{
    build_collision_lod, CollisionLodBand, CollisionLodClosestPoint, CollisionLodError,
    CollisionLodLimits, CollisionLodReceipt, CollisionLodRepresentation, CollisionLodState,
    CollisionLodStats, CollisionMorphMode, MorphSample, MorphWeight,
    COLLISION_LOD_DEVICE_RELATIVE_ERROR, COLLISION_LOD_MAX_DELTA, COLLISION_LOD_SAMPLE_BYTES,
    TERRAIN_COLLISION_LOD_VERSION,
};
pub use terrain_collision_switch::{
    CollisionRepresentationKind, CollisionSwitchLimits, CollisionSwitchReceipt,
    CollisionSwitchState, RegionClosestPoint, RegionCollisionError, RegionCollisionRepresentation,
    RegionCollisionSwitchError, SwitchAnswer, SwitchHeightSample, SwitchRayHit,
    TERRAIN_COLLISION_SWITCH_VERSION,
};
pub use terrain_lod_audit::{
    audit_terrain_lod, AuditedTile, DisplaySurface, DisplayTileLod, NavSourceField,
    TerrainLodAuditError, TerrainLodAuditFinding, TerrainLodAuditInput, TerrainLodAuditLimits,
    TerrainLodAuditReport, AUDIT_BYTES_PER_NAV_SAMPLE, AUDIT_BYTES_PER_TILE,
    AUDIT_BYTES_PER_VERTEX, AUDIT_WORK_PER_NEIGHBOR, AUDIT_WORK_PER_SAMPLE,
    AUDIT_WORK_PER_SEAM_PAIR_TEST, AUDIT_WORK_PER_SEAM_VERTEX, AUDIT_WORK_PER_TILE,
    TERRAIN_LOD_AUDIT_MAX_NEIGHBOR_DELTA, TERRAIN_LOD_AUDIT_TAG, TERRAIN_LOD_AUDIT_VERSION,
};
pub use terrain_lod_select::{
    screen_error_milli_pixels_ceil, select_terrain_lod, tile_ancestor, tile_bounds_mm,
    tile_center_mm, tile_contains, tile_descendant, tiles_adjacent, verify_two_to_one,
    BudgetDimension, LedgerReceipt, LedgerTile, LodSelectBudget, LodSelectCamera, LodSelectError,
    LodSelectFrustum, LodSelectRequest, LodSelectStats, PendingSeam, PlannedTerrainTile,
    TerrainLodLedger, TerrainLodPlan, TerrainLodSelectConfig, TileBoundsMm, TileDisposition,
    LOD_SELECT_BAND_DEN, LOD_SELECT_BAND_NUM, LOD_SELECT_BOUNDS_SLACK_MM, LOD_SELECT_FACE_COUNT,
    LOD_SELECT_HALF_PI_Q9, LOD_SELECT_HALF_PI_Q9_ONE, LOD_SELECT_HOLD_LEVELS,
    LOD_SELECT_MAX_CELLS_PER_EDGE, LOD_SELECT_MAX_NEIGHBOR_DELTA, LOD_SELECT_MAX_RADIUS_MM,
    LOD_SELECT_MILLI_PIXELS, LOD_SELECT_PARTITION_PASSES, LOD_SELECT_PIXELS_PER_RADIAN_Q16,
    LOD_SELECT_WORK_PER_NEIGHBOR, LOD_SELECT_WORK_PER_PAIR, LOD_SELECT_WORK_PER_REQUEST,
    LOD_SELECT_WORK_PER_TILE, TERRAIN_LOD_SELECT_TAG, TERRAIN_LOD_SELECT_VERSION,
};
pub use terrain_material::{
    HeightBand, MaterialBatch, MaterialBudget, MaterialError, MaterialLayer, MaterialLayerRule,
    MaterialLayerSet, MaterialPackedVertex, MaterialSample, MaterialWeights, MaterialWork,
    SlopeBand, SlopeBucket, SlopeQ16, DEFAULT_MATERIAL_RULE_SPECS, MATERIAL_HEIGHT_MAX_MM,
    MATERIAL_HEIGHT_MIN_MM, MATERIAL_PACKED_WEIGHT_ONE, MATERIAL_SLOPE_BUCKET_COUNT,
    MATERIAL_SLOPE_BUCKET_WIDTH, MATERIAL_WEIGHT_ONE, TERRAIN_MATERIAL_MAX_LAYERS,
    TERRAIN_MATERIAL_VERSION, TERRAIN_MATERIAL_VERTEX_BYTES, TERRAIN_MATERIAL_VERTEX_LAYERS,
};
pub use terrain_representation_transition::{
    predict_transition, switch_representation, RegionRepresentation, RegionSurface,
    RepresentationSwitchReceipt, RepresentationSwitchState, RepresentationTransitionError,
    TransitionBandPolicy, TransitionBuffers, TransitionForecast, TransitionStitch,
};
pub use tile::{TileEdge, TileError, TileKey, TileQuadrant, MAX_TILE_LEVEL};
pub use volume_bake::{
    quantize_sdf_mm, SdfField, SdfGrid, SdfGridChange, VolumeBakeCost, VolumeBakeError,
    VolumeBakeLimits, VolumeError, VolumeRegion, VoxelSdfSource,
};
pub use voxel::{
    VoxelBuffer, VoxelComponentFormat, VoxelError, VoxelField, VoxelLayout, VoxelSample,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_sphere_round_trips_faces_and_poles() {
        for face in CubeFace::ALL {
            for &(u, v) in &[(0.0, 0.0), (0.37, -0.61)] {
                let face_uv = FaceUv::new(face, u, v).expect("valid face coordinate");
                let direction = face_uv_to_direction(face_uv);
                let recovered = direction_to_face_uv(direction.components()).expect("direction");
                assert_eq!(
                    recovered.face(),
                    face,
                    "uv=({u},{v}) dir={:?}",
                    direction.components()
                );
                assert!((recovered.u() - u).abs() < 1.0e-6);
                assert!((recovered.v() - v).abs() < 1.0e-6);
            }
        }

        let north = direction_to_face_uv([0.0, 1.0, 0.0]).expect("north pole");
        let south = direction_to_face_uv([0.0, -1.0, 0.0]).expect("south pole");
        assert_eq!(north.face(), CubeFace::PositiveY);
        assert_eq!(south.face(), CubeFace::NegativeY);
        assert_eq!((north.u(), north.v()), (0.0, 0.0));
        assert_eq!((south.u(), south.v()), (0.0, 0.0));
    }

    #[test]
    fn tile_neighbors_are_reciprocal_across_all_cube_edges() {
        let level = 4;
        let side = 1_u32 << level;
        for face in CubeFace::ALL {
            for edge in TileEdge::ALL {
                for index in [0, 1, side / 2, side - 2, side - 1] {
                    let tile = match edge {
                        TileEdge::West => TileKey::new(face, level, 0, index),
                        TileEdge::East => TileKey::new(face, level, side - 1, index),
                        TileEdge::South => TileKey::new(face, level, index, 0),
                        TileEdge::North => TileKey::new(face, level, index, side - 1),
                    }
                    .expect("valid edge tile");
                    let (neighbor, back_edge) = tile.neighbor_with_edge(edge);
                    assert_eq!(neighbor.neighbor(back_edge), tile);
                }
            }
        }
    }

    #[test]
    fn tile_sample_edge_mapping_is_reciprocal_for_cross_faces_and_local_edges() {
        for face in CubeFace::ALL {
            for edge in TileEdge::ALL {
                let tile = TileKey::new(face, 3, 2, 5).unwrap();
                for sample_side in [2, 5, 9] {
                    for index in 0..sample_side {
                        let (neighbor, neighbor_edge, neighbor_index) = tile
                            .neighbor_edge_index(edge, sample_side, index)
                            .expect("valid edge sample");
                        let (back, back_edge, back_index) = neighbor
                            .neighbor_edge_index(neighbor_edge, sample_side, neighbor_index)
                            .expect("reciprocal edge sample");
                        assert_eq!(back, tile);
                        assert_eq!(back_edge, edge);
                        assert_eq!(back_index, index);
                    }
                }
            }
        }
    }

    #[test]
    fn tile_uv_boundaries_and_quadtree_are_stable() {
        let root = TileKey::root(CubeFace::PositiveZ);
        let children = root.children().expect("root has children");
        assert_eq!(
            children[0],
            TileKey::new(CubeFace::PositiveZ, 1, 0, 0).unwrap()
        );
        assert_eq!(
            children[3],
            TileKey::new(CubeFace::PositiveZ, 1, 1, 1).unwrap()
        );
        assert_eq!(children[2].parent(), Some(root));

        let leaf = TileKey::new(CubeFace::PositiveZ, MAX_TILE_LEVEL, 0, 0).unwrap();
        assert_eq!(leaf.children(), Err(TileError::NoChildren));

        let west =
            TileKey::from_face_uv(FaceUv::new(CubeFace::PositiveZ, -1.0, 0.0).unwrap(), 3).unwrap();
        let east =
            TileKey::from_face_uv(FaceUv::new(CubeFace::PositiveZ, 1.0, 0.0).unwrap(), 3).unwrap();
        assert_eq!(west.x(), 0);
        assert_eq!(east.x(), (1_u32 << 3) - 1);
    }

    #[test]
    fn continuous_lod_has_bounded_morph_alpha() {
        let evaluation = evaluate_lod(LodMetric::new(10.0, 80.0, 100.0, 1.0, 8).unwrap())
            .expect("valid LOD metric");
        assert_eq!(evaluation.base_level(), 3);
        assert!(evaluation.morph_alpha() > 0.0);
        assert!(evaluation.morph_alpha() < 1.0);

        let clamped = evaluate_lod(LodMetric::new(1.0, 10_000.0, 1.0, 1.0, 2).unwrap())
            .expect("valid LOD metric");
        assert_eq!(clamped.base_level(), 0);
        assert_eq!(clamped.morph_alpha(), 0.0);

        assert_eq!(
            evaluate_lod(LodMetric::new(f32::MAX, f32::MIN_POSITIVE, f32::MAX, 1.0, 2,).unwrap()),
            Err(LodError::NonFinite)
        );
    }

    #[test]
    fn negative_integer_and_fixed_coordinates_convert_with_a_bound() {
        let point = I64Point::new([-9_000_000_001, 4, -7]);
        let origin = I64Point::new([-9_000_000_000, 1, -10]);
        let local = point
            .to_local(origin)
            .expect("difference does not overflow");
        assert!(local.contains([-1.0, 3.0, 3.0]));
        assert!(local.max_abs_error() > 0.0);

        let fixed = FixedPoint3::from_raw([-6_442_450_944, 0, 2_147_483_648]);
        let fixed_origin = FixedPoint3::from_raw([0, 0, 0]);
        let fixed_local = fixed.to_local(fixed_origin).expect("fixed difference");
        assert!(fixed_local.contains([-1.5, 0.0, 0.5]));
    }

    #[test]
    fn deterministic_height_sampling_is_repeatable() {
        let tile = TileKey::new(CubeFace::NegativeX, 5, 17, 9).unwrap();
        let sample = HeightSample::new(tile, 12_345, 54_321);
        let first = DeterministicHeightSampler::new(42, 2_000)
            .sample_height(sample)
            .unwrap();
        let second = DeterministicHeightSampler::new(42, 2_000)
            .sample_height(sample)
            .unwrap();
        let other = DeterministicHeightSampler::new(43, 2_000)
            .sample_height(sample)
            .unwrap();
        assert_eq!(first, second);
        assert_ne!(first, other);
        assert!(first.height_mm().unsigned_abs() <= 2_000);

        let saturated = DeterministicHeightSampler::new(42, i64::MAX)
            .sample_height(sample)
            .unwrap();
        assert!(saturated.height_mm().unsigned_abs() <= i64::MAX as u64);
    }

    #[test]
    fn voxel_contract_is_little_endian_and_bounds_checked() {
        let layout =
            VoxelLayout::new([2, 2, 1], 2, VoxelComponentFormat::SignedDistanceQ8_8).unwrap();
        let mut bytes = alloc::vec![0; layout.expected_byte_len().unwrap()];
        bytes[0..2].copy_from_slice(&(-256_i16).to_le_bytes());
        let buffer = VoxelBuffer::new(layout, bytes).unwrap();
        assert_eq!(
            buffer.sample([0, 0, 0]).unwrap(),
            VoxelSample::SignedDistance(-256)
        );
        assert_eq!(buffer.linear_index([1, 0, 0]).unwrap(), 1);
        assert!(matches!(
            buffer.sample([2, 0, 0]),
            Err(VoxelError::OutOfBounds { .. })
        ));
    }
}
