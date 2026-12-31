//! Deterministic world-proxy visibility contract and optional real-device twin.
//!
//! The CPU side is deliberately independent of an engine, ECS, renderer, or
//! scene implementation. It owns the data layout and the exact policy used by
//! the GPU kernel: sphere/frustum rejection, range rejection, screen-space
//! geometric error, LOD selection, and fixed-point error quantisation.
//!
//! The `gpu` feature adds a native `wgpu` compute implementation. Its output is
//! read back as canonical four-word visibility plus the unquantized screen
//! error. Parity checks both representations at the contract boundary.

#![forbid(unsafe_code)]

mod contract;
mod density;
mod packing;
mod placement_render_bridge;
mod registry;
mod world_placement_graph;

#[cfg(feature = "placement_rhi")]
pub mod placement_rhi;

pub use contract::{
    Cluster, FrustumPlane, ProxyInstance, VisibilityInput, VisibilityOutput, ERROR_QUANTUM,
    LOD_THRESHOLDS, PROXY_FLAG_DISABLED,
};
pub use density::{density_dither_visible, DensityPolicy, DensityPolicyError};
pub use packing::{ClusterSoa, ProxySoa, SoaBufferPack};
pub use placement_render_bridge::{
    build_placement_render_graph, PlacementComputeStage, PlacementDeletionRequest,
    PlacementDeletionWork, PlacementDrawStage, PlacementEmptyDeletionWork, PlacementImportedBuffer,
    PlacementRenderBridgeError, PlacementRenderStream, PlacementRenderWork, PlacementSceneTarget,
    PLACEMENT_INDIRECT_COUNT_RESET_WGSL,
};
pub use registry::{PreparedSectorUpdate, ProxyHandle, ProxyRegistry, ProxyRegistryError};
pub use world_placement_graph::{
    PlacementCellManifest, PlacementGraphLayout, PlacementGraphPass, PlacementGraphResource,
    PlacementGraphStage, PlacementLifecycle, PlacementLifecycleError, PlacementRenderGraph,
    PlacementRhiUse, PlacementStream, PlacementStreamSnapshot,
};

/// Renderer-side ordered coverage test. Concatenate this WGSL with a draw
/// shader and call `world_density_survives(coverage, pixel, stable_phase)`.
/// Coverage is read from the resident dense source slot, not compact draw order.
pub const DENSITY_DITHER_WGSL: &str = include_str!("shaders/density_dither.wgsl");

#[cfg(feature = "gpu")]
pub mod gpu;

#[cfg(feature = "gpu")]
pub mod resident;

#[cfg(feature = "gpu")]
mod sdf;

#[cfg(feature = "gpu")]
mod resident_density;

#[cfg(feature = "gpu")]
mod sector_proxies;

#[cfg(feature = "gpu")]
pub use gpu::{AdapterEvidence, GpuAcquireError, GpuContext, GpuVisibility};

#[cfg(feature = "gpu")]
pub use resident::{GpuResidentError, GpuResidentVisibility};

#[cfg(feature = "gpu")]
pub use sdf::{
    GpuSdfError, GpuSdfEvaluation, GpuSdfLookup, GpuSdfQuery, GpuSdfQueryResult, GpuSdfTelemetry,
    GpuSdfToroidalLookup, GPU_SDF_ABI_VERSION, GPU_SDF_TOROIDAL_ABI_VERSION,
    GPU_SDF_TOROIDAL_VERSION, GPU_SDF_VERSION,
};

#[cfg(feature = "gpu")]
pub use sector_proxies::{GpuSectorProxies, GpuSectorProxyError, ProxyUploadStats};

#[cfg(feature = "gpu")]
mod sdf_sphere_solve;

#[cfg(feature = "gpu")]
pub use sdf_sphere_solve::{
    check_contact_independence, encode_contacts, solve_routed, GpuSdfSphereSolve,
    SdfSphereSolveBudget, SdfSphereSolveBytes, SdfSphereSolveConfig, SdfSphereSolveConfigError,
    SdfSphereSolveContact, SdfSphereSolveContactRecord, SdfSphereSolveCounters,
    SdfSphereSolveError, SdfSphereSolveFallbackReason, SdfSphereSolveOutcome, SdfSphereSolveResult,
    SdfSphereSolveResultRecord, SdfSphereSolveTolerance, SdfSphereSolveWord,
    SDF_SPHERE_SOLVE_ABI_VERSION, SDF_SPHERE_SOLVE_CONTACT_BYTES, SDF_SPHERE_SOLVE_CONTACT_ROWS,
    SDF_SPHERE_SOLVE_ENTRY, SDF_SPHERE_SOLVE_FIXED_UNIT, SDF_SPHERE_SOLVE_FRACTION_BITS,
    SDF_SPHERE_SOLVE_MAX_ITERATIONS, SDF_SPHERE_SOLVE_MAX_MAGNITUDE,
    SDF_SPHERE_SOLVE_MAX_POSITION_ROUNDS, SDF_SPHERE_SOLVE_MAX_VELOCITY_ITERATIONS,
    SDF_SPHERE_SOLVE_RESULT_BYTES, SDF_SPHERE_SOLVE_RESULT_ROWS, SDF_SPHERE_SOLVE_UNIFORM_BYTES,
    SDF_SPHERE_SOLVE_WGSL, SDF_SPHERE_SOLVE_WORKGROUP,
};

#[cfg(feature = "gpu")]
mod scatter;

#[cfg(feature = "gpu")]
pub use scatter::{GpuScatter, GpuScatterError};

#[cfg(feature = "gpu")]
mod scatter_brush_index;
#[cfg(feature = "gpu")]
mod scatter_field;

#[cfg(feature = "gpu")]
pub use scatter_field::{GpuScatterField, GpuScatterFieldError};

#[cfg(feature = "gpu")]
mod scatter_deletion;

#[cfg(feature = "gpu")]
pub use scatter_deletion::{
    GpuScatterDeletionCacheKey, GpuScatterDeletionCapacity, GpuScatterDeletionError,
    GpuScatterDeletionUploadStats, GpuScatterDeletionUpstream, GpuScatterDeletionWorkBudget,
    GpuScatterDeletions, GpuScatterFieldRequest, GpuScatterSourceRequest,
    GPU_SCATTER_DELETION_KEY_ABI_VERSION, GPU_SCATTER_DELETION_VERSION,
};

#[cfg(feature = "terrain_scatter")]
pub use scatter_deletion::GpuScatterHeightfieldRequest;

#[cfg(feature = "terrain_scatter")]
mod scatter_heightfield;

#[cfg(feature = "terrain_scatter")]
pub use scatter_heightfield::{GpuScatterHeightfield, GpuScatterHeightfieldError};

#[cfg(feature = "terrain_scatter")]
mod heightfield_placement;

#[cfg(feature = "terrain_scatter")]
pub use heightfield_placement::{
    GpuHeightfieldPlacement, GpuHeightfieldPlacementActiveStagesSnapshot,
    GpuHeightfieldPlacementBufferSnapshot, GpuHeightfieldPlacementError,
    GpuHeightfieldPlacementRegistrationSnapshot, GpuHeightfieldPlacementStageSnapshot,
    GpuHeightfieldPlacementWorkBudget,
};

#[cfg(feature = "terrain_scatter")]
mod heightfield_placement_deletion;

#[cfg(feature = "gpu")]
mod scatter_wind_placement;

#[cfg(feature = "gpu")]
pub use scatter_wind_placement::{
    GpuScatterWindPlacement, ScatterWindPlacementBudget, ScatterWindPlacementError,
    ScatterWindPoseScratch, ScatterWindPoseWord, SCATTER_WIND_AXIS_Q15,
    SCATTER_WIND_MAX_TILT_MILLI_DEG, SCATTER_WIND_PLACEMENT_ABI_VERSION,
    SCATTER_WIND_PLACEMENT_ENTRY, SCATTER_WIND_PLACEMENT_NORMAL_WORD,
    SCATTER_WIND_PLACEMENT_RECORD_BYTES, SCATTER_WIND_PLACEMENT_RECORD_WORDS,
    SCATTER_WIND_PLACEMENT_TILT_WORD, SCATTER_WIND_PLACEMENT_WGSL,
    SCATTER_WIND_PLACEMENT_WORKGROUP, SCATTER_WIND_POSE_BYTES, SCATTER_WIND_POSE_FLAG_BEND,
    SCATTER_WIND_POSE_FLAG_STILL, SCATTER_WIND_POSE_WORDS,
};

#[cfg(feature = "gpu")]
mod scatter_wind_deform;

#[cfg(feature = "gpu")]
pub use scatter_wind_deform::{
    bend_lod, blend_component, reference_record, GpuScatterWindDeform, ScatterWindDeformBatch,
    ScatterWindDeformBend, ScatterWindDeformBudget, ScatterWindDeformChange,
    ScatterWindDeformError, ScatterWindDeformInstanceWord, ScatterWindDeformKey,
    ScatterWindDeformLedger, ScatterWindDeformParamsWord, ScatterWindDeformPlan,
    ScatterWindDeformRebuildReason, ScatterWindDeformRecordWord, ScatterWindDeformReleased,
    ScatterWindDeformResident, ScatterWindDeformVertexWord, SCATTER_WIND_DEFORM_ABI_VERSION,
    SCATTER_WIND_DEFORM_BLEND_MIDPOINT_BOUND, SCATTER_WIND_DEFORM_CPU_GPU_DISPLACEMENT_BOUND_MM,
    SCATTER_WIND_DEFORM_DIRECTION_TOLERANCE_Q15, SCATTER_WIND_DEFORM_ENTRY,
    SCATTER_WIND_DEFORM_INSTANCE_BYTES, SCATTER_WIND_DEFORM_INSTANCE_FLAG_STILL,
    SCATTER_WIND_DEFORM_INSTANCE_WORDS, SCATTER_WIND_DEFORM_MAX_BEND_MM,
    SCATTER_WIND_DEFORM_MAX_HEIGHT_MM, SCATTER_WIND_DEFORM_MAX_VERTEX_RADIUS_MM,
    SCATTER_WIND_DEFORM_MAX_VERTICES_PER_INSTANCE, SCATTER_WIND_DEFORM_PARAMS_BYTES,
    SCATTER_WIND_DEFORM_PARAM_FLAG_LOD_B_PRESENT, SCATTER_WIND_DEFORM_Q15_MAX,
    SCATTER_WIND_DEFORM_Q15_ONE, SCATTER_WIND_DEFORM_RECORD_BYTES,
    SCATTER_WIND_DEFORM_RECORD_FLAG_BENDED, SCATTER_WIND_DEFORM_RECORD_FLAG_LOD_B_USED,
    SCATTER_WIND_DEFORM_RECORD_FLAG_PROCESSED, SCATTER_WIND_DEFORM_RECORD_FLAG_STILL_INSTANCE,
    SCATTER_WIND_DEFORM_RECORD_WORDS, SCATTER_WIND_DEFORM_VERTEX_BYTES,
    SCATTER_WIND_DEFORM_VERTEX_WORDS, SCATTER_WIND_DEFORM_WEIGHT_ONE, SCATTER_WIND_DEFORM_WGSL,
    SCATTER_WIND_DEFORM_WORKGROUP,
};

#[cfg(feature = "gpu")]
mod terrain_lod_morph;

#[cfg(feature = "gpu")]
pub use terrain_lod_morph::{
    GpuTerrainLodMorph, MorphBandShape, MorphLadderWeight, TerrainLodMorphBatch,
    TerrainLodMorphBudget, TerrainLodMorphError, TerrainLodMorphVertex,
    TERRAIN_LOD_MORPH_ABI_VERSION, TERRAIN_LOD_MORPH_ENTRY, TERRAIN_LOD_MORPH_MAX_ABS_COORDINATE,
    TERRAIN_LOD_MORPH_MAX_DELTA, TERRAIN_LOD_MORPH_MAX_RATIO, TERRAIN_LOD_MORPH_MAX_VERTICES,
    TERRAIN_LOD_MORPH_PARAMS_BYTES, TERRAIN_LOD_MORPH_RECORD_BYTES, TERRAIN_LOD_MORPH_VERTEX_BYTES,
    TERRAIN_LOD_MORPH_VERTEX_WORDS, TERRAIN_LOD_MORPH_WGSL, TERRAIN_LOD_MORPH_WORKGROUP,
};

#[cfg(any(feature = "terrain_scatter", feature = "planet_terrain_rhi"))]
mod terrain_lod_morph_residency;

#[cfg(any(feature = "terrain_scatter", feature = "planet_terrain_rhi"))]
pub use terrain_lod_morph_residency::{
    TerrainLodMorphBandKey, TerrainLodMorphCache, TerrainLodMorphChange, TerrainLodMorphGpuBand,
    TerrainLodMorphPlan, TerrainLodMorphRebuildReason, TerrainLodMorphReleasedBand,
    TerrainLodMorphResidency, TerrainLodMorphResidencyBudget, TerrainLodMorphResidencyError,
    TerrainLodMorphResidentBand,
};

#[cfg(feature = "terrain_scatter")]
mod planet_placement;

#[cfg(feature = "placement_rhi")]
pub mod planet_placement_rhi;

#[cfg(feature = "placement_rhi")]
pub mod planet_placement_draw;

#[cfg(feature = "planet_terrain_rhi")]
pub mod planet_terrain_rhi;

#[cfg(feature = "planet_terrain_rhi")]
pub mod planet_terrain_render_graph;

#[cfg(feature = "planet_terrain_rhi")]
pub mod planet_terrain_plan_graph;

#[cfg(feature = "planet_terrain_rhi")]
pub use planet_terrain_plan_graph::{
    build_planet_terrain_frame_graph, planet_terrain_plan_command_count,
    PlanetTerrainPlanAdmission, PlanetTerrainPlanBudget, PlanetTerrainPlanBuffers,
    PlanetTerrainPlanCaps, PlanetTerrainPlanFrame, PlanetTerrainPlanGraphError,
    PlanetTerrainPlanRecords, PLANET_TERRAIN_PLAN_CLEAR_PASS_NAME,
    PLANET_TERRAIN_PLAN_COMMANDS_PER_DRAW, PLANET_TERRAIN_PLAN_PASS_NAME,
    PLANET_TERRAIN_PLAN_RECORD_STRIDE,
};

#[cfg(feature = "planet_terrain_rhi")]
pub mod planet_terrain_frame;

#[cfg(feature = "planet_terrain_rhi")]
pub use planet_terrain_frame::{planet_terrain_candidate_verdict, PlanetTerrainRejection};

#[cfg(feature = "planet_terrain_rhi")]
pub mod planet_terrain_hzb;

#[cfg(feature = "planet_terrain_rhi")]
pub use planet_terrain_hzb::{
    PlanetTerrainHzbFeed, PlanetTerrainHzbStats, PlanetTerrainHzbTile, TerrainHzbDepthScale,
};

#[cfg(feature = "planet_terrain_rhi")]
pub mod terrain_occlusion;

#[cfg(feature = "planet_terrain_rhi")]
pub mod terrain_cull;

#[cfg(feature = "planet_terrain_rhi")]
pub mod terrain_hzb;

#[cfg(feature = "planet_terrain_rhi")]
pub use terrain_cull::{
    terrain_cull_plan_from_packed, terrain_cull_reference, terrain_cull_rejects,
    terrain_cull_routed, terrain_cull_routed_with_hzb, terrain_cull_verdicts, GpuTerrainCull,
    TerrainCullAdmission, TerrainCullBudget, TerrainCullCandidate, TerrainCullCandidateWords,
    TerrainCullConfig, TerrainCullCounters, TerrainCullError, TerrainCullFallbackReason,
    TerrainCullHzbLedgers, TerrainCullIndirectRecord, TerrainCullOutcome, TerrainCullPacked,
    TerrainCullPlan, TerrainCullRect, TerrainCullUniform, TerrainCullWord,
    TERRAIN_CULL_ABI_VERSION, TERRAIN_CULL_CANDIDATE_BYTES, TERRAIN_CULL_CANDIDATE_ENTRY,
    TERRAIN_CULL_CANDIDATE_ROWS, TERRAIN_CULL_CANDIDATE_WORDS, TERRAIN_CULL_COMPACT_ENTRY,
    TERRAIN_CULL_COMPACT_WORKGROUP, TERRAIN_CULL_COUNT_BYTES,
    TERRAIN_CULL_DEFAULT_CENTER_MAGNITUDE, TERRAIN_CULL_DEFAULT_NORMAL_MAGNITUDE,
    TERRAIN_CULL_DEFAULT_PLANE_DISTANCE, TERRAIN_CULL_DEPTH_FAR, TERRAIN_CULL_FIXED_UNIT,
    TERRAIN_CULL_FRACTION_BITS, TERRAIN_CULL_HZB_ENTRY, TERRAIN_CULL_INDIRECT_BYTES,
    TERRAIN_CULL_INDIRECT_WORDS, TERRAIN_CULL_MAX_MAGNITUDE, TERRAIN_CULL_PLANE_COUNT,
    TERRAIN_CULL_ROUNDING_UNIT, TERRAIN_CULL_UNIFORM_BYTES, TERRAIN_CULL_UNIFORM_ROWS,
    TERRAIN_CULL_WGSL, TERRAIN_CULL_WORKGROUP,
};

#[cfg(feature = "planet_terrain_rhi")]
pub use terrain_hzb::{
    terrain_hzb_depth_sampling_from_target, terrain_hzb_depth_word, GpuTerrainHzbChain,
    GpuTerrainHzbDepthPrepass, TerrainHzbAdmission, TerrainHzbBudget, TerrainHzbChain,
    TerrainHzbCounters, TerrainHzbDepthAdmission, TerrainHzbDepthBudget, TerrainHzbDepthCounters,
    TerrainHzbDepthError, TerrainHzbDepthGraphTarget, TerrainHzbDepthSampling,
    TerrainHzbDepthTarget, TerrainHzbError, TerrainHzbLayout, TerrainHzbReadback,
    TerrainHzbVerdict, TERRAIN_HZB_ABI_VERSION, TERRAIN_HZB_CELL_WORDS, TERRAIN_HZB_DEPTH_ENTRY,
    TERRAIN_HZB_DEPTH_FAR, TERRAIN_HZB_DEPTH_MAX_SAMPLES, TERRAIN_HZB_DEPTH_MAX_SOURCE,
    TERRAIN_HZB_DEPTH_MSAA_ENTRY, TERRAIN_HZB_DEPTH_MSAA_WGSL, TERRAIN_HZB_DEPTH_UNIFORM_BYTES,
    TERRAIN_HZB_DEPTH_WGSL, TERRAIN_HZB_LAYOUT_ROW, TERRAIN_HZB_MAX_CELLS, TERRAIN_HZB_MAX_LEVELS,
    TERRAIN_HZB_QUERY_CELLS, TERRAIN_HZB_REDUCE_ENTRY, TERRAIN_HZB_WGSL, TERRAIN_HZB_WORD_BYTES,
    TERRAIN_HZB_WORKGROUP,
};

#[cfg(feature = "gpu")]
pub mod scatter_cull;

#[cfg(feature = "gpu")]
pub use scatter_cull::{
    scatter_cull_plan_from_packed, scatter_cull_rejects, scatter_cull_routed,
    scatter_cull_state_bytes, scatter_cull_verdicts, GpuScatterCull, ScatterBounds,
    ScatterCullAdmission, ScatterCullBudget, ScatterCullCandidateWords, ScatterCullConfig,
    ScatterCullCounters, ScatterCullError, ScatterCullFallbackReason, ScatterCullGroup,
    ScatterCullGroupEntry, ScatterCullIndirectRecord, ScatterCullInstance, ScatterCullOutcome,
    ScatterCullPacked, ScatterCullPlan, ScatterCullReadback, ScatterCullRect, ScatterCullUniform,
    ScatterCullWord, SCATTER_CULL_ABI_VERSION, SCATTER_CULL_CANDIDATE_BYTES,
    SCATTER_CULL_CANDIDATE_ENTRY, SCATTER_CULL_CANDIDATE_ROWS, SCATTER_CULL_CANDIDATE_WORDS,
    SCATTER_CULL_COMPACT_ENTRY, SCATTER_CULL_COMPACT_WORKGROUP, SCATTER_CULL_COUNT_BYTES,
    SCATTER_CULL_DEFAULT_CENTER_MAGNITUDE, SCATTER_CULL_DEFAULT_NORMAL_MAGNITUDE,
    SCATTER_CULL_DEFAULT_PLANE_DISTANCE, SCATTER_CULL_DEPTH_FAR, SCATTER_CULL_FIXED_UNIT,
    SCATTER_CULL_FLAG_OCCLUDER_RECT, SCATTER_CULL_FRACTION_BITS, SCATTER_CULL_GROUP_BYTES,
    SCATTER_CULL_GROUP_STATE_BYTES, SCATTER_CULL_GROUP_WORDS, SCATTER_CULL_INDIRECT_BYTES,
    SCATTER_CULL_INDIRECT_WORDS, SCATTER_CULL_MAX_MAGNITUDE, SCATTER_CULL_PLANE_COUNT,
    SCATTER_CULL_ROUNDING_UNIT, SCATTER_CULL_UNIFORM_BYTES, SCATTER_CULL_UNIFORM_ROWS,
    SCATTER_CULL_WGSL, SCATTER_CULL_WORKGROUP,
};

// The merged frame draw plan spans both classes, so it needs the module that
// owns the terrain tile kernel, exactly as `terrain_cull` itself does.
#[cfg(feature = "planet_terrain_rhi")]
pub mod frame_draw_plan;

#[cfg(feature = "planet_terrain_rhi")]
pub use frame_draw_plan::{
    frame_draw_group_state_bytes, frame_draw_group_table_bytes, frame_draw_instance_rejects,
    frame_draw_plan, frame_draw_plan_from_packed, frame_draw_plan_from_packed_classes,
    frame_draw_plan_pack, frame_draw_plan_routed, frame_draw_record_bytes,
    frame_draw_slot_plane_bytes, frame_draw_tile_rejects, FrameDrawClasses,
    FrameDrawFallbackReason, FrameDrawFrame, FrameDrawLayout, FrameDrawPlan,
    FrameDrawPlanAdmission, FrameDrawPlanBudget, FrameDrawPlanCounters, FrameDrawPlanError,
    FrameDrawPlanOutcome, FrameDrawPlanPacked, FrameDrawPlanReadback, FrameDrawRecord,
    FrameDrawUniform, FrameDrawWord, FrameView, GpuFrameDrawPlan, FRAME_DRAW_PLAN_ABI_VERSION,
    FRAME_DRAW_PLAN_BINDING_COUNT, FRAME_DRAW_PLAN_CANDIDATE_BYTES,
    FRAME_DRAW_PLAN_CANDIDATE_WORDS, FRAME_DRAW_PLAN_CLEAR_ENTRY,
    FRAME_DRAW_PLAN_COMPACT_WORKGROUP, FRAME_DRAW_PLAN_COUNT_BYTES, FRAME_DRAW_PLAN_COUNT_WORDS,
    FRAME_DRAW_PLAN_GROUP_BYTES, FRAME_DRAW_PLAN_GROUP_STATE_BYTES, FRAME_DRAW_PLAN_GROUP_WORDS,
    FRAME_DRAW_PLAN_INDIRECT_BYTES, FRAME_DRAW_PLAN_INSTANCE_BYTES, FRAME_DRAW_PLAN_RECORD_WORDS,
    FRAME_DRAW_PLAN_SCATTER_COMPACT_ENTRY, FRAME_DRAW_PLAN_SCATTER_ENTRY,
    FRAME_DRAW_PLAN_SHARED_INDIRECT_BYTES, FRAME_DRAW_PLAN_SLOT_PLANES, FRAME_DRAW_PLAN_TILE_BYTES,
    FRAME_DRAW_PLAN_TILE_COMPACT_ENTRY, FRAME_DRAW_PLAN_TILE_ENTRY, FRAME_DRAW_PLAN_UNIFORM_BYTES,
    FRAME_DRAW_PLAN_UNIFORM_ROWS, FRAME_DRAW_PLAN_WGSL, FRAME_DRAW_PLAN_WORKGROUP,
};

#[cfg(all(test, feature = "terrain_scatter"))]
#[path = "planet_placement_fixed_math.rs"]
mod planet_placement_fixed_math;

#[cfg(feature = "terrain_scatter")]
pub use planet_placement::{
    GpuPlanetPlacement, GpuPlanetPlacementBufferSnapshot, GpuPlanetPlacementCacheKey,
    GpuPlanetPlacementError, GpuPlanetPlacementRegistrationSnapshot,
    GpuPlanetPlacementStageSnapshot, GpuPlanetPlacementWorkBudget,
};

#[cfg(feature = "terrain_scatter")]
mod planet_placement_deletion;

#[cfg(feature = "terrain_scatter")]
pub use planet_placement_deletion::{
    GpuPlanetPlacementDeletionCacheKey, GpuPlanetPlacementDeletionCapacity,
    GpuPlanetPlacementDeletionError, GpuPlanetPlacementDeletionUploadStats,
    GpuPlanetPlacementDeletionWorkBudget, GpuPlanetPlacementDeletions,
    GPU_PLANET_PLACEMENT_DELETION_KEY_ABI_VERSION, GPU_PLANET_PLACEMENT_DELETION_VERSION,
};

#[cfg(feature = "terrain_scatter")]
pub use heightfield_placement_deletion::{
    GpuHeightfieldPlacementDeletionCacheKey, GpuHeightfieldPlacementDeletionCapacity,
    GpuHeightfieldPlacementDeletionError, GpuHeightfieldPlacementDeletionRegistrationSnapshot,
    GpuHeightfieldPlacementDeletionUploadStats, GpuHeightfieldPlacementDeletionWorkBudget,
    GpuHeightfieldPlacementDeletions, GPU_HEIGHTFIELD_PLACEMENT_DELETION_KEY_ABI_VERSION,
    GPU_HEIGHTFIELD_PLACEMENT_DELETION_VERSION,
};

pub mod water_surface;

pub mod water_render_graph;

pub mod water_shading;

pub mod water_shading_pass;

#[cfg(feature = "gpu")]
mod water_shading_gpu;

#[cfg(feature = "gpu")]
mod water_surface_gpu;

#[cfg(feature = "gpu")]
pub use water_surface_gpu::{
    GpuWaterSurface, WATER_SURFACE_DISPATCH_BYTES, WATER_SURFACE_VERTEX_BYTES_PER_RECORD,
    WATER_SURFACE_VERTICES_PER_RECORD, WATER_SURFACE_WGSL,
};

pub use water_surface::{
    cell_level_mm, cell_surface, column_mm, corner_lattice, corner_level_mm, corner_levels_mm,
    corner_mm, half_width_mm, plan, plan_and_admit, WaterCellCoord, WaterCellSample,
    WaterCellSurface, WaterCornerKey, WaterSurfaceBudget, WaterSurfaceBuilder,
    WaterSurfaceCellRecord, WaterSurfaceError, WaterSurfaceInput, WaterSurfaceMesh,
    WaterSurfacePlan, WaterSurfaceProfile, WaterSurfaceReach, WaterSurfaceStrip,
    WaterSurfaceVertex, WaterSurfaceWorld, WATER_SURFACE_ABI_VERSION, WATER_SURFACE_CELL_BYTES,
    WATER_SURFACE_CELL_FLAGS, WATER_SURFACE_CELL_FLAG_CHANNEL, WATER_SURFACE_CELL_FLAG_POND,
    WATER_SURFACE_CELL_RECORD_BYTES, WATER_SURFACE_CELL_WORDS, WATER_SURFACE_CORNER_COUNT,
    WATER_SURFACE_ENTRY, WATER_SURFACE_INDICES_PER_CELL, WATER_SURFACE_MAX_ABS_COORD,
    WATER_SURFACE_MAX_ABS_ELEVATION, WATER_SURFACE_MAX_ACCUMULATION, WATER_SURFACE_MAX_CELL_MM,
    WATER_SURFACE_MAX_DEPTH_MM, WATER_SURFACE_MAX_ELEVATION_MM, WATER_SURFACE_MAX_FLOW_GAIN_MM,
    WATER_SURFACE_MAX_HALF_WIDTH_MM, WATER_SURFACE_MAX_WATER_UNITS, WATER_SURFACE_MIN_CELL_MM,
    WATER_SURFACE_QUAD_INDICES, WATER_SURFACE_STRIP_BYTES, WATER_SURFACE_STRIP_KINDS,
    WATER_SURFACE_STRIP_KIND_POND, WATER_SURFACE_STRIP_KIND_REACH, WATER_SURFACE_STRIP_NO_REACH,
    WATER_SURFACE_STRIP_WORDS, WATER_SURFACE_UNIFORM_BYTES, WATER_SURFACE_VERTEX_BYTES,
    WATER_SURFACE_VERTEX_FLAGS, WATER_SURFACE_VERTEX_WORDS, WATER_SURFACE_VERTICES_PER_CELL,
    WATER_SURFACE_WORKGROUP, WATER_SURFACE_WORK_PER_CELL, WATER_SURFACE_WORK_PER_SAMPLE,
    WATER_SURFACE_WORK_PER_TRIANGLE,
};

#[cfg(feature = "gpu")]
pub use water_shading_gpu::{
    GpuWaterShading, WATER_SHADING_RECORD_BYTES_PER_CELL, WATER_SHADING_WGSL,
};

pub use water_shading_pass::{
    build_water_shading_render_graph, plan_water_shading_frame, water_shading_pass_command_count,
    WaterShadingCellGrid, WaterShadingImportedBuffer, WaterShadingPassBudget,
    WaterShadingPassError, WaterShadingPassFrame, WaterShadingPassPlan, WaterShadingPassStage,
    WaterShadingPassStyle, WaterShadingPassTargets, WaterShadingPassUniform, WaterShadingSource,
    WaterShadingTarget, WATER_SHADING_PASS_AMBIENT_Q16, WATER_SHADING_PASS_BASE_Q16,
    WATER_SHADING_PASS_BIND_COMMANDS, WATER_SHADING_PASS_BUFFERS, WATER_SHADING_PASS_DIFFUSE_Q16,
    WATER_SHADING_PASS_DRY_SLOT, WATER_SHADING_PASS_FRAGMENT_ENTRY, WATER_SHADING_PASS_GRID_BYTES,
    WATER_SHADING_PASS_INDEX_BYTES, WATER_SHADING_PASS_LIGHT_Q16, WATER_SHADING_PASS_NAME,
    WATER_SHADING_PASS_Q16_ONE, WATER_SHADING_PASS_RECORD_BYTES, WATER_SHADING_PASS_SKY_Q16,
    WATER_SHADING_PASS_UNIFORM_BYTES, WATER_SHADING_PASS_UNIFORM_LANE_BYTES,
    WATER_SHADING_PASS_VERTEX_ENTRY, WATER_SHADING_PASS_WGSL,
};

pub use water_shading::{
    cos_theta_q16, schlick_fresnel_q16, unit_normal_q16, validate_cell_mm, validate_f0_q16,
    WaterShadingAttributes, WaterShadingBudget, WaterShadingCellRecord, WaterShadingError,
    WaterShadingField, WaterShadingPlan, WaterShadingRecord, WaterShadingView,
    WATER_SHADING_ABI_VERSION, WATER_SHADING_CELL_RECORD_BYTES, WATER_SHADING_CELL_WORDS,
    WATER_SHADING_COS_ERROR_Q16, WATER_SHADING_DEFAULT_F0_Q16, WATER_SHADING_ENTRY,
    WATER_SHADING_FRESNEL_ERROR_Q16, WATER_SHADING_LEVELS_PER_CELL, WATER_SHADING_MAX_ABS_COORD,
    WATER_SHADING_MAX_DIRECTION_MM, WATER_SHADING_MAX_NEIGHBOUR_DELTA_MM,
    WATER_SHADING_NORMAL_COMPONENT_ERROR_Q16, WATER_SHADING_NORMAL_LENGTH_ERROR_Q16,
    WATER_SHADING_Q15_ONE, WATER_SHADING_Q16_ONE, WATER_SHADING_RECORD_BYTES,
    WATER_SHADING_RECORD_FLAGS, WATER_SHADING_RECORD_WORDS, WATER_SHADING_SIDES,
    WATER_SHADING_SIDE_COUNT, WATER_SHADING_SIDE_STEPS, WATER_SHADING_SIDE_X_MINUS,
    WATER_SHADING_SIDE_X_PLUS, WATER_SHADING_SIDE_Z_MINUS, WATER_SHADING_SIDE_Z_PLUS,
    WATER_SHADING_SQRT_STEPS, WATER_SHADING_UNIFORM_BYTES, WATER_SHADING_VERTICES_PER_CELL,
    WATER_SHADING_WORKGROUP, WATER_SHADING_WORK_PER_CELL,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> VisibilityInput {
        VisibilityInput::new(
            [0.0, 0.0, 0.0],
            [
                FrustumPlane::new([1.0, 0.0, 0.0], 10.0),
                FrustumPlane::new([-1.0, 0.0, 0.0], 10.0),
                FrustumPlane::new([0.0, 1.0, 0.0], 10.0),
                FrustumPlane::new([0.0, -1.0, 0.0], 10.0),
                FrustumPlane::new([0.0, 0.0, 1.0], 10.0),
                FrustumPlane::new([0.0, 0.0, -1.0], 10.0),
            ],
            1080,
            100.0,
        )
    }

    #[test]
    fn visible_and_rejected_proxies_have_stable_words() {
        let camera = input();
        let visible = ProxyInstance::new(7, 3, [0.0, 0.0, 2.0], 0.5, 1.0, 100.0);
        let outside = ProxyInstance::new(8, 3, [20.0, 0.0, 2.0], 0.5, 1.0, 100.0);

        let a = camera.evaluate(&visible);
        let b = camera.evaluate(&outside);

        assert!(a.visible);
        assert_eq!(a.proxy_id, 7);
        assert_eq!(a.words()[0], 1);
        assert!(!b.visible);
        assert_eq!(b.words(), [0, 0, 0, 8]);
    }

    #[test]
    fn disabled_proxy_flag_culls_without_changing_identity() {
        let camera = input();
        let mut proxy = ProxyInstance::new(19, 3, [0.0, 0.0, 2.0], 0.5, 1.0, 100.0);
        proxy.flags = PROXY_FLAG_DISABLED;
        let output = camera.evaluate(&proxy);
        assert_eq!(output.words(), [0, 0, 0, 19]);
        proxy.flags |= 1 << 7;
        assert_eq!(camera.evaluate(&proxy).words(), [0, 0, 0, 19]);
    }

    #[test]
    fn lod_thresholds_and_error_quantisation_are_deterministic() {
        let camera = VisibilityInput::new(
            [0.0, 0.0, 0.0],
            [
                FrustumPlane::new([1.0, 0.0, 0.0], 1_000.0),
                FrustumPlane::new([-1.0, 0.0, 0.0], 1_000.0),
                FrustumPlane::new([0.0, 1.0, 0.0], 1_000.0),
                FrustumPlane::new([0.0, -1.0, 0.0], 1_000.0),
                FrustumPlane::new([0.0, 0.0, 1.0], 1_000.0),
                FrustumPlane::new([0.0, 0.0, -1.0], 1_000.0),
            ],
            256,
            1.0,
        );
        let proxy = ProxyInstance::new(9, 0, [0.0, 0.0, 1.0], 0.1, 1.0, 100.0);
        let output = camera.evaluate(&proxy);
        assert_eq!(output.lod, 0);
        assert_eq!(output.error_quantized, 32768);
        assert_eq!(output.words()[2], 32768);
        assert_eq!(LOD_THRESHOLDS, [64.0, 16.0, 4.0]);
    }

    #[test]
    fn soa_packing_preserves_order_and_uses_little_endian_words() {
        let proxies = [
            ProxyInstance::new(11, 2, [1.0, 2.0, 3.0], 4.0, 5.0, 6.0),
            ProxyInstance::new(12, 2, [-1.0, 0.0, 0.5], 0.25, 7.0, 8.0),
        ];
        let soa = ProxySoa::from_proxies(&proxies).expect("valid proxy array");
        let packed = soa.pack_le();

        assert_eq!(soa.len(), 2);
        assert_eq!(&packed.metadata[0..4], &11_u32.to_le_bytes());
        assert_eq!(&packed.metadata[16..20], &12_u32.to_le_bytes());
        assert_eq!(&packed.positions[0..4], &1.0_f32.to_bits().to_le_bytes());
        assert_eq!(&packed.errors[0..4], &5.0_f32.to_bits().to_le_bytes());
    }

    #[test]
    fn invalid_non_finite_proxy_is_rejected_before_upload() {
        let proxy = ProxyInstance::new(1, 0, [f32::NAN, 0.0, 0.0], 1.0, 1.0, 1.0);
        let error = ProxySoa::from_proxies(&[proxy]).expect_err("NaN is not a GPU contract value");
        assert!(error.contains("finite"));
    }

    #[test]
    fn cluster_columns_preserve_every_field_in_input_order() {
        let clusters = [
            Cluster {
                cluster_id: 9,
                first_proxy: 3,
                proxy_count: 5,
                center: [1.0, 2.0, 3.0],
                radius: 4.0,
                geometric_error: 7.25,
            },
            Cluster {
                cluster_id: 2,
                first_proxy: 8,
                proxy_count: 1,
                center: [-3.0, 0.0, 2.0],
                radius: 0.5,
                geometric_error: 0.125,
            },
        ];
        let soa = ClusterSoa::from_clusters(&clusters).unwrap();
        for (index, cluster) in clusters.iter().enumerate() {
            assert_eq!(
                soa.spans[index],
                [
                    cluster.cluster_id,
                    cluster.first_proxy,
                    cluster.proxy_count,
                    cluster.geometric_error.to_bits()
                ]
            );
            assert_eq!(
                soa.bounds[index],
                [
                    cluster.center[0],
                    cluster.center[1],
                    cluster.center[2],
                    cluster.radius
                ]
            );
        }
    }
}
