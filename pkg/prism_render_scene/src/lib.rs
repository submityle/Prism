//! Prism's retained scene contracts and the legacy renderer adapter.

#![expect(
    missing_docs,
    reason = "The experimental integration API is still evolving."
)]

extern crate alloc;

pub mod fabric_domains;
#[cfg(feature = "legacy-bevy")]
pub mod hair_raster;
mod native_scene;
pub mod particle;

#[cfg(feature = "legacy-bevy")]
mod buffers;
#[cfg(feature = "legacy-bevy")]
mod cloth;
#[cfg(feature = "legacy-bevy")]
mod compare;
#[cfg(feature = "legacy-bevy")]
mod completion;
#[cfg(feature = "legacy-bevy")]
mod consumer;
#[cfg(feature = "legacy-bevy")]
pub(crate) mod decal;
#[cfg(feature = "legacy-bevy")]
mod diagnostics;
#[cfg(feature = "legacy-bevy")]
mod extract;
#[cfg(feature = "legacy-bevy")]
mod fabric_frame;
#[cfg(feature = "legacy-bevy")]
pub mod fabric_runtime;
#[cfg(feature = "legacy-bevy")]
mod geometry;
#[cfg(feature = "legacy-bevy")]
mod gpu;
#[cfg(feature = "legacy-bevy")]
mod material;
#[cfg(feature = "legacy-bevy")]
mod opaque;
#[cfg(feature = "legacy-bevy")]
mod plugin;
#[cfg(feature = "legacy-bevy")]
mod raytrace;
#[cfg(feature = "legacy-bevy")]
mod scene;
#[cfg(feature = "legacy-bevy")]
#[path = "lighting/mod.rs"]
mod scene_lighting;
#[cfg(feature = "legacy-bevy")]
pub(crate) use scene_lighting as lighting;
#[cfg(feature = "legacy-bevy")]
mod shading;
#[cfg(feature = "legacy-bevy")]
mod visibility;
#[cfg(feature = "legacy-bevy")]
mod water;

#[cfg(feature = "legacy-bevy")]
pub use buffers::{
    GpuSceneBuffers, RenderGpuSceneBounds, RenderGpuSceneInstance, RenderGpuSceneTransform,
};
#[cfg(feature = "legacy-bevy")]
pub use cloth::{
    ClothGarment, ClothGarmentBuilder, ClothReducedMesh, ClothReducedMeshBuilder, ClothTeleportMode,
};
#[cfg(feature = "legacy-bevy")]
pub use compare::GpuSceneParityDiagnostics;
#[cfg(feature = "legacy-bevy")]
pub use completion::GpuCompletionTracker;
#[cfg(feature = "legacy-bevy")]
pub use consumer::{GpuSceneBufferBindings, GpuSceneReader};
#[cfg(feature = "legacy-bevy")]
pub use diagnostics::{GpuSceneDiagnostics, GpuSceneUploadSettings};
#[cfg(feature = "legacy-bevy")]
pub use extract::{
    ExtractedSceneInstance, GpuSceneInstanceAddress, PrismGpuSceneEntity, PrismGpuSceneLod,
    PrismGpuSceneLodSet,
};
#[cfg(feature = "legacy-bevy")]
pub use fabric_domains::owners::{
    DecalFabricInput, DecalRenderWorldOwner, DomainOwnerMutationError,
    FabricDomainExtractionDiagnostics, FabricDomainOwnerDiagnostics,
    FabricDomainOwnerProducerError, HairFabricInput, HairRenderWorldOwner, OwnedDecalDomainObject,
    OwnedHairDomainObject, OwnedVolumeDomainObject, VolumeRenderWorldOwner,
};
#[cfg(feature = "legacy-bevy")]
pub use fabric_frame::{
    build_render_fabric_frame, build_render_fabric_frame_with_particles, frame_render_item,
    FabricDomainAggregationError, FabricDomainAggregationStatus, FabricDomainContributions,
    RenderFabricFrame, RenderFabricFrameError, RenderFabricSystems, SURFACE_BOUNDS_PAYLOAD_ROLE,
};
#[cfg(feature = "legacy-bevy")]
pub use geometry::{
    build_shading_geometry, GeometryBindGroup, RenderGeometryRegistry, RenderShadingGeometry,
    RenderShadingGeometryBuffers, RenderShadingGeometryEntry, RenderShadingGeometryHeader,
    RenderShadingGeometryRegistry, RenderShadingPrimitive, RenderShadingVertex,
    ShadingGeometryBuildError, SHADING_GEOMETRY_FLAG_ACTIVE, SHADING_GEOMETRY_FLAG_INVALID,
    SHADING_GEOMETRY_FLAG_MISSING_NORMAL, SHADING_GEOMETRY_FLAG_MISSING_TANGENT,
    SHADING_GEOMETRY_FLAG_MISSING_UV,
};
#[cfg(feature = "legacy-bevy")]
pub use gpu::rhi::{
    init_scene_rhi, SceneRhi, SceneRhiBuffer, SceneRhiImportedBindGroup, SceneRhiImportedBuffer,
    SceneRhiImportedComputePipeline, SceneRhiTexture, SceneRhiTextureView,
};
#[cfg(feature = "legacy-bevy")]
pub use gpu::{PrismGpu, PrismGpuInitError, PrismGpuPlugin};
#[cfg(feature = "legacy-bevy")]
pub use material::{
    BindlessHeapStats, BindlessSlot, BindlessTextureHeap, MaterialBindGroup,
    MaterialBufferBindings, MaterialReader, MaterialTextureArrays,
    MaterialVirtualTextureAtlasConfig, MaterialVirtualTextureAtlasError,
    MaterialVirtualTextureGpuBundle, MaterialVirtualTextureGpuConfig,
    MaterialVirtualTextureResourceSizes, PrismMaterialDiagnostics, PrismMaterialPlugin,
    MATERIAL_VIRTUAL_TEXTURE_ENTRY_STRIDE, MATERIAL_VIRTUAL_TEXTURE_ENTRY_WORDS,
    MAX_BINDLESS_TEXTURES,
};
pub use native_scene::{
    NativeRenderScene, NativeRenderScenePlugin, NativeSceneError, NativeSceneInsertBatch,
    DEFAULT_NATIVE_SCENE_CAPACITY,
};
#[cfg(feature = "legacy-bevy")]
pub use opaque::{
    GpuSceneDebugView, GpuSceneOpaqueEnabled, GpuSceneOpaqueIndirectEnabled,
    PrismGpuSceneOpaquePlugin,
};
pub use particle::{
    ParticleExtractBatch, ParticleFabricError, ParticleFabricFrame, ParticleInstanceKey,
    ParticleInstanceSnapshot, PARTICLE_INSTANCE_PAYLOAD_ROLE,
};
#[cfg(feature = "legacy-bevy")]
pub use plugin::{GpuSceneMode, PrismGpuScenePlugin};
#[cfg(feature = "legacy-bevy")]
pub use scene::RenderGpuScene;
#[cfg(feature = "legacy-bevy")]
pub use scene_lighting::{
    CanonicalLightingDiagnostics, CanonicalLightingScene, NativeLightRejection,
};
#[cfg(feature = "legacy-bevy")]
pub use shading::composition;
#[cfg(feature = "legacy-bevy")]
pub use shading::response_gpu;
#[cfg(feature = "legacy-bevy")]
pub use shading::texel_cache;
#[cfg(feature = "legacy-bevy")]
pub use shading::{
    PrismShadingDiagnostics, PrismShadingPlugin, PrismShadingSettings,
    PrismVolumetricCloudsSettings,
};
#[cfg(feature = "legacy-bevy")]
pub use visibility::{
    PrismVisibilityDiagnostics, PrismVisibilityPlugin, UnifiedVisibilityEnabled,
    UnifiedVisibilityReader,
};
#[cfg(feature = "legacy-bevy")]
pub use water::{
    CoastlinePreset, FlipPoolPreset, LakeInflow, LakePreset, OceanPreset, PbfPoolPreset,
    RiverControlPoint, RiverPreset, ShallowWaterPreset, WaterBody,
};

#[cfg(all(test, feature = "legacy-bevy"))]
mod tests;
