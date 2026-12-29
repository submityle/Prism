//! # `prism_render_app`
//!
//! The integration seam that wires the RHI-backed render spine
//! ([`prism_render_runtime`]) into the application shell ([`prism_app`]) as a
//! dedicated **render sub-app**. It is the in-house replacement for the host
//! role `bevy_render`'s `RenderApp` used to play: the place that owns the GPU
//! device, drives a frame graph every frame, and is fed each frame by a
//! one-way extract from the authoritative simulation world.
//!
//! ## The boundary
//!
//! The design splits the app into a main sub-app (authoritative simulation) and
//! an ordered set of secondary sub-apps, of which the render sub-app is the
//! archetype (design §9, §25.2). This crate draws that boundary explicitly:
//!
//! - **GPU state lives in the render world.** [`PrismRenderPlugin`] brings up a
//!   [`RenderRuntime`](prism_render_runtime::RenderRuntime) and installs it as a
//!   resource on the render sub-app's world, together with the offscreen frame
//!   [`RenderTarget`] and per-frame [`RenderFrameStats`]. The main world never
//!   names a device, a queue, or a texture.
//! - **The main world only publishes intent.** A [`RenderIntent`] resource on
//!   the main world is the single source of truth for the frame's size; the
//!   extract step copies it into a [`RenderRecord`] on the render world.
//! - **The render world renders.** A [`Render`] schedule holds the system that
//!   builds and executes the frame graph, and a small driver in the render
//!   sub-app's `Last` phase runs that schedule each frame.
//!
//! ## Backend-agnostic
//!
//! [`PrismRenderPlugin`] is generic over the RHI
//! [`Instance`](prism_render_driver::Instance) backend, so a real
//! app constructs it with the shipped wgpu backend while tests construct it with
//! the headless null backend — no window, no GPU, no driver. Switching backends
//! is constructing the plugin with a different `Instance`; nothing in this crate
//! changes.
//!
//! ## Example
//!
//! ```no_run
//! use prism_app::prelude::*;
//! use prism_render_app::prelude::*;
//! use prism_render_driver_wgpu::WgpuInstance;
//!
//! let mut app = App::new();
//! app.add_plugins(PrismRenderPlugin::new(WgpuInstance::new()));
//! // ... add gameplay systems ...
//! app.update(); // each update extracts and renders one frame
//! ```
//!
//! ## Scope
//!
//! This crate owns the render-app seam and the executable frame-graph path. It
//! keeps backend/device state in the render world while geometry, materials,
//! lighting, and post-processing are added as declared passes on the same
//! `Render` schedule. A provider must register every response module/package
//! identity before a specialized pipeline can enter the cold-cache lifecycle;
//! missing mappings are reported as loud errors rather than silently losing
//! residency accounting.
#![forbid(unsafe_code)]

extern crate alloc;

pub mod aov;
#[cfg(feature = "baked-image")]
mod baked_image;
mod bin_queue;
mod config;
mod device_loss;
pub mod display_transform_gpu;
mod draw;
mod ecs_columns;
mod fabric_frame;
mod feature_mapping;
mod forward_lit;
mod frame;
mod image;
mod intent;
mod label;
mod lighting;
mod lighting_gpu;
pub mod lighting_scene;
pub mod lighting_trace_gpu;
#[cfg(feature = "physics")]
mod m15_topology_surface;
mod material;
mod mesh;
mod mesh_draw;
mod mesh_pipeline;
mod mesh_pipelines;
mod mesh_source;
mod native_frame;
mod native_geometry_gpu;
mod native_scene_gpu;
mod particle;
#[cfg(feature = "physics")]
mod physics_surface;
mod pipeline_cache;
mod pipeline_pass;
mod plugin;
pub mod presentation;
mod queue;
mod queue_stage;
mod record;
mod recovery;
mod reflection;
mod render_asset;
#[cfg(feature = "resident-page-streaming")]
mod resident_instance;
mod runtime_resource;
mod scene;
mod sets;
mod shadow;
mod startup;
mod stats;
pub mod surface_view_frame;
pub mod surface_view_targets;
pub mod surface_views;
mod sync_world;
mod systems;
pub mod taa_history;
mod target;
mod texture_cache;
mod transforms;
mod view_driver;
mod view_query;
mod views;
pub mod visibility;
mod visibility_bridge;

#[cfg(test)]
mod image_tests;
#[cfg(test)]
mod tests;

#[cfg(feature = "baked-image")]
pub use baked_image::{
    BakedImage, BakedImageBindError, BakedImageConfig, BakedImageConfigError, BakedImageError,
    BakedImageFrame, BakedImagePlugin, BakedImageRuntime, BakedImageState,
};
pub use bin_queue::{bin_indirect_args, BinQueueOutcome};
pub use config::RenderAppConfig;
pub use device_loss::{DeviceLossSignal, DeviceRecoveryStatus};
pub use display_transform_gpu::{
    DisplayTransformGpu, DisplayTransformGpuError, OffscreenFrameOutput, OffscreenOutputFrame,
};
pub use draw::{DrawFunctionId, DrawFunctions, MeshRecorder};
pub use ecs_columns::{
    register_gpu_column, EcsColumnDiscoveryStats, EcsColumnUploadError, EcsColumnUploadStats,
    EcsResidentColumns, GpuColumnAppExt, GpuColumnSyncReport, ResidentEcsColumn,
};
pub use fabric_frame::{
    ExtractedRenderFabricFrame, NativeFabricFrameAdmissionError, NativeFabricFrameError,
};
pub use feature_mapping::{
    FeatureMappingCache, FeatureMappingCacheStats, FeatureMappingError, FeaturePassBinding,
    FeaturePassSet, FeatureSelectionMapper,
};
pub use frame::{
    extract_frame_graph_texture_imports, FrameGraphTextureImport, FrameGraphTextureImports,
    RENDER_DEPTH_FORMAT, RENDER_TARGET_FORMAT,
};
pub use image::GpuImage;
pub use intent::{RenderIntent, RenderViewport};
pub use label::{Render, RenderApp, RenderStartup};
pub use lighting::{
    ExtractedLightingInputs, LightingDirectionalInput, LightingGiCandidateInput,
    LightingMaterialProof, LightingMaterialTraceError, LightingPlanState, LightingPunctualInput,
    LightingReceiverFootprints, LightingSceneInputs, LightingSurfaceInput, LightingTraceSceneInput,
    LightingTriangleMaterial, LightingTriangleRadiance, NativeStylizedParams,
};
pub use lighting_gpu::LightingGpuPrepareError;
pub use lighting_scene::{LightingLightScene, LightingSceneExtractError, NativeLights};
pub use lighting_trace_gpu::{
    LightingReceiverContext, LightingReceiverView, LightingTraceState, ReceiverFootprintReport,
    ReceiverFootprintUnavailable, ReceiverViewRejection, TracePreparationError,
    TracePreparationStatus, MAX_HOST_TRACE_RAYS,
};
#[cfg(feature = "physics")]
pub use m15_topology_surface::{
    M15NativeMeshAdapter, M15TopologyMeshBatch, M15TopologyMeshMailbox, PreparedTopologyMesh,
};
pub use material::virtual_texture::{
    plan_residency, NativeMaterialVt, NativeVtBinding, NativeVtConfig, NativeVtError,
    NativeVtFeedbackOrigin, NativeVtFeedbackStatus, NativeVtGpuConfig, NativeVtPlan,
    NativeVtPlanIssue, NativeVtPlanStats,
    NativeVtPublish, NativeVtRejectedSource, NativeVtResidency, NativeVtScheduleReport,
    NativeVtScheduler, NativeVtSource, NativeVtSourceRequest, NativeVtSources, NativeVtSubmitError,
    NativeVtUnmetDemand, NativeVtUploadDriver, MAX_NATIVE_VT_FEEDBACK,
};
#[cfg(feature = "resident-page-streaming")]
pub use material::virtual_texture::{
    NativeVtResidentError, NativeVtResidentLimits, NativeVtResidentPlugin, NativeVtResidentUploader,
};
pub use material::{
    BindlessSlot, FallbackTextures, MaterialBindingLayout, MaterialParameterBuffers,
    MaterialSyncReport, MaterialTextureSlots, MaterialUploadStats, NativeVtSourceIssue,
    NativeVtSourceStatus, ParameterHeap, RenderMaterials, TextureFallback, TextureHeapStats,
    TextureRequest, TextureSlotHeap,
};
pub use mesh::deformation::{
    DeformationCache, DeformationCacheError, DeformationOutput, DeformationSource,
};
pub use mesh::{RenderMesh, RenderMeshBufferInfo};
pub use mesh_draw::{mesh_bin_draw, mesh_draw};
pub use mesh_pipeline::{
    full_lobe_fallback, MeshPipelineKey, MeshPipelineProvider, MeshPipelineSpecializer,
};
pub use mesh_pipelines::{
    MeshPipelines, ResidentResponseModule, ResponseModuleCache, ResponseModuleCacheError,
    ResponseModuleSpec,
};
pub use native_frame::{NativeFrameExecution, NativeFramePhase};
pub use native_geometry_gpu::{
    extract_geometry_projection, extract_native_geometry, prepare_native_geometry_gpu,
    ExtractedNativeGeometry, NativeGeometryExtractionError, NativeGeometryGpuRow,
    NativeGeometryGpuState, NativeGeometryGpuUploadError, NativeGeometryGpuUploadReport,
};
pub use native_scene_gpu::{
    extract_native_scene, prepare_native_scene_gpu, ExtractedNativeMaterials, ExtractedNativeScene,
    NativeSceneGpuRow, NativeSceneGpuState, NativeSceneGpuUploadError, NativeSceneGpuUploadReport,
};
pub use particle::gameplay_feedback;
pub use particle::{
    extract_ember_render_assets, extract_particle_simulation_inputs, EmberCompiledGraphAssets,
    EmberExternalGpuResources, EmberGpuAssetRegistry, EmberGpuAssetRegistryError,
    EmberGpuPrepareError, EmberGraphCompileBudget, EmberGraphCompileError, EmberGraphCompilePhase,
    EmberGraphCompileRequestError, EmberGraphCompileStatus, EmberGraphCompileTicket,
    EmberGraphSource, EmberGraphStageModule, EmberPrepareErrorKind, EmberPrepareOutcome,
    EmberPrepareStatus, EmberRenderAsset, EmberRenderAssets, ExtractedEmberExternalGpuResources,
    ExtractedEmberRenderAssets, ExtractedParticleViews, ParticleGpuSimulationInputs,
    ParticleGpuState, ParticleGraphOutputLease, ParticleNativeGraphReceipt, ParticleUploadStatus,
    ParticleViewBudget,
    ParticleViewError, PreparedParticleFabricFrame,
};
#[cfg(feature = "physics-resident")]
pub use physics_surface::resident::{
    register_resident_draws, resident_mesh_class, PhysicsResidentSurface,
    PhysicsResidentSurfaceBinding, PhysicsResidentSurfacePlugin, PhysicsResidentSurfaceRuntime,
    ResidentDrawRequest, ResidentSurfaceDrawFunctions, ResidentSurfaceHost, ResidentSurfaceImports,
    ResidentSurfaceLease, ResidentSurfaceRejection,
};
#[cfg(feature = "physics")]
pub use physics_surface::{
    M15TopologySurfacePlugin, PhysicsSurface, PhysicsSurfaceBinding, PhysicsSurfacePlugin,
    PhysicsSurfaceRuntime,
};
pub use pipeline_cache::{
    cold_key_from_pipeline_key, hash_vertex_layouts, pso_device_fingerprint,
    PipelineBinaryCacheError, PipelineCache, PipelineCacheDiagnostics,
    PipelineCachePersistenceConfig, PipelineCachePersistenceError, PipelineCachePersistenceStatus,
    PipelineCompiler, PipelineKey, PipelineKeyMappingError, PipelineLookupStatus,
    PipelineResolution, MAX_PERSISTED_PSO_CACHE_BYTES, PSO_CACHE_ABI_VERSION,
};
pub use pipeline_pass::{PassDescriptor, PassDescriptorClass, PassRole, PassSetError};
pub use plugin::{save_persisted_pso_cache, PrismRenderPlugin};
#[cfg(feature = "winit")]
pub use presentation::WinitPresentationPlugin;
pub use presentation::{
    WindowFrameStatus, WindowId, WindowRenderError, WindowRenderQueues, WindowRenderRequests,
    WindowRenderTargets, WindowSurfaceOptions,
};
#[cfg(feature = "camera-cutscene")]
pub use prism_camera_ecs::{PublishedCameraRenderParams, PublishedCameraRenderParamsSet};
pub use queue::{phase_for_render_class, DrawRequest, IndirectArgs, PhaseItem, RenderQueues};
pub use record::RenderRecord;
pub use render_asset::{
    extract_assets, prepare_assets, prepare_extracted_assets_with_context,
    register_fixed_page_streaming, register_render_assets, AssetSyncReport, AssetSyncStats,
    ExtractedAssets, FixedPageBytesUploader, FixedPageDeferredRelease,
    FixedPageDeferredReplacement, FixedPageIoReport, FixedPagePool, FixedPagePoolDescriptor,
    FixedPagePoolEvent, FixedPageReclaimEvent, FixedPageReleasePayload, FixedPageRenderPayload,
    FixedPageRenderQueue, FixedPageResidencyBridge, FixedPageSlotKey, FixedPageStreamingConfig,
    FixedPageStreamingGpu, FixedPageStreamingSource, FixedPageStreamingStats, FixedPageUpload,
    GpuPrepareBudget, PageAllocation, PagePoolError, PageReleaseTransaction,
    PageReplaceTransaction, PageResidencyBridgeError, PageUploadTransaction, PrepareAssetError,
    PrepareCancellation, PrepareContext, PrepareContextError, RenderAsset, RenderAssets,
    VirtualGeometryGpuBuffers, VirtualGeometryGpuPublicationStore, VirtualGeometryGpuStoreError,
};
#[cfg(feature = "fixed-page-feedback")]
pub use render_asset::{
    register_fixed_page_feedback, FixedPageFeedback, FixedPageFeedbackConfig,
    FixedPageFeedbackError, FixedPageFeedbackGpu, FixedPageFeedbackSample, FixedPageQuery,
};
pub use render_asset::{
    register_virtual_geometry_publication_bridge, ExtractedVirtualGeometryPublicationRequests,
    VirtualGeometryPublicationDiagnostics, VirtualGeometryPublicationRequest,
    VirtualGeometryPublicationRequests, VirtualGeometryResidencyAssetSnapshot,
    VirtualGeometryResidencySnapshot,
};
#[cfg(feature = "resident-page-streaming")]
pub use render_asset::{
    ResidentPageAllocation, ResidentPageError, ResidentPagePool, ResidentPagePublication,
};
#[cfg(feature = "resident-page-streaming")]
pub use resident_instance::{ResidentRenderDevice, ResidentWgpuAdapter, ResidentWgpuInstance};
pub use runtime_resource::RenderRuntimeResource;
pub use scene::{MeshClass, SceneRegistry, VisibilityWorkList};
pub use sets::{
    configure_render_graph_sets, configure_render_sets, RenderGraphSet, RenderPhase, RenderSystems,
};
pub use startup::{init_gpu_resource, GpuResourceAppExt, RenderStartupState};
pub use stats::{RenderFrameStats, ViewQueueAdmissionRejection};
pub use surface_view_frame::{
    SurfaceViewQueue, SurfaceViewQueueError, SurfaceViewQueueRejection,
    SurfaceViewQueueRejectionReason, SurfaceViewQueues,
};
pub use surface_views::{
    extract_surface_views, ExtractedSurfaceViews, SurfaceView, SurfaceViewExtractError,
    SurfaceViewRejection,
};
pub use sync_world::{tag_extracted_entities, MainEntity, MainEntityHashSet};
pub use taa_history::{TaaHistoryCache, TaaHistoryError, TaaHistoryKey, TaaOutput};
pub use target::{
    RenderTarget, TextureTargetError, TextureTargetHandle, TextureTargetReceipt,
    TextureTargetRegistration, TextureTargetRegistry,
};
pub use texture_cache::{GpuTexture, TextureCache, TextureKey};
pub use transforms::{
    ExtractedTransforms, PublishedTransforms, RenderTransformBinding, RenderTransforms,
    TransformUploadStats,
};
pub use view_driver::{for_each_view, with_current_view};
pub use view_query::{CurrentView, ViewQuery, ViewQueryState};
pub use views::{RenderView, RenderViews};
pub use visibility_bridge::{
    extract_visibility_views, ExtractedVisibilityView, ExtractedVisibilityViews,
    VisibilityViewRejection, VisibilityViewRejectionReason,
};

/// Commonly used exports: the plugin, its labels, and the resources that cross
/// the main-world/render-world boundary.
pub mod prelude {
    pub use crate::bin_queue::{bin_indirect_args, BinQueueOutcome};
    pub use crate::config::RenderAppConfig;
    pub use crate::display_transform_gpu::{
        DisplayTransformGpu, DisplayTransformGpuError, OffscreenFrameOutput, OffscreenOutputFrame,
    };
    pub use crate::draw::{DrawFunctionId, DrawFunctions, MeshRecorder};
    pub use crate::ecs_columns::{
        register_gpu_column, EcsColumnDiscoveryStats, EcsColumnUploadError, EcsColumnUploadStats,
        EcsResidentColumns, GpuColumnAppExt, GpuColumnSyncReport, ResidentEcsColumn,
    };
    pub use crate::feature_mapping::{
        FeatureMappingCache, FeatureMappingCacheStats, FeatureMappingError, FeaturePassBinding,
        FeaturePassSet, FeatureSelectionMapper,
    };
    pub use crate::intent::{RenderIntent, RenderViewport};
    pub use crate::label::{Render, RenderApp, RenderStartup};
    pub use crate::lighting::{
        ExtractedLightingInputs, LightingDirectionalInput, LightingGiCandidateInput,
        LightingMaterialProof, LightingMaterialTraceError, LightingPlanState,
        LightingPunctualInput, LightingSceneInputs, LightingSurfaceInput, LightingTraceSceneInput,
        LightingTriangleMaterial, LightingTriangleRadiance, NativeStylizedParams,
    };
    pub use crate::material::{
        BindlessSlot, MaterialParameterBuffers, MaterialSyncReport, MaterialUploadStats,
        ParameterHeap, RenderMaterials, TextureFallback, TextureHeapStats, TextureRequest,
        TextureSlotHeap,
    };
    pub use crate::mesh_pipeline::{
        full_lobe_fallback, MeshPipelineKey, MeshPipelineProvider, MeshPipelineSpecializer,
    };
    pub use crate::mesh_pipelines::{
        MeshPipelines, ResidentResponseModule, ResponseModuleCache, ResponseModuleCacheError,
        ResponseModuleSpec,
    };
    pub use crate::native_scene_gpu::{
        ExtractedNativeScene, NativeSceneGpuRow, NativeSceneGpuState, NativeSceneGpuUploadError,
        NativeSceneGpuUploadReport,
    };
    pub use crate::particle::{
        extract_particle_simulation_inputs, EmberCompiledGraphAssets, EmberExternalGpuResources,
        EmberGpuAssetRegistry, EmberGpuAssetRegistryError, EmberGpuPrepareError,
        EmberGraphCompileBudget, EmberGraphCompileError, EmberGraphCompilePhase,
        EmberGraphCompileRequestError, EmberGraphCompileStatus, EmberGraphCompileTicket,
        EmberGraphSource, EmberGraphStageModule, EmberPrepareErrorKind, EmberPrepareOutcome,
        EmberPrepareStatus, EmberRenderAsset, EmberRenderAssets,
        ExtractedEmberExternalGpuResources, ExtractedEmberRenderAssets, ExtractedParticleViews,
        ParticleGpuSimulationInputs, ParticleGpuState, ParticleUploadStatus, ParticleViewBudget,
        ParticleViewError, PreparedParticleFabricFrame,
    };
    pub use crate::pipeline_cache::{
        cold_key_from_pipeline_key, hash_vertex_layouts, pso_device_fingerprint,
        PipelineBinaryCacheError, PipelineCache, PipelineCacheDiagnostics,
        PipelineCachePersistenceConfig, PipelineCachePersistenceError,
        PipelineCachePersistenceStatus, PipelineCompiler, PipelineKey, PipelineKeyMappingError,
        PipelineLookupStatus, PipelineResolution, MAX_PERSISTED_PSO_CACHE_BYTES,
        PSO_CACHE_ABI_VERSION,
    };
    pub use crate::pipeline_pass::{PassDescriptor, PassDescriptorClass, PassRole, PassSetError};
    pub use crate::plugin::{save_persisted_pso_cache, PrismRenderPlugin};
    #[cfg(feature = "winit")]
    pub use crate::presentation::WinitPresentationPlugin;
    pub use crate::presentation::{
        WindowFrameStatus, WindowId, WindowRenderError, WindowRenderQueues, WindowRenderRequests,
        WindowRenderTargets, WindowSurfaceOptions,
    };
    pub use crate::queue::{
        phase_for_render_class, DrawRequest, IndirectArgs, PhaseItem, RenderQueues,
    };
    pub use crate::record::RenderRecord;
    pub use crate::render_asset::{
        extract_assets, prepare_assets, prepare_extracted_assets_with_context,
        register_fixed_page_streaming, register_render_assets,
        register_virtual_geometry_publication_bridge, AssetSyncReport, AssetSyncStats,
        ExtractedAssets, ExtractedVirtualGeometryPublicationRequests, FixedPageBytesUploader,
        FixedPageDeferredRelease, FixedPageDeferredReplacement, FixedPageIoReport, FixedPagePool,
        FixedPagePoolDescriptor, FixedPagePoolEvent, FixedPageReclaimEvent,
        FixedPageReleasePayload, FixedPageRenderPayload, FixedPageRenderQueue,
        FixedPageResidencyBridge, FixedPageSlotKey, FixedPageStreamingConfig,
        FixedPageStreamingGpu, FixedPageStreamingSource, FixedPageStreamingStats, FixedPageUpload,
        GpuPrepareBudget, PageAllocation, PagePoolError, PageReleaseTransaction,
        PageReplaceTransaction, PageResidencyBridgeError, PageUploadTransaction, PrepareAssetError,
        PrepareCancellation, PrepareContext, PrepareContextError, RenderAsset, RenderAssets,
        VirtualGeometryGpuBuffers, VirtualGeometryGpuPublicationStore,
        VirtualGeometryGpuStoreError, VirtualGeometryPublicationDiagnostics,
        VirtualGeometryPublicationRequest, VirtualGeometryPublicationRequests,
        VirtualGeometryResidencyAssetSnapshot, VirtualGeometryResidencySnapshot,
    };
    #[cfg(feature = "fixed-page-feedback")]
    pub use crate::render_asset::{
        register_fixed_page_feedback, FixedPageFeedback, FixedPageFeedbackConfig,
        FixedPageFeedbackError, FixedPageFeedbackGpu, FixedPageFeedbackSample, FixedPageQuery,
    };
    pub use crate::scene::{MeshClass, SceneRegistry, VisibilityWorkList};
    pub use crate::sets::{
        configure_render_graph_sets, configure_render_sets, RenderGraphSet, RenderPhase,
        RenderSystems,
    };
    pub use crate::startup::{init_gpu_resource, GpuResourceAppExt, RenderStartupState};
    pub use crate::stats::{RenderFrameStats, ViewQueueAdmissionRejection};
    pub use crate::surface_view_frame::{
        SurfaceViewQueue, SurfaceViewQueueError, SurfaceViewQueueRejection,
        SurfaceViewQueueRejectionReason, SurfaceViewQueues,
    };
    pub use crate::surface_views::{
        ExtractedSurfaceViews, SurfaceView, SurfaceViewExtractError, SurfaceViewRejection,
    };
    pub use crate::sync_world::{tag_extracted_entities, MainEntity, MainEntityHashSet};
    pub use crate::target::{
        RenderTarget, TextureTargetError, TextureTargetHandle, TextureTargetReceipt,
        TextureTargetRegistration, TextureTargetRegistry,
    };
    pub use crate::texture_cache::{GpuTexture, TextureCache, TextureKey};
    pub use crate::view_driver::{for_each_view, with_current_view};
    pub use crate::view_query::{CurrentView, ViewQuery, ViewQueryState};
    pub use crate::views::{RenderView, RenderViews};
    pub use crate::visibility_bridge::{
        ExtractedVisibilityView, ExtractedVisibilityViews, VisibilityViewRejection,
        VisibilityViewRejectionReason,
    };
    #[cfg(feature = "baked-image")]
    pub use crate::{
        BakedImage, BakedImageBindError, BakedImageConfig, BakedImageConfigError, BakedImageError,
        BakedImageFrame, BakedImagePlugin, BakedImageRuntime, BakedImageState,
    };
    #[cfg(feature = "resident-page-streaming")]
    pub use crate::{
        ResidentPageAllocation, ResidentPageError, ResidentPagePool, ResidentPagePublication,
        ResidentRenderDevice, ResidentWgpuAdapter, ResidentWgpuInstance,
    };
}
