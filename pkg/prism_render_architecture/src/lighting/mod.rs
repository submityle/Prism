//! Unified lighting, GI, reflection, and stochastic-light contracts.

pub mod cache;
pub mod contract;
pub mod culling;
pub mod debug;
pub mod incremental_table;
pub mod light_tree;
pub mod light_tree_gpu;
pub mod metrics;
pub mod ocio;
pub mod radiance_cascades;
pub mod raygen;
pub mod receiver_projection;
pub mod recipe_backend;
pub mod regir;
pub mod regir_resolve;
pub mod replay;
pub mod resolve;
pub mod restir_di;
pub mod restir_gi;
pub mod restir_gi_resolve;
pub mod restir_spatial;
pub mod restir_temporal;
pub mod scene;
pub mod shadow;
pub mod shadow_area;
pub mod shadow_point;
pub mod stochastic;
pub mod trace;
pub mod r#virtual;

pub use debug::{ChannelSemantics, DebugMeta, DebugView, Scale};
pub use incremental_table::{
    CompletionProof, DirtyRange, GpuSubmissionDomain, GpuTableHandle, GpuTablePayload,
    IncrementalGpuTable, SlotRetirement, SubmissionProof, UploadPlan, UploadPolicy,
    UploadPolicyError, UploadStats,
};
pub use scene::{
    GenerationSafeLightHandle, LightChange, LightClass, LightClassification, LightEmission,
    LightFieldEpochs, LightFieldMask, LightFlags, LightGeometry, LightMobility, LightPatch,
    LightRecord, LightScene, LightSceneCheckpoint, LightSceneHandle, LightUnit, LightVisibility,
    SceneApplyReport, SceneDelta, SceneError, SceneOperation,
};

use crate::ray_scene::TraceBackend;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct LightHandle(pub u32);

#[derive(Clone, Copy, Debug)]
pub struct GiSettings {
    pub trace_backend: TraceBackend,
    pub diffuse_rays_per_pixel: f32,
    pub reflection_roughness_cutoff: f32,
    pub cache_updates_per_frame: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReservoirBudget {
    pub initial_candidates: u16,
    pub spatial_neighbors: u16,
    pub temporal_reuse: bool,
}
