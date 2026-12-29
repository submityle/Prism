//! Bevy-side render adapter for Prism's canonical lighting scene.
//!
//! The canonical scene lives in `prism_render_architecture`.  This module only
//! mirrors a validated native snapshot into the Bevy render schedule because
//! the current shading passes still use Bevy GPU resources.  It owns no light
//! components, no authoring registry, and no engine-light extraction path.

mod abi;
mod adapter;
mod bindings;
mod buffers;
mod cluster;
mod systems;

use bevy_ecs::prelude::Resource;

#[cfg(test)]
mod shader_tests;

pub(crate) use abi::{
    GpuDirectionalLight, GpuLightEnvironment, GpuPunctualLight, LIGHT_ENVIRONMENT_FLAG_IMAGE_BASED,
};
pub(crate) use adapter::extract_canonical_lighting;
pub use adapter::{CanonicalLightingDiagnostics, CanonicalLightingScene, NativeLightRejection};
pub(crate) use bindings::LightBindGroup;
pub(crate) use buffers::LightGpuBuffers;
pub(crate) use cluster::{
    build_cluster_data, extract_cluster_view, prepare_cluster_bind_group, rebuild_cluster_buffers,
    write_cluster_buffers, ClusterBindGroup, ClusterConfig, ClusterCpuData, ClusterGpuBuffers,
    ClusterViewFit, ExtractedClusterView, GpuClusterGrid,
};
pub(crate) use systems::{prepare_light_bind_group, rebuild_light_buffers, write_light_buffers};

/// Render-world snapshot derived from the canonical Prism light scene.
///
/// The field name is retained as a private schedule wiring seam for the
/// existing shading consumers.  It is populated only by
/// [`adapter::extract_canonical_lighting`] and is never an authoring registry.
#[derive(Resource, Default, Debug, Clone, PartialEq)]
pub(crate) struct SceneLightInputs {
    /// Directional ABI rows in canonical slot order.
    pub directionals: Vec<GpuDirectionalLight>,
    /// Punctual ABI rows in canonical slot order.
    pub punctuals: Vec<GpuPunctualLight>,
    /// Frame environment record for the current native snapshot.
    pub environment: GpuLightEnvironment,
    /// Explicit conversion diagnostics for records not representable by the
    /// current shader binding surface.
    pub rejections: Vec<NativeLightRejection>,
    /// Canonical scene lineage represented by this snapshot.
    pub source_identity: u64,
    /// Canonical scene epoch represented by this snapshot.
    pub source_epoch: u64,
    /// Canonical scene sequence represented by this snapshot.
    pub source_sequence: u64,
}
