//! Frozen device-lifetime Fabric selection shared by scene consumers.
//!
//! `SceneFabric` is deliberately only the device-lifetime selection shared by
//! scene consumers. It is not a second scene graph, allocator, or submitter.

use bevy_ecs::prelude::*;
use bevy_render::renderer::RenderDevice;
use prism_render_architecture::{
    backend::capability::{Capability, CapabilitySet},
    render_fabric::DeviceFabric,
};

#[derive(Resource)]
pub(crate) struct SceneFabric(pub(crate) DeviceFabric);

pub(crate) fn init_scene_fabric(world: &mut World) {
    let device = world.resource::<RenderDevice>();
    let mut caps = CapabilitySet::WEBGPU_BASELINE;
    let features = device.features();
    for (feature, capability) in [
        (
            wgpu_types::Features::MULTI_DRAW_INDIRECT_COUNT,
            Capability::IndirectDrawCount,
        ),
        (
            wgpu_types::Features::EXPERIMENTAL_MESH_SHADER,
            Capability::MeshShading,
        ),
        (
            wgpu_types::Features::EXPERIMENTAL_RAY_QUERY,
            Capability::RayQuery,
        ),
        (
            wgpu_types::Features::EXPERIMENTAL_RAY_TRACING_PIPELINES,
            Capability::RayTracingPipeline,
        ),
    ] {
        if features.contains(feature) {
            caps = caps.union(CapabilitySet::from_slice(&[capability]));
        }
    }
    if features.contains(
        wgpu_types::Features::TEXTURE_BINDING_ARRAY
            | wgpu_types::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
    ) {
        caps = caps.union(CapabilitySet::from_slice(&[
            Capability::BindlessDescriptors,
        ]));
    }

    // The build profile is static, never derived from extracted/visible bodies.
    // Composition extends the same catalog before this single device-lifetime
    // freeze; it does not install a second per-consumer selection.
    world.insert_resource(crate::shading::composition::scene_fabric(caps));
}
