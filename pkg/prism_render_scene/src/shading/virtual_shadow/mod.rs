//! GPU virtual shadow map (UE5-style) subsystem -- scene-side twin of the CPU
//! golden [`prism_render_shading::shadow`] virtual-shadow-map reference
//! (`prism_render_shading::shadow::virtual_sm`).
//!
//! A virtual shadow map replaces a fixed-resolution shadow atlas with a sparse,
//! demand-paged one: the world is addressed through a clipmap of virtual pages,
//! but only the bounded working set the visible receivers actually touch is
//! ever backed by physical memory.  The pipeline runs in three stages, and this
//! module owns the scene-side plumbing for the two GPU shaders that bracket it:
//!
//! * **Page request** (`shaders/vsm_page_mark.wesl`) -- each shadow receiver
//!   selects a clip level from its view distance, lands on one absolute world
//!   page, and its soft-shadow filter kernel widens that footprint by whole
//!   page rings; the pass marks those pages in a camera-snapped resident-window
//!   request bitmap.  Twin of `generate_page_requests`.
//! * **Allocation** (CPU golden `allocator` / `page_table`) -- the requested
//!   pages are made resident in the physical page atlas under an LRU budget,
//!   producing the virtual-to-physical page table.
//! * **Sample** (`shaders/vsm_sample.wesl`) -- the resolve pass looks a
//!   receiver's virtual page up in the page table, maps it into the physical
//!   atlas tile and PCF-filters the stored depth.  Twin of the golden sampling
//!   path.
//!
//! Both shaders address pages byte-for-byte with the golden
//! [`prism_render_shading::ClipmapConfig`]; [`abi`] carries that layout plus the
//! per-pass driving state in `#[repr(C)]` immediate blocks kept in lockstep with
//! the WESL structs, and [`settings`] is the render-world resource mapping the
//! architecture / golden contracts onto those blocks.
//!
//! The device-side pipeline objects, buffer uploads, bounded physical-page
//! allocator bridge, caster-depth atlas pass, and resolve-pass bindings are
//! registered by the shading plugin. CPU planning and standalone shader tests
//! define the portable contract; backend readback evidence is recorded
//! separately when available.

mod abi;
mod atlas;
mod bind_groups;
mod bridge;
mod dispatch;
mod page_mark;
mod page_table;
mod pipeline;
mod resources;
mod settings;

#[cfg(test)]
mod shader_tests;

#[expect(
    unused_imports,
    reason = "shared VSM ABI re-exports are consumed by the parent plugin and shader/resolve contract tests"
)]
pub(crate) use abi::{
    window_slot_count, GpuVsmPageMarkParams, GpuVsmReceiver, GpuVsmReceiverGenParams,
    GpuVsmSampleParams, VSM_PAGE_MARK_WORKGROUP_SIZE, VSM_PAGE_UNMAPPED, VSM_SAMPLE_WORKGROUP_SIZE,
};

pub(crate) use bind_groups::prepare_vsm_receiver_gen_bind_groups;
pub(crate) use dispatch::vsm_receiver_gen_pass;
pub(crate) use pipeline::init_vsm_receiver_gen_pipeline;
pub(crate) use resources::{prepare_vsm_receiver_resources, VsmReceiverBufferCache};
pub(crate) use settings::PrismVirtualShadowSettings;

#[expect(
    unused_imports,
    reason = "atlas resource re-exports are consumed by the parent plugin and resolve/water consumers"
)]
pub(crate) use atlas::{
    atlas_tile_origin, physical_pages_per_edge, prepare_vsm_physical_atlas, ViewVsmPhysicalAtlas,
    VsmPhysicalAtlasCache,
};

// Caster-depth raster fill: the pass that rasterises shadow casters into every
// resident physical-atlas tile so `vsm_sample.wesl` has real occluder depth to
// read. Consumed by the plugin's render-graph / schedule wiring below.
pub(crate) use atlas::{
    init_vsm_caster_depth_pipeline, prepare_vsm_caster_depth_targets,
    prepare_vsm_caster_depth_views, queue_vsm_caster_depth, register_vsm_caster_depth_shader,
    vsm_caster_depth_pass, VsmCasterDepthDrawList, VsmCasterDepthPipeline, VsmCasterDepthTargets,
    VsmCasterDepthViewUniform,
};

pub(crate) use page_mark::{
    init_vsm_page_mark_pipeline, prepare_vsm_page_mark_bind_groups, prepare_vsm_page_requests,
    vsm_mark_pages_pass, VsmPageRequestBufferCache,
};

pub(crate) use page_table::{
    collect_vsm_page_readback, map_submitted_vsm_page_readback, request_vsm_page_readback,
    ViewVsmPageTable, VirtualShadowMapDriver, VsmFallbackReason, VsmPageRequestReadback,
    VsmPageTableBufferCache, VsmResidencyDiagnostics,
};

pub(crate) use bridge::{bridge_vsm_view_resources, VsmBridgeCache};

use crate::shading::shadow::ShadowAllocationId;

/// Renderer-owned input for VSM light projection. This resource is populated
/// from the active renderer light scene; this crate does not extract Bevy light
/// components or select a primary light itself.
#[derive(bevy_ecs::prelude::Resource, Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct VsmPrimaryLight {
    /// Light-ray direction, or `None` when the renderer has no directional source.
    pub direction: Option<bevy_math::Vec3>,
    /// The same identity used by the classic shadow atlas and GPU shadow
    /// record for this directional source.
    pub allocation_id: Option<ShadowAllocationId>,
}
