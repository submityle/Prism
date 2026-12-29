//! Texture mip and virtual-texture streaming.
//!
//! This subsystem owns the `CPU`-side contract for streaming fixed-size tiles
//! (pages) of individual mip levels into a bounded physical pool. It is split
//! into three cooperating layers:
//!
//! * [`residency`] — the [`residency::TextureResidencyTable`] lifecycle state
//!   machine tracking each [`TexturePageKey`] as `NotResident`, `Requested`, or
//!   `Resident`, plus its priority, byte cost, and recency.
//! * [`feedback`] — turns per-page streaming feedback (desired vs resident mip,
//!   screen importance, [`TextureSemantic`]) into a fixed-point priority using
//!   only integer arithmetic, so the ordering is exact and deterministic.
//! * [`feedback_decode`] — decodes a `GPU` min-mip sampler-feedback grid into
//!   the deduplicated [`feedback::PageDemand`] records that drive it.
//! * [`scheduler`] — a byte-budget-constrained greedy pass that picks the
//!   resident set and reports the frame's uploads and evictions.
//!
//! Two further layers turn that `CPU`-side decision into a device-ready backend
//! core, still holding no `GPU` handle so the crate stays device-free:
//!
//! * [`pool`] — the [`pool::PhysicalPagePool`] slot allocator that binds each
//!   resident [`TexturePageKey`] to a physical tile slot with a deterministic,
//!   lowest-free-first policy, and turns a [`scheduler::StreamingPlan`] into the
//!   frame's [`pool::PageUpload`] copy list.
//! * [`indirection`] — the [`indirection::GpuPageTable`] serialiser that packs
//!   the resident `(key, slot)` set into a flat, sorted, binary-searchable `u32`
//!   buffer whose compare order matches [`TexturePageKey`], so a shader resolves
//!   a page coordinate with the same comparison sequence as the golden
//!   [`indirection::GpuPageTable::lookup`].
//!
//! * [`atlas`] — the [`atlas::try_plan_atlas_copies`] layout planner that resolves
//!   each [`pool::PageUpload`] slot into a concrete atlas-array destination and
//!   `wgpu`-aligned staging-buffer region, so the scene twin only records the
//!   copies this crate has already laid out.
//!
//! The only device-side work left to a scene-layer twin is recording the
//! staging-to-atlas copies laid out by [`atlas::try_plan_atlas_copies`] and
//! uploading [`indirection::GpuPageTable::words`]; this crate computes both
//! deterministically.

pub mod atlas;
pub mod feedback;
pub mod feedback_decode;
pub mod indirection;
pub mod mip_tail;
pub mod pool;
pub mod residency;
pub mod scheduler;
pub mod streamer;
pub mod streamer_config;
pub mod streamer_frame;

pub use atlas::{
    build_clamp_edge_gutter, build_neighbor_guttered_page, plan_atlas_page_copies,
    try_plan_atlas_copies, AtlasCopy, AtlasCopyPlan, AtlasGeometry, AtlasGutteredPage,
    AtlasPageCopyPlan, AtlasPageLayout, AtlasPageNeighborhood, AtlasTileFormat, SlotPlacement,
    COPY_BYTES_PER_ROW_ALIGNMENT,
};
pub use feedback::{PageDemand, SemanticWeights, MAX_SCREEN_IMPORTANCE, MIP_URGENCY};
pub use feedback_decode::{decode_feedback, FeedbackTextureDesc, NOT_REQUESTED};
pub use indirection::{GpuPageTable, PageResolution, PAGE_TABLE_ENTRY_WORDS};
pub use mip_tail::mip_tail_covers;
pub use pool::{PageUpload, PhysicalPagePool};
pub use residency::{PageRecord, PageResidency, TextureResidencyTable};
pub use scheduler::{schedule, schedule_and_apply, StreamingPlan};
pub use streamer::{FeedbackInput, VirtualTextureStreamer};
pub use streamer_config::StreamerConfig;
pub use streamer_frame::StreamerFrame;

/// Address of one streamed texture tile: a mip level of a layer, at a page grid
/// coordinate, within a texture. Ordered so residency containers iterate
/// deterministically.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TexturePageKey {
    /// Source texture identifier.
    pub texture: u32,
    /// Mip level of this page (0 = finest).
    pub mip: u8,
    /// Array layer or cube face.
    pub layer: u16,
    /// Page-grid X coordinate within the mip.
    pub x: u16,
    /// Page-grid Y coordinate within the mip.
    pub y: u16,
}

/// Perceptual channel a texture carries, used to bias streaming priority.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum TextureSemantic {
    /// Base color / albedo.
    Color,
    /// Tangent-space normal map.
    Normal,
    /// Packed roughness, metalness, and ambient-occlusion (`AO`) channels.
    RoughnessMetalAo,
    /// Height / displacement.
    Height,
    /// Coverage or selection mask.
    Mask,
    /// High-dynamic-range (`HDR`) data.
    Hdr,
}
