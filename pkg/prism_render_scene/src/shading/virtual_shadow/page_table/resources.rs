//! Render-world resources for the virtual-shadow-map **page-table upload
//! bridge**: the per-view golden driver plus the GPU page-table buffer cache
//! that turn one frame's decoded page requests into the resident virtual->
//! physical page table the resolve pass samples and the render-page list the
//! physical-atlas raster fill pass repaints.
//!
//! [`readback`](super::readback) reads the GPU page-mark request bitmap back one
//! frame late, decodes it with [`request_keys`](super::decode::request_keys), drives
//! the golden [`VirtualShadowMap`] here to make the requested pages resident, and
//! uploads the resulting flat page table with [`VsmPageTableBufferCache::upload`].
//! The pure residency math lives in [`super::decode`] / [`super::pages`]; this
//! module owns only the render-world state (`Resource`s keyed by
//! [`RetainedViewEntity`], since the render-world `Entity` is rebuilt every frame)
//! and the device buffer lifetime.

use bevy_ecs::prelude::*;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    render_resource::{Buffer, BufferDescriptor, BufferUsages},
    renderer::{RenderDevice, RenderQueue},
    view::RetainedViewEntity,
};
use prism_render_shading::{CasterMovement, ShadowPageKey, VirtualShadowMap};

use super::super::abi::window_slot_count;
use super::super::settings::PrismVirtualShadowSettings;
use super::decode::{build_page_table, requested_unmapped_count};
use super::pages::{build_render_pages, VsmRenderPage};
use prism_math::Vec2;

/// Per-view component carrying the resident virtual->physical page table for
/// this frame: the flat `window_slot_count`-entry `u32` buffer the
/// `vsm_sample.wesl` shader indexes by window slot, plus its slot count.
///
/// Produced by [`super::readback::collect_vsm_page_readback`] and consumed by
/// the same-frame resolve binding bridge and water-surface VSM consumer.
#[derive(Component)]
pub(crate) struct ViewVsmPageTable {
    /// `STORAGE | COPY_DST` buffer holding the flat page table (binding for the
    /// resolve pass's `vsm_sample` shader).
    pub buffer: Buffer,
    /// Number of `u32` entries in `buffer` (== `window_slot_count`).
    #[expect(
        dead_code,
        reason = "slot count is carried through the same-frame resolve bridge and water diagnostics"
    )]
    pub slot_count: u32,
}

/// Per-view component listing the resident clipmap pages the physical-atlas
/// raster fill pass repaints caster depth into this frame.
///
/// Produced by [`super::readback::collect_vsm_page_readback`] and mirrored into
/// the atlas-owned caster-page component by the same-frame bridge.
#[derive(Component)]
#[expect(
    dead_code,
    reason = "pages are mirrored into the atlas-owned caster-page component by the same-frame bridge"
)]
pub(crate) struct ViewVsmRenderPages {
    /// The pages to repaint this frame, each resolved to its backing physical
    /// atlas tile and world-space light-plane footprint.
    pub pages: Vec<VsmRenderPage>,
}

/// One driven frame's CPU outputs: the flat page table to upload and the list
/// of pages the raster fill pass repaints.
pub(crate) struct FrameDrive {
    /// Flat `window_slot_count`-entry virtual->physical page table.
    pub page_table: Vec<u32>,
    /// Resident clipmap pages the raster fill pass repaints this frame.
    pub render_pages: Vec<VsmRenderPage>,
    /// Explicit per-view residency and fallback state for this drive.
    pub diagnostics: VsmResidencyDiagnostics,
}

/// Structured fallback/rejection emitted by the VSM driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum VsmFallbackReason {
    /// No caster epoch was supplied, so dynamic-caster invalidation cannot be
    /// claimed complete for this frame.
    MissingDynamicCasterEpoch,
    /// A requested virtual page has no physical backing and the resolve path
    /// must use its configured unmapped-page fallback.
    UnmappedPages { count: u32 },
    /// The physical page budget could not serve one or more requests.
    UnservedRequests { count: u32 },
}

/// Per-view VSM residency, cache, and fallback diagnostics for the last drive.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct VsmResidencyDiagnostics {
    pub frame_index: u64,
    pub marked_slots: u32,
    pub decoded_requests: u32,
    pub requested: u32,
    pub cache_hits: u32,
    pub cache_misses: u32,
    pub allocations: u32,
    pub evictions: u32,
    pub physical_capacity: u32,
    pub physical_live: u32,
    pub resident_pages: u32,
    pub rendered_pages: u32,
    pub unmapped_slots: u32,
    pub caster_epoch: Option<u64>,
    pub invalidated_pages: u32,
    pub fallbacks: Vec<VsmFallbackReason>,
}

/// One view's persistent golden driver state, rebuilt when its settings change
/// so a live retune re-snaps the clipmap without carrying stale residency.
struct DriverState {
    vsm: VirtualShadowMap,
    settings: PrismVirtualShadowSettings,
}

impl DriverState {
    fn new(settings: &PrismVirtualShadowSettings) -> Self {
        let vsm = VirtualShadowMap::from_settings(
            &settings.contract(),
            settings.pages_per_level_edge,
            settings.level0_texel_world_size,
            settings.level0_max_distance,
            settings.page_coord_bias,
        );
        Self {
            vsm,
            settings: *settings,
        }
    }
}

/// Render-world resource owning the golden [`VirtualShadowMap`] driver per view.
///
/// The GPU page-mark request bitmap is read back one frame late; this driver
/// replays the decoded requests through the golden allocator to produce the
/// resident page table and render-page list. It addresses pages in world space
/// (`camera_moved = false`), so a static world plus a moving camera resolves
/// correctly. Dynamic occluder invalidation is accepted through
/// [`VirtualShadowMapDriver::drive_with_invalidation`]. The current render-scene
/// caller has no caster-history producer and therefore emits the structured
/// [`VsmFallbackReason::MissingDynamicCasterEpoch`] rejection instead of
/// claiming dynamic-caster correctness.
#[derive(Resource, Default)]
pub(crate) struct VirtualShadowMapDriver {
    views: HashMap<RetainedViewEntity, DriverState>,
    diagnostics: HashMap<RetainedViewEntity, VsmResidencyDiagnostics>,
}

impl VirtualShadowMapDriver {
    /// Drives one view's frame: replays `keys` through the golden allocator (making
    /// them resident), then resolves the flat page table and the render-page
    /// list from the resulting residency.
    ///
    /// Rebuilds the view's driver from scratch when `settings` changed since the
    /// last frame, so a live retune never mixes two clipmap layouts.
    pub(crate) fn drive(
        &mut self,
        retained: RetainedViewEntity,
        settings: PrismVirtualShadowSettings,
        light: u32,
        camera_light_space: Vec2,
        keys: &[ShadowPageKey],
    ) -> FrameDrive {
        self.drive_with_invalidation(
            retained,
            settings,
            light,
            camera_light_space,
            keys,
            None,
            &[],
        )
    }

    /// Drives one view with an explicit caster epoch and swept caster bounds.
    ///
    /// The current render-scene integration has no producer for dynamic caster
    /// epochs, so its caller deliberately passes `None` and receives the
    /// structured [`VsmFallbackReason::MissingDynamicCasterEpoch`] rejection.
    /// A scene integration that owns caster history can call this entry point
    /// with `Some(epoch)` and [`CasterMovement`] values without changing page
    /// allocation or shader contracts.
    pub(crate) fn drive_with_invalidation(
        &mut self,
        retained: RetainedViewEntity,
        settings: PrismVirtualShadowSettings,
        light: u32,
        camera_light_space: Vec2,
        keys: &[ShadowPageKey],
        caster_epoch: Option<u64>,
        caster_movements: &[CasterMovement],
    ) -> FrameDrive {
        let state = self
            .views
            .entry(retained)
            .or_insert_with(|| DriverState::new(&settings));
        if state.settings != settings {
            *state = DriverState::new(&settings);
        }

        let result = state.vsm.drive_frame_with_requests(
            light,
            camera_light_space,
            false,
            keys,
            caster_movements,
        );
        let clipmap = *state.vsm.clipmap();
        let page_table = build_page_table(
            &clipmap,
            camera_light_space,
            light,
            window_slot_count(&clipmap),
            state.vsm.table(),
        );
        let render_pages = build_render_pages(
            &clipmap,
            state.vsm.table(),
            &result.to_render,
            settings.physical_pages_per_edge(),
            u32::from(settings.page_size),
        );
        let unmapped_slots =
            requested_unmapped_count(&clipmap, camera_light_space, keys, &page_table);
        let mut fallbacks = Vec::new();
        if caster_epoch.is_none() {
            fallbacks.push(VsmFallbackReason::MissingDynamicCasterEpoch);
        }
        if unmapped_slots != 0 {
            fallbacks.push(VsmFallbackReason::UnmappedPages {
                count: unmapped_slots,
            });
        }
        if result.budget.unserved != 0 {
            fallbacks.push(VsmFallbackReason::UnservedRequests {
                count: result.budget.unserved as u32,
            });
        }
        let diagnostics = VsmResidencyDiagnostics {
            frame_index: state.vsm.frame_index(),
            marked_slots: 0,
            decoded_requests: keys.len() as u32,
            requested: result.budget.requested as u32,
            cache_hits: result.budget.hits as u32,
            cache_misses: result.budget.misses as u32,
            allocations: result.budget.allocations as u32,
            evictions: result.budget.evictions as u32,
            physical_capacity: result.budget.physical_capacity,
            physical_live: result.budget.physical_live,
            resident_pages: result.resident.len() as u32,
            rendered_pages: render_pages.len() as u32,
            unmapped_slots,
            caster_epoch,
            invalidated_pages: result.invalidation.pages.len() as u32,
            fallbacks,
        };
        self.diagnostics.insert(retained, diagnostics.clone());
        FrameDrive {
            page_table,
            render_pages,
            diagnostics,
        }
    }

    /// Returns the last structured diagnostics for a retained view.
    pub(crate) fn diagnostics(
        &self,
        retained: RetainedViewEntity,
    ) -> Option<&VsmResidencyDiagnostics> {
        self.diagnostics.get(&retained)
    }

    /// Completes the readback-side accounting for the number of marked GPU
    /// request slots captured for this view.
    pub(crate) fn record_marked_slots(&mut self, retained: RetainedViewEntity, marked_slots: u32) {
        if let Some(diagnostics) = self.diagnostics.get_mut(&retained) {
            diagnostics.marked_slots = marked_slots;
        }
    }

    /// Drops driver state for views absent this frame.
    pub(crate) fn retain_seen(&mut self, live: &HashSet<RetainedViewEntity>) {
        self.views.retain(|retained, _| live.contains(retained));
        self.diagnostics
            .retain(|retained, _| live.contains(retained));
    }

    /// Drops all driver state (VSM disabled).
    pub(crate) fn clear(&mut self) {
        self.views.clear();
        self.diagnostics.clear();
    }
}

/// One cached page-table buffer plus the slot count it was sized for, so a
/// clipmap retune that changes the slot space rebuilds the buffer.
struct CachedPageTable {
    buffer: Buffer,
    slot_count: u32,
}

/// Render-world resource caching the per-view GPU page-table buffer so a
/// stable clipmap layout reuses one buffer across frames.
#[derive(Resource, Default)]
pub(crate) struct VsmPageTableBufferCache {
    tables: HashMap<RetainedViewEntity, CachedPageTable>,
}

impl VsmPageTableBufferCache {
    /// Uploads `table` for `retained`, (re)allocating the `STORAGE | COPY_DST`
    /// buffer only when the slot count changes, and returns the buffer to bind.
    pub(crate) fn upload(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        retained: RetainedViewEntity,
        table: &[u32],
    ) -> Buffer {
        let slot_count = table.len() as u32;
        let needs_new = self
            .tables
            .get(&retained)
            .is_none_or(|cached| cached.slot_count != slot_count);
        if needs_new {
            // A u32 is 4 bytes; never size the buffer to zero so a degenerate
            // (empty) table still yields a bindable buffer.
            let byte_size = (table.len() * 4).max(4) as u64;
            let buffer = device.create_buffer(&BufferDescriptor {
                label: Some("prism VSM page table"),
                size: byte_size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.tables.insert(
                retained,
                CachedPageTable {
                    buffer: buffer.clone(),
                    slot_count,
                },
            );
        }
        let buffer = self
            .tables
            .get(&retained)
            .expect("just inserted or already present")
            .buffer
            .clone();
        if !table.is_empty() {
            queue.write_buffer(&buffer, 0, bytemuck::cast_slice(table));
        }
        buffer
    }

    /// Drops cached buffers for views absent this frame.
    pub(crate) fn retain_seen(&mut self, live: &HashSet<RetainedViewEntity>) {
        self.tables.retain(|retained, _| live.contains(retained));
    }

    /// Drops all cached buffers (VSM disabled).
    pub(crate) fn clear(&mut self) {
        self.tables.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::entity::Entity;
    use bevy_render::sync_world::MainEntity;

    fn retained() -> RetainedViewEntity {
        RetainedViewEntity::new(MainEntity::from(Entity::from_raw_u32(1).unwrap()), None, 0)
    }

    #[test]
    fn missing_dynamic_caster_epoch_is_a_structured_fallback() {
        let retained = retained();
        let mut driver = VirtualShadowMapDriver::default();
        let frame = driver.drive(
            retained,
            PrismVirtualShadowSettings::default(),
            0,
            Vec2::ZERO,
            &[],
        );

        assert!(frame
            .diagnostics
            .fallbacks
            .contains(&VsmFallbackReason::MissingDynamicCasterEpoch));
        assert_eq!(driver.diagnostics(retained), Some(&frame.diagnostics));
    }

    #[test]
    fn supplied_caster_epoch_removes_the_dynamic_invalidation_rejection() {
        let retained = retained();
        let mut driver = VirtualShadowMapDriver::default();
        let frame = driver.drive_with_invalidation(
            retained,
            PrismVirtualShadowSettings::default(),
            0,
            Vec2::ZERO,
            &[],
            Some(7),
            &[],
        );

        assert!(!frame
            .diagnostics
            .fallbacks
            .contains(&VsmFallbackReason::MissingDynamicCasterEpoch));
        assert_eq!(frame.diagnostics.caster_epoch, Some(7));
    }
}
