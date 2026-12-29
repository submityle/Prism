//! Persistent per-view TAA history ping-pong.
//!
//! TAA history is a real Render Fabric resource. The pair is allocated by the
//! scene RHI bridge, the exact physical texture used by the resolve bind group
//! is staged as the producer, and the next frame imports the exact previous
//! frame binding only after the host queue has published completion.

use bevy_ecs::prelude::*;
use bevy_math::UVec2;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    render_resource::TextureView,
    view::{ExtractedView, RetainedViewEntity},
};
use prism_render_architecture::render_fabric::{
    FrameResourceBinding, PhysicalResource, ResourceLayout, ResourceTemplate, TAA_HISTORY_RESOURCE,
};
use prism_render_driver as rhi;
use prism_render_driver_wgpu::BackendError;
use prism_render_graph::frame_graph::ResourceLifetime;

use crate::fabric_frame::RenderFabricFrame;
use crate::gpu::{
    fabric_history::{FabricHistoryBinding, FabricHistoryOwner, SceneFabricHistory},
    rhi::{SceneRhi, SceneRhiTexture, SceneRhiTextureView},
};

use super::super::resources::ViewVisibilityBuffer;

/// Per-view TAA state resolved each frame from the persistent Fabric-owned
/// ping-pong cache.
#[derive(Component)]
pub(crate) struct ViewTaa {
    read_view: TextureView,
    write_view: TextureView,
    /// True only when the exact previous-frame binding was published after
    /// queue completion. False selects the shader's current-frame fallback.
    valid: bool,
    /// Exact current-frame producer binding for the write slot.
    producer: FabricHistoryBinding,
}

impl ViewTaa {
    pub(crate) fn read_view(&self) -> &TextureView {
        &self.read_view
    }

    pub(crate) fn write_view(&self) -> &TextureView {
        &self.write_view
    }

    pub(crate) fn valid(&self) -> bool {
        self.valid
    }

    pub(crate) fn producer(&self) -> FabricHistoryBinding {
        self.producer
    }
}

pub(super) struct TaaHistorySlot {
    pub(super) texture: SceneRhiTexture,
    pub(super) view: SceneRhiTextureView,
}

struct CachedTaa {
    slots: [TaaHistorySlot; 2],
    size: UVec2,
    owner: FabricHistoryOwner,
    allocation_version: u32,
}

struct RetiredTaa {
    owner: FabricHistoryOwner,
    first_live_frame: u64,
    _slots: [TaaHistorySlot; 2],
}

/// Shared by PrepareResources and the Core3d resolve node. A system-local
/// cache cannot carry the exact producer ledger into the real dispatch.
#[derive(Resource, Default)]
pub(crate) struct TaaHistoryCache {
    frame: u64,
    next_instance_id: u64,
    views: HashMap<RetainedViewEntity, CachedTaa>,
    retired: Vec<RetiredTaa>,
    encoded: HashSet<u64>,
}

fn history_template(size: UVec2) -> ResourceTemplate {
    ResourceTemplate {
        key: TAA_HISTORY_RESOURCE,
        lifetime: ResourceLifetime::Persistent,
        layout: ResourceLayout::Texture {
            extent: [size.x, size.y, 1],
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Rgba16Float,
            mip_levels: 1,
            samples: 1,
            usage: rhi::TextureUsages::STORAGE_BINDING | rhi::TextureUsages::TEXTURE_BINDING,
        },
        alignment: 1,
    }
}

impl TaaHistoryCache {
    fn allocate_instance_id(&mut self) -> FabricHistoryOwner {
        self.next_instance_id = self
            .next_instance_id
            .checked_add(1)
            .expect("TAA history instance id overflow");
        FabricHistoryOwner::Instance(crate::gpu::fabric_history::FabricHistoryInstanceId::new(
            self.next_instance_id,
        ))
    }

    fn begin_frame(&mut self, frame: u64) {
        // Preparation can run more than once for one shared frame. Never
        // manufacture a history epoch or clear its encoded-owner guard then.
        assert!(
            frame >= self.frame,
            "shared TAA frame must not go backwards"
        );
        if frame != self.frame {
            self.frame = frame;
            self.encoded.clear();
        }
    }

    pub(crate) fn slots_for(
        &self,
        view: &RetainedViewEntity,
        producer: FabricHistoryBinding,
    ) -> Option<[&TaaHistorySlot; 2]> {
        let entry = self.views.get(view)?;
        let write = (self.frame as usize) & 1;
        if entry.binding(self.frame, write) != producer {
            return None;
        }
        Some([&entry.slots[1 - write], &entry.slots[write]])
    }

    fn retire_entry(
        &mut self,
        entry: CachedTaa,
        first_live_frame: u64,
        lifecycle: &mut crate::gpu::fabric_history::FabricHistoryLifecycle,
    ) {
        lifecycle
            .enqueue_retirement(entry.owner, TAA_HISTORY_RESOURCE, first_live_frame)
            .expect("TAA history retirement must be accepted by Fabric history");
        self.retired.push(RetiredTaa {
            owner: entry.owner,
            first_live_frame,
            _slots: entry.slots,
        });
    }

    fn retire_all(
        &mut self,
        first_live_frame: u64,
        lifecycle: &mut crate::gpu::fabric_history::FabricHistoryLifecycle,
    ) {
        let entries = core::mem::take(&mut self.views);
        for (_, entry) in entries {
            self.retire_entry(entry, first_live_frame, lifecycle);
        }
    }

    fn reclaim_retired(&mut self, lifecycle: &crate::gpu::fabric_history::FabricHistoryLifecycle) {
        self.retired.retain(|retired| {
            lifecycle
                .retired_before(retired.owner, TAA_HISTORY_RESOURCE)
                .is_none_or(|watermark| watermark < retired.first_live_frame)
        });
    }

    pub(crate) fn mark_encoded(&mut self, owner: FabricHistoryOwner) -> bool {
        let FabricHistoryOwner::Instance(instance) = owner else {
            return false;
        };
        self.encoded.insert(instance.get())
    }

    pub(super) fn is_encoded(&self, owner: FabricHistoryOwner) -> bool {
        match owner {
            FabricHistoryOwner::Instance(instance) => self.encoded.contains(&instance.get()),
            _ => false,
        }
    }

    /// Whether this view's exact current write binding was encoded this frame.
    /// The owner-only dispatch guard is insufficient for downstream consumers:
    /// also reject old frames, replaced allocations and another view's owner.
    pub(crate) fn is_producer_encoded(
        &self,
        view: &RetainedViewEntity,
        producer: FabricHistoryBinding,
        frame: u64,
    ) -> bool {
        self.frame == frame
            && producer.binding.frame == frame
            && self.is_encoded(producer.owner)
            && self.slots_for(view, producer).is_some()
    }
}

impl CachedTaa {
    fn create(
        scene_rhi: &SceneRhi,
        size: UVec2,
        owner: FabricHistoryOwner,
        allocation_version: u32,
    ) -> Result<Self, BackendError> {
        let descriptor = rhi::TextureDescriptor::new_2d(
            rhi::Extent3d::new_2d(size.x, size.y),
            rhi::TextureFormat::Rgba16Float,
            rhi::TextureUsages::STORAGE_BINDING | rhi::TextureUsages::TEXTURE_BINDING,
        );
        let create_slot = || -> Result<TaaHistorySlot, BackendError> {
            let texture = scene_rhi.create_texture(&descriptor)?;
            let view = texture.create_view(&rhi::TextureViewDescriptor::default())?;
            Ok(TaaHistorySlot { texture, view })
        };
        let slots = [create_slot()?, create_slot()?];
        Ok(Self {
            slots,
            size,
            owner,
            allocation_version,
        })
    }

    fn same_rhi_table(&self, scene_rhi: &SceneRhi) -> bool {
        std::sync::Arc::ptr_eq(self.slots[0].texture.device(), scene_rhi.device())
    }

    fn binding(&self, frame: u64, slot: usize) -> FabricHistoryBinding {
        let template = history_template(self.size);
        FabricHistoryBinding {
            owner: self.owner,
            template,
            binding: FrameResourceBinding {
                key: TAA_HISTORY_RESOURCE,
                frame,
                version: self.allocation_version,
                physical: PhysicalResource::Texture(self.slots[slot].texture.id()),
                layout: template.layout,
                alignment: template.alignment,
            },
        }
    }
}

/// Prepare the exact persistent history allocation and bind the current
/// read/write slots. Missing or incomplete history selects the explicit shader
/// fallback for this frame; it never imports an older frame or a transient.
pub(crate) fn prepare_taa_textures(
    mut commands: Commands,
    settings: Res<super::super::runtime::PrismShadingSettings>,
    scene_rhi: Option<Res<SceneRhi>>,
    fabric_frame: Res<RenderFabricFrame>,
    views: Query<(Entity, &ExtractedView, &ViewVisibilityBuffer)>,
    taa_views: Query<(Entity, Has<ExtractedView>, Has<ViewVisibilityBuffer>), With<ViewTaa>>,
    mut cache: ResMut<TaaHistoryCache>,
    mut scene_history: ResMut<SceneFabricHistory>,
) {
    cache.begin_frame(fabric_frame.frame());
    let frame = cache.frame;

    // A view that lost its attachments no longer matches `views`, but can
    // still carry last frame's native views and bind group. Drop those handles
    // too; cache retirement below keeps the allocation alive until completion.
    for (entity, has_view, has_visibility) in &taa_views {
        if !settings.enable_taa || scene_rhi.is_none() || !has_view || !has_visibility {
            commands
                .entity(entity)
                .remove::<(ViewTaa, super::bind_groups::ViewTaaBindGroup)>();
        }
    }

    if !settings.enable_taa {
        cache.retire_all(frame, &mut scene_history.lifecycle);
        cache.reclaim_retired(&scene_history.lifecycle);
        return;
    }

    let Some(scene_rhi) = scene_rhi else {
        cache.retire_all(frame, &mut scene_history.lifecycle);
        cache.reclaim_retired(&scene_history.lifecycle);
        return;
    };

    let mut retained = HashSet::<RetainedViewEntity>::new();
    for (entity, view, visibility) in &views {
        let retained_view = view.retained_view_entity;
        let size = visibility.size;
        if size.x == 0 || size.y == 0 {
            commands
                .entity(entity)
                .remove::<(ViewTaa, super::bind_groups::ViewTaaBindGroup)>();
            if let Some(entry) = cache.views.remove(&retained_view) {
                cache.retire_entry(entry, frame, &mut scene_history.lifecycle);
            }
            continue;
        }
        retained.insert(retained_view);

        let replace = cache
            .views
            .get(&retained_view)
            .is_none_or(|entry| entry.size != size || !entry.same_rhi_table(&scene_rhi));
        if replace {
            let (owner, version) = if let Some(old) = cache.views.remove(&retained_view) {
                cache.retire_entry(old, frame, &mut scene_history.lifecycle);
                // Retirement is keyed by (owner, resource). A replacement
                // therefore needs a fresh owner namespace, otherwise the old
                // allocation's watermark would reject the new history.
                (cache.allocate_instance_id(), 1)
            } else {
                (cache.allocate_instance_id(), 1)
            };

            let Ok(entry) = CachedTaa::create(&scene_rhi, size, owner, version) else {
                commands
                    .entity(entity)
                    .remove::<(ViewTaa, super::bind_groups::ViewTaaBindGroup)>();
                continue;
            };
            cache.views.insert(retained_view, entry);
        }

        let cached = cache
            .views
            .get(&retained_view)
            .expect("TAA history entry was inserted before binding");
        let write_slot = (frame as usize) & 1;
        let read_slot = 1 - write_slot;
        let producer = cached.binding(frame, write_slot);
        let valid = frame.checked_sub(1).is_some_and(|previous_frame| {
            let previous = cached.binding(previous_frame, read_slot);
            scene_history
                .lifecycle
                .validate_import(cached.owner, previous.binding)
                .is_ok()
        });

        commands.entity(entity).insert(ViewTaa {
            read_view: cached.slots[read_slot].view.view().clone(),
            write_view: cached.slots[write_slot].view.view().clone(),
            valid,
            producer,
        });
    }

    let stale: Vec<_> = cache
        .views
        .keys()
        .copied()
        .filter(|view| !retained.contains(view))
        .collect();
    for retained_view in stale {
        if let Some(entry) = cache.views.remove(&retained_view) {
            cache.retire_entry(entry, frame, &mut scene_history.lifecycle);
        }
    }
    cache.reclaim_retired(&scene_history.lifecycle);
}

#[cfg(test)]
#[path = "gpu_tests.rs"]
mod gpu_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_architecture::gpu_scene::GpuCompletionValue;

    #[test]
    fn history_uses_shared_frame_and_preserves_same_frame_encoded_guard() {
        let mut cache = TaaHistoryCache::default();
        let owner = cache.allocate_instance_id();
        cache.begin_frame(41);
        assert_eq!(cache.frame, 41);
        assert!(cache.mark_encoded(owner));
        cache.begin_frame(41);
        assert!(!cache.mark_encoded(owner));
        cache.begin_frame(44);
        assert_eq!(cache.frame, 44);
        assert!(cache.mark_encoded(owner));
    }

    #[test]
    #[should_panic(expected = "shared TAA frame must not go backwards")]
    fn history_rejects_rewound_shared_frame() {
        let mut cache = TaaHistoryCache::default();
        cache.begin_frame(41);
        cache.begin_frame(40);
    }

    fn binding(frame: u64, version: u32, texture: u32, size: UVec2) -> FabricHistoryBinding {
        let template = history_template(size);
        FabricHistoryBinding {
            owner: FabricHistoryOwner::Instance(
                crate::gpu::fabric_history::FabricHistoryInstanceId::new(7),
            ),
            template,
            binding: FrameResourceBinding {
                key: TAA_HISTORY_RESOURCE,
                frame,
                version,
                physical: PhysicalResource::Texture(rhi::TextureId::from_parts(texture, 1)),
                layout: template.layout,
                alignment: template.alignment,
            },
        }
    }

    #[test]
    fn exact_previous_frame_requires_completion_publication() {
        let size = UVec2::new(16, 9);
        let mut lifecycle = crate::gpu::fabric_history::FabricHistoryLifecycle::default();
        let previous = binding(4, 1, 11, size);
        let serial = lifecycle.enqueue([previous]).unwrap();
        assert!(lifecycle
            .validate_import(previous.owner, previous.binding)
            .is_err());
        lifecycle
            .mark_submitted(serial, GpuCompletionValue(3))
            .unwrap();
        assert!(lifecycle
            .validate_import(previous.owner, previous.binding)
            .is_err());
        lifecycle.publish_completed(GpuCompletionValue(3)).unwrap();
        assert!(lifecycle
            .validate_import(previous.owner, previous.binding)
            .is_ok());
        assert!(lifecycle
            .validate_import(previous.owner, binding(3, 1, 11, size).binding)
            .is_err());
    }

    #[test]
    fn resize_generation_and_physical_identity_invalidate_previous_import() {
        let old = binding(8, 1, 20, UVec2::new(16, 9));
        let resized = binding(9, 2, 21, UVec2::new(32, 18));
        assert_ne!(old.template.layout, resized.template.layout);
        assert_ne!(old.binding.version, resized.binding.version);
        assert_ne!(old.binding.physical, resized.binding.physical);
    }

    #[test]
    fn producer_is_current_write_slot_and_consumer_is_previous_read_slot() {
        let size = UVec2::new(8, 8);
        let producer_frame = 12;
        let producer = binding(producer_frame, 3, 31, size);
        let consumer = binding(producer_frame - 1, 3, 30, size);
        assert_eq!(consumer.binding.frame + 1, producer.binding.frame);
        assert_ne!(consumer.binding.physical, producer.binding.physical);
    }

    #[test]
    fn published_frame_becomes_the_next_frame_consumer() {
        let size = UVec2::new(8, 8);
        let frame_one = binding(1, 1, 51, size);
        let frame_two = binding(2, 1, 52, size);
        let mut lifecycle = crate::gpu::fabric_history::FabricHistoryLifecycle::default();

        let first_serial = lifecycle.enqueue([frame_one]).unwrap();
        lifecycle
            .mark_submitted(first_serial, GpuCompletionValue(1))
            .unwrap();
        lifecycle.publish_completed(GpuCompletionValue(1)).unwrap();
        assert!(lifecycle
            .validate_import(frame_one.owner, frame_one.binding)
            .is_ok());

        let second_serial = lifecycle.enqueue([frame_two]).unwrap();
        assert!(lifecycle
            .validate_import(frame_two.owner, frame_two.binding)
            .is_err());
        lifecycle
            .mark_submitted(second_serial, GpuCompletionValue(2))
            .unwrap();
        lifecycle.publish_completed(GpuCompletionValue(2)).unwrap();
        assert!(lifecycle
            .validate_import(frame_two.owner, frame_two.binding)
            .is_ok());
    }

    #[test]
    fn retirement_of_replaced_owner_does_not_retire_new_owner() {
        let size = UVec2::new(16, 9);
        let old = binding(20, 1, 41, size);
        let new = FabricHistoryBinding {
            owner: FabricHistoryOwner::Instance(
                crate::gpu::fabric_history::FabricHistoryInstanceId::new(8),
            ),
            ..binding(21, 1, 42, size)
        };
        let mut lifecycle = crate::gpu::fabric_history::FabricHistoryLifecycle::default();
        lifecycle
            .retire_before_after(old.owner, TAA_HISTORY_RESOURCE, 21, GpuCompletionValue(5))
            .unwrap();
        assert_eq!(
            lifecycle.retired_before(old.owner, TAA_HISTORY_RESOURCE),
            None
        );
        let serial = lifecycle.enqueue([new]).unwrap();
        lifecycle
            .mark_submitted(serial, GpuCompletionValue(4))
            .unwrap();
        lifecycle.publish_completed(GpuCompletionValue(4)).unwrap();
        assert!(lifecycle.validate_import(new.owner, new.binding).is_ok());
        assert_eq!(
            lifecycle.retired_before(old.owner, TAA_HISTORY_RESOURCE),
            None
        );
        lifecycle.publish_completed(GpuCompletionValue(5)).unwrap();
        assert!(lifecycle.validate_import(new.owner, new.binding).is_ok());
        assert_eq!(
            lifecycle.retired_before(old.owner, TAA_HISTORY_RESOURCE),
            Some(21)
        );
    }
}
