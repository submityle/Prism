//! GPU-free regressions for the production composite preparation/selection policy.

use super::CompositeBindGroups;
use crate::gpu::fabric_history::{
    FabricHistoryBinding, FabricHistoryInstanceId, FabricHistoryOwner,
};
use prism_render_architecture::{
    frame_graph::ResourceLifetime,
    render_fabric::{
        FrameResourceBinding, PhysicalResource, ResourceLayout, ResourceTemplate,
        TAA_HISTORY_RESOURCE,
    },
};
use prism_render_driver as rhi;

fn producer(frame: u64) -> FabricHistoryBinding {
    let template = ResourceTemplate {
        key: TAA_HISTORY_RESOURCE,
        lifetime: ResourceLifetime::Persistent,
        layout: ResourceLayout::Texture {
            extent: [16, 9, 1],
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Rgba16Float,
            mip_levels: 1,
            samples: 1,
            usage: rhi::TextureUsages::STORAGE_BINDING | rhi::TextureUsages::TEXTURE_BINDING,
        },
        alignment: 1,
    };
    FabricHistoryBinding {
        owner: FabricHistoryOwner::Instance(FabricHistoryInstanceId::new(7)),
        template,
        binding: FrameResourceBinding {
            key: template.key,
            frame,
            version: 1,
            physical: PhysicalResource::Texture(rhi::TextureId::from_parts(11, 1)),
            layout: template.layout,
            alignment: template.alignment,
        },
    }
}

fn taa_groups(producer: FabricHistoryBinding) -> CompositeBindGroups<&'static str> {
    CompositeBindGroups::prepare(&"raw", Some((&"taa", producer)), None, |source| *source)
}

#[test]
fn composite_taa_skipped_dispatch_uses_raw_then_same_frame_retry_uses_taa() {
    let producer = producer(41);
    let groups = taa_groups(producer);
    // Pipeline-not-ready, rejected bindings and prepare failure all leave the
    // producer unencoded, despite ViewTaa and its bind group being resident.
    assert_eq!(groups.select(41, Some(producer), |_| false), &"raw");
    // No re-preparation is needed after a successful retry in the same frame.
    assert_eq!(
        groups.select(41, Some(producer), |binding| binding == producer),
        &"taa"
    );
}

#[test]
fn composite_taa_stale_shared_frame_does_not_consult_old_encoded_guard() {
    let producer = producer(41);
    let groups = taa_groups(producer);
    assert_eq!(
        groups.select(42, Some(producer), |_| panic!("stale prepared frame")),
        &"raw"
    );
}

#[test]
fn composite_taa_disabled_or_removed_uses_raw_even_if_previously_encoded() {
    let groups = taa_groups(producer(41));
    assert_eq!(
        groups.select(41, None, |_| panic!("no current TAA producer")),
        &"raw"
    );
}

#[test]
fn composite_taa_requires_exact_live_and_encoded_producer_identity() {
    let original = producer(41);
    let groups = taa_groups(original);
    let mut alternatives = Vec::new();
    let mut changed = original;
    changed.owner = FabricHistoryOwner::Instance(FabricHistoryInstanceId::new(8));
    alternatives.push(changed);
    changed = original;
    changed.binding.frame += 1;
    alternatives.push(changed);
    changed = original;
    changed.binding.version += 1;
    alternatives.push(changed);
    changed = original;
    changed.binding.physical = PhysicalResource::Texture(rhi::TextureId::from_parts(12, 1));
    alternatives.push(changed);
    changed = original;
    changed.binding.physical = PhysicalResource::Texture(rhi::TextureId::from_parts(11, 2));
    alternatives.push(changed);
    changed = original;
    changed.binding.alignment = 2;
    alternatives.push(changed);
    changed = original;
    if let ResourceLayout::Texture { extent, .. } = &mut changed.binding.layout {
        extent[0] += 1;
    }
    alternatives.push(changed);
    changed = original;
    changed.template.lifetime = ResourceLifetime::Transient;
    alternatives.push(changed);
    changed = original;
    changed.template.alignment = 2;
    alternatives.push(changed);
    for replacement in alternatives {
        // A new live component must not authorize the prepared old bind group.
        assert_eq!(
            groups.select(41, Some(replacement), |_| panic!("stale prepared producer")),
            &"raw"
        );
        // Nor may another view/allocation/frame's encoding authorize it.
        assert_eq!(
            groups.select(41, Some(original), |binding| binding == replacement),
            &"raw"
        );
    }
}

#[test]
fn composite_taa_prepares_raw_and_resolved_groups_once_not_during_selection() {
    let producer = producer(41);
    let mut created = Vec::new();
    let groups = CompositeBindGroups::prepare(&"raw", Some((&"taa", producer)), None, |source| {
        created.push(*source);
        *source
    });
    assert_eq!(created, ["raw", "taa"]);
    assert_eq!(groups.select(41, Some(producer), |_| false), &"raw");
    assert_eq!(groups.select(41, Some(producer), |_| true), &"taa");
    assert_eq!(created, ["raw", "taa"]);
}

#[test]
fn composite_upscale_keeps_priority_without_unused_taa_or_raw_groups() {
    let producer = producer(41);
    let mut created = Vec::new();
    let groups = CompositeBindGroups::prepare(
        &"raw",
        Some((&"taa", producer)),
        Some(&"upscale"),
        |source| {
            created.push(*source);
            *source
        },
    );
    assert_eq!(created, ["upscale"]);
    for current in [None, Some(producer)] {
        assert_eq!(
            groups.select(41, current, |_| panic!("upscale must bypass TAA")),
            &"upscale"
        );
    }
}

#[test]
fn composite_without_temporal_output_prepares_only_raw() {
    let mut created = Vec::new();
    let groups = CompositeBindGroups::prepare(&"raw", None, None, |source| {
        created.push(*source);
        *source
    });
    assert_eq!(created, ["raw"]);
    assert_eq!(groups.select(41, None, |_| false), &"raw");
}
