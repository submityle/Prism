//! CPU gates for sampler capture, immutable identity and atomic row publication.

use std::{collections::BTreeSet, sync::Arc};

use prism_asset::{AssetId, AssetIndex};
use prism_image::Image;
use prism_render_driver::{
    AddressMode, CompareFunction, Extent3d, FilterMode, SamplerBorderColor, SamplerDescriptor,
    TextureFormat,
};
use prism_render_material::{
    fallback_material_record, GpuMaterialTexture, MaterialRegistry, MaterialSamplerPolicy,
    NO_VIRTUAL_TEXTURE, PORTABLE_TEXTURE_ATLAS,
};

use super::super::{
    sampler::capture_sampler, NativeVtError, NativeVtSourceRequest, NativeVtSources,
};
use super::{prepare_row_updates, row_identity, PublishedSource, ResidentSource, UploadLayout};
use crate::material::TextureSlotHeap;

fn image_id(index: u32) -> AssetId<Image> {
    AssetId::new(AssetIndex::from_parts(index, 1))
}

fn image(sampler: SamplerDescriptor) -> Image {
    Image::with_sampler(
        Extent3d::new_2d(1, 1),
        TextureFormat::Rgba8Unorm,
        vec![9, 7, 5, 3],
        sampler,
    )
    .unwrap()
}

fn request(texture_id: u32) -> NativeVtSourceRequest {
    NativeVtSourceRequest {
        texture_id,
        page_size: 2,
    }
}

fn upload_layout(heap: &TextureSlotHeap) -> Arc<UploadLayout> {
    Arc::new(UploadLayout {
        heap: heap.incarnation(),
        residency: Default::default(),
    })
}

#[test]
fn native_sampler_nearest_and_independent_filter_bits() {
    let default = capture_sampler(&SamplerDescriptor::default()).unwrap();
    assert_eq!(default, MaterialSamplerPolicy::DEFAULT);
    assert_eq!(default.flags, 0);
    assert_eq!(default.lod_min_bits, 0.0f32.to_bits());
    assert_eq!(default.lod_max_bits, 32.0f32.to_bits());
    assert_eq!(default.anisotropy, 1);
    for filters in 0..8 {
        let filter = |mask| {
            if filters & mask == 0 {
                FilterMode::Nearest
            } else {
                FilterMode::Linear
            }
        };
        let sampler = SamplerDescriptor {
            mag_filter: filter(1),
            min_filter: filter(2),
            mipmap_filter: filter(4),
            ..SamplerDescriptor::default()
        };
        let policy = capture_sampler(&sampler).unwrap();
        assert_eq!(policy.flags, filters << 4);
        assert!(policy.is_valid());
    }
}

#[test]
fn native_sampler_clamp_repeat_mirror_and_border_are_independent_per_axis() {
    let modes = [
        AddressMode::ClampToEdge,
        AddressMode::Repeat,
        AddressMode::MirrorRepeat,
        AddressMode::ClampToBorder,
    ];
    for (u, &address_mode_u) in modes.iter().enumerate() {
        for (v, &address_mode_v) in modes.iter().enumerate() {
            let sampler = SamplerDescriptor {
                address_mode_u,
                address_mode_v,
                ..SamplerDescriptor::default()
            };
            assert_eq!(
                capture_sampler(&sampler).unwrap().flags,
                u as u32 | ((v as u32) << 2)
            );
        }
    }
    for (color, bits) in [
        (None, 0),
        (Some(SamplerBorderColor::TransparentBlack), 0),
        (Some(SamplerBorderColor::OpaqueBlack), 1),
        (Some(SamplerBorderColor::OpaqueWhite), 2),
    ] {
        for (u, v) in [(3, 0), (0, 3), (3, 3)] {
            let sampler = SamplerDescriptor {
                address_mode_u: modes[u],
                address_mode_v: modes[v],
                border_color: color,
                ..SamplerDescriptor::default()
            };
            assert_eq!(
                capture_sampler(&sampler).unwrap().flags,
                u as u32 | ((v as u32) << 2) | (bits << 7)
            );
        }
    }
}

#[test]
fn native_sampler_preserves_fractional_lod_and_valid_anisotropy() {
    for anisotropy in [1, 2, 8, 16] {
        let sampler = SamplerDescriptor {
            lod_min_clamp: 0.25,
            lod_max_clamp: 7.75,
            anisotropy_clamp: anisotropy,
            ..SamplerDescriptor::linear_repeat()
        };
        let policy = capture_sampler(&sampler).unwrap();
        assert_eq!(policy.flags, 1 | (1 << 2) | (7 << 4));
        assert_eq!(policy.lod_min_bits, 0.25f32.to_bits());
        assert_eq!(policy.lod_max_bits, 7.75f32.to_bits());
        assert_eq!(policy.anisotropy, u32::from(anisotropy));
    }
    let point_lod = SamplerDescriptor {
        lod_min_clamp: 2.5,
        lod_max_clamp: 2.5,
        ..SamplerDescriptor::default()
    };
    let policy = capture_sampler(&point_lod).unwrap();
    assert_eq!(policy.lod_min_bits, policy.lod_max_bits);
}

#[test]
fn native_sampler_canonicalizes_unused_state_and_signed_zero() {
    let sampler = SamplerDescriptor {
        label: Some("ignored debug label".into()),
        address_mode_w: AddressMode::ClampToBorder,
        border_color: Some(SamplerBorderColor::OpaqueWhite),
        lod_min_clamp: -0.0,
        ..SamplerDescriptor::default()
    };
    assert_eq!(
        capture_sampler(&sampler).unwrap(),
        MaterialSamplerPolicy::DEFAULT
    );
    let mut sources = NativeVtSources::default();
    let original = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::default()),
            request(7),
        )
        .unwrap();
    let repeated = sources
        .capture_image(image_id(1), &image(sampler), request(7))
        .unwrap();
    assert!(Arc::ptr_eq(&original, &repeated));
}

#[test]
fn native_sampler_rejects_comparison_invalid_lod_and_anisotropy_without_fallback() {
    let mut invalid = vec![SamplerDescriptor {
        compare: Some(CompareFunction::LessEqual),
        ..SamplerDescriptor::default()
    }];
    for (min, max) in [
        (-0.5, 1.0),
        (2.0, 1.0),
        (0.0, -1.0),
        (f32::NAN, 1.0),
        (0.0, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (0.0, f32::INFINITY),
        (f32::NEG_INFINITY, 1.0),
    ] {
        invalid.push(SamplerDescriptor {
            lod_min_clamp: min,
            lod_max_clamp: max,
            ..SamplerDescriptor::default()
        });
    }
    for anisotropy in [0, 17, u16::MAX] {
        invalid.push(SamplerDescriptor {
            anisotropy_clamp: anisotropy,
            ..SamplerDescriptor::linear_repeat()
        });
    }
    for nearest in 0..3 {
        let mut sampler = SamplerDescriptor {
            anisotropy_clamp: 4,
            ..SamplerDescriptor::linear_repeat()
        };
        match nearest {
            0 => sampler.mag_filter = FilterMode::Nearest,
            1 => sampler.min_filter = FilterMode::Nearest,
            _ => sampler.mipmap_filter = FilterMode::Nearest,
        }
        invalid.push(sampler);
    }
    for sampler in invalid {
        assert_eq!(
            capture_sampler(&sampler),
            Err(NativeVtError::InvalidSampler)
        );
        let mut sources = NativeVtSources::default();
        let old = sources
            .capture_image(
                image_id(1),
                &image(SamplerDescriptor::default()),
                request(7),
            )
            .unwrap();
        assert!(matches!(
            sources.capture_image(image_id(1), &image(sampler), request(7)),
            Err(NativeVtError::InvalidSampler)
        ));
        assert!(sources.get(7).is_none());
        assert!(!sources.is_current(&old));
        assert_eq!(old.sampler_policy(), MaterialSamplerPolicy::DEFAULT);
        assert_eq!(old.cpu_snapshot().unwrap().bytes(), &[9, 7, 5, 3]);
    }
}

#[test]
fn native_sampler_only_capture_rotates_token_shares_bytes_and_retains_old_snapshot() {
    let mut sources = NativeVtSources::default();
    let old = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::default()),
            request(7),
        )
        .unwrap();
    let old_snapshot = old.cpu_snapshot().unwrap().clone();
    let changed = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::linear_repeat()),
            request(7),
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&old, &changed));
    assert!(Arc::ptr_eq(&old.content, &changed.content));
    assert!(changed.revision() > old.revision());
    assert!(!sources.is_current(&old));
    assert!(sources.is_current(&changed));
    assert_eq!(old.sampler_policy(), MaterialSamplerPolicy::DEFAULT);
    assert_eq!(changed.sampler_policy().flags, 1 | (1 << 2) | (7 << 4));
    assert_eq!(
        old_snapshot.bytes(),
        changed.cpu_snapshot().unwrap().bytes()
    );
    assert!(std::ptr::eq(
        old_snapshot.bytes().as_ptr(),
        changed.cpu_snapshot().unwrap().bytes().as_ptr(),
    ));
    let repeated = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::linear_repeat()),
            request(7),
        )
        .unwrap();
    assert!(Arc::ptr_eq(&changed, &repeated));
    sources.remove_image(image_id(1));
    drop((old, changed, repeated));
    assert_eq!(old_snapshot.bytes(), &[9, 7, 5, 3]);
}

#[test]
fn native_sampler_raw_insert_uses_default_and_explicit_insert_validates_before_mutation() {
    let mut sources = NativeVtSources::default();
    let captured = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::linear_repeat()),
            request(7),
        )
        .unwrap();
    let snapshot = captured.cpu_snapshot().unwrap().clone();
    let raw = sources.insert(image_id(1), snapshot.clone()).unwrap();
    assert_eq!(raw.sampler_policy(), MaterialSamplerPolicy::DEFAULT);
    assert!(!sources.is_current(&captured));
    let invalid = MaterialSamplerPolicy {
        flags: 1 << 31,
        ..MaterialSamplerPolicy::DEFAULT
    };
    assert!(matches!(
        sources.insert_with_sampler(image_id(1), snapshot.clone(), invalid),
        Err(NativeVtError::InvalidSampler)
    ));
    assert!(sources.is_current(&raw));
    let explicit = sources
        .insert_with_sampler(image_id(1), snapshot, captured.sampler_policy())
        .unwrap();
    assert_eq!(explicit.sampler_policy(), captured.sampler_policy());
    assert_eq!(explicit.revision(), raw.revision() + 1);
    assert!(!sources.is_current(&raw));
}

#[test]
fn native_sampler_virtual_and_portable_templates_override_authored_policy() {
    for portable in [false, true] {
        let mut sources = NativeVtSources::default();
        let source = sources
            .capture_image(
                image_id(1),
                &image(SamplerDescriptor::linear_repeat()),
                request(7),
            )
            .unwrap();
        let mut heap = TextureSlotHeap::new(8);
        let slot = heap.acquire(image_id(1)).unwrap();
        let resident = ResidentSource {
            source,
            slot,
            portable,
            upload: upload_layout(&heap),
        };
        let authored = GpuMaterialTexture::non_virtual(slot.index, slot.generation, 11, 13);
        let published = PublishedSource::new(&resident);
        assert!(published.valid(&sources, &heap));
        let row = published.row(&authored);
        assert_eq!(row, resident.row(&authored));
        assert_eq!(row.sampler_policy(), resident.source.sampler_policy());
        assert_eq!((row.semantic, row.sampler_index), (11, 13));
        assert_eq!(
            row.virtual_texture_id,
            if portable { PORTABLE_TEXTURE_ATLAS } else { 7 }
        );
        let changed = GpuMaterialTexture {
            semantic: 17,
            sampler_index: 19,
            ..authored
        };
        let changed = published.row(&changed);
        assert_eq!((changed.semantic, changed.sampler_index), (17, 19));
        assert_eq!(changed.sampler_policy(), resident.source.sampler_policy());
    }
}

#[test]
fn native_sampler_publication_replacement_and_revocation_write_policy_atomically() {
    for portable in [false, true] {
        let mut sources = NativeVtSources::default();
        let source = sources
            .capture_image(
                image_id(1),
                &image(SamplerDescriptor::linear_repeat()),
                request(7),
            )
            .unwrap();
        let mut heap = TextureSlotHeap::new(8);
        let slot = heap.acquire(image_id(1)).unwrap();
        let resident = ResidentSource {
            source,
            slot,
            portable,
            upload: upload_layout(&heap),
        };
        let first = PublishedSource::new(&resident);
        let previous = BTreeSet::from([row_identity(&first.template)]);
        let mut registry = MaterialRegistry::new(8);
        let handle = registry.allocate().unwrap();
        let mut record = fallback_material_record(handle, u64::from(u32::MAX));
        record.textures = vec![
            GpuMaterialTexture::non_virtual(slot.index, slot.generation, 11, 13),
            GpuMaterialTexture::non_virtual(slot.index, slot.generation, 17, 19),
        ];
        registry.publish(record).unwrap();
        registry.take_dirty();
        let before = registry.snapshot();
        let updates = prepare_row_updates(&registry, &BTreeSet::new(), &[first.clone()]);
        assert_eq!(updates.len(), 2);
        assert_eq!(registry.update_texture_residency(&updates), Ok(1));
        assert_eq!(registry.snapshot().epoch, before.epoch + 1);
        assert_eq!(registry.take_dirty(), vec![handle.index]);
        assert_eq!(registry.get(handle).unwrap().revision, u32::MAX);
        assert!(registry
            .get(handle)
            .unwrap()
            .textures
            .iter()
            .all(|row| { row.sampler_policy() == resident.source.sampler_policy() }));

        // Same payload and heap slot, different sampler: the old token is no
        // longer qualified. Without an explicit reuse publication, revoke it.
        let replacement = sources
            .capture_image(
                image_id(1),
                &image(SamplerDescriptor::default()),
                request(7),
            )
            .unwrap();
        assert!(!first.valid(&sources, &heap));
        assert_eq!(
            resident.validate(&sources, &heap),
            Err(NativeVtError::StaleSource(7))
        );
        let updates = prepare_row_updates(&registry, &previous, &[]);
        assert_eq!(registry.update_texture_residency(&updates), Ok(1));
        assert!(registry.get(handle).unwrap().textures.iter().all(|row| {
            row.virtual_texture_id == NO_VIRTUAL_TEXTURE
                && row.sampler_policy() == MaterialSamplerPolicy::DEFAULT
        }));

        let replacement = PublishedSource::new(&ResidentSource {
            source: replacement,
            slot,
            portable,
            upload: upload_layout(&heap),
        });
        let updates = prepare_row_updates(&registry, &previous, &[replacement]);
        assert_eq!(registry.update_texture_residency(&updates), Ok(1));
        assert!(registry
            .get(handle)
            .unwrap()
            .textures
            .iter()
            .all(|row| { row.sampler_policy() == MaterialSamplerPolicy::DEFAULT }));
        assert_eq!(registry.get(handle).unwrap().revision, u32::MAX);

        // A qualified sampler-only replacement has identical residency words.
        // Stale exact-row preflight must reject the whole batch before writing.
        let source = sources
            .capture_image(
                image_id(1),
                &image(SamplerDescriptor {
                    address_mode_u: AddressMode::ClampToBorder,
                    border_color: Some(SamplerBorderColor::OpaqueWhite),
                    lod_min_clamp: 0.25,
                    lod_max_clamp: 7.75,
                    ..SamplerDescriptor::linear_repeat()
                }),
                request(7),
            )
            .unwrap();
        let policy = source.sampler_policy();
        let next = PublishedSource::new(&ResidentSource {
            source,
            slot,
            portable,
            upload: upload_layout(&heap),
        });
        assert!(next.valid(&sources, &heap));
        let updates = prepare_row_updates(&registry, &previous, &[next]);
        assert_eq!(updates.len(), 2);
        assert!(updates.iter().all(|update| {
            row_identity(&update.expected) == row_identity(&update.replacement)
                && update.expected.sampler_policy() == MaterialSamplerPolicy::DEFAULT
                && update.replacement.sampler_policy() == policy
        }));
        let mut stale = updates.clone();
        stale[1].expected.sampler_flags ^= 1;
        let before = registry.snapshot();
        let rows = registry.get(handle).unwrap().textures.clone();
        assert!(registry.update_texture_residency(&stale).is_err());
        assert_eq!(registry.snapshot(), before);
        assert_eq!(registry.get(handle).unwrap().textures, rows);
        assert_eq!(registry.update_texture_residency(&updates), Ok(1));
        assert_eq!(registry.snapshot().epoch, before.epoch + 1);
        assert!(registry
            .get(handle)
            .unwrap()
            .textures
            .iter()
            .all(|row| row.sampler_policy() == policy));
        assert_eq!(registry.get(handle).unwrap().revision, u32::MAX);

        // A late authored row from the first publication is still revoked,
        // including its policy, after multiple sampler replacements.
        let handle = registry.allocate().unwrap();
        let mut late = fallback_material_record(handle, 1);
        late.textures = vec![first.template];
        registry.publish(late).unwrap();
        let updates = prepare_row_updates(&registry, &previous, &[]);
        registry.update_texture_residency(&updates).unwrap();
        let late = registry.get(handle).unwrap().textures[0];
        assert_eq!(late.virtual_texture_id, NO_VIRTUAL_TEXTURE);
        assert_eq!(late.sampler_policy(), MaterialSamplerPolicy::DEFAULT);
    }
}

#[test]
fn native_sampler_revocation_leaves_unowned_policy_and_reused_slot_generation_alone() {
    let mut sources = NativeVtSources::default();
    let source = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::linear_repeat()),
            request(7),
        )
        .unwrap();
    let mut heap = TextureSlotHeap::new(8);
    let slot = heap.acquire(image_id(1)).unwrap();
    let published = PublishedSource::new(&ResidentSource {
        source,
        slot,
        portable: false,
        upload: upload_layout(&heap),
    });
    let old = published.template;
    let previous = BTreeSet::from([row_identity(&old)]);
    sources.remove_image(image_id(1));
    heap.release(image_id(1));
    let reused = heap.acquire(image_id(2)).unwrap();
    assert_eq!(reused.index, slot.index);
    assert_ne!(reused.generation, slot.generation);
    assert!(!published.valid(&sources, &heap));

    let unowned =
        GpuMaterialTexture::with_virtual_texture(slot.index, slot.generation, 23, 29, 99, 1, 1, 2)
            .with_sampler_policy(old.sampler_policy());
    let reused = GpuMaterialTexture {
        generation: reused.generation,
        ..old
    };
    let mut registry = MaterialRegistry::new(8);
    let handle = registry.allocate().unwrap();
    let mut record = fallback_material_record(handle, 1);
    record.textures = vec![old, unowned, reused];
    registry.publish(record).unwrap();
    let updates = prepare_row_updates(&registry, &previous, &[]);
    assert_eq!(updates.len(), 1);
    assert_eq!(registry.update_texture_residency(&updates), Ok(1));
    let rows = &registry.get(handle).unwrap().textures;
    assert_eq!(rows[0].sampler_policy(), MaterialSamplerPolicy::DEFAULT);
    assert_eq!(rows[0].virtual_texture_id, NO_VIRTUAL_TEXTURE);
    assert_eq!(rows[1], unowned);
    assert_eq!(rows[2], reused);
}

#[test]
fn native_sampler_published_template_retains_policy_without_pinning_source_bytes() {
    let mut sources = NativeVtSources::default();
    let source = sources
        .capture_image(
            image_id(1),
            &image(SamplerDescriptor::linear_repeat()),
            request(7),
        )
        .unwrap();
    let weak = Arc::downgrade(&source);
    let policy = source.sampler_policy();
    let mut heap = TextureSlotHeap::new(8);
    let slot = heap.acquire(image_id(1)).unwrap();
    let published = PublishedSource::new(&ResidentSource {
        source,
        slot,
        portable: false,
        upload: upload_layout(&heap),
    });
    sources.remove_image(image_id(1));
    assert!(weak.upgrade().is_none());
    assert_eq!(published.template.sampler_policy(), policy);
    assert!(!published.valid(&sources, &heap));
}
