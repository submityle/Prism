//! Raw material-view ownership, publication and rollback contracts. Physical
//! interpretation of these views is tested by material_texture_view_gpu.

use super::*;
use crate::{FallbackTextures, MaterialTextureSlots, RenderAssets, TextureSlotHeap};
use prism_render_driver::{DeviceDescriptor, Instance, RequestAdapterOptions};
use prism_render_driver_null::{NullDevice, NullInstance, NullQueue};

fn device() -> (NullDevice, NullQueue) {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap();
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .unwrap()
}

fn source(format: TextureFormat) -> Image {
    Image::new(
        Extent3d::new_2d(2, 1),
        format,
        vec![128, 96, 64, 32, 255, 192, 160, 224],
    )
    .unwrap()
}

/// One extra view shares the storage; linear formats retain the single-view
/// allocation count, and unload releases every resource exactly once.
#[test]
fn only_srgb_storage_allocates_a_separate_material_view() {
    let (device, queue) = device();
    for format in [
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8Unorm,
    ] {
        let image = prepare_image(&device, &queue, &source(format), None);
        assert_eq!(image.format, format);
        if format.is_srgb() {
            assert_ne!(image.view, image.material_view());
            assert_eq!(device.live_resource_count(), 4);
        } else {
            assert_eq!(image.view, image.material_view());
            assert_eq!(device.live_resource_count(), 3);
        }
        <GpuImage as RenderAsset>::unload(&image, &device);
        assert_eq!(device.live_resource_count(), 0);
    }
}

/// A failed transaction may have created either view. Both must be reclaimed
/// without releasing any older published image or its shared sampler.
#[test]
fn raw_view_transaction_rollback_preserves_the_published_generation() {
    let (device, queue) = device();
    let published = prepare_image(
        &device,
        &queue,
        &source(TextureFormat::Rgba8UnormSrgb),
        None,
    );
    for include_sampler in [false, true] {
        let mut transaction = ImageResourceTransaction::new(&device);
        let format = TextureFormat::Rgba8UnormSrgb;
        let texture = transaction.create_texture(&TextureDescriptor::new_2d(
            Extent3d::new_2d(2, 1),
            format,
            IMAGE_TEXTURE_USAGES | TextureUsages::RAW_SRGB_VIEW,
        ));
        transaction.create_view(texture);
        transaction.create_material_view(texture, format).unwrap();
        if include_sampler {
            transaction.create_sampler(&SamplerDescriptor::default());
        }
        assert_eq!(
            device.live_resource_count(),
            7 + usize::from(include_sampler)
        );
        drop(transaction);
        assert_eq!(device.live_resource_count(), 4);
    }
    <GpuImage as RenderAsset>::unload(&published, &device);
    assert_eq!(device.live_resource_count(), 0);
}

/// Format changes and repeated sRGB replacement must release both old views
/// while preserving immutable sampler reuse and generation-checked new IDs.
#[test]
fn replacement_reconciles_one_or_two_views_without_leaks() {
    let (device, queue) = device();
    let mut published = prepare_image(
        &device,
        &queue,
        &source(TextureFormat::Rgba8UnormSrgb),
        None,
    );
    let sampler = published.sampler;
    for format in [
        TextureFormat::Rgba8UnormSrgb,
        TextureFormat::Rgba8Unorm,
        TextureFormat::Bgra8UnormSrgb,
        TextureFormat::Bgra8Unorm,
    ] {
        let replacement = prepare_image(&device, &queue, &source(format), Some(&published));
        assert_ne!(replacement.texture, published.texture);
        assert_ne!(replacement.material_view(), published.material_view());
        assert_eq!(replacement.sampler, sampler);
        assert_eq!(
            device.live_resource_count(),
            if format.is_srgb() { 4 } else { 3 }
        );
        published = replacement;
    }
    <GpuImage as RenderAsset>::unload(&published, &device);
    assert_eq!(device.live_resource_count(), 0);
}

/// Binding publication must select the raw view even though the generic image
/// still exposes its authored sRGB view. A replacement preserves the old
/// snapshot until its explicit owner releases it.
#[test]
fn material_slot_snapshots_select_the_raw_view_and_keep_old_ids() {
    let (device, queue) = device();
    let mut assets = prism_asset::Assets::<Image>::new();
    let input = source(TextureFormat::Rgba8UnormSrgb);
    let id = assets.insert(input.clone()).id();
    let mut heap = TextureSlotHeap::new(8);
    let slot = heap.acquire(id).unwrap();
    let mut images = RenderAssets::<GpuImage>::new();
    let first = prepare_image(&device, &queue, &input, None);
    let first_raw = first.material_view();
    assert_ne!(first_raw, first.view);
    images.insert(id, first);
    let fallbacks = FallbackTextures::new(&device, &queue);
    let mut old_slots = MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, &heap);
    assert_eq!(old_slots.views()[slot.index as usize], first_raw);
    let replacement = prepare_image(&device, &queue, &input, None);
    let new_raw = replacement.material_view();
    let old_image = images.insert(id, replacement).unwrap();
    let mut new_slots = MaterialTextureSlots::build(&device, &queue, &images, &fallbacks, &heap);
    assert_ne!(new_raw, first_raw);
    assert_eq!(old_slots.views()[slot.index as usize], first_raw);
    assert_eq!(new_slots.views()[slot.index as usize], new_raw);
    assert_eq!(new_slots.generations(), old_slots.generations());
    old_slots.release(&device);
    <GpuImage as RenderAsset>::unload(&old_image, &device);
    new_slots.release(&device);
    <GpuImage as RenderAsset>::unload(&images.remove(id).unwrap(), &device);
    fallbacks.release(&device);
    assert_eq!(device.live_resource_count(), 0);
}
