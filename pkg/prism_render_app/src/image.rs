//! The GPU form of an [`Image`]: texture, view, and sampler.
//!
//! [`GpuImage`] is what a material binding reaches for — the sampled texture and
//! the sampler it declared — and it is prepared and released by the render-asset
//! pipeline (`register_render_assets::<I, GpuImage>`), so an image created or
//! changed in the simulation reaches the GPU without the renderer knowing
//! anything about the image's authoring side.

use core::sync::atomic::AtomicBool;
use prism_asset::AssetId;
use prism_image::Image;
use prism_render_driver::{
    Extent3d, ImageDataLayout, RenderDevice, RenderQueue, SamplerDescriptor, SamplerId,
    TextureDescriptor, TextureFormat, TextureId, TextureUsages, TextureViewDescriptor,
    TextureViewId, TextureWrite,
};

use crate::render_asset::{PrepareAssetError, RenderAsset};

/// Owns resources created during one image replacement until the upload commits.
///
/// The RHI currently exposes fire-and-forget creation and upload methods, so a
/// backend failure is reported as an unwind rather than a typed `Result`. This
/// guard still gives successful resource creations transactional cleanup on
/// unwind and, more importantly, keeps the previous representation untouched
/// until the replacement upload has returned.
struct ImageResourceTransaction<'a> {
    device: &'a dyn RenderDevice,
    texture: Option<TextureId>,
    view: Option<TextureViewId>,
    material_view: Option<TextureViewId>,
    sampler: Option<SamplerId>,
    committed: bool,
}

impl<'a> ImageResourceTransaction<'a> {
    fn new(device: &'a dyn RenderDevice) -> Self {
        Self {
            device,
            texture: None,
            view: None,
            material_view: None,
            sampler: None,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }

    fn create_texture(&mut self, descriptor: &TextureDescriptor) -> TextureId {
        let texture = self.device.create_texture(descriptor);
        self.texture = Some(texture);
        texture
    }

    fn create_view(&mut self, texture: TextureId) -> TextureViewId {
        let view = self
            .device
            .create_texture_view(texture, &TextureViewDescriptor::default());
        self.view = Some(view);
        view
    }

    fn create_sampler(&mut self, descriptor: &SamplerDescriptor) -> SamplerId {
        let sampler = self.device.create_sampler(descriptor);
        self.sampler = Some(sampler);
        sampler
    }

    fn create_material_view(
        &mut self,
        texture: TextureId,
        format: TextureFormat,
    ) -> Option<TextureViewId> {
        if !format.is_srgb() {
            return None;
        }
        let view = self.device.create_texture_view(
            texture,
            &TextureViewDescriptor {
                format: Some(format.without_srgb()),
                ..Default::default()
            },
        );
        self.material_view = Some(view);
        Some(view)
    }
}

impl Drop for ImageResourceTransaction<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if let Some(sampler) = self.sampler.take() {
            self.device.destroy_sampler(sampler);
        }
        if let Some(view) = self.material_view.take() {
            self.device.destroy_texture_view(view);
        }
        if let Some(view) = self.view.take() {
            self.device.destroy_texture_view(view);
        }
        if let Some(texture) = self.texture.take() {
            self.device.destroy_texture(texture);
        }
    }
}

/// The usages an image texture is created with.
///
/// It is sampled by a shader and uploaded into, which is all an image needs; a
/// render target or a storage image would be a different kind of texture.
pub(crate) const IMAGE_TEXTURE_USAGES: TextureUsages =
    TextureUsages::TEXTURE_BINDING.union(TextureUsages::COPY_DST);

/// An image on the GPU.
pub struct GpuImage {
    /// The texture holding the texels.
    pub texture: TextureId,
    /// The authored view, retaining the texture format's hardware transfer.
    /// Material bindings use [`Self::material_view`] instead.
    pub view: TextureViewId,
    // Only sRGB storage needs a second view. Other formats reuse `view`, with
    // no additional texture allocation, upload, or per-frame conversion.
    material_view: Option<TextureViewId>,
    /// The sampler the image declared.
    pub sampler: SamplerId,
    /// The texture's extents.
    pub extent: Extent3d,
    /// The texture's format.
    pub format: TextureFormat,
    /// Number of uploaded mip levels.
    pub mip_level_count: u32,
    /// The sampler descriptor the current sampler was created from, so a
    /// re-prepare knows whether it can keep it.
    sampler_descriptor: SamplerDescriptor,
}

impl GpuImage {
    /// View exposing stored material texels without a hardware sRGB transfer.
    /// Color decoding is controlled by material semantics; normal/data/alpha
    /// retain their stored numeric values. The authored view is separate.
    #[must_use]
    pub const fn material_view(&self) -> TextureViewId {
        match self.material_view {
            Some(view) => view,
            None => self.view,
        }
    }

    /// Internal test/fixture helper; production registration uses the
    /// contextual render-asset stage directly.
    pub(crate) fn prepare(
        source: &Image,
        id: AssetId<Image>,
        device: &dyn RenderDevice,
        queue: &dyn RenderQueue,
        previous: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Image>> {
        let mut budget = crate::render_asset::GpuPrepareBudget::unlimited();
        let cancellation = AtomicBool::new(false);
        let mut context =
            crate::render_asset::PrepareContext::new(device, queue, &mut budget, &cancellation);
        <Self as RenderAsset>::prepare_with_context(source, id, &mut context, previous)
    }

    /// The byte length of one texel row, as uploaded and as read back.
    #[must_use]
    pub const fn bytes_per_row(&self) -> u32 {
        self.extent.width * self.format.bytes_per_texel()
    }
}

/// Creates, reuses, or releases an image's texture/view/sampler and uploads it.
///
/// The ownership rule from [`RenderAsset::prepare`] lives here: every prepare
/// that has a previous representation builds a private texture/view first, so
/// uploading new texels never mutates the last-known-good representation. The
/// old texture/view are released only after the new upload returns successfully;
/// an unchanged sampler descriptor may be shared because it is immutable.
pub fn prepare_image(
    device: &dyn RenderDevice,
    queue: &dyn RenderQueue,
    source: &Image,
    previous: Option<&GpuImage>,
) -> GpuImage {
    let extent = source.extent();
    let format = source.format();
    let mut transaction = ImageResourceTransaction::new(device);
    let usage = if format.is_srgb() {
        IMAGE_TEXTURE_USAGES | TextureUsages::RAW_SRGB_VIEW
    } else {
        IMAGE_TEXTURE_USAGES
    };
    let mut descriptor = TextureDescriptor::new_2d(extent, format, usage);
    descriptor.mip_level_count = source.mip_level_count();
    let texture = transaction.create_texture(&descriptor);
    let view = transaction.create_view(texture);
    let material_view = transaction.create_material_view(texture, format);

    let desired_sampler = source.sampler();
    let (sampler, reuses_previous_sampler) = match previous {
        Some(previous) if previous.sampler_descriptor == *desired_sampler => {
            (previous.sampler, true)
        }
        _ => {
            // Image resources are 2D/2D-array: W addressing is unobservable,
            // and an unused border color must not require an optional feature.
            let mut hardware_sampler = desired_sampler.clone();
            hardware_sampler.address_mode_w = prism_render_driver::AddressMode::ClampToEdge;
            if hardware_sampler.address_mode_u != prism_render_driver::AddressMode::ClampToBorder
                && hardware_sampler.address_mode_v
                    != prism_render_driver::AddressMode::ClampToBorder
            {
                hardware_sampler.border_color = None;
            }
            let sampler = transaction.create_sampler(&hardware_sampler);
            (sampler, false)
        }
    };

    for mip_level in 0..source.mip_level_count() {
        let mip_extent = source
            .mip_extent(mip_level)
            .expect("validated image must expose every mip extent");
        let data = source
            .mip_data(mip_level)
            .expect("validated image must expose every mip payload");
        queue.write_texture(
            TextureWrite {
                texture,
                mip_level,
                origin: [0, 0, 0],
                size: mip_extent,
            },
            data,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(mip_extent.width * format.bytes_per_texel()),
                rows_per_image: Some(mip_extent.height),
            },
        );
    }

    transaction.commit();
    if let Some(previous) = previous {
        if let Some(view) = previous.material_view {
            device.destroy_texture_view(view);
        }
        device.destroy_texture_view(previous.view);
        device.destroy_texture(previous.texture);
        if !reuses_previous_sampler {
            device.destroy_sampler(previous.sampler);
        }
    }

    GpuImage {
        texture,
        view,
        material_view,
        sampler,
        extent,
        format,
        mip_level_count: source.mip_level_count(),
        sampler_descriptor: desired_sampler.clone(),
    }
}

impl RenderAsset for GpuImage {
    type SourceAsset = Image;

    fn prepare_with_context(
        source: &Image,
        id: AssetId<Image>,
        context: &mut crate::render_asset::PrepareContext<'_>,
        previous: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Image>> {
        // Image validated the pixel layout. Sampler state and optional device
        // capabilities still require admission before any allocation.
        if source.extent().width == 0
            || source.extent().height == 0
            || crate::material::virtual_texture::sampler::capture_sampler(source.sampler()).is_err()
            || ((source.sampler().address_mode_u
                == prism_render_driver::AddressMode::ClampToBorder
                || source.sampler().address_mode_v
                    == prism_render_driver::AddressMode::ClampToBorder)
                && !context
                    .device()
                    .capabilities()
                    .features
                    .contains(prism_render_driver::Features::SAMPLER_CLAMP_TO_BORDER))
        {
            return Err(PrepareAssetError::Unpreparable { id });
        }
        let bytes = (0..source.mip_level_count())
            .filter_map(|level| source.mip_data(level))
            .map(|data| data.len() as u64)
            .sum();
        context
            .reserve(bytes)
            .map_err(|_| PrepareAssetError::RetryNextUpdate(id))?;
        Ok(prepare_image(
            context.device(),
            context.queue(),
            source,
            previous,
        ))
    }

    fn unload(prepared: &Self, device: &dyn RenderDevice) {
        device.destroy_sampler(prepared.sampler);
        if let Some(view) = prepared.material_view {
            device.destroy_texture_view(view);
        }
        device.destroy_texture_view(prepared.view);
        device.destroy_texture(prepared.texture);
    }
}

#[cfg(test)]
#[path = "../text/unit/image_material_views.rs"]
mod material_view_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use prism_render_driver::{DeviceDescriptor, Instance, RequestAdapterOptions};
    use prism_render_driver_null::NullInstance;

    #[test]
    fn an_aborted_transaction_reclaims_real_null_resources() {
        let options = RequestAdapterOptions::default();
        let instance = NullInstance::new();
        let adapter = instance
            .request_adapter(&options)
            .expect("the null backend always has an adapter");
        let (device, _) = instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .expect("the null device always comes up");

        let mut transaction = ImageResourceTransaction::new(&device);
        let texture = transaction.create_texture(&TextureDescriptor::new_2d(
            Extent3d::new_2d(4, 3),
            TextureFormat::Rgba8Unorm,
            IMAGE_TEXTURE_USAGES,
        ));
        transaction.create_view(texture);
        transaction.create_sampler(&SamplerDescriptor::default());
        assert_eq!(device.live_resource_count(), 3);

        drop(transaction);
        assert_eq!(device.live_resource_count(), 0);
    }

    #[test]
    fn invalid_color_sampler_is_unpreparable_before_gpu_allocation() {
        use crate::render_asset::{GpuPrepareBudget, PrepareContext};
        use prism_asset::Assets;
        let instance = NullInstance::new();
        let adapter = instance
            .request_adapter(&RequestAdapterOptions::default())
            .unwrap();
        let (device, queue) = instance
            .create_device(&adapter, &DeviceDescriptor::default())
            .unwrap();
        let invalid = [
            SamplerDescriptor {
                lod_min_clamp: f32::NAN,
                ..Default::default()
            },
            SamplerDescriptor {
                lod_min_clamp: 2.0,
                lod_max_clamp: 1.0,
                ..Default::default()
            },
            SamplerDescriptor {
                anisotropy_clamp: 0,
                ..Default::default()
            },
            SamplerDescriptor {
                anisotropy_clamp: 4,
                ..Default::default()
            },
            SamplerDescriptor {
                compare: Some(prism_render_driver::CompareFunction::Less),
                ..Default::default()
            },
        ];
        let mut images = Assets::new();
        for sampler in invalid {
            let source = Image::with_sampler(
                Extent3d::new_2d(1, 1),
                TextureFormat::Rgba8Unorm,
                vec![255; 4],
                sampler,
            )
            .unwrap();
            let id = images.insert(source.clone()).id();
            let mut budget = GpuPrepareBudget::new(16);
            let cancelled = AtomicBool::new(false);
            let mut context = PrepareContext::new(&device, &queue, &mut budget, &cancelled);
            assert!(
                matches!(GpuImage::prepare_with_context(&source, id, &mut context, None), Err(PrepareAssetError::Unpreparable { id: failed }) if failed == id)
            );
            drop(context);
            assert_eq!(device.live_resource_count(), 0);
            assert_eq!(budget.used(), 0);
        }
    }
}
