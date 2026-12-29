//! Upload of caller-owned weather content into the actual cloud texture ABI.
//!
//! This is not the architecture scheduler's packed RGBA8 buffer mirror. The
//! cloud shader samples RGBA16F: coverage, type, precipitation, wind disturbance.
//! No field is invented when the content owner has not supplied one.

use std::sync::Arc;

use bevy_asset::RenderAssetUsages;
use bevy_color::Color;
use bevy_image::Image;
use bevy_math::UVec2;
use bevy_render::{
    render_resource::{
        Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, Texture, TextureAspect,
        TextureDescriptor, TextureDimension, TextureUsages, TextureView, TextureViewDescriptor,
    },
    renderer::{RenderDevice, RenderQueue},
};
use prism_render_architecture::volumetric::weather::WeatherField;

use super::pipeline::VC_STORAGE_FORMAT;

const WEATHER_BYTES_PER_TEXEL: u32 = 8;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum WeatherUploadError {
    InvalidDimensions,
    InvalidChannels,
}

/// Tightly packed upload rows. Queue::write_texture requires texel/block
/// alignment (8 bytes here), NOT copy_buffer_to_texture's 256-byte alignment.
pub(super) struct WeatherUpload {
    bytes: Vec<u8>,
    bytes_per_row: u32,
    extent: Extent3d,
}

impl WeatherUpload {
    pub(super) fn new(
        field: &WeatherField,
        expected: UVec2,
        max_dimension: u32,
    ) -> Result<Self, WeatherUploadError> {
        let width = field.width();
        let height = field.height();
        if width == 0
            || height == 0
            || UVec2::new(width, height) != expected
            || width > max_dimension
            || height > max_dimension
        {
            return Err(WeatherUploadError::InvalidDimensions);
        }
        let bytes_per_row = width
            .checked_mul(WEATHER_BYTES_PER_TEXEL)
            .ok_or(WeatherUploadError::InvalidDimensions)?;
        let byte_len = usize::try_from(bytes_per_row)
            .ok()
            .and_then(|row| row.checked_mul(height as usize))
            .ok_or(WeatherUploadError::InvalidDimensions)?;
        let extent = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        // Reuse Image's IEEE binary16 round-to-nearest conversion rather than
        // introducing a second half-float implementation or a dependency.
        // Linear color preserves all four independent numeric channels: there
        // is no sRGB transfer or alpha premultiplication.
        let mut image = Image::new(
            extent,
            TextureDimension::D2,
            vec![0; byte_len],
            VC_STORAGE_FORMAT,
            RenderAssetUsages::default(),
        );
        for (index, cell) in field.cells().iter().enumerate() {
            let channels = [
                cell.coverage,
                cell.cloud_type,
                cell.precipitation,
                cell.wind_disturbance,
            ];
            if channels
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
            {
                return Err(WeatherUploadError::InvalidChannels);
            }
            image
                .set_color_at(
                    (index % width as usize) as u32,
                    (index / width as usize) as u32,
                    Color::linear_rgba(channels[0], channels[1], channels[2], channels[3]),
                )
                .expect("validated row-major weather cell in an RGBA16F image");
        }
        Ok(Self {
            bytes: image.data.expect("Image::new retains its supplied bytes"),
            bytes_per_row,
            extent,
        })
    }

    fn write(&self, queue: &RenderQueue, texture: &Texture) {
        queue.write_texture(
            TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: TextureAspect::All,
            },
            &self.bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.bytes_per_row),
                rows_per_image: Some(self.extent.height),
            },
            self.extent,
        );
    }
}

/// Exact CPU snapshot, independent of GPU advection. Pointer equality is the
/// steady-state fast path; equal republished content must not rewind advection
/// either. No hash collision or caller-supplied revision can hide an edit.
#[derive(Default)]
struct WeatherUploadState {
    uploaded: Option<Arc<WeatherField>>,
}

impl WeatherUploadState {
    fn needs_upload(&self, field: &Arc<WeatherField>) -> bool {
        self.uploaded
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, field) && old.as_ref() != field.as_ref())
    }

    fn uploaded(&mut self, field: &Arc<WeatherField>) {
        self.uploaded = Some(Arc::clone(field));
    }
}

fn weather_descriptor(size: UVec2, label: &'static str) -> TextureDescriptor<'static> {
    TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: VC_STORAGE_FORMAT,
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST,
        view_formats: &[],
    }
}

/// Retains the real allocations as well as their sampled/storage views.
pub(super) struct WeatherTextures {
    textures: [Texture; 2],
    views: [TextureView; 2],
    state: WeatherUploadState,
}

impl WeatherTextures {
    pub(super) fn new(
        device: &RenderDevice,
        queue: &RenderQueue,
        field: &Arc<WeatherField>,
        size: UVec2,
    ) -> Result<Self, WeatherUploadError> {
        let upload = WeatherUpload::new(field, size, device.limits().max_texture_dimension_2d)?;
        let textures = [
            device.create_texture(&weather_descriptor(size, "prism vc weather a")),
            device.create_texture(&weather_descriptor(size, "prism vc weather b")),
        ];
        let views = textures
            .each_ref()
            .map(|texture| texture.create_view(&TextureViewDescriptor::default()));
        let mut state = WeatherUploadState::default();
        // Seed both parities before any bind group/dispatch can see them. This
        // also covers re-enable, resize and any other domain reconstruction.
        for texture in &textures {
            upload.write(queue, texture);
        }
        state.uploaded(field);
        Ok(Self {
            textures,
            views,
            state,
        })
    }

    pub(super) fn sync(
        &mut self,
        device: &RenderDevice,
        queue: &RenderQueue,
        field: &Arc<WeatherField>,
        size: UVec2,
    ) -> Result<bool, WeatherUploadError> {
        let changed = self.state.needs_upload(field);
        if changed {
            let upload = WeatherUpload::new(field, size, device.limits().max_texture_dimension_2d)?;
            for texture in &self.textures {
                upload.write(queue, texture);
            }
        }
        // Remember an equal republished Arc too, so the next frame is O(1).
        self.state.uploaded(field);
        Ok(changed)
    }

    pub(super) fn view(&self, parity: usize) -> &TextureView {
        &self.views[parity]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_render::render_resource::TextureFormat;
    use prism_render_architecture::volumetric::{WeatherMapHandle, WeatherSample};

    fn field(width: u32, height: u32) -> Arc<WeatherField> {
        Arc::new(WeatherField::filled(
            WeatherMapHandle(17),
            width,
            height,
            WeatherSample::from_rgba(0.25, 0.5, 0.75, 1.0),
        ))
    }

    #[test]
    fn weather_texture_is_uploadable_sampled_storage_rgba16f_d2() {
        let desc = weather_descriptor(UVec2::new(3, 2), "test weather");
        assert_eq!(desc.format, TextureFormat::Rgba16Float);
        assert_eq!(desc.dimension, TextureDimension::D2);
        assert_eq!(
            desc.size,
            Extent3d {
                width: 3,
                height: 2,
                depth_or_array_layers: 1
            }
        );
        assert_eq!(desc.mip_level_count, 1);
        assert_eq!(desc.sample_count, 1);
        assert!(desc.usage.contains(
            TextureUsages::COPY_DST
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::STORAGE_BINDING
        ));
    }

    #[test]
    fn weather_upload_preserves_rgba_components_and_row_major_cells() {
        let mut source = field(3, 2);
        Arc::make_mut(&mut source).set(0, 1, WeatherSample::from_rgba(1.0, 0.75, 0.5, 0.25));
        let upload = WeatherUpload::new(&source, UVec2::new(3, 2), 4096).unwrap();
        // Four little-endian binary16 lanes, not the old RGBA8 buffer mirror.
        let first = [0x00, 0x34, 0x00, 0x38, 0x00, 0x3a, 0x00, 0x3c];
        let second_row = [0x00, 0x3c, 0x00, 0x3a, 0x00, 0x38, 0x00, 0x34];
        assert_eq!(&upload.bytes[..8], &first);
        assert_eq!(&upload.bytes[24..32], &second_row);
        assert_eq!(upload.bytes.len(), 48);
        assert_eq!(upload.bytes_per_row, 24);
        assert_eq!(upload.extent.height, 2);
    }

    #[test]
    fn weather_upload_layout_uses_dense_block_aligned_rows_at_256_byte_boundary() {
        for width in [1, 3, 31, 32, 33] {
            let upload = WeatherUpload::new(&field(width, 3), UVec2::new(width, 3), 4096).unwrap();
            assert_eq!(upload.bytes_per_row, width * 8);
            assert_eq!(upload.bytes_per_row % 8, 0);
            assert_eq!(upload.bytes.len(), width as usize * 3 * 8);
        }
    }

    #[test]
    fn weather_upload_rejects_empty_mismatched_and_over_limit_extents() {
        for (source, expected, max_dimension) in [
            (field(0, 2), UVec2::new(0, 2), 4096),
            (field(2, 0), UVec2::new(2, 0), 4096),
            (field(2, 3), UVec2::new(3, 2), 4096),
            (field(3, 2), UVec2::new(3, 2), 2),
        ] {
            assert!(matches!(
                WeatherUpload::new(&source, expected, max_dimension),
                Err(WeatherUploadError::InvalidDimensions)
            ));
        }
    }

    #[test]
    fn weather_upload_rejects_invalid_channels_without_substituting_content() {
        for lane in 0..4 {
            for invalid in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
                let mut source = field(1, 1);
                let mut sample = source.get(0, 0);
                match lane {
                    0 => sample.coverage = invalid,
                    1 => sample.cloud_type = invalid,
                    2 => sample.precipitation = invalid,
                    _ => sample.wind_disturbance = invalid,
                }
                Arc::make_mut(&mut source).set(0, 0, sample);
                assert!(matches!(
                    WeatherUpload::new(&source, UVec2::ONE, 4096),
                    Err(WeatherUploadError::InvalidChannels)
                ));
            }
        }
    }

    #[test]
    fn weather_each_component_edit_updates_only_its_packed_lane_and_then_is_fresh() {
        let source = field(1, 1);
        let initial = WeatherUpload::new(&source, UVec2::ONE, 4096).unwrap();
        for lane in 0..4 {
            let mut state = WeatherUploadState::default();
            state.uploaded(&source);
            let mut edited = Arc::clone(&source);
            let mut sample = edited.get(0, 0);
            match lane {
                0 => sample.coverage = 0.0,
                1 => sample.cloud_type = 0.0,
                2 => sample.precipitation = 0.0,
                _ => sample.wind_disturbance = 0.0,
            }
            Arc::make_mut(&mut edited).set(0, 0, sample);
            assert!(state.needs_upload(&edited));
            let upload = WeatherUpload::new(&edited, UVec2::ONE, 4096).unwrap();
            let mut expected = initial.bytes.clone();
            expected[lane * 2..lane * 2 + 2].fill(0);
            assert_eq!(upload.bytes, expected);
            state.uploaded(&edited);
            assert!(!state.needs_upload(&edited));
        }
    }

    #[test]
    fn weather_first_upload_and_reconstruction_require_initialization() {
        let source = field(2, 2);
        let mut state = WeatherUploadState::default();
        assert!(state.needs_upload(&source));
        state.uploaded(&source);
        assert!(!state.needs_upload(&source));
        // A new allocation must not inherit the previous allocation's receipt.
        assert!(WeatherUploadState::default().needs_upload(&source));
    }

    #[test]
    fn weather_unchanged_and_equal_republished_content_do_not_rewind_advection() {
        let source = field(2, 2);
        let mut state = WeatherUploadState::default();
        state.uploaded(&source);
        let equal = Arc::new(source.as_ref().clone());
        assert!(!Arc::ptr_eq(&source, &equal));
        assert!(!state.needs_upload(&equal));
        state.uploaded(&equal);
        assert!(Arc::ptr_eq(state.uploaded.as_ref().unwrap(), &equal));
    }

    #[test]
    fn weather_content_identity_and_dimensions_trigger_updates() {
        let mut source = field(2, 2);
        let mut state = WeatherUploadState::default();
        state.uploaded(&source);
        // The retained snapshot forces copy-on-write for owner edits.
        Arc::make_mut(&mut source).set(1, 1, WeatherSample::from_rgba(0.75, 0.5, 0.25, 0.0));
        assert!(state.needs_upload(&source));
        assert_eq!(state.uploaded.as_ref().unwrap().get(1, 1).coverage, 0.25);
        state.uploaded(&source);
        assert!(!state.needs_upload(&source));
        let other_map = Arc::new(
            WeatherField::from_cells(WeatherMapHandle(18), 2, 2, source.cells().to_vec()).unwrap(),
        );
        assert!(state.needs_upload(&other_map));
        assert!(state.needs_upload(&field(1, 4)));
    }
}
