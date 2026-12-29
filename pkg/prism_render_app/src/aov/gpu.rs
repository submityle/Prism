//! GPU-side counterpart of [`AovSet`]: the plane stack the composite writes.
//!
//! The composite is one compute pass that already computes every term of the
//! image; with AOV enabled it stores each term into its own plane instead of only
//! summing them. This module owns the texture those planes live in and the CPU
//! reassembly of a captured frame, so the layout is stated once.
//!
//! ```no_run
//! # use prism_render_app::aov::{AovChannel, AovSet};
//! # fn body(device: &impl prism_render_driver::RenderDevice) {
//! # let width = 64;
//! # let height = 32;
//! let aov = AovSet::new(width, height);
//! // A GPU capture is `width * height * 7` texels of `Rgba16Float`.
//! let captured = vec![[0.0_f32; 4]; aov.stacked_texel_count()];
//! let set = AovSet::from_stacked_planes(width, height, &captured).unwrap();
//! set.write_exr("frame.aov.exr")?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! # }
//! ```
//!
//! # Why a row-band stack and not an array texture
//!
//! An array texture would be the natural shape, but the frame-capture path in the
//! `wgpu` backend accepts only a plain single-layer 2D texture
//! (`os-backends/prism_render_driver_wgpu/src/queue.rs`, `read_texture_texels`),
//! and every consumer of that path — golden tests, the acceptance readback, and
//! the debug capture — is written against it. Stacking the planes vertically
//! keeps capture a single `copy_texture_to_buffer` of one 2D resource, at the cost
//! of one `textureDimensions` division in the shader.

use prism_render_driver::{
    Extent3d, RenderDevice, TextureDescriptor, TextureDimension, TextureFormat, TextureId,
    TextureUsages, TextureViewDescriptor, TextureViewId,
};

use super::{AovChannel, AovSet};

/// The texel format of one AOV plane stack.
///
/// Half precision matches the combined HDR target, so a channel and the frame it
/// contributes to are quantized identically. [`AovSet`] keeps `f32`, so an export
/// never introduces a *second* rounding beyond what the GPU already applied.
pub const AOV_TARGET_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

/// A GPU texture holding every AOV plane of one frame.
///
/// The texture is `width` × (`height` × [`AovChannel::COUNT`]) texels of
/// [`AOV_TARGET_FORMAT`], with channel `layer` in rows
/// `layer * height .. layer * height + height`. It is a *storage* texture (the
/// composite writes it) and a *copy source* (capture reads it); it is not
/// sampleable, because nothing in the renderer samples its own AOVs.
///
/// The owner is responsible for destroying it: [`Self::destroy`] releases both
/// the view and the texture, and the composite's bind group must be dropped
/// first (typically by the frame graph, which holds it).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AovTarget {
    texture: TextureId,
    view: TextureViewId,
    width: u32,
    height: u32,
}

impl AovTarget {
    /// Allocates the plane stack for one `width` × `height` frame.
    ///
    /// Returns `None` when either extent is zero or the stacked height overflows
    /// a `u32`, because neither describes a frame the composite can write.
    #[must_use]
    pub fn new<D: RenderDevice>(device: &D, width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let stacked_height = height.checked_mul(AovChannel::COUNT as u32)?;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("aov-plane-stack".into()),
            size: Extent3d::new_2d(width, stacked_height),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: AOV_TARGET_FORMAT,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        });
        let view = device.create_texture_view(texture, &TextureViewDescriptor::default());
        Some(Self {
            texture,
            view,
            width,
            height,
        })
    }

    /// The underlying texture, for capture and for graph resource declarations.
    #[must_use]
    pub fn texture(&self) -> TextureId {
        self.texture
    }

    /// The whole-stack view the composite binds at group 1 binding 8.
    #[must_use]
    pub fn view(&self) -> TextureViewId {
        self.view
    }

    /// Frame width in texels (one plane's width).
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Frame height in texels (one plane's height, not the stack's).
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Total texels of the stack, i.e. the length a capture must have.
    #[must_use]
    pub fn stacked_texel_count(&self) -> usize {
        self.width as usize * self.height as usize * AovChannel::COUNT
    }

    /// Rebuilds the CPU channel set from a captured stack.
    ///
    /// Returns `None` when the capture length does not match this target, which
    /// catches a readback of the wrong frame or a capture trimmed to one plane
    /// before the values are interpreted as channels.
    #[must_use]
    pub fn to_aov_set(&self, stacked: &[[f32; 4]]) -> Option<AovSet> {
        AovSet::from_stacked_planes(self.width, self.height, stacked)
    }

    /// Releases the view and the texture.
    ///
    /// Must not be called while a bind group, command encoder, or in-flight
    /// submission still references them.
    pub fn destroy<D: RenderDevice>(self, device: &D) {
        device.destroy_texture_view(self.view);
        device.destroy_texture(self.texture);
    }
}

#[cfg(test)]
#[path = "../../text/unit/aov_gpu.rs"]
pub(crate) mod aov_gpu_tests;
