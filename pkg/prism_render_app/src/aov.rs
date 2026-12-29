//! Formal render channels (AOVs) and OpenEXR export.
//!
//! The native composite produces one scene-linear `Rgba16Float` HDR image, which
//! is what presentation and post-processing consume. Compositing, denoising, and
//! grading in an external tool need the *parts* of that image, so the renderer
//! also publishes a small, fixed set of arbitrary output variables (AOVs) — the
//! same decomposition the composite already computes internally, written to
//! separate planes instead of being summed into one radiance value.
//!
//! ## The channel set
//!
//! [`AovChannel`] lists the published channels. Six of them are *radiance*
//! channels: their RGB values sum to the combined HDR image (see
//! [`AovSet::combined`]), because the composite itself defines the image as the
//! sum of the same terms. [`AovChannel::ShadowVisibility`] is a *scalar* channel
//! carried in the red sample and replicated to RGB; it is not part of the sum.
//!
//! ## Storage and file formats
//!
//! On the GPU the channels live in one `Rgba16Float` texture array (one layer per
//! channel, layer index = [`AovChannel::layer_index`]); half precision is
//! sufficient for inspection and matches the format the composite target already
//! uses. Everything the CPU side owns — [`AovSet`] — is `f32`.
//!
//! Export writes a **linear, scene-referred** OpenEXR file: no sRGB encoding and
//! no tone mapping are applied, because an AOV is meant to be recombined and
//! graded downstream. Colors are stored as `FLOAT` (32-bit) by default, which
//! round-trips the `f32` in memory bit for bit; [`ExrPixelFormat::Half`] is
//! available for smaller files at the cost of half precision. The writer is
//! deliberately minimal — single-part, scanline, uncompressed — and depends on
//! nothing outside the standard library, so exporting does not pull an image
//! codec into the renderer.
//!
//! ```no_run
//! use prism_render_app::aov::{AovChannel, AovSet};
//!
//! let mut aovs = AovSet::new(2, 1);
//! let diffuse = aovs.layer_mut(AovChannel::DirectDiffuse);
//! diffuse[0] = [1.0, 0.5, 0.25, 1.0];
//! aovs.write_exr("frame.aov.exr")?;
//! # Ok::<(), prism_render_app::aov::AovError>(())
//! ```

use std::path::Path;

mod exr;

pub use exr::{AovError, ExrPixelFormat};

/// One render channel the composite publishes out of band.
///
/// The discriminants are the layer indices of the GPU AOV texture array, so a
/// channel can be turned into its layer with [`AovChannel::layer_index`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
#[repr(u32)]
pub enum AovChannel {
    /// Diffuse share of the direct lighting term.
    DirectDiffuse = 0,
    /// Specular share of the direct lighting term.
    ///
    /// The composite accumulates one direct radiance value per pixel and splits
    /// it by the surface's dielectric slab energy, so
    /// `direct_diffuse + direct_specular` is exactly the direct lane; it is an
    /// energy split, not a per-lobe BSDF evaluation.
    DirectSpecular = 1,
    /// Indirect diffuse bounced light, as delivered by the GI trace and weighted
    /// by the receiving surface's occlusion and diffuse albedo.
    Indirect = 2,
    /// Environment reflection (specular IBL).
    Reflection = 3,
    /// Light transmitted through the surface (thin-walled refraction lane).
    Transmission = 4,
    /// Emitted radiance.
    Emission = 5,
    /// Shadow visibility of the direct light, `0` fully shadowed … `1` fully lit.
    ///
    /// Scalar: the value is stored in the red sample and replicated to RGB.
    ShadowVisibility = 6,
}

impl AovChannel {
    /// Every channel, in storage (layer) order.
    pub const ALL: [Self; 7] = [
        Self::DirectDiffuse,
        Self::DirectSpecular,
        Self::Indirect,
        Self::Reflection,
        Self::Transmission,
        Self::Emission,
        Self::ShadowVisibility,
    ];

    /// The channels whose RGB values sum to the combined HDR image.
    pub const RADIANCE: [Self; 6] = [
        Self::DirectDiffuse,
        Self::DirectSpecular,
        Self::Indirect,
        Self::Reflection,
        Self::Transmission,
        Self::Emission,
    ];

    /// How many channels a full set holds.
    pub const COUNT: usize = Self::ALL.len();

    /// The stable name used as the EXR channel prefix.
    pub const fn name(self) -> &'static str {
        match self {
            Self::DirectDiffuse => "direct_diffuse",
            Self::DirectSpecular => "direct_specular",
            Self::Indirect => "indirect",
            Self::Reflection => "reflection",
            Self::Transmission => "transmission",
            Self::Emission => "emission",
            Self::ShadowVisibility => "shadow_visibility",
        }
    }

    /// `true` for channels that carry one scalar rather than a color.
    pub const fn is_scalar(self) -> bool {
        matches!(self, Self::ShadowVisibility)
    }

    /// The layer index of this channel inside the GPU AOV texture.
    pub const fn layer_index(self) -> u32 {
        self as u32
    }

    /// The channel with this name, if any.
    pub const fn from_name(name: &str) -> Option<Self> {
        match name.as_bytes() {
            b"direct_diffuse" => Some(Self::DirectDiffuse),
            b"direct_specular" => Some(Self::DirectSpecular),
            b"indirect" => Some(Self::Indirect),
            b"reflection" => Some(Self::Reflection),
            b"transmission" => Some(Self::Transmission),
            b"emission" => Some(Self::Emission),
            b"shadow_visibility" => Some(Self::ShadowVisibility),
            _ => None,
        }
    }
}

/// A full set of AOV planes for one frame.
///
/// Planes are stored channel-major: `layers[channel.layer_index() * width * height
/// + y * width + x]`. Every sample is `f32` in scene-linear units; scalar
/// channels store their value in the red sample and replicate it to green and
/// blue so a plane can be read uniformly.
#[derive(Clone, PartialEq, Debug)]
pub struct AovSet {
    width: u32,
    height: u32,
    layers: Vec<[f32; 4]>,
}

impl AovSet {
    /// Allocates a zeroed set of `width` × `height` for every channel.
    pub fn new(width: u32, height: u32) -> Self {
        let samples = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(AovChannel::COUNT);
        Self {
            width,
            height,
            layers: vec![[0.0; 4]; samples],
        }
    }

    /// The frame width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// The frame height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Samples per channel plane (`width * height`).
    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The plane of one channel, row-major from the top-left pixel.
    ///
    /// # Panics
    ///
    /// Panics when the set is not a full [`AovChannel::COUNT`]-channel set, which
    /// can only happen if it was built through [`AovSet::from_layers`] with the
    /// wrong layer count.
    pub fn layer(&self, channel: AovChannel) -> &[[f32; 4]] {
        let stride = self.pixel_count();
        let start = channel.layer_index() as usize * stride;
        &self.layers[start..start + stride]
    }

    /// The mutable plane of one channel.
    ///
    /// # Panics
    ///
    /// Same contract as [`AovSet::layer`].
    pub fn layer_mut(&mut self, channel: AovChannel) -> &mut [[f32; 4]] {
        let stride = self.pixel_count();
        let start = channel.layer_index() as usize * stride;
        &mut self.layers[start..start + stride]
    }

    /// Reads one pixel of one channel.
    pub fn sample(&self, channel: AovChannel, x: u32, y: u32) -> Option<[f32; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.layer(channel)[y as usize * self.width as usize + x as usize])
    }

    /// Writes one pixel of one channel; out-of-range coordinates are ignored.
    ///
    /// A scalar channel is replicated across all four samples, which is the
    /// invariant [`AovSet::layer`] readers may rely on.
    pub fn set_sample(&mut self, channel: AovChannel, x: u32, y: u32, value: [f32; 4]) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let value = if channel.is_scalar() {
            [value[0]; 4]
        } else {
            value
        };
        let width = self.width as usize;
        self.layer_mut(channel)[y as usize * width + x as usize] = value;
        true
    }

    /// The combined HDR image: the sum of the [`AovChannel::RADIANCE`] planes.
    ///
    /// Alpha is the sum of the radiance planes' alpha clamped to `[0, 1]`, so a
    /// covered pixel reads `1` and an uncovered one `0`. This is the same
    /// decomposition the composite sums when it writes its single HDR target, so
    /// the result matches that target up to storage precision.
    pub fn combined(&self) -> Vec<[f32; 4]> {
        let mut combined = vec![[0.0_f32; 4]; self.pixel_count()];
        for channel in AovChannel::RADIANCE {
            for (out, source) in combined.iter_mut().zip(self.layer(channel)) {
                out[0] += source[0];
                out[1] += source[1];
                out[2] += source[2];
                out[3] = (out[3] + source[3]).min(1.0);
            }
        }
        combined
    }

    /// Writes this set as a linear OpenEXR file with 32-bit float samples.
    ///
    /// See [`AovSet::write_exr_with`] for the half-float option.
    pub fn write_exr(&self, path: impl AsRef<Path>) -> Result<(), AovError> {
        self.write_exr_with(path, ExrPixelFormat::Float)
    }

    /// Writes this set as a linear OpenEXR file.
    pub fn write_exr_with(
        &self,
        path: impl AsRef<Path>,
        format: ExrPixelFormat,
    ) -> Result<(), AovError> {
        std::fs::write(path, self.encode_exr(format)?).map_err(AovError::Io)
    }

    /// Encodes this set as OpenEXR bytes without touching the filesystem.
    pub fn encode_exr(&self, format: ExrPixelFormat) -> Result<Vec<u8>, AovError> {
        exr::encode(self, format)
    }

    /// Reads a set back from an OpenEXR file written by [`AovSet::write_exr`].
    pub fn read_exr(path: impl AsRef<Path>) -> Result<Self, AovError> {
        let bytes = std::fs::read(path).map_err(AovError::Io)?;
        Self::decode_exr(&bytes)
    }

    /// Decodes an OpenEXR byte image written by [`AovSet::encode_exr`].
    pub fn decode_exr(bytes: &[u8]) -> Result<Self, AovError> {
        exr::decode(bytes)
    }
}

#[cfg(test)]
#[path = "../text/unit/aov_exr.rs"]
mod aov_exr_tests;
