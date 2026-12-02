//! Deterministic semantic texture mip generation.

use alloc::vec;
use alloc::vec::Vec;

use crate::{Image, ImageError};
use prism_render_driver::{SamplerDescriptor, TextureFormat};

/// The interpretation used while reducing texels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TextureSemantic {
    /// RGB is encoded sRGB and is filtered in linear light.
    ColorSrgb,
    /// RGB is already linear and is filtered directly.
    ColorLinear,
    /// RGB is a tangent-space normal and is renormalized after filtering.
    NormalMap,
    /// RGB is filtered linearly; alpha is treated as a binary mask.
    Mask,
}

/// The alpha rule applied at every generated level.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AlphaCoveragePolicy {
    /// Average alpha as a regular scalar channel.
    Preserve,
    /// Preserve the parent level's covered-pixel fraction at this level.
    Coverage { threshold: u8 },
    /// Keep alpha as a deterministic binary mask at the supplied threshold.
    Mask { threshold: u8 },
}

/// Bounded, explicit inputs to mip generation and artifact decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MipGenerationSettings {
    /// How RGB channels are interpreted.
    pub semantic: TextureSemantic,
    /// How alpha is reduced.
    pub alpha: AlphaCoveragePolicy,
    /// Maximum number of levels, including level zero.
    pub max_levels: u32,
    /// Maximum bytes in all generated RGBA8 levels.
    pub max_total_bytes: usize,
}

impl Default for MipGenerationSettings {
    fn default() -> Self {
        Self {
            semantic: TextureSemantic::ColorSrgb,
            alpha: AlphaCoveragePolicy::Preserve,
            max_levels: 32,
            max_total_bytes: 256 * 1024 * 1024,
        }
    }
}

/// Why a semantic mip chain could not be built or validated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MipChainError {
    /// Width or height is zero.
    InvalidDimensions,
    /// The source byte length does not match width and height.
    InvalidSourceLength,
    /// The requested level budget is zero or too small.
    LevelBudgetExceeded,
    /// The aggregate byte budget was exceeded.
    ByteBudgetExceeded,
    /// A chain has a missing, oversized, or inconsistent level.
    InvalidChain,
}

impl core::fmt::Display for MipChainError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::InvalidDimensions => "mip chain dimensions are invalid",
            Self::InvalidSourceLength => "mip chain source length is invalid",
            Self::LevelBudgetExceeded => "mip chain level budget was exceeded",
            Self::ByteBudgetExceeded => "mip chain byte budget was exceeded",
            Self::InvalidChain => "mip chain levels are inconsistent",
        })
    }
}

impl std::error::Error for MipChainError {}

/// One tightly packed RGBA8 mip level.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageMipLevel {
    width: u32,
    height: u32,
    rgba8: Vec<u8>,
}

impl ImageMipLevel {
    /// Creates a validated mip level.
    pub fn new(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, MipChainError> {
        if width == 0 || height == 0 {
            return Err(MipChainError::InvalidDimensions);
        }
        let expected = pixel_bytes(width, height).ok_or(MipChainError::InvalidDimensions)?;
        if rgba8.len() != expected {
            return Err(MipChainError::InvalidSourceLength);
        }
        Ok(Self {
            width,
            height,
            rgba8,
        })
    }

    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }
    #[must_use]
    pub fn rgba8(&self) -> &[u8] {
        &self.rgba8
    }
}

/// A complete, strictly ordered level-zero-to-one-texel mip chain.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageMipChain {
    levels: Vec<ImageMipLevel>,
    semantic: TextureSemantic,
    alpha: AlphaCoveragePolicy,
}

impl ImageMipChain {
    /// Generates the complete GPU mip chain, floor-halving each axis down to one.
    /// Odd dimensions use area-weighted filtering so every source texel contributes.
    pub fn generate(
        width: u32,
        height: u32,
        rgba8: &[u8],
        settings: MipGenerationSettings,
    ) -> Result<Self, MipChainError> {
        if width == 0 || height == 0 {
            return Err(MipChainError::InvalidDimensions);
        }
        if settings.max_levels == 0 {
            return Err(MipChainError::LevelBudgetExceeded);
        }
        let expected = pixel_bytes(width, height).ok_or(MipChainError::InvalidDimensions)?;
        if rgba8.len() != expected {
            return Err(MipChainError::InvalidSourceLength);
        }
        let level_count = u32::BITS - width.max(height).leading_zeros();
        if level_count > settings.max_levels {
            return Err(MipChainError::LevelBudgetExceeded);
        }
        // Check the entire chain before copying the source or allocating any output.
        let mut total = expected;
        let (mut mip_width, mut mip_height) = (width, height);
        for _ in 1..level_count {
            mip_width = (mip_width / 2).max(1);
            mip_height = (mip_height / 2).max(1);
            total = total
                .checked_add(
                    pixel_bytes(mip_width, mip_height).ok_or(MipChainError::ByteBudgetExceeded)?,
                )
                .ok_or(MipChainError::ByteBudgetExceeded)?;
        }
        if total > settings.max_total_bytes {
            return Err(MipChainError::ByteBudgetExceeded);
        }
        let mut levels = Vec::with_capacity(level_count as usize);
        levels.push(ImageMipLevel::new(width, height, rgba8.to_vec())?);
        for _ in 1..level_count {
            let current = levels.last().unwrap();
            let next_width = (current.width / 2).max(1);
            let next_height = (current.height / 2).max(1);
            let next = reduce_level(current, next_width, next_height, settings)?;
            levels.push(next);
        }
        Ok(Self {
            levels,
            semantic: settings.semantic,
            alpha: settings.alpha,
        })
    }

    /// Validates an already encoded chain without generating new data.
    pub fn from_levels(
        levels: Vec<ImageMipLevel>,
        semantic: TextureSemantic,
        alpha: AlphaCoveragePolicy,
        settings: MipGenerationSettings,
    ) -> Result<Self, MipChainError> {
        if levels.is_empty()
            || u32::try_from(levels.len()).map_err(|_| MipChainError::LevelBudgetExceeded)?
                > settings.max_levels
        {
            return Err(MipChainError::LevelBudgetExceeded);
        }
        let level_count = u32::BITS - levels[0].width.max(levels[0].height).leading_zeros();
        if levels.len() != level_count as usize {
            return Err(MipChainError::InvalidChain);
        }
        let mut total = 0usize;
        for (index, level) in levels.iter().enumerate() {
            // The exact level count above bounds index to 0..32.
            let expected_width = (levels[0].width >> index).max(1);
            let expected_height = (levels[0].height >> index).max(1);
            if level.width != expected_width || level.height != expected_height {
                return Err(MipChainError::InvalidChain);
            }
            total = total
                .checked_add(level.rgba8.len())
                .ok_or(MipChainError::ByteBudgetExceeded)?;
        }
        if total > settings.max_total_bytes {
            return Err(MipChainError::ByteBudgetExceeded);
        }
        Ok(Self {
            levels,
            semantic,
            alpha,
        })
    }

    #[must_use]
    pub fn levels(&self) -> &[ImageMipLevel] {
        &self.levels
    }
    #[must_use]
    pub fn level(&self, index: usize) -> Option<&ImageMipLevel> {
        self.levels.get(index)
    }
    #[must_use]
    pub const fn semantic(&self) -> TextureSemantic {
        self.semantic
    }
    #[must_use]
    pub const fn alpha_policy(&self) -> AlphaCoveragePolicy {
        self.alpha
    }
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.levels.iter().map(|level| level.rgba8.len()).sum()
    }

    /// Converts the chain into an image retaining all levels.
    pub fn to_image(&self) -> Result<Image, ImageError> {
        Image::from_mip_chain(
            self,
            TextureFormat::Rgba8Unorm,
            SamplerDescriptor::default(),
        )
    }
}

fn reduce_level(
    source: &ImageMipLevel,
    width: u32,
    height: u32,
    settings: MipGenerationSettings,
) -> Result<ImageMipLevel, MipChainError> {
    let output_bytes = pixel_bytes(width, height).ok_or(MipChainError::ByteBudgetExceeded)?;
    let mut output = vec![0u8; output_bytes];
    let even = (source.width == 1 || source.width % 2 == 0)
        && (source.height == 1 || source.height % 2 == 0);
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0.0f64; 4];
            let weight_sum = if even {
                // The common 2x2 (or 1x2 / 2x1) case needs no footprint divisions.
                let x0 = x * 2;
                let y0 = y * 2;
                let x1 = (x0 + 2).min(source.width);
                let y1 = (y0 + 2).min(source.height);
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        accumulate_texel(&mut sum, source, sx, sy, 1, settings.semantic);
                    }
                }
                u64::from(x1 - x0) * u64::from(y1 - y0)
            } else {
                // Represent destination footprints in integer units of 1/width
                // and 1/height source texels. This exactly splits boundary texels
                // without floating-point coordinate rounding or dropping edges.
                let dw = u64::from(width);
                let dh = u64::from(height);
                let left = u64::from(x) * u64::from(source.width);
                let right = (u64::from(x) + 1) * u64::from(source.width);
                let top = u64::from(y) * u64::from(source.height);
                let bottom = (u64::from(y) + 1) * u64::from(source.height);
                // A floor-halved footprint intersects at most 3x3 actual texels.
                for sy in top / dh..bottom.div_ceil(dh) {
                    let wy = bottom.min((sy + 1) * dh) - top.max(sy * dh);
                    for sx in left / dw..right.div_ceil(dw) {
                        let wx = right.min((sx + 1) * dw) - left.max(sx * dw);
                        accumulate_texel(
                            &mut sum,
                            source,
                            sx as u32,
                            sy as u32,
                            wx * wy,
                            settings.semantic,
                        );
                    }
                }
                u64::from(source.width) * u64::from(source.height)
            };
            let out = (y as usize * width as usize + x as usize) * 4;
            let mut rgb: [f32; 3] =
                core::array::from_fn(|channel| (sum[channel] / weight_sum as f64) as f32);
            let alpha = (sum[3] / weight_sum as f64) as f32;
            if settings.semantic == TextureSemantic::NormalMap {
                let length = (rgb[0] * rgb[0] + rgb[1] * rgb[1] + rgb[2] * rgb[2]).sqrt();
                if length > f32::EPSILON {
                    rgb[0] /= length;
                    rgb[1] /= length;
                    rgb[2] /= length;
                }
                rgb = rgb.map(|value| value * 0.5 + 0.5);
            } else if settings.semantic == TextureSemantic::ColorSrgb {
                rgb = rgb.map(linear_to_srgb);
            }
            output[out] = to_byte(rgb[0]);
            output[out + 1] = to_byte(rgb[1]);
            output[out + 2] = to_byte(rgb[2]);
            output[out + 3] = to_byte(alpha);
        }
    }
    let mut level = ImageMipLevel {
        width,
        height,
        rgba8: output,
    };
    apply_alpha_policy(&mut level, source, settings.alpha);
    Ok(level)
}

fn accumulate_texel(
    sum: &mut [f64; 4],
    source: &ImageMipLevel,
    x: u32,
    y: u32,
    weight: u64,
    semantic: TextureSemantic,
) {
    // Source and destination byte sizes were checked before allocation. Widen
    // before indexing so large, valid images cannot overflow a u32 row offset.
    let offset = (y as usize * source.width as usize + x as usize) * 4;
    let pixel = &source.rgba8[offset..offset + 4];
    let values = [
        pixel[0] as f32 / 255.0,
        pixel[1] as f32 / 255.0,
        pixel[2] as f32 / 255.0,
    ];
    let values = match semantic {
        TextureSemantic::ColorSrgb => values.map(srgb_to_linear),
        TextureSemantic::NormalMap => values.map(|value| value * 2.0 - 1.0),
        _ => values,
    };
    for channel in 0..3 {
        sum[channel] += f64::from(values[channel]) * weight as f64;
    }
    sum[3] += f64::from(pixel[3]) / 255.0 * weight as f64;
}

fn apply_alpha_policy(
    level: &mut ImageMipLevel,
    parent: &ImageMipLevel,
    policy: AlphaCoveragePolicy,
) {
    match policy {
        AlphaCoveragePolicy::Preserve => {}
        AlphaCoveragePolicy::Mask { threshold } => {
            for pixel in level.rgba8.chunks_exact_mut(4) {
                pixel[3] = if pixel[3] >= threshold { 255 } else { 0 };
            }
        }
        AlphaCoveragePolicy::Coverage { threshold } => {
            let parent_count = parent
                .rgba8
                .chunks_exact(4)
                .filter(|p| p[3] >= threshold)
                .count();
            let target = parent_count as f32 / (parent.rgba8.len() / 4) as f32;
            let mut values: Vec<u8> = level.rgba8.chunks_exact(4).map(|p| p[3]).collect();
            values.sort_unstable_by(|a, b| b.cmp(a));
            let keep = (target * values.len() as f32).round() as usize;
            let cutoff = keep
                .checked_sub(1)
                .and_then(|index| values.get(index))
                .copied()
                .unwrap_or(255);
            for pixel in level.rgba8.chunks_exact_mut(4) {
                pixel[3] = if pixel[3] >= cutoff {
                    pixel[3].max(threshold)
                } else {
                    0
                };
            }
        }
    }
}

fn pixel_bytes(width: u32, height: u32) -> Option<usize> {
    usize::try_from(
        u64::from(width)
            .checked_mul(u64::from(height))?
            .checked_mul(4)?,
    )
    .ok()
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}
fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}
fn to_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}
