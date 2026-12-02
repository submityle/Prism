//! Portable, bit-exact sampler state carried by the material texture ABI.

/// Four words shared by CPU material publication and GPU texture consumers.
/// Public fields permit lossless construction from serialized ABI words;
/// callers must validate untrusted policies before publication.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialSamplerPolicy {
    /// U address mode in bits 0..1, V in 2..3; 0 clamp, 1 repeat,
    /// 2 mirror, 3 border. Linear mag/min/mip occupy bits 4/5/6.
    /// Border color in bits 7..8 is transparent black / opaque black / opaque
    /// white (0/1/2). Encoding 3 and every higher bit are invalid.
    pub flags: u32,
    /// Finite, nonnegative minimum LOD encoded as an f32 bit pattern.
    pub lod_min_bits: u32,
    /// Finite maximum LOD, at least the minimum, encoded as an f32 bit pattern.
    pub lod_max_bits: u32,
    /// 1..=16; values above one require all three linear filter bits.
    pub anisotropy: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialSamplerPolicyError {
    ReservedFlags,
    InvalidBorderColor,
    InvalidLodRange,
    InvalidAnisotropy,
    AnisotropyRequiresLinearFiltering,
}

impl core::fmt::Display for MaterialSamplerPolicyError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "invalid material sampler policy: {self:?}")
    }
}

impl core::error::Error for MaterialSamplerPolicyError {}

impl MaterialSamplerPolicy {
    pub const ADDRESS_CLAMP_EDGE: u32 = 0;
    pub const ADDRESS_REPEAT: u32 = 1;
    pub const ADDRESS_MIRROR: u32 = 2;
    pub const ADDRESS_BORDER: u32 = 3;
    pub const ADDRESS_U_SHIFT: u32 = 0;
    pub const ADDRESS_V_SHIFT: u32 = 2;
    pub const ADDRESS_U_MASK: u32 = 0b11;
    pub const ADDRESS_V_MASK: u32 = 0b11 << Self::ADDRESS_V_SHIFT;
    pub const MAG_LINEAR: u32 = 1 << 4;
    pub const MIN_LINEAR: u32 = 1 << 5;
    pub const MIP_LINEAR: u32 = 1 << 6;
    pub const LINEAR_FILTER_MASK: u32 = Self::MAG_LINEAR | Self::MIN_LINEAR | Self::MIP_LINEAR;
    pub const BORDER_SHIFT: u32 = 7;
    pub const BORDER_MASK: u32 = 0b11 << Self::BORDER_SHIFT;
    pub const BORDER_TRANSPARENT_BLACK: u32 = 0;
    pub const BORDER_OPAQUE_BLACK: u32 = 1 << Self::BORDER_SHIFT;
    pub const BORDER_OPAQUE_WHITE: u32 = 2 << Self::BORDER_SHIFT;
    pub const VALID_FLAGS_MASK: u32 = 0x1ff;
    pub const MIN_ANISOTROPY: u32 = 1;
    pub const MAX_ANISOTROPY: u32 = 16;
    pub const DEFAULT: Self = Self::new(0, 0.0f32.to_bits(), 32.0f32.to_bits(), 1);

    /// Construct from the four ABI words without modifying their bit patterns.
    #[must_use]
    pub const fn new(flags: u32, lod_min_bits: u32, lod_max_bits: u32, anisotropy: u32) -> Self {
        Self {
            flags,
            lod_min_bits,
            lod_max_bits,
            anisotropy,
        }
    }

    pub const fn validate(self) -> Result<(), MaterialSamplerPolicyError> {
        if self.flags & !Self::VALID_FLAGS_MASK != 0 {
            return Err(MaterialSamplerPolicyError::ReservedFlags);
        }
        if self.flags & Self::BORDER_MASK == Self::BORDER_MASK {
            return Err(MaterialSamplerPolicyError::InvalidBorderColor);
        }
        let min = f32::from_bits(self.lod_min_bits);
        let max = f32::from_bits(self.lod_max_bits);
        if !min.is_finite() || !max.is_finite() || min < 0.0 || min > max {
            return Err(MaterialSamplerPolicyError::InvalidLodRange);
        }
        if self.anisotropy < Self::MIN_ANISOTROPY || self.anisotropy > Self::MAX_ANISOTROPY {
            return Err(MaterialSamplerPolicyError::InvalidAnisotropy);
        }
        if self.anisotropy > 1 && self.flags & Self::LINEAR_FILTER_MASK != Self::LINEAR_FILTER_MASK
        {
            return Err(MaterialSamplerPolicyError::AnisotropyRequiresLinearFiltering);
        }
        Ok(())
    }

    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.validate().is_ok()
    }
}

impl Default for MaterialSamplerPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}
