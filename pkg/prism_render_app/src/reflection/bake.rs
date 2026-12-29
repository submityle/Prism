//! `CPU` bake of the three resources the reflection provider uploads.
//!
//! [`super::composite`] evaluates the split-sum reflection term from three
//! immutable inputs: the prefiltered radiance cube (`textureSampleLevel`, mip one
//! per halving), the cosine-convolved irradiance cube (`E(N)/π` for the
//! multiple-scatter restore) and the `DFG` lattice (`scale, bias` per
//! `(NoV, roughness)`). This module builds all three on the `CPU` so the `D1`
//! gate can feed the oracle the *same* texels the shader reads, and so an
//! environment revision costs one bake instead of a per-frame prefilter pass.
//!
//! # Energy contract of the `DFG` bake
//!
//! The fitted `env_brdf_approx` returns `(scale, bias)` whose furnace sum
//! (`F0 = 1`) is `1 - 0.55·roughness`, which is *not* the project's
//! `single_scatter_directional_albedo` (`1 - α·(0.35 + 0.25·(1 - μ)²)`).
//! Uploading the raw fit would make the two estimators disagree about the
//! single-scatter energy, so the furnace would read `0.8125` at
//! `roughness = 0.5` instead of `1`.
//!
//! [`DfgTable::bake`] therefore keeps the fit's *split* (how much of the
//! response is the `F0`-scaled lobe versus the constant term) but pins the sum
//! to the oracle:
//!
//! ```text
//! e    = single_scatter_directional_albedo(μ, r)
//! bias = min(env_brdf_approx(μ, r).bias, e)      // never above the albedo
//! scale = e - bias                               // scale + bias == e exactly
//! ```
//!
//! then [`super::composite`]'s multiple-scatter restore adds `1 - e`, so a white
//! furnace (`F0 = 1`, constant radiance `1`) integrates to exactly `1` per
//! texel up to the `f16` upload quantization. The fit is not modified: its value
//! keeps steering the dielectric split, only the total is re-anchored.

use prism_render_architecture::particle::env_brdf_split_sum::env_brdf_approx;
use prism_render_architecture::particle::ggx_energy_compensation::single_scatter_directional_albedo;
use prism_render_architecture::particle::half_float_f16::f32_to_f16_bits;

use super::env::{EnvironmentUploadError, IrradianceCube};
use super::{
    REFLECTION_DFG_SIZE, REFLECTION_ENV_CUBE_EDGE, REFLECTION_ENV_MIP_COUNT,
    REFLECTION_IRRADIANCE_EDGE,
};

/// Why a [`BakedEnvironment`] was rejected.
///
/// The provider fails closed: a rejected environment keeps
/// `REFLECTION_FLAG_ENVIRONMENT` clear, so the reflection lane reads exactly
/// `0` rather than a partially written cube.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvironmentBakeError {
    /// A cube level failed radiance or face-length validation.
    Upload(EnvironmentUploadError),
    /// The bake was asked for zero mip levels.
    NoLevels,
    /// Level `level` does not halve its predecessor: expected `expected_edge`
    /// texels, found `actual_edge`.
    MipChain {
        /// Level index in the uploaded chain.
        level: u32,
        /// Edge the chain requires at this level.
        expected_edge: u32,
        /// Edge the level actually supplies.
        actual_edge: u32,
    },
    /// The `DFG` lattice needs at least two texels per axis to interpolate.
    DfgSize {
        /// The rejected lattice edge.
        size: u32,
    },
    /// The `DFG` lattice texel count does not match its declared edge.
    DfgLength {
        /// Texels `size²` requires.
        expected: usize,
        /// Texels supplied.
        actual: usize,
    },
}

impl core::fmt::Display for EnvironmentBakeError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Upload(error) => write!(formatter, "{error}"),
            Self::NoLevels => write!(formatter, "a baked environment needs at least one mip"),
            Self::MipChain {
                level,
                expected_edge,
                actual_edge,
            } => write!(
                formatter,
                "environment mip {level} has edge {actual_edge}, expected {expected_edge}"
            ),
            Self::DfgSize { size } => {
                write!(formatter, "DFG lattice edge {size} needs at least 2")
            }
            Self::DfgLength { expected, actual } => write!(
                formatter,
                "DFG lattice holds {actual} texels, expected {expected}"
            ),
        }
    }
}

impl From<EnvironmentUploadError> for EnvironmentBakeError {
    fn from(error: EnvironmentUploadError) -> Self {
        Self::Upload(error)
    }
}

/// One level of the prefiltered radiance chain.
///
/// Faces are row-major `edge * edge` RGB radiance values in the hardware cube
/// order `+X, -X, +Y, -Y, +Z, -Z` used by [`super::env::IrradianceCube`].
#[derive(Clone, Debug, PartialEq)]
pub struct PrefilteredLevel {
    edge: u32,
    faces: [Vec<[f32; 3]>; 6],
}

impl PrefilteredLevel {
    /// Creates a level from six row-major faces.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentBakeError::Upload`] when `edge` is zero or
    /// overflows, a face holds the wrong texel count, or a texel is not a
    /// finite non-negative radiance.
    pub fn new(edge: u32, faces: [Vec<[f32; 3]>; 6]) -> Result<Self, EnvironmentBakeError> {
        match edge.checked_mul(edge) {
            Some(_) if edge > 0 => {}
            _ => {
                return Err(EnvironmentBakeError::Upload(
                    EnvironmentUploadError::InvalidEdge { edge },
                ));
            }
        }
        let expected = edge as usize * edge as usize;
        for (face, texels) in faces.iter().enumerate() {
            if texels.len() != expected {
                return Err(EnvironmentBakeError::Upload(
                    EnvironmentUploadError::FaceLength {
                        face,
                        expected,
                        actual: texels.len(),
                    },
                ));
            }
            for (index, texel) in texels.iter().enumerate() {
                if texel.iter().any(|value| !value.is_finite()) {
                    return Err(EnvironmentBakeError::Upload(
                        EnvironmentUploadError::NonFiniteRadiance { face, index },
                    ));
                }
                if texel.iter().any(|value| *value < 0.0) {
                    return Err(EnvironmentBakeError::Upload(
                        EnvironmentUploadError::NegativeRadiance { face, index },
                    ));
                }
            }
        }
        Ok(Self { edge, faces })
    }

    /// Face edge in texels.
    #[must_use]
    pub const fn edge(&self) -> u32 {
        self.edge
    }

    /// The six row-major faces in `+X, -X, +Y, -Y, +Z, -Z` order.
    #[must_use]
    pub fn faces(&self) -> &[Vec<[f32; 3]>; 6] {
        &self.faces
    }

    /// Fetches one texel, clamping out-of-range coordinates to the face edge.
    #[must_use]
    pub fn texel(&self, face: usize, x: u32, y: u32) -> [f32; 3] {
        let edge = self.edge.max(1);
        let cx = x.min(edge - 1) as usize;
        let cy = y.min(edge - 1) as usize;
        self.faces[face.min(5)][cy * edge as usize + cx]
    }

    /// Downsamples this level to `edge / 2` with a box filter.
    ///
    /// A box filter is the correct prefilter for a roughness ladder that only
    /// needs to *blur*: it is energy preserving (a constant radiance stays
    /// constant, so the white-furnace gate is exact), and it is what
    /// `PrefilteredEnvironmentCube`'s `previous/2` chain encodes. We box-filter
    /// the radiance faces rather than convolving a `GGX` lobe so the bake stays
    /// `O(Σ edge²)` and independent of the material being shaded.
    fn downsample(&self) -> Self {
        let edge = (self.edge / 2).max(1);
        let mut faces: [Vec<[f32; 3]>; 6] =
            core::array::from_fn(|_| vec![[0.0; 3]; edge as usize * edge as usize]);
        for (face, output) in faces.iter_mut().enumerate() {
            let source = &self.faces[face];
            let source_edge = self.edge as usize;
            for y in 0..edge as usize {
                for x in 0..edge as usize {
                    let mut sum = [0.0_f64; 3];
                    let mut taps = 0.0_f64;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sx = (x * 2 + dx).min(source_edge - 1);
                            let sy = (y * 2 + dy).min(source_edge - 1);
                            let texel = source[sy * source_edge + sx];
                            for channel in 0..3 {
                                sum[channel] += f64::from(texel[channel]);
                            }
                            taps += 1.0;
                        }
                    }
                    output[y * edge as usize + x] = [
                        (sum[0] / taps) as f32,
                        (sum[1] / taps) as f32,
                        (sum[2] / taps) as f32,
                    ];
                }
            }
        }
        Self { edge, faces }
    }
}

/// The `(scale, bias)` lattice consumed by [`super::composite`]'s `reflection_dfg`.
///
/// Texel `(x, y)` is `(scale, bias)` for `NoV = x / (size - 1)` and
/// `roughness = y / (size - 1)`, the same inclusive lattice convention as
/// `particle::env_brdf_split_sum::DfgLut`. The shader interpolates in `f32`
/// after an `f16` upload, so a texel's error is bounded by the `f16` spacing of
/// a value in `0..=1`, well below the `D2` tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct DfgTable {
    size: u32,
    texels: Vec<[f32; 2]>,
}

impl DfgTable {
    /// Bakes the furnace-consistent `DFG` lattice at `size * size` texels.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentBakeError::DfgSize`] when `size < 2`, or
    /// [`EnvironmentBakeError::DfgLength`] for an internal count mismatch.
    pub fn bake(size: u32) -> Result<Self, EnvironmentBakeError> {
        if size < 2 {
            return Err(EnvironmentBakeError::DfgSize { size });
        }
        let count = size as usize * size as usize;
        let mut texels = Vec::with_capacity(count);
        let denominator = (size - 1) as f32;
        for y in 0..size {
            let roughness = y as f32 / denominator;
            for x in 0..size {
                let no_v = x as f32 / denominator;
                let energy = single_scatter_directional_albedo(no_v, roughness).clamp(0.0, 1.0);
                let fitted = env_brdf_approx(no_v, roughness).bias.clamp(0.0, 1.0);
                let bias = fitted.min(energy);
                let scale = (energy - bias).max(0.0);
                texels.push([scale, bias]);
            }
        }
        if texels.len() != count {
            return Err(EnvironmentBakeError::DfgLength {
                expected: count,
                actual: texels.len(),
            });
        }
        Ok(Self { size, texels })
    }

    /// Lattice edge in texels (`size * size` texels total).
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.size
    }

    /// One lattice texel, clamping out-of-range coordinates.
    #[must_use]
    pub fn texel(&self, x: u32, y: u32) -> [f32; 2] {
        let edge = self.size.max(1);
        let cx = x.min(edge - 1) as usize;
        let cy = y.min(edge - 1) as usize;
        self.texels[cy * edge as usize + cx]
    }

    /// Bilinearly samples the lattice, mirroring `reflection_dfg` in WGSL.
    #[must_use]
    pub fn sample(&self, no_v: f32, roughness: f32) -> [f32; 2] {
        let edge = self.size.max(1);
        let last = edge.saturating_sub(1) as f32;
        let query = [
            no_v.clamp(0.0, 1.0) * last,
            roughness.clamp(0.0, 1.0) * last,
        ];
        let base = [query[0].floor(), query[1].floor()];
        let low = [
            (base[0] as u32).min(edge - 1),
            (base[1] as u32).min(edge - 1),
        ];
        let high = [(low[0] + 1).min(edge - 1), (low[1] + 1).min(edge - 1)];
        let fraction = [query[0] - low[0] as f32, query[1] - low[1] as f32];
        let corner = |x: u32, y: u32| self.texel(x, y);
        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        let mut result = [0.0_f32; 2];
        for channel in 0..2 {
            let top = lerp(
                corner(low[0], low[1])[channel],
                corner(high[0], low[1])[channel],
                fraction[0],
            );
            let bottom = lerp(
                corner(low[0], high[1])[channel],
                corner(high[0], high[1])[channel],
                fraction[0],
            );
            result[channel] = lerp(top, bottom, fraction[1]);
        }
        result
    }

    /// Uploads as tightly packed `Rg16Float`: `(scale, bias)` per texel in `f16`.
    #[must_use]
    pub fn to_rg16f_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.texels.len() * 4);
        for texel in &self.texels {
            bytes.extend_from_slice(&f32_to_f16_bits(texel[0]).to_le_bytes());
            bytes.extend_from_slice(&f32_to_f16_bits(texel[1]).to_le_bytes());
        }
        bytes
    }
}

/// A complete, validated environment upload: prefiltered chain, irradiance and
/// `DFG`.
///
/// The chain is immutable once baked: the provider uploads it once per
/// environment revision and never rewrites it, so the composite samples a
/// coherent set of levels across separate dispatches.
#[derive(Clone, Debug, PartialEq)]
pub struct BakedEnvironment {
    levels: Vec<PrefilteredLevel>,
    irradiance: IrradianceCube,
    dfg: DfgTable,
}

impl BakedEnvironment {
    /// Assembles an environment from a precomputed chain, irradiance cube and
    /// `DFG` lattice.
    ///
    /// # Errors
    ///
    /// Returns [`EnvironmentBakeError::NoLevels`] for an empty chain,
    /// [`EnvironmentBakeError::MipChain`] when a level does not halve the
    /// previous edge (`max(1, previous / 2)`, so the last level may repeat at
    /// edge `1`), and forwards [`EnvironmentBakeError::DfgSize`] /
    /// [`EnvironmentBakeError::DfgLength`] for an unusable lattice.
    pub fn from_levels(
        levels: Vec<PrefilteredLevel>,
        irradiance: IrradianceCube,
        dfg: DfgTable,
    ) -> Result<Self, EnvironmentBakeError> {
        let first = levels.first().ok_or(EnvironmentBakeError::NoLevels)?;
        if first.edge() == 0 {
            return Err(EnvironmentBakeError::Upload(
                EnvironmentUploadError::InvalidEdge { edge: 0 },
            ));
        }
        for (index, level) in levels.iter().enumerate().skip(1) {
            let expected = (levels[index - 1].edge() / 2).max(1);
            if level.edge() != expected {
                return Err(EnvironmentBakeError::MipChain {
                    level: index as u32,
                    expected_edge: expected,
                    actual_edge: level.edge(),
                });
            }
        }
        if dfg.size() < 2 {
            return Err(EnvironmentBakeError::DfgSize { size: dfg.size() });
        }
        if dfg.texels.len() != dfg.size() as usize * dfg.size() as usize {
            return Err(EnvironmentBakeError::DfgLength {
                expected: dfg.size() as usize * dfg.size() as usize,
                actual: dfg.texels.len(),
            });
        }
        Ok(Self {
            levels,
            irradiance,
            dfg,
        })
    }

    /// Bakes the full chain, irradiance projection and `DFG` from one radiance
    /// cube at `edge`.
    ///
    /// `mip_count` levels are produced by box filtering (`128 → 64 → … → 1`).
    /// The irradiance projection reuses the chain level whose edge equals
    /// [`REFLECTION_IRRADIANCE_EDGE`], so it costs a second `16² × 16²` pass
    /// rather than a `16² × 128²` one; when the chain has no such level the
    /// nearest larger level is downsampled first.
    ///
    /// # Errors
    ///
    /// Forwards [`EnvironmentBakeError`] for an invalid source cube, zero
    /// levels, a non-halving chain or an unusable `DFG` size.
    pub fn from_radiance_cube(
        edge: u32,
        faces: [Vec<[f32; 3]>; 6],
        mip_count: u32,
        dfg_size: u32,
    ) -> Result<Self, EnvironmentBakeError> {
        if mip_count == 0 {
            return Err(EnvironmentBakeError::NoLevels);
        }
        let mut levels = vec![PrefilteredLevel::new(edge, faces)?];
        while (levels.len() as u32) < mip_count {
            let Some(last) = levels.last() else {
                break;
            };
            if last.edge() == 1 {
                break;
            }
            let expected = (last.edge() / 2).max(1);
            let downsampled = last.downsample();
            debug_assert_eq!(downsampled.edge(), expected);
            levels.push(downsampled);
        }
        let irr_index = levels
            .iter()
            .position(|level| level.edge() == REFLECTION_IRRADIANCE_EDGE)
            .or_else(|| {
                levels
                    .iter()
                    .position(|level| level.edge() <= REFLECTION_IRRADIANCE_EDGE)
            })
            .unwrap_or(levels.len() - 1);
        let irradiance = irradiance_from_level(&levels[irr_index])?;
        let dfg = DfgTable::bake(dfg_size)?;
        Self::from_levels(levels, irradiance, dfg)
    }

    /// A constant-radiance environment at the production upload geometry.
    ///
    /// A white (`1`) environment is the furnace case: the provider must return
    /// `1` for every roughness at `F0 = 1`, which is exactly what the
    /// furnace-consistent [`DfgTable::bake`] guarantees. `[0, 0, 0]` is the
    /// zero-energy case; it stays a *resident* environment (flags set) instead
    /// of the absent fallback, which is how the `D2` gate distinguishes "no
    /// environment" from "a black one".
    ///
    /// # Errors
    ///
    /// Propagates the chain/`DFG` validation of
    /// [`BakedEnvironment::from_radiance_cube`].
    pub fn uniform(radiance: [f32; 3]) -> Result<Self, EnvironmentBakeError> {
        let edge = REFLECTION_ENV_CUBE_EDGE;
        let texels = edge as usize * edge as usize;
        let faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![radiance; texels]);
        Self::from_radiance_cube(edge, faces, REFLECTION_ENV_MIP_COUNT, REFLECTION_DFG_SIZE)
    }

    /// The prefiltered radiance chain, coarsest sample last.
    #[must_use]
    pub fn levels(&self) -> &[PrefilteredLevel] {
        &self.levels
    }

    /// Mip count of the chain; must equal the uploaded texture's mip count.
    #[must_use]
    pub fn mip_count(&self) -> u32 {
        self.levels.len() as u32
    }

    /// The cosine-convolved irradiance cube (`E(N)/π`).
    #[must_use]
    pub const fn irradiance(&self) -> &IrradianceCube {
        &self.irradiance
    }

    /// The furnace-consistent `DFG` lattice.
    #[must_use]
    pub const fn dfg(&self) -> &DfgTable {
        &self.dfg
    }

    /// Whether this bake fits the production upload allocation
    /// (`128`/`8`/`16`/`32`).
    ///
    /// The provider allocates those textures once per bundle and bakes at
    /// arbitrary resolutions for tests, so a mismatch is a *rejected* upload
    /// (the caller keeps the zero fallback and records a diagnostic) rather than
    /// a resized texture mid-frame.
    #[must_use]
    pub fn matches_upload_geometry(&self) -> bool {
        self.levels
            .first()
            .is_some_and(|level| level.edge() == REFLECTION_ENV_CUBE_EDGE)
            && self.levels.len() as u32 == REFLECTION_ENV_MIP_COUNT
            && self.irradiance.edge() == REFLECTION_IRRADIANCE_EDGE
            && self.dfg.size() == REFLECTION_DFG_SIZE
    }
}

/// Projects the cosine lobe onto the smallest chain level that is still at
/// least the irradiance edge.
fn irradiance_from_level(level: &PrefilteredLevel) -> Result<IrradianceCube, EnvironmentBakeError> {
    let mut source = level.clone();
    while source.edge() > REFLECTION_IRRADIANCE_EDGE {
        source = source.downsample();
    }
    Ok(IrradianceCube::project(
        REFLECTION_IRRADIANCE_EDGE,
        source.edge(),
        source.faces(),
    )?)
}
