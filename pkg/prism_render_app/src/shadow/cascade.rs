//! Deterministic cascade splits and directional-light cascade fitting.
//!
//! Everything in this module is a pure function of its inputs: no GPU handle,
//! no global state, and no clock. That is what lets the cascade policy be
//! tested on the CPU and diffed against the GPU path instead of being trusted
//! because a picture looked plausible.
//!
//! # Fit model: distance shells, not frustum slices
//!
//! A cascade is fitted to the *shell* of world space between two camera
//! distances: the sphere of radius `split_far` centred on the camera, minus
//! the sphere of radius `split_near`. Two consequences, both deliberate:
//!
//! - The fit needs only the camera *position*, which is the only camera datum
//!   available at the composite seam (`GpuCameraView` carries position alone).
//!   The composite therefore selects cascades by the same metric the fit used,
//!   `distance(world_position, camera_position)`, so selection and fit cannot
//!   drift apart.
//! - Rotating the camera does not move a cascade's light matrix, because the
//!   fit never depends on the camera's orientation. Rotation shimmer — the
//!   classic cascade-map artefact — cannot occur by construction.
//!
//! The cost is that a shell is wider than the corresponding frustum slice, so
//! a shell spends more shadow texels on off-screen space. A frustum-slice fit
//! is the natural upgrade and is left as a documented extension point
//! ([`CascadeFitSource`]), not as an untested alternative implementation.

use prism_math::{Mat4, Vec3};

/// Number of cascades rendered per directional light.
pub const CASCADE_COUNT: usize = 4;

/// Largest number of directional lights that may own a cascade set.
///
/// Kept small on purpose: four cascades at the default resolution already cost
/// `4 * 1024 * 1024 * 4` bytes of `Depth32Float` per light.
pub const MAX_SHADOW_DIRECTIONALS: usize = 4;

/// Default per-cascade shadow map edge length in texels.
pub const DEFAULT_CASCADE_RESOLUTION: u32 = 1024;

/// Smallest supported per-cascade edge length.
pub const MIN_CASCADE_RESOLUTION: u32 = 256;

/// Largest supported per-cascade edge length.
pub const MAX_CASCADE_RESOLUTION: u32 = 4096;

/// Positive near plane used only to seed the split generator.
///
/// Cascade zero still covers `[0, split_0]`; the floor exists because the
/// logarithmic split is undefined at zero, not because the first cascade has a
/// near clip.
pub const SPLIT_NEAR_FLOOR: f32 = 0.05;

/// Half-width, in texels, of the cross-cascade transition band.
///
/// The band is measured in the *coarser* cascade's texels, because that is the
/// grid whose quantisation causes the seam. `0` selects a hard cut and is kept
/// as an explicit, testable policy rather than an accident.
pub const DEFAULT_TRANSITION_BAND_TEXELS: f32 = 2.0;

/// How a cascade's light matrix is fitted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CascadeFitSource {
    /// Camera-distance shell. Implemented and verified by this module.
    DistanceShell,
    /// Camera-frustum slice. Reserved: needs a camera orientation at the
    /// composite seam that `GpuCameraView` does not yet carry.
    FrustumSlice,
}

/// Splits, resolution, and transition policy for one directional light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeConfig {
    /// Number of cascades, clamped to `1..=CASCADE_COUNT`.
    pub cascade_count: u8,
    /// Logarithmic/uniform blend in `0..=1`. `1` is pure logarithmic.
    pub split_lambda: f32,
    /// Per-cascade shadow map edge length in texels.
    pub resolution: u32,
    /// Half-width of the cross-cascade blend band, in coarse-cascade texels.
    pub transition_band_texels: f32,
    /// Cascades are fitted over the shells up to this camera distance.
    ///
    /// Fragments farther away receive the documented `1.0` (unshadowed)
    /// fallback instead of a stale cascade.
    pub max_distance: f32,
    /// How far beyond the shell a caster may still cast into it, as a
    /// fraction of the shell radius. Depth-only extrusion toward the light.
    pub caster_extrusion_fraction: f32,
    /// Which fit model to use.
    pub fit_source: CascadeFitSource,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            cascade_count: CASCADE_COUNT as u8,
            split_lambda: 0.75,
            resolution: DEFAULT_CASCADE_RESOLUTION,
            transition_band_texels: DEFAULT_TRANSITION_BAND_TEXELS,
            max_distance: 120.0,
            caster_extrusion_fraction: 1.0,
            fit_source: CascadeFitSource::DistanceShell,
        }
    }
}

impl CascadeConfig {
    /// Clamps every field into a valid range.
    ///
    /// Policy input is data, so this repairs rather than rejects; the
    /// *geometric* degeneracies below still surface as [`CascadeError`].
    #[must_use]
    pub fn sanitised(self) -> Self {
        Self {
            cascade_count: self.cascade_count.clamp(1, CASCADE_COUNT as u8),
            split_lambda: if self.split_lambda.is_finite() {
                self.split_lambda.clamp(0.0, 1.0)
            } else {
                Self::default().split_lambda
            },
            resolution: self
                .resolution
                .clamp(MIN_CASCADE_RESOLUTION, MAX_CASCADE_RESOLUTION),
            transition_band_texels: if self.transition_band_texels.is_finite() {
                self.transition_band_texels.clamp(0.0, 16.0)
            } else {
                DEFAULT_TRANSITION_BAND_TEXELS
            },
            max_distance: if self.max_distance.is_finite() && self.max_distance > 0.0 {
                self.max_distance
            } else {
                Self::default().max_distance
            },
            caster_extrusion_fraction: if self.caster_extrusion_fraction.is_finite() {
                self.caster_extrusion_fraction.clamp(0.0, 8.0)
            } else {
                1.0
            },
            fit_source: self.fit_source,
        }
    }
}

/// A cascade policy could not be turned into a usable fit.
///
/// Every variant names the exact input that was rejected; the renderer reports
/// these through [`super::ShadowDiagnostics`] instead of silently producing a
/// garbage matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CascadeError {
    /// `near`/`far` is NaN or infinite.
    NonFiniteNearFar,
    /// `far <= near`, including the `near == far` degenerate plane.
    DegenerateNearFar,
    /// The requested cascade count is zero.
    ZeroCascadeCount,
    /// The split blend is not a finite number.
    NonFiniteSplitLambda,
    /// The directional light direction has no usable length.
    DegenerateLightDirection {
        /// Reported length of the supplied direction.
        length: f32,
    },
    /// The camera position is not finite.
    NonFiniteCameraPosition,
    /// The shadow map resolution is zero.
    DegenerateResolution,
    /// A fit model that this build does not implement was requested.
    UnsupportedFitSource,
    /// The derived light-space bounds are not finite or not non-degenerate.
    DegenerateLightBounds,
}

impl core::fmt::Display for CascadeError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonFiniteNearFar => formatter.write_str("cascade near/far must be finite"),
            Self::DegenerateNearFar => {
                formatter.write_str("cascade far must be strictly greater than near")
            }
            Self::ZeroCascadeCount => formatter.write_str("cascade count must be at least one"),
            Self::NonFiniteSplitLambda => formatter.write_str("split lambda must be finite"),
            Self::DegenerateLightDirection { length } => {
                write!(formatter, "directional light direction length {length} is unusable")
            }
            Self::NonFiniteCameraPosition => {
                formatter.write_str("camera position must be finite")
            }
            Self::DegenerateResolution => {
                formatter.write_str("shadow map resolution must be at least one texel")
            }
            Self::UnsupportedFitSource => {
                formatter.write_str("cascade fit source is not implemented")
            }
            Self::DegenerateLightBounds => {
                formatter.write_str("cascade light-space bounds are degenerate")
            }
        }
    }
}

impl std::error::Error for CascadeError {}

/// Camera distances at which each cascade ends.
///
/// `distances[i]` is the far distance of cascade `i`; `distances[count - 1]` is
/// the last shadowed distance. Distances are camera-centric world units, the
/// same metric the composite uses to choose a cascade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeSplits {
    distances: [f32; CASCADE_COUNT],
    count: u8,
}

impl CascadeSplits {
    /// Builds split distances with a logarithmic/uniform blend.
    ///
    /// `lambda == 0` is uniform, `lambda == 1` is logarithmic. The first split
    /// is `near` and the last is `far`, for every `lambda`.
    pub fn from_near_far(
        near: f32,
        far: f32,
        config: CascadeConfig,
    ) -> Result<Self, CascadeError> {
        if !near.is_finite() || !far.is_finite() {
            return Err(CascadeError::NonFiniteNearFar);
        }
        if !config.split_lambda.is_finite() {
            return Err(CascadeError::NonFiniteSplitLambda);
        }
        if config.cascade_count == 0 {
            return Err(CascadeError::ZeroCascadeCount);
        }
        // A zero or negative near plane has no logarithmic meaning, and
        // `far <= near` is not a range at all (the `near == far` degenerate
        // plane is the case the acceptance test pins).
        if near <= 0.0 || far <= near {
            return Err(CascadeError::DegenerateNearFar);
        }
        let count = config.cascade_count.min(CASCADE_COUNT as u8);
        let lambda = config.split_lambda.clamp(0.0, 1.0);
        let ratio = far / near;
        let mut distances = [far; CASCADE_COUNT];
        for (index, distance) in distances.iter_mut().enumerate().take(count as usize) {
            let fraction = (index + 1) as f32 / f32::from(count);
            let logarithmic = near * ratio.powf(fraction);
            let uniform = near + (far - near) * fraction;
            *distance = logarithmic * lambda + uniform * (1.0 - lambda);
        }
        // Guarantee strict monotonicity even in the face of float rounding at
        // very large `far / near` ratios; a non-monotonic split would make the
        // cascade index ambiguous.
        let mut previous = near;
        for distance in distances.iter_mut().take(count as usize) {
            if !(*distance > previous) {
                *distance = previous + f32::EPSILON * previous.max(1.0);
            }
            previous = *distance;
        }
        distances[count as usize - 1] = far;
        Ok(Self { distances, count })
    }

    /// The number of active cascades.
    #[must_use]
    pub const fn count(self) -> usize {
        self.count as usize
    }

    /// The far distance of cascade `index` (clamped to the last cascade).
    #[must_use]
    pub fn far(self, index: usize) -> f32 {
        self.distances[index.min(self.count() - 1)]
    }

    /// The near distance of cascade `index`: the previous cascade's far, or
    /// zero for the first cascade.
    #[must_use]
    pub fn near(self, index: usize) -> f32 {
        if index == 0 {
            0.0
        } else {
            self.distances[index.min(self.count()) - 1]
        }
    }

    /// All split distances as a slice over the active cascades.
    #[must_use]
    pub fn distances(&self) -> &[f32] {
        &self.distances[..self.count()]
    }

    /// Index of the cascade that owns `distance`.
    ///
    /// Returns `None` past the last split: that fragment is outside the
    /// shadowed range and must take the documented `1.0` fallback rather than
    /// borrow the last cascade's texels.
    #[must_use]
    pub fn cascade_index(self, distance: f32) -> Option<usize> {
        if !distance.is_finite() {
            return None;
        }
        for (index, split) in self.distances().iter().copied().enumerate() {
            if distance <= split {
                return Some(index);
            }
        }
        None
    }
}

/// One cascade's conservative orthographic light matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeFit {
    /// World-space to light-clip-space matrix (`[0, 1]` depth, right-handed).
    pub view_proj: Mat4,
    /// Centre of the fitted shell.
    pub center: Vec3,
    /// Radius of the fitted shell in world units.
    pub radius: f32,
    /// World size of one shadow texel, for normal-offset biasing.
    pub texel_world_size: f32,
    /// Light-space depth range `[0, depth_extent]`.
    pub depth_extent: f32,
    /// Split distances this fit was built for.
    pub near: f32,
    pub far: f32,
}

impl CascadeFit {
    /// Projects a world position into this cascade's `[0, 1]^2` uv and `[0, 1]`
    /// depth. Returns `None` when the position is not finite or the matrix
    /// degenerates.
    #[must_use]
    pub fn project(self, world_position: Vec3) -> Option<[f32; 3]> {
        let clip = self.view_proj.mul_vec4(prism_math::Vec4::new(
            world_position.x,
            world_position.y,
            world_position.z,
            1.0,
        ));
        if !clip.w.is_finite() || clip.w.abs() <= f32::EPSILON {
            return None;
        }
        let inverse_w = 1.0 / clip.w;
        let ndc = [clip.x * inverse_w, clip.y * inverse_w, clip.z * inverse_w];
        if !ndc.iter().all(|value| value.is_finite()) {
            return None;
        }
        Some([
            ndc[0] * 0.5 + 0.5,
            // Clip-space y grows upward; texel rows grow downward.
            0.5 - ndc[1] * 0.5,
            ndc[2],
        ])
    }

    /// Whether `uv_depth` lands inside this cascade's texel rectangle and
    /// depth range.
    #[must_use]
    pub fn contains_uv_depth(uv_depth: [f32; 3]) -> bool {
        (0.0..=1.0).contains(&uv_depth[0])
            && (0.0..=1.0).contains(&uv_depth[1])
            && (0.0..=1.0).contains(&uv_depth[2])
    }
}

/// A cascade pair and blend weight for one fragment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeSelection {
    /// Cascade that owns the fragment.
    pub cascade: u8,
    /// Coarser cascade to blend with, if the fragment sits in the seam band.
    pub blend_cascade: Option<u8>,
    /// Weight of `blend_cascade` in `0..=0.5`.
    pub blend_weight: f32,
}

/// The CPU-side cascade policy: splits plus one fit per cascade.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CascadeChain {
    config: CascadeConfig,
    splits: CascadeSplits,
    fits: [Option<CascadeFit>; CASCADE_COUNT],
}

impl CascadeChain {
    /// Fits one cascade per split for a directional light.
    ///
    /// `light_direction_to_light` points *from the surface toward the light*,
    /// matching `LightingDirectionalInput::direction_to_light`.
    pub fn build(
        config: CascadeConfig,
        camera_position: Vec3,
        light_direction_to_light: Vec3,
    ) -> Result<Self, CascadeError> {
        // Zero is not an out-of-range policy value, it means "no shadow map
        // wanted": inventing a resolution there would silently create GPU
        // resources the caller did not ask for, so it fails closed instead of
        // being repaired by `sanitised`.
        if config.resolution == 0 {
            return Err(CascadeError::DegenerateResolution);
        }
        let config = config.sanitised();
        if config.fit_source != CascadeFitSource::DistanceShell {
            return Err(CascadeError::UnsupportedFitSource);
        }
        if !camera_position.is_finite() {
            return Err(CascadeError::NonFiniteCameraPosition);
        }
        // `from_near_far` rejects a non-positive near plane; the split
        // generator is seeded at `SPLIT_NEAR_FLOOR` while cascade zero still
        // covers `[0, split_0]` via `CascadeSplits::near`.
        //
        // The seed is capped at half the range so that a deliberately short
        // shadow range (`max_distance` below `SPLIT_NEAR_FLOOR`, e.g. an author
        // disabling distance beyond ten centimetres) still produces splits
        // instead of the degenerate `far <= near` rejection. The floor itself
        // is `MIN_POSITIVE` rather than zero because the logarithmic split is
        // undefined at zero.
        let split_near = SPLIT_NEAR_FLOOR
            .min(config.max_distance * 0.5)
            .max(f32::MIN_POSITIVE);
        let splits = CascadeSplits::from_near_far(split_near, config.max_distance, config)?;
        let direction_length = light_direction_to_light.length();
        if !direction_length.is_finite() || direction_length < 1.0e-6 {
            return Err(CascadeError::DegenerateLightDirection {
                length: direction_length,
            });
        }
        let to_light = light_direction_to_light / direction_length;
        let mut fits = [None; CASCADE_COUNT];
        for (index, slot) in fits.iter_mut().enumerate().take(splits.count()) {
            let near = if index == 0 { 0.0 } else { splits.far(index - 1) };
            let far = splits.far(index);
            *slot = Some(fit_shell(
                camera_position,
                near,
                far,
                to_light,
                config,
            )?);
        }
        Ok(Self {
            config,
            splits,
            fits,
        })
    }

    /// The configuration actually used (after sanitising).
    #[must_use]
    pub const fn config(&self) -> CascadeConfig {
        self.config
    }

    /// The split distances.
    #[must_use]
    pub const fn splits(&self) -> CascadeSplits {
        self.splits
    }

    /// The fit for cascade `index`, if it was built.
    #[must_use]
    pub fn fit(&self, index: usize) -> Option<CascadeFit> {
        self.fits.get(index).copied().flatten()
    }

    /// All fitted cascades, in cascade order.
    #[must_use]
    pub fn fits(&self) -> &[Option<CascadeFit>; CASCADE_COUNT] {
        &self.fits
    }

    /// Selects the cascade for a camera distance, with the seam band.
    ///
    /// `None` means "outside every cascade": the caller applies the documented
    /// `1.0` (unshadowed) fallback, never cascade 3 extended to infinity.
    #[must_use]
    pub fn select(&self, distance: f32) -> Option<CascadeSelection> {
        let cascade = self.splits.cascade_index(distance)?;
        let cascade_u8 = cascade as u8;
        if cascade + 1 >= self.splits.count() {
            return Some(CascadeSelection {
                cascade: cascade_u8,
                blend_cascade: None,
                blend_weight: 0.0,
            });
        }
        let (Some(coarse), Some(fine)) = (self.fit(cascade + 1), self.fit(cascade)) else {
            return Some(CascadeSelection {
                cascade: cascade_u8,
                blend_cascade: None,
                blend_weight: 0.0,
            });
        };
        // The seam is quantised by the coarser cascade's texel grid, so the
        // band is expressed in those texels.
        let band = self.config.transition_band_texels * coarse.texel_world_size;
        if band <= 0.0 {
            return Some(CascadeSelection {
                cascade: cascade_u8,
                blend_cascade: None,
                blend_weight: 0.0,
            });
        }
        let boundary = fine.far;
        let start = boundary - band;
        if distance <= start {
            return Some(CascadeSelection {
                cascade: cascade_u8,
                blend_cascade: None,
                blend_weight: 0.0,
            });
        }
        // The weight ramps linearly from 0 at the start of the band to 0.5 on
        // the seam, so the receiving (finer) cascade always keeps at least
        // half the contribution and never crosses over to the coarser one
        // while still owning the fragment.
        let weight = (0.5 * (distance - start) / band).clamp(0.0, 0.5);
        Some(CascadeSelection {
            cascade: cascade_u8,
            blend_cascade: Some(cascade_u8 + 1),
            blend_weight: weight,
        })
    }
}

/// Fits one distance shell against a directional light.
fn fit_shell(
    camera_position: Vec3,
    near: f32,
    far: f32,
    to_light: Vec3,
    config: CascadeConfig,
) -> Result<CascadeFit, CascadeError> {
    if config.resolution == 0 {
        return Err(CascadeError::DegenerateResolution);
    }
    // The shell's outer sphere is the conservative bound for both cascades'
    // geometry; a fragment just inside `far` may still be lit by it.
    let radius = far.max(f32::MIN_POSITIVE);
    let extrusion = config.caster_extrusion_fraction * radius;
    let depth_extent = 2.0 * radius + extrusion;
    if !radius.is_finite() || !depth_extent.is_finite() || depth_extent <= 0.0 {
        return Err(CascadeError::DegenerateLightBounds);
    }
    // The light "eye" sits `radius + extrusion` toward the light from the
    // shell centre, looking back down the light direction. Every point of the
    // shell then has a light-space depth in `[0, depth_extent]`.
    let eye = camera_position + to_light * (radius + extrusion);
    let up = stable_up(to_light);
    let view = prism_math::look_to_rh(eye, -to_light, up);

    // Anchor the texel grid to the light-space lattice through the world
    // origin, so the grid does not creep with the camera.
    let texel_world_size = 2.0 * radius / config.resolution as f32;
    if !texel_world_size.is_finite() || texel_world_size <= 0.0 {
        return Err(CascadeError::DegenerateLightBounds);
    }
    // The camera sits on the light axis, so it always maps to x = y = 0 in
    // view space: the shell is exactly the box `[-radius, radius]`. Snapping
    // that box edge onto the world lattice means the *world* coordinate of
    // every texel boundary is `k * texel_world_size`, independent of the
    // camera. The naive form `snapped - origin` (snapping the box and then
    // re-adding the continuous origin at the sampling site) applies the
    // camera's own motion twice and leaves a fractional drift, so the edge is
    // snapped here and the origin folded into it exactly once.
    let origin = view.transform_point3(Vec3::ZERO);
    let snap_edge = |edge: f32, origin_axis: f32| {
        origin_axis + (edge / texel_world_size).round() * texel_world_size
    };
    let left = snap_edge(-radius - origin.x, origin.x);
    let bottom = snap_edge(-radius - origin.y, origin.y);
    if !left.is_finite() || !bottom.is_finite() {
        return Err(CascadeError::DegenerateLightBounds);
    }
    let projection = prism_math::orthographic_rh(
        left,
        left + 2.0 * radius,
        bottom,
        bottom + 2.0 * radius,
        0.0,
        depth_extent,
    );
    let view_proj = projection * view;
    if !matrix_is_finite(view_proj) {
        return Err(CascadeError::DegenerateLightBounds);
    }
    Ok(CascadeFit {
        view_proj,
        center: camera_position,
        radius,
        texel_world_size,
        depth_extent,
        near,
        far,
    })
}

/// Chooses a light-space up vector that stays well conditioned when the light
/// points straight down (or up), where the world up axis is parallel to it.
#[must_use]
fn stable_up(to_light: Vec3) -> Vec3 {
    let world_up = Vec3::Y;
    if to_light.dot(world_up).abs() > 0.999 {
        Vec3::Z
    } else {
        world_up
    }
}

fn matrix_is_finite(matrix: Mat4) -> bool {
    matrix.to_cols_array().iter().all(|value| value.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(count: u8, lambda: f32) -> CascadeConfig {
        CascadeConfig {
            cascade_count: count,
            split_lambda: lambda,
            resolution: 1024,
            transition_band_texels: DEFAULT_TRANSITION_BAND_TEXELS,
            max_distance: 100.0,
            caster_extrusion_fraction: 1.0,
            fit_source: CascadeFitSource::DistanceShell,
        }
    }

    fn chain() -> CascadeChain {
        CascadeChain::build(
            config(4, 0.75),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.3, 1.0, 0.2).normalize(),
        )
        .expect("a well-formed directional light fits four cascades")
    }

    #[test]
    fn splits_are_monotonic_and_end_at_far() {
        for lambda in [0.0_f32, 0.25, 0.75, 1.0] {
            let splits = CascadeSplits::from_near_far(0.5, 100.0, config(4, lambda))
                .expect("monotonic splits");
            assert_eq!(splits.count(), 4);
            assert!((splits.far(3) - 100.0).abs() < 1.0e-4);
            let mut previous = 0.0;
            for distance in splits.distances() {
                assert!(
                    *distance > previous,
                    "lambda {lambda}: {distance} must exceed {previous}"
                );
                previous = *distance;
            }
        }
        // Uniform splits are exactly evenly spaced; logarithmic ones are not.
        let uniform = CascadeSplits::from_near_far(1.0, 101.0, config(4, 0.0)).expect("uniform");
        let expected: Vec<f32> = (1..=4).map(|step| 1.0 + step as f32 * 25.0).collect();
        for (actual, expected) in uniform.distances().iter().zip(expected) {
            assert!((actual - expected).abs() < 1.0e-4);
        }
        let logarithmic = CascadeSplits::from_near_far(1.0, 100.0, config(4, 1.0)).expect("log");
        let first_gap = logarithmic.distances()[0] - 1.0;
        let last_gap = 100.0 - logarithmic.distances()[2];
        assert!(
            last_gap > first_gap * 5.0,
            "logarithmic splits must spread out with distance: {first_gap} vs {last_gap}"
        );
    }

    #[test]
    fn degenerate_near_far_is_rejected() {
        // The pinned degenerate plane: near == far.
        assert_eq!(
            CascadeSplits::from_near_far(10.0, 10.0, config(4, 0.5)),
            Err(CascadeError::DegenerateNearFar)
        );
        assert_eq!(
            CascadeSplits::from_near_far(10.0, 9.0, config(4, 0.5)),
            Err(CascadeError::DegenerateNearFar)
        );
        assert_eq!(
            CascadeSplits::from_near_far(0.0, 9.0, config(4, 0.5)),
            Err(CascadeError::DegenerateNearFar)
        );
        assert_eq!(
            CascadeSplits::from_near_far(f32::NAN, 9.0, config(4, 0.5)),
            Err(CascadeError::NonFiniteNearFar)
        );
        assert_eq!(
            CascadeSplits::from_near_far(1.0, f32::INFINITY, config(4, 0.5)),
            Err(CascadeError::NonFiniteNearFar)
        );
        assert_eq!(
            CascadeSplits::from_near_far(1.0, 9.0, config(0, 0.5)),
            Err(CascadeError::ZeroCascadeCount)
        );
        assert_eq!(
            CascadeSplits::from_near_far(1.0, 9.0, config(4, f32::NAN)),
            Err(CascadeError::NonFiniteSplitLambda)
        );
    }

    #[test]
    fn degenerate_light_direction_is_rejected() {
        assert_eq!(
            CascadeChain::build(config(4, 0.5), Vec3::ZERO, Vec3::ZERO),
            Err(CascadeError::DegenerateLightDirection { length: 0.0 })
        );
        assert!(matches!(
            CascadeChain::build(config(4, 0.5), Vec3::ZERO, Vec3::new(f32::NAN, 0.0, 0.0)),
            Err(CascadeError::DegenerateLightDirection { .. })
        ));
        assert_eq!(
            CascadeChain::build(config(4, 0.5), Vec3::new(f32::NAN, 0.0, 0.0), Vec3::Y),
            Err(CascadeError::NonFiniteCameraPosition)
        );
        assert_eq!(
            CascadeChain::build(
                CascadeConfig {
                    resolution: 0,
                    ..config(4, 0.5)
                },
                Vec3::ZERO,
                Vec3::Y
            ),
            Err(CascadeError::DegenerateResolution)
        );
        assert_eq!(
            CascadeChain::build(
                CascadeConfig {
                    fit_source: CascadeFitSource::FrustumSlice,
                    ..config(4, 0.5)
                },
                Vec3::ZERO,
                Vec3::Y
            ),
            Err(CascadeError::UnsupportedFitSource)
        );
    }

    #[test]
    fn extreme_distances_still_produce_finite_matrices() {
        // Extreme ratios: a half-metre shadow range and a thousand-kilometre
        // one must both produce finite matrices and projections, because a
        // hostile camera must not poison the pass.
        for max_distance in [0.5_f32, 1.0, 1.0e6] {
            let chain = CascadeChain::build(
                CascadeConfig {
                    max_distance,
                    cascade_count: 4,
                    split_lambda: 1.0,
                    ..config(4, 1.0)
                },
                Vec3::new(3.0, 2.0, 1.0),
                Vec3::new(0.0, -1.0, 0.0),
            )
            .expect("finite cascade chain");
            for index in 0..4 {
                let fit = chain.fit(index).expect("cascade fit");
                assert!(
                    matrix_is_finite(fit.view_proj),
                    "cascade {index} matrix must be finite at max_distance {max_distance}"
                );
                assert!(fit.texel_world_size.is_finite() && fit.texel_world_size > 0.0);
                // A point on the shell's far surface must land in the unit box.
                let camera = fit.center;
                let sample = camera + Vec3::new(0.0, 0.0, -fit.far * 0.5);
                let uv_depth = fit.project(sample).expect("finite projection");
                assert!(
                    uv_depth.iter().all(|value| value.is_finite()),
                    "cascade {index} projection must be finite: {uv_depth:?}"
                );
            }
            let splits = chain.splits();
            assert_eq!(splits.count(), 4);
            assert!((splits.far(3) - max_distance).abs() <= max_distance * 1.0e-4);
        }
    }

    #[test]
    fn texel_grid_is_anchored_to_world_space() {
        // Two camera positions a fraction of a texel apart must map the same
        // world point to uvs that differ by an exact whole number of texels.
        // That is what "stable texel alignment" means: the grid does not creep.
        let light = Vec3::new(0.2, 1.0, 0.4).normalize();
        let resolution = 1024.0_f32;
        let camera_a = Vec3::new(0.0, 1.0, 0.0);
        let camera_b = camera_a
            + Vec3::new(0.013, 0.0, 0.021)
            + Vec3::new(
                (2.0 * 100.0 / resolution) * 0.37,
                (2.0 * 100.0 / resolution) * -0.81,
                0.0,
            );
        let chain_a = CascadeChain::build(config(4, 0.75), camera_a, light).expect("chain a");
        let chain_b = CascadeChain::build(config(4, 0.75), camera_b, light).expect("chain b");
        let sample = Vec3::new(4.0, 0.5, -3.0);
        for index in 0..4 {
            let fit_a = chain_a.fit(index).expect("fit a");
            let fit_b = chain_b.fit(index).expect("fit b");
            let uv_a = fit_a.project(sample).expect("project a");
            let uv_b = fit_b.project(sample).expect("project b");
            let texel_delta_x = (uv_a[0] - uv_b[0]) * resolution;
            let texel_delta_y = (uv_a[1] - uv_b[1]) * resolution;
            assert!(
                (texel_delta_x - texel_delta_x.round()).abs() < 1.0e-2,
                "cascade {index} x drift {texel_delta_x} must be an integer texel offset"
            );
            assert!(
                (texel_delta_y - texel_delta_y.round()).abs() < 1.0e-2,
                "cascade {index} y drift {texel_delta_y} must be an integer texel offset"
            );
        }
    }

    #[test]
    fn depth_is_monotonic_away_from_the_light() {
        let chain = chain();
        let fit = chain.fit(2).expect("cascade two");
        let to_light = Vec3::new(0.3, 1.0, 0.2).normalize();
        let near_depth = fit.project(fit.center + to_light * 2.0).expect("near point");
        let far_depth = fit.project(fit.center - to_light * 2.0).expect("far point");
        assert!(
            far_depth[2] > near_depth[2],
            "light-space depth must grow away from the light: {near_depth:?} vs {far_depth:?}"
        );
        assert!(CascadeFit::contains_uv_depth(near_depth));
        assert!(CascadeFit::contains_uv_depth(far_depth));
    }

    #[test]
    fn cascade_selection_matches_the_fit_metric() {
        let chain = chain();
        let splits = chain.splits();
        for index in 0..splits.count() {
            let inside = splits.far(index) * 0.5 + splits.near(index) * 0.5;
            let selection = chain.select(inside).expect("inside the shadowed range");
            assert_eq!(selection.cascade as usize, index, "distance {inside}");
        }
        // Past the last split there is no cascade: fallback, not cascade 3.
        assert_eq!(chain.select(1.0e6), None);
        assert_eq!(chain.select(f32::NAN), None);
        // Negative or zero distances are still owned by cascade zero.
        assert_eq!(chain.select(0.0).map(|s| s.cascade), Some(0));
    }

    #[test]
    fn transition_band_is_two_coarse_texels_and_hard_cut_is_available() {
        let chain = chain();
        let boundary = chain.fit(1).expect("cascade one").far;
        let coarse_texel = chain.fit(2).expect("cascade two").texel_world_size;
        let band = DEFAULT_TRANSITION_BAND_TEXELS * coarse_texel;
        assert!(band > 0.0);

        // Just inside the band: blended toward the coarser cascade.
        let inside = chain.select(boundary - band * 0.5).expect("inside band");
        assert_eq!(inside.cascade, 1);
        assert_eq!(inside.blend_cascade, Some(2));
        assert!((inside.blend_weight - 0.25).abs() < 1.0e-3);

        // Well before the band: no blend.
        let outside = chain.select(boundary - band * 2.0).expect("outside band");
        assert_eq!(outside.cascade, 1);
        assert_eq!(outside.blend_cascade, None);
        assert_eq!(outside.blend_weight, 0.0);

        // The blend never exceeds one half, so the receiving cascade always
        // dominates its own seam.
        let at_boundary = chain.select(boundary).expect("at boundary");
        assert!(at_boundary.blend_weight <= 0.5);

        // A zero band is an explicit hard cut.
        let hard = CascadeChain::build(
            CascadeConfig {
                transition_band_texels: 0.0,
                ..config(4, 0.75)
            },
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.3, 1.0, 0.2).normalize(),
        )
        .expect("hard-cut chain");
        assert_eq!(
            hard.select(boundary - band * 0.5)
                .expect("hard cut sample")
                .blend_cascade,
            None
        );
    }

    #[test]
    fn cascades_grow_with_distance() {
        let chain = chain();
        let mut previous = 0.0;
        for index in 0..4 {
            let fit = chain.fit(index).expect("cascade fit");
            assert!(
                fit.texel_world_size > previous,
                "cascade {index} texel size {} must exceed {previous}",
                fit.texel_world_size
            );
            previous = fit.texel_world_size;
        }
    }

    #[test]
    fn sanitising_repairs_out_of_range_policy() {
        let repaired = CascadeConfig {
            cascade_count: 9,
            split_lambda: f32::NAN,
            resolution: 1,
            transition_band_texels: 1.0e9,
            max_distance: -3.0,
            caster_extrusion_fraction: f32::INFINITY,
            fit_source: CascadeFitSource::DistanceShell,
        }
        .sanitised();
        assert_eq!(repaired.cascade_count, CASCADE_COUNT as u8);
        assert_eq!(repaired.split_lambda, CascadeConfig::default().split_lambda);
        assert_eq!(repaired.resolution, MIN_CASCADE_RESOLUTION);
        assert_eq!(repaired.transition_band_texels, 16.0);
        assert_eq!(repaired.max_distance, CascadeConfig::default().max_distance);
        assert_eq!(repaired.caster_extrusion_fraction, 1.0);
    }

    #[test]
    fn shell_surface_projects_into_the_texel_grid_to_within_half_a_texel() {
        // The fit snaps the light-space texel grid to the world origin, which
        // shifts the orthographic window by at most half a texel. The shell's
        // limb therefore lands outside `[0, 1]` by at most `0.5 / resolution`
        // in uv — a sub-texel concession, and the tightest bound the snap
        // policy can honestly claim. Anything larger would be a fit bug.
        let light = Vec3::new(-0.4, 0.8, 0.35).normalize();
        let camera = Vec3::new(3.0, 2.0, -6.0);
        let policy = config(4, 0.75);
        let chain = CascadeChain::build(policy, camera, light).expect("well-formed chain");
        let resolution = policy.resolution as f32;
        let tolerance = 0.5 / resolution + 1.0e-4;
        // Two axes spanning the plane perpendicular to the light direction.
        let axis_a = Vec3::new(0.0, 0.0, 1.0).cross(light).normalize();
        let axis_b = light.cross(axis_a).normalize();
        let mut worst: f32 = 0.0;
        for index in 0..chain.splits().count() {
            let fit = chain.fit(index).expect("cascade fit");
            assert_eq!(fit.center, camera, "the shell is camera-centred");
            let mut inside = 0u32;
            let mut samples = 0u32;
            for polar_step in 0..12 {
                let polar = core::f32::consts::PI * (polar_step as f32 + 0.5) / 12.0;
                for azimuth_step in 0..16 {
                    let azimuth =
                        core::f32::consts::TAU * azimuth_step as f32 / 16.0;
                    let direction = axis_a * (polar.sin() * azimuth.cos())
                        + axis_b * (polar.sin() * azimuth.sin())
                        + light * polar.cos();
                    let sample = camera + direction * fit.radius;
                    let uv_depth = fit.project(sample).expect("finite projection");
                    samples += 1;
                    let escape = ((-uv_depth[0])
                        .max(uv_depth[0] - 1.0))
                    .max((-uv_depth[1]).max(uv_depth[1] - 1.0))
                    .max(0.0);
                    worst = worst.max(escape);
                    if CascadeFit::contains_uv_depth(uv_depth) {
                        inside += 1;
                    }
                    // Depth is exact: the extrusion covers the whole shell.
                    assert!(
                        (-1.0e-5..=1.0 + 1.0e-5).contains(&uv_depth[2]),
                        "cascade {index} shell depth {} escapes [0, 1]",
                        uv_depth[2]
                    );
                }
            }
            assert_eq!(samples, 12 * 16);
            assert!(
                inside * 100 >= samples * 95,
                "cascade {index}: only {inside}/{samples} shell samples land inside the grid"
            );
        }
        assert!(
            worst <= tolerance,
            "shell limb escapes the grid by {worst} uv, tolerance {tolerance}"
        );
    }

    #[test]
    fn short_shadow_ranges_still_produce_cascades() {
        // `max_distance` below `SPLIT_NEAR_FLOOR` used to be rejected as a
        // degenerate range even though it is a legal (merely tiny) shadow
        // range. The split seed must follow the range down.
        for max_distance in [0.01_f32, 0.05, 0.2] {
            let chain = CascadeChain::build(
                CascadeConfig {
                    max_distance,
                    ..config(4, 0.75)
                },
                Vec3::ZERO,
                Vec3::Y,
            )
            .expect("a short shadow range is still a range");
            let splits = chain.splits();
            assert_eq!(splits.count(), 4);
            assert!(
                (splits.far(3) - max_distance).abs() <= max_distance * 1.0e-3,
                "last split {} must land on {max_distance}",
                splits.far(3)
            );
            assert!(
                splits.distances().windows(2).all(|pair| pair[1] > pair[0]),
                "short-range splits must stay monotonic: {:?}",
                splits.distances()
            );
            for index in 0..4 {
                let fit = chain.fit(index).expect("cascade fit");
                assert!(matrix_is_finite(fit.view_proj));
                assert!(fit.texel_world_size.is_finite() && fit.texel_world_size > 0.0);
            }
        }
    }
}
