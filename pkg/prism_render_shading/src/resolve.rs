//! Backend-neutral CPU reference for the compute resolve pass.
//!
//! This closes the visibility -> classify -> shade chain: it reconstructs a
//! surface from one [`VisibilityPixel`], samples the material parameters, and
//! evaluates the selected response program.  It is deliberately free of any
//! GPU or Bevy dependency so it can act as the golden reference the WESL
//! resolve shader must match bit-for-bit within tolerance.

use crate::measured_brdf::MeasuredBrdf;
use prism_render_material::{
    BuiltinProgram, DynamicChannels, GpuMaterialHeader, GpuSurfaceParameters, MaterialFeatureFlags,
    ProgramId, ProgramRef, RenderDomain,
};

use prism_math::Vec3;

use crate::gi::area_light::ltc_lut::LtcLut;
use crate::gi::area_light::polygon::{ltc_evaluate, polygon_form_factor, rectangle_points};
use crate::gi::specular_aa::normal_variance::{
    is_normal_semantic, normal_variance_from_texel, screen_space_variance, OfflineNormalVariance,
    DEFAULT_SIGMA2,
};
use crate::lighting::dielectric_f0;
use crate::{
    apply_tangent_space_normal, classify_material_header, decode_tangent_normal,
    evaluate_image_based_light, reconstruct_surface, ClassificationError, DirectLightSample,
    GpuShadingPrimitive, GpuShadingVertex, ImageBasedLight, MaterialModulationParams,
    PunctualLight, SampledTextureBinding, ShadingFrame, StylizedParams, SurfaceReconstructionError,
    SurfaceReconstructionFlags, SurfaceReconstructionInput, SurfaceSample, TangentBasis,
    VisibilityPixel,
};

/// Identity `world_from_local` (row-major affine) used when an instance carries
/// no transform; lifting a local-space surface through it is a no-op.
pub const IDENTITY_WORLD_FROM_LOCAL: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

/// Transforms a point by a row-major affine `world_from_local` (three rows of
/// `[m0, m1, m2, translation]`).
fn affine_transform_point(m: &[[f32; 4]; 3], p: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

/// Row-major linear (upper-left 3x3) part of an affine `world_from_local`.
fn linear_part(m: &[[f32; 4]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ]
}

/// Multiplies a row-major 3x3 by a column vector.
fn mat3_mul(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Inverse-transpose of the linear part, carrying normals correctly under a
/// non-uniform scale.  Mirrors `inverse_transpose_3x3` in the WESL shaders
/// (cofactor columns over the determinant, indexed column-major); returns the
/// identity for a singular matrix so a degenerate transform is a no-op.  The
/// result is stored row-major so [`mat3_mul`] reproduces the WESL `matrix * n`.
fn normal_matrix(m: &[[f32; 4]; 3]) -> [[f32; 3]; 3] {
    let l = linear_part(m);
    let c0 = [l[0][0], l[1][0], l[2][0]];
    let c1 = [l[0][1], l[1][1], l[2][1]];
    let c2 = [l[0][2], l[1][2], l[2][2]];
    let x = cross3(c1, c2);
    let y = cross3(c2, c0);
    let z = cross3(c0, c1);
    let det = dot3(c2, z);
    if det.abs() <= 1.0e-8 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / det;
    [
        [x[0] * inv, y[0] * inv, z[0] * inv],
        [x[1] * inv, y[1] * inv, z[1] * inv],
        [x[2] * inv, y[2] * inv, z[2] * inv],
    ]
}

/// The analytic emitter shape represented by the area-light resolve record.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AreaLightShape {
    /// A planar rectangle with `half_width` and `half_height` extents.
    Rect,
    /// A planar circular disk with `radius`.
    Disk,
    /// A capsule silhouette with a segment half-length and `radius`.
    Capsule,
}

/// Backend-neutral area-light record shared by the CPU resolve oracle and the
/// GPU `GpuAreaLight` ABI. Disk and capsule geometry use the same deterministic
/// polygon reduction on both sides: an octagon for a disk and a ten-vertex
/// capsule hull. This is deliberately a value type so callers can build a
/// stable, cache-friendly light table without a shape-specific allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AreaLight {
    /// World-space emitter centre.
    pub center: [f32; 3],
    /// First in-plane axis; for capsules this is the segment direction.
    pub axis_u: [f32; 3],
    /// Second in-plane axis; for capsules this is the fixed hull basis.
    pub axis_v: [f32; 3],
    /// Rectangle half-width or capsule segment half-length.
    pub half_width: f32,
    /// Rectangle half-height. Unused by disk and capsule records.
    pub half_height: f32,
    /// Disk/capsule radius. Unused by rectangle records.
    pub radius: f32,
    /// Emitter shape.
    pub shape: AreaLightShape,
    /// Linear radiance colour.
    pub color: [f32; 3],
    /// Scalar radiance multiplier.
    pub intensity: f32,
    /// Optional smooth range window; non-positive disables it.
    pub range: f32,
    /// Whether a planar emitter radiates from both sides. Capsules are always
    /// treated as two-sided.
    pub two_sided: bool,
}

impl Default for AreaLight {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, 1.0, 0.0],
            half_width: 0.0,
            half_height: 0.0,
            radius: 0.0,
            shape: AreaLightShape::Rect,
            color: [1.0; 3],
            intensity: 0.0,
            range: 0.0,
            two_sided: false,
        }
    }
}

const AREA_POLYGON_CAPACITY: usize = 16;
const AREA_DIAGONAL: f32 = 0.70710678118;

#[inline]
fn area_vec3(value: [f32; 3]) -> Vec3 {
    Vec3::from_array(value)
}

#[inline]
fn area_normalize_or(value: Vec3, fallback: Vec3) -> Vec3 {
    let length_squared = value.length_squared();
    if length_squared.is_finite() && length_squared > 1.0e-12 {
        value * length_squared.sqrt().recip()
    } else {
        fallback
    }
}

#[inline]
fn area_finite3(value: [f32; 3]) -> bool {
    value.into_iter().all(f32::is_finite)
}

fn area_light_valid(light: &AreaLight) -> bool {
    if !area_finite3(light.center)
        || !area_finite3(light.axis_u)
        || !area_finite3(light.axis_v)
        || !area_finite3(light.color)
        || !light.intensity.is_finite()
        || light.intensity < 0.0
        || !light.range.is_finite()
        || !light.half_width.is_finite()
        || !light.half_height.is_finite()
        || !light.radius.is_finite()
    {
        return false;
    }
    match light.shape {
        AreaLightShape::Rect => {
            light.half_width > 0.0
                && light.half_height > 0.0
                && area_vec3(light.axis_u)
                    .cross(area_vec3(light.axis_v))
                    .length_squared()
                    > 1.0e-12
        }
        AreaLightShape::Disk | AreaLightShape::Capsule => {
            light.radius > 0.0
                && area_vec3(light.axis_u)
                    .cross(area_vec3(light.axis_v))
                    .length_squared()
                    > 1.0e-12
                && (light.shape == AreaLightShape::Disk || light.half_width >= 0.0)
        }
    }
}

fn area_range_attenuation(position: Vec3, light: &AreaLight) -> Option<f32> {
    if light.range <= 0.0 {
        return Some(1.0);
    }
    let distance = (area_vec3(light.center) - position).length();
    if !distance.is_finite() || distance >= light.range {
        return None;
    }
    let x = (1.0 - distance / light.range).clamp(0.0, 1.0);
    Some(x * x)
}

fn area_receiver_is_visible(position: Vec3, light: &AreaLight) -> bool {
    if light.two_sided || light.shape == AreaLightShape::Capsule {
        return true;
    }
    let normal = area_normalize_or(
        area_vec3(light.axis_u).cross(area_vec3(light.axis_v)),
        Vec3::ZERO,
    );
    normal != Vec3::ZERO && (position - area_vec3(light.center)).dot(normal) >= 0.0
}

fn area_shape_points(light: &AreaLight) -> ([Vec3; AREA_POLYGON_CAPACITY], usize) {
    let mut points = [Vec3::ZERO; AREA_POLYGON_CAPACITY];
    let center = area_vec3(light.center);
    match light.shape {
        AreaLightShape::Rect => {
            let quad = rectangle_points(
                center,
                area_vec3(light.axis_u),
                area_vec3(light.axis_v),
                light.half_width,
                light.half_height,
            );
            points[..4].copy_from_slice(&quad);
            (points, 4)
        }
        AreaLightShape::Disk => {
            let axis_u = area_normalize_or(area_vec3(light.axis_u), Vec3::X);
            let axis_v = area_normalize_or(area_vec3(light.axis_v), Vec3::Y);
            let radius = light.radius;
            let q = AREA_DIAGONAL;
            points[0] = center + axis_u * radius;
            points[1] = center + (axis_u + axis_v) * (q * radius);
            points[2] = center + axis_v * radius;
            points[3] = center + (-axis_u + axis_v) * (q * radius);
            points[4] = center - axis_u * radius;
            points[5] = center + (-axis_u - axis_v) * (q * radius);
            points[6] = center - axis_v * radius;
            points[7] = center + (axis_u - axis_v) * (q * radius);
            (points, 8)
        }
        AreaLightShape::Capsule => {
            let axis_u = area_normalize_or(area_vec3(light.axis_u), Vec3::X);
            let axis_v = area_normalize_or(area_vec3(light.axis_v), Vec3::Y);
            let half_length = light.half_width.max(0.0);
            let radius = light.radius;
            let q = AREA_DIAGONAL;
            points[0] = center - axis_u * half_length - axis_v * radius;
            points[1] = center + axis_u * half_length - axis_v * radius;
            points[2] = center + axis_u * (half_length + q * radius) - axis_v * (q * radius);
            points[3] = center + axis_u * (half_length + radius);
            points[4] = center + axis_u * (half_length + q * radius) + axis_v * (q * radius);
            points[5] = center + axis_u * half_length + axis_v * radius;
            points[6] = center - axis_u * half_length + axis_v * radius;
            points[7] = center - axis_u * (half_length + q * radius) + axis_v * (q * radius);
            points[8] = center - axis_u * (half_length + radius);
            points[9] = center - axis_u * (half_length + q * radius) - axis_v * (q * radius);
            (points, 10)
        }
    }
}

fn area_shading_axes(normal: Vec3, view: Vec3) -> (Vec3, Vec3) {
    let projected = view - normal * normal.dot(view);
    let tangent = if projected.length_squared() > 1.0e-12 {
        area_normalize_or(projected, Vec3::X)
    } else {
        let helper = if normal.y.abs() < 0.999 {
            Vec3::Y
        } else {
            Vec3::X
        };
        area_normalize_or(helper.cross(normal), Vec3::X)
    };
    (tangent, normal.cross(tangent))
}

fn area_frame_points(
    position: Vec3,
    normal: Vec3,
    view: Vec3,
    light: &AreaLight,
) -> ([Vec3; AREA_POLYGON_CAPACITY], usize) {
    let (tangent, bitangent) = area_shading_axes(normal, view);
    let (world_points, count) = area_shape_points(light);
    let mut frame_points = [Vec3::ZERO; AREA_POLYGON_CAPACITY];
    for (dst, world) in frame_points[..count]
        .iter_mut()
        .zip(world_points[..count].iter())
    {
        let relative = *world - position;
        *dst = Vec3::new(
            tangent.dot(relative),
            bitangent.dot(relative),
            normal.dot(relative),
        );
    }
    (frame_points, count)
}

/// Evaluates one Rect/Disk/Capsule emitter with the same fixed polygon
/// reduction used by `shading_resolve.wesl`.
pub fn principled_area_contribution(
    surface: &SurfaceSample,
    frame: ShadingFrame,
    position: [f32; 3],
    light: &AreaLight,
    lut: Option<&LtcLut>,
) -> [f32; 3] {
    if !area_light_valid(light) {
        return [0.0; 3];
    }
    let position = area_vec3(position);
    if !area_receiver_is_visible(position, light) {
        return [0.0; 3];
    }
    let Some(attenuation) = area_range_attenuation(position, light) else {
        return [0.0; 3];
    };

    let normal = area_normalize_or(area_vec3(frame.normal), Vec3::Y);
    let view = area_normalize_or(area_vec3(frame.view), normal);
    let n_dot_v = normal.dot(view).max(1.0e-4);
    let roughness = surface.perceptual_roughness.clamp(0.0, 1.0);
    let (points, count) = area_frame_points(position, normal, view, light);
    let diffuse_response = polygon_form_factor(&points[..count]);
    let specular_response = lut
        .map(|lut| ltc_evaluate(&points[..count], &lut.sample(n_dot_v, roughness)))
        .unwrap_or(0.0);
    let f0 = area_vec3(dielectric_f0(surface)).lerp(
        area_vec3(surface.base_color),
        surface.metallic.clamp(0.0, 1.0),
    );
    let diffuse_color = area_vec3(surface.base_color) * (1.0 - surface.metallic.clamp(0.0, 1.0));
    let radiance = area_vec3(light.color) * light.intensity;
    let contribution =
        radiance * (f0 * specular_response + diffuse_color * diffuse_response) * attenuation;
    if contribution.is_finite() {
        contribution.to_array()
    } else {
        [0.0; 3]
    }
}

/// Accumulates all resident Rect/Disk/Capsule emitters for the principled
/// response. The empty input is an exact zero and every output is finite.
pub fn accumulate_area_lights(
    surface: &SurfaceSample,
    frame: ShadingFrame,
    position: [f32; 3],
    lights: &[AreaLight],
    lut: Option<&LtcLut>,
) -> [f32; 3] {
    let mut total = Vec3::ZERO;
    for light in lights {
        total += area_vec3(principled_area_contribution(
            surface, frame, position, light, lut,
        ));
    }
    if total.is_finite() {
        total.to_array()
    } else {
        [0.0; 3]
    }
}

fn closest_point_on_area_light(position: Vec3, light: &AreaLight) -> Vec3 {
    let center = area_vec3(light.center);
    let axis_u = area_normalize_or(area_vec3(light.axis_u), Vec3::X);
    let axis_v = area_normalize_or(area_vec3(light.axis_v), Vec3::Y);
    let to_receiver = position - center;
    match light.shape {
        AreaLightShape::Rect => {
            let u = to_receiver
                .dot(axis_u)
                .clamp(-light.half_width, light.half_width);
            let v = to_receiver
                .dot(axis_v)
                .clamp(-light.half_height, light.half_height);
            center + axis_u * u + axis_v * v
        }
        AreaLightShape::Disk => {
            let radial = axis_u * to_receiver.dot(axis_u) + axis_v * to_receiver.dot(axis_v);
            let radial_length = radial.length();
            if radial_length > light.radius {
                center + radial * (light.radius / radial_length.max(1.0e-5))
            } else {
                center + radial
            }
        }
        AreaLightShape::Capsule => {
            let half_length = light.half_width.max(0.0);
            let segment =
                center + axis_u * to_receiver.dot(axis_u).clamp(-half_length, half_length);
            let radial = position - segment;
            let radial_length = radial.length();
            if radial_length > light.radius {
                segment + radial * (light.radius / radial_length.max(1.0e-5))
            } else {
                segment
            }
        }
    }
}

/// Converts an area emitter into the representative direct sample used by the
/// specialized Toon/Hair/Water closures. Its diffuse energy is calibrated to
/// the same fixed polygon form factor as [`principled_area_contribution`].
fn area_representative_sample(
    position: [f32; 3],
    normal: [f32; 3],
    light: &AreaLight,
) -> Option<DirectLightSample> {
    if !area_light_valid(light) {
        return None;
    }
    let position = area_vec3(position);
    if !area_receiver_is_visible(position, light) {
        return None;
    }
    let attenuation = area_range_attenuation(position, light)?;
    let normal = area_normalize_or(area_vec3(normal), Vec3::Y);
    let (points, count) = area_frame_points(position, normal, normal, light);
    let form_factor = polygon_form_factor(&points[..count]);
    if !form_factor.is_finite() || form_factor <= 0.0 {
        return None;
    }
    let direction = area_normalize_or(
        closest_point_on_area_light(position, light) - position,
        normal,
    );
    let n_dot_l = normal.dot(direction).max(1.0e-3);
    let illuminance =
        area_vec3(light.color) * (light.intensity * form_factor / n_dot_l * attenuation);
    if !illuminance.is_finite() {
        return None;
    }
    Some(DirectLightSample {
        direction: direction.to_array(),
        illuminance: illuminance.to_array(),
        visibility: 1.0,
    })
}

/// One analytic directional light expressed in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    /// Unit vector pointing from the surface toward the light.
    pub direction: [f32; 3],
    /// Linear illuminance (already pre-exposed) contributed at the surface.
    pub illuminance: [f32; 3],
    /// Analytic shadow visibility term in `[0, 1]`.
    pub visibility: f32,
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            direction: [0.0, 1.0, 0.0],
            illuminance: [0.0; 3],
            visibility: 1.0,
        }
    }
}

/// The lighting environment sampled by [`resolve_pixel`].
#[derive(Clone, Copy, Debug)]
pub struct LightingEnvironment<'a> {
    /// Analytic directional lights accumulated for every response.
    pub directional: &'a [DirectionalLight],
    /// Punctual (point and spot) lights accumulated for every response.
    pub punctual: &'a [PunctualLight],
    /// Optional image-based light supplying the indirect term.  When present it
    /// replaces the constant [`Self::ambient`] approximation.
    pub image_based: Option<ImageBasedLight>,
    /// Constant ambient irradiance approximating unresolved indirect light.
    pub ambient: [f32; 3],
    /// Stylized (NPR) front-end controls used by the builtin Npr
    /// path. The default reproduces the historical four-band toon lobe.
    pub stylized: StylizedParams,
    /// Resident polygonal area lights (LTC). The physically based Lit surface
    /// response integrates Rect/Disk/Capsule records with the fixed polygon
    /// oracle above; the specialized Toon/Hair/Water lobes use the matching
    /// representative-point conversion.
    pub area: &'a [AreaLight],
    /// Baked LTC coefficient LUT shared by every area light. `None` collapses
    /// the area specular lobe to the diffuse-only clamped-cosine term.
    pub ltc_lut: Option<&'a LtcLut>,
}

impl Default for LightingEnvironment<'_> {
    fn default() -> Self {
        Self {
            directional: &[],
            punctual: &[],
            image_based: None,
            ambient: [0.0; 3],
            stylized: StylizedParams::with_bands(4),
            area: &[],
            ltc_lut: None,
        }
    }
}

/// Everything required to resolve a single shaded pixel.
#[derive(Clone, Copy, Debug)]
pub struct ResolveInput<'a> {
    pub pixel: VisibilityPixel,
    pub primitives: &'a [GpuShadingPrimitive],
    pub vertices: &'a [GpuShadingVertex],
    /// Generation of the geometry table the primitives were built from.
    pub geometry_generation: u32,
    /// Generation the resolving view expects; guards against recycled slots.
    pub expected_geometry_generation: u32,
    pub header: GpuMaterialHeader,
    /// Response program resolved from the ABI8 execution binding. `None` is
    /// the explicit unbound/fallback path; a bound header without this context
    /// is rejected by classification rather than guessed from header words.
    pub response_program: Option<ProgramRef>,
    pub parameters: GpuSurfaceParameters,
    /// Sampled texels for every texture the material binds, in the same
    /// `texture_offset..texture_offset + texture_count` order the GPU heap
    /// iterates.  Each entry carries its `TextureSemantic` and the RGBA texel
    /// sampled at the interpolated surface UV; an empty slice shades from the
    /// authored factors alone (the bindless heap's white/flat-normal defaults).
    pub textures: &'a [SampledTextureBinding],
    /// Single-lobe sampling state for this pixel (§17.4, P3-e): the quality/budget
    /// policy, the frame index and the pixel's integer coordinate. The defaults
    /// are `High` (full evaluation, an exact identity) at frame/pixel zero, so a
    /// caller that does not care about the amortised path is unchanged.
    pub lobe_sampling: crate::lobe_sampling::LobeSamplingSettings,
    /// The material's measured (tabulated) BRDF/BTF table, when it binds one
    /// (§17.6). The table itself is *data*: in the shipping renderer it is a
    /// material texture bound with the measured-BRDF semantic, and the GPU fetch
    /// lives in `measured_lobe.wesl`; the CPU golden receives the table directly
    /// rather than a sampled texel, because a BRDF lookup is not a texture fold.
    pub measured_brdf: Option<&'a MeasuredBrdf>,
    /// World-space camera position used to derive the view vector.
    pub view_position: [f32; 3],
    /// Screen-space ambient visibility in `[0, 1]` (`1` = unoccluded) sampled
    /// from the GTAO kernel's output for this pixel. It multiplies the
    /// material's own occlusion so the indirect/ambient term is darkened in
    /// creases the geometric AO catches. Views without GTAO pass `1.0`.
    pub screen_space_ao: f32,
    /// Area of one pixel in the reconstructed surface's UV cell space, i.e.
    /// `|det dUV/d(pixel)|` — the shade-time footprint the glint lobe (§17.6)
    /// multiplies by its authored facet density to get the expected facet count
    /// inside the pixel. The GPU resolve derives it analytically from the
    /// triangle's projected vertices (`shading_resolve.wesl`); a caller that does
    /// not track screen-space derivatives passes `0.0`, which keeps the glint
    /// term on the smooth-GGX path (an unknown footprint is not an empty one).
    pub uv_footprint_area: f32,
    /// Row-major affine `world_from_local` (three rows of `[m, m, m, translation]`)
    /// for this pixel's instance, matching `GpuSceneTransform.world_from_local`
    /// (`mat3x4`).  The reconstructed local-space surface is lifted into world
    /// space with it before any lighting so a translated/rotated/scaled instance
    /// shades at its true position; the WESL resolve applies the byte-identical
    /// `affine3_to_square` transform read from `scene_current_transforms`.
    pub world_from_local: [[f32; 4]; 3],
}

impl ResolveInput<'_> {
    /// Resolves with explicit offline normal variance when the effective normal
    /// record has no valid forward-sample footprint. A valid zero footprint
    /// wins over the fallback; the two estimates are never added together.
    /// Existing [`resolve_pixel`] callers retain their zero-fallback behavior.
    /// This is a CPU input contract, not a GPU texture semantic or binding.
    pub fn resolve_with_offline_normal_variance(
        self,
        lights: LightingEnvironment<'_>,
        offline: OfflineNormalVariance,
    ) -> Result<ResolvedPixel, ResolveError> {
        resolve_pixel_impl(self, lights, None, Some(offline))
    }

    /// Same fallback as [`Self::resolve_with_offline_normal_variance`], with
    /// the generation-checked registered-response route preserved.
    pub fn resolve_with_cpu_responses_and_offline_normal_variance(
        self,
        lights: LightingEnvironment<'_>,
        registry: &crate::CpuResponseRegistry<'_>,
        expected_execution_generation: u64,
        offline: OfflineNormalVariance,
    ) -> Result<ResolvedPixel, ResolveError> {
        resolve_pixel_impl(
            self,
            lights,
            Some((registry, expected_execution_generation)),
            Some(offline),
        )
    }
}

/// The linear HDR result of resolving one pixel plus its provenance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedPixel {
    pub color: [f32; 3],
    pub response_program: ProgramRef,
    pub surface_flags: SurfaceReconstructionFlags,
}

/// Conditions that prevent a pixel from being shaded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolveError {
    /// The visibility pixel did not reference live scene/geometry/material ids.
    InvalidPixel,
    /// The material generation the pixel captured no longer matches the header.
    StaleMaterial,
    /// The material could not be mapped to a verified response program.
    Classification(ClassificationError),
    /// The surface could not be reconstructed from the geometry tables.
    Surface(SurfaceReconstructionError),
    /// CPU resolve has no evaluator for arbitrary compiled package code.
    RegisteredProgramEvaluatorRequired(ProgramId),
    /// Registered CPU execution failed validation or evaluation.
    CpuResponse(crate::CpuResponseError),
}

/// Maps stable GPU surface parameters onto the analytic BSDF sample.
pub fn surface_sample_from_parameters(parameters: &GpuSurfaceParameters) -> SurfaceSample {
    SurfaceSample {
        base_color: [
            parameters.base_color[0],
            parameters.base_color[1],
            parameters.base_color[2],
        ],
        base_weight: parameters.base_weight,
        diffuse_roughness: parameters.base_diffuse_roughness,
        metallic: parameters.base_metalness,
        perceptual_roughness: parameters.specular_roughness,
        specular_weight: parameters.specular_weight,
        specular_color: [
            parameters.specular_color[0],
            parameters.specular_color[1],
            parameters.specular_color[2],
        ],
        specular_ior: parameters.specular_ior,
        transmission: parameters.transmission_weight,
        index_of_refraction: parameters.index_of_refraction,
        dispersion: parameters.transmission_dispersion_scale,
        thin_walled: parameters.thin_walled,
        geometry_opacity: parameters.geometry_opacity,
        transmission_color: [
            parameters.transmission_color[0],
            parameters.transmission_color[1],
            parameters.transmission_color[2],
        ],
        transmission_scatter: [
            parameters.transmission_scatter[0],
            parameters.transmission_scatter[1],
            parameters.transmission_scatter[2],
        ],
        transmission_scatter_anisotropy: parameters.transmission_scatter_anisotropy,
        transmission_dispersion_abbe_number: parameters.transmission_dispersion_abbe_number,
        coat_darkening: parameters.coat_darkening,
        scatter_anisotropy: parameters.subsurface_scatter_anisotropy,
        ambient_occlusion: parameters.ambient_occlusion,
        // `OpenPBR` emission: radiance = emission_color * emission_luminance.
        emissive: [
            parameters.emission_color[0] * parameters.emission_luminance,
            parameters.emission_color[1] * parameters.emission_luminance,
            parameters.emission_color[2] * parameters.emission_luminance,
        ],
        clearcoat: parameters.coat_weight,
        clearcoat_roughness: parameters.coat_roughness,
        coat_ior: parameters.coat_ior,
        coat_color: [
            parameters.coat_color[0],
            parameters.coat_color[1],
            parameters.coat_color[2],
        ],
        // The CPU golden has no texture-sampling path, so it never carries a
        // clearcoat normal map; the all-zero identity makes the coat use the
        // base shading normal, mirroring the GPU resolve when no map is bound.
        coat_normal: [0.0; 3],
        coat_roughness_anisotropy: parameters.coat_roughness_anisotropy,
        // `geometry_coat_tangent` is a shade-time input; the material block does
        // not carry it, so the coat inherits the base frame tangent.
        coat_tangent: [0.0; 3],
        sheen: parameters.fuzz_weight,
        fuzz_roughness: parameters.fuzz_roughness,
        fuzz_color: [
            parameters.fuzz_color[0],
            parameters.fuzz_color[1],
            parameters.fuzz_color[2],
        ],
        subsurface: parameters.subsurface_weight,
        subsurface_color: [
            parameters.subsurface_color[0],
            parameters.subsurface_color[1],
            parameters.subsurface_color[2],
        ],
        subsurface_radius: parameters.subsurface_radius,
        subsurface_radius_scale: [
            parameters.subsurface_radius_scale[0],
            parameters.subsurface_radius_scale[1],
            parameters.subsurface_radius_scale[2],
        ],
        thickness: parameters.thickness,
        anisotropy: parameters.anisotropy,
        anisotropy_rotation: parameters.anisotropy_rotation,
        // Specular-AA normal variance is a shade-time quantity (screen-space
        // normal derivatives / footprint mip / baked map), not a stable GPU
        // surface parameter, so the CPU golden mirrors the GPU resolve and
        // leaves it at the identity `0.0`.
        normal_variance: 0.0,
        // `OpenPBR` thin-film lobe -> Airy BSDF. The ABI carries the film in
        // micrometres (specification unit) while the shader evaluates in
        // nanometres, so the thickness is converted here. Weight 0 (the default)
        // keeps the whole term inert.
        iridescence: parameters.thin_film_weight,
        iridescence_thickness_nm: parameters.thin_film_thickness * 1_000.0,
        iridescence_ior: parameters.thin_film_ior,
        // The glint lobe's authored parameters. Its two shade-time inputs (the
        // surface cell and the per-pixel footprint area) are set by the resolve
        // once it knows the pixel: `resolve_pixel` takes the footprint from
        // `ResolveInput::uv_footprint_area` and the cell from the reconstructed
        // surface UV, mirroring `shading_resolve.wesl`.
        glint_weight: parameters.glint_weight,
        glint_roughness: parameters.glint_roughness,
        glint_density: parameters.glint_density,
        glint_bin_half_width: parameters.glint_bin_half_width,
        glint_state: crate::lighting::GLINT_STATE_AUTHORED,
        glint_cell: [0.0, 0.0],
        glint_footprint_area: 0.0,
    }
}

/// Evaluates the builtin Unlit response from the shared surface ABI.
///
/// Keeping this projection beside [`resolve_pixel`] gives non-visibility
/// consumers (for example GI hit radiance) the exact same base-plus-emission
/// definition without reproducing a second material response model.
#[must_use]
pub fn evaluate_unlit_response(surface: SurfaceSample) -> [f32; 3] {
    add(surface.base_color, surface.emissive)
}

/// Projects the stable GPU surface parameters onto the texture-modulation
/// factors consumed by [`crate::sample_material`]. Only the fields a texture can
/// scale are carried; the rest of the surface (reflectance, sheen, subsurface,
/// anisotropy, ...) is read straight from the parameters.  Mirrors
/// `sampled_material_defaults`'s view of `PrismSurfaceParameters` in
/// `material_sample.wesl`.
fn modulation_params_from(parameters: &GpuSurfaceParameters) -> MaterialModulationParams {
    MaterialModulationParams {
        base_color: parameters.base_color,
        emissive: [
            parameters.emission_color[0],
            parameters.emission_color[1],
            parameters.emission_color[2],
        ],
        emission_luminance: parameters.emission_luminance,
        metallic: parameters.base_metalness,
        perceptual_roughness: parameters.specular_roughness,
        ambient_occlusion: parameters.ambient_occlusion,
        normal_scale: parameters.normal_scale,
        clearcoat: parameters.coat_weight,
        clearcoat_roughness: parameters.coat_roughness,
        base_weight: parameters.base_weight,
        base_diffuse_roughness: parameters.base_diffuse_roughness,
        specular_weight: parameters.specular_weight,
        specular_color: [
            parameters.specular_color[0],
            parameters.specular_color[1],
            parameters.specular_color[2],
        ],
        specular_ior: parameters.specular_ior,
        coat_ior: parameters.coat_ior,
        coat_color: [
            parameters.coat_color[0],
            parameters.coat_color[1],
            parameters.coat_color[2],
        ],
        coat_roughness_anisotropy: parameters.coat_roughness_anisotropy,
        coat_darkening: parameters.coat_darkening,
        anisotropy: parameters.anisotropy,
        anisotropy_rotation: parameters.anisotropy_rotation,
        fuzz_weight: parameters.fuzz_weight,
        fuzz_roughness: parameters.fuzz_roughness,
        fuzz_color: [
            parameters.fuzz_color[0],
            parameters.fuzz_color[1],
            parameters.fuzz_color[2],
        ],
        subsurface_weight: parameters.subsurface_weight,
        subsurface_color: [
            parameters.subsurface_color[0],
            parameters.subsurface_color[1],
            parameters.subsurface_color[2],
        ],
        subsurface_radius: parameters.subsurface_radius,
        subsurface_radius_scale: [
            parameters.subsurface_radius_scale[0],
            parameters.subsurface_radius_scale[1],
            parameters.subsurface_radius_scale[2],
        ],
        subsurface_scatter_anisotropy: parameters.subsurface_scatter_anisotropy,
        transmission_weight: parameters.transmission_weight,
        thickness: parameters.thickness,
        index_of_refraction: parameters.index_of_refraction,
        transmission_dispersion_scale: parameters.transmission_dispersion_scale,
        transmission_color: [
            parameters.transmission_color[0],
            parameters.transmission_color[1],
            parameters.transmission_color[2],
        ],
        transmission_scatter: [
            parameters.transmission_scatter[0],
            parameters.transmission_scatter[1],
            parameters.transmission_scatter[2],
        ],
        transmission_scatter_anisotropy: parameters.transmission_scatter_anisotropy,
        transmission_dispersion_abbe_number: parameters.transmission_dispersion_abbe_number,
        thin_film_weight: parameters.thin_film_weight,
        thin_film_thickness: parameters.thin_film_thickness,
        thin_film_ior: parameters.thin_film_ior,
    }
}

fn finite3(value: [f32; 3]) -> bool {
    value.into_iter().all(f32::is_finite)
}

fn normal_map_variance(
    textures: &[SampledTextureBinding],
    normal_scale: f32,
    basis: TangentBasis,
    geometry_normal: [f32; 3],
    center_world: [f32; 3],
    offline: Option<OfflineNormalVariance>,
) -> f32 {
    let Some((binding_index, binding)) = textures
        .iter()
        .enumerate()
        .rev()
        .find(|(_, binding)| is_normal_semantic(binding.semantic))
    else {
        return 0.0;
    };
    let center_texel = [binding.texel[0], binding.texel[1], binding.texel[2]];
    if !normal_scale.is_finite()
        || !finite3(center_texel)
        || !finite3(basis.tangent)
        || !finite3(basis.bitangent)
        || !finite3(geometry_normal)
        || !finite3(center_world)
    {
        return 0.0;
    }
    // A texture payload is self-associated with this exact record/UV/LOD.
    // The legacy explicit sidecar only supplies ordinary normal records.
    let fallback =
        if binding.semantic == crate::gi::specular_aa::normal_variance::SEMANTIC_NORMAL_VARIANCE {
            normal_variance_from_texel(binding.semantic, binding.texel)
        } else {
            offline
                .filter(|value| value.binding_index() == binding_index)
                .map_or(0.0, OfflineNormalVariance::projected_variance)
        };
    let center_tangent = decode_tangent_normal(center_texel, normal_scale);
    let footprint_center = apply_tangent_space_normal(basis, geometry_normal, center_tangent);
    if !finite3(footprint_center) || footprint_center != center_world {
        return 0.0;
    }
    let Some([texel_dx, texel_dy]) = binding.normal_map_forward_texels else {
        return fallback;
    };
    let texel_dx = [texel_dx[0], texel_dx[1], texel_dx[2]];
    let texel_dy = [texel_dy[0], texel_dy[1], texel_dy[2]];
    if !finite3(texel_dx) || !finite3(texel_dy) {
        return fallback;
    }
    let tangent_dx = decode_tangent_normal(texel_dx, normal_scale);
    let tangent_dy = decode_tangent_normal(texel_dy, normal_scale);
    let normal_dx = apply_tangent_space_normal(basis, geometry_normal, tangent_dx);
    let normal_dy = apply_tangent_space_normal(basis, geometry_normal, tangent_dy);
    if !finite3(normal_dx) || !finite3(normal_dy) {
        return fallback;
    }
    screen_space_variance(
        Vec3::from_array(sub(normal_dx, center_world)),
        Vec3::from_array(sub(normal_dy, center_world)),
        DEFAULT_SIGMA2,
    )
}

fn stylized_params_for_material(
    base: StylizedParams,
    parameters: &GpuSurfaceParameters,
) -> StylizedParams {
    let mut result = base;
    result.ramp_softness *= parameters.npr_stylized_ramp_softness;
    result.specular_intensity *= parameters.npr_stylized_specular_scale;
    result.rim_intensity *= parameters.npr_stylized_rim_scale;
    result
}

/// Resolves one pixel into linear HDR scene color.
///
/// Emissive and ambient are added exactly once; the per-light BSDF evaluations
/// run against an emissive-free copy of the surface so accumulation over many
/// lights never multiplies self-illumination.
pub fn resolve_pixel(
    input: ResolveInput<'_>,
    lights: LightingEnvironment<'_>,
) -> Result<ResolvedPixel, ResolveError> {
    resolve_pixel_impl(input, lights, None, None)
}

/// Executes registered host code only through a generation-checked registry.
/// Builtins use the same verified header identity, without a region selector.
pub fn resolve_pixel_with_cpu_responses(
    input: ResolveInput<'_>,
    lights: LightingEnvironment<'_>,
    registry: &crate::CpuResponseRegistry<'_>,
    expected_execution_generation: u64,
) -> Result<ResolvedPixel, ResolveError> {
    resolve_pixel_impl(
        input,
        lights,
        Some((registry, expected_execution_generation)),
        None,
    )
}

fn resolve_pixel_impl(
    input: ResolveInput<'_>,
    lights: LightingEnvironment<'_>,
    registry: Option<(&crate::CpuResponseRegistry<'_>, u64)>,
    offline_normal_variance: Option<OfflineNormalVariance>,
) -> Result<ResolvedPixel, ResolveError> {
    if !input.pixel.is_valid() {
        return Err(ResolveError::InvalidPixel);
    }
    if input.header.generation != input.pixel.material_generation {
        return Err(ResolveError::StaleMaterial);
    }
    let response_program = if let Some((registry, expected)) = registry {
        registry
            .validate_generation(expected)
            .map_err(ResolveError::CpuResponse)?;
        let program = crate::classify_material_header_with_context(
            &input.header,
            Some(registry.execution),
            u32::MAX,
        )
        .map_err(ResolveError::Classification)?;
        if input
            .response_program
            .is_some_and(|supplied| supplied != program)
        {
            return Err(ResolveError::CpuResponse(
                crate::CpuResponseError::ProgramMismatch,
            ));
        }
        program
    } else {
        match input.response_program {
            Some(program) => crate::classification::classify_material_header_with_program(
                &input.header,
                program,
                u32::MAX,
            ),
            None => classify_material_header(&input.header),
        }
        .map_err(ResolveError::Classification)?
    };
    // A program id proves identity, not that this CPU has its executable code.
    // Never substitute a hash-derived tint/gain for package evaluation.
    let registered = if let ProgramRef::Registered(id) = response_program {
        let Some((registry, expected)) = registry else {
            return Err(ResolveError::RegisteredProgramEvaluatorRequired(id));
        };
        Some((
            registry
                .resolve(&input.header, expected)
                .map_err(ResolveError::CpuResponse)?,
            registry.generation(),
            id,
        ))
    } else {
        None
    };
    let geometry = reconstruct_surface(
        SurfaceReconstructionInput {
            primitive_id: input.pixel.primitive_id,
            barycentrics: input.pixel.barycentrics(),
            geometry_generation: input.geometry_generation,
            expected_geometry_generation: input.expected_geometry_generation,
        },
        input.primitives,
        input.vertices,
    )
    .map_err(ResolveError::Surface)?;

    // Lift the reconstructed *local-space* surface into world space with the
    // instance's `world_from_local` before any lighting runs: the position by
    // the full affine, the normal by its inverse-transpose (correct under a
    // non-uniform scale), and the tangent/bitangent by the linear part.  The
    // WESL resolve performs the byte-identical transform from
    // `scene_current_transforms`; the default identity leaves all of it
    // untouched, so every existing golden stays bit-for-bit stable.
    let mut geometry = geometry;
    let world_from_local = input.world_from_local;
    geometry.position = affine_transform_point(&world_from_local, geometry.position);
    let normal_basis = normal_matrix(&world_from_local);
    geometry.normal = normalize_or(mat3_mul(&normal_basis, geometry.normal), geometry.normal);
    let linear = linear_part(&world_from_local);
    geometry.tangent = normalize_or(mat3_mul(&linear, geometry.tangent), geometry.tangent);
    geometry.bitangent = normalize_or(mat3_mul(&linear, geometry.bitangent), geometry.bitangent);

    // Fold every bound texture over the authored factors *before* assembling
    // the BSDF sample so the indirect/ambient terms below see texture-modulated
    // base color, emissive and occlusion, exactly like the GPU resolve.
    let modulation = modulation_params_from(&input.parameters);
    // Resolve accepts the explicit normal/variance semantic without changing
    // the legacy sample ABI or silently reinterpreting ordinary normal alpha.
    let mut sampled = crate::sampled_material_defaults(&modulation);
    for binding in input.textures {
        let semantic = if is_normal_semantic(binding.semantic) {
            crate::SEMANTIC_NORMAL
        } else {
            binding.semantic
        };
        sampled =
            crate::fold_material_texel(semantic, binding.texel, modulation.normal_scale, sampled);
    }

    let mut surface = surface_sample_from_parameters(&input.parameters);
    surface.base_color = sampled.base_color;
    surface.base_weight = sampled.base_weight;
    surface.diffuse_roughness = sampled.base_diffuse_roughness;
    surface.metallic = sampled.metallic;
    surface.perceptual_roughness = sampled.perceptual_roughness;
    surface.specular_weight = sampled.specular_weight;
    surface.specular_color = sampled.specular_color;
    surface.specular_ior = sampled.specular_ior;
    surface.ambient_occlusion = sampled.occlusion;
    // `OpenPBR` emission radiance is `emission_color * emission_luminance`, and
    // the texture-modulated `sampled.emissive` carries the colour (times any
    // emissive map), so the luminance scale is applied here. Mirrors
    // `shading_resolve.wesl`: `surface.emissive = sampled.emissive *
    // parameters.emission_luminance` (including an optional luminance map).
    surface.emissive = [
        sampled.emissive[0] * sampled.emission_luminance,
        sampled.emissive[1] * sampled.emission_luminance,
        sampled.emissive[2] * sampled.emission_luminance,
    ];
    surface.clearcoat = sampled.clearcoat;
    surface.clearcoat_roughness = sampled.clearcoat_roughness;
    surface.coat_ior = sampled.coat_ior;
    surface.coat_color = sampled.coat_color;
    surface.coat_roughness_anisotropy = sampled.coat_roughness_anisotropy;
    surface.coat_darkening = sampled.coat_darkening;
    surface.anisotropy = sampled.anisotropy;
    surface.anisotropy_rotation = sampled.anisotropy_rotation;
    surface.sheen = sampled.fuzz_weight;
    surface.fuzz_roughness = sampled.fuzz_roughness;
    surface.fuzz_color = sampled.fuzz_color;
    surface.subsurface = sampled.subsurface_weight;
    surface.subsurface_color = sampled.subsurface_color;
    surface.subsurface_radius = sampled.subsurface_radius;
    surface.subsurface_radius_scale = sampled.subsurface_radius_scale;
    surface.scatter_anisotropy = sampled.subsurface_scatter_anisotropy;
    surface.transmission = sampled.transmission_weight;
    surface.thickness = sampled.thickness;
    surface.index_of_refraction = sampled.index_of_refraction;
    surface.dispersion = sampled.transmission_dispersion_scale;
    surface.transmission_color = sampled.transmission_color;
    surface.transmission_scatter = sampled.transmission_scatter;
    surface.transmission_scatter_anisotropy = sampled.transmission_scatter_anisotropy;
    surface.transmission_dispersion_abbe_number = sampled.transmission_dispersion_abbe_number;
    surface.iridescence = sampled.thin_film_weight;
    surface.iridescence_thickness_nm = sampled.thin_film_thickness * 1_000.0;
    surface.iridescence_ior = sampled.thin_film_ior;
    // Glint shade-time context (§17.6): the seed's cell is the reconstructed
    // surface UV and the footprint is the caller's `|det dUV/d(pixel)|`, so the
    // CPU golden and `shading_resolve.wesl` drive the estimator from the same
    // two quantities.
    surface.glint_cell = geometry.uv;
    surface.glint_footprint_area = input.uv_footprint_area;
    // Runtime dynamic channels (§17.1): the header's four dynamic words are the
    // material's live wetness / snow / damage / dissolve state, remapped
    // analytically onto the frozen über fields *before* any light or ambient term
    // is evaluated, so every consumer (direct, IBL, constant ambient) sees the
    // same modulated surface. All-zero is a bit-for-bit identity, and the bypass
    // branch is per material, not per pixel — see
    // [`crate::dynamic::apply_dynamic_channels`].
    crate::dynamic::apply_dynamic_channels(
        &mut surface,
        DynamicChannels::from_words([
            input.header.dynamic_wetness,
            input.header.dynamic_snow,
            input.header.dynamic_damage,
            input.header.dynamic_dissolve,
        ]),
        geometry.uv,
    );

    let emissive = surface.emissive;
    let base_color = surface.base_color;
    // Fold the screen-space GTAO visibility into the material occlusion so the
    // indirect/ambient term (IBL or constant) is attenuated in geometric
    // creases; both factors are clamped so the product stays in `[0, 1]`.
    let ambient_occlusion = (surface.ambient_occlusion * input.screen_space_ao).clamp(0.0, 1.0);
    let metallic = surface.metallic.clamp(0.0, 1.0);

    // A bound normal map rotates the tangent-space normal into world space
    // against the reconstructed basis; otherwise the geometric normal stands.
    let tangent_basis = TangentBasis {
        tangent: geometry.tangent,
        bitangent: geometry.bitangent,
        degenerate: false,
    };
    let shading_normal = if sampled.has_normal_map {
        apply_tangent_space_normal(tangent_basis, geometry.normal, sampled.normal_tangent)
    } else {
        geometry.normal
    };
    surface.normal_variance = if sampled.has_normal_map {
        normal_map_variance(
            input.textures,
            input.parameters.normal_scale,
            tangent_basis,
            geometry.normal,
            shading_normal,
            offline_normal_variance,
        )
    } else {
        0.0
    };

    let frame = ShadingFrame {
        normal: shading_normal,
        view: normalize_or(sub(input.view_position, geometry.position), geometry.normal),
        tangent: geometry.tangent,
        bitangent: geometry.bitangent,
    };
    if let Some(((binding, evaluator), execution_generation, program_id)) = registered {
        let output = evaluator
            .evaluate(crate::CpuResponseContext {
                program_id,
                binding,
                execution_generation,
                surface: &surface,
                frame,
                position: geometry.position,
                geometry,
                uv_footprint_area: input.uv_footprint_area,
                lighting: lights,
                screen_space_ao: input.screen_space_ao,
            })
            .map_err(ResolveError::CpuResponse)?;
        output
            .validate()
            .map_err(|_| ResolveError::CpuResponse(crate::CpuResponseError::InvalidOutput))?;
        let color = output.radiance();
        if !color.iter().all(|value| value.is_finite()) {
            return Err(ResolveError::CpuResponse(
                crate::CpuResponseError::InvalidOutput,
            ));
        }
        return Ok(ResolvedPixel {
            color,
            response_program,
            surface_flags: geometry.flags,
        });
    }
    // §17.4 single-lobe sampling: one draw per pixel decides the glint mixture
    // state and whether the additive measured lobe is evaluated this frame. On
    // the full-quality tiers both factors are the exact identity.
    let lobe_factors = crate::lobe_sampling::select_expensive_lobe_factors(
        input.lobe_sampling.policy,
        [
            input.parameters.glint_weight,
            input.parameters.measured_weight,
        ],
        input.lobe_sampling.pixel,
        input.lobe_sampling.frame_index,
        0,
    );
    // Per-light evaluation must not re-add self-illumination.
    let mut lit_surface = SurfaceSample {
        emissive: [0.0; 3],
        ..surface
    };
    // §17.4: the drawn glint mixture state rides on the surface the integrator
    // evaluates (the sentinel means "no sampling happened").
    lit_surface.glint_state = lobe_factors.glint_state;

    // Indirect term: prefer the image-based light when the view supplies an
    // environment probe, otherwise fall back to the constant ambient term.
    let indirect = match lights.image_based {
        Some(image_based) => evaluate_image_based_light(lit_surface, frame, &image_based),
        None => ambient_term(base_color, ambient_occlusion, lights.ambient, metallic),
    };

    // Analytic area lights (LTC): the specular + diffuse polygon
    // response added once per physically based lobe, mirroring
    // `accumulate_area_lights` in `shading_resolve.wesl`. The default
    // `area: &[]` keeps every existing golden bit-for-bit stable.
    let area_light_term = accumulate_area_lights(
        &lit_surface,
        frame,
        geometry.position,
        lights.area,
        lights.ltc_lut,
    );

    // §17.6 measured (tabulated) BRDF lobe: an additive, table-driven specular
    // response evaluated per light. Zero weight, an unbound table, a
    // below-horizon light or a dark light all return zero, so a material that
    // never authors the lobe is bit-for-bit unchanged.
    let measured_table = input
        .measured_brdf
        .filter(|_| input.parameters.measured_weight > 0.0);
    let measured_weight = input.parameters.measured_weight;
    let measured_scale = input.parameters.measured_scale;
    let measured_gate = lobe_factors.measured;
    let measured_term = |light: DirectLightSample| match measured_table {
        Some(table) => crate::evaluate_measured_direct(
            table,
            measured_scale * measured_gate,
            measured_weight,
            &frame,
            &light,
        ),
        None => [0.0; 3],
    };

    // Evaluates the complete authored principled mixture for every light,
    // then adds area, indirect and emissive terms once.
    let shade_principled = || {
        // The view- and material-only albedo terms are identical for every
        // light, so they are computed **once per pixel** here and threaded into
        // each per-light evaluation (`evaluate_principled_direct_with`) instead
        // of being recomputed per light — the tables cost ~3 Glookup/s on the dev
        // GPU, so a 4-light pixel was paying for 12 lookups where 3 suffice.
        let pre = crate::principled_pre(&lit_surface, &frame);
        let mut accumulated = [0.0; 3];
        for light in lights.directional {
            let sample = direct_sample(*light);
            accumulated = add(
                accumulated,
                crate::evaluate_principled_direct_channels_with_budget(
                    lit_surface,
                    frame,
                    sample,
                    &pre,
                    &input.lobe_sampling.policy.budget(),
                )
                .radiance,
            );
            accumulated = add(accumulated, measured_term(sample));
        }
        for light in lights.punctual {
            if let Some(sample) = light.sample(geometry.position) {
                accumulated = add(
                    accumulated,
                    crate::evaluate_principled_direct_channels_with_budget(
                        lit_surface,
                        frame,
                        sample,
                        &pre,
                        &input.lobe_sampling.policy.budget(),
                    )
                    .radiance,
                );
                accumulated = add(accumulated, measured_term(sample));
            }
        }
        add(add(add(accumulated, area_light_term), indirect), emissive)
    };

    // Integrates the stylized (NPR) front end over every analytic light, then
    // adds the shared indirect + emissive terms once.  Used by the NPR class;
    // `lights.stylized` selects the cel ramp / stepped shadow / stylized
    // specular / rim response (its default reproduces the banded toon lobe).
    let shade_toon = || {
        let material_stylized = stylized_params_for_material(lights.stylized, &input.parameters);
        let mut accumulated = [0.0; 3];
        for light in lights.directional {
            accumulated = add(
                accumulated,
                crate::evaluate_stylized_direct(
                    lit_surface,
                    frame,
                    direct_sample(*light),
                    &material_stylized,
                ),
            );
        }
        for light in lights.punctual {
            if let Some(sample) = light.sample(geometry.position) {
                accumulated = add(
                    accumulated,
                    crate::evaluate_stylized_direct(lit_surface, frame, sample, &material_stylized),
                );
            }
        }
        for light in lights.area {
            if let Some(sample) = area_representative_sample(geometry.position, frame.normal, light)
            {
                accumulated = add(
                    accumulated,
                    crate::evaluate_stylized_direct(lit_surface, frame, sample, &material_stylized),
                );
            }
        }
        add(add(accumulated, indirect), emissive)
    };

    // Integrates the hair (strand) lobe over every analytic light, then adds
    // the shared indirect + emissive terms once.  Used inside the Lit hair domain; the
    // lobe keeps a translucent diffuse so it intentionally survives backward
    // grazing light rather than hard-cutting at `N.L = 0`.
    let shade_hair = || {
        let mut accumulated = [0.0; 3];
        for light in lights.directional {
            accumulated = add(
                accumulated,
                crate::evaluate_hair_direct(lit_surface, frame, direct_sample(*light)),
            );
        }
        for light in lights.punctual {
            if let Some(sample) = light.sample(geometry.position) {
                accumulated = add(
                    accumulated,
                    crate::evaluate_hair_direct(lit_surface, frame, sample),
                );
            }
        }
        for light in lights.area {
            if let Some(sample) = area_representative_sample(geometry.position, frame.normal, light)
            {
                accumulated = add(
                    accumulated,
                    crate::evaluate_hair_direct(lit_surface, frame, sample),
                );
            }
        }
        add(add(accumulated, indirect), emissive)
    };

    // Integrates the single-layer water lobe over every analytic light, then
    // adds the shared indirect + emissive terms once.  Used inside the Lit water feature;
    // the Fresnel split routes energy between the surface glint and a
    // Beer-Lambert-absorbed refracted body.
    let shade_water = || {
        let mut accumulated = [0.0; 3];
        for light in lights.directional {
            accumulated = add(
                accumulated,
                crate::evaluate_water_direct(lit_surface, frame, direct_sample(*light)),
            );
        }
        for light in lights.punctual {
            if let Some(sample) = light.sample(geometry.position) {
                accumulated = add(
                    accumulated,
                    crate::evaluate_water_direct(lit_surface, frame, sample),
                );
            }
        }
        for light in lights.area {
            if let Some(sample) = area_representative_sample(geometry.position, frame.normal, light)
            {
                accumulated = add(
                    accumulated,
                    crate::evaluate_water_direct(lit_surface, frame, sample),
                );
            }
        }
        add(add(accumulated, indirect), emissive)
    };

    // Domain/features select implementation details inside the Lit response;
    // they never change program identity or create separate dispatch buckets.
    let color = match response_program {
        ProgramRef::Builtin(BuiltinProgram::Unlit) => evaluate_unlit_response(surface),
        ProgramRef::Builtin(BuiltinProgram::Npr) => shade_toon(),
        ProgramRef::Builtin(BuiltinProgram::Lit) => {
            if input.header.render_domain == RenderDomain::Hair as u32 {
                shade_hair()
            } else if input.header.feature_flags & MaterialFeatureFlags::WATER.0 != 0 {
                shade_water()
            } else {
                shade_principled()
            }
        }
        ProgramRef::Registered(id) => {
            return Err(ResolveError::RegisteredProgramEvaluatorRequired(id))
        }
    };

    Ok(ResolvedPixel {
        color,
        response_program,
        surface_flags: geometry.flags,
    })
}

fn direct_sample(light: DirectionalLight) -> DirectLightSample {
    DirectLightSample {
        direction: light.direction,
        illuminance: light.illuminance,
        visibility: light.visibility,
    }
}

/// Lambertian ambient approximation weighted by occlusion and metalness.
fn ambient_term(
    base_color: [f32; 3],
    ambient_occlusion: f32,
    ambient: [f32; 3],
    metallic: f32,
) -> [f32; 3] {
    let diffuse = 1.0 - metallic;
    [
        base_color[0] * ambient[0] * ambient_occlusion * diffuse,
        base_color[1] * ambient[1] * ambient_occlusion * diffuse,
        base_color[2] * ambient[2] * ambient_occlusion * diffuse,
    ]
}

fn add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn normalize_or(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let length_squared = value[0] * value[0] + value[1] * value[1] + value[2] * value[2];
    if length_squared > 1.0e-12 && length_squared.is_finite() {
        let inverse = length_squared.sqrt().recip();
        [value[0] * inverse, value[1] * inverse, value[2] * inverse]
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode_barycentrics;
    use prism_render_material::{
        fallback_material_header, BuiltinProgram, GpuMaterialHeader, MaterialRenderClass,
    };

    #[test]
    fn mixed_lobes_are_all_evaluated_without_changing_program_or_bucket() {
        use prism_render_material::ClosureKind;
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.6, 0.3, 0.15, 1.0],
            specular_roughness: 0.4,
            subsurface_weight: 0.45,
            subsurface_radius: 0.7,
            subsurface_color: [0.9, 0.4, 0.2, 0.0],
            coat_weight: 0.4,
            coat_roughness: 0.2,
            fuzz_weight: 0.35,
            fuzz_roughness: 0.6,
            fuzz_color: [0.2, 0.8, 0.5, 0.0],
            transmission_weight: 0.15,
            emission_color: [0.01, 0.02, 0.03, 0.0],
            emission_luminance: 2.0,
            ..Default::default()
        };
        let directional = [DirectionalLight {
            direction: [0.5, 0.1, 1.0],
            illuminance: [2.0, 3.0, 4.0],
            visibility: 0.8,
        }];
        let lights = LightingEnvironment {
            directional: &directional,
            ..Default::default()
        };
        let input = base_input(&primitives, &vertices, header, parameters);
        let actual = resolve_pixel(input, lights).unwrap();
        let geometry = reconstruct_surface(
            SurfaceReconstructionInput {
                primitive_id: 0,
                barycentrics: input.pixel.barycentrics(),
                geometry_generation: 9,
                expected_geometry_generation: 9,
            },
            &primitives,
            &vertices,
        )
        .unwrap();
        let frame = ShadingFrame {
            normal: geometry.normal,
            view: normalize_or(sub(input.view_position, geometry.position), geometry.normal),
            tangent: geometry.tangent,
            bitangent: geometry.bitangent,
        };
        let surface = surface_sample_from_parameters(&parameters);
        let expected =
            crate::evaluate_principled_direct(surface, frame, direct_sample(directional[0]));
        for (a, b) in actual.color.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }
        let key = crate::response_bucket_key_for_header(&header, None, u32::MAX).unwrap();
        for closure_mask in [
            0,
            1 << ClosureKind::Subsurface as u32,
            1 << ClosureKind::ClearCoat as u32,
            1 << ClosureKind::Sheen as u32,
            u32::MAX,
        ] {
            let mut input = input;
            input.header.closure_mask = closure_mask;
            assert_eq!(resolve_pixel(input, lights).unwrap(), actual);
            assert_eq!(
                crate::response_bucket_key_for_header(&input.header, None, u32::MAX).unwrap(),
                key
            );
        }
        // Ablate one authored lobe at a time while retaining every other lobe.
        for lobe in 0..4 {
            let mut input = input;
            match lobe {
                0 => input.parameters.subsurface_weight = 0.0,
                1 => input.parameters.coat_weight = 0.0,
                2 => input.parameters.fuzz_weight = 0.0,
                _ => input.parameters.transmission_weight = 0.0,
            }
            let ablated = resolve_pixel(input, lights).unwrap();
            assert_eq!(ablated.response_program, actual.response_program);
            assert!(
                ablated
                    .color
                    .iter()
                    .zip(actual.color)
                    .any(|(a, b)| (a - b).abs() > 1e-5),
                "lobe {lobe} disappeared from full evaluation"
            );
        }
    }

    #[test]
    fn domain_and_features_are_lit_internals_not_response_identities() {
        let (primitives, vertices) = unit_triangle();
        for (domain, flags) in [
            (RenderDomain::Hair, 0),
            (RenderDomain::Surface, MaterialFeatureFlags::WATER.0),
        ] {
            let mut header = principled_header();
            header.render_domain = domain as u32;
            header.feature_flags = flags;
            for program in [
                BuiltinProgram::Lit,
                BuiltinProgram::Npr,
                BuiltinProgram::Unlit,
            ] {
                let mut input = base_input(
                    &primitives,
                    &vertices,
                    header,
                    GpuSurfaceParameters::default(),
                );
                input.response_program = Some(ProgramRef::Builtin(program));
                let resolved = resolve_pixel(input, LightingEnvironment::default()).unwrap();
                assert_eq!(resolved.response_program, ProgramRef::Builtin(program));
                assert!(resolved.color.iter().all(|c| c.is_finite()));
            }
        }
    }

    #[test]
    fn registered_zero_executes_real_cpu_closure_with_verified_generation() {
        use crate::{
            response_output::ResponseOutput, CpuResponseContext, CpuResponseError,
            CpuResponseRegistry,
        };
        use core::cell::Cell;
        use prism_render_material::{ExecutionFamily, ResponseProgramIndex};
        let program = ProgramRef::Registered(ProgramId(0));
        let (tables, headers) = crate::classification::tests::execution_fixture(&[(
            program,
            ExecutionFamily::SplitResponse,
        )]);
        let calls = Cell::new(0);
        let evaluator = |context: CpuResponseContext<'_>| {
            calls.set(calls.get() + 1);
            assert_eq!(context.program_id, ProgramId(0));
            assert_eq!(context.execution_generation, 19);
            assert_eq!(context.binding.permutation_index.get(), 1);
            let mut direct = [0.0; 3];
            let mut transmission = [0.0; 3];
            for light in context.lighting.directional {
                let channels = crate::evaluate_principled_direct_channels(
                    *context.surface,
                    context.frame,
                    direct_sample(*light),
                );
                direct = add(direct, channels.direct);
                transmission = add(transmission, channels.transmission);
            }
            Ok(ResponseOutput {
                direct,
                transmission,
                emission: context.surface.emissive,
                alpha: 1.0,
                ..Default::default()
            })
        };
        let mut registry = CpuResponseRegistry::new(&tables, 19);
        let index = ResponseProgramIndex::from_raw(0, tables.programs()).unwrap();
        registry.register(index, &evaluator).unwrap();
        assert_eq!(
            registry.register(index, &evaluator),
            Err(CpuResponseError::DuplicateEvaluator(ProgramId(0)))
        );
        let (primitives, vertices) = unit_triangle();
        let parameters = GpuSurfaceParameters {
            base_color: [0.2, 0.5, 0.8, 1.0],
            transmission_weight: 0.4,
            emission_color: [0.1, 0.2, 0.3, 0.0],
            emission_luminance: 1.0,
            ..Default::default()
        };
        let input = base_input(&primitives, &vertices, headers[0], parameters);
        let light = [DirectionalLight {
            direction: [0.1, 0.0, 1.0],
            illuminance: [3.0; 3],
            visibility: 0.7,
        }];
        let lights = LightingEnvironment {
            directional: &light,
            ..Default::default()
        };
        let actual = resolve_pixel_with_cpu_responses(input, lights, &registry, 19).unwrap();
        assert_eq!(actual.response_program, program);
        assert_eq!(calls.get(), 1);
        // A real evaluator using the same BSDF agrees with Lit, not an id hash.
        let builtin = base_input(&primitives, &vertices, principled_header(), parameters);
        let expected = resolve_pixel(builtin, lights).unwrap();
        for (a, b) in actual.color.into_iter().zip(expected.color) {
            assert!((a - b).abs() < 1e-6);
        }
        assert_eq!(
            resolve_pixel_with_cpu_responses(input, lights, &registry, 20),
            Err(ResolveError::CpuResponse(
                CpuResponseError::StaleGeneration {
                    expected: 20,
                    actual: 19
                }
            ))
        );
        let mut mismatch = input;
        mismatch.response_program = Some(ProgramRef::Builtin(BuiltinProgram::Lit));
        assert_eq!(
            resolve_pixel_with_cpu_responses(mismatch, lights, &registry, 19),
            Err(ResolveError::CpuResponse(CpuResponseError::ProgramMismatch))
        );
        let mut stale = input;
        stale.header.generation += 1;
        assert_eq!(
            resolve_pixel_with_cpu_responses(stale, lights, &registry, 19),
            Err(ResolveError::StaleMaterial)
        );
        let mut stale_geometry = input;
        stale_geometry.expected_geometry_generation += 1;
        assert!(matches!(
            resolve_pixel_with_cpu_responses(stale_geometry, lights, &registry, 19),
            Err(ResolveError::Surface(_))
        ));
        let mut invalid = input;
        invalid.header.execution_permutation_low = 2;
        assert_eq!(
            resolve_pixel_with_cpu_responses(invalid, lights, &registry, 19),
            Err(ResolveError::Classification(
                ClassificationError::InvalidExecutionBinding
            ))
        );
        assert_eq!(
            calls.get(),
            1,
            "rejected inputs must never invoke user code"
        );
        let empty = CpuResponseRegistry::new(&tables, 19);
        assert_eq!(
            resolve_pixel_with_cpu_responses(input, lights, &empty, 19),
            Err(ResolveError::CpuResponse(
                CpuResponseError::MissingEvaluator(ProgramId(0))
            ))
        );
        let mut explicit = input;
        explicit.response_program = Some(program);
        assert_eq!(
            resolve_pixel(explicit, lights),
            Err(ResolveError::RegisteredProgramEvaluatorRequired(ProgramId(
                0
            )))
        );
    }

    #[test]
    fn cpu_evaluator_failure_and_invalid_outputs_are_hard_errors() {
        use crate::{
            response_output::ResponseOutput, CpuResponseContext, CpuResponseError,
            CpuResponseRegistry,
        };
        use prism_render_material::{ExecutionFamily, ResponseProgramIndex};
        let (tables, headers) = crate::classification::tests::execution_fixture(&[(
            ProgramRef::Registered(ProgramId(7)),
            ExecutionFamily::SplitResponse,
        )]);
        let (primitives, vertices) = unit_triangle();
        let input = base_input(
            &primitives,
            &vertices,
            headers[0],
            GpuSurfaceParameters::default(),
        );
        let index = ResponseProgramIndex::from_raw(0, tables.programs()).unwrap();
        let fail = |_: CpuResponseContext<'_>| Err(CpuResponseError::EvaluationFailed);
        let invalid = |_: CpuResponseContext<'_>| {
            Ok(ResponseOutput {
                direct: [f32::NAN; 3],
                alpha: 1.0,
                ..Default::default()
            })
        };
        let mut registry = CpuResponseRegistry::new(&tables, 1);
        registry.register(index, &fail).unwrap();
        assert_eq!(
            resolve_pixel_with_cpu_responses(input, LightingEnvironment::default(), &registry, 1),
            Err(ResolveError::CpuResponse(
                CpuResponseError::EvaluationFailed
            ))
        );
        let mut registry = CpuResponseRegistry::new(&tables, 1);
        registry.register(index, &invalid).unwrap();
        assert_eq!(
            resolve_pixel_with_cpu_responses(input, LightingEnvironment::default(), &registry, 1),
            Err(ResolveError::CpuResponse(CpuResponseError::InvalidOutput))
        );
    }

    /// The `OpenPBR` thin-film lobe must reach the Airy BSDF: the ABI carries the
    /// film in micrometres while shading evaluates nanometres, and weight 0 stays
    /// inert.
    #[test]
    fn thin_film_lobe_maps_into_the_airy_shade_time_fields() {
        let inert = surface_sample_from_parameters(&GpuSurfaceParameters::default());
        assert_eq!(inert.iridescence, 0.0);

        let parameters = GpuSurfaceParameters {
            thin_film_weight: 0.8,
            thin_film_thickness: 0.35,
            thin_film_ior: 1.55,
            ..Default::default()
        };
        let sample = surface_sample_from_parameters(&parameters);
        assert_eq!(sample.iridescence, 0.8);
        assert!((sample.iridescence_thickness_nm - 350.0).abs() < 1.0e-3);
        assert_eq!(sample.iridescence_ior, 1.55);
    }

    #[test]
    fn per_material_stylized_modifiers_scale_only_their_declared_lobes() {
        let base = StylizedParams {
            ramp_softness: 0.2,
            specular_intensity: 0.8,
            rim_intensity: 0.6,
            ..StylizedParams::with_bands(4)
        };
        let parameters = GpuSurfaceParameters {
            npr_stylized_ramp_softness: 1.5,
            npr_stylized_specular_scale: 0.25,
            npr_stylized_rim_scale: 2.0,
            ..Default::default()
        };
        let actual = stylized_params_for_material(base, &parameters);
        assert_eq!(actual.ramp_softness, 0.3);
        assert_eq!(actual.specular_intensity, 0.2);
        assert_eq!(actual.rim_intensity, 1.2);
        assert_eq!(actual.bands, base.bands);
        assert_eq!(actual.shadow_threshold, base.shadow_threshold);
    }

    /// `OpenPBR` emission is `emission_color * emission_luminance`, and the
    /// geometry group's opacity reaches the sample the blend path reads.
    #[test]
    fn emission_luminance_and_geometry_opacity_reach_the_sample() {
        let parameters = GpuSurfaceParameters {
            emission_color: [1.0, 0.5, 0.25, 1.0],
            emission_luminance: 4.0,
            geometry_opacity: 0.4,
            ..Default::default()
        };
        let sample = surface_sample_from_parameters(&parameters);
        assert_eq!(sample.emissive, [4.0, 2.0, 1.0]);
        assert_eq!(sample.geometry_opacity, 0.4);
    }

    /// The *resolved pixel* — not just the intermediate sample — must carry
    /// `emission_color * emission_luminance`. This pins the CPU golden to the
    /// WESL twin (`shading_resolve.wesl`:
    /// `surface.emissive = sampled.emissive * parameters.emission_luminance`),
    /// which the pre-P1-f2 default (`emission_luminance == 1`) could not
    /// distinguish from a plain `sampled.emissive`.
    #[test]
    fn resolved_pixel_scales_emission_by_luminance() {
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            emission_color: [1.0, 0.5, 0.25, 1.0],
            emission_luminance: 4.0,
            ..Default::default()
        };
        let dark = LightingEnvironment {
            directional: &[],
            punctual: &[],
            image_based: None,
            ambient: [0.0; 3],
            stylized: StylizedParams::with_bands(4),
            area: &[],
            ltc_lut: None,
        };
        let resolved = resolve_pixel(base_input(&primitives, &vertices, header, parameters), dark)
            .unwrap()
            .color;
        for (channel, want) in [4.0_f32, 2.0, 1.0].iter().enumerate() {
            assert!(
                (resolved[channel] - want).abs() < 1.0e-6,
                "channel {channel}: {} vs {want}",
                resolved[channel]
            );
        }
    }

    fn unit_triangle() -> ([GpuShadingPrimitive; 1], [GpuShadingVertex; 3]) {
        let vertex = |position: [f32; 3], uv: [f32; 2]| GpuShadingVertex {
            position,
            _position_padding: 0.0,
            normal: [0.0, 0.0, 1.0],
            _normal_padding: 0.0,
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv,
            flags: 0,
            _padding: 0,
        };
        (
            [GpuShadingPrimitive {
                indices: [0, 1, 2],
                flags: 0,
            }],
            [
                vertex([0.0, 0.0, 0.0], [0.0, 0.0]),
                vertex([1.0, 0.0, 0.0], [1.0, 0.0]),
                vertex([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
        )
    }

    fn pixel(material_generation: u32, barycentrics: [f32; 3]) -> VisibilityPixel {
        VisibilityPixel {
            scene_index: 3,
            scene_generation: 1,
            primitive_id: 0,
            geometry_lod_or_cluster: 0,
            material_index: 1,
            material_generation,
            barycentrics_unorm16: encode_barycentrics(barycentrics).unwrap(),
            coverage_and_flags: 255,
        }
    }

    fn principled_header() -> GpuMaterialHeader {
        let mut header = fallback_material_header(1);
        header.generation = 4;
        header.is_active = 1;
        header.render_class = MaterialRenderClass::Opaque as u32;
        header
    }

    fn base_input<'a>(
        primitives: &'a [GpuShadingPrimitive],
        vertices: &'a [GpuShadingVertex],
        header: GpuMaterialHeader,
        parameters: GpuSurfaceParameters,
    ) -> ResolveInput<'a> {
        ResolveInput {
            pixel: pixel(header.generation, [0.2, 0.3, 0.5]),
            primitives,
            vertices,
            geometry_generation: 9,
            expected_geometry_generation: 9,
            header,
            response_program: None,
            parameters,
            textures: &[],
            view_position: [0.0, 0.0, 4.0],
            screen_space_ao: 1.0,
            uv_footprint_area: 0.0,
            lobe_sampling: crate::lobe_sampling::LobeSamplingSettings::default(),
            measured_brdf: None,
            world_from_local: IDENTITY_WORLD_FROM_LOCAL,
        }
    }

    #[test]
    fn single_lobe_sampling_converges_to_the_full_evaluation_under_taa() {
        // §17.4 (P3-e) end-to-end gate. Both expensive lobes live: glint (a
        // mixture, amortised by drawing its state) and the measured table (an
        // additive term). On a low tier the pixel samples both instead of
        // evaluating them exactly; averaging over frames — what TAA does to a
        // fixed pixel — must converge to the full-quality image, i.e. the
        // estimator is unbiased and its variance is what TAA is for.
        let (primitives, vertices) = unit_triangle();
        let table = crate::measured_brdf::MeasuredBrdf::from_analytic(
            crate::measured_brdf::MeasuredBrdfDims::MERL,
            crate::measured_brdf::SyntheticBrdfParams::default(),
        );
        let parameters = GpuSurfaceParameters {
            base_color: [0.5, 0.45, 0.4, 1.0],
            specular_roughness: 0.4,
            glint_weight: 0.35,
            glint_roughness: 0.15,
            glint_density: 400.0,
            glint_bin_half_width: 0.05,
            measured_weight: 0.6,
            measured_phi_d: crate::measured_brdf::MB_DEFAULT_PHI_D as f32,
            measured_scale: 1.0,
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [10.0; 3],
            visibility: 1.0,
        };
        let resolve = |sampling: crate::lobe_sampling::LobeSamplingSettings, footprint: f32| {
            let mut input = base_input(&primitives, &vertices, principled_header(), parameters);
            input.measured_brdf = Some(&table);
            input.uv_footprint_area = footprint;
            input.lobe_sampling = sampling;
            resolve_pixel(
                input,
                LightingEnvironment {
                    directional: &[light],
                    punctual: &[],
                    image_based: None,
                    ambient: [5.0; 3],
                    stylized: StylizedParams::with_bands(4),
                    area: &[],
                    ltc_lut: None,
                },
            )
            .unwrap()
            .color
        };

        let pixel = [37u32, 19u32];
        let footprint = 1.0e-3;
        let full = resolve(
            crate::lobe_sampling::LobeSamplingSettings {
                policy: crate::LobeSamplingPolicy::for_quality(crate::ShadingQuality::High),
                frame_index: 0,
                pixel,
            },
            footprint,
        );

        // Low tier: one stochastic representative.
        let policy = crate::LobeSamplingPolicy::for_quality(crate::ShadingQuality::Low);
        assert_eq!(policy.mode(), crate::LobeSamplingMode::Stochastic);
        let frames = 512u32;
        let mut sum = [0.0f32; 3];
        let mut differing = 0usize;
        for frame in 0..frames {
            let value = resolve(
                crate::lobe_sampling::LobeSamplingSettings {
                    policy,
                    frame_index: frame,
                    pixel,
                },
                footprint,
            );
            if (0..3).any(|c| (value[c] - full[c]).abs() > 1.0e-5) {
                differing += 1;
            }
            for channel in 0..3 {
                sum[channel] += value[channel];
            }
        }
        assert!(
            differing > frames as usize / 2,
            "the amortised path must actually differ per frame ({differing}/{frames})"
        );
        for channel in 0..3 {
            let mean = sum[channel] / frames as f32;
            let tolerance = 0.12 * full[channel].abs().max(1.0);
            assert!(
                (mean - full[channel]).abs() <= tolerance,
                "channel {channel}: TAA mean {mean} vs full {}",
                full[channel]
            );
        }
    }

    #[test]
    fn a_bound_measured_table_reaches_the_resolved_pixel() {
        let (primitives, vertices) = unit_triangle();
        let parameters = GpuSurfaceParameters {
            base_color: [0.4, 0.4, 0.4, 1.0],
            specular_roughness: 0.5,
            measured_weight: 1.0,
            measured_phi_d: crate::measured_brdf::MB_DEFAULT_PHI_D as f32,
            measured_scale: 1.0,
            ..Default::default()
        };
        let table = crate::measured_brdf::MeasuredBrdf::from_analytic(
            crate::measured_brdf::MeasuredBrdfDims::MERL,
            crate::measured_brdf::SyntheticBrdfParams::default(),
        );
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [10.0; 3],
            visibility: 1.0,
        };
        let resolve = |measured: Option<&crate::measured_brdf::MeasuredBrdf>| {
            let mut input = base_input(&primitives, &vertices, principled_header(), parameters);
            input.measured_brdf = measured;
            resolve_pixel(
                input,
                LightingEnvironment {
                    directional: &[light],
                    punctual: &[],
                    image_based: None,
                    ambient: [5.0; 3],
                    stylized: StylizedParams::with_bands(4),
                    area: &[],
                    ltc_lut: None,
                },
            )
            .unwrap()
            .color
        };

        // §17.6 wiring gate: a *bound* table adds the measured term, and the
        // lobe is additive — never negative, never NaN.
        let unbound = resolve(None);
        let bound = resolve(Some(&table));
        assert!(
            bound.iter().zip(&unbound).all(|(a, b)| a > b),
            "bound {bound:?} vs unbound {unbound:?}"
        );
        for value in bound.iter() {
            assert!(value.is_finite() && *value >= 0.0, "{value}");
        }

        // An authored weight of 0 keeps the analytic path bit-for-bit: the table
        // is bound and ignored, exactly like a material that never authors it.
        let mut inert_parameters = parameters;
        inert_parameters.measured_weight = 0.0;
        let mut input = base_input(
            &primitives,
            &vertices,
            principled_header(),
            inert_parameters,
        );
        input.measured_brdf = Some(&table);
        let inert = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [5.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        assert_eq!(inert, unbound);
    }

    #[test]
    fn runtime_dynamic_channels_reach_the_resolved_pixel() {
        let (primitives, vertices) = unit_triangle();
        let parameters = GpuSurfaceParameters {
            base_color: [0.6, 0.5, 0.4, 1.0],
            specular_roughness: 0.5,
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [10.0; 3],
            visibility: 1.0,
        };
        let resolve = |header: GpuMaterialHeader| {
            resolve_pixel(
                base_input(&primitives, &vertices, header, parameters),
                LightingEnvironment {
                    directional: &[light],
                    punctual: &[],
                    image_based: None,
                    ambient: [5.0; 3],
                    stylized: StylizedParams::with_bands(4),
                    area: &[],
                    ltc_lut: None,
                },
            )
            .unwrap()
            .color
        };

        // All-zero dynamic words are a bit-for-bit identity: a header that never
        // drives a channel is exactly the pre-§17.1 header.
        let inert = resolve(principled_header());
        assert_eq!(resolve(principled_header()), inert);

        // Wetness darkens the base and tightens the highlight, so the resolved
        // radiance must move — this is the wiring gate, not the modulation unit
        // test: it proves the header words reach the shaded pixel.
        let mut wet_header = principled_header();
        wet_header.dynamic_wetness = 1.0_f32.to_bits();
        let wet = resolve(wet_header);
        assert!(
            wet.iter().zip(&inert).all(|(a, b)| a < b),
            "wet {wet:?} vs dry {inert:?}"
        );

        // Snow whitens and roughens: brighter than inert, and a different
        // response again than wetness.
        let mut snow_header = principled_header();
        snow_header.dynamic_snow = 1.0_f32.to_bits();
        let snow = resolve(snow_header);
        assert!(
            snow.iter().zip(&inert).all(|(a, b)| a > b),
            "snow {snow:?} vs bare {inert:?}"
        );

        // Dissolve cuts coverage against the *procedural* mask, and lights its
        // cut line with the material's own emission — so gate it on an emissive
        // material, at the pixel's actual cell. The barycentrics [0.2, 0.3, 0.5]
        // over the unit triangle's UVs interpolate to cell [0.3, 0.5].
        let emissive_parameters = GpuSurfaceParameters {
            emission_color: [1.0, 1.0, 1.0, 1.0],
            emission_luminance: 1.0,
            ..parameters
        };
        let resolve_emissive = |header: GpuMaterialHeader| {
            resolve_pixel(
                base_input(&primitives, &vertices, header, emissive_parameters),
                LightingEnvironment {
                    directional: &[light],
                    punctual: &[],
                    image_based: None,
                    ambient: [5.0; 3],
                    stylized: StylizedParams::with_bands(4),
                    area: &[],
                    ltc_lut: None,
                },
            )
            .unwrap()
            .color
        };
        // Reconstruct the pixel exactly as the resolve does, so the mask is
        // taken from the cell the shader would use rather than a hand-computed
        // guess at the barycentric interpolation.
        let decoded = pixel(principled_header().generation, [0.2, 0.3, 0.5]).barycentrics();
        let geometry = crate::reconstruct_surface(
            SurfaceReconstructionInput {
                primitive_id: 0,
                barycentrics: decoded,
                geometry_generation: 9,
                expected_geometry_generation: 9,
            },
            &primitives,
            &vertices,
        )
        .unwrap();
        let mask = crate::dynamic::dissolve_mask(geometry.uv);
        let intact_emissive = resolve_emissive(principled_header());
        let mut dissolve_header = principled_header();
        // Sit the pixel on the cut line: coverage 0.5 is where the rim peaks.
        dissolve_header.dynamic_dissolve =
            (mask - 0.5 * crate::dynamic::DISSOLVE_EDGE_WIDTH).to_bits();
        let rimmed = resolve_emissive(dissolve_header);
        assert!(
            rimmed.iter().zip(&intact_emissive).all(|(a, b)| a > b),
            "the cut line must glow: rimmed {rimmed:?} vs intact {intact_emissive:?} (uv {:?} mask {mask})",
            geometry.uv
        );

        // Past the cut, the pixel is gone: coverage 0 kills the rim again.
        let mut gone_header = principled_header();
        gone_header.dynamic_dissolve = (mask + 0.5 * crate::dynamic::DISSOLVE_EDGE_WIDTH).to_bits();
        let gone = resolve_emissive(gone_header);
        assert!(
            gone.iter().zip(&intact_emissive).all(|(a, b)| a <= b),
            "a fully cut pixel must not glow: {gone:?} vs {intact_emissive:?}"
        );
    }

    #[test]
    fn evaluate_unlit_response_matches_resolve_and_bypasses_lighting() {
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.2, 0.4, 0.6, 1.0],
            emission_color: [0.1, 0.0, 0.0, 0.0],
            // `OpenPBR` emission radiance is `emission_color * emission_luminance`,
            // and the specification default luminance is 0 (no emission).
            emission_luminance: 1.0,
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [10.0; 3],
            visibility: 1.0,
        };
        let mut input = base_input(&primitives, &vertices, header, parameters);
        input.response_program = Some(ProgramRef::Builtin(BuiltinProgram::Unlit));
        let resolved = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [5.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap();
        assert_eq!(
            resolved.response_program,
            ProgramRef::Builtin(BuiltinProgram::Unlit)
        );
        assert_eq!(
            evaluate_unlit_response(surface_sample_from_parameters(&parameters)),
            resolved.color
        );
        assert_eq!(resolved.color, [0.3, 0.4, 0.6]);
    }

    #[test]
    fn principled_adds_emissive_exactly_once_across_lights() {
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.5, 0.5, 0.5, 1.0],
            emission_color: [2.0, 2.0, 2.0, 0.0],
            emission_luminance: 1.0,
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [3.0; 3],
            visibility: 1.0,
        };
        let one = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        let two = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[light, light],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        // Doubling identical lights doubles only the lit term; emissive (2.0)
        // is added once, so the delta equals a single light's lit contribution.
        for channel in 0..3 {
            let lit_once = one[channel] - 2.0;
            let lit_twice = two[channel] - 2.0;
            assert!(
                (lit_twice - 2.0 * lit_once).abs() < 1.0e-4,
                "channel {channel}"
            );
            assert!(lit_once > 0.0, "expected positive direct lighting");
        }
    }

    #[test]
    fn rejects_stale_material_and_invalid_pixels() {
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let mut stale = base_input(
            &primitives,
            &vertices,
            header,
            GpuSurfaceParameters::default(),
        );
        stale.pixel.material_generation = header.generation + 1;
        assert_eq!(
            resolve_pixel(stale, LightingEnvironment::default()),
            Err(ResolveError::StaleMaterial)
        );

        let mut invalid = base_input(
            &primitives,
            &vertices,
            header,
            GpuSurfaceParameters::default(),
        );
        invalid.pixel = VisibilityPixel::INVALID;
        assert_eq!(
            resolve_pixel(invalid, LightingEnvironment::default()),
            Err(ResolveError::InvalidPixel)
        );
    }

    #[test]
    fn npr_uses_quantized_toon_response() {
        let (primitives, vertices) = unit_triangle();
        let mut header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [1.0, 1.0, 1.0, 1.0],
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [1.0; 3],
            visibility: 1.0,
        };
        let mut input = base_input(&primitives, &vertices, header, parameters);
        input.response_program = Some(ProgramRef::Builtin(BuiltinProgram::Npr));
        let resolved = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap();
        assert_eq!(
            resolved.response_program,
            ProgramRef::Builtin(BuiltinProgram::Npr)
        );
        // Facing light with 4 bands snaps N.L (=1.0) to the top band -> 1.0.
        for channel in 0..3 {
            assert!((resolved.color[channel] - 1.0).abs() < 1.0e-4);
        }
    }

    #[test]
    fn punctual_point_light_illuminates_and_respects_range() {
        use crate::PunctualLight;
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.8, 0.8, 1.0],
            specular_roughness: 0.6,
            ..Default::default()
        };
        // The unit triangle sits on the z=0 plane; place the light above it so
        // it faces the reconstructed geometry normal.
        let lit = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[],
                punctual: &[PunctualLight::point([0.25, 0.25, 1.0], [5.0; 3], 0.0)],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap();
        assert!(lit.color.iter().all(|c| c.is_finite() && *c >= 0.0));
        assert!(
            lit.color.iter().any(|c| *c > 0.0),
            "point light must add energy"
        );

        // A light whose range window closes before it reaches the surface adds
        // nothing, so the resolved pixel collapses to the (zero) ambient term.
        let dark = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[],
                punctual: &[PunctualLight::point([0.25, 0.25, 10.0], [5.0; 3], 1.0)],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap();
        assert_eq!(dark.color, [0.0; 3]);
    }

    #[test]
    fn image_based_light_replaces_ambient_for_indirect_term() {
        use crate::{ImageBasedLight, SphericalHarmonicsL2};
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.8, 0.8, 1.0],
            base_metalness: 0.0,
            specular_roughness: 1.0,
            ambient_occlusion: 1.0,
            ..Default::default()
        };
        // No direct lights: the resolved color is purely the indirect term, so a
        // constant environment probe must brighten the surface above the unlit
        // (zero-ambient, no-probe) baseline.
        let dark = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment::default(),
        )
        .unwrap();
        assert_eq!(dark.color, [0.0; 3]);

        let probe = ImageBasedLight::new(SphericalHarmonicsL2::from_constant([0.5; 3]));
        let lit = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[],
                punctual: &[],
                image_based: Some(probe),
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap();
        assert!(lit.color.iter().all(|c| c.is_finite() && *c > 0.0));
        // A grey albedo under a 0.5 constant environment lands near albedo*env.
        for channel in 0..3 {
            assert!(
                (0.3..0.5).contains(&lit.color[channel]),
                "channel {channel} = {}",
                lit.color[channel]
            );
        }
    }

    #[test]
    fn base_color_texture_srgb_decodes_and_modulates_unlit_output() {
        use crate::{srgb_channel_to_linear, SEMANTIC_BASE_COLOR};
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.2, 0.4, 0.6, 1.0],
            emission_color: [0.1, 0.0, 0.0, 0.0],
            emission_luminance: 1.0,
            ..Default::default()
        };
        // A mid-grey sRGB base-color texel decodes to linear ~0.214 and scales
        // the authored factor; the unlit path then adds emissive exactly once.
        let textures = [SampledTextureBinding {
            semantic: SEMANTIC_BASE_COLOR,
            texel: [0.5, 0.5, 0.5, 1.0],
            normal_map_forward_texels: None,
        }];
        let input = ResolveInput {
            textures: &textures,
            response_program: Some(ProgramRef::Builtin(BuiltinProgram::Unlit)),
            ..base_input(&primitives, &vertices, header, parameters)
        };
        let resolved = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap();
        let decoded = srgb_channel_to_linear(0.5);
        let expected = [0.2 * decoded + 0.1, 0.4 * decoded, 0.6 * decoded];
        for (c, &want) in expected.iter().enumerate().take(3) {
            assert!(
                (resolved.color[c] - want).abs() < 1.0e-6,
                "channel {c}: {} vs {want}",
                resolved.color[c]
            );
        }
    }

    #[test]
    fn normal_map_reorients_shading_normal_and_changes_lit_output() {
        use crate::SEMANTIC_NORMAL;
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.8, 0.8, 1.0],
            base_metalness: 0.0,
            specular_roughness: 0.5,
            ..Default::default()
        };
        // Offset the light from the geometric normal so a tilt in the shading
        // normal moves N.L (and therefore the lit response). The direction is
        // already unit length (0.6^2 + 0.8^2 == 1).
        let light = DirectionalLight {
            direction: [0.6, 0.0, 0.8],
            illuminance: [4.0; 3],
            visibility: 1.0,
        };
        let flat = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        // Tangent-space normal tilted toward +X (world +X here) via the R > 0.5
        // channel; the resolve must rotate it into world space and shift N.L.
        let textures = [SampledTextureBinding {
            semantic: SEMANTIC_NORMAL,
            texel: [0.9, 0.5, 0.85, 1.0],
            normal_map_forward_texels: None,
        }];
        let input = ResolveInput {
            textures: &textures,
            ..base_input(&primitives, &vertices, header, parameters)
        };
        let mut input = input;
        input.response_program = Some(ProgramRef::Builtin(BuiltinProgram::Unlit));
        let tilted = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        assert!(
            tilted.iter().zip(flat).any(|(a, b)| (a - b).abs() > 1.0e-4),
            "normal map must change the lit output: {tilted:?} vs {flat:?}"
        );
        assert!(tilted.iter().all(|c| c.is_finite() && *c >= 0.0));
    }

    #[test]
    fn normal_map_variance_requires_a_valid_same_record_footprint() {
        let basis = TangentBasis {
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
            degenerate: false,
        };
        let geometric = [0.0, 0.0, 1.0];
        let no_footprint = [SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: None,
        }];
        assert_eq!(
            normal_map_variance(&no_footprint, 1.0, basis, geometric, geometric, None),
            0.0
        );

        let flat = [SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: Some([[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 1.0, 1.0]]),
        }];
        assert_eq!(
            normal_map_variance(&flat, 1.0, basis, geometric, geometric, None),
            0.0
        );

        let varying = [SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: Some([[1.0, 0.5, 1.0, 1.0], [0.5, 1.0, 1.0, 1.0]]),
        }];
        let center = geometric;
        let dx = apply_tangent_space_normal(
            basis,
            geometric,
            decode_tangent_normal([1.0, 0.5, 1.0], 1.0),
        );
        let dy = apply_tangent_space_normal(
            basis,
            geometric,
            decode_tangent_normal([0.5, 1.0, 1.0], 1.0),
        );
        let expected = screen_space_variance(
            prism_math::Vec3::from_array(sub(dx, center)),
            prism_math::Vec3::from_array(sub(dy, center)),
            DEFAULT_SIGMA2,
        );
        let actual = normal_map_variance(&varying, 1.0, basis, geometric, center, None);
        assert!(actual.is_finite() && actual > 0.0);
        assert!((actual - expected).abs() <= 1.0e-7);

        let malformed = [SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: Some([[f32::NAN, 0.5, 1.0, 1.0], [0.5, 1.0, 1.0, 1.0]]),
        }];
        assert_eq!(
            normal_map_variance(&malformed, 1.0, basis, geometric, center, None),
            0.0
        );
    }

    #[test]
    fn offline_normal_variance_only_fills_missing_or_invalid_footprints() {
        let basis = TangentBasis {
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
            degenerate: false,
        };
        let geometric = [0.0, 0.0, 1.0];
        let offline = OfflineNormalVariance::new(0, 0.02).unwrap();
        let sample = SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 0.9],
            normal_map_forward_texels: None,
        };
        let variance = |binding| {
            normal_map_variance(&[binding], 1.0, basis, geometric, geometric, Some(offline))
        };
        assert_eq!(variance(sample), 0.02);
        assert_eq!(
            normal_map_variance(&[sample], 1.0, basis, geometric, geometric, None),
            0.0,
            "normal alpha is not an implicit variance input"
        );
        let flat = SampledTextureBinding {
            normal_map_forward_texels: Some([sample.texel; 2]),
            ..sample
        };
        assert_eq!(variance(flat), 0.0, "valid zero must not select fallback");
        let varying = SampledTextureBinding {
            normal_map_forward_texels: Some([[0.6, 0.5, 1.0, 1.0], [0.5, 0.6, 1.0, 1.0]]),
            ..sample
        };
        let expected = normal_map_variance(&[varying], 1.0, basis, geometric, geometric, None);
        assert!(expected > 0.0);
        assert_eq!(variance(varying), expected, "estimates must not be added");
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let malformed = SampledTextureBinding {
                normal_map_forward_texels: Some([[invalid, 0.5, 1.0, 1.0], sample.texel]),
                ..sample
            };
            assert_eq!(variance(malformed), 0.02);
            let invalid_center = SampledTextureBinding {
                texel: [invalid, 0.5, 1.0, 1.0],
                ..sample
            };
            assert_eq!(variance(invalid_center), 0.0);
        }
        assert_eq!(
            normal_map_variance(
                &[sample],
                f32::NAN,
                basis,
                geometric,
                geometric,
                Some(offline)
            ),
            0.0
        );
    }

    #[test]
    fn offline_normal_variance_is_tied_to_the_last_normal_record() {
        let basis = TangentBasis {
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
            degenerate: false,
        };
        let geometric = [0.0, 0.0, 1.0];
        let normal = SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: None,
        };
        let base_color = SampledTextureBinding {
            semantic: crate::SEMANTIC_BASE_COLOR,
            ..normal
        };
        let textures = [normal, base_color, normal];
        for (index, expected) in [(0, 0.0), (1, 0.0), (2, 0.02), (3, 0.0), (usize::MAX, 0.0)] {
            let offline = OfflineNormalVariance::new(index, 0.02).unwrap();
            assert_eq!(
                normal_map_variance(&textures, 1.0, basis, geometric, geometric, Some(offline)),
                expected,
                "binding {index}"
            );
        }
        let offline = OfflineNormalVariance::new(0, 0.02);
        for textures in [&[][..], &[base_color][..]] {
            assert_eq!(
                normal_map_variance(textures, 1.0, basis, geometric, geometric, offline),
                0.0
            );
        }
    }

    #[test]
    fn offline_normal_variance_tagged_texture_uses_last_record_and_valid_footprint() {
        use crate::gi::specular_aa::normal_variance::{
            bake_normal_variance_texel, SEMANTIC_NORMAL_VARIANCE,
        };
        let basis = TangentBasis {
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
            degenerate: false,
        };
        let geometric = [0.0, 0.0, 1.0];
        let tagged = SampledTextureBinding {
            semantic: SEMANTIC_NORMAL_VARIANCE,
            texel: bake_normal_variance_texel(
                [0.5, 0.5, 1.0],
                &[[0.6, 0.5, 1.0], [0.4, 0.5, 1.0]],
                1.0,
            )
            .unwrap(),
            normal_map_forward_texels: None,
        };
        let ordinary = SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            ..tagged
        };
        let variance = |bindings: &[SampledTextureBinding]| {
            normal_map_variance(bindings, 1.0, basis, geometric, geometric, None)
        };
        assert!(tagged.texel[3] > 0.0);
        assert_eq!(variance(&[tagged]), tagged.texel[3]);
        assert_eq!(variance(&[ordinary, tagged]), tagged.texel[3]);
        assert_eq!(variance(&[tagged, ordinary]), 0.0);
        assert_eq!(
            variance(&[SampledTextureBinding {
                normal_map_forward_texels: Some([tagged.texel; 2]),
                ..tagged
            }]),
            0.0,
            "a valid flat footprint must override offline variance"
        );
        assert_eq!(
            variance(&[SampledTextureBinding {
                normal_map_forward_texels: Some([[f32::NAN; 4], tagged.texel]),
                ..tagged
            }]),
            tagged.texel[3]
        );
        for invalid in [-0.02, f32::NAN, f32::INFINITY] {
            assert_eq!(
                variance(&[SampledTextureBinding {
                    texel: [0.5, 0.5, 1.0, invalid],
                    ..tagged
                }]),
                0.0
            );
        }
        assert_eq!(
            variance(&[SampledTextureBinding {
                texel: [f32::NAN, 0.5, 1.0, 0.02],
                ..tagged
            }]),
            0.0
        );
        // Self-describing texture input wins over an unrelated legacy sidecar.
        assert_eq!(
            normal_map_variance(
                &[tagged],
                1.0,
                basis,
                geometric,
                geometric,
                OfflineNormalVariance::new(0, 0.07)
            ),
            tagged.texel[3]
        );
    }

    #[test]
    fn offline_normal_variance_changes_real_lit_bsdf_with_correct_units() {
        let (primitives, vertices) = unit_triangle();
        let textures = [SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: None,
        }];
        let input = ResolveInput {
            textures: &textures,
            response_program: Some(ProgramRef::Builtin(BuiltinProgram::Lit)),
            ..base_input(
                &primitives,
                &vertices,
                principled_header(),
                GpuSurfaceParameters {
                    specular_roughness: 0.1,
                    base_metalness: 1.0,
                    ..Default::default()
                },
            )
        };
        let directional = [DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [1.0; 3],
            visibility: 1.0,
        }];
        let lights = LightingEnvironment {
            directional: &directional,
            ..Default::default()
        };
        let baseline = resolve_pixel(input, lights).unwrap();
        let zero = OfflineNormalVariance::new(0, 0.0).unwrap();
        assert_eq!(
            input
                .resolve_with_offline_normal_variance(lights, zero)
                .unwrap(),
            baseline
        );
        let offline = OfflineNormalVariance::new(0, 0.02).unwrap();
        let filtered = input
            .resolve_with_offline_normal_variance(lights, offline)
            .unwrap();
        let tagged = [SampledTextureBinding {
            semantic: crate::gi::specular_aa::normal_variance::SEMANTIC_NORMAL_VARIANCE,
            texel: [0.5, 0.5, 1.0, 0.02],
            normal_map_forward_texels: None,
        }];
        assert_eq!(
            resolve_pixel(
                ResolveInput {
                    textures: &tagged,
                    ..input
                },
                lights
            )
            .unwrap(),
            filtered,
            "ordinary production resolve must consume tagged input without a sidecar API"
        );
        assert_eq!(filtered.response_program, baseline.response_program);
        assert_eq!(filtered.surface_flags, baseline.surface_flags);
        assert!(filtered.color.iter().all(|c| c.is_finite() && *c >= 0.0));
        assert!(filtered
            .color
            .iter()
            .zip(baseline.color)
            .any(|(a, b)| (a - b).abs() > 1e-4));
        // Bypass the resolver's fallback selection and feed the BSDF the
        // known σ² directly. Changing authored roughness is not an equivalent
        // oracle: the albedo/energy-compensation LUTs also consume that value.
        let geometry = reconstruct_surface(
            SurfaceReconstructionInput {
                primitive_id: input.pixel.primitive_id,
                barycentrics: input.pixel.barycentrics(),
                geometry_generation: input.geometry_generation,
                expected_geometry_generation: input.expected_geometry_generation,
            },
            &primitives,
            &vertices,
        )
        .unwrap();
        let frame = ShadingFrame {
            normal: geometry.normal,
            view: normalize_or(sub(input.view_position, geometry.position), geometry.normal),
            tangent: geometry.tangent,
            bitangent: geometry.bitangent,
        };
        let surface = SurfaceSample {
            normal_variance: 0.02,
            ..surface_sample_from_parameters(&input.parameters)
        };
        let expected =
            crate::evaluate_principled_direct(surface, frame, direct_sample(directional[0]));
        for (a, b) in filtered.color.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        let mut stale = input;
        stale.header.generation += 1;
        assert_eq!(
            stale.resolve_with_offline_normal_variance(lights, offline),
            Err(ResolveError::StaleMaterial)
        );
    }

    #[test]
    fn offline_normal_variance_reaches_registered_response_after_generation_check() {
        use crate::{
            response_output::ResponseOutput, CpuResponseContext, CpuResponseError,
            CpuResponseRegistry,
        };
        use core::cell::Cell;
        use prism_render_material::{ExecutionFamily, ResponseProgramIndex};
        let (tables, headers) = crate::classification::tests::execution_fixture(&[(
            ProgramRef::Registered(ProgramId(0)),
            ExecutionFamily::SplitResponse,
        )]);
        let observed = Cell::new(None);
        let evaluator = |context: CpuResponseContext<'_>| {
            observed.set(Some(context.surface.normal_variance));
            Ok(ResponseOutput {
                alpha: 1.0,
                ..Default::default()
            })
        };
        let mut registry = CpuResponseRegistry::new(&tables, 19);
        let index = ResponseProgramIndex::from_raw(0, tables.programs()).unwrap();
        registry.register(index, &evaluator).unwrap();
        let (primitives, vertices) = unit_triangle();
        let textures = [SampledTextureBinding {
            semantic: crate::SEMANTIC_NORMAL,
            texel: [0.5, 0.5, 1.0, 1.0],
            normal_map_forward_texels: None,
        }];
        let input = ResolveInput {
            textures: &textures,
            ..base_input(
                &primitives,
                &vertices,
                headers[0],
                GpuSurfaceParameters::default(),
            )
        };
        let lights = LightingEnvironment::default();
        let offline = OfflineNormalVariance::new(0, 0.02).unwrap();
        assert_eq!(
            input.resolve_with_cpu_responses_and_offline_normal_variance(
                lights, &registry, 20, offline
            ),
            Err(ResolveError::CpuResponse(
                CpuResponseError::StaleGeneration {
                    expected: 20,
                    actual: 19
                }
            ))
        );
        assert_eq!(
            observed.get(),
            None,
            "stale input must not invoke host code"
        );
        input
            .resolve_with_cpu_responses_and_offline_normal_variance(lights, &registry, 19, offline)
            .unwrap();
        assert_eq!(observed.get(), Some(0.02));
        resolve_pixel_with_cpu_responses(input, lights, &registry, 19).unwrap();
        assert_eq!(observed.get(), Some(0.0));
    }

    #[test]
    fn metallic_roughness_texture_modulates_via_gltf_bg_channels() {
        use crate::SEMANTIC_METALLIC_ROUGHNESS;
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.8, 0.8, 1.0],
            base_metalness: 1.0,
            specular_roughness: 1.0,
            ..Default::default()
        };
        let untextured = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[DirectionalLight {
                    direction: [0.0, 0.0, 1.0],
                    illuminance: [4.0; 3],
                    visibility: 1.0,
                }],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        // glTF packs roughness in G and metalness in B; (G=0.25, B=0.5) must
        // quarter the authored roughness and halve metalness, shifting the
        // specular response away from the untextured baseline.
        let textures = [SampledTextureBinding {
            semantic: SEMANTIC_METALLIC_ROUGHNESS,
            texel: [0.0, 0.25, 0.5, 1.0],
            normal_map_forward_texels: None,
        }];
        let input = ResolveInput {
            textures: &textures,
            ..base_input(&primitives, &vertices, header, parameters)
        };
        let textured = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[DirectionalLight {
                    direction: [0.0, 0.0, 1.0],
                    illuminance: [4.0; 3],
                    visibility: 1.0,
                }],
                punctual: &[],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        assert!(
            textured
                .iter()
                .zip(untextured)
                .any(|(a, b)| (a - b).abs() > 1.0e-4),
            "metallic-roughness texture must change the output: {textured:?} vs {untextured:?}"
        );
        assert!(textured.iter().all(|c| c.is_finite() && *c >= 0.0));
    }

    #[test]
    fn identity_texels_match_the_untextured_resolve_exactly() {
        use crate::{SEMANTIC_BASE_COLOR, SEMANTIC_METALLIC_ROUGHNESS, SEMANTIC_OCCLUSION};
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.6, 0.7, 0.8, 1.0],
            base_metalness: 0.3,
            specular_roughness: 0.4,
            ambient_occlusion: 1.0,
            ..Default::default()
        };
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [3.0; 3],
            visibility: 1.0,
        };
        let untextured = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [0.5; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        // White base color (sRGB 1 -> linear 1), unit metallic-roughness
        // (G=B=1) and unit occlusion (R=1) are exact identities under the fold,
        // so the resolve must reproduce the untextured path bit for bit.
        let textures = [
            SampledTextureBinding {
                semantic: SEMANTIC_BASE_COLOR,
                texel: [1.0, 1.0, 1.0, 1.0],
                normal_map_forward_texels: None,
            },
            SampledTextureBinding {
                semantic: SEMANTIC_METALLIC_ROUGHNESS,
                texel: [0.0, 1.0, 1.0, 0.0],
                normal_map_forward_texels: None,
            },
            SampledTextureBinding {
                semantic: SEMANTIC_OCCLUSION,
                texel: [1.0, 0.0, 0.0, 0.0],
                normal_map_forward_texels: None,
            },
        ];
        let input = ResolveInput {
            textures: &textures,
            ..base_input(&primitives, &vertices, header, parameters)
        };
        let textured = resolve_pixel(
            input,
            LightingEnvironment {
                directional: &[light],
                punctual: &[],
                image_based: None,
                ambient: [0.5; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        assert_eq!(
            textured, untextured,
            "identity texels must not perturb the resolve"
        );
    }
    #[test]
    fn screen_space_ao_darkens_the_ambient_term_but_spares_direct_light() {
        // A Lambertian surface lit only by constant ambient: halving the GTAO
        // visibility must halve the resolved color (the ambient term is linear
        // in occlusion), while a fully-lit direct-only surface is untouched.
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.8, 0.8, 1.0],
            base_metalness: 0.0,
            ..Default::default()
        };
        let ambient_only = LightingEnvironment {
            directional: &[],
            punctual: &[],
            image_based: None,
            ambient: [0.6; 3],
            stylized: StylizedParams::with_bands(4),
            area: &[],
            ltc_lut: None,
        };

        let full = resolve_pixel(
            ResolveInput {
                screen_space_ao: 1.0,
                ..base_input(&primitives, &vertices, header, parameters)
            },
            ambient_only,
        )
        .unwrap()
        .color;
        let half = resolve_pixel(
            ResolveInput {
                screen_space_ao: 0.5,
                ..base_input(&primitives, &vertices, header, parameters)
            },
            ambient_only,
        )
        .unwrap()
        .color;
        let occluded = resolve_pixel(
            ResolveInput {
                screen_space_ao: 0.0,
                ..base_input(&primitives, &vertices, header, parameters)
            },
            ambient_only,
        )
        .unwrap()
        .color;

        for c in 0..3 {
            assert!(full[c] > 0.0, "ambient term must be positive: {full:?}");
            assert!(
                (half[c] - 0.5 * full[c]).abs() < 1.0e-6,
                "GTAO must scale the ambient term linearly: {half:?} vs {full:?}",
            );
            assert!(
                occluded[c].abs() < 1.0e-6,
                "fully-occluded ambient must vanish: {occluded:?}",
            );
        }

        // Direct light does not flow through occlusion, so a lit-only surface
        // is identical regardless of the GTAO factor.
        let light = DirectionalLight {
            direction: [0.0, 0.0, 1.0],
            illuminance: [4.0; 3],
            visibility: 1.0,
        };
        let direct = LightingEnvironment {
            directional: &[light],
            punctual: &[],
            image_based: None,
            ambient: [0.0; 3],
            stylized: StylizedParams::with_bands(4),
            area: &[],
            ltc_lut: None,
        };
        let lit_full = resolve_pixel(
            ResolveInput {
                screen_space_ao: 1.0,
                ..base_input(&primitives, &vertices, header, parameters)
            },
            direct,
        )
        .unwrap()
        .color;
        let lit_occluded = resolve_pixel(
            ResolveInput {
                screen_space_ao: 0.0,
                ..base_input(&primitives, &vertices, header, parameters)
            },
            direct,
        )
        .unwrap()
        .color;
        assert_eq!(
            lit_full, lit_occluded,
            "GTAO must not touch direct lighting"
        );
    }

    #[test]
    fn world_from_local_transforms_position_normal_and_lifts_lighting() {
        // A pure translation shifts the point and leaves a normal untouched.
        let translate = [
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 1.0, 0.0, -3.0],
            [0.0, 0.0, 1.0, 5.0],
        ];
        assert_eq!(
            affine_transform_point(&translate, [1.0, 1.0, 1.0]),
            [3.0, -2.0, 6.0]
        );

        // A 90-degree rotation about +Z carries the +X normal onto +Y; the
        // inverse-transpose of a rotation is the rotation itself.
        let rot_z = [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let rotated = mat3_mul(&normal_matrix(&rot_z), [1.0, 0.0, 0.0]);
        assert!((rotated[0]).abs() < 1.0e-6);
        assert!((rotated[1] - 1.0).abs() < 1.0e-6);
        assert!((rotated[2]).abs() < 1.0e-6);

        // A non-uniform scale must shrink the normal along the stretched axis
        // (inverse-transpose), the opposite of how a tangent scales.
        let scale_x = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let scaled_normal = mat3_mul(&normal_matrix(&scale_x), [1.0, 0.0, 0.0]);
        assert!((scaled_normal[0] - 0.5).abs() < 1.0e-6);
        let scaled_tangent = mat3_mul(&linear_part(&scale_x), [1.0, 0.0, 0.0]);
        assert!((scaled_tangent[0] - 2.0).abs() < 1.0e-6);
    }

    #[test]
    fn world_from_local_lighting_is_translation_invariant() {
        // Translating the instance together with the point light and the camera
        // by the same offset must reproduce the identity-transform shading
        // exactly: the resolve lights at the *world* position, so a rigid shift
        // of the whole configuration cancels out.
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.7, 0.6, 1.0],
            base_metalness: 0.2,
            specular_roughness: 0.5,
            ..Default::default()
        };
        let offset = [4.0, -2.0, 7.0];

        let base_light = PunctualLight {
            position: [0.0, 0.0, 3.0],
            intensity: [12.0; 3],
            visibility: 1.0,
            ..Default::default()
        };
        let baseline = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                directional: &[],
                punctual: &[base_light],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;

        let shifted_light = PunctualLight {
            position: [offset[0], offset[1], 3.0 + offset[2]],
            ..base_light
        };
        let mut shifted = base_input(&primitives, &vertices, header, parameters);
        shifted.world_from_local = [
            [1.0, 0.0, 0.0, offset[0]],
            [0.0, 1.0, 0.0, offset[1]],
            [0.0, 0.0, 1.0, offset[2]],
        ];
        shifted.view_position = [
            baseline_view(&primitives, &vertices, header, parameters)[0] + offset[0],
            baseline_view(&primitives, &vertices, header, parameters)[1] + offset[1],
            baseline_view(&primitives, &vertices, header, parameters)[2] + offset[2],
        ];
        let moved = resolve_pixel(
            shifted,
            LightingEnvironment {
                directional: &[],
                punctual: &[shifted_light],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;

        for (a, b) in moved.iter().zip(baseline) {
            assert!(
                (a - b).abs() < 1.0e-4,
                "translated instance+light+camera must match identity: {moved:?} vs {baseline:?}"
            );
        }

        // Moving *only* the instance (light and camera fixed) must change the
        // shading, proving the transform actually reaches the lighting position.
        let mut only_instance = base_input(&primitives, &vertices, header, parameters);
        only_instance.world_from_local = [
            [1.0, 0.0, 0.0, offset[0]],
            [0.0, 1.0, 0.0, offset[1]],
            [0.0, 0.0, 1.0, offset[2]],
        ];
        let drifted = resolve_pixel(
            only_instance,
            LightingEnvironment {
                directional: &[],
                punctual: &[base_light],
                image_based: None,
                ambient: [0.0; 3],
                stylized: StylizedParams::with_bands(4),
                area: &[],
                ltc_lut: None,
            },
        )
        .unwrap()
        .color;
        assert!(
            drifted
                .iter()
                .zip(baseline)
                .any(|(a, b)| (a - b).abs() > 1.0e-4),
            "translating only the instance must change the lit output"
        );
    }

    fn baseline_view(
        _primitives: &[GpuShadingPrimitive],
        _vertices: &[GpuShadingVertex],
        _header: GpuMaterialHeader,
        _parameters: GpuSurfaceParameters,
    ) -> [f32; 3] {
        // Mirror the camera position `base_input` bakes in so the invariance
        // test shifts by the exact same origin.
        [0.0, 0.0, 4.0]
    }

    #[test]
    fn area_light_adds_energy_to_a_principled_pixel_and_empty_slice_is_stable() {
        use crate::gi::area_light::ltc_lut::bake_ltc_lut_default;

        // A principled surface with no ambient / directional / punctual light
        // resolves to zero; a facing rectangle area light sampled through the
        // baked LTC LUT must inject strictly positive radiance, while an empty
        // `area` slice must leave the baseline bit-for-bit unchanged (the
        // default-stable contract the GPU resolve relies on).
        let (primitives, vertices) = unit_triangle();
        let header = principled_header();
        let parameters = GpuSurfaceParameters {
            base_color: [0.8, 0.6, 0.4, 1.0],
            base_metalness: 0.0,
            ..Default::default()
        };

        let dark = LightingEnvironment {
            directional: &[],
            punctual: &[],
            image_based: None,
            ambient: [0.0; 3],
            stylized: StylizedParams::with_bands(4),
            area: &[],
            ltc_lut: None,
        };
        let baseline = resolve_pixel(base_input(&primitives, &vertices, header, parameters), dark)
            .unwrap()
            .color;
        for c in 0..3 {
            assert!(
                baseline[c].abs() < 1.0e-6,
                "unlit principled pixel must resolve to zero: {baseline:?}",
            );
        }

        let lut = bake_ltc_lut_default();
        let lights = [AreaLight {
            center: [0.3, 0.5, 2.0],
            axis_u: [1.0, 0.0, 0.0],
            axis_v: [0.0, 1.0, 0.0],
            half_width: 0.5,
            half_height: 0.5,
            radius: 0.0,
            shape: AreaLightShape::Rect,
            color: [1.0, 1.0, 1.0],
            intensity: 4.0,
            range: 0.0,
            two_sided: true,
        }];
        let lit = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                area: &lights,
                ltc_lut: Some(&lut),
                ..dark
            },
        )
        .unwrap()
        .color;
        for c in 0..3 {
            assert!(
                lit[c] > baseline[c] + 1.0e-5,
                "a facing area light must add positive radiance: {lit:?} vs {baseline:?}",
            );
        }

        let empty = resolve_pixel(
            base_input(&primitives, &vertices, header, parameters),
            LightingEnvironment {
                area: &[],
                ltc_lut: Some(&lut),
                ..dark
            },
        )
        .unwrap()
        .color;
        assert_eq!(empty, baseline, "empty area slice must stay bit-stable");
    }

    fn fixed_shape_area_lights() -> [AreaLight; 3] {
        [
            AreaLight {
                center: [0.0, 0.0, 2.0],
                axis_u: [1.0, 0.0, 0.0],
                axis_v: [0.0, 1.0, 0.0],
                half_width: 0.75,
                half_height: 0.5,
                radius: 0.0,
                shape: AreaLightShape::Rect,
                color: [1.0, 0.8, 0.6],
                intensity: 3.0,
                range: 0.0,
                two_sided: true,
            },
            AreaLight {
                center: [1.0, 0.0, 2.5],
                axis_u: [1.0, 0.0, 0.0],
                axis_v: [0.0, 1.0, 0.0],
                half_width: 0.0,
                half_height: 0.0,
                radius: 0.6,
                shape: AreaLightShape::Disk,
                color: [0.7, 0.9, 1.0],
                intensity: 2.0,
                range: 0.0,
                two_sided: true,
            },
            AreaLight {
                center: [-0.75, 0.25, 2.25],
                axis_u: [1.0, 0.0, 0.0],
                axis_v: [0.0, 1.0, 0.0],
                half_width: 0.75,
                half_height: 0.0,
                radius: 0.2,
                shape: AreaLightShape::Capsule,
                color: [1.0, 0.5, 0.3],
                intensity: 4.0,
                range: 0.0,
                two_sided: false,
            },
        ]
    }

    #[test]
    fn rect_disk_capsule_cpu_oracle_is_finite_and_positive() {
        let surface = SurfaceSample {
            base_color: [0.8, 0.6, 0.4],
            metallic: 0.0,
            perceptual_roughness: 0.45,
            ..SurfaceSample::default()
        };
        let frame = ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        };
        let lights = fixed_shape_area_lights();
        let lut = crate::gi::area_light::ltc_lut::bake_ltc_lut_default();
        for light in &lights {
            let response =
                principled_area_contribution(&surface, frame, [0.0, 0.0, 0.0], light, Some(&lut));
            assert!(
                response
                    .iter()
                    .all(|value| value.is_finite() && *value > 0.0),
                "shape {:?} response was not positive and finite: {response:?}",
                light.shape
            );
            let sample = area_representative_sample([0.0, 0.0, 0.0], frame.normal, light)
                .expect("every fixed sample shape must produce a representative sample");
            assert!(sample.direction.iter().all(|value| value.is_finite()));
            assert!(sample
                .illuminance
                .iter()
                .all(|value| value.is_finite() && *value > 0.0));
            assert_eq!(sample.visibility, 1.0);
        }
    }

    #[test]
    fn fixed_shape_polygon_reduction_matches_the_expected_vertex_counts() {
        let lights = fixed_shape_area_lights();
        let expected_counts = [4, 8, 10];
        for (light, expected) in lights.iter().zip(expected_counts) {
            let (_, count) = area_shape_points(light);
            assert_eq!(count, expected, "shape {:?}", light.shape);
        }
    }

    #[test]
    fn area_shape_gates_reject_invalid_records_without_nan() {
        let mut lights = fixed_shape_area_lights();
        lights[0].half_width = 0.0;
        lights[1].radius = 0.0;
        lights[2].radius = -1.0;
        let surface = SurfaceSample::default();
        let frame = ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        };
        for light in &lights {
            assert_eq!(
                principled_area_contribution(&surface, frame, [0.0, 0.0, 0.0], light, None),
                [0.0; 3]
            );
            assert!(area_representative_sample([0.0, 0.0, 0.0], frame.normal, light).is_none());
        }
    }
}
