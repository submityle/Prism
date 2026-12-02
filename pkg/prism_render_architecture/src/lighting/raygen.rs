//! Deterministic cosine-weighted GI ray generation for independent surfaces.
//!
//! Each ray's random dimensions are derived from the surface stable ID,
//! frame/sample indices, and ray index. Generation is therefore independent
//! of surface ordering, worker scheduling, and other surfaces' ray counts.

use alloc::vec::Vec;
use core::f32::consts::PI;

use glam::Vec3;
use prism_math::Vec3 as PrismVec3;

use crate::ray_scene::ray_differential::PathRayDifferential;

/// Surface derivatives in the caller's two sample coordinates.
///
/// Normal derivatives describe the supplied, potentially non-unit normal.
/// Known zero derivatives are a valid point footprint; unknown derivatives
/// must instead be represented by `SurfaceRayGenInput::differentials = None`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceRayGenDifferential {
    /// Derivatives of the world-space shading position (before ray tracing).
    pub position_derivatives: [[f32; 3]; 2],
    /// Derivatives of the input normal, before its normalization.
    pub normal_derivatives: [[f32; 3]; 2],
}

impl From<crate::ray_scene::ray_differential::SurfaceRayDifferential>
    for SurfaceRayGenDifferential
{
    fn from(surface: crate::ray_scene::ray_differential::SurfaceRayDifferential) -> Self {
        Self {
            position_derivatives: surface.position_derivatives(),
            normal_derivatives: surface.normal_derivatives(),
        }
    }
}

/// Inputs for generating one surface's diffuse GI rays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceRayGenInput {
    /// World-space surface position.
    pub position: PrismVec3,
    /// Geometric or shading normal; normalized internally.
    pub normal: PrismVec3,
    /// Optional known surface footprint, using the same coordinates for both fields.
    pub differentials: Option<SurfaceRayGenDifferential>,
    /// Stable identity of this surface, independent of buffer ordering.
    pub surface_stable_id: u64,
    /// Frame identity used to decorrelate successive frames.
    pub frame_index: u64,
    /// Sample sequence index within the frame.
    pub sample_index: u64,
    /// Number of rays to generate; must be non-zero.
    pub ray_count: u32,
    /// Positive minimum ray distance used to reject self-intersections.
    pub epsilon: f32,
    /// Positive maximum ray distance; must exceed `epsilon`.
    pub tmax: f32,
}

/// A normalized cosine-weighted hemisphere ray and its solid-angle PDF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GiRay {
    /// World-space shading point used as the sampling and PDF reference.
    pub origin: Vec3,
    /// Unit direction in the surface's positive-normal hemisphere.
    pub direction: Vec3,
    /// Minimum trace distance used for robust self-intersection rejection.
    pub tmin: f32,
    /// Maximum trace distance from `origin`.
    pub tmax: f32,
    /// Cosine-weighted PDF in inverse steradians: `max(dot(n,d),0) / PI`.
    pub pdf: f32,
    /// Derivatives of this exact origin and unit direction at fixed random sample.
    pub differentials: Option<PathRayDifferential>,
}

/// Invalid surface ray-generation input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RayGenError {
    /// Position contains NaN or infinity.
    NonFinitePosition,
    /// Normal contains NaN or infinity.
    NonFiniteNormal,
    /// Normal has zero or numerically unusable length.
    DegenerateNormal,
    /// A ray batch must contain at least one ray.
    ZeroRayCount,
    /// Epsilon must be finite and strictly positive.
    InvalidEpsilon,
    /// `tmax` must be finite and greater than epsilon.
    InvalidTmax,
    /// A position or normal derivative contains NaN or infinity.
    NonFiniteDifferential,
    /// A derivative calculation cannot be represented by finite `f32` values.
    DifferentialOverflow,
    /// The input footprint crosses a discontinuous least-cardinal frame seam.
    DiscontinuousBasis,
    /// The ray vector could not reserve the requested capacity.
    AllocationFailed,
}

/// Generates reproducible cosine-weighted GI rays for one surface.
///
/// Directions use a concentric-independent cosine map (`r=sqrt(u)`,
/// `phi=2*pi*v`) in a robust orthonormal frame. The hash-to-float conversion
/// uses the upper 24 bits, guaranteeing samples in `[0,1)` and avoiding the
/// singular endpoint. Results are bitwise repeatable for identical inputs on
/// the same target/FP implementation.
///
/// A known footprint differentiates this exact sampling map at fixed random
/// coordinates, including normalization of the input normal and every frame
/// vector. It adds no roughness or cone widening. Exact helper-selection seams
/// that the supplied normal derivatives cross are rejected when they make the
/// sampled direction discontinuous; stationary/tangent footprints remain valid.
pub fn generate_surface_gi_rays(input: SurfaceRayGenInput) -> Result<Vec<GiRay>, RayGenError> {
    let mut rays = Vec::new();
    append_surface_gi_rays(input, &mut rays)?;
    Ok(rays)
}

/// Appends a deterministic surface batch into caller-owned scratch storage.
///
/// Hosts that process many surfaces can reserve once and reuse the same vector,
/// avoiding one allocation per surface. Any error preserves the existing ray
/// elements, including when a later ray fails after a partial batch append.
/// Capacity may grow if an error occurs after successfully reserving storage.
pub fn append_surface_gi_rays(
    input: SurfaceRayGenInput,
    rays: &mut Vec<GiRay>,
) -> Result<(), RayGenError> {
    let position = Vec3::new(input.position.x, input.position.y, input.position.z);
    let input_normal = Vec3::new(input.normal.x, input.normal.y, input.normal.z);
    if !position.is_finite() {
        return Err(RayGenError::NonFinitePosition);
    }
    if !input_normal.is_finite() {
        return Err(RayGenError::NonFiniteNormal);
    }
    if !input.epsilon.is_finite() || input.epsilon <= 0.0 {
        return Err(RayGenError::InvalidEpsilon);
    }
    if !input.tmax.is_finite() || input.tmax <= input.epsilon {
        return Err(RayGenError::InvalidTmax);
    }
    if input.ray_count == 0 {
        return Err(RayGenError::ZeroRayCount);
    }

    let normal_len_sq = input_normal.length_squared();
    if !normal_len_sq.is_finite() || normal_len_sq <= 1.0e-20 {
        return Err(RayGenError::DegenerateNormal);
    }
    let normal = input_normal / normal_len_sq.sqrt();
    let origin = position;
    let (tangent, bitangent) = orthonormal_basis(normal);
    let basis_derivatives = input
        .differentials
        .map(|differentials| {
            differentiate_basis(input_normal, normal, tangent, bitangent, differentials)
        })
        .transpose()?;

    rays.try_reserve(input.ray_count as usize)
        .map_err(|_| RayGenError::AllocationFailed)?;

    let original_len = rays.len();
    for ray_index in 0..input.ray_count {
        let seed = mix64(input.surface_stable_id)
            ^ mix64(input.frame_index.wrapping_add(0x9e37_79b9_7f4a_7c15))
            ^ mix64(input.sample_index.wrapping_add(0xd1b5_4a32_d192_ed03))
            ^ mix64(u64::from(ray_index).wrapping_add(0x94d0_49bb_1331_11eb));
        let u = unit_float(mix64(seed ^ 0xa076_1d64_78bd_642f));
        let v = unit_float(mix64(seed ^ 0xe703_7ed1_a0b4_28db));

        let radius = u.sqrt();
        let phi = (2.0 * PI) * v;
        let local_x = radius * phi.cos();
        let local_y = radius * phi.sin();
        let local_z = (1.0 - u).max(0.0).sqrt();
        let direction = (tangent * local_x + bitangent * local_y + normal * local_z).normalize();
        let pdf = direction.dot(normal).max(0.0) / PI;

        let differentials = match (input.differentials, basis_derivatives) {
            (Some(surface), Some(basis)) => {
                let result = (|| {
                    if basis.crosses_seam && (local_x != 0.0 || local_y != 0.0) {
                        return Err(RayGenError::DiscontinuousBasis);
                    }
                    let raw_direction = tangent * local_x + bitangent * local_y + normal * local_z;
                    let mut derivatives = [[0.0; 3]; 2];
                    for (axis, derivative) in derivatives.iter_mut().enumerate() {
                        let dt = checked_derivative(basis.tangent[axis] * local_x)?;
                        let db = checked_derivative(basis.bitangent[axis] * local_y)?;
                        let dn = checked_derivative(basis.normal[axis] * local_z)?;
                        let raw_derivative = checked_derivative(checked_derivative(dt + db)? + dn)?;
                        *derivative =
                            normalize_derivative(raw_direction, direction, raw_derivative)?
                                .to_array();
                    }
                    PathRayDifferential::from_unit_ray(
                        origin.to_array(),
                        direction.to_array(),
                        surface.position_derivatives,
                        derivatives,
                    )
                    .map_err(|_| RayGenError::DifferentialOverflow)
                })();
                match result {
                    Ok(differential) => Some(differential),
                    Err(error) => {
                        rays.truncate(original_len);
                        return Err(error);
                    }
                }
            }
            _ => None,
        };

        rays.push(GiRay {
            origin,
            direction,
            tmin: input.epsilon,
            tmax: input.tmax,
            pdf,
            differentials,
        });
    }
    Ok(())
}

fn orthonormal_basis(normal: Vec3) -> (Vec3, Vec3) {
    // Frisvad's branch-free construction is less robust near -Z; choosing the
    // least-aligned cardinal axis keeps the cross product well-conditioned.
    let helper = basis_helper(normal);
    let tangent = helper.cross(normal).normalize();
    let bitangent = normal.cross(tangent).normalize();
    (tangent, bitangent)
}

fn basis_helper(normal: Vec3) -> Vec3 {
    let abs = normal.abs();
    if abs.x <= abs.y && abs.x <= abs.z {
        Vec3::X
    } else if abs.y <= abs.z {
        Vec3::Y
    } else {
        Vec3::Z
    }
}

#[derive(Clone, Copy)]
struct BasisDerivatives {
    normal: [Vec3; 2],
    tangent: [Vec3; 2],
    bitangent: [Vec3; 2],
    crosses_seam: bool,
}

fn checked_derivative(value: Vec3) -> Result<Vec3, RayGenError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RayGenError::DifferentialOverflow)
    }
}

/// Jacobian of `value / length(value)` applied to one derivative.
fn normalize_derivative(value: Vec3, unit: Vec3, derivative: Vec3) -> Result<Vec3, RayGenError> {
    let length = value.length();
    let parallel = unit.dot(derivative);
    if !length.is_finite() || length == 0.0 || !parallel.is_finite() {
        return Err(RayGenError::DifferentialOverflow);
    }
    let projection = checked_derivative(unit * parallel)?;
    let perpendicular = checked_derivative(derivative - projection)?;
    checked_derivative(perpendicular / length)
}

fn differentiate_basis(
    input_normal: Vec3,
    normal: Vec3,
    tangent: Vec3,
    bitangent: Vec3,
    surface: SurfaceRayGenDifferential,
) -> Result<BasisDerivatives, RayGenError> {
    if surface
        .position_derivatives
        .iter()
        .chain(surface.normal_derivatives.iter())
        .flatten()
        .any(|value| !value.is_finite())
    {
        return Err(RayGenError::NonFiniteDifferential);
    }
    let helper = basis_helper(normal);
    let mut result = BasisDerivatives {
        normal: [Vec3::ZERO; 2],
        tangent: [Vec3::ZERO; 2],
        bitangent: [Vec3::ZERO; 2],
        crosses_seam: crosses_basis_seam(input_normal, helper, surface.normal_derivatives),
    };
    for axis in 0..2 {
        let dn = normalize_derivative(
            input_normal,
            normal,
            Vec3::from_array(surface.normal_derivatives[axis]),
        )?;
        let dt = normalize_derivative(
            helper.cross(normal),
            tangent,
            checked_derivative(helper.cross(dn))?,
        )?;
        let db = normalize_derivative(
            normal.cross(tangent),
            bitangent,
            checked_derivative(
                checked_derivative(dn.cross(tangent))? + checked_derivative(normal.cross(dt))?,
            )?,
        )?;
        result.normal[axis] = dn;
        result.tangent[axis] = dt;
        result.bitangent[axis] = db;
    }
    Ok(result)
}

/// Test the whole two-coordinate tangent plane, including linear combinations
/// of its axes. Away from an exact tie the selected chart is locally constant.
fn crosses_basis_seam(normal: Vec3, helper: Vec3, derivatives: [[f32; 3]; 2]) -> bool {
    let selected = if helper.x == 1.0 {
        0
    } else if helper.y == 1.0 {
        1
    } else {
        2
    };
    let values = normal.to_array();
    for other in 0..3 {
        if other == selected || values[selected].abs() != values[other].abs() {
            continue;
        }
        if values[selected] != 0.0 {
            for derivative in derivatives {
                // f64 keeps these finite and preserves exact f32 products.
                let a = f64::from(values[selected].signum()) * f64::from(derivative[selected]);
                let b = f64::from(values[other].signum()) * f64::from(derivative[other]);
                if a != b {
                    return true;
                }
            }
        } else {
            // At a zero tie |a.v| <= |b.v| in every sample direction iff
            // the two linear forms are proportional with |a| <= |b|.
            let a = derivatives.map(|d| f64::from(d[selected]));
            let b = derivatives.map(|d| f64::from(d[other]));
            if a[0] * b[1] != a[1] * b[0] || a[0].abs() > b[0].abs() || a[1].abs() > b[1].abs() {
                return true;
            }
        }
    }
    false
}

fn unit_float(bits: u64) -> f32 {
    ((bits >> 40) as u32) as f32 * (1.0 / 16_777_216.0)
}

fn mix64(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn footprint() -> SurfaceRayGenDifferential {
        SurfaceRayGenDifferential {
            position_derivatives: [[0.15, -0.3, 0.7], [-0.4, 0.2, 0.1]],
            normal_derivatives: [[0.17, -0.11, 0.23], [-0.08, 0.19, 0.04]],
        }
    }

    // Independent f64 scalar retrace: perturb the original surface and rebuild
    // its complete frame with the same random sample, rather than perturbing
    // or differentiating any production helper or already normalized vector.
    fn reference_ray(
        input: SurfaceRayGenInput,
        ray_index: u32,
        axis: usize,
        offset: f64,
    ) -> ([f64; 3], [f64; 3]) {
        fn normalize(v: [f64; 3]) -> [f64; 3] {
            let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v.map(|component| component / length)
        }
        fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        let footprint = input.differentials.unwrap();
        let mut position = [input.position.x, input.position.y, input.position.z].map(f64::from);
        let mut normal = [input.normal.x, input.normal.y, input.normal.z].map(f64::from);
        for component in 0..3 {
            position[component] +=
                offset * f64::from(footprint.position_derivatives[axis][component]);
            normal[component] += offset * f64::from(footprint.normal_derivatives[axis][component]);
        }
        let normal = normalize(normal);
        let abs = normal.map(f64::abs);
        let helper = if abs[0] <= abs[1] && abs[0] <= abs[2] {
            [1.0, 0.0, 0.0]
        } else if abs[1] <= abs[2] {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let tangent = normalize(cross(helper, normal));
        let bitangent = normalize(cross(normal, tangent));
        let seed = mix64(input.surface_stable_id)
            ^ mix64(input.frame_index.wrapping_add(0x9e37_79b9_7f4a_7c15))
            ^ mix64(input.sample_index.wrapping_add(0xd1b5_4a32_d192_ed03))
            ^ mix64(u64::from(ray_index).wrapping_add(0x94d0_49bb_1331_11eb));
        let u = (mix64(seed ^ 0xa076_1d64_78bd_642f) >> 40) as f64 / 16_777_216.0;
        let v = (mix64(seed ^ 0xe703_7ed1_a0b4_28db) >> 40) as f64 / 16_777_216.0;
        let phi = 2.0 * core::f64::consts::PI * v;
        let local = [u.sqrt() * phi.cos(), u.sqrt() * phi.sin(), (1.0 - u).sqrt()];
        let mut direction = [0.0; 3];
        for component in 0..3 {
            direction[component] = tangent[component] * local[0]
                + bitangent[component] * local[1]
                + normal[component] * local[2];
        }
        (position, normalize(direction))
    }

    fn assert_matches_retrace(input: SurfaceRayGenInput) {
        let rays = generate_surface_gi_rays(input).unwrap();
        let step = 1.0e-5;
        for (index, ray) in rays.into_iter().enumerate() {
            let differential = ray.differentials.unwrap();
            assert_eq!(differential.origin(), ray.origin.to_array());
            assert_eq!(differential.direction(), ray.direction.to_array());
            for axis in 0..2 {
                let (origin_plus, direction_plus) = reference_ray(input, index as u32, axis, step);
                let (origin_minus, direction_minus) =
                    reference_ray(input, index as u32, axis, -step);
                for component in 0..3 {
                    let dp = (origin_plus[component] - origin_minus[component]) / (2.0 * step);
                    let dd =
                        (direction_plus[component] - direction_minus[component]) / (2.0 * step);
                    let actual_dp = f64::from(differential.origin_derivatives()[axis][component]);
                    let actual_dd =
                        f64::from(differential.direction_derivatives()[axis][component]);
                    assert!((actual_dp - dp).abs() < 1.0e-7, "origin {axis}/{component}");
                    assert!(
                        (actual_dd - dd).abs() < 4.0e-6 * (1.0 + dd.abs()),
                        "ray {index}, axis {axis}, component {component}: {actual_dd} != {dd}"
                    );
                }
                let derivative = Vec3::from_array(differential.direction_derivatives()[axis]);
                assert!(ray.direction.dot(derivative).abs() < 2.0e-6);
            }
        }
    }

    fn input() -> SurfaceRayGenInput {
        SurfaceRayGenInput {
            position: PrismVec3::new(1.0, -2.0, 3.5),
            normal: PrismVec3::new(0.2, 0.7, -0.4),
            differentials: None,
            surface_stable_id: 0x1234_5678_9abc_def0,
            frame_index: 41,
            sample_index: 7,
            ray_count: 64,
            epsilon: 0.001,
            tmax: 1000.0,
        }
    }

    #[test]
    fn different_surfaces_have_independent_directions() {
        let a = generate_surface_gi_rays(input()).unwrap();
        let mut other = input();
        other.surface_stable_id += 1;
        let b = generate_surface_gi_rays(other).unwrap();
        assert!(a.iter().zip(b).any(|(a, b)| a.direction != b.direction));
    }

    #[test]
    fn directions_are_unit_hemisphere_samples_and_normals_are_normalized() {
        let mut value = input();
        value.normal *= 9.0;
        let rays = generate_surface_gi_rays(value).unwrap();
        let n = Vec3::new(value.normal.x, value.normal.y, value.normal.z).normalize();
        for ray in rays {
            assert!((ray.direction.length() - 1.0).abs() < 2.0e-6);
            assert!(ray.direction.dot(n) >= 0.0);
            assert_eq!(
                ray.origin,
                Vec3::new(value.position.x, value.position.y, value.position.z)
            );
        }
    }

    #[test]
    fn pdf_is_cosine_weighted_and_rays_preserve_bounds() {
        let value = input();
        for ray in generate_surface_gi_rays(value).unwrap() {
            let n = Vec3::new(value.normal.x, value.normal.y, value.normal.z).normalize();
            let expected = ray.direction.dot(n).max(0.0) / PI;
            assert!((ray.pdf - expected).abs() <= f32::EPSILON);
            assert!((0.0..=1.0 / PI).contains(&ray.pdf));
            assert_eq!(ray.tmin, value.epsilon);
            assert_eq!(ray.tmax, value.tmax);
        }
    }

    #[test]
    fn generation_is_bitwise_deterministic() {
        let a = generate_surface_gi_rays(input()).unwrap();
        let b = generate_surface_gi_rays(input()).unwrap();
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!(
                a.origin.to_array().map(f32::to_bits),
                b.origin.to_array().map(f32::to_bits)
            );
            assert_eq!(
                a.direction.to_array().map(f32::to_bits),
                b.direction.to_array().map(f32::to_bits)
            );
            assert_eq!(a.pdf.to_bits(), b.pdf.to_bits());
        }
    }

    #[test]
    fn cosine_differentials_match_scalar_retrace_in_all_three_charts_and_normal_scales() {
        for normal in [[0.2, 0.7, -0.4], [-0.8, 0.15, 0.6], [0.8, -0.7, 0.1]] {
            for scale in [0.3, 1.0, 9.0] {
                let mut value = input();
                value.normal = PrismVec3::new(normal[0], normal[1], normal[2]) * scale;
                value.differentials = Some(footprint());
                assert_matches_retrace(value);
            }
        }
    }

    #[test]
    fn rank_one_rank_two_and_position_only_footprints_match_retrace() {
        let mut value = input();
        let rank_two = footprint();
        let mut rank_one = rank_two;
        rank_one.position_derivatives[1] = rank_one.position_derivatives[0].map(|v| 2.0 * v);
        rank_one.normal_derivatives[1] = rank_one.normal_derivatives[0].map(|v| 2.0 * v);
        let position_only = SurfaceRayGenDifferential {
            position_derivatives: rank_two.position_derivatives,
            normal_derivatives: [[0.0; 3]; 2],
        };
        for differential in [rank_one, rank_two, position_only] {
            value.differentials = Some(differential);
            assert_matches_retrace(value);
        }
        value.differentials = Some(position_only);
        for ray in generate_surface_gi_rays(value).unwrap() {
            assert_eq!(
                ray.differentials.unwrap().direction_derivatives(),
                [[0.0; 3]; 2]
            );
        }
    }

    #[test]
    fn known_point_and_normal_only_footprints_preserve_primal_samples() {
        let baseline = generate_surface_gi_rays(input()).unwrap();
        for normal_derivatives in [[[0.0; 3]; 2], footprint().normal_derivatives] {
            let mut value = input();
            value.differentials = Some(SurfaceRayGenDifferential {
                position_derivatives: [[0.0; 3]; 2],
                normal_derivatives,
            });
            assert_matches_retrace(value);
            for (ray, original) in generate_surface_gi_rays(value)
                .unwrap()
                .into_iter()
                .zip(&baseline)
            {
                assert_eq!(
                    ray.origin.to_array().map(f32::to_bits),
                    original.origin.to_array().map(f32::to_bits)
                );
                assert_eq!(
                    ray.direction.to_array().map(f32::to_bits),
                    original.direction.to_array().map(f32::to_bits)
                );
                assert_eq!(ray.pdf.to_bits(), original.pdf.to_bits());
                assert_eq!(ray.tmin.to_bits(), original.tmin.to_bits());
                assert_eq!(ray.tmax.to_bits(), original.tmax.to_bits());
                assert!(original.differentials.is_none());
                let differential = ray.differentials.unwrap();
                assert_eq!(differential.origin_derivatives(), [[0.0; 3]; 2]);
                if normal_derivatives == [[0.0; 3]; 2] {
                    assert_eq!(differential.direction_derivatives(), [[0.0; 3]; 2]);
                }
            }
        }
    }

    #[test]
    fn rejects_nonfinite_derivatives_and_normalization_overflow_without_touching_prefix() {
        let mut scratch = generate_surface_gi_rays(input()).unwrap();
        let before = scratch.clone();
        for normal_field in [false, true] {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut value = input();
                let mut differential = footprint();
                if normal_field {
                    differential.normal_derivatives[1][2] = invalid;
                } else {
                    differential.position_derivatives[1][2] = invalid;
                }
                value.differentials = Some(differential);
                assert_eq!(
                    append_surface_gi_rays(value, &mut scratch),
                    Err(RayGenError::NonFiniteDifferential)
                );
                assert_eq!(scratch, before);
            }
        }
        let mut value = input();
        value.normal *= 1.0e-8;
        value.differentials = Some(SurfaceRayGenDifferential {
            position_derivatives: [[0.0; 3]; 2],
            normal_derivatives: [[1.0e35, 0.0, 0.0], [0.0; 3]],
        });
        assert_eq!(
            append_surface_gi_rays(value, &mut scratch),
            Err(RayGenError::DifferentialOverflow)
        );
        assert_eq!(scratch, before);
    }

    #[test]
    fn frame_seams_reject_crossings_but_allow_stationary_and_tangent_footprints() {
        let mut value = input();
        value.normal = PrismVec3::new(1.0, -1.0, 2.0);
        let mut differential = SurfaceRayGenDifferential {
            position_derivatives: [[0.0; 3]; 2],
            normal_derivatives: [[0.0; 3]; 2],
        };
        value.differentials = Some(differential);
        assert_matches_retrace(value);
        differential.normal_derivatives = [[0.2, -0.2, 0.7], [-0.1, 0.1, 0.3]];
        value.differentials = Some(differential);
        assert_matches_retrace(value);
        differential.normal_derivatives[0] = [0.2, 0.0, 0.0];
        value.differentials = Some(differential);
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::DiscontinuousBasis)
        );

        value.normal = PrismVec3::new(0.0, 0.0, 1.0);
        // X stays least aligned on either side of these perturbations.
        differential.normal_derivatives = [[0.0, 0.2, 0.0], [0.0, -0.1, 0.3]];
        value.differentials = Some(differential);
        assert_matches_retrace(value);
        differential.normal_derivatives = [[0.2, 0.0, 0.0], [0.0; 3]];
        value.differentials = Some(differential);
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::DiscontinuousBasis)
        );
        // Each coordinate separately keeps X tied for the minimum, but their
        // sum moves only X: the full two-coordinate footprint crosses the seam.
        differential.normal_derivatives = [[0.2, 0.2, 0.0], [0.2, -0.2, 0.0]];
        value.differentials = Some(differential);
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::DiscontinuousBasis)
        );
        differential.normal_derivatives = [[0.1, 0.2, 0.0], [-0.1, -0.2, 0.3]];
        value.differentials = Some(differential);
        assert_matches_retrace(value);
    }

    #[test]
    fn late_direction_overflow_rolls_back_the_entire_appended_prefix() {
        let mut value = input();
        value.normal = PrismVec3::new(0.0, 1.0, 0.0);
        let large = 0.9 * f32::MAX;
        value.differentials = Some(SurfaceRayGenDifferential {
            position_derivatives: [[0.0; 3]; 2],
            normal_derivatives: [[large, 0.0, large], [0.0; 3]],
        });
        value.ray_count = 1;
        // A one-ray batch succeeds, so the full batch fails after appending.
        let prefix = generate_surface_gi_rays(value).unwrap();
        let mut scratch = Vec::with_capacity(65);
        scratch.extend_from_slice(&prefix);
        let pointer = scratch.as_ptr();
        let capacity = scratch.capacity();
        value.ray_count = 64;
        assert_eq!(
            append_surface_gi_rays(value, &mut scratch),
            Err(RayGenError::DifferentialOverflow)
        );
        assert_eq!(scratch, prefix);
        assert_eq!(scratch.as_ptr(), pointer);
        assert_eq!(scratch.capacity(), capacity);
    }

    #[test]
    fn differential_batches_reuse_scratch_allocation_across_clear_and_append() {
        let mut value = input();
        value.differentials = Some(footprint());
        let expected = generate_surface_gi_rays(value).unwrap();
        let mut scratch = Vec::with_capacity(2 * value.ray_count as usize);
        let pointer = scratch.as_ptr();
        let capacity = scratch.capacity();
        for _ in 0..3 {
            scratch.clear();
            append_surface_gi_rays(value, &mut scratch).unwrap();
            append_surface_gi_rays(value, &mut scratch).unwrap();
            assert_eq!(&scratch[..expected.len()], expected.as_slice());
            assert_eq!(&scratch[expected.len()..], expected.as_slice());
            assert_eq!(scratch.as_ptr(), pointer);
            assert_eq!(scratch.capacity(), capacity);
        }
    }

    #[test]
    fn append_reuses_caller_storage_and_leaves_it_unchanged_on_validation_error() {
        let expected = generate_surface_gi_rays(input()).unwrap();
        let sentinel = GiRay {
            origin: Vec3::splat(7.0),
            direction: Vec3::X,
            tmin: 0.25,
            tmax: 8.0,
            pdf: 0.5,
            differentials: None,
        };
        let mut scratch = Vec::with_capacity(expected.len() + 1);
        scratch.push(sentinel);
        let initial_capacity = scratch.capacity();

        append_surface_gi_rays(input(), &mut scratch).unwrap();

        assert_eq!(scratch[0], sentinel);
        assert_eq!(&scratch[1..], expected.as_slice());
        assert_eq!(scratch.capacity(), initial_capacity);

        let before_error = scratch.clone();
        let mut invalid = input();
        invalid.normal = PrismVec3::ZERO;
        assert_eq!(
            append_surface_gi_rays(invalid, &mut scratch),
            Err(RayGenError::DegenerateNormal)
        );
        assert_eq!(scratch, before_error);
    }

    #[test]
    fn rejects_invalid_inputs_and_accepts_smallest_valid_batch() {
        let mut value = input();
        value.position.x = f32::NAN;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::NonFinitePosition)
        );
        value = input();
        value.normal.z = f32::INFINITY;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::NonFiniteNormal)
        );
        value = input();
        value.normal = PrismVec3::ZERO;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::DegenerateNormal)
        );
        value = input();
        value.normal = PrismVec3::splat(1.0e30);
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::DegenerateNormal)
        );
        value = input();
        value.ray_count = 0;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::ZeroRayCount)
        );
        value = input();
        value.epsilon = 0.0;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::InvalidEpsilon)
        );
        value = input();
        value.epsilon = f32::NAN;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::InvalidEpsilon)
        );
        value = input();
        value.tmax = value.epsilon;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::InvalidTmax)
        );
        value = input();
        value.tmax = f32::INFINITY;
        assert_eq!(
            generate_surface_gi_rays(value),
            Err(RayGenError::InvalidTmax)
        );
        value = input();
        value.ray_count = 1;
        assert_eq!(generate_surface_gi_rays(value).unwrap().len(), 1);
    }
}
