// CPU mirror of the composite's spot-shadow sampling path.
//
// The GPU acceptance test in `shadow_gpu.rs` can only say "the receiver got
// darker" and "a frame with no blocker is bit-identical". This mirror repeats
// the arithmetic of the WGSL in [`crate::shadow::composite::SHADOW_SAMPLING_WGSL`]'s
// spot path — the same cone test, the same range window, the same
// slope-scaled bias, the same 3x3 comparison kernel over a nearest-filtered
// `LessEqual` sampler — so the *decisions* can be checked, not only the
// pixels.
//
// What it deliberately does not re-derive: the fit. `an_spot_fit_...` in
// `composite.rs` covers the projection, and this file starts at
// `shadow_project`, exactly like the area mirror starts at `uv_depth`.
//
// The point of the read counter is the bit-exactness claim in the task: a pixel
// outside the cone or past the range must not touch the shadow map at all, and
// "not at all" is a property of the schedule rather than of the returned
// number, so the mirror counts texel reads instead of trusting `1.0`.

use super::composite::{
    SHADOW_SPOT_MAX_FOV_RADIANS, SHADOW_SPOT_PCF_RADIUS, SHADOW_SPOT_PCF_TAPS, SHADOW_SPOT_SLOTS,
    SHADOW_SPOT_TAP_BUDGET,
};
use prism_math::{Mat4, Vec3};

/// One spot layer, reduced to the fields the sampling path reads.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MirrorSpotSlot {
    /// Composite light-table index that owns this layer.
    light_index: u32,
    /// Atlas layer the matrix and the depth image live in.
    layer: u32,
    /// Cosine of the outer half-angle, decoded from the shader's coefficients.
    cos_outer: f32,
    /// Far plane, which is the light's reach.
    far: f32,
    /// Normalised-depth bias, slope-scaled at sample time like the cascades'.
    depth_bias: f32,
    /// World-space offset along the receiver's normal.
    normal_bias: f32,
}

impl MirrorSpotSlot {
    /// The shader's `slot.near()`: the point-light cube's own near plane.
    fn near(self) -> f32 {
        prism_render_architecture::lighting::shadow_point::point_near_plane(self.far)
    }
}

/// One spot light, reduced to the fields the composite's cone test reads.
#[derive(Clone, Copy, Debug)]
struct MirrorLight {
    position: Vec3,
    /// Emitter-to-scene axis, the same `direction` the WGSL cone test reads.
    axis: Vec3,
    /// `intensity_spot_scale.w`; zero means "a point light, no cone".
    spot_scale: f32,
    /// `direction_spot_offset.w`.
    spot_offset: f32,
    /// `position_range.w`; zero means unbounded.
    range: f32,
}

/// A depth image with the atlas' addressing mode (`ClampToEdge`) and the
/// sampler's filters (`Nearest`, `LessEqual`).
///
/// `reads` counts texel fetches, which is how the tests prove that a sample
/// outside the cone or past the range never reaches the map.
struct MirrorMap {
    resolution: u32,
    data: alloc::vec::Vec<f32>,
    reads: core::cell::Cell<u32>,
}

impl MirrorMap {
    fn new(resolution: u32) -> Self {
        Self {
            resolution,
            data: alloc::vec![f32::INFINITY; (resolution * resolution) as usize],
            reads: core::cell::Cell::new(0),
        }
    }

    /// Writes one layer from a closure over the layer's uv grid.
    fn fill<F: Fn(u32, u32) -> f32>(&mut self, values: F) {
        for y in 0..self.resolution {
            for x in 0..self.resolution {
                let index = (y * self.resolution + x) as usize;
                self.data[index] = values(x, y);
            }
        }
    }

    /// The texel a `textureSampleCompareLevel` with nearest filters fetches.
    ///
    /// `ClampToEdge` clamps the *address*; the composite already returned 1.0
    /// outside the uv square, so clamping here is only the atlas' own behaviour
    /// for the boundary taps of a 3x3 kernel.
    fn compare(&self, uv: [f32; 2], depth: f32) -> f32 {
        self.reads.set(self.reads.get() + 1);
        let x = (uv[0] * self.resolution as f32).floor();
        let y = (uv[1] * self.resolution as f32).floor();
        let max = self.resolution as f32 - 1.0;
        let x = x.clamp(0.0, max) as usize;
        let y = y.clamp(0.0, max) as usize;
        let stored = self.data[y * self.resolution as usize + x];
        // `CompareFunction::LessEqual`: the reference passes when it is not
        // further from the light than what was rendered.
        if depth <= stored {
            1.0
        } else {
            0.0
        }
    }
}

/// The shader's `shadow_project`, including the y flip.
fn project(world_position: Vec3, view_proj: Mat4) -> [f32; 3] {
    let clip = view_proj * world_position.extend(1.0);
    let inverse_w = 1.0 / clip.w;
    let ndc = clip.truncate() * inverse_w;
    [ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z]
}

/// `spot_cos_outer` re-derived from the WGSL's cone expression, so the mirror
/// cannot inherit a decoding bug from the Rust helper it is meant to check.
///
/// The shader computes
/// `cone = clamp(dot(axis, -to_light) * spot_scale + spot_offset, 0, 1)` and
/// `attenuation *= cone * cone`, so the cone opens exactly where that dot
/// product falls to zero: `cos_outer = -spot_offset / spot_scale`.
fn cos_outer(spot_scale: f32, spot_offset: f32) -> Option<f32> {
    if !spot_scale.is_finite() || !spot_offset.is_finite() || spot_scale <= 0.0 {
        return None;
    }
    let cos_inner = ((1.0 - spot_offset) / spot_scale).clamp(-1.0, 1.0);
    let cos_outer = (-spot_offset / spot_scale).clamp(-1.0, 1.0);
    if cos_inner <= cos_outer || cos_outer >= 1.0 {
        return None;
    }
    Some(cos_outer)
}

/// Whether one perspective layer can cover the cone. The mirror answers this
/// itself instead of trusting the fit, because "wider than 170 degrees is not
/// fitted" is the decision that keeps a wide spot from leaking light.
fn fits_one_layer(cos_outer: f32) -> bool {
    let field_of_view = 2.0 * cos_outer.acos();
    field_of_view.is_finite() && field_of_view > 0.0 && field_of_view < SHADOW_SPOT_MAX_FOV_RADIANS
}

/// The three gates the composite must pass before the map is touched, in the
/// shader's order, plus the 3x3 kernel. Returns the visibility and the number
/// of texel reads it cost.
fn visibility(
    slot: Option<MirrorSpotSlot>,
    light: MirrorLight,
    world_position: Vec3,
    normal: Vec3,
    view_proj: Mat4,
    map: &MirrorMap,
) -> (f32, u32) {
    let before = map.reads.get();
    if light.spot_scale == 0.0 {
        return (1.0, 0);
    }
    let Some(slot) = slot else {
        return (1.0, 0);
    };
    let to_light = light.position - world_position;
    let distance_squared = to_light.dot(to_light);
    if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
        return (1.0, 0);
    }
    let to_light_direction = to_light * distance_squared.sqrt().recip();
    if -light.axis.dot(to_light_direction) < slot.cos_outer {
        return (1.0, 0);
    }
    if light.range > 0.0 && distance_squared >= light.range * light.range {
        return (1.0, 0);
    }
    let offset_position = world_position + normal * slot.normal_bias;
    let uv_depth = project(offset_position, view_proj);
    if uv_depth.iter().any(|value| *value < 0.0 || *value > 1.0) {
        return (1.0, map.reads.get() - before);
    }
    let ndotl = normal.dot(to_light_direction).clamp(0.0, 1.0);
    let slope = (1.0 - ndotl * ndotl).max(0.0).sqrt() / ndotl.max(0.15);
    let depth = uv_depth[2] - slot.depth_bias * (1.0 + slope);
    let texel = 1.0 / (map.resolution.max(1) as f32);
    let mut sum = 0.0;
    for y in -SHADOW_SPOT_PCF_RADIUS..=SHADOW_SPOT_PCF_RADIUS {
        for x in -SHADOW_SPOT_PCF_RADIUS..=SHADOW_SPOT_PCF_RADIUS {
            let uv = [
                uv_depth[0] + x as f32 * texel,
                uv_depth[1] + y as f32 * texel,
            ];
            sum += map.compare(uv, depth);
        }
    }
    (sum / SHADOW_SPOT_PCF_TAPS as f32, map.reads.get() - before)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shadow::composite::{ShadowFramePolicy, ShadowSpotLight};

    const RESOLUTION: u32 = 64;

    fn light_at(axis: Vec3, half_angle: f32, range: f32) -> MirrorLight {
        let cos_inner = (half_angle * 0.5).cos();
        let cos_outer_angle = (half_angle).cos();
        let width = cos_inner - cos_outer_angle;
        MirrorLight {
            position: Vec3::new(0.0, 4.0, 0.0),
            axis,
            spot_scale: 1.0 / width,
            spot_offset: -cos_outer_angle / width,
            range,
        }
    }

    fn fitted(light: MirrorLight, resolution: u32) -> (Mat4, MirrorSpotSlot) {
        let planner = ShadowSpotLight::new(
            light.position,
            light.axis,
            light.spot_scale,
            light.spot_offset,
            light.range,
            1.0,
        )
        .expect("a finite cone must fit");
        let plan = ShadowFramePolicy {
            config: crate::shadow::CascadeConfig {
                resolution,
                ..Default::default()
            },
            ..Default::default()
        }
        .plan_with_areas_and_spots(Vec3::new(0.0, 4.0, 6.0), &[], &[planner], &[]);
        assert_eq!(plan.uniforms.spot_slot_count(), 1);
        let slot = *plan
            .uniforms
            .spot_slot(0)
            .expect("the spot must own a slot");
        let base = slot.layer as usize * 16;
        let mut columns = [0.0_f32; 16];
        columns.copy_from_slice(&plan.matrices[base..base + 16]);
        let matrix = Mat4::from_cols_array(&columns);
        (
            matrix,
            MirrorSpotSlot {
                light_index: slot.light_index,
                layer: slot.layer,
                cos_outer: slot.cos_outer,
                far: slot.far,
                depth_bias: slot.depth_bias,
                normal_bias: slot.normal_bias,
            },
        )
    }

    #[test]
    fn the_cone_opens_where_the_shader_s_cone_term_reaches_zero() {
        // The scene builder's own inversion, checked against the WGSL's
        // expression rather than against the Rust helper.
        for outer_degrees in [10.0f32, 30.0, 45.0, 80.0] {
            let light = light_at(Vec3::NEG_Y, outer_degrees.to_radians(), 12.0);
            let decoded =
                cos_outer(light.spot_scale, light.spot_offset).expect("a finite cone decodes");
            assert!(
                (decoded - outer_degrees.to_radians().cos()).abs() < 1.0e-5,
                "{outer_degrees} deg: decoded {decoded}"
            );
            // And the shader's term is exactly zero on that boundary.
            let boundary = decoded;
            let cone = (boundary * light.spot_scale + light.spot_offset).clamp(0.0, 1.0);
            assert!(cone.abs() < 1.0e-5, "the cone term is zero at cos_outer");
        }
        // A point light has no cone to decode, and a cone with no cutoff has no
        // boundary to fit.
        assert_eq!(cos_outer(0.0, -1.0), None);
        assert_eq!(cos_outer(-1.0, -1.0), None);
        assert_eq!(cos_outer(f32::NAN, -1.0), None);
        assert_eq!(cos_outer(1.0, f32::INFINITY), None);
        assert_eq!(cos_outer(1.0, -1.0), None, "no cutoff, no fit");
        // A hemisphere: the boundary is the image plane itself.
        assert_eq!(cos_outer(1.0, 0.0), Some(0.0));
        assert_eq!(cos_outer(1.0, -0.5), Some(0.5));
        // Wider than a hemisphere stays *decodable*: -0.5 is a cone whose
        // half-angle is 120 degrees, and clamping it to a positive cosine would
        // silently narrow the light into a hemisphere.
        assert_eq!(cos_outer(1.0, 0.5), Some(-0.5));
        assert!(
            !fits_one_layer(-0.5),
            "a 120 degree half-angle needs more than one layer"
        );
        // A hemisphere is a 180 degree aperture: still too wide for one layer.
        assert!(
            !fits_one_layer(0.0),
            "a 180 degree aperture needs two layers"
        );
        assert!(fits_one_layer(30.0f32.to_radians().cos()));
        assert!(fits_one_layer(80.0f32.to_radians().cos()));
    }

    #[test]
    fn a_receiver_outside_the_cone_never_reads_the_map() {
        let light = light_at(Vec3::NEG_Y, 20.0f32.to_radians(), 20.0);
        let (view_proj, slot) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        map.fill(|_, _| 0.0);

        // Straight down the axis: inside.
        let inside = Vec3::new(0.0, 2.0, 0.0);
        let (value, reads) = visibility(Some(slot), light, inside, Vec3::Y, view_proj, &map);
        assert_eq!(value, 0.0, "a zero-filled map occludes an inside receiver");
        assert_eq!(reads, SHADOW_SPOT_PCF_TAPS as u32);

        // One metre off the axis two metres below the emitter: 26.6 degrees, so
        // outside the 20 degree cone. Nothing is read and the pixel is
        // unshadowed, however dark the map is.
        let outside = Vec3::new(1.0, 2.0, 0.0);
        assert!(light.axis.dot((light.position - outside).normalize()) < slot.cos_outer);
        let before = map.reads.get();
        let (value, reads) = visibility(Some(slot), light, outside, Vec3::Y, view_proj, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
        assert_eq!(map.reads.get(), before, "the map must not be touched");
    }

    #[test]
    fn a_receiver_past_the_range_never_reads_the_map() {
        let light = light_at(Vec3::NEG_Y, 30.0f32.to_radians(), 8.0);
        let (view_proj, slot) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        map.fill(|_, _| 0.0);

        // Just inside the range: the map occludes, so the pixel is shadowed.
        let near = Vec3::new(0.0, 4.0 - 7.9, 0.0);
        let (value, reads) = visibility(Some(slot), light, near, Vec3::Y, view_proj, &map);
        assert_eq!(value, 0.0);
        assert_eq!(reads, SHADOW_SPOT_PCF_TAPS as u32);

        // Just past it: the attenuation is exactly zero, so the map is not
        // consulted and the pixel stays unshadowed.
        let far = Vec3::new(0.0, 4.0 - 8.1, 0.0);
        let (value, reads) = visibility(Some(slot), light, far, Vec3::Y, view_proj, &map);
        assert_eq!(value, 1.0);
        assert_eq!(reads, 0);
    }

    #[test]
    fn a_point_light_and_an_unshadowed_spot_are_indistinguishable_from_no_map() {
        let light = light_at(Vec3::NEG_Y, 30.0f32.to_radians(), 20.0);
        let (view_proj, slot) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        map.fill(|_, _| 0.0);
        let receiver = Vec3::new(0.0, 2.0, 0.0);

        // No slot (the planner refused the layer), and a point light (scale 0).
        for (slot, light) in [
            (None, light),
            (
                Some(slot),
                MirrorLight {
                    spot_scale: 0.0,
                    ..light
                },
            ),
        ] {
            let (value, reads) = visibility(slot, light, receiver, Vec3::Y, view_proj, &map);
            assert_eq!(value, 1.0);
            assert_eq!(reads, 0);
        }
    }

    #[test]
    fn the_kernel_averages_nine_comparisons_under_a_nearest_sampler() {
        let light = light_at(Vec3::NEG_Y, 30.0f32.to_radians(), 20.0);
        let (view_proj, mut slot) = fitted(light, RESOLUTION);
        // The normal offset is a separate test's subject; leaving it on would
        // move the sample out from under the single blocked texel.
        slot.normal_bias = 0.0;
        let mut map = MirrorMap::new(RESOLUTION);

        // Exactly one texel — the one the centre tap fetches — is an occluder;
        // the other eight taps of the 3x3 kernel see empty space. The result is
        // therefore 8/9 exactly, which no filtered (bilinear) comparison could
        // produce: a linear sampler would blend the blocked texel into its
        // neighbours and land between 8/9 and 1.
        let centre = project(Vec3::new(0.0, 2.0, 0.0), view_proj);
        let blocked_x = (centre[0] * RESOLUTION as f32).floor() as u32;
        let blocked_y = (centre[1] * RESOLUTION as f32).floor() as u32;
        map.fill(|x, y| {
            if x == blocked_x && y == blocked_y {
                centre[2] - 0.05
            } else {
                f32::INFINITY
            }
        });

        let (value, reads) = visibility(
            Some(slot),
            light,
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::Y,
            view_proj,
            &map,
        );
        assert_eq!(reads, SHADOW_SPOT_PCF_TAPS as u32);
        let expected = (SHADOW_SPOT_PCF_TAPS - 1) as f32 / SHADOW_SPOT_PCF_TAPS as f32;
        assert_eq!(
            value.to_bits(),
            expected.to_bits(),
            "one blocked tap out of nine must average to 8/9"
        );
    }

    #[test]
    fn the_slope_scaled_bias_is_what_lifts_a_grazing_receiver() {
        let light = light_at(Vec3::NEG_Y, 30.0f32.to_radians(), 20.0);
        let (view_proj, mut slot) = fitted(light, RESOLUTION);
        let receiver = Vec3::new(0.0, 2.0, 0.0);
        let uv_depth = project(receiver, view_proj);
        // Distances grow monotonically with normalised depth in this convention
        // (`perspective_rh`: near -> 0, far -> 1), so an occluder *closer to the
        // light* stores a **smaller** depth. Getting that backwards is the most
        // common way to make a shadow map look plausible and shadow the wrong
        // side, so the fixture is asserted rather than assumed.
        let blocker_nearer = project(Vec3::new(0.0, 2.5, 0.0), view_proj);
        assert!(
            blocker_nearer[2] < uv_depth[2],
            "a point closer to the light must project to a smaller depth"
        );

        // The blocker sits 0.02 in normalised depth in front of the receiver.
        let mut map = MirrorMap::new(RESOLUTION);
        map.fill(|_, _| uv_depth[2] - 0.02);
        // The normal offset has its own test; here it would move the sample
        // 0.54 m toward the light and swamp the 0.02 depth gap under test.
        slot.normal_bias = 0.0;
        slot.depth_bias = 0.0;
        assert_eq!(
            visibility(Some(slot), light, receiver, Vec3::Y, view_proj, &map).0,
            0.0,
            "an occluder in front of an unbiased receiver must shadow it"
        );
        // A bias larger than the gap moves the reference in front of the
        // occluder, which is the whole point of the subtraction. A sign flip in
        // the WGSL would make this *more* shadowed instead of less, so the flip
        // is what this assertion measures.
        slot.depth_bias = 0.5;
        assert_eq!(
            visibility(Some(slot), light, receiver, Vec3::Y, view_proj, &map).0,
            1.0,
            "a bias larger than the gap must lift the receiver in front of it"
        );
        // A tie must not shadow: `LessEqual` passes, so a receiver exactly on the
        // blocker's surface is lit and the caster's own surface does not self
        // shadow.
        map.fill(|_, _| uv_depth[2]);
        slot.depth_bias = 0.0;
        assert_eq!(
            visibility(Some(slot), light, receiver, Vec3::Y, view_proj, &map).0,
            1.0
        );
    }

    #[test]
    fn the_normal_bias_moves_the_sample_toward_the_light_side() {
        let light = light_at(Vec3::NEG_Y, 30.0f32.to_radians(), 20.0);
        let (view_proj, mut slot) = fitted(light, RESOLUTION);
        let mut map = MirrorMap::new(RESOLUTION);
        map.fill(|_, _| 0.0);
        // Off-axis, so moving toward the light also moves the *projection*:
        // straight under the emitter an offset along +Y would only change depth
        // and the x coordinate would stay at 0.5 either way.
        let receiver = Vec3::new(0.6, 2.0, 0.0);
        // With the receiver offset along +Y (toward the light at y=4) the
        // projection moves toward the emitter, so the uv the kernel reads
        // differs from the unoffset one; the sample must still be occluded here
        // because the blocker covers the whole map.
        slot.normal_bias = 0.05;
        let (value, reads) = visibility(Some(slot), light, receiver, Vec3::Y, view_proj, &map);
        assert_eq!(reads, SHADOW_SPOT_PCF_TAPS as u32);
        assert_eq!(value, 0.0);
        // The offset is *toward the light*, which shows up as a smaller
        // normalised depth: a sign flip would push the sample away from the light
        // and make the receiver shadow itself harder instead of softer. And a
        // zero bias must not perturb the projection at all.
        let unoffset = project(receiver, view_proj);
        let offset = project(receiver + Vec3::Y * slot.normal_bias, view_proj);
        assert_ne!(unoffset[0].to_bits(), offset[0].to_bits());
        assert!(
            offset[2] < unoffset[2],
            "the normal offset must move the sample toward the light: {} vs {}",
            offset[2],
            unoffset[2]
        );
        slot.normal_bias = 0.0;
        assert_eq!(
            project(receiver + Vec3::Y * slot.normal_bias, view_proj)[0].to_bits(),
            unoffset[0].to_bits(),
            "a zero normal bias must reproduce the unoffset projection exactly"
        );
    }

    #[test]
    fn the_spot_slot_and_the_composite_agree_on_the_receiver_cone() {
        // `ShadowSpotLight::new` is the planner's decoder; the mirror's own
        // decode must land on the same cosine, or the composite and the
        // planner would disagree about which pixels the map owns.
        for outer_degrees in [5.0f32, 25.0, 60.0, 89.0] {
            let light = light_at(Vec3::NEG_Y, outer_degrees.to_radians(), 10.0);
            let planner = ShadowSpotLight::new(
                light.position,
                light.axis,
                light.spot_scale,
                light.spot_offset,
                light.range,
                1.0,
            )
            .expect("a finite cone must decode");
            let mirror = cos_outer(light.spot_scale, light.spot_offset).unwrap();
            assert_eq!(planner.cos_outer.to_bits(), mirror.to_bits());
            // The planner delegates to the shared architecture decoder, so the
            // assertion is on the *shader's* ramp: cos_outer is where the cone
            // term reaches zero, with no clamp in between.
            let cone_at_boundary =
                (planner.cos_outer * light.spot_scale + light.spot_offset).clamp(0.0, 1.0);
            assert!(cone_at_boundary.abs() < 1.0e-5);
        }
    }

    #[test]
    fn a_cone_too_wide_for_one_layer_is_refused_instead_of_narrowed() {
        // Half-angle 120 degrees: decodable, but more than one perspective layer
        // would be needed to cover it. The planner must leave the light
        // unshadowed rather than fit a map that covers less than the light and
        // leaks light outside it.
        let light = light_at(Vec3::NEG_Y, 120.0f32.to_radians(), 20.0);
        let cos_outer = cos_outer(light.spot_scale, light.spot_offset).expect("120 deg decodes");
        assert!(
            cos_outer < 0.0,
            "a 120 degree half-angle has a negative cosine"
        );
        let planner = ShadowSpotLight::new(
            light.position,
            light.axis,
            light.spot_scale,
            light.spot_offset,
            light.range,
            1.0,
        )
        .expect("decoding must not depend on the fit");
        let plan = ShadowFramePolicy {
            config: crate::shadow::CascadeConfig {
                resolution: RESOLUTION,
                ..Default::default()
            },
            ..Default::default()
        }
        .plan_with_areas_and_spots(Vec3::new(0.0, 4.0, 6.0), &[], &[planner], &[]);
        assert_eq!(
            plan.spot_candidates, 1,
            "the light still asked for a shadow"
        );
        assert_eq!(
            plan.uniforms.spot_slot_count(),
            0,
            "a cone wider than 170 degrees must not be fitted"
        );
        assert_eq!(plan.layer_count, 0);
    }

    /// The 3x3 kernel is the spot path's whole per-pixel cost, so it has to be
    /// readable off a live frame and pinned to the shader's loop bounds.
    #[test]
    fn the_tap_budget_is_the_shader_s_three_by_three_per_layer() {
        assert_eq!(SHADOW_SPOT_PCF_TAPS, 9);
        assert_eq!(
            SHADOW_SPOT_TAP_BUDGET,
            SHADOW_SPOT_PCF_TAPS * SHADOW_SPOT_SLOTS
        );
        assert_eq!(SHADOW_SPOT_TAP_BUDGET, 72);
        let wgsl = crate::shadow::composite::SHADOW_SAMPLING_WGSL;
        assert!(wgsl.contains("const SHADOW_SPOT_PCF_TAPS: u32 = 9u;"));
        assert!(wgsl.contains("const SHADOW_SPOT_PCF_RADIUS: i32 = 1"));
        assert!(wgsl.contains("return sum / f32(SHADOW_SPOT_PCF_TAPS);"));
        let defaults = crate::stats::RenderFrameStats::default();
        assert_eq!(
            defaults.spot_shadow_tap_budget_per_pixel,
            SHADOW_SPOT_TAP_BUDGET as u32
        );
        let diagnostics = crate::shadow::composite::ShadowDiagnostics::default();
        assert_eq!(
            diagnostics.spot_taps_per_pixel,
            SHADOW_SPOT_TAP_BUDGET as u32
        );
    }
}
