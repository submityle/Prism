//! Tests for the area-light soft shadow policy (`lighting::shadow_area`).
//!
//! These are D1 (CPU reference) tests: they pin the penumbra monotonicity, the
//! quadrature's geometric behaviour, and the determinism a GPU twin must match.
//! They deliberately avoid "looks about right" thresholds where an exact value
//! is available (unoccluded → exactly 1.0, occluded → exactly 0.0).

use super::*;

fn rect(half_extent: [f32; 2]) -> AreaLightShape {
    AreaLightShape {
        kind: AreaShapeKind::Rect,
        center: [0.0, 1.0, 0.0],
        normal: [0.0, -1.0, 0.0],
        right: [1.0, 0.0, 0.0],
        up: [0.0, 0.0, 1.0],
        half_extent,
        length: 0.0,
    }
}

fn disk(radii: [f32; 2]) -> AreaLightShape {
    AreaLightShape {
        kind: AreaShapeKind::Disk,
        ..rect(radii)
    }
}

fn capsule(half_length: f32) -> AreaLightShape {
    AreaLightShape {
        kind: AreaShapeKind::Capsule,
        length: half_length,
        ..rect([0.05, 0.05])
    }
}

fn slab(y: f32, half_x: f32, half_z: f32) -> Occluder {
    Occluder {
        min: [-half_x, y - 0.01, -half_z],
        max: [half_x, y + 0.01, half_z],
    }
}

/// A blocker sitting at `y` whose half extent along x is offset by `center_x`.
fn slab_at(y: f32, center_x: f32, half_x: f32, half_z: f32) -> Occluder {
    Occluder {
        min: [center_x - half_x, y - 0.01, -half_z],
        max: [center_x + half_x, y + 0.01, half_z],
    }
}

const RECEIVER: [f32; 3] = [0.0, 0.0, 0.0];
const RECEIVER_NORMAL: [f32; 3] = [0.0, 1.0, 0.0];

#[test]
fn penumbra_is_zero_at_contact_and_grows_with_the_gap() {
    assert_eq!(penumbra_width(0.5, 0.0, 0.0), 0.0);
    assert_eq!(penumbra_width(0.5, 0.5, 0.5), 0.0);
    let near = penumbra_width(0.5, 0.5, 0.6);
    let middle = penumbra_width(0.5, 0.5, 1.0);
    let far = penumbra_width(0.5, 0.5, 2.0);
    assert!(near > 0.0);
    assert!(near < middle, "{near} !< {middle}");
    assert!(middle < far, "{middle} !< {far}");
    // (receiver - blocker) / blocker with radius 0.5.
    assert!((middle - 0.5).abs() < 1.0e-6, "{middle}");
}

#[test]
fn penumbra_is_bounded_and_rejects_non_finite_input() {
    // A background blocker must not make a small emitter swallow the frame.
    let bounded = penumbra_width(0.25, 1.0e-6, 1.0e6);
    assert!(bounded <= 0.25 * 4.0 + 1.0e-6, "{bounded}");
    assert_eq!(penumbra_width(f32::NAN, 1.0, 2.0), 0.0);
    assert_eq!(penumbra_width(0.5, f32::NAN, 2.0), 0.0);
    assert_eq!(penumbra_width(-1.0, 1.0, 2.0), 0.0);
}

/// The texel conversion is the shader's, and its clamp is reported instead of
/// being folded into the width.
#[test]
fn penumbra_kernel_converts_to_texels_and_reports_its_clamp() {
    // The acceptance scene: a 2 m emitter's half-diagonal, a blocker 2 m from it
    // and the receiver at 4 m, on a map whose texel is 7.8 mm at the receiver.
    let texel = 0.007_812_5;
    let kernel = penumbra_kernel(2.0, 2.0, 4.0, texel, 512.0);
    assert_eq!(kernel.width.to_bits(), 2.0f32.to_bits());
    assert_eq!(kernel.texels.to_bits(), 256.0f32.to_bits());
    assert!(!kernel.clamped);
    // The width is the geometry and is never clamped; only the texel count is,
    // and the clamp says so rather than silently sharpening the edge.
    let wide = penumbra_kernel(2.0, 1.0e-3, 64.0, texel, 512.0);
    assert!(wide.clamped);
    assert_eq!(wide.texels.to_bits(), 512.0f32.to_bits());
    assert!(wide.width > 512.0 * texel);
    assert_eq!(
        wide.width.to_bits(),
        penumbra_width(2.0, 1.0e-3, 64.0).to_bits()
    );
    // A contact receiver has a zero-width kernel, and that is not a clamp.
    let contact = penumbra_kernel(2.0, 2.0, 2.0, texel, 512.0);
    assert_eq!(contact.width.to_bits(), 0.0f32.to_bits());
    assert_eq!(contact.texels.to_bits(), 0.0f32.to_bits());
    assert!(!contact.clamped);
    // A degenerate texel size must not divide by zero.
    let degenerate = penumbra_kernel(2.0, 2.0, 4.0, 0.0, 512.0);
    assert_eq!(degenerate.texels.to_bits(), 512.0f32.to_bits());
    assert!(degenerate.clamped);
}

#[test]
fn unoccluded_light_is_exactly_fully_visible() {
    let visible = area_visibility_reference(RECEIVER, RECEIVER_NORMAL, rect([1.0, 1.0]), &[], 16);
    assert_eq!(visible.visibility, 1.0);
    assert_eq!(visible.visible_samples, visible.facing_samples);
    assert_eq!(visible.samples, 16);
    assert!(visible.facing_samples > 0);
}

#[test]
fn fully_covering_occluder_shadows_the_light_completely() {
    let occluders = [slab(0.5, 2.0, 2.0)];
    let visible =
        area_visibility_reference(RECEIVER, RECEIVER_NORMAL, rect([1.0, 1.0]), &occluders, 16);
    assert_eq!(visible.visibility, 0.0);
    assert_eq!(visible.visible_samples, 0);
    assert!(visible.facing_samples > 0);
}

#[test]
fn a_half_covering_occluder_lands_between_the_extremes() {
    // The emitter spans x in [-1, 1]; this blocker covers every ray that lands
    // at x < 0, i.e. exactly the emitter's negative half.
    let occluders = [slab_at(0.5, -1.0, 1.0, 2.0)];
    let visible =
        area_visibility_reference(RECEIVER, RECEIVER_NORMAL, rect([1.0, 1.0]), &occluders, 16);
    // Half the emitter area is open, but grazing points on the blocked side carry
    // more cosine weight, so the visible fraction sits just above one half.
    assert!(
        visible.visibility > 0.5 && visible.visibility < 0.75,
        "{}",
        visible.visibility
    );
    assert!(visible.visible_samples > 0);
    assert!(visible.visible_samples < visible.facing_samples);
}

#[test]
fn visibility_grows_as_the_occluder_recedes_from_the_receiver() {
    // The same finite blocker subtends a much larger solid angle from the
    // receiver when it sits just above it, so it hides more of the emitter;
    // moving it towards the light shrinks its footprint and raises visibility.
    let low = area_visibility_reference(
        RECEIVER,
        RECEIVER_NORMAL,
        rect([1.0, 1.0]),
        &[slab_at(0.1, -0.5, 0.5, 0.5)],
        32,
    );
    let high = area_visibility_reference(
        RECEIVER,
        RECEIVER_NORMAL,
        rect([1.0, 1.0]),
        &[slab_at(0.9, -0.5, 0.5, 0.5)],
        32,
    );
    assert!(
        low.visibility < high.visibility,
        "{} !< {}",
        low.visibility,
        high.visibility
    );
}

#[test]
fn a_receiver_facing_away_from_the_emitter_is_unlit() {
    let visible = area_visibility_reference(RECEIVER, [0.0, -1.0, 0.0], rect([1.0, 1.0]), &[], 8);
    assert_eq!(visible.visibility, 0.0);
    assert_eq!(visible.facing_samples, 0);
    assert!(visible.samples > 0);
}

#[test]
fn degenerate_light_shapes_cannot_cast_a_shadow() {
    assert!(rect([0.0, 1.0]).orthonormal().is_none());
    assert!(rect([1.0, 1.0])
        .with_normal([0.0, 0.0, 0.0])
        .orthonormal()
        .is_none());
    assert!(capsule(0.0).orthonormal().is_none());
    assert!(disk([1.0, 1.0])
        .with_center([f32::NAN, 1.0, 0.0])
        .orthonormal()
        .is_none());
    let unlit = area_visibility_reference(RECEIVER, RECEIVER_NORMAL, rect([0.0, 1.0]), &[], 4);
    assert_eq!(unlit.visibility, 0.0);
}

#[test]
fn the_sample_grid_is_stratified_bounded_and_deterministic() {
    for count in [4_u32, 8, 16, 64] {
        let mut seen = alloc::vec::Vec::new();
        for index in 0..count {
            let uv = area_sample_uv(index, count);
            assert!(uv[0].abs() <= 1.0 && uv[1].abs() <= 1.0, "{uv:?}");
            assert!(
                !seen.iter().any(|other: &[f32; 2]| *other == uv),
                "duplicate sample at {index}/{count}"
            );
            seen.push(uv);
            assert_eq!(uv, area_sample_uv(index, count));
        }
    }
}

#[test]
fn every_sample_lies_on_or_inside_its_light() {
    for shape in [rect([1.0, 0.5]), disk([1.0, 0.5]), capsule(2.0)] {
        let shape = shape.orthonormal().expect("shape is well formed");
        for index in 0..64 {
            let sample = area_sample_position(shape, area_sample_uv(index, 64));
            match shape.kind {
                AreaShapeKind::Rect => {
                    let d = [sample[0] - shape.center[0], sample[2] - shape.center[2]];
                    assert!(d[0].abs() <= shape.half_extent[0] + 1.0e-6);
                    assert!(d[1].abs() <= shape.half_extent[1] + 1.0e-6);
                }
                AreaShapeKind::Disk => {
                    let x = (sample[0] - shape.center[0]) / shape.half_extent[0];
                    let z = (sample[2] - shape.center[2]) / shape.half_extent[1];
                    assert!(x * x + z * z <= 1.0 + 1.0e-6, "{}", x * x + z * z);
                }
                AreaShapeKind::Capsule => {
                    assert!((sample[1] - shape.center[1]).abs() <= 1.0e-6);
                    assert!((sample[2] - shape.center[2]).abs() <= 1.0e-6);
                    assert!((sample[0] - shape.center[0]).abs() <= shape.length + 1.0e-6);
                }
            }
            let (min, max) = shape.bounds();
            for axis in 0..3 {
                assert!(
                    sample[axis] >= min[axis] - 1.0e-6,
                    "{sample:?} below {min:?}"
                );
                assert!(
                    sample[axis] <= max[axis] + 1.0e-6,
                    "{sample:?} above {max:?}"
                );
            }
        }
    }
}

#[test]
fn solid_angle_measure_matches_its_definition() {
    let shape = rect([1.0, 1.0])
        .orthonormal()
        .expect("shape is well formed");
    let sample = area_sample_position(shape, [0.0, 0.0]);
    let pdf = solid_angle_pdf(shape, sample, RECEIVER).expect("front facing sample");
    let to_surface = [
        RECEIVER[0] - sample[0],
        RECEIVER[1] - sample[1],
        RECEIVER[2] - sample[2],
    ];
    let distance_squared = to_surface[0] * to_surface[0]
        + to_surface[1] * to_surface[1]
        + to_surface[2] * to_surface[2];
    let distance = distance_squared.sqrt();
    let cos_light = -to_surface[1] / distance;
    let expected = distance_squared / (cos_light * shape.area());
    assert!(
        (pdf - expected).abs() <= 1.0e-5 * expected,
        "{pdf} vs {expected}"
    );
    // A receiver on the back side of the emitter plane has no measure.
    assert!(solid_angle_pdf(
        shape,
        [0.0, 1.0, 0.0],
        [0.0, 2.0_f32, 0.0].map(|v| v.max(0.0))
    )
    .is_none());
}

#[test]
fn blocker_search_offsets_stay_inside_the_unit_disk() {
    for count in [1_u32, 4, 16, 32] {
        let offsets = blocker_search_offsets(count);
        assert_eq!(offsets.len(), count as usize);
        for offset in &offsets {
            let radius = (offset[0] * offset[0] + offset[1] * offset[1]).sqrt();
            assert!(radius < 1.0, "{offset:?} radius {radius}");
        }
        assert_eq!(offsets, blocker_search_offsets(count));
    }
}

#[test]
fn orthonormal_removes_the_in_plane_normal_component() {
    let skewed = rect([1.0, 1.0]).with_right([1.0, -3.0, 0.5]);
    let shape = skewed.orthonormal().expect("shape is well formed");
    let right = shape.right;
    let up = shape.up;
    let normal = shape.normal;
    assert!((dot3(right, normal)).abs() <= 1.0e-6);
    assert!((dot3(up, normal)).abs() <= 1.0e-6);
    assert!((dot3(right, up)).abs() <= 1.0e-6);
    assert!((length3(right) - 1.0).abs() <= 1.0e-6);
    assert!((length3(up) - 1.0).abs() <= 1.0e-6);
}

#[test]
fn ray_blocked_handles_degenerate_and_missed_boxes() {
    let direction = normalize([0.0, 1.0, 0.0]).expect("up");
    // A plane-thin occluder still blocks.
    assert!(ray_blocked(
        RECEIVER,
        direction,
        2.0,
        &[slab(0.5, 0.0, 0.0)]
    ));
    // Behind the receiver does not block.
    assert!(!ray_blocked(
        RECEIVER,
        direction,
        2.0,
        &[slab(-0.5, 1.0, 1.0)]
    ));
    // Beyond the reach does not block.
    assert!(!ray_blocked(
        RECEIVER,
        direction,
        0.25,
        &[slab(0.5, 1.0, 1.0)]
    ));
    // A parallel ray outside the slab does not block.
    assert!(!ray_blocked(
        [1.5, 0.0, 0.0],
        direction,
        2.0,
        &[slab(0.5, 1.0, 1.0)]
    ));
}

impl AreaLightShape {
    fn with_normal(mut self, normal: [f32; 3]) -> Self {
        self.normal = normal;
        self
    }

    fn with_center(mut self, center: [f32; 3]) -> Self {
        self.center = center;
        self
    }

    fn with_right(mut self, right: [f32; 3]) -> Self {
        self.right = right;
        self
    }
}
