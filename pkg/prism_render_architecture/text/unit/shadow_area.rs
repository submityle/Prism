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
        tube_radius: 0.0,
    }
}

fn disk(radii: [f32; 2]) -> AreaLightShape {
    AreaLightShape {
        kind: AreaShapeKind::Disk,
        ..rect(radii)
    }
}

/// A capsule with **no tube**: the degenerate line segment.
fn capsule(half_length: f32) -> AreaLightShape {
    AreaLightShape {
        kind: AreaShapeKind::Capsule,
        length: half_length,
        ..rect([0.05, 0.05])
    }
}

/// A capsule with a real tube radius: the thick emitter whose tube is what a
/// shadow has to soften around.
fn capsule_with_tube(half_length: f32, tube_radius: f32) -> AreaLightShape {
    AreaLightShape {
        kind: AreaShapeKind::Capsule,
        length: half_length,
        tube_radius,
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
    // A tube alone is not a capsule: the quadrature sweeps a segment, so a
    // zero-length axis would sample a ring instead of an emitter.
    assert!(capsule_with_tube(0.0, 0.5).orthonormal().is_none());
    assert!(capsule_with_tube(2.0, f32::NAN)
        .with_center([0.0, 1.0, 0.0])
        .orthonormal()
        .is_none());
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
    for shape in [
        rect([1.0, 0.5]),
        disk([1.0, 0.5]),
        capsule(2.0),
        capsule_with_tube(2.0, 0.4),
    ] {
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
                    // `right` is +x and the tube is swept in the y/z
                    // cross-section, so a sample is exactly `tube_radius` off
                    // the axis (zero for the degenerate line).
                    let along = sample[0] - shape.center[0];
                    assert!(along.abs() <= shape.length + 1.0e-6, "{along}");
                    let radial_y = sample[1] - shape.center[1];
                    let radial_z = sample[2] - shape.center[2];
                    let radial = (radial_y * radial_y + radial_z * radial_z).sqrt();
                    assert!(
                        (radial - shape.tube_radius).abs() <= 1.0e-6,
                        "{radial} vs tube {}",
                        shape.tube_radius
                    );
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
fn a_capsule_carries_its_tube_through_area_bounds_and_radius() {
    let thin = capsule(2.0).orthonormal().expect("the segment is well formed");
    let thick = capsule_with_tube(2.0, 0.5)
        .orthonormal()
        .expect("the tube is well formed");
    // `2 * length * 2 * tube + pi * tube^2`.
    let expected = 4.0 * 2.0 * 0.5 + core::f32::consts::PI * 0.25;
    assert!(
        (thick.area() - expected).abs() <= 1.0e-5 * expected,
        "{} vs {expected}",
        thick.area()
    );
    // The thin limit is the segment's one-dimensional measure, exactly.
    assert_eq!(thin.area(), 4.0);
    assert_eq!(thin.emitter_radius(), 2.0);
    assert_eq!(thick.emitter_radius(), 2.5);

    // The tube inflates the bounds on *every* axis, not just the in-plane ones.
    let (thin_min, thin_max) = thin.bounds();
    let (thick_min, thick_max) = thick.bounds();
    let half = [
        (thick_max[0] - thick_min[0]) * 0.5,
        (thick_max[1] - thick_min[1]) * 0.5,
        (thick_max[2] - thick_min[2]) * 0.5,
    ];
    assert!((half[0] - 2.5).abs() <= 1.0e-6, "{half:?}");
    assert!((half[1] - 0.5).abs() <= 1.0e-6, "{half:?}");
    assert!((half[2] - 0.5).abs() <= 1.0e-6, "{half:?}");
    for axis in 0..3 {
        assert!(thick_min[axis] <= thin_min[axis] + 1.0e-6);
        assert!(thick_max[axis] >= thin_max[axis] - 1.0e-6);
    }

    // `emitter_radius` is the bounding radius of the samples it bounds.
    let mut farthest = 0.0_f32;
    for index in 0..64 {
        let sample = area_sample_position(thick, area_sample_uv(index, 64));
        let d = [
            sample[0] - thick.center[0],
            sample[1] - thick.center[1],
            sample[2] - thick.center[2],
        ];
        farthest = farthest.max((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
    }
    assert!(farthest <= thick.emitter_radius() + 1.0e-6, "{farthest}");
}

#[test]
fn a_zero_tube_capsule_is_the_plain_line_segment() {
    let thin = capsule(2.0).orthonormal().expect("the segment is well formed");
    assert_eq!(thin.tube_radius, 0.0);
    assert_eq!(thin.area(), 4.0);
    assert_eq!(thin.emitter_radius(), 2.0);
    // The bounds collapse onto the axis: no thickness left on either
    // cross-section axis.
    let (min, max) = thin.bounds();
    assert_eq!(min[1], max[1]);
    assert_eq!(min[2], max[2]);
    for index in 0..64 {
        let sample = area_sample_position(thin, area_sample_uv(index, 64));
        assert_eq!(sample[1], thin.center[1]);
        assert_eq!(sample[2], thin.center[2]);
        assert!((sample[0] - thin.center[0]).abs() <= 2.0 + 1.0e-6);
    }
    // Bit-for-bit determinism: the degenerate branch must not drift between
    // calls, and it is the same quadrature the thick capsule falls back to.
    let occluders = [slab(0.5, 0.5, 1.0)];
    let first = area_visibility_reference(RECEIVER, RECEIVER_NORMAL, thin, &occluders, 16);
    let again = area_visibility_reference(RECEIVER, RECEIVER_NORMAL, thin, &occluders, 16);
    assert_eq!(first.visibility.to_bits(), again.visibility.to_bits());
    assert!(first.visibility > 0.0 && first.visibility < 1.0);
}

#[test]
fn the_tube_samples_sweep_the_whole_cross_section() {
    let shape = capsule_with_tube(1.5, 0.5)
        .orthonormal()
        .expect("the tube is well formed");
    let mut quadrants = [false; 4];
    let mut min_along = f32::INFINITY;
    let mut max_along = f32::NEG_INFINITY;
    for index in 0..64 {
        let sample = area_sample_position(shape, area_sample_uv(index, 64));
        let along = sample[0] - shape.center[0];
        min_along = min_along.min(along);
        max_along = max_along.max(along);
        let radial_y = sample[1] - shape.center[1];
        let radial_z = sample[2] - shape.center[2];
        let quadrant = usize::from(radial_y >= 0.0) * 2 + usize::from(radial_z >= 0.0);
        quadrants[quadrant] = true;
    }
    // "Along the axis **and** around it": all four cross-section quadrants are
    // sampled, and the axial span reaches both ends. A single-angle sweep
    // (the pre-tube behaviour) would leave half of them empty.
    assert!(quadrants.iter().all(|hit| *hit), "{quadrants:?}");
    assert!(min_along < -1.4, "{min_along}");
    assert!(max_along > 1.4, "{max_along}");
}

#[test]
fn a_thick_tube_softens_what_a_line_blocks() {
    // A blocker narrower than the tube: every line sample is behind it, while
    // the tube's off-axis samples slip past its edge.
    let occluders = [slab(0.5, 0.5, 0.1)];
    let thin = area_visibility_reference(
        RECEIVER,
        RECEIVER_NORMAL,
        capsule(2.0),
        &occluders,
        64,
    )
    .visibility;
    let thick = area_visibility_reference(
        RECEIVER,
        RECEIVER_NORMAL,
        capsule_with_tube(2.0, 0.5),
        &occluders,
        64,
    )
    .visibility;
    assert!(thin > 0.0 && thin < 1.0, "{thin}");
    assert!(thick > thin, "{thick} vs {thin}");
    assert!(thick <= 1.0, "{thick}");
}

#[test]
fn the_tube_radius_widens_the_penumbra_monotonically() {
    // `area()` is monotone once the tube exists; across `0.0` it changes
    // dimension (the segment's length vs the tube's silhouette area), which is
    // why only the thin limit is exempt from the area sweep below.
    let thin = capsule(2.0).orthonormal().expect("the segment is well formed");
    let mut last_area = 0.0_f32;
    let mut last_radius = thin.emitter_radius();
    let mut last_width = penumbra_width(thin.emitter_radius(), 1.0, 2.0);
    assert_eq!(last_width, 2.0, "the thin capsule alone widens to 2 m");
    for tube in [0.05_f32, 0.25, 1.0, 4.0] {
        let shape = capsule_with_tube(2.0, tube)
            .orthonormal()
            .expect("every step of the sweep is well formed");
        assert!(shape.area() > last_area, "{tube}: {}", shape.area());
        assert!(
            shape.emitter_radius() > last_radius,
            "{tube}: {}",
            shape.emitter_radius()
        );
        let width = penumbra_width(shape.emitter_radius(), 1.0, 2.0);
        assert!(width > last_width, "{tube}: {width} vs {last_width}");
        last_area = shape.area();
        last_radius = shape.emitter_radius();
        last_width = width;
    }
    // From above, the silhouette area approaches the segment's `4 * length *
    // tube` term, i.e. the tube term is not a step function of its own.
    let tiny = capsule_with_tube(2.0, 1.0e-3)
        .orthonormal()
        .expect("a hair-thin tube is still well formed");
    assert!((tiny.area() - 8.0e-3).abs() <= 1.0e-5, "{}", tiny.area());
    // The texel-space kernel carries the same monotonicity.
    let thin = penumbra_kernel(2.0, 1.0, 2.0, 0.01, 512.0);
    let thick = penumbra_kernel(3.0, 1.0, 2.0, 0.01, 512.0);
    assert!(thick.texels > thin.texels);
    assert!(!thin.clamped && !thick.clamped);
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

/// The kernel's frame is the emitter's own outline, not its bounding circle.
///
/// This is the CPU half of "the penumbra keeps the emitter's shape": the frame
/// names the outline's two extents per kind, and its `reach` is exactly the
/// scalar `emitter_radius` the slot publishes, so the scalar and the frame
/// cannot describe two different emitters.
#[test]
fn the_kernel_frame_is_the_emitters_own_outline() {
    for (shape, layout, axis, cross) in [
        (rect([1.0, 0.5]), TapLayout::Grid, 1.0f32, 0.5f32),
        (disk([2.0, 1.0]), TapLayout::Disc, 2.0, 1.0),
        (capsule_with_tube(1.0, 0.5), TapLayout::Grid, 1.5, 0.5),
        (capsule(2.0), TapLayout::Grid, 2.0, 0.0),
    ] {
        let frame = penumbra_tap_frame(shape);
        assert_eq!(frame.layout, layout, "{shape:?} layout");
        assert_eq!(frame.half_axis.to_bits(), axis.to_bits(), "{shape:?} axis");
        assert_eq!(frame.half_cross.to_bits(), cross.to_bits(), "{shape:?} cross");
        // The scalar the slot carries and the frame's largest extent are the
        // same number: a plan that publishes one and renders the other would
        // filter an emitter it never fitted.
        assert_eq!(
            frame.reach().to_bits(),
            shape.emitter_radius().to_bits(),
            "{shape:?} reach"
        );
        let scale = frame.scale();
        assert!(scale[0] <= 1.0 && scale[1] <= 1.0);
        assert_eq!(scale[0].to_bits(), 1.0f32.to_bits());
    }
    // A square rectangle has no anisotropy to express; a capsule with a tube
    // has three to one.
    let square = penumbra_tap_frame(rect([1.0, 1.0])).scale();
    assert_eq!(square, [1.0, 1.0]);
    let capsule_scale = penumbra_tap_frame(capsule_with_tube(1.0, 0.5)).scale();
    assert!(
        capsule_scale[0] / capsule_scale[1] >= 2.5,
        "a capsule's kernel must be anisotropic: {capsule_scale:?}"
    );
}

/// The taps cover the frame they are given: the grid reaches both outlines,
/// the disc never leaves its circle, and neither repeats a tap.
#[test]
fn the_kernel_taps_cover_their_frame() {
    for count in [8u32, 16] {
        // A grid lands on the outline's outermost extent, which is what makes
        // the kernel's reach the emitter instead of a shrunken copy.
        let grid: Vec<[f32; 2]> = (0..count)
            .map(|index| penumbra_tap_uv(TapLayout::Grid, index, count))
            .collect();
        assert_eq!(grid.len(), count as usize);
        for axis in 0..2 {
            let reach = grid
                .iter()
                .map(|tap| tap[axis].abs())
                .fold(0.0f32, f32::max);
            assert_eq!(
                reach.to_bits(),
                1.0f32.to_bits(),
                "count {count} axis {axis} must reach the outline"
            );
        }
        // A rectangle's taps have to reach its four corners, not only its axes:
        // a grid that skipped a corner would round the outline off.
        for corner in [[-1.0f32, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
            assert!(
                grid.contains(&corner),
                "count {count} must place a tap on the corner {corner:?}"
            );
        }
        for (index, tap) in grid.iter().enumerate() {
            assert!(tap[0].abs() <= 1.0 && tap[1].abs() <= 1.0, "{tap:?} outside the frame");
            for other in &grid[index + 1..] {
                assert_ne!(tap, other, "count {count} repeats a cell");
            }
            assert_eq!(
                penumbra_tap_uv(TapLayout::Grid, index as u32, count),
                *tap,
                "the layout must be deterministic"
            );
        }
        // The disc stays inside the unit circle and still fills it: the taps
        // are area-uniform, so the outermost one approaches the rim.
        let disc: Vec<[f32; 2]> = (0..count)
            .map(|index| penumbra_tap_uv(TapLayout::Disc, index, count))
            .collect();
        let mut outermost = 0.0f32;
        let mut quadrant = [false; 4];
        for tap in &disc {
            let radius = (tap[0] * tap[0] + tap[1] * tap[1]).sqrt();
            assert!(radius < 1.0, "{tap:?} radius {radius}");
            outermost = outermost.max(radius);
            let corner = usize::from(tap[0] >= 0.0) + 2 * usize::from(tap[1] >= 0.0);
            quadrant[corner] = true;
        }
        assert!(
            outermost > 0.9,
            "count {count} disc must fill its circle, reached {outermost}"
        );
        // A disc's own outline is its rim, and the rim is sampled uniformly by
        // area, so the ellipse an anisotropic frame draws is covered all the way
        // round instead of at four axis-aligned points: every quadrant carries
        // taps, and the outermost one is within a tenth of the semi-axis.
        assert!(
            quadrant.iter().all(|hit| *hit),
            "count {count} disc must cover all four quadrants, got {quadrant:?}"
        );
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
