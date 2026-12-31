//! Unit tests for the point-light (cube) shadow policy.
//!
//! The tests are pure: no device, no atlas. They pin the parts a GPU twin must
//! reproduce — face selection, the projection, the bias, and the visibility
//! oracle — because a wrong face table shows up in a frame as a lit seam rather
//! than as a test failure.

use crate::lighting::shadow_area::Occluder;
use crate::lighting::shadow_point::{
    CubeFace, POINT_SHADOW_FACE_COUNT, PointFaceProjection, point_face_projection,
    point_face_matrix, point_hardware_depth, point_linearize_depth, point_near_plane,
    point_shadow_bias, point_visibility_reference, punctual_far_plane, spot_cone_cosines,
};

fn occluder(min: [f32; 3], max: [f32; 3]) -> Occluder {
    Occluder { min, max }
}

#[test]
fn every_axis_maps_to_its_own_face() {
    assert_eq!(
        CubeFace::of_direction([1.0, 0.0, 0.0]),
        Some(CubeFace::PositiveX)
    );
    assert_eq!(
        CubeFace::of_direction([-1.0, 0.0, 0.0]),
        Some(CubeFace::NegativeX)
    );
    assert_eq!(
        CubeFace::of_direction([0.0, 2.0, 0.0]),
        Some(CubeFace::PositiveY)
    );
    assert_eq!(
        CubeFace::of_direction([0.0, -3.0, 0.0]),
        Some(CubeFace::NegativeY)
    );
    assert_eq!(
        CubeFace::of_direction([0.0, 0.0, 0.5]),
        Some(CubeFace::PositiveZ)
    );
    assert_eq!(
        CubeFace::of_direction([0.0, 0.0, -0.5]),
        Some(CubeFace::NegativeZ)
    );
}

#[test]
fn the_major_axis_wins_over_the_other_two() {
    // `x` dominates, so the receiver belongs to +X even though `z` is large.
    assert_eq!(
        CubeFace::of_direction([1.0, 0.9, 0.9]),
        Some(CubeFace::PositiveX)
    );
    assert_eq!(
        CubeFace::of_direction([0.2, -0.7, 0.3]),
        Some(CubeFace::NegativeY)
    );
}

#[test]
fn exact_ties_resolve_in_atlas_order() {
    // The `ALL` order is the tie-breaker, which keeps a receiver on a cube edge
    // from flipping faces as the camera moves.
    assert_eq!(
        CubeFace::of_direction([1.0, 1.0, 0.0]),
        Some(CubeFace::PositiveX)
    );
    assert_eq!(
        CubeFace::of_direction([0.0, 1.0, 1.0]),
        Some(CubeFace::PositiveY)
    );
    assert_eq!(
        CubeFace::of_direction([-1.0, -1.0, 0.0]),
        Some(CubeFace::NegativeX)
    );
}

#[test]
fn degenerate_directions_have_no_face() {
    assert_eq!(CubeFace::of_direction([0.0, 0.0, 0.0]), None);
    assert_eq!(CubeFace::of_direction([f32::NAN, 0.0, 1.0]), None);
    assert_eq!(CubeFace::of_direction([0.0, f32::INFINITY, 0.0]), None);
}

#[test]
fn the_axis_triple_is_orthonormal_and_right_handed() {
    for face in CubeFace::ALL {
        let forward = face.forward();
        let up = face.up();
        let right = face.right();
        for axis in [forward, up, right] {
            let length_squared = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
            assert!(
                (length_squared - 1.0).abs() <= 1.0e-6,
                "{face:?} axis is not unit: {axis:?}"
            );
        }
        for (a, b) in [(forward, up), (forward, right), (up, right)] {
            let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            assert!(dot.abs() <= 1.0e-6, "{face:?} axes are not orthogonal");
        }
        // `right == forward × up`, the view-space +X of a right-handed camera
        // looking down `forward`.
        let cross = [
            forward[1] * up[2] - forward[2] * up[1],
            forward[2] * up[0] - forward[0] * up[2],
            forward[0] * up[1] - forward[1] * up[0],
        ];
        for index in 0..3 {
            assert!(
                (cross[index] - right[index]).abs() <= 1.0e-6,
                "{face:?} is not right handed"
            );
        }
    }
}

#[test]
fn the_faces_are_distinct_and_layers_follow_atlas_order() {
    let mut offsets = Vec::new();
    for (ordinal, face) in CubeFace::ALL.iter().enumerate() {
        assert_eq!(face.index(), ordinal);
        offsets.push(face.layer_offset(16));
    }
    assert_eq!(
        offsets,
        (16..16 + POINT_SHADOW_FACE_COUNT).collect::<Vec<_>>()
    );
    // A planner that runs out of layers must clamp rather than wrap onto
    // another light's face.
    assert_eq!(CubeFace::NegativeZ.layer_offset(usize::MAX - 1), usize::MAX);
}

#[test]
fn a_point_on_the_face_axis_lands_in_the_centre() {
    let projection = point_face_projection([0.0, 0.0, 0.0], [4.0, 0.0, 0.0], 16.0)
        .expect("the +X axis is a valid receiver");
    assert_eq!(projection.face, CubeFace::PositiveX);
    assert!((projection.uv[0] - 0.5).abs() <= 1.0e-6);
    assert!((projection.uv[1] - 0.5).abs() <= 1.0e-6);
    assert!((projection.axis_distance - 4.0).abs() <= 1.0e-6);
    assert!(projection.depth > 0.0 && projection.depth < 1.0);
}

#[test]
fn the_projection_stays_inside_the_face_for_every_covered_point() {
    // A 90° face covers exactly the directions whose major axis it owns, so
    // every point it selects must project into the image.
    let mut covered = 0_u32;
    let near = point_near_plane(64.0);
    for x in -4..=4 {
        for y in -4..=4 {
            for z in -4..=4 {
                let point = [x as f32, y as f32, z as f32];
                let axis = point
                    .iter()
                    .fold(0.0_f32, |best, value| best.max(value.abs()));
                if axis <= near {
                    // Inside the near plane: no face can sample it, which the
                    // dedicated near-plane test below pins down.
                    continue;
                }
                let projection = point_face_projection([0.0; 3], point, 64.0)
                    .expect("a non-degenerate point inside the far plane projects");
                assert!(
                    (-1.0e-6..=1.0 + 1.0e-6).contains(&projection.uv[0])
                        && (-1.0e-6..=1.0 + 1.0e-6).contains(&projection.uv[1]),
                    "{point:?} projected outside its face: {:?}",
                    projection.uv
                );
                assert!((0.0..=1.0).contains(&projection.depth));
                covered += 1;
            }
        }
    }
    // 9^3 grid minus the 3^3 box whose major axis is within the near plane.
    assert_eq!(covered, 702);
}

#[test]
fn depth_grows_with_distance_and_clamps_at_the_planes() {
    let far = 64.0;
    let near = point_near_plane(far);
    assert!((near - far / 64.0).abs() <= 1.0e-6);

    let close = point_face_projection([0.0; 3], [0.0, 0.0, -(near * 1.5)], far)
        .expect("just past the near plane");
    let mid = point_face_projection([0.0; 3], [0.0, 0.0, -(far * 0.5)], far)
        .expect("mid face");
    assert!(close.depth < mid.depth);

    // The near plane itself and anything behind it are rejected: a receiver at
    // the near plane cannot be sampled without self-shadowing.
    assert!(point_face_projection([0.0; 3], [0.0, 0.0, -near], far).is_none());
    assert!(point_face_projection([0.0; 3], [0.0, 0.0, -(near * 0.5)], far).is_none());
    // Beyond the far plane the light does not reach the receiver at all.
    assert!(point_face_projection([0.0; 3], [0.0, 0.0, -(far * 1.01)], far).is_none());
}

#[test]
fn a_receiver_on_the_light_or_with_an_infinite_component_is_rejected() {
    assert!(point_face_projection([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 16.0).is_none());
    assert!(point_face_projection([0.0; 3], [f32::NAN, 0.0, 1.0], 16.0).is_none());
    assert!(point_face_projection([f32::INFINITY, 0.0, 0.0], [0.0, 0.0, 1.0], 16.0).is_none());
}

#[test]
fn the_bias_scales_with_slope_and_recovers_from_bad_input() {
    let texel = 0.01;
    let head_on = point_shadow_bias(10.0, texel, 1.0);
    assert!((head_on - texel).abs() <= 1.0e-6, "head-on bias is one texel");

    let sloped = point_shadow_bias(10.0, texel, 0.5);
    // tan(60°) == sqrt(3), so the bias is (1 + sqrt(3)) texels.
    let expected = texel * (1.0 + 3.0_f32.sqrt());
    assert!((sloped - expected).abs() <= 1.0e-6);

    // The slope ceiling keeps a grazing receiver from detaching its contact
    // shadow: the bias stops growing past eight texels.
    let grazing = point_shadow_bias(10.0, texel, 1.0e-3);
    assert!((grazing - texel * 9.0).abs() <= 1.0e-6);

    assert_eq!(point_shadow_bias(0.0, texel, 1.0), 0.0);
    assert_eq!(point_shadow_bias(f32::NAN, texel, 1.0), 0.0);
    assert_eq!(point_shadow_bias(10.0, 0.0, 1.0), 0.0);
    assert_eq!(point_shadow_bias(10.0, f32::NAN, 1.0), 0.0);
}

#[test]
fn the_visibility_oracle_reports_an_occluder_between_light_and_receiver() {
    let light = [0.0, 4.0, 0.0];
    let surface = [0.0, 0.0, 0.0];
    let empty: [Occluder; 0] = [];
    assert_eq!(point_visibility_reference(light, surface, &empty, 0.0), 1.0);

    // A box on the segment blocks.
    let blocker = occluder([-1.0, 1.5, -1.0], [1.0, 2.5, 1.0]);
    assert_eq!(
        point_visibility_reference(light, surface, &[blocker], 0.0),
        0.0
    );

    // The same box moved past the receiver blocks nothing.
    let behind = occluder([-1.0, -2.5, -1.0], [1.0, -1.5, 1.0]);
    assert_eq!(
        point_visibility_reference(light, surface, &[behind], 0.0),
        1.0
    );

    // A box beside the segment does not block.
    let beside = occluder([3.0, 1.5, 3.0], [4.0, 2.5, 4.0]);
    assert_eq!(
        point_visibility_reference(light, surface, &[beside], 0.0),
        1.0
    );
}

#[test]
fn the_bias_absorbs_a_contact_occluder() {
    // A surface-thin occluder sitting just in front of the receiver is exactly
    // the self-intersection a cube map shows as acne.
    let light = [0.0, 4.0, 0.0];
    let surface = [0.0, 0.0, 0.0];
    let contact = occluder([-1.0, 0.01, -1.0], [1.0, 0.02, 1.0]);
    assert_eq!(
        point_visibility_reference(light, surface, &[contact], 0.0),
        0.0,
        "the geometric answer treats the thin box as a blocker"
    );
    assert_eq!(
        point_visibility_reference(light, surface, &[contact], 0.1),
        1.0,
        "a bias larger than the gap has to absorb it"
    );
    // A bias larger than the whole distance cannot invert the trace.
    assert_eq!(
        point_visibility_reference(light, surface, &[contact], 1.0e6),
        1.0
    );
}

#[test]
fn a_receiver_on_the_light_is_visible() {
    let empty: [Occluder; 0] = [];
    assert_eq!(point_visibility_reference([1.0; 3], [1.0; 3], &empty, 0.0), 1.0);
    assert_eq!(
        point_visibility_reference([f32::NAN; 3], [0.0; 3], &empty, 0.0),
        1.0
    );
}

#[test]
fn a_projection_round_trips_through_the_face_centre() {
    // Every face's axis must project to the centre and back to itself, which is
    // the invariant a seam test relies on.
    for face in CubeFace::ALL {
        let forward = face.forward();
        let point = [forward[0] * 7.0, forward[1] * 7.0, forward[2] * 7.0];
        let PointFaceProjection { face: chosen, uv, .. } =
            point_face_projection([0.0; 3], point, 32.0).expect("axis point projects");
        assert_eq!(chosen, face);
        assert!((uv[0] - 0.5).abs() <= 1.0e-6);
        assert!((uv[1] - 0.5).abs() <= 1.0e-6);
    }
}

#[test]
fn a_spot_cone_inverts_the_shader_ramp_exactly() {
    // The direct-light shader ramps `dot * scale + offset` from 0 at the outer
    // angle to 1 at the inner one; the two values below are what a 20° inner /
    // 25° outer spot compiles to.
    let cos_inner = 0.9_f32;
    let cos_outer = 0.8_f32;
    let scale = 1.0 / (cos_inner - cos_outer);
    let offset = -cos_outer * scale;
    let (inner, outer) = spot_cone_cosines(scale, offset).expect("a real ramp inverts");
    assert!((inner - cos_inner).abs() <= 1.0e-5);
    assert!((outer - cos_outer).abs() <= 1.0e-5);
    assert!(inner > outer);
}

#[test]
fn a_degenerate_spot_ramp_has_no_cone() {
    // An omnidirectional point light carries `spot_scale == 0`.
    assert_eq!(spot_cone_cosines(0.0, -1.0), None);
    assert_eq!(spot_cone_cosines(-1.0, -1.0), None);
    assert_eq!(spot_cone_cosines(f32::NAN, 0.0), None);
    assert_eq!(spot_cone_cosines(1.0, f32::INFINITY), None);
    // A 90° ramp with a needle inner cone is still a cone: the shader turns
    // the light off exactly at the face axis' horizon.
    let (inner, outer) = spot_cone_cosines(1.0, 0.0).expect("a 90 degree cone is valid");
    assert!((inner - 1.0).abs() <= 1.0e-6);
    assert!(outer.abs() <= 1.0e-6);
    // A ramp whose outer cosine is above 1 has no cutoff at all; one
    // perspective layer cannot cover it.
    assert_eq!(spot_cone_cosines(1.0, -2.0), None);
    // A ramp that reaches 1 beyond the axis saturates its inner cosine at 1:
    // the spot has a hard core instead of a soft inner edge. That is a valid
    // cone, not a degenerate one.
    let (inner, outer) = spot_cone_cosines(1.0, -0.5).expect("a saturated ramp is a cone");
    assert!((inner - 1.0).abs() <= 1.0e-6);
    assert!((outer - 0.5).abs() <= 1.0e-6);
}

#[test]
fn a_wide_spot_cone_keeps_a_negative_outer_cosine() {
    // A 120° spot has cos_outer = -0.5; that is still a cone and must not be
    // clamped into a hemisphere-sized frustum silently.
    let cos_inner = 0.0_f32;
    let cos_outer = -0.5_f32;
    let scale = 1.0 / (cos_inner - cos_outer);
    let offset = -cos_outer * scale;
    let (inner, outer) = spot_cone_cosines(scale, offset).expect("wide cones invert");
    assert!((inner - cos_inner).abs() <= 1.0e-5);
    assert!((outer - cos_outer).abs() <= 1.0e-5);
}

#[test]
fn the_far_plane_falls_back_only_for_a_missing_range() {
    assert!((punctual_far_plane(12.0) - 12.0).abs() <= 1.0e-6);
    assert_eq!(punctual_far_plane(0.0), crate::lighting::shadow_point::POINT_SHADOW_DEFAULT_FAR);
    assert_eq!(punctual_far_plane(-3.0), crate::lighting::shadow_point::POINT_SHADOW_DEFAULT_FAR);
    assert_eq!(punctual_far_plane(f32::NAN), crate::lighting::shadow_point::POINT_SHADOW_DEFAULT_FAR);
}

#[test]
fn hardware_depth_and_linear_distance_round_trip() {
    let far = 64.0;
    let near = point_near_plane(far);
    // The near plane maps to 0 and the far plane to 1.
    assert!(point_hardware_depth(near, far).abs() <= 1.0e-5);
    assert!((point_hardware_depth(far, far) - 1.0).abs() <= 1.0e-5);
    for distance in [near * 1.1, 2.0, 7.5, 16.0, 31.0, 63.0] {
        let hardware = point_hardware_depth(distance, far);
        assert!(
            point_linearize_depth(hardware, far) - distance < 1.0e-2,
            "distance {distance} did not survive the round trip"
        );
    }
    // A missing depth (cleared to 1) linearizes to the far plane, not to NaN.
    assert!((point_linearize_depth(1.0, far) - far).abs() <= 1.0e-2);
}

#[test]
fn the_face_matrix_agrees_with_the_analytic_projection() {
    // The caster writes with the matrix and the sampler reads with the analytic
    // projection; if the two disagree the shadow slides off its occluder.
    let far = 64.0;
    let near = point_near_plane(far);
    let mut checked = 0_u32;
    for face in CubeFace::ALL {
        let matrix = prism_math::Mat4::from_cols_array(&point_face_matrix([0.0; 3], face, far));
        let forward = face.forward();
        for step in 0..9 {
            // A point inside the face: some offset along the two other axes.
            let s = (step as f32 - 4.0) * 0.1;
            let right = face.right();
            let up = face.up();
            let distance = 8.0;
            let point = [
                forward[0] * distance + right[0] * s * distance + up[0] * s * 0.5 * distance,
                forward[1] * distance + right[1] * s * distance + up[1] * s * 0.5 * distance,
                forward[2] * distance + right[2] * s * distance + up[2] * s * 0.5 * distance,
            ];
            let clip = matrix.mul_vec4(prism_math::Vec4::new(point[0], point[1], point[2], 1.0));
            let ndc = [clip.x / clip.w, clip.y / clip.w, clip.z / clip.w];
            let analytic =
                point_face_projection([0.0; 3], point, far).expect("a point inside the face");
            let uv = [0.5 + 0.5 * ndc[0], 0.5 - 0.5 * ndc[1]];
            assert!(
                (uv[0] - analytic.uv[0]).abs() <= 1.0e-4 && (uv[1] - analytic.uv[1]).abs() <= 1.0e-4,
                "{face:?} uv mismatch: matrix {uv:?} analytic {:?}",
                analytic.uv
            );
            assert!(
                (ndc[2] - point_hardware_depth(analytic.axis_distance, far)).abs() <= 1.0e-4,
                "{face:?} depth mismatch"
            );
            assert!(analytic.axis_distance > near);
            checked += 1;
        }
    }
    assert_eq!(checked, 54);
}
