use super::*;
use crate::LightingTriangleRadiance;
use prism_render_architecture::ray_scene::{
    Bvh, BvhBuildConfig, RayHitAttributeRecord, RayHitIdentity, Triangle,
};

const FRAME: u64 = 41;
const GENERATION: u64 = 7;
const MATERIAL: u32 = 3;
const ID: u64 = 101;
const POSITIONS: [[f32; 3]; 3] = [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.5, 0.5]];
const NORMALS: [[f32; 3]; 3] = [[-0.25, 0.0, 1.0], [0.25, 0.0, 1.0], [0.0, 0.0, 1.0]];

fn camera(generation: u32) -> Entity {
    Entity::from_bits((u64::from(generation) << 32) | 1).unwrap()
}

fn view() -> LightingReceiverView {
    LightingReceiverView {
        camera: camera(2),
        clip_from_world: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        extent: [128, 64],
        frame_index: FRAME,
        device_generation: GENERATION,
    }
}

fn surface() -> LightingSurfaceInput {
    LightingSurfaceInput {
        position: [0.0, 0.0, 0.5],
        normal: [0.0, 0.0, 1.0],
        albedo: [0.5; 3],
        ambient: [0.1; 3],
    }
}

// Attribute order follows the builder's reordered primitives, never input order.
fn scene(geometry: &[([[f32; 3]; 3], [[f32; 3]; 3])]) -> Arc<GpuBvhBuffers> {
    let triangles: Vec<_> = geometry
        .iter()
        .enumerate()
        .map(|(id, (p, _))| Triangle::new(p[0], p[1], p[2], id as u32))
        .collect();
    let bvh = Bvh::build_with(
        &triangles,
        BvhBuildConfig {
            max_leaf_primitives: 1,
            ..Default::default()
        },
    );
    let attributes = bvh
        .primitives()
        .iter()
        .map(|triangle| {
            RayHitAttributeRecord::new(
                RayHitIdentity::new(1, triangle.primitive, 1)
                    .with_material_proof(MATERIAL, 1, 1, [0; 5]),
                [[0.0; 2]; 3],
                geometry[triangle.primitive as usize].1,
            )
        })
        .collect();
    Arc::new(
        GpuBvhBuffers::from_bvh(&bvh)
            .with_hit_attributes(attributes)
            .unwrap(),
    )
}

fn input(bvh: Arc<GpuBvhBuffers>, ids: Vec<u64>) -> LightingTraceSceneInput {
    let radiance: Arc<[_]> = bvh
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| LightingTriangleRadiance {
            primitive_id: triangle[9],
            rgb: [1.0; 3],
        })
        .collect::<Vec<_>>()
        .into();
    LightingTraceSceneInput::new(
        bvh,
        ids,
        LightingReceiverFootprints::NativeView {
            reference_camera: Some(view().camera),
        },
        2,
        0.001,
        10.0,
        radiance,
        1,
    )
}

fn fixture() -> LightingTraceSceneInput {
    // Separate leaves prove point-query pruning as well as triangle projection.
    let far = POSITIONS.map(|mut p| {
        p[0] += 4.0;
        p
    });
    let farther = POSITIONS.map(|mut p| {
        p[0] += 8.0;
        p
    });
    input(
        scene(&[(farther, NORMALS), (POSITIONS, NORMALS), (far, NORMALS)]),
        vec![ID],
    )
}

fn prepare(
    cache: &mut ReceiverFootprintCache,
    input: &LightingTraceSceneInput,
    surfaces: &[LightingSurfaceInput],
    view: LightingReceiverView,
    materials: &[u32],
) -> Result<(), TracePreparationError> {
    cache.prepare(
        input,
        surfaces,
        view.frame_index,
        view.device_generation,
        Some(LightingReceiverContext {
            view: Ok(view),
            material_indices: materials,
        }),
    )
}

fn projected(
    view: LightingReceiverView,
    surface: LightingSurfaceInput,
    positions: [[f32; 3]; 3],
    normals: [[f32; 3]; 3],
) -> SurfaceRayGenDifferential {
    projected_receiver_differential(
        view.clip_from_world,
        view.extent,
        surface.position,
        surface.normal,
        positions,
        normals,
    )
    .unwrap()
}

fn assert_unknown(cache: &ReceiverFootprintCache, reason: ReceiverFootprintUnavailable) {
    assert_eq!(cache.get(0), None);
    assert_eq!(cache.report().explicit, 0);
    assert_eq!(cache.report().projected, 0);
    assert_eq!(cache.report().unknown, 1);
    assert_eq!(cache.report().first_unavailable, Some((ID, reason)));
}

#[test]
fn native_view_matches_checked_projection_with_nonzero_pixel_footprint() {
    let input = fixture();
    assert!(
        input.bvh.node_count() > 1,
        "exercise interior-node traversal"
    );
    let expected = projected(view(), surface(), POSITIONS, NORMALS);
    assert_eq!(
        expected.position_derivatives,
        [[1.0 / 64.0, 0.0, 0.0], [0.0, -1.0 / 32.0, 0.0]]
    );
    assert!(expected
        .normal_derivatives
        .iter()
        .flatten()
        .any(|v| *v != 0.0));
    for reference_camera in [None, Some(view().camera)] {
        let input = input
            .clone()
            .with_receiver_footprints(LightingReceiverFootprints::NativeView { reference_camera })
            .unwrap();
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
        assert_eq!(cache.get(0), Some(expected));
        assert_eq!(
            cache.report(),
            ReceiverFootprintReport {
                projected: 1,
                geometry_queries: 1,
                triangle_projections: 1,
                ..Default::default()
            }
        );
    }
}

#[test]
fn explicit_unknown_stays_unknown_and_known_zero_stays_known_without_context() {
    let zero = SurfaceRayGenDifferential {
        position_derivatives: [[0.0; 3]; 2],
        normal_derivatives: [[0.0; 3]; 2],
    };
    let mut input = fixture();
    input.surface_ids = vec![ID, ID + 1, ID + 2];
    input = input
        .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([
            None,
            Some(zero),
            None,
        ])))
        .unwrap();
    let mut cache = ReceiverFootprintCache::default();
    cache
        .prepare(&input, &[surface(); 3], FRAME, GENERATION, None)
        .unwrap();
    assert_eq!(cache.get(0), None);
    assert_eq!(cache.get(1), Some(zero));
    assert_eq!(cache.get(2), None);
    assert_eq!(
        cache.report(),
        ReceiverFootprintReport {
            explicit: 1,
            unknown: 2,
            first_unavailable: Some((ID, ReceiverFootprintUnavailable::ExplicitUnknown)),
            ..Default::default()
        }
    );
    assert!(cache.entries.is_empty());
}

#[test]
fn receiver_normal_material_and_point_mismatches_remain_unknown() {
    let input = fixture();
    let mut wrong_normal = surface();
    wrong_normal.normal = [0.0, 1.0, 0.0];
    let mut outside_triangle = surface();
    outside_triangle.position = [0.49, 0.49, 0.5];
    let mut outside_bounds = surface();
    outside_bounds.position = [-2.0, 0.0, 0.5];
    let mut outside_plane = surface();
    outside_plane.position[2] = 0.6;
    for (surface, material, reason) in [
        (
            wrong_normal,
            MATERIAL,
            ReceiverFootprintUnavailable::Projection(
                ReceiverProjectionError::ReceiverNormalMismatch,
            ),
        ),
        (
            surface(),
            MATERIAL + 1,
            ReceiverFootprintUnavailable::NoMatchingTriangle,
        ),
        (
            outside_triangle,
            MATERIAL,
            ReceiverFootprintUnavailable::NoMatchingTriangle,
        ),
        (
            outside_bounds,
            MATERIAL,
            ReceiverFootprintUnavailable::NoMatchingTriangle,
        ),
        (
            outside_plane,
            MATERIAL,
            ReceiverFootprintUnavailable::NoMatchingTriangle,
        ),
    ] {
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &[surface], view(), &[material]).unwrap();
        assert_unknown(&cache, reason);
        let cold = cache.report();
        prepare(&mut cache, &input, &[surface], view(), &[material]).unwrap();
        assert_eq!(cache.report(), cold, "unknown results are cached too");
    }
}

#[test]
fn coincident_triangles_with_different_normal_derivatives_are_ambiguous() {
    let opposite = NORMALS.map(|mut n| {
        n[0] = -n[0];
        n
    });
    let a = projected(view(), surface(), POSITIONS, NORMALS);
    let b = projected(view(), surface(), POSITIONS, opposite);
    assert_eq!(a.position_derivatives, b.position_derivatives);
    assert_ne!(a.normal_derivatives, b.normal_derivatives);
    for normals in [[NORMALS, opposite], [opposite, NORMALS]] {
        let input = input(
            scene(&[(POSITIONS, normals[0]), (POSITIONS, normals[1])]),
            vec![ID],
        );
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
        assert_unknown(&cache, ReceiverFootprintUnavailable::AmbiguousGeometry);
        assert_eq!(cache.report().triangle_projections, 2);
    }
}

#[test]
fn shared_edge_normal_derivatives_must_agree_even_when_position_derivatives_agree() {
    let a = [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]];
    let b = [[0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]];
    let flat = [[0.0, 0.0, 1.0]; 3];
    let bent = [[0.0, 0.0, 1.0], [0.25, 0.0, 1.0], [0.0, 0.0, 1.0]];
    let da = projected(view(), surface(), a, flat);
    let db = projected(view(), surface(), b, bent);
    assert_eq!(da.position_derivatives, db.position_derivatives);
    assert_ne!(da.normal_derivatives, db.normal_derivatives);
    for geometry in [[(a, flat), (b, bent)], [(b, bent), (a, flat)]] {
        let input = input(scene(&geometry), vec![ID]);
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
        assert_unknown(&cache, ReceiverFootprintUnavailable::AmbiguousGeometry);
        assert_eq!(cache.report().triangle_projections, 2);
    }
}

#[test]
fn coincident_and_shared_edge_triangles_with_equal_derivatives_are_permitted() {
    let a = [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]];
    let b = [[0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]];
    let na = a.map(|p| [p[0] * 0.5, 0.0, 1.0]);
    let nb = b.map(|p| [p[0] * 0.5, 0.0, 1.0]);
    // Scaling all raw vertex normals preserves the normalized derivative.
    let scaled = NORMALS.map(|n| n.map(|v| v * 2.0));
    for geometry in [
        [(POSITIONS, NORMALS), (POSITIONS, scaled)],
        [(a, na), (b, nb)],
        [(b, nb), (a, na)],
    ] {
        let expected = projected(view(), surface(), geometry[0].0, geometry[0].1);
        assert_eq!(
            expected,
            projected(view(), surface(), geometry[1].0, geometry[1].1)
        );
        let input = input(scene(&geometry), vec![ID]);
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
        assert_eq!(cache.get(0), Some(expected));
        assert_eq!(cache.report().projected, 1);
        assert_eq!(cache.report().unknown, 0);
        assert_eq!(cache.report().first_unavailable, None);
        assert_eq!(cache.report().triangle_projections, 2);
    }
}

#[test]
fn warm_frames_and_albedo_or_ambient_changes_skip_queries_and_retain_storage() {
    let mut input = fixture();
    input.surface_ids = vec![ID, ID + 1, ID + 2, ID + 3];
    let mut surfaces = [surface(); 4];
    let mut cache = ReceiverFootprintCache::default();
    prepare(&mut cache, &input, &surfaces, view(), &[MATERIAL; 4]).unwrap();
    let cold = cache.report();
    assert_eq!(cold.geometry_queries, 4);
    assert_eq!(cold.triangle_projections, 4);
    let capacity = cache.entries.capacity();
    let allocation = cache.entries.as_ptr();
    let expected = cache.get(0);
    for frame in FRAME + 1..FRAME + 5 {
        match frame - FRAME {
            2 => surfaces.iter_mut().for_each(|s| s.albedo = [0.9, 0.3, 0.1]),
            3 => surfaces
                .iter_mut()
                .for_each(|s| s.ambient = [0.8, 0.7, 0.6]),
            4 => surfaces.iter_mut().for_each(|s| {
                s.albedo = [0.2; 3];
                s.ambient = [0.4; 3];
            }),
            _ => {}
        }
        prepare(
            &mut cache,
            &input,
            &surfaces,
            LightingReceiverView {
                frame_index: frame,
                ..view()
            },
            &[MATERIAL; 4],
        )
        .unwrap();
        assert_eq!(cache.report(), cold);
        assert_eq!(cache.entries.capacity(), capacity);
        assert_eq!(cache.entries.as_ptr(), allocation);
        for index in 0..surfaces.len() {
            assert_eq!(cache.get(index), expected);
        }
    }
    input.surface_ids.truncate(1);
    prepare(&mut cache, &input, &surfaces[..1], view(), &[MATERIAL]).unwrap();
    assert_eq!(cache.report().geometry_queries, cold.geometry_queries);
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.entries.capacity(), capacity);
    assert_eq!(cache.entries.as_ptr(), allocation);
    input.surface_ids = vec![ID, ID + 1, ID + 2, ID + 3];
    prepare(&mut cache, &input, &surfaces, view(), &[MATERIAL; 4]).unwrap();
    assert_eq!(cache.report().geometry_queries, cold.geometry_queries + 3);
    assert_eq!(cache.entries.capacity(), capacity);
    assert_eq!(cache.entries.as_ptr(), allocation);
}

#[test]
fn every_receiver_geometry_identity_change_forces_a_query() {
    for change in ["position", "normal", "material", "id"] {
        let mut input = fixture();
        input.surface_ids.push(ID + 1);
        let mut surfaces = [surface(); 2];
        let mut materials = [MATERIAL; 2];
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &surfaces, view(), &materials).unwrap();
        let before = cache.report();
        let unchanged = cache.get(1);
        match change {
            "position" => surfaces[0].position[1] = 0.125,
            "normal" => surfaces[0].normal[2] = 2.0,
            "material" => materials[0] += 1,
            "id" => input.surface_ids[0] += 10,
            _ => unreachable!(),
        }
        prepare(&mut cache, &input, &surfaces, view(), &materials).unwrap();
        assert_eq!(
            cache.report().geometry_queries,
            before.geometry_queries + 1,
            "{change}"
        );
        assert_eq!(cache.get(1), unchanged, "{change}");
        if change == "material" {
            assert_eq!(cache.get(0), None);
            assert_eq!(cache.report().unknown, 1);
            assert_eq!(
                cache.report().first_unavailable,
                Some((ID, ReceiverFootprintUnavailable::NoMatchingTriangle))
            );
        } else {
            assert_eq!(
                cache.get(0),
                Some(projected(view(), surfaces[0], POSITIONS, NORMALS)),
                "{change}"
            );
            assert_eq!(
                cache.report().triangle_projections,
                before.triangle_projections + 1,
                "{change}"
            );
        }
        let refreshed = cache.report();
        prepare(&mut cache, &input, &surfaces, view(), &materials).unwrap();
        assert_eq!(cache.report(), refreshed, "{change}");
    }
}

#[test]
fn view_extent_matrix_exact_camera_device_and_bvh_arc_changes_requery_all_receivers() {
    for change in ["width", "height", "matrix", "camera", "device", "bvh"] {
        let mut input = fixture()
            .with_receiver_footprints(LightingReceiverFootprints::NativeView {
                reference_camera: None,
            })
            .unwrap();
        input.surface_ids.push(ID + 1);
        let mut current = view();
        let mut cache = ReceiverFootprintCache::default();
        prepare(&mut cache, &input, &[surface(); 2], current, &[MATERIAL; 2]).unwrap();
        let before = cache.report();
        match change {
            "width" => current.extent[0] *= 2,
            "height" => current.extent[1] *= 2,
            "matrix" => current.clip_from_world[0][0] = 2.0,
            "camera" => current.camera = camera(3),
            "device" => current.device_generation += 1,
            "bvh" => {
                let replacement = Arc::new((*input.bvh).clone());
                assert!(!Arc::ptr_eq(&input.bvh, &replacement));
                assert_eq!(*input.bvh, *replacement);
                input.bvh = replacement;
            }
            _ => unreachable!(),
        }
        current.frame_index += 1;
        prepare(&mut cache, &input, &[surface(); 2], current, &[MATERIAL; 2]).unwrap();
        assert_eq!(
            cache.report().geometry_queries,
            before.geometry_queries + 2,
            "{change}"
        );
        assert_eq!(
            cache.report().triangle_projections,
            before.triangle_projections + 2,
            "{change}"
        );
        for index in 0..2 {
            assert_eq!(
                cache.get(index),
                Some(projected(current, surface(), POSITIONS, NORMALS)),
                "{change}"
            );
        }
        let refreshed = cache.report();
        prepare(&mut cache, &input, &[surface(); 2], current, &[MATERIAL; 2]).unwrap();
        assert_eq!(cache.report(), refreshed, "{change}");
    }
}

#[test]
fn native_view_rejects_missing_context_stale_frame_or_device_and_wrong_camera_generation() {
    let input = fixture();
    let mut cache = ReceiverFootprintCache::default();
    assert_eq!(
        cache.prepare(&input, &[surface()], FRAME, GENERATION, None),
        Err(TracePreparationError::ReceiverView(
            ReceiverViewRejection::MissingContext
        ))
    );
    for stale in [
        LightingReceiverView {
            frame_index: FRAME - 1,
            ..view()
        },
        LightingReceiverView {
            frame_index: FRAME + 1,
            ..view()
        },
        LightingReceiverView {
            device_generation: GENERATION - 1,
            ..view()
        },
        LightingReceiverView {
            device_generation: GENERATION + 1,
            ..view()
        },
    ] {
        assert_eq!(
            cache.prepare(
                &input,
                &[surface()],
                FRAME,
                GENERATION,
                Some(LightingReceiverContext {
                    view: Ok(stale),
                    material_indices: &[MATERIAL],
                })
            ),
            Err(TracePreparationError::ReceiverView(
                ReceiverViewRejection::StaleView
            ))
        );
    }
    // Same entity index, different generation must never authenticate this view.
    assert_eq!(
        prepare(
            &mut cache,
            &input,
            &[surface()],
            LightingReceiverView {
                camera: camera(3),
                ..view()
            },
            &[MATERIAL]
        ),
        Err(TracePreparationError::ReceiverView(
            ReceiverViewRejection::InvalidView
        ))
    );
    assert_eq!(cache.report().geometry_queries, 0);
    assert_eq!(cache.report().triangle_projections, 0);
}

#[test]
fn context_rejections_propagate_exactly_without_geometry_queries() {
    let input = fixture();
    for rejection in [
        ReceiverViewRejection::NoEligibleView,
        ReceiverViewRejection::MissingCamera(camera(3)),
        ReceiverViewRejection::AmbiguousCameras,
        ReceiverViewRejection::AmbiguousTargets(view().camera),
        ReceiverViewRejection::TargetUnavailable(view().camera),
        ReceiverViewRejection::InvalidView,
        ReceiverViewRejection::MissingContext,
        ReceiverViewRejection::StaleView,
    ] {
        let mut cache = ReceiverFootprintCache::default();
        assert_eq!(
            cache.prepare(
                &input,
                &[surface()],
                FRAME,
                GENERATION,
                Some(LightingReceiverContext {
                    view: Err(rejection),
                    material_indices: &[MATERIAL],
                })
            ),
            Err(TracePreparationError::ReceiverView(rejection))
        );
        assert_eq!(cache.report().geometry_queries, 0);
    }
}

#[test]
fn native_view_rejects_zero_extents_and_every_nonfinite_matrix_lane() {
    let input = fixture();
    let mut cache = ReceiverFootprintCache::default();
    for extent in [[0, 64], [128, 0], [0, 0]] {
        assert_eq!(
            prepare(
                &mut cache,
                &input,
                &[surface()],
                LightingReceiverView { extent, ..view() },
                &[MATERIAL]
            ),
            Err(TracePreparationError::ReceiverView(
                ReceiverViewRejection::InvalidView
            ))
        );
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for lane in 0..16 {
            let mut invalid = view();
            invalid.clip_from_world[lane / 4][lane % 4] = bad;
            assert_eq!(
                prepare(&mut cache, &input, &[surface()], invalid, &[MATERIAL]),
                Err(TracePreparationError::ReceiverView(
                    ReceiverViewRejection::InvalidView
                ))
            );
        }
    }
    assert_eq!(cache.report().geometry_queries, 0);
}

#[test]
fn explicit_and_native_material_counts_report_exact_short_and_long_lengths() {
    for count in [0, 2] {
        let mut input = fixture();
        // The constructor intentionally leaves preparation-time validation to
        // the consumer; the checked replacement API would reject this earlier.
        input.receiver_footprints = LightingReceiverFootprints::Explicit(vec![None; count].into());
        let mut cache = ReceiverFootprintCache::default();
        assert_eq!(
            cache.prepare(&input, &[surface()], FRAME, GENERATION, None),
            Err(TracePreparationError::SurfaceDifferentialCountMismatch {
                surfaces: 1,
                differentials: count,
            })
        );
        let input = fixture();
        assert_eq!(
            prepare(
                &mut cache,
                &input,
                &[surface()],
                view(),
                &vec![MATERIAL; count]
            ),
            Err(TracePreparationError::SurfaceMaterialCountMismatch {
                surfaces: 1,
                materials: count,
            })
        );
        assert_eq!(cache.report().geometry_queries, 0);
    }
}

#[test]
fn explicit_nonfinite_position_and_normal_derivatives_are_rejected() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for normal in [false, true] {
            for axis in 0..2 {
                for component in 0..3 {
                    let mut differential = SurfaceRayGenDifferential {
                        position_derivatives: [[0.0; 3]; 2],
                        normal_derivatives: [[0.0; 3]; 2],
                    };
                    if normal {
                        differential.normal_derivatives[axis][component] = bad;
                    } else {
                        differential.position_derivatives[axis][component] = bad;
                    }
                    let mut input = fixture();
                    input.receiver_footprints =
                        LightingReceiverFootprints::Explicit(Arc::from([Some(differential)]));
                    let mut cache = ReceiverFootprintCache::default();
                    assert_eq!(
                        cache.prepare(&input, &[surface()], FRAME, GENERATION, None),
                        Err(TracePreparationError::RayGeneration(
                            prism_render_architecture::lighting::raygen::RayGenError::NonFiniteDifferential
                        ))
                    );
                    assert_eq!(cache.report().geometry_queries, 0);
                }
            }
        }
    }
}

#[test]
fn cache_holds_scene_and_explicit_owners_until_the_producer_is_replaced() {
    let mut input = fixture();
    let mut cache = ReceiverFootprintCache::default();
    assert!(Arc::get_mut(&mut input.bvh).is_some());
    prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
    assert!(Arc::ptr_eq(cache.scene.as_ref().unwrap(), &input.bvh));
    assert!(
        Arc::get_mut(&mut input.bvh).is_none(),
        "cache pins immutable scene identity"
    );

    input = input
        .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([None])))
        .unwrap();
    cache
        .prepare(&input, &[surface()], FRAME, GENERATION, None)
        .unwrap();
    assert!(cache.scene.is_none());
    assert!(Arc::get_mut(&mut input.bvh).is_some());
    let LightingReceiverFootprints::Explicit(values) = &mut input.receiver_footprints else {
        unreachable!()
    };
    assert!(Arc::ptr_eq(cache.explicit.as_ref().unwrap(), values));
    assert!(
        Arc::get_mut(values).is_none(),
        "cache pins explicit publication identity"
    );
    let values = Arc::clone(values);
    input = input
        .with_receiver_footprints(LightingReceiverFootprints::NativeView {
            reference_camera: None,
        })
        .unwrap();
    prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
    assert!(cache.explicit.is_none());
    let mut values = values;
    assert!(
        Arc::get_mut(&mut values).is_some(),
        "old explicit owner was released"
    );
    drop(cache);
    assert!(
        Arc::get_mut(&mut input.bvh).is_some(),
        "dropping the cache releases its scene owner"
    );
}

#[test]
fn producer_switches_never_reuse_stale_known_footprints() {
    let mut input = fixture();
    let mut cache = ReceiverFootprintCache::default();
    prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
    let native = projected(view(), surface(), POSITIONS, NORMALS);
    assert_eq!(cache.get(0), Some(native));
    let capacity = cache.entries.capacity();

    input = input
        .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([None])))
        .unwrap();
    cache
        .prepare(&input, &[surface()], FRAME, GENERATION, None)
        .unwrap();
    assert_unknown(&cache, ReceiverFootprintUnavailable::ExplicitUnknown);
    assert_eq!(cache.report().geometry_queries, 1);
    assert!(cache.entries.is_empty());
    assert_eq!(cache.entries.capacity(), capacity);

    let explicit = SurfaceRayGenDifferential {
        position_derivatives: [[0.25, 0.0, 0.0], [0.0, 0.5, 0.0]],
        normal_derivatives: [[0.0; 3]; 2],
    };
    input = input
        .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([Some(
            explicit,
        )])))
        .unwrap();
    cache
        .prepare(&input, &[surface()], FRAME, GENERATION, None)
        .unwrap();
    assert_eq!(cache.get(0), Some(explicit));
    assert_eq!(cache.report().explicit, 1);
    assert_eq!(cache.report().unknown, 0);
    assert_eq!(cache.report().first_unavailable, None);
    assert_eq!(cache.report().geometry_queries, 1);

    input = input
        .with_receiver_footprints(LightingReceiverFootprints::NativeView {
            reference_camera: None,
        })
        .unwrap();
    prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL + 1]).unwrap();
    assert_unknown(&cache, ReceiverFootprintUnavailable::NoMatchingTriangle);
    assert_eq!(cache.report().geometry_queries, 2);
    assert_eq!(cache.entries.capacity(), capacity);

    input = input
        .with_receiver_footprints(LightingReceiverFootprints::Explicit(Arc::from([None])))
        .unwrap();
    cache
        .prepare(&input, &[surface()], FRAME, GENERATION, None)
        .unwrap();
    assert_unknown(&cache, ReceiverFootprintUnavailable::ExplicitUnknown);
    input = input
        .with_receiver_footprints(LightingReceiverFootprints::NativeView {
            reference_camera: None,
        })
        .unwrap();
    prepare(&mut cache, &input, &[surface()], view(), &[MATERIAL]).unwrap();
    assert_eq!(cache.get(0), Some(native));
    assert_eq!(cache.report().geometry_queries, 3);
    assert_eq!(cache.report().projected, 1);
    assert_eq!(cache.report().explicit, 0);
    assert_eq!(cache.report().unknown, 0);
    assert_eq!(cache.report().first_unavailable, None);
}
