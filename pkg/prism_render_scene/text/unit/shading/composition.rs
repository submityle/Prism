//! Capacity/freshness regressions independent of a GPU or a real-sized allocation.

use super::*;

/// ABI strides and resource sizes must come from the production structs, not vec3 padding.
#[test]
fn plane_capacity_mapping_matches_production_abi() {
    let layout = ResponseCompositionLayout::new(UVec2::new(17, 9), 7, &Limits::default()).unwrap();
    assert_eq!(layout.size(), UVec2::new(17, 9));
    assert_eq!(layout.pixel_count(), 153);
    assert_eq!(layout.auxiliary_jobs(), 7);
    assert_eq!(CompositionPlane::Left.stride(), 64);
    assert_eq!(CompositionPlane::Right.stride(), 64);
    assert_eq!(CompositionPlane::Controls.stride(), 16);
    assert_eq!(CompositionPlane::Auxiliary.stride(), 64);
    assert_eq!(
        CompositionPlane::WaterCoverage.graph_name(),
        "water_coverage"
    );
    assert_eq!(CompositionPlane::WaterCoverage.stride(), 4);
    assert_eq!(layout.bytes(CompositionPlane::Left), 153 * 64);
    assert_eq!(layout.bytes(CompositionPlane::Right), 153 * 64);
    assert_eq!(layout.bytes(CompositionPlane::Controls), 153 * 16);
    assert_eq!(layout.bytes(CompositionPlane::Auxiliary), 7 * 64);
    assert_eq!(layout.bytes(CompositionPlane::WaterCoverage), 153 * 4);
    let no_aux = ResponseCompositionLayout::new(UVec2::ONE, 0, &Limits::default()).unwrap();
    assert_eq!(no_aux.bytes(CompositionPlane::Auxiliary), 64);
}

/// The five semantic keys are unique and their imported templates follow the
/// same order and dynamic allocation sizes as the concrete view planes.
#[test]
fn plane_keys_and_templates_are_unique_and_dynamic() {
    let keys = CompositionPlane::ALL.map(CompositionPlane::resource_key);
    for (index, key) in keys.iter().enumerate() {
        assert!(!keys[..index].contains(key));
    }

    let layout = ResponseCompositionLayout::new(UVec2::new(3, 2), 5, &Limits::default()).unwrap();
    let templates = response_composition_templates(
        layout.bytes(CompositionPlane::Left),
        layout.bytes(CompositionPlane::Right),
        layout.bytes(CompositionPlane::Controls),
        layout.bytes(CompositionPlane::Auxiliary),
        layout.bytes(CompositionPlane::WaterCoverage),
    );
    for (plane, template) in CompositionPlane::ALL.into_iter().zip(templates) {
        assert_eq!(template.key, plane.resource_key());
        assert_eq!(template.layout.size(), Some(layout.bytes(plane)));
        assert_eq!(template.alignment, plane.fabric_plane().alignment());
    }

    let zero_aux = ResponseCompositionLayout::new(UVec2::ONE, 0, &Limits::default()).unwrap();
    let zero_aux_templates = response_composition_templates(
        zero_aux.bytes(CompositionPlane::Left),
        zero_aux.bytes(CompositionPlane::Right),
        zero_aux.bytes(CompositionPlane::Controls),
        zero_aux.bytes(CompositionPlane::Auxiliary),
        zero_aux.bytes(CompositionPlane::WaterCoverage),
    );
    assert_eq!(zero_aux_templates[3].layout.size(), Some(64));
}

/// Reject dimensions and linear-index overflow before allocating or narrowing anything.
#[test]
fn invalid_extent_is_rejected_without_allocation() {
    let limits = Limits::default();
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::ZERO, 0, &limits),
        Err(CompositionResourceError::EmptyExtent)
    );
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::new(u32::MAX, 2), 0, &limits),
        Err(CompositionResourceError::PixelCountOverflow)
    );
    assert!(matches!(
        ResponseCompositionLayout::new(
            UVec2::new(limits.max_texture_dimension_2d + 1, 1),
            0,
            &limits
        ),
        Err(CompositionResourceError::ExtentLimit { .. })
    ));
}

/// Both allocation and binding limits are enforced, including equality at the bound.
#[test]
fn binding_and_allocation_limits_are_checked_exactly() {
    let mut limits = Limits::default();
    limits.max_storage_buffer_binding_size = 128;
    limits.max_buffer_size = 128;
    assert!(ResponseCompositionLayout::new(UVec2::new(2, 1), 2, &limits).is_ok());
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::new(3, 1), 0, &limits),
        Err(CompositionResourceError::BufferLimit {
            plane: CompositionPlane::Left,
            requested: 192,
            limit: 128
        })
    );
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::ONE, 3, &limits),
        Err(CompositionResourceError::BufferLimit {
            plane: CompositionPlane::Auxiliary,
            requested: 192,
            limit: 128
        })
    );
    limits.max_buffer_size = 63;
    assert!(matches!(
        ResponseCompositionLayout::new(UVec2::ONE, 0, &limits),
        Err(CompositionResourceError::BufferLimit { limit: 63, .. })
    ));
}

/// The parent's X-only kernel must not be tiled in Y and accidentally reblend indices.
#[test]
fn linear_and_spatial_dispatch_bounds_are_distinct() {
    let mut limits = Limits::default();
    limits.max_compute_workgroups_per_dimension = 2;
    assert!(ResponseCompositionLayout::new(UVec2::splat(8), 128, &limits).is_ok());
    assert!(matches!(
        ResponseCompositionLayout::new(UVec2::splat(12), 0, &limits),
        Err(CompositionResourceError::DispatchLimit {
            plane: CompositionPlane::Left,
            requested: 3,
            limit: 2
        })
    ));
    assert!(matches!(
        ResponseCompositionLayout::new(UVec2::ONE, 129, &limits),
        Err(CompositionResourceError::DispatchLimit {
            plane: CompositionPlane::Auxiliary,
            requested: 3,
            limit: 2
        })
    ));
    // Only one linear group, but three spatial groups in Y for the HDR bridge.
    assert!(matches!(
        ResponseCompositionLayout::new(UVec2::new(1, 17), 0, &limits),
        Err(CompositionResourceError::DispatchLimit { requested: 3, .. })
    ));
}

/// Unsupported invocation/workgroup shapes are rejected even for a single pixel.
#[test]
fn workgroup_shape_is_an_admission_precondition() {
    let mut limits = Limits::default();
    limits.max_compute_workgroup_size_y = 7;
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::ONE, 0, &limits),
        Err(CompositionResourceError::WorkgroupShape)
    );
    limits.max_compute_workgroup_size_y = 8;
    limits.max_compute_workgroup_size_x = 63;
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::ONE, 0, &limits),
        Err(CompositionResourceError::WorkgroupShape)
    );
    limits.max_compute_workgroup_size_x = 64;
    limits.max_compute_invocations_per_workgroup = 63;
    assert_eq!(
        ResponseCompositionLayout::new(UVec2::ONE, 0, &limits),
        Err(CompositionResourceError::WorkgroupShape)
    );
}

/// Stale and duplicate publications cannot replay an in-place blend, including wraparound.
#[test]
fn publication_is_current_frame_and_consumed_once() {
    let mut publication = Publication::default();
    assert!(!publication.take(0));
    publication.0 = Some(7);
    assert!(publication.take(7));
    assert!(!publication.take(7));
    publication.0 = Some(7);
    assert!(!publication.take(8));
    assert!(!publication.take(7));
    publication.0 = Some(u32::MAX);
    assert!(!publication.take(0));
}

#[test]
fn composition_fabric_catalog_covers_every_real_consumer_resource() {
    let fabric = CompositionFabric::new();
    let selected = fabric
        .device
        .0
        .selection()
        .feature(COMPOSITION_FEATURE_ID)
        .expect("composition root is selected");
    assert_eq!(selected.passes().len(), 1);
    assert_eq!(selected.passes()[0].id, WATER_COMPOSITION_PASS);
    assert_eq!(COMPOSITION_ACCESSES.len(), COMPOSITION_RESOURCES.len());
    for (access, key) in COMPOSITION_ACCESSES.iter().zip(COMPOSITION_RESOURCES) {
        assert_eq!(access.key, *key);
    }
    for (resource, plane) in COMPOSITION_RESOURCES[..5].iter().zip(CompositionPlane::ALL) {
        assert_eq!(*resource, plane.resource_key());
    }
    let selection = fabric.device.0.selection();
    assert!(selection
        .roots()
        .subsystems()
        .contains(&COMPOSITION_FEATURE_ID));
    assert_eq!(selection.roots().responses().len(), 3);
    for feature in [
        prism_render_architecture::render_fabric::WATER_FEATURE_ID,
        prism_render_architecture::render_fabric::PARTICLE_FEATURE_ID,
        prism_render_architecture::render_fabric::LIT_FEATURE_ID,
    ] {
        assert!(
            selection.feature(feature).is_some(),
            "full shared scene selection"
        );
    }
}

#[test]
fn composition_templates_match_resident_layout_and_target_extent() {
    let layout = ResponseCompositionLayout::new(UVec2::new(17, 9), 65, &Limits::default())
        .expect("fixture layout");
    let templates = composition_templates(layout, layout.size());
    assert_eq!(templates.len(), 8);
    assert_eq!(
        templates[0].layout.size(),
        Some(layout.bytes(CompositionPlane::Left))
    );
    assert_eq!(
        templates[1].layout.size(),
        Some(layout.bytes(CompositionPlane::Right))
    );
    assert_eq!(
        templates[2].layout.size(),
        Some(layout.bytes(CompositionPlane::Controls))
    );
    assert_eq!(
        templates[3].layout.size(),
        Some(layout.bytes(CompositionPlane::Auxiliary))
    );
    assert_eq!(
        templates[4].layout.size(),
        Some(layout.bytes(CompositionPlane::WaterCoverage))
    );
    assert_eq!(templates[5].layout.size(), Some(17 * 9 * 8));
    assert_eq!(templates[6].layout.size(), Some(17 * 9 * 16));
    assert_eq!(templates[7].layout.size(), Some(17 * 9 * 16));
    assert!(templates.iter().all(|template| {
        template.lifetime == prism_render_graph::frame_graph::ResourceLifetime::Imported
    }));
}
