use super::*;

#[test]
fn shared_coverage_wgsl_is_valid_and_scene_delegates_resolve() {
    let source = include_str!("../../../prism_render_material/src/shaders/material_coverage.wesl");
    let delegate = include_str!("../../../prism_render_shading/tests/fixtures/legacy_shaders/dynamic_mask.wesl");
    let delegate = &delegate[delegate.find("fn dyn_dissolve_mask").unwrap()..];
    let source = alloc::format!("{source}\n{delegate}");
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
}

#[test]
fn coverage_classes_preserve_binary_and_fractional_contracts() {
    use MaterialRenderClass::*;
    for class in [
        Opaque,
        OpaqueTwoSided,
        Masked,
        MaskedTwoSided,
        Transmissive,
        Transparent,
        Additive,
    ] {
        let result =
            evaluate_material_coverage(class, 0.8, 0.5, 1.0, 0.5, 0.0, [0.2, 0.3]).unwrap();
        assert_eq!(result.source_opacity, 0.4);
        assert_eq!(
            result.coverage,
            match class {
                Opaque | OpaqueTwoSided => 1.0,
                Masked | MaskedTwoSided => 0.0,
                _ => 0.4,
            }
        );
    }
    assert_eq!(
        evaluate_material_coverage(Masked, 0.5, 1.0, 1.0, 0.5, 0.0, [0.0; 2])
            .unwrap()
            .coverage,
        1.0
    );
    assert_eq!(
        evaluate_material_coverage(Opaque, 0.0, 0.0, 1.0, 0.5, 0.0, [0.0; 2])
            .unwrap()
            .coverage,
        1.0
    );
}

#[test]
fn explicit_geometry_holes_survive_neither_zero_cutoff_nor_class_change() {
    use MaterialRenderClass::*;
    for class in [
        Opaque,
        OpaqueTwoSided,
        Masked,
        MaskedTwoSided,
        Transmissive,
        Transparent,
        Additive,
    ] {
        for (optical, dissolve) in [(0.0, 0.0), (1.0, 1.0)] {
            assert_eq!(
                evaluate_material_coverage(class, 1.0, 1.0, optical, 0.0, dissolve, [0.0; 2])
                    .unwrap()
                    .coverage,
                0.0
            );
        }
    }
}

#[test]
fn explicit_optical_fraction_is_not_an_implicit_alpha_test() {
    assert_eq!(
        evaluate_material_coverage(
            MaterialRenderClass::Opaque,
            1.0,
            1.0,
            0.25,
            0.5,
            0.0,
            [0.0; 2]
        )
        .unwrap()
        .coverage,
        0.25
    );
}

#[test]
fn invalid_coverage_is_not_a_visible_or_clamped_material() {
    for bad in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        for field in 0..5 {
            let mut input = [1.0, 1.0, 1.0, 0.5, 0.0];
            input[field] = bad;
            assert!(evaluate_material_coverage(
                MaterialRenderClass::Masked,
                input[0],
                input[1],
                input[2],
                input[3],
                input[4],
                [0.0; 2]
            )
            .is_none());
        }
    }
    assert!(evaluate_material_coverage(
        MaterialRenderClass::Opaque,
        1.0,
        1.0,
        1.0,
        0.5,
        0.0,
        [f32::NAN, 0.0]
    )
    .is_none());
}

#[test]
fn dissolve_and_optical_coverage_share_the_existing_cell_mask() {
    let cell = [-0.25, 0.375];
    let mask = crate::dissolve_mask(cell);
    let dissolve = (mask - crate::DISSOLVE_EDGE_WIDTH * 0.75).max(0.0);
    let expected = (0.6 * 0.7) * (0.8 * crate::dissolve_coverage(dissolve, cell));
    let actual = evaluate_material_coverage(
        MaterialRenderClass::Transparent,
        0.6,
        0.7,
        0.8,
        0.5,
        dissolve,
        cell,
    )
    .unwrap();
    assert_eq!(actual.coverage, expected);
}
