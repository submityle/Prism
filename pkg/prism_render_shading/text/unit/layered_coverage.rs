//! Optical terminal alpha is geometric coverage, independent of owning class and radiance.
use super::*;
use prism_render_material::{GpuSurfaceParameters, MaterialRenderClass, OpticalGraphBuilder};

#[test]
fn optical_conversion_folds_alpha_once_without_changing_plain_surface_payload() {
    let mut p = GpuSurfaceParameters::default();
    p.base_color[3] = 0.25;
    p.geometry_opacity = 0.5;
    p.emission_color = [0.2, 0.4, 0.8, 1.0];
    p.emission_luminance = 2.0;
    let plain = crate::surface_sample_from_parameters(&p);
    let layer =
        LayeredTerminal::from_sampled_parameters(&p, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.7; 3])
            .unwrap();
    assert_eq!(plain.geometry_opacity, 0.5);
    assert_eq!(layer.surface.geometry_opacity, 0.125);
    assert_eq!(layer.surface.emissive, plain.emissive);
    assert_eq!(layer.surface.base_color, plain.base_color);
    assert_eq!(layer.beam_transmittance, [0.7; 3]);
    for alpha in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        p.geometry_opacity = 0.0;
        p.base_color[3] = alpha;
        assert!(LayeredTerminal::from_sampled_parameters(
            &p,
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.7; 3]
        )
        .is_err());
    }
}

#[test]
fn owning_opaque_class_retains_source_alpha_payload_and_explicit_coverage_fraction() {
    let owner = crate::evaluate_material_coverage(
        MaterialRenderClass::Opaque,
        0.25,
        0.5,
        1.0,
        0.8,
        0.0,
        [0.2; 2],
    )
    .unwrap();
    assert_eq!(owner.source_opacity, 0.125);
    assert_eq!(owner.coverage, 1.0);
    let explicit = crate::evaluate_material_coverage(
        MaterialRenderClass::Opaque,
        0.25,
        0.5,
        0.125,
        0.8,
        0.0,
        [0.2; 2],
    )
    .unwrap();
    assert_eq!(
        explicit.coverage, 0.125,
        "an explicit terminal fraction is not an alpha test"
    );
    let masked = crate::evaluate_material_coverage(
        MaterialRenderClass::Masked,
        0.25,
        0.5,
        1.0,
        0.2,
        0.0,
        [0.2; 2],
    )
    .unwrap();
    assert_eq!(masked.coverage, 0.0);
}

#[test]
fn terminal_alpha_changes_coverage_without_premultiplying_radiance_or_emission() {
    let mut b = OpticalGraphBuilder::new();
    let leaf = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let compiled =
        CompiledLayeredResponse::compile(b.finish(leaf, Default::default()).unwrap()).unwrap();
    let mut params = GpuSurfaceParameters::default();
    params.geometry_opacity = 0.5;
    params.emission_color = [0.2, 0.4, 0.8, 1.0];
    params.emission_luminance = 2.0;
    struct Provider(LayeredTerminal);
    impl LayeredSurfaceProvider for Provider {
        fn terminal(
            &self,
            _: ClosureSchemaId,
            _: u64,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            Some(self.0)
        }
        fn parameter_blend(
            &self,
            _: &OpticalProgram,
            _: OpticalNodeId,
            _: Option<&DirectionalParameterBlock>,
            _: &LayeredShadingContext,
        ) -> Option<LayeredTerminal> {
            None
        }
    }
    let context = LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.0; 2],
        uv_footprint: None,
        uv_footprint_area: None,
    };
    let light = DirectLightSample {
        direction: [0.0, 0.0, 1.0],
        illuminance: [1.0; 3],
        visibility: 1.0,
    };
    let mut previous = None;
    for (alpha, coverage) in [(1.0, 0.5), (0.25, 0.125), (0.0, 0.0)] {
        params.base_color[3] = alpha;
        let provider = Provider(
            LayeredTerminal::from_sampled_parameters(
                &params,
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.7; 3],
            )
            .unwrap(),
        );
        let mut workspace = compiled.workspace();
        compiled
            .prepare(&mut workspace, &provider, &context)
            .unwrap();
        let response = compiled
            .evaluate_direct(&mut workspace, light, &LobeSampleBudget::default())
            .unwrap();
        let emission = compiled
            .emission(&mut workspace, &LobeSampleBudget::default())
            .unwrap();
        assert_eq!(response.alpha, coverage);
        assert_eq!(emission.alpha, coverage);
        if let Some((radiance, emissive)) = previous {
            assert_eq!(response.direct, radiance);
            assert_eq!(emission.emission, emissive);
        }
        previous = Some((response.direct, emission.emission));
    }
}
