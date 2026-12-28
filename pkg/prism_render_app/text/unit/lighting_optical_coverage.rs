// Execute the independent coverage link through the real hit evaluator. RGB
// encodes coverage and validity for readback only; it is not a visibility or
// path-traced reference test.

use super::*;
use prism_render_material::directional_codegen::{
    compile_bound_directional_coverage_body, compile_bound_directional_response_body,
    compile_directional_optical_coverage_body, compile_directional_optical_response_body,
    DirectionalOpticalTerminal,
};
use prism_render_material::directional_parameters::{
    DirectionalInputValue, DirectionalParameterBlock, DirectionalParameterLayout,
};
use prism_render_material::response_source::{
    linked_registered_response_wgsl_with_optical, OpticalResponseSource, RegisteredResponseSource,
};
use prism_render_material::{ClosureSchemaId, GpuSurfaceParameters, OpticalGraphBuilder};

const READ_COVERAGE: &str = "let c=prism_native_optical_coverage(surface,custom,custom.permutation_low); let value=select(0.0,c.coverage,c.valid); return RegisteredResponse(vec3<f32>(value,select(0.0,1.0,c.valid),0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);";

// Full static/bound response and independent coverage must preserve the same
// non-unit terminal alpha, including legitimate zero coverage. The enclosing
// diagnostic has coverage one so the evaluator can publish those zero values.
#[test]
fn hardware_terminal_alpha_matches_static_bound_response_and_coverage() {
    let mut b = OpticalGraphBuilder::new();
    let leaf = b
        .surface_with_content_hash(ClosureSchemaId::new(7), 1)
        .unwrap();
    let program = b.finish(leaf, Default::default()).unwrap();
    let layout = Arc::new(DirectionalParameterLayout::compile(&program).unwrap());
    let bound_coverage = compile_bound_directional_coverage_body(&program, &layout).unwrap();
    let cases = [
        (1.0, 0.0),
        (0.5, 0.25),
        (0.5, 0.5),
        (1.0, 1.0),
        (0.75, 0.8),
        (0.0, 0.5),
    ];
    let bound_index = cases.len() as u32 + 1;
    let mut diagnostic = String::from("var full:RegisteredOpticalResponse; var c:RegisteredOpticalCoverage; switch custom.header.execution_permutation_low {\n");
    let mut sources = Vec::new();
    let mut blocks = Vec::new();
    let mut expected = Vec::new();
    for (index, (opacity, alpha)) in cases.into_iter().enumerate() {
        let mut parameters = GpuSurfaceParameters::default();
        parameters.geometry_opacity = opacity;
        parameters.base_color[3] = alpha;
        let terminal = DirectionalOpticalTerminal::new(parameters, [0.0; 3]).unwrap();
        let selector = index as u32 + 1;
        sources.push(OpticalResponseSource::new(
            selector,
            compile_directional_optical_response_body(&program, &|_, _| Some(terminal)).unwrap(),
            Some(
                compile_directional_optical_coverage_body(&program, &|_, _| Some(terminal))
                    .unwrap(),
            ),
        ));
        // Direct calls avoid creating recursion through the response dispatcher.
        diagnostic.push_str(&format!("case {index}u: {{full=prism_native_optical_p{selector}(surface,lighting,view,custom); c=prism_native_optical_coverage_p{selector}(surface,custom);}}\n"));
        blocks.push(DirectionalParameterBlock::new(layout.clone(), vec![terminal]).unwrap());
        expected.push([opacity * alpha, opacity * alpha, 1.0]);
    }
    diagnostic.push_str(&format!("default: {{return RegisteredOpticalResponse();}}\n}}\nlet bound=prism_native_optical_p{bound_index}(surface,lighting,view,custom); let bc=prism_native_optical_coverage_p{bound_index}(surface,custom);\nlet valid=full.valid && full.directional && bound.valid && bound.directional && c.valid && bc.valid && abs(full.coverage-c.coverage)<1e-6 && abs(full.response.alpha-c.coverage)<1e-6 && abs(bound.coverage-bc.coverage)<1e-6 && abs(bound.response.alpha-bc.coverage)<1e-6;\nreturn RegisteredOpticalResponse(vec3<f32>(0.0),vec3<f32>(0.0),1.0,true,RegisteredResponse(vec3<f32>(c.coverage,bc.coverage,select(0.0,1.0,valid)),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0),true);"));
    sources.push(OpticalResponseSource::new(
        0,
        diagnostic,
        Some("return RegisteredOpticalCoverage(1.0,true);".into()),
    ));
    sources.push(OpticalResponseSource::new(
        bound_index,
        compile_bound_directional_response_body(&program, &layout).unwrap(),
        Some(bound_coverage),
    ));
    let link = linked_registered_response_wgsl_with_optical(&[], &sources);
    run_hardware_material_evaluator_probe_with_parameters(
        GpuSurfaceParameters::default(),
        1 << prism_render_material::ClosureKind::Emission as u32,
        link,
        &expected,
        true,
        Some(&blocks),
    );
}

// Reject operands before multiplying: zero must not hide NaN, infinity or a
// physically invalid fraction. This executes the canonical linked WGSL helper.
#[test]
fn hardware_terminal_coverage_rejects_invalid_operands_even_at_zero() {
    let cases = [
        (0.0, f32::NAN, [0.0, 0.0, 0.0]),
        (0.0, f32::INFINITY, [0.0, 0.0, 0.0]),
        (0.0, -0.25, [0.0, 0.0, 0.0]),
        (0.0, 1.25, [0.0, 0.0, 0.0]),
        (f32::NAN, 0.0, [0.0, 0.0, 0.0]),
        (f32::INFINITY, 0.0, [0.0, 0.0, 0.0]),
        (-0.25, 0.0, [0.0, 0.0, 0.0]),
        (1.25, 0.0, [0.0, 0.0, 0.0]),
        (0.5, 0.25, [0.125, 1.0, 0.0]),
        (0.0, 0.5, [0.0, 1.0, 0.0]),
    ];
    let bodies=cases.iter().map(|(opacity,alpha,_)|format!("let c=prism_layer_terminal_coverage(bitcast<f32>({}u),bitcast<f32>({}u)); return RegisteredResponse(vec3<f32>(c.coverage,select(0.0,1.0,c.valid),0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);",opacity.to_bits(),alpha.to_bits())).collect();
    let link = linked_registered_response_wgsl_with_optical(
        &[RegisteredResponseSource::new(23, bodies)],
        &[],
    );
    let expected: Vec<_> = cases.into_iter().map(|(_, _, rgb)| rgb).collect();
    let lights = crate::lighting::ExtractedLightingInputs::default();
    run_hardware_material_evaluator_geometry_probe(
        GpuSurfaceParameters::default(),
        1 << prism_render_material::ClosureKind::Emission as u32,
        link,
        &expected,
        false,
        None,
        None,
        None,
        Some(incident_lighting_tests::SceneProbe {
            inputs: &lights,
            arm: incident_lighting_tests::Arm::Registered,
            corruption: None,
            coverage: None,
        }),
    );
}

#[test]
fn hardware_static_optical_coverage_is_independent_of_response_and_missing_source() {
    let mut sources = Vec::new();
    for (index, mask) in [0.0, 0.4, 1.0].into_iter().enumerate() {
        let mut b = OpticalGraphBuilder::new();
        let a = b
            .surface_with_content_hash(ClosureSchemaId::new(7), 1)
            .unwrap();
        let z = b
            .surface_with_content_hash(ClosureSchemaId::new(7), 2)
            .unwrap();
        let interface = b.interface(1.0, 1.5).unwrap();
        let medium = b.medium([100.0; 3], 4.0).unwrap();
        let layered = b.layer(a, z, interface, medium).unwrap();
        let weight = b.scalar(0.25).unwrap();
        let mixed = b.mix(layered, z, weight).unwrap();
        let mask = b.coverage_mask(mask).unwrap();
        let root = b.coverage(mixed, mask).unwrap();
        let program = b.finish(root, Default::default()).unwrap();
        let coverage = compile_directional_optical_coverage_body(&program, &|_, hash| {
            let mut p = GpuSurfaceParameters::default();
            p.geometry_opacity = if hash == 1 { 0.25 } else { 0.8 };
            Some(DirectionalOpticalTerminal::new(p, [0.0; 3]).unwrap())
        })
        .unwrap();
        // The full response is deliberately invalid. Calling it instead of
        // the independent coverage entry would fail this actual GPU readback.
        sources.push(OpticalResponseSource::new(
            index as u32,
            "return RegisteredOpticalResponse();".into(),
            Some(coverage),
        ));
    }
    sources.push(OpticalResponseSource::new(3,
        "return RegisteredOpticalResponse(vec3<f32>(1.0),vec3<f32>(0.0),1.0,true,RegisteredResponse(),false);".into(), None));
    let link = linked_registered_response_wgsl_with_optical(
        &[RegisteredResponseSource::new(
            23,
            vec![READ_COVERAGE.into(); 4],
        )],
        &sources,
    );
    let lights = crate::lighting::ExtractedLightingInputs::default();
    run_hardware_material_evaluator_geometry_probe(
        GpuSurfaceParameters::default(),
        1 << prism_render_material::ClosureKind::Emission as u32,
        link,
        &[
            [0.0, 1.0, 0.0],
            [0.14, 1.0, 0.0],
            [0.35, 1.0, 0.0],
            [0.0; 3],
        ],
        false,
        None,
        None,
        None,
        Some(incident_lighting_tests::SceneProbe {
            inputs: &lights,
            arm: incident_lighting_tests::Arm::Registered,
            corruption: None,
            coverage: None,
        }),
    );
}

#[test]
fn hardware_bound_coverage_blends_live_fields_and_textures_before_geometry_composition() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let w = b.scalar(0.25).unwrap();
    let blend = b.parameter_blend(a, z, w).unwrap();
    let third = b.surface_with_content_hash(schema, 3).unwrap();
    let interface = b.interface(1.0, 1.5).unwrap();
    let medium = b.medium([0.2; 3], 2.0).unwrap();
    let layered = b.layer(blend, third, interface, medium).unwrap();
    let mixed = b.mix(layered, z, w).unwrap();
    let mask = b.coverage_mask(0.4).unwrap();
    let root = b.coverage(mixed, mask).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let layout = Arc::new(
        DirectionalParameterLayout::compile_with_blend_schemas(&program, &[schema]).unwrap(),
    );
    let coverage = compile_bound_directional_coverage_body(&program, &layout).unwrap();
    let diagnostic = "var query=surface; var owner=custom; if(custom.header.execution_permutation_low==5u) {query.geometry.uv_footprint=0.0;query.geometry.footprint_valid=0u;query.geometry.uv_gradients=vec4<f32>(0.0);query.geometry.gradients_valid=0u;} if(custom.header.execution_permutation_low==6u) {owner.header.revision+=1u;} let c=prism_native_optical_coverage(query,owner,1u); let value=select(0.0,c.coverage,c.valid); return RegisteredOpticalResponse(vec3<f32>(0.0),vec3<f32>(0.0),1.0,true,RegisteredResponse(vec3<f32>(value,select(0.0,1.0,c.valid),0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0),true);";
    // Keep the enclosing diagnostic visible through material-aware traversal;
    // the independent queried program may legitimately report a hole/invalid.
    let sources = [
        OpticalResponseSource::new(0, diagnostic.into(),
            Some("return RegisteredOpticalCoverage(1.0,true);".into())),
        OpticalResponseSource::new(1,"return RegisteredOpticalResponse();".into(),Some(coverage)),
    ];
    let link = linked_registered_response_wgsl_with_optical(&[], &sources);
    for textured in [false, true] {
        let texels = [
            [200, 80, 40, 128],
            [128, 128, 255, 255],
            [80, 160, 200, 64],
            [128, 128, 255, 255],
        ];
        let mut blocks = Vec::new();
        let mut expected = Vec::new();
        for i in 0..7 {
            let mut leaves = Vec::new();
            let mut counts = Vec::new();
            for slot in layout.slots() {
                let hash = program
                    .nodes()
                    .iter()
                    .find_map(|n| (n.id == slot.node).then_some(&n.op))
                    .and_then(|op| {
                        if let prism_render_material::OpticalOp::SurfaceClosure {
                            content_hash,
                            ..
                        } = op
                        {
                            Some(*content_hash)
                        } else {
                            None
                        }
                    })
                    .unwrap();
                let mut p = GpuSurfaceParameters::default();
                (p.geometry_opacity, p.base_color[3]) = match hash {
                    1 => (0.5, 0.8),
                    2 => (1.0, 0.4),
                    _ => (if i == 4 { 0.0 } else { 0.8 }, 0.5),
                };
                leaves.push(DirectionalOpticalTerminal::new(p, [0.0; 3]).unwrap());
                counts.push(if textured && hash < 3 { 2 } else { 0 });
            }
            let mut block = DirectionalParameterBlock::new(layout.clone(), leaves).unwrap();
            block.set_texture_partition(0, &counts).unwrap();
            let mask_value = [0.0, 0.4, 1.0, 1.0, 0.4, 0.0, 0.0][i];
            let weight = if i == 3 { 1.0 } else { 0.25 };
            block
                .set_input(mask.node_id(), DirectionalInputValue::Coverage(mask_value))
                .unwrap();
            block
                .set_input(w.node_id(), DirectionalInputValue::Scalar(weight))
                .unwrap();
            // Both valid transport edits are deliberately irrelevant to geometry.
            block
                .set_input(
                    interface.node_id(),
                    DirectionalInputValue::Interface {
                        eta_a: 1.5,
                        eta_b: 1.0,
                        roughness: 0.0,
                        normal_variance: 0.0,
                    },
                )
                .unwrap();
            block
                .set_input(
                    medium.node_id(),
                    DirectionalInputValue::Medium {
                        absorption: [100.0; 3],
                        thickness: 4.0,
                    },
                )
                .unwrap();
            let aa = 0.8 * if textured { 128.0 / 255.0 } else { 1.0 };
            let ba = 0.4 * if textured { 64.0 / 255.0 } else { 1.0 };
            let blended_opacity = 0.5 * (1.0 - weight) + weight;
            let blended_alpha = aa * (1.0 - weight) + ba * weight;
            let bottom_coverage = if i == 4 { 0.0 } else { 0.4 };
            let layer = blended_opacity * blended_alpha * bottom_coverage;
            let area = layer * (1.0 - weight) + ba * weight;
            // The last two zero-mask queries remain distinguishable from a
            // valid hole: unknown sampling context and stale parameter owner.
            let invalid = (textured && i == 5) || i == 6;
            expected.push([
                if invalid { 0.0 } else { area * mask_value },
                if invalid { 0.0 } else { 1.0 },
                0.0,
            ]);
            blocks.push(block);
        }
        run_hardware_material_evaluator_texture_probe(
            GpuSurfaceParameters::default(),
            1 << prism_render_material::ClosureKind::Emission as u32,
            link.clone(),
            &expected,
            true,
            Some(&blocks),
            textured.then_some(&texels),
        );
    }
}
