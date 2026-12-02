//! Parameter providers consume the current bound snapshot before BSDF shading.

use super::*;
use core::cell::Cell;
use prism_render_material::{
    directional_codegen::{blend_openpbr_terminals, DirectionalOpticalTerminal},
    directional_parameters::DirectionalParameterLayout,
    OpticalGraphBuilder,
};

struct Provider {
    defaults: DirectionalParameterBlock,
    nested: bool,
    calls: Cell<usize>,
}

impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        _: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        panic!("parameter-only leaves must not be evaluated as independent BSDFs")
    }
    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        inputs: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        self.calls.set(self.calls.get() + 1);
        let inputs = inputs.unwrap_or(&self.defaults);
        let DirectionalInputValue::Scalar(weight) = inputs.inputs()[0] else {
            return None;
        };
        let mut result =
            blend_openpbr_terminals(inputs.terminals()[0], inputs.terminals()[1], weight).ok()?;
        if self.nested {
            result = blend_openpbr_terminals(result, inputs.terminals()[2], weight).ok()?;
        }
        LayeredTerminal::from_sampled_parameters(
            &result.parameters, result.normal, result.tangent, result.beam_transmittance,
        ).ok()
    }
}

fn fixture(
    nested: bool,
) -> (
    CompiledLayeredResponse,
    DirectionalParameterBlock,
    OpticalNodeId,
) {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let w = b.scalar(0.5).unwrap();
    let mixed = b.parameter_blend(a, z, w).unwrap();
    let root = if nested {
        let third = b.surface_with_content_hash(schema, 3).unwrap();
        b.parameter_blend(mixed, third, w).unwrap()
    } else {
        mixed
    };
    let program = b.finish(root, Default::default()).unwrap();
    let layout = Arc::new(
        DirectionalParameterLayout::compile_with_blend_schemas(&program, &[schema]).unwrap(),
    );
    let mut a = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    let mut z = a;
    a.parameters.emission_color = [1.0, 0.0, 0.0, 1.0];
    a.parameters.emission_luminance = 1.0;
    z.parameters.emission_color = [0.0, 1.0, 0.0, 1.0];
    z.parameters.emission_luminance = 4.0;
    let terminals = if nested { vec![a, z, a] } else { vec![a, z] };
    let block = DirectionalParameterBlock::new(layout, terminals).unwrap();
    (
        CompiledLayeredResponse::compile(program).unwrap(),
        block,
        w.node_id(),
    )
}

fn context() -> LayeredShadingContext {
    LayeredShadingContext {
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
    }
}

#[test]
fn parameter_blend_coverage_is_product_of_blended_fields_not_blended_coverages() {
    let (compiled,mut block,weight)=fixture(false);
    for (index,opacity,alpha) in [(0,0.5,0.25),(1,1.0,0.75)] {
        let mut t=block.terminals()[index];
        t.parameters.geometry_opacity=opacity;
        t.parameters.base_color[3]=alpha;
        block.set_terminal(index,t).unwrap();
    }
    let provider=Provider {defaults:block.clone(),nested:false,calls:Cell::new(0)};
    let mut workspace=compiled.workspace();
    for (w,coverage) in [(0.0,0.125),(0.25,0.234375),(0.5,0.375),(1.0,0.75)] {
        block.set_input(weight,DirectionalInputValue::Scalar(w)).unwrap();
        compiled.prepare_with_inputs(&mut workspace,&provider,&context(),&block).unwrap();
        assert_eq!(compiled.emission(&mut workspace,&LobeSampleBudget::default()).unwrap().alpha,coverage);
    }
}

/// Updates must reach the parameter resolver, preserve immutable old snapshots,
/// and evaluate nonlinear emission only after authored-field interpolation.
#[test]
fn parameter_blend_uses_current_inputs_and_static_prepare_restores_defaults() {
    let (compiled, mut block, weight) = fixture(false);
    let provider = Provider {
        defaults: block.clone(),
        nested: false,
        calls: Cell::new(0),
    };
    let mut workspace = compiled.workspace();
    compiled
        .prepare_with_inputs(&mut workspace, &provider, &context(), &block)
        .unwrap();
    assert_eq!(
        compiled
            .emission(&mut workspace, &LobeSampleBudget::default())
            .unwrap()
            .emission,
        [1.25, 1.25, 0.0]
    );
    block
        .set_input(weight, DirectionalInputValue::Scalar(1.0))
        .unwrap();
    compiled
        .prepare_with_inputs(&mut workspace, &provider, &context(), &block)
        .unwrap();
    assert_eq!(
        compiled
            .emission(&mut workspace, &LobeSampleBudget::default())
            .unwrap()
            .emission,
        [0.0, 4.0, 0.0]
    );
    compiled
        .prepare(&mut workspace, &provider, &context())
        .unwrap();
    assert_eq!(
        compiled
            .emission(&mut workspace, &LobeSampleBudget::default())
            .unwrap()
            .emission,
        [1.25, 1.25, 0.0]
    );
    assert_eq!(provider.calls.get(), 3);
    assert_eq!(
        workspace.terminals.len(),
        1,
        "source leaves consume no lighting workspace slots"
    );
}

/// Nested parameter work is resolved once per preparation. Adding incident
/// lights cannot repeat parameter blending or emission source evaluation.
#[test]
fn nested_parameter_blend_is_prepared_once_before_incident_light_integration() {
    let (compiled, block, _) = fixture(true);
    let provider = Provider {
        defaults: block.clone(),
        nested: true,
        calls: Cell::new(0),
    };
    let mut workspace = compiled.workspace();
    compiled
        .prepare_with_inputs(&mut workspace, &provider, &context(), &block)
        .unwrap();
    let result = compiled
        .integrate_direct_samples(
            &mut workspace,
            [DirectLightSample {
                direction: [0.0, 0.0, 1.0],
                illuminance: [1.0; 3],
                visibility: 1.0,
            }; 2],
            2,
            &LobeSampleBudget::default(),
        )
        .unwrap();
    assert_eq!(provider.calls.get(), 1);
    assert_eq!(result.emission, [1.3125, 0.4375, 0.0]);
}
