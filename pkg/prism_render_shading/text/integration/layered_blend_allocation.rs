//! Allocation measurements include nested parameter resolution and live edits,
//! not only response composition after a precomputed terminal was supplied.

use super::*;
use prism_render_material::directional_codegen::blend_openpbr_terminals;

struct BlendProvider {
    defaults: DirectionalParameterBlock,
    calls: Cell<usize>,
}

impl LayeredSurfaceProvider for BlendProvider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        _: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        panic!("parameter-only leaves must not prepare separate BSDFs")
    }

    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
        inputs: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        self.calls.set(self.calls.get() + 1);
        let block = inputs.unwrap_or(&self.defaults);
        let [DirectionalInputValue::Scalar(inner), DirectionalInputValue::Scalar(outer)] =
            block.inputs()
        else {
            return None;
        };
        let [a, b, c] = block.terminals() else {
            return None;
        };
        let mixed = blend_openpbr_terminals(*a, *b, *inner).ok()?;
        let result = blend_openpbr_terminals(mixed, *c, *outer).ok()?;
        Some(LayeredTerminal {
            surface: prism_render_shading::surface_sample_from_parameters(&result.parameters),
            normal: result.normal,
            tangent: result.tangent,
            beam_transmittance: result.beam_transmittance,
        })
    }
}

/// The first and every subsequent preparation must remain allocation-free
/// while two weights and a leaf change; static preparation restores defaults.
/// The allocator's positive control lives in the owning integration binary.
#[test]
fn nested_parameter_blend_and_live_edits_allocate_nothing_after_workspace_creation() {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(7);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    let third = b.surface_with_content_hash(schema, 3).unwrap();
    let inner = b.scalar(0.25).unwrap();
    let outer = b.scalar(0.6).unwrap();
    let blend = b.parameter_blend(a, z, inner).unwrap();
    let root = b.parameter_blend(blend, third, outer).unwrap();
    let graph = b.finish(root, Default::default()).unwrap();
    let layout = Arc::new(
        DirectionalParameterLayout::compile_with_blend_schemas(&graph, &[schema]).unwrap(),
    );
    let mut a = DirectionalOpticalTerminal::new(Default::default(), [0.7; 3]).unwrap();
    a.parameters.emission_color = [1.0, 0.0, 0.0, 1.0];
    a.parameters.emission_luminance = 1.0;
    let mut z = a;
    z.parameters.emission_color = [0.0, 1.0, 0.0, 1.0];
    z.parameters.emission_luminance = 4.0;
    z.parameters.specular_roughness = 0.75;
    z.normal = [0.0, 0.6, 0.8];
    let mut third = a;
    third.parameters.emission_color = [0.0, 0.0, 1.0, 1.0];
    third.parameters.emission_luminance = 2.0;
    let mut block = DirectionalParameterBlock::new(layout, vec![a, z, third]).unwrap();
    let provider = BlendProvider {
        defaults: block.clone(),
        calls: Cell::new(0),
    };
    let program = CompiledLayeredResponse::compile(graph).unwrap();
    let budget = ShadingQuality::High.budget();
    let mut workspace = program.workspace();
    for (wi, wo, luminance) in [(0.25, 0.6, 1.0), (0.73, 0.4, 3.0), (1.0, 0.0, 2.0)] {
        block
            .set_input(inner.node_id(), DirectionalInputValue::Scalar(wi))
            .unwrap();
        block
            .set_input(outer.node_id(), DirectionalInputValue::Scalar(wo))
            .unwrap();
        let mut edited = a;
        edited.parameters.emission_luminance = luminance;
        block.set_terminal(0, edited).unwrap();
        // Derived emission is a product of interpolated color and luminance.
        // Assert it analytically, independently of the measured provider.
        let intensity = (luminance * (1.0 - wi) + 4.0 * wi) * (1.0 - wo) + 2.0 * wo;
        let expected =
            [(1.0 - wi) * (1.0 - wo), wi * (1.0 - wo), wo].map(|color| color * intensity);
        for _ in 0..128 {
            no_allocations("nested parameter blend prepare_with_inputs", || {
                program.prepare_with_inputs(
                    &mut workspace,
                    &provider,
                    &context([0.0, 0.0, 1.0]),
                    &block,
                )
            })
            .unwrap();
            let result = responses(&program, &mut workspace, &budget);
            for (actual, expected) in result.emission.emission.into_iter().zip(expected) {
                assert!((actual - expected).abs() < 1.0e-6);
            }
            no_allocations("nested parameter blend static prepare", || {
                program.prepare(&mut workspace, &provider, &context([0.0, 0.0, 1.0]))
            })
            .unwrap();
            let restored = responses(&program, &mut workspace, &budget);
            for (actual, expected) in restored
                .emission
                .emission
                .into_iter()
                .zip([0.57, 0.19, 1.14])
            {
                assert!((actual - expected).abs() < 1.0e-6);
            }
        }
    }
    assert_eq!(provider.calls.get(), 3 * 128 * 2);
    assert_eq!(provider.defaults.terminals(), &[a, z, third]);
}
