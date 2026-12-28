//! CPU allocation contract for prepared layered responses. This integration
//! binary owns its allocator; the library and other test binaries are unaffected.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    hint::black_box,
    sync::Arc,
};

use prism_render_material::{
    directional_codegen::DirectionalOpticalTerminal,
    directional_parameters::{
        DirectionalInputValue, DirectionalParameterBlock, DirectionalParameterLayout,
    },
    ClosureSchemaId, OpticalGraphBuilder, OpticalNodeId, OpticalProgram,
};
use prism_render_shading::{
    layered::{
        CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
        LayeredWorkspace,
    },
    response_output::ResponseOutput,
    DirectLightSample, LobeSampleBudget, ShadingFrame, ShadingQuality, SurfaceSample,
};

#[path = "../text/integration/layered_blend_allocation.rs"]
mod parameter_blend_allocation;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AllocationCounts {
    alloc: usize,
    alloc_zeroed: usize,
    realloc: usize,
}

thread_local! {
    // Const initialization and a Copy, non-dropping value keep allocator
    // bookkeeping allocation-free, including on its first use on a thread.
    static COUNTS: Cell<Option<AllocationCounts>> = const { Cell::new(None) };
}

struct CountingAllocator;

fn count(update: impl FnOnce(&mut AllocationCounts)) {
    // Ignore unavailable TLS during thread teardown. Only the thread with an
    // active scope contributes, so concurrent harness activity cannot interfere.
    let _ = COUNTS.try_with(|cell| {
        if let Some(mut counts) = cell.get() {
            update(&mut counts);
            cell.set(Some(counts));
        }
    });
}

// SAFETY: Every operation delegates unchanged to System. No pointer is read,
// retained or modified by bookkeeping, which uses only allocation-free TLS.
#[allow(unsafe_code, reason = "Integration-only forwarding allocation counter")]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(|c| c.alloc = c.alloc.saturating_add(1));
        // SAFETY: The caller supplies a valid allocation layout, forwarded as-is.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(|c| c.alloc_zeroed = c.alloc_zeroed.saturating_add(1));
        // SAFETY: The caller supplies a valid allocation layout, forwarded as-is.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(|c| c.realloc = c.realloc.saturating_add(1));
        // SAFETY: The caller guarantees ptr is a live allocation from this
        // allocator with this layout, and new_size satisfies realloc's contract.
        // All three arguments are passed unchanged to the underlying allocator.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: The caller guarantees ptr/layout describe a live allocation
        // from this allocator; that allocation came directly from System.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct CountingScope;

impl Drop for CountingScope {
    fn drop(&mut self) {
        // Also disable counting if the measured call unwinds.
        COUNTS.with(|cell| cell.set(None));
    }
}

fn measured<T>(call: impl FnOnce() -> T) -> (T, AllocationCounts) {
    COUNTS.with(|cell| {
        assert!(cell.get().is_none(), "allocation scopes must not nest");
        cell.set(Some(AllocationCounts::default()));
    });
    let scope = CountingScope;
    let result = black_box(call());
    let counts = COUNTS.with(|cell| cell.replace(None).unwrap());
    drop(scope);
    (result, counts)
}

fn no_allocations<T>(label: &str, call: impl FnOnce() -> T) -> T {
    let (result, counts) = measured(call);
    // Diagnostics and assertions run after disabling the counter.
    assert_eq!(counts, AllocationCounts::default(), "{label}");
    result
}

#[test]
fn allocation_counter_detects_allocation_and_reallocation() {
    let (_, counts) = measured(|| {
        let mut bytes = Vec::<u8>::with_capacity(black_box(8));
        bytes.resize(8, 1);
        bytes.reserve_exact(black_box(1024));
        black_box(&mut bytes);
    });
    assert!(counts.alloc > 0, "{counts:?}");
    assert!(counts.realloc > 0, "{counts:?}");
    no_allocations("counter scope resets", || black_box(42));
}

#[derive(Clone, Copy)]
struct OpticalInputs {
    weight: f32,
    coverage: f32,
    eta_a: f32,
    eta_b: f32,
    absorption: [f32; 3],
    thickness: f32,
}

const DEFAULTS: OpticalInputs = OpticalInputs {
    weight: 0.2,
    coverage: 0.8,
    eta_a: 1.0,
    eta_b: 1.2,
    absorption: [0.1, 0.2, 0.3],
    thickness: 0.5,
};

fn shared_input_graph(values: OpticalInputs) -> (CompiledLayeredResponse, [OpticalNodeId; 4]) {
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(1);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let z = b.surface_with_content_hash(schema, 2).unwrap();
    // Interleave inputs and executable nodes: source slots are not op indices.
    // Each of the four dynamic sources has two consumers in this nested DAG.
    let weight = b.scalar(values.weight).unwrap();
    let mixed = b.mix(a, z, weight).unwrap();
    let mask = b.coverage_mask(values.coverage).unwrap();
    let covered_a = b.coverage(a, mask).unwrap();
    let covered_mix = b.coverage(mixed, mask).unwrap();
    let interface = b.interface(values.eta_a, values.eta_b).unwrap();
    let medium = b.medium(values.absorption, values.thickness).unwrap();
    let first = b.layer(covered_a, covered_mix, interface, medium).unwrap();
    let second = b.layer(covered_a, first, interface, medium).unwrap();
    let root = b.mix(first, second, weight).unwrap();
    (
        CompiledLayeredResponse::compile(b.finish(root, Default::default()).unwrap()).unwrap(),
        [
            weight.node_id(),
            mask.node_id(),
            interface.node_id(),
            medium.node_id(),
        ],
    )
}

struct Provider {
    terminals: [LayeredTerminal; 2],
    calls: Cell<usize>,
}

impl LayeredSurfaceProvider for Provider {
    fn terminal(
        &self,
        _: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        self.calls.set(self.calls.get() + 1);
        match hash {
            1 => Some(self.terminals[0]),
            2 => Some(self.terminals[1]),
            _ => None,
        }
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

fn provider() -> Provider {
    Provider {
        calls: Cell::new(0),
        terminals: [
            LayeredTerminal {
                surface: SurfaceSample {
                    base_color: [0.7, 0.2, 0.1],
                    perceptual_roughness: 0.3,
                    transmission: 0.4,
                    thin_walled: 1.0,
                    geometry_opacity: 0.7,
                    emissive: [0.03, 0.01, 0.02],
                    ..Default::default()
                },
                normal: [0.0, 0.6, 0.8],
                tangent: [1.0, 0.0, 0.0],
                beam_transmittance: [0.9, 0.8, 0.7],
            },
            LayeredTerminal {
                surface: SurfaceSample {
                    base_color: [0.1, 0.3, 0.8],
                    perceptual_roughness: 0.6,
                    transmission: 0.6,
                    thin_walled: 1.0,
                    geometry_opacity: 0.9,
                    emissive: [0.2, 0.4, 0.1],
                    ..Default::default()
                },
                normal: [0.0, 0.0, 1.0],
                tangent: [1.0, 0.0, 0.0],
                beam_transmittance: [0.4, 0.5, 0.6],
            },
        ],
    }
}

fn context(view: [f32; 3]) -> LayeredShadingContext {
    LayeredShadingContext {
        frame: ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view,
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        },
        geometry_normal: [0.0, 0.0, 1.0],
        position: [0.0; 3],
        uv: [0.5; 2],
        uv_footprint: Some([[0.01, 0.0], [0.0, 0.01]]),
        uv_footprint_area: Some(0.0001),
    }
}

fn input_block(program: &CompiledLayeredResponse) -> DirectionalParameterBlock {
    let layout = Arc::new(DirectionalParameterLayout::compile(program.program()).unwrap());
    // These payloads are not sampled: preparation must call the provider.
    let terminals = layout
        .slots()
        .iter()
        .map(|_| DirectionalOpticalTerminal::new(Default::default(), [1.0; 3]).unwrap())
        .collect();
    DirectionalParameterBlock::new(layout, terminals).unwrap()
}

fn set_inputs(
    block: &mut DirectionalParameterBlock,
    nodes: [OpticalNodeId; 4],
    values: OpticalInputs,
) {
    for (node, value) in nodes.into_iter().zip([
        DirectionalInputValue::Scalar(values.weight),
        DirectionalInputValue::Coverage(values.coverage),
        DirectionalInputValue::Interface {
            eta_a: values.eta_a,
            eta_b: values.eta_b,
            roughness: 0.0,
            normal_variance: 0.0,
        },
        DirectionalInputValue::Medium {
            absorption: values.absorption,
            thickness: values.thickness,
        },
    ]) {
        block.set_input(node, value).unwrap();
    }
}

fn samples() -> [DirectLightSample; 4] {
    [
        [0.0, 0.0, 1.0],
        [0.6, 0.0, 0.8],
        [0.0, 0.8, 0.6],
        [0.0, 0.0, -1.0],
    ]
    .map(|direction| DirectLightSample {
        direction,
        illuminance: [1.0, 0.8, 0.6],
        visibility: 0.75,
    })
}

#[derive(Debug, PartialEq)]
struct Responses {
    direct: [ResponseOutput; 4],
    emission: ResponseOutput,
    integrated: ResponseOutput,
    empty: ResponseOutput,
}

fn responses(
    program: &CompiledLayeredResponse,
    workspace: &mut LayeredWorkspace,
    budget: &LobeSampleBudget,
) -> Responses {
    let samples = samples();
    let direct = samples.map(|sample| {
        no_allocations("evaluate_direct", || {
            program.evaluate_direct(
                black_box(&mut *workspace),
                black_box(sample),
                black_box(budget),
            )
        })
        .unwrap()
    });
    let emission = no_allocations("emission", || program.emission(workspace, budget)).unwrap();
    let integrated = no_allocations("integrate_direct_samples", || {
        program.integrate_direct_samples(workspace, samples, samples.len(), budget)
    })
    .unwrap();
    let empty = no_allocations("integrate_direct_samples (empty)", || {
        program.integrate_direct_samples(workspace, [], 0, budget)
    })
    .unwrap();
    assert_eq!(empty, emission);
    assert_eq!(integrated.emission, emission.emission);
    for channel in 0..3 {
        let direct_sum: f32 = direct.iter().map(|v| v.direct[channel]).sum();
        let transmission_sum: f32 = direct.iter().map(|v| v.transmission[channel]).sum();
        assert!((integrated.direct[channel] - direct_sum).abs() < 1.0e-6);
        assert!((integrated.transmission[channel] - transmission_sum).abs() < 1.0e-6);
    }
    Responses {
        direct,
        emission,
        integrated,
        empty,
    }
}

fn reference_responses(values: OpticalInputs, provider: &Provider) -> [Responses; 2] {
    // Recompile authored values as an oracle, without using runtime inputs.
    let (oracle, _) = shared_input_graph(values);
    let mut workspace = oracle.workspace();
    [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]].map(|view| {
        oracle
            .prepare(&mut workspace, provider, &context(view))
            .unwrap();
        responses(&oracle, &mut workspace, &ShadingQuality::High.budget())
    })
}

#[test]
fn layered_prepare_and_evaluation_allocate_nothing_after_workspace_creation() {
    const REPEATS: usize = 128;
    let (program, nodes) = shared_input_graph(DEFAULTS);
    let provider = provider();
    let budget = ShadingQuality::High.budget();
    let mut block = input_block(&program);
    let defaults = reference_responses(DEFAULTS, &provider);
    let mut workspace = program.workspace();

    // Include the block's defaults, two edits of the SAME block, and a static
    // prepare after every runtime prepare to catch stale coefficients.
    for values in [
        DEFAULTS,
        OpticalInputs {
            weight: 0.73,
            coverage: 0.25,
            eta_a: 1.33,
            eta_b: 1.6,
            absorption: [0.5, 0.2, 0.8],
            thickness: 1.3,
        },
        OpticalInputs {
            weight: 0.41,
            coverage: 0.6,
            eta_a: 1.7,
            eta_b: 1.0,
            absorption: [0.2, 0.7, 0.4],
            thickness: 0.9,
        },
    ] {
        set_inputs(&mut block, nodes, values);
        let expected = reference_responses(values, &provider);
        if values.coverage != DEFAULTS.coverage {
            assert_ne!(expected[0].integrated.alpha, defaults[0].integrated.alpha);
            assert_ne!(expected[0].emission.emission, defaults[0].emission.emission);
        }
        provider.calls.set(0);
        for _ in 0..REPEATS {
            for (index, view) in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]].into_iter().enumerate() {
                let ctx = context(view);
                // No warm-up on this workspace: its first prepare is measured.
                no_allocations("prepare_with_inputs", || {
                    program.prepare_with_inputs(&mut workspace, &provider, &ctx, &block)
                })
                .unwrap();
                assert_eq!(
                    responses(&program, &mut workspace, &budget),
                    expected[index]
                );
                no_allocations("prepare (restore authored defaults)", || {
                    program.prepare(&mut workspace, &provider, &ctx)
                })
                .unwrap();
                assert_eq!(
                    responses(&program, &mut workspace, &budget),
                    defaults[index]
                );
            }
        }
        // Both terminals must actually be sampled on EVERY preparation.
        assert_eq!(provider.calls.get(), REPEATS * 2 * 2 * 2);
    }
}
