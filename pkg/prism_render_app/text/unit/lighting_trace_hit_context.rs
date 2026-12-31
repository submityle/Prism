// Native hit geometry is independent of interpolated shading frames. These
// tests exercise CPU traversal and the actual trace/evaluator/candidate graph.

use super::*;

#[derive(Clone, Copy)]
pub(super) struct GeometryProbe {
    pub(super) depth: f32,
    pub(super) slope: f32,
    pub(super) smooth_normal: [f32; 3],
    pub(super) observer_z: f32,
    pub(super) direction_scale: f32,
}

fn geometry() -> GeometryProbe {
    GeometryProbe {
        depth: -2.0,
        slope: 0.75,
        smooth_normal: [0.0, 0.6, 0.8],
        observer_z: 3.0,
        direction_scale: 2.0,
    }
}

/// A winding normal must come from world triangle edges, not the smooth normal
/// or ray direction. Non-unit rays retain their original parameterization.
#[test]
fn hit_context_preserves_world_position_winding_and_non_unit_ray_parameter() {
    for reversed in [false, true] {
        let mut vertices = [[4.0, 3.0, 4.0], [4.0, 7.0, 4.0], [4.0, 5.0, 8.0]];
        if reversed {
            vertices.swap(1, 2);
        }
        let bvh = Bvh::build(&[Triangle::new(vertices[0], vertices[1], vertices[2], 9)]);
        let attributes = RayHitAttributeRecord::new_with_tangents(
            prism_render_architecture::ray_scene::RayHitIdentity::new(1, 9, 1)
                .with_material_proof(0, 1, 1, [0; 5]),
            [[0.0; 2]; 3],
            [[0.8, 0.6, 0.0]; 3],
            [[0.0, 0.0, 1.0, 1.0]; 3],
        );
        let packed = GpuBvhBuffers::from_bvh(&bvh)
            .with_hit_attributes(vec![attributes])
            .unwrap();
        let scene = PackedTraceScene::from(&packed);
        let ray = TraceRay {
            origin: [10.0, 5.0, 6.0],
            direction: [-2.0, 0.0, 0.0],
            t_min: 0.001,
            t_max: 10.0,
            direction_pdf: 1.0,
            selection_u01: 0.5,
            differentials: None,
        };
        let hit = trace_reference(&scene, &[ray]).unwrap()[0];
        assert!(hit.hit);
        assert_eq!(hit.t, 3.0);
        assert_eq!(hit.position, [4.0, 5.0, 6.0]);
        assert_eq!(
            hit.geometry_normal,
            [if reversed { -1.0 } else { 1.0 }, 0.0, 0.0]
        );
        assert_ne!(hit.shading_normal, hit.geometry_normal);
        for (actual, expected) in hit.shading_normal.into_iter().zip([0.8, 0.6, 0.0]) {
            assert!((actual - expected).abs() < 1.0e-6);
        }
        let miss = trace_reference(
            &scene,
            &[TraceRay {
                origin: [10.0, 50.0, 6.0],
                ..ray
            }],
        )
        .unwrap()[0];
        assert!(!miss.hit);
        assert_eq!(miss.position, [0.0; 3]);
        assert_eq!(miss.geometry_normal, [0.0; 3]);
    }
}

/// A candidate cannot accept correct identity words beside a corrupted world
/// position or a normal copied from the material's shading frame.
#[test]
fn hit_context_corruption_is_rejected_by_candidate_reference() {
    let (scene, ray, hit) = candidate_fixture();
    let (surfaces, ids, radiance) = candidate_inputs();
    for corrupt in [0, 1, 2] {
        let mut bad = hit;
        match corrupt {
            0 => bad.position[0] += 0.25,
            1 => bad.geometry_normal = [0.6, 0.0, 0.8],
            _ => bad.position[1] = f32::NAN,
        }
        assert_eq!(
            build_gi_candidates_reference(&scene, &[ray], &[bad], &surfaces, &ids, 0, &radiance),
            Err(GiCandidateReferenceError::InvalidHitAttributes(0))
        );
    }
}

/// Pin the hit stride in both GPU consumers and the producer. ABI v1 cannot
/// authorize a v2 hit, even if other snapshot counts happen to be plausible.
#[test]
fn hit_context_stride_and_evaluator_abi_have_one_current_version() {
    assert_eq!(HIT_WORDS, 44);
    assert!(TRACE_WGSL.contains("const HIT_WORDS:u32=44u;"));
    assert!(CANDIDATE_WGSL.contains("const HIT_WORDS:u32=44u;"));
    let evaluator = include_str!("../../src/shaders/native_gi_material_evaluator.wesl");
    assert!(evaluator.contains("const HIT_WORDS: u32 = 44u;"));
    assert!(evaluator.contains("const MATERIAL_EVALUATOR_ABI_VERSION: u32 = 4u;"));
    let mut old = NativeGiMaterialEvaluatorConfig::empty();
    old.abi_version = 1;
    assert!(matches!(old.validate(), Err(
        prism_render_architecture::ray_scene::NativeGiMaterialEvaluatorConfigError::UnsupportedAbiVersion(1)
    )));
}

/// The published binding constants must describe the actual descriptors,
/// including sparse portable bindings and the optional direct-image arrays.
#[test]
fn evaluator_binding_contract_matches_portable_and_bindless_descriptors() {
    use prism_render_architecture::ray_scene::native_material_evaluator as abi;
    // The light tree is the evaluator's only optional binding. It costs one
    // extra storage buffer, and the portable floor is eight (the evaluator
    // already spends all eight), so the same pipeline is built with and
    // without it depending on the adapter. Pin both shapes explicitly rather
    // than recomputing the admission rule here: a test that re-derives the
    // rule cannot catch the rule going wrong.
    for (bindless, max_storage_buffers, tree) in [
        (false, 8, false),
        (false, 16, true),
        (true, 16, true),
    ] {
        let capabilities = rhi::DeviceCapabilities {
            backend: rhi::Backend::Noop,
            features: if bindless {
                rhi::Features::BINDLESS
            } else {
                rhi::Features::NONE
            },
            limits: rhi::Limits {
                max_bindings_per_bind_group: MATERIAL_TEXTURE_HEAP_CAPACITY,
                max_storage_buffers_per_shader_stage: max_storage_buffers,
                ..rhi::Limits::baseline()
            },
        };
        let device = Arc::new(DescriptorDevice {
            inner: prism_render_driver_null::NullDevice::new_with_capabilities(capabilities),
            capabilities,
            layouts: std::sync::Mutex::new(Vec::new()),
            groups: std::sync::Mutex::new(Vec::new()),
        });
        let pass = LightingTraceGpu::new(device.clone());
        let layouts = device.layouts.lock().unwrap();
        let bindings = |label| {
            layouts
                .iter()
                .find(|layout| layout.label.as_deref() == Some(label))
                .unwrap()
                .entries
                .iter()
                .map(|entry| entry.binding)
                .collect::<Vec<_>>()
        };
        // Binding 3 is the frame camera the cascade band measures from. It has
        // no ABI constant because the suffix block, not the layout, decides
        // whether a band may read it; the slot is unconditional all the same
        // (the pipeline layout is fixed at device creation) and a frame with no
        // camera binds a zeroed block with the suffix flag clear.
        const CAMERA_VIEW_BINDING: u32 = 3;
        assert_eq!(
            bindings("native-gi-material-evaluator-layout"),
            [
                abi::NATIVE_GI_TRACE_HITS_BINDING,
                abi::NATIVE_GI_EVALUATOR_CONFIG_BINDING,
                abi::NATIVE_GI_EVALUATIONS_BINDING,
                CAMERA_VIEW_BINDING,
                abi::NATIVE_GI_LOBE_SAMPLE_BUDGET_BINDING,
            ]
        );
        let mut material = vec![
            abi::NATIVE_GI_MATERIAL_HEADERS_BINDING,
            abi::NATIVE_GI_MATERIAL_PARAMETERS_BINDING,
            abi::NATIVE_GI_MATERIAL_TEXTURE_ROWS_BINDING,
            abi::NATIVE_GI_VT_PAGE_TABLE_BINDING,
            abi::NATIVE_GI_VT_CONFIG_BINDING,
            abi::NATIVE_GI_VT_ATLAS_BINDING,
            abi::NATIVE_GI_VT_SAMPLER_BINDING,
        ];
        // The ABI counts the rows the material bundle owns; the shadow atlas and
        // its comparison sampler close the layout after them and are not part of
        // that count. They carry no ABI constant either (the block carries their
        // layer offsets and the bias words), but they are unconditional: a frame
        // with no plan binds a neutral 1x1 depth atlas plus a `LessEqual`
        // comparison sampler and every read is gated on the suffix flag.
        const SHADOW_ATLAS_BINDING: u32 = 10;
        const SHADOW_SAMPLER_BINDING: u32 = 11;
        assert_eq!(
            (material.len() + if bindless { 3 } else { 0 }) as u32,
            if bindless {
                abi::NATIVE_GI_BINDLESS_MATERIAL_EVALUATOR_BINDING_COUNT
            } else {
                abi::NATIVE_GI_MATERIAL_EVALUATOR_BINDING_COUNT
            }
        );
        material.extend([SHADOW_ATLAS_BINDING, SHADOW_SAMPLER_BINDING]);
        if bindless {
            material.extend([
                abi::NATIVE_GI_TEXTURE_HEAP_BINDING,
                abi::NATIVE_GI_SAMPLER_HEAP_BINDING,
                abi::NATIVE_GI_TEXTURE_GENERATIONS_BINDING,
            ]);
        }
        assert_eq!(bindings("native-gi-material-evaluator-vt-layout"), material);
        let execution = if tree {
            vec![
                abi::NATIVE_GI_EXECUTION_TABLE_BINDING,
                abi::NATIVE_GI_LIGHT_TREE_BINDING,
            ]
        } else {
            vec![abi::NATIVE_GI_EXECUTION_TABLE_BINDING]
        };
        assert_eq!(
            bindings("native-gi-material-evaluator-execution-layout"),
            execution
        );
        assert_eq!(abi::NATIVE_GI_EVALUATOR_STATE_GROUP, 0);
        assert_eq!(abi::NATIVE_GI_MATERIAL_EVALUATOR_GROUP, 1);
        assert_eq!(abi::NATIVE_GI_EXECUTION_TABLE_GROUP, 2);
        drop(layouts);
        drop(pass);
        assert_eq!(device.inner.live_resource_count(), 0);
    }
}

fn context_inputs() -> &'static str {
    // The expected world winding is (-0.6, 0, 0.8), while the smooth normal
    // is (0, 0.6, 0.8). A unit direction masquerading as observer also fails.
    "let p=surface.geometry.position; let n=surface.geometry.normal; let s=surface.frame.normal; var rgb=vec3<f32>(0.0); if(all(abs(n-vec3<f32>(-0.6,0.0,0.8))<=vec3<f32>(0.0001)) && all(abs(s-vec3<f32>(0.0,0.6,0.8))<=vec3<f32>(0.0001)) && abs(view.position.z-3.0)<=0.0001 && abs(view.position.x-p.x)<=0.0001 && surface.geometry.footprint_valid==0u) {rgb=vec3<f32>(p.x+1.0,-p.z,view.position.z);}"
}

fn context_body() -> String {
    format!("{} return RegisteredResponse(rgb,vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0);", context_inputs())
}

fn probe_surface() -> (prism_render_material::GpuSurfaceParameters, u32) {
    use prism_render_material::ClosureKind;
    let surface = prism_render_material::GpuSurfaceParameters {
        anisotropy: 0.31,
        thin_film_weight: 0.2,
        ..Default::default()
    };
    let closures = [
        ClosureKind::Emission,
        ClosureKind::ClearCoat,
        ClosureKind::Sheen,
        ClosureKind::Subsurface,
        ClosureKind::Transmission,
    ]
    .into_iter()
    .fold(0, |mask, kind| mask | (1 << kind as u32));
    (surface, closures)
}

/// Three translated hits prove geometry/view inputs affect actual evaluated
/// radiance and reach GI candidates. Tolerance remains the shared 0.002 gate.
#[test]
fn hardware_registered_response_consumes_true_hit_geometry_and_observer() {
    use prism_render_material::response_source::{
        linked_registered_response_wgsl, RegisteredResponseSource,
    };
    let link = linked_registered_response_wgsl(&[RegisteredResponseSource::new(
        23,
        vec![context_body(); 3],
    )]);
    let (surface, closures) = probe_surface();
    run_hardware_material_evaluator_geometry_probe(
        surface,
        closures,
        link,
        &[[1.0, 2.0, 3.0], [4.0, 2.0, 3.0], [7.0, 2.0, 3.0]],
        false,
        None,
        None,
        Some(geometry()),
        None,
    );
}

/// The optical dispatcher must receive the same context as registered arms;
/// checking only the registered path would leave Layer's geometry-side guard
/// dependent on the material's perturbed normal.
#[test]
fn hardware_optical_response_consumes_true_hit_geometry_and_observer() {
    use prism_render_material::response_source::{
        linked_registered_response_wgsl_with_optical, OpticalResponseSource,
    };
    // The static body is a response-domain geometry probe, intentionally not
    // another BRDF or an independent model of the production layer transport.
    let body = format!("{} return RegisteredOpticalResponse(vec3<f32>(0.0),vec3<f32>(0.0),1.0,true,RegisteredResponse(rgb,vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),vec3<f32>(0.0),1.0),true);", context_inputs());
    // This response-only diagnostic explicitly models a fully covered surface.
    // It does not stand in for a production program's missing coverage source.
    let coverage = String::from("return RegisteredOpticalCoverage(1.0, true);");
    let sources: Vec<_> = (0..3)
        .map(|index| OpticalResponseSource::new(index, body.clone(), Some(coverage.clone())))
        .collect();
    let (surface, closures) = probe_surface();
    run_hardware_material_evaluator_geometry_probe(
        surface,
        closures,
        linked_registered_response_wgsl_with_optical(&[], &sources),
        &[[1.0, 2.0, 3.0], [4.0, 2.0, 3.0], [7.0, 2.0, 3.0]],
        true,
        None,
        None,
        Some(geometry()),
        None,
    );
}
