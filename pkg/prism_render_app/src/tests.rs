//! Tests for the render sub-app seam.
//!
//! The headless tests run on the null backend, so they need no window and no
//! GPU: they drive the full plugin → extract → render-schedule → frame-graph
//! path and assert on what the render world recorded. The wgpu test is gated on
//! a real adapter and reads the rendered frame back, so the same seam is proven
//! on hardware rather than only in the ring buffer.

use prism_app::App;
use prism_ecs::schedule::Schedules;
use prism_render_driver::{
    Adapter, CommandBuffer, Extent3d, ImageDataLayout, RenderQueue, TextureWrite,
};
use prism_render_driver_null::NullInstance;
use prism_render_runtime::RenderRuntime;
use std::collections::BTreeSet;

use crate::config::RenderAppConfig;
use crate::intent::{RenderIntent, RenderViewport};
use crate::label::{Render, RenderApp};
use crate::lighting::{
    evaluate_deterministic_direct, evaluate_deterministic_gi, ExtractedLightingInputs,
    LightingAreaInput, LightingDebugViewState, LightingDirectionalInput, LightingGiCandidateInput,
    LightingPlanState, LightingPunctualInput, LightingReceiverFootprints, LightingSceneInputs,
    LightingSurfaceInput,
};
use crate::lighting_gpu::{LightingCompositeMaterialBuffers, LightingGpuState};
use crate::plugin::{save_persisted_pso_cache, PrismRenderPlugin};
use crate::record::RenderRecord;
use crate::runtime_resource::RenderRuntimeResource;
use crate::stats::RenderFrameStats;
use crate::target::RenderTarget;
use crate::visibility_bridge::ExtractedVisibilityViews;

use crate::bin_queue::bin_indirect_args;
use crate::draw::{DrawFunctionId, DrawFunctions};
use crate::mesh_pipeline::{full_lobe_fallback, MeshPipelineKey, MeshPipelineSpecializer};
use crate::pipeline_cache::{
    hash_vertex_layouts, pso_device_fingerprint, PipelineCache, PipelineCachePersistenceStatus,
    PipelineCompiler, PipelineKey, PipelineResolution,
};
use crate::queue::{phase_for_material, phase_for_render_class};
use crate::queue::{CanonicalMaterialBindings, DrawRequest};
use crate::queue::{PhaseItem, RenderQueues};
use crate::sets::{RenderPhase, RenderSystems};
use crate::texture_cache::{TextureCache, TextureKey};
use crate::views::RenderViews;
use crate::{MaterialParameterBuffers, RenderMaterials};
use prism_ecs::prelude::{ResMut, Resource};
use prism_ecs::schedule::IntoSystemConfigs;
use prism_render_architecture::abi::GenerationalHandle;
use prism_render_architecture::gpu_scene::{CpuRenderScene, GeometryHandle, SceneHandle};
use prism_render_architecture::lighting::contract::{
    ChangeFields, FrameResourceBudget, GiCandidateAvailability, GiCandidateRejection,
    GiCandidateSource, LightingPlan, PlanCaps, RecipeId, Rejection, SceneStats, Tier,
};
use prism_render_architecture::lighting::DebugView;
use prism_render_architecture::shader_package::{
    ArtifactDigest, ExecutionFamily, ModuleId, ModuleIdentity, PermutationIndex, PermutationSpace,
    PersistedPsoCache, PipelineStateHash, PsoCacheKey, ShaderPackageId,
};
use prism_render_architecture::view_family::ViewKind;
use prism_render_material::{
    fallback_material_record, material_pipeline_state, BuiltinProgram, ChannelMask, CompiledEntry,
    DynamicChannels, GpuSurfaceParameters, MaterialBlendMode, MaterialDepthTest,
    MaterialExecutionBinding, MaterialExecutionTables, MaterialRegistry, MaterialRenderClass,
    MaterialRenderPhase, MaterialRenderTarget, ProgramRef, RenderDomain, ShadingPlan,
};
use prism_render_shading::{
    evaluate_principled_direct, surface_sample_from_parameters, DirectLightSample, ShadingFrame,
};

fn dense(index: u64) -> PermutationIndex {
    PermutationSpace::try_new([64])
        .unwrap()
        .check_index(index)
        .unwrap()
}

/// CPU oracle for the production composite's builtin-Lit path.
///
/// This deliberately mirrors the shader's light construction and does not
/// include ambient/GI: the composite receives those as a separate response
/// channel. Keeping the oracle on the same Principled contract prevents a
/// Lambert-vs-Principled comparison from masking GPU/CPU parity regressions.
fn evaluate_principled_gpu_oracle(
    position: [f32; 3],
    view_position: [f32; 3],
    normal: [f32; 3],
    albedo: [f32; 3],
    directionals: &[LightingDirectionalInput],
    punctuals: &[LightingPunctualInput],
    areas: &[LightingAreaInput],
) -> [f32; 3] {
    fn dot(left: [f32; 3], right: [f32; 3]) -> f32 {
        left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
    }
    fn cross(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
        [
            left[1] * right[2] - left[2] * right[1],
            left[2] * right[0] - left[0] * right[2],
            left[0] * right[1] - left[1] * right[0],
        ]
    }
    fn normalize(value: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
        let length_squared = dot(value, value);
        if length_squared > 1.0e-12 {
            let inverse_length = length_squared.sqrt().recip();
            return [
                value[0] * inverse_length,
                value[1] * inverse_length,
                value[2] * inverse_length,
            ];
        }
        fallback
    }
    fn sub(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
        [left[0] - right[0], left[1] - right[1], left[2] - right[2]]
    }
    fn scale(value: [f32; 3], scalar: f32) -> [f32; 3] {
        [value[0] * scalar, value[1] * scalar, value[2] * scalar]
    }
    fn add(left: [f32; 3], right: [f32; 3]) -> [f32; 3] {
        [left[0] + right[0], left[1] + right[1], left[2] + right[2]]
    }
    fn basis_tangent(direction: [f32; 3]) -> [f32; 3] {
        let n = normalize(direction, [0.0, 1.0, 0.0]);
        let reference = if n[1].abs() > 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        normalize(cross(reference, n), [1.0, 0.0, 0.0])
    }
    fn basis_bitangent(direction: [f32; 3]) -> [f32; 3] {
        let n = normalize(direction, [0.0, 1.0, 0.0]);
        normalize(cross(n, basis_tangent(n)), [0.0, 0.0, 1.0])
    }
    fn area_sample(light: &LightingAreaInput, sample_index: usize) -> [f32; 3] {
        let origin = [light.origin[0], light.origin[1], light.origin[2]];
        let vector_a = [light.vector_a[0], light.vector_a[1], light.vector_a[2]];
        if light.shape_kind[0] == 0 {
            let uv = [
                [-0.57735026, -0.57735026],
                [0.57735026, -0.57735026],
                [-0.57735026, 0.57735026],
                [0.57735026, 0.57735026],
            ][sample_index];
            return add(
                add(
                    origin,
                    scale(
                        [light.vector_b[0], light.vector_b[1], light.vector_b[2]],
                        light.shape[0] * uv[0],
                    ),
                ),
                scale(
                    [light.vector_c[0], light.vector_c[1], light.vector_c[2]],
                    light.shape[1] * uv[1],
                ),
            );
        }
        if light.shape_kind[0] == 1 {
            let offset = [[0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]][sample_index];
            return add(
                add(
                    origin,
                    scale(basis_tangent(vector_a), light.shape[0] * offset[0]),
                ),
                scale(basis_bitangent(vector_a), light.shape[0] * offset[1]),
            );
        }
        let axis = normalize(sub(vector_a, origin), [0.0, 1.0, 0.0]);
        let t = [0.125, 0.375, 0.625, 0.875][sample_index];
        let angle: f32 = [0.0, 1.5707963, 3.1415927, 4.712389][sample_index];
        let center = add(origin, scale(sub(vector_a, origin), t));
        let radial = add(
            scale(basis_tangent(axis), angle.cos()),
            scale(basis_bitangent(axis), angle.sin()),
        );
        add(center, scale(radial, light.shape[0]))
    }
    fn area_measure(light: &LightingAreaInput) -> f32 {
        if light.shape_kind[0] == 0 {
            4.0 * light.shape[0] * light.shape[1]
        } else if light.shape_kind[0] == 1 {
            core::f32::consts::PI * light.shape[0] * light.shape[0]
        } else {
            let origin = [light.origin[0], light.origin[1], light.origin[2]];
            let endpoint = [light.vector_a[0], light.vector_a[1], light.vector_a[2]];
            let segment = sub(endpoint, origin);
            let length = dot(segment, segment).sqrt();
            2.0 * core::f32::consts::PI * light.shape[0] * length
                + 4.0 * core::f32::consts::PI * light.shape[0] * light.shape[0]
        }
    }

    let normal = normalize(normal, [0.0, 1.0, 0.0]);
    let reference = if normal[1].abs() > 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let frame = ShadingFrame {
        normal,
        view: normalize(
            [
                view_position[0] - position[0],
                view_position[1] - position[1],
                view_position[2] - position[2],
            ],
            normal,
        ),
        tangent: normalize(cross(reference, normal), [1.0, 0.0, 0.0]),
        bitangent: normalize(cross(normal, cross(reference, normal)), [0.0, 0.0, 1.0]),
    };
    let parameters = GpuSurfaceParameters {
        base_color: [albedo[0], albedo[1], albedo[2], 1.0],
        ..GpuSurfaceParameters::default()
    };
    let surface = surface_sample_from_parameters(&parameters);
    let mut radiance = [0.0; 3];

    for light in directionals {
        radiance = add(
            radiance,
            evaluate_principled_direct(
                surface,
                frame,
                DirectLightSample {
                    direction: normalize(light.direction_to_light, frame.normal),
                    illuminance: light.illuminance,
                    visibility: light.visibility.clamp(0.0, 1.0),
                },
            ),
        );
    }
    for light in punctuals {
        let to_light = sub(light.position, position);
        let distance_squared = dot(to_light, to_light);
        if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
            continue;
        }
        let distance = distance_squared.sqrt();
        let direction = scale(to_light, distance.recip());
        let mut attenuation = 1.0 / distance_squared.max(1.0e-4);
        if light.range.is_finite() && light.range > 0.0 {
            let ratio = (distance_squared / (light.range * light.range)).min(1.0);
            let window = (1.0 - ratio * ratio).max(0.0);
            attenuation *= window * window;
        }
        if light.spot_scale != 0.0 {
            let cone = (dot(light.direction, scale(direction, -1.0)) * light.spot_scale
                + light.spot_offset)
                .clamp(0.0, 1.0);
            attenuation *= cone * cone;
        }
        radiance = add(
            radiance,
            evaluate_principled_direct(
                surface,
                frame,
                DirectLightSample {
                    direction,
                    illuminance: scale(light.intensity, attenuation),
                    // The production composite applies visibility to
                    // directionals; punctual visibility is encoded by the
                    // uploaded attenuation contract and is therefore 1 here.
                    visibility: 1.0,
                },
            ),
        );
    }
    for light in areas {
        let measure = area_measure(light);
        if !measure.is_finite() || measure <= 0.0 {
            continue;
        }
        for sample_index in 0..4 {
            let point = area_sample(light, sample_index);
            let to_light = sub(point, position);
            let distance_squared = dot(to_light, to_light);
            if !distance_squared.is_finite() || distance_squared <= 1.0e-8 {
                continue;
            }
            let direction = scale(to_light, distance_squared.sqrt().recip());
            let source_cosine = if light.shape_kind[0] == 0 || light.shape_kind[0] == 1 {
                dot(
                    normalize(
                        [light.vector_a[0], light.vector_a[1], light.vector_a[2]],
                        [0.0, -1.0, 0.0],
                    ),
                    scale(direction, -1.0),
                )
                .max(0.0)
            } else {
                let origin = [light.origin[0], light.origin[1], light.origin[2]];
                let endpoint = [light.vector_a[0], light.vector_a[1], light.vector_a[2]];
                let axis = normalize(sub(endpoint, origin), [0.0, 1.0, 0.0]);
                let center = scale(add(origin, endpoint), 0.5);
                let radial = normalize(sub(point, center), basis_tangent(axis));
                dot(radial, scale(direction, -1.0)).max(0.0)
            };
            radiance = add(
                radiance,
                evaluate_principled_direct(
                    surface,
                    frame,
                    DirectLightSample {
                        direction,
                        illuminance: scale(
                            [light.radiance[0], light.radiance[1], light.radiance[2]],
                            measure * 0.25 * source_cosine / distance_squared,
                        ),
                        visibility: (light.shape_kind[1] as f32).clamp(0.0, 1.0),
                    },
                ),
            );
        }
    }
    radiance
}

/// Builds the smallest verified builtin execution table used by native
/// production-frame fixtures. The table is shared by the material registry and
/// the identity/composite inputs so their dense indices cannot drift.
fn lighting_test_execution_tables(
    program_kind: BuiltinProgram,
) -> (MaterialExecutionTables, MaterialExecutionBinding) {
    use prism_render_architecture::{
        abi::{AbiHash, AbiVersion},
        shader_package::{
            ManifestExpectation, ShaderPackageId, ShaderPackageManifest, ShaderPackageRegistry,
            ShaderPackageVariantManifest,
        },
    };

    let permutations = PermutationSpace::new([1]);
    let manifest = ShaderPackageManifest {
        id: ShaderPackageId::new("lighting-composite-test"),
        source_revision: "1".into(),
        entry_point: "main".into(),
        abi_version: AbiVersion::from_parts(1, 0),
        abi_hash: AbiHash::from_bytes(
            prism_render_material::response_source::RESPONSE_FUNCTION_ABI.as_bytes(),
        ),
        variants: ShaderPackageVariantManifest::from_digests(
            &permutations,
            [ArtifactDigest([1; 32])],
        )
        .expect("lighting fixture variant manifest is valid"),
    };
    let compiled = CompiledEntry::from_response_wgsl(
        manifest.clone(),
        vec!["var response: RegisteredResponse; return response;".into()],
    )
    .expect("lighting fixture response source is valid");
    let mut packages = ShaderPackageRegistry::new();
    packages
        .register_verified(compiled.artifact().clone())
        .expect("lighting fixture artifact registers");
    packages
        .validate(
            &manifest.id,
            &ManifestExpectation::new(manifest.abi_version, manifest.abi_hash),
        )
        .expect("lighting fixture artifact validates");

    let mut tables = MaterialExecutionTables::new();
    let package = tables
        .register_package(&compiled, &packages)
        .expect("lighting fixture package registers");
    let program = tables
        .register_program(
            ProgramRef::Builtin(program_kind),
            &compiled,
            package,
            ModuleId(0),
            permutations,
        )
        .expect("lighting fixture builtin program registers");
    let plan = tables
        .register_plan(
            ShadingPlan::single_builtin(program_kind),
            program,
            None,
            match program_kind {
                BuiltinProgram::Lit => ExecutionFamily::FusedBuiltin,
                BuiltinProgram::Npr | BuiltinProgram::Unlit => ExecutionFamily::SplitResponse,
            },
            ChannelMask::default(),
        )
        .expect("lighting fixture builtin plan registers");
    let binding = tables
        .bind_raw(plan.get(), program.get(), package.get(), 0)
        .expect("lighting fixture binding validates");

    (tables, binding)
}

/// Builds the smallest real material/execution snapshot that the production
/// identity and composite passes accept. The permanent fallback row is
/// intentionally unbound, so a lighting fixture must use a published row with
/// a verified builtin-Lit execution tuple rather than pretending slot zero is
/// shadeable.
fn lighting_test_material_registry() -> MaterialRegistry {
    let (tables, binding) = lighting_test_execution_tables(BuiltinProgram::Lit);
    let mut registry = MaterialRegistry::new(2);
    let handle = registry
        .allocate()
        .expect("lighting fixture allocates material slot");
    assert_eq!(handle.index, 1, "slot zero remains the fallback row");
    let mut record = fallback_material_record(handle, 1);
    record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    registry
        .publish(record)
        .expect("lighting fixture material publishes");
    registry
        .install_execution_tables(&tables)
        .expect("lighting fixture tables install");
    registry
        .set_execution_binding(handle, binding)
        .expect("lighting fixture execution binding installs");
    registry
}

/// One canonical Lit row built the way the production publisher builds it:
/// the execution tuple comes from the real `MaterialExecutionTables::builtin()`
/// catalog, so the post-raster identity pass accepts it
/// (`surface_identity.wesl` `execution_tuple_is_supported`). A hand-assembled
/// package manifest produces a tuple the shipped verifier rejects, which shows
/// up as an invalid identity and therefore a transparent-black composite.
fn lighting_builtin_material_registry(program_kind: BuiltinProgram) -> MaterialRegistry {
    let tables = MaterialExecutionTables::builtin();
    let mut registry = MaterialRegistry::new(2);
    let handle = registry
        .allocate()
        .expect("lighting fixture allocates material slot");
    assert_eq!(handle.index, 1, "slot zero remains the fallback row");
    let mut record = fallback_material_record(handle, 1);
    record.response_plan = ShadingPlan::single_builtin(program_kind);
    let binding = tables
        .binding_for_plan_and_optical_program(&record.response_plan, None)
        .expect("the builtin plan is part of the builtin execution catalog");
    registry
        .publish(record)
        .expect("lighting fixture material publishes");
    registry
        .install_execution_tables(&tables)
        .expect("the builtin execution tables install");
    registry
        .set_execution_binding(handle, binding)
        .expect("lighting fixture execution binding installs");
    registry
}

#[test]
fn pso_persistence_is_wired_through_startup_explicit_save_and_shutdown() {
    let path = std::env::temp_dir().join(format!("prism-plugin-pso-{}", std::process::id()));
    let adapter = NullInstance::new()
        .request_adapter(&Default::default())
        .expect("the null backend has an adapter");
    let fingerprint = pso_device_fingerprint(adapter.info());
    let mut persisted = PersistedPsoCache::new(fingerprint.clone());
    persisted.insert(
        PsoCacheKey::new(ShaderPackageId::new("plugin-pso"), 4, PipelineStateHash(8)),
        vec![9, 8, 7],
    );
    std::fs::write(&path, persisted.encode()).expect("write startup image");

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::new(NullInstance::new()).with_pso_cache_path(path.clone()));
    assert!(app.try_finish(), "the render plugin finishes synchronously");
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let status = render.world.resource::<PipelineCachePersistenceStatus>();
    assert_eq!(status.load, Some(Ok(1)));
    assert_eq!(
        render
            .world
            .resource::<MeshPipelineSpecializer>()
            .pending_persisted_pipeline_count(),
        1
    );

    save_persisted_pso_cache::<NullInstance>(&mut app.sub_app_mut(RenderApp).unwrap().world);
    assert_eq!(
        app.get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<PipelineCachePersistenceStatus>()
            .save,
        Some(Ok(0))
    );

    app.run_shutdown();
    let bytes = std::fs::read(&path).expect("shutdown wrote destination");
    assert_eq!(
        PersistedPsoCache::load_for(&bytes, &fingerprint)
            .expect("shutdown image remains valid")
            .len(),
        0
    );
    let _ = std::fs::remove_file(path);
}

use prism_render_visibility::GpuRenderWorkItem;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::pipeline_pass::PassRole;
use crate::scene::{SceneRegistry, VisibilityWorkList};
use prism_render_driver::{
    BufferDescriptor, BufferId, BufferUsages, ColorTargetState, DeviceDescriptor, FragmentState,
    Instance, MultisampleState, PrimitiveState, PrimitiveTopology, RenderDevice,
    RenderPipelineDescriptor, RenderPipelineId, RequestAdapterOptions, ShaderModuleDescriptor,
    TextureDescriptor, TextureFormat, TextureUsages, VertexState,
};

/// A deterministic compiler gate for exercising the asynchronous cache without
/// racing the real worker.
struct GateCompiler {
    open: Mutex<bool>,
    wake: Condvar,
    result: RenderPipelineId,
    calls: AtomicUsize,
}

impl GateCompiler {
    fn new(result: RenderPipelineId) -> Arc<Self> {
        Arc::new(Self {
            open: Mutex::new(false),
            wake: Condvar::new(),
            result,
            calls: AtomicUsize::new(0),
        })
    }

    fn release(&self) {
        *self.open.lock().expect("gate compiler lock") = true;
        self.wake.notify_all();
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl PipelineCompiler for GateCompiler {
    fn compile(
        &self,
        _key: PipelineKey,
        _descriptor: &RenderPipelineDescriptor,
    ) -> RenderPipelineId {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let mut open = self.open.lock().expect("gate compiler lock");
        while !*open {
            open = self.wake.wait(open).expect("gate compiler wait");
        }
        self.result
    }
}

/// A prepared, position-only mesh bound to `geometry`, plus the table holding it.
///
/// Buffers belong to the geometry's own mesh (a vertex class is a vertex stage),
/// so a test that wants a drawable geometry needs a prepared mesh for it — which
/// is exactly what the frame's asset pipeline produces.
fn bind_prepared_mesh(
    registry: &mut SceneRegistry,
    device: &prism_render_driver_null::NullDevice,
    queue: &impl RenderQueue,
    geometry: GenerationalHandle,
    mesh_id: prism_asset::AssetId<prism_mesh::Mesh>,
    meshes: &mut crate::RenderAssets<crate::RenderMesh>,
) {
    let mesh = prism_mesh::Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            prism_mesh::MeshVertexAttribute::new(
                "Vertex_Position",
                prism_render_driver::VertexFormat::Float32x3,
                0,
            ),
            prism_mesh::VertexAttributeValues::Float32x3(vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]),
        )
        .expect("positions fit")
        .indexed(prism_mesh::Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
    use crate::render_asset::RenderAsset;
    let prepared = crate::RenderMesh::prepare(&mesh, mesh_id, device, queue, None)
        .expect("the test mesh prepares");
    meshes.insert(mesh_id, prepared);
    registry.bind_geometry_mesh(geometry, mesh_id);
}

/// A dummy vertex buffer id from the null device, for items that only need an id.
fn null_vertex_buffer(device: &prism_render_driver_null::NullDevice) -> BufferId {
    device.create_buffer(&BufferDescriptor {
        label: Some("test-vertices".into()),
        size: 64,
        usage: BufferUsages::VERTEX,
        mapped_at_creation: false,
    })
}

/// A mesh pipeline provider that hands every variant the same trivial
/// descriptor, so a test observes the *keys* the queue specializes rather than
/// the shader contents.
struct StubProvider {
    descriptor: RenderPipelineDescriptor,
}

impl StubProvider {
    fn new(device: &prism_render_driver_null::NullDevice) -> Self {
        let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        ));
        Self {
            descriptor: RenderPipelineDescriptor {
                label: Some("stub".into()),
                layout: None,
                vertex: VertexState {
                    module,
                    entry_point: "vs".into(),
                    buffers: vec![],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                fragment: None,
            },
        }
    }
}

impl crate::mesh_pipeline::MeshPipelineProvider for StubProvider {
    fn descriptor(&self, _: &MeshPipelineKey) -> RenderPipelineDescriptor {
        self.descriptor.clone()
    }
}

/// The pipeline cache builds a PSO once per content key, shares it, and destroys
/// it on the last release (or on clear).
#[test]
fn pipeline_cache_dedups_and_evicts_by_key() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");

    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let mut descriptor = RenderPipelineDescriptor {
        label: Some("cache-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };

    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[
            prism_render_driver::VertexFormat::Float32x3,
            prism_render_driver::VertexFormat::Float32x2,
        ],
    );
    let layout_hash = hash_vertex_layouts(core::slice::from_ref(&layout));
    descriptor.vertex.buffers = vec![layout.clone()];

    let mut cache = PipelineCache::new();
    let key = PipelineKey::from_descriptor(
        ExecutionFamily::FusedBuiltin,
        ModuleId(0xABCD),
        dense(7),
        &descriptor,
    );
    let first = cache.get_or_create(&device, key.clone(), &descriptor);
    let second = cache.get_or_create(&device, key.clone(), &descriptor);
    assert_eq!(first, second, "the same key returns the same pipeline");
    assert_eq!(cache.len(), 1, "the pipeline is built once");

    let other = PipelineKey::from_descriptor(
        ExecutionFamily::FusedBuiltin,
        ModuleId(0xABCD),
        dense(8),
        &descriptor,
    );
    let distinct = cache.get_or_create(&device, other, &descriptor);
    assert_ne!(distinct, first, "a different key compiles a new pipeline");
    assert_eq!(cache.len(), 2);

    // The key must separate pipelines that differ only in topology or shader:
    // keying on neither aliased two different PSOs onto one cache entry.
    let mut strip_descriptor = descriptor.clone();
    strip_descriptor.primitive.topology = PrimitiveTopology::TriangleStrip;
    strip_descriptor.primitive.strip_index_format = Some(prism_render_driver::IndexFormat::Uint16);
    let other_topology = PipelineKey::from_descriptor(
        ExecutionFamily::FusedBuiltin,
        ModuleId(0xABCD),
        dense(7),
        &strip_descriptor,
    );
    assert_ne!(other_topology, key, "topology is part of the identity");
    let other_shader = PipelineKey::from_descriptor(
        ExecutionFamily::FusedBuiltin,
        ModuleId(0x1234),
        dense(7),
        &descriptor,
    );
    assert_ne!(other_shader, key, "the shader identity is part of the key");

    // A layout with the same total stride but different attributes must not
    // hash equal: a single stride would alias these two vertex stages.
    let same_stride_other_attrs = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[
            prism_render_driver::VertexFormat::Float32x2,
            prism_render_driver::VertexFormat::Float32x3,
        ],
    );
    assert_eq!(
        same_stride_other_attrs.array_stride, layout.array_stride,
        "the layouts share a stride"
    );
    assert_ne!(
        hash_vertex_layouts(core::slice::from_ref(&same_stride_other_attrs)),
        layout_hash,
        "different attributes must hash differently"
    );
    assert_eq!(
        hash_vertex_layouts(core::slice::from_ref(&layout)),
        layout_hash,
        "the vertex layout hash is deterministic"
    );

    assert!(
        !cache.release(&device, &key),
        "one of the two references still holds the pipeline"
    );
    assert!(cache.release(&device, &key), "the last release evicts");
    assert_eq!(cache.len(), 1);
    assert!(!cache.release(&device, &key), "an absent key is a no-op");

    cache.clear(&device);
    assert!(cache.is_empty(), "clear destroys every cached pipeline");
}

/// The texture cache uploads a texture once per key, shares it, and destroys it
/// on the last release (or on clear).
#[test]
fn texture_cache_dedups_and_evicts_by_key() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");

    let descriptor = TextureDescriptor::new_2d(
        Extent3d::new_2d(2, 2),
        TextureFormat::Rgba8Unorm,
        TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
    );
    let pixels = [0u8; 2 * 2 * 4];
    let layout = ImageDataLayout {
        offset: 0,
        bytes_per_row: Some(8),
        rows_per_image: Some(2),
    };

    let mut cache = TextureCache::new();
    let a = cache.get_or_create(&device, &queue, TextureKey(1), &descriptor, &pixels, layout);
    let b = cache.get_or_create(&device, &queue, TextureKey(1), &descriptor, &pixels, layout);
    assert_eq!(a, b, "the same key returns the same texture");
    assert_eq!(cache.len(), 1, "the texture is uploaded once");

    cache.get_or_create(&device, &queue, TextureKey(2), &descriptor, &[], layout);
    assert_eq!(cache.len(), 2, "a different key creates a new texture");

    assert!(
        !cache.release(&device, &TextureKey(1)),
        "one of the two references still holds the texture"
    );
    assert!(
        cache.release(&device, &TextureKey(1)),
        "the last release evicts"
    );
    assert_eq!(cache.len(), 1);

    cache.clear(&device);
    assert!(cache.is_empty(), "clear destroys every cached texture");
}

/// The mesh queue separates phases and sorts each one deterministically.
#[test]
fn render_queues_are_phased_and_sort_deterministically() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("queue-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    });

    let geometry = GenerationalHandle::new(2, 1);
    let material = GenerationalHandle::new(3, 1);
    let scene = GenerationalHandle::new(4, 1);
    let vertices = null_vertex_buffer(&device);
    let item = |order: u64| PhaseItem {
        pipeline,
        draw: DrawFunctionId(0),
        geometry,
        vertices: vec![vertices],
        vertex_sizes: vec![64],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material,
        scene,
        order,
    };

    let mut queues = RenderQueues::new();
    // Pushed out of order on purpose: `sort` must impose the order.
    queues.push(RenderPhase::Opaque, item(5));
    queues.push(RenderPhase::Opaque, item(1));
    queues.push(RenderPhase::Transparent, item(0));

    assert_eq!(queues.phase(RenderPhase::Opaque).len(), 2);
    assert!(
        queues.phase(RenderPhase::Stylized).is_empty(),
        "phases are isolated"
    );
    assert_eq!(queues.len(), 3);

    queues.sort();
    let orders: Vec<u64> = queues
        .phase(RenderPhase::Opaque)
        .iter()
        .map(|item| item.order)
        .collect();
    assert_eq!(orders, [1, 5], "the phase sorts by its order key");

    queues.clear();
    assert!(queues.is_empty(), "clear drops every queued item");
}

/// Recording a phase invokes each item's registered draw function, in queue
/// order.
#[test]
fn recording_a_phase_invokes_each_draw_function() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let make_pipeline = |label: &str| {
        device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(label.into()),
            layout: None,
            vertex: VertexState {
                module,
                entry_point: "vs".into(),
                buffers: vec![],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: None,
        })
    };
    let pipeline_a = make_pipeline("record-a");
    let pipeline_b = make_pipeline("record-b");

    // The recording context logs the pipeline each item binds, so the recorded
    // order is observable without a GPU.
    #[derive(Default)]
    struct PipelineLog(Vec<prism_render_driver::RenderPipelineId>);
    impl crate::MeshRecorder for PipelineLog {
        fn set_pipeline(&mut self, pipeline: prism_render_driver::RenderPipelineId) {
            self.0.push(pipeline);
        }
        fn set_vertex_buffer(
            &mut self,
            _: u32,
            _: BufferId,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn set_index_buffer(
            &mut self,
            _: BufferId,
            _: prism_render_driver::IndexFormat,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn draw(&mut self, _: core::ops::Range<u32>, _: core::ops::Range<u32>) {}
        fn draw_indexed(&mut self, _: core::ops::Range<u32>, _: i32, _: core::ops::Range<u32>) {}
        fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {}
        fn multi_draw_indirect(
            &mut self,
            _: prism_render_graph::BufferHandle,
            _: u64,
            _: u32,
            _: u32,
        ) {
        }
    }

    let mut functions = DrawFunctions::new();
    let draw = functions.register(|item, ctx| ctx.set_pipeline(item.pipeline));

    let geometry = GenerationalHandle::new(2, 1);
    let material = GenerationalHandle::new(3, 1);
    let scene = GenerationalHandle::new(4, 1);
    let vertices = null_vertex_buffer(&device);
    let mut queues = RenderQueues::new();
    for (pipeline, order) in [(pipeline_a, 2u64), (pipeline_b, 1)] {
        queues.push(
            RenderPhase::Opaque,
            PhaseItem {
                pipeline,
                draw,
                geometry,
                vertices: vec![vertices],
                vertex_sizes: vec![64],
                indices: None,
                index_size: None,
                first: 0,
                count: 3,
                base_vertex: 0,
                indirect: None,
                lod_level: 0,
                material,
                scene,
                order,
            },
        );
    }
    queues.sort();

    let mut recorded = PipelineLog::default();
    queues.record(RenderPhase::Opaque, &mut recorded, &functions);
    assert_eq!(
        recorded.0,
        [pipeline_b, pipeline_a],
        "items record in sorted order (order 1 before order 2)"
    );

    // An unknown id is a no-op, never a panic.
    functions.call(
        DrawFunctionId(99),
        &queues.phase(RenderPhase::Opaque)[0],
        &mut recorded,
    );
    assert_eq!(recorded.0.len(), 2, "an unknown id records nothing");
}

/// The queue stage end to end: visible work items resolve, specialize, and
/// land in their phase; a work item with no resident material is skipped.
#[test]
fn fill_from_visibility_resolves_and_queues() {
    use crate::mesh_pipeline::MeshPipelineProvider;
    use crate::scene::{MeshClass, SceneRegistry};
    use prism_render_architecture::geometry::{
        GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
    };
    use prism_render_visibility::{GpuRenderWorkItem, WorkSortKey};

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));

    struct Stub {
        descriptor: RenderPipelineDescriptor,
    }
    impl MeshPipelineProvider for Stub {
        fn descriptor(&self, _: &MeshPipelineKey) -> RenderPipelineDescriptor {
            self.descriptor.clone()
        }
    }
    let provider = Stub {
        descriptor: RenderPipelineDescriptor {
            label: Some("stub".into()),
            layout: None,
            vertex: VertexState {
                module,
                entry_point: "vs".into(),
                buffers: vec![],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: None,
        },
    };

    let geometry = GenerationalHandle::new(1, 1);
    let material = GenerationalHandle::new(2, 1);
    let scene = GenerationalHandle::new(3, 1);
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );

    let mut registry = SceneRegistry::new();
    registry.insert_geometry(GeometryRecord {
        handle: geometry,
        revision: 1,
        vertex_buffer_class: 5,
        index_buffer_class: 0,
        primitive_start: 0,
        primitive_count: 1,
        lods: vec![GeometryLodRecord {
            level: 0,
            primitive_kind: GeometryPrimitiveKind::Indexed,
            element_count: 6,
            first_element: 0,
            base_vertex: 0,
            vertex_count: 4,
            screen_error: 0.0,
            resident: true,
            fallback: false,
        }],
    });
    registry.insert_material(prism_render_material::fallback_material_record(material, 1));
    registry
        .set_material_passes(
            material,
            vec![crate::PassDescriptor {
                role: PassRole::Surface,
                execution_family: ExecutionFamily::FusedBuiltin,
                response_module_id: ModuleId(1),
                permutation_index: dense(1),
                fallback_permutation: Some(dense(63)),
                render_phase: RenderPhase::Opaque,
                draw: None,
                sort_class: crate::PassDescriptorClass::SURFACE,
                shader_package: None,
            }],
        )
        .unwrap();
    registry.insert_mesh_class(
        5,
        MeshClass::new(vec![layout], PrimitiveTopology::TriangleList),
    );
    let mut meshes = crate::RenderAssets::<crate::RenderMesh>::new();
    bind_prepared_mesh(
        &mut registry,
        &device,
        &queue,
        geometry,
        prism_asset::AssetId::new(prism_asset::AssetIndex::from_parts(0, 1)),
        &mut meshes,
    );

    let item = |material: GenerationalHandle| GpuRenderWorkItem {
        scene,
        geometry,
        material,
        lod_or_cluster: 0,
        pass_mask: Default::default(),
        visibility_stages: Default::default(),
        sort_key: WorkSortKey::new(0, 0, 0, 0, 3),
    };
    let work = [item(material), item(GenerationalHandle::new(9, 1))];

    let mut queues = RenderQueues::new();
    let mut specializer = MeshPipelineSpecializer::new();
    let queued = queues.fill_from_visibility(
        &device,
        &mut specializer,
        &registry,
        &meshes,
        &work,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );

    assert_eq!(queued, 1, "the non-resident material is skipped");
    assert_eq!(
        queues.phase(RenderPhase::Opaque).len(),
        1,
        "the draw lands in the opaque phase"
    );
    assert_eq!(
        specializer.pipeline_count(),
        2,
        "one specialization plus its full-lobe fallback"
    );
}

/// The scene registry resolves a visibility work item into a queueable draw,
/// and skips one whose material is not resident.
#[test]
fn scene_registry_resolves_a_work_item() {
    use crate::scene::{MeshClass, SceneRegistry};
    use prism_render_architecture::geometry::{
        GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
    };
    use prism_render_visibility::{GpuRenderWorkItem, WorkSortKey};

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");

    let geometry = GenerationalHandle::new(1, 1);
    let material = GenerationalHandle::new(2, 1);
    let scene = GenerationalHandle::new(3, 1);
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );

    let mut registry = SceneRegistry::new();
    registry.insert_geometry(GeometryRecord {
        handle: geometry,
        revision: 1,
        vertex_buffer_class: 5,
        index_buffer_class: 0,
        primitive_start: 0,
        primitive_count: 1,
        lods: vec![GeometryLodRecord {
            level: 0,
            primitive_kind: GeometryPrimitiveKind::Indexed,
            element_count: 6,
            first_element: 0,
            base_vertex: 0,
            vertex_count: 4,
            screen_error: 0.0,
            resident: true,
            fallback: false,
        }],
    });
    registry.insert_material(prism_render_material::fallback_material_record(material, 1));
    registry.insert_mesh_class(
        5,
        MeshClass::new(vec![layout.clone()], PrimitiveTopology::TriangleList),
    );
    let mut meshes = crate::RenderAssets::<crate::RenderMesh>::new();
    bind_prepared_mesh(
        &mut registry,
        &device,
        &queue,
        geometry,
        prism_asset::AssetId::new(prism_asset::AssetIndex::from_parts(0, 1)),
        &mut meshes,
    );

    let item = GpuRenderWorkItem {
        scene,
        geometry,
        material,
        lod_or_cluster: 0,
        pass_mask: Default::default(),
        visibility_stages: Default::default(),
        sort_key: WorkSortKey::new(0, 0, 0, 0, 7),
    };
    let draw = registry
        .resolve(&item, &meshes, None, 1, DrawFunctionId(0))
        .expect("a resident geometry + material resolves");
    assert_eq!(
        draw.phase,
        RenderPhase::Opaque,
        "the opaque family phases here"
    );
    assert_eq!(draw.order, 7, "the work item's sort key carries through");
    assert_eq!(draw.lod_level, 0, "the resolved LOD level is carried");
    assert_eq!(draw.variant.topology, PrimitiveTopology::TriangleList);
    assert_eq!(draw.layout, vec![layout], "the class's layout is used");

    let missing_material = GpuRenderWorkItem {
        material: GenerationalHandle::new(9, 1),
        ..item
    };
    assert!(
        registry
            .resolve(&missing_material, &meshes, None, 1, DrawFunctionId(0))
            .is_none(),
        "a non-resident material is skipped, not an error"
    );
}

/// Filling the queue specializes each resolved draw and appends it to its phase.
#[test]
fn filling_the_queue_specializes_and_appends() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let descriptor = RenderPipelineDescriptor {
        label: Some("fill-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };

    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId(9),
        permutation_index: dense(1),
        fallback_permutation: Some(dense(63)),
        color_format: Some(TextureFormat::Rgba8Unorm),
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let layout_a = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout_b = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x2],
    );
    let geometry = GenerationalHandle::new(2, 1);
    let material = GenerationalHandle::new(3, 1);
    let scene = GenerationalHandle::new(4, 1);
    let vertices = null_vertex_buffer(&device);
    let request = |layout: prism_render_driver::VertexBufferLayout, order: u64| DrawRequest {
        phase: RenderPhase::Opaque,
        variant,
        layout: vec![layout],
        vertices: vec![vertices],
        vertex_sizes: vec![64],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        lod_level: 0,
        geometry,
        material,
        scene,
        order,
        draw: DrawFunctionId(0),
    };

    let mut specializer = MeshPipelineSpecializer::new();
    let mut queues = RenderQueues::new();
    queues.fill(
        &device,
        &mut specializer,
        [
            request(layout_a.clone(), 0),
            request(layout_a, 1),
            request(layout_b, 2),
        ],
        |_| descriptor.clone(),
    );

    assert_eq!(
        queues.phase(RenderPhase::Opaque).len(),
        3,
        "every draw queues"
    );
    assert_eq!(
        specializer.pipeline_count(),
        4,
        "two distinct layouts specialize two pipelines plus their fallbacks"
    );
}

/// Surface draws are phased by blend family only — the illumination axis is a
/// response, not a phase.
#[test]
fn material_render_class_selects_the_phase() {
    use MaterialRenderClass::{
        Additive, Masked, MaskedTwoSided, Opaque, OpaqueTwoSided, Transmissive, Transparent,
    };
    for class in [Opaque, OpaqueTwoSided, Masked, MaskedTwoSided] {
        assert_eq!(
            phase_for_render_class(class),
            RenderPhase::Opaque,
            "{class:?} is opaque-family"
        );
    }
    for class in [Transmissive, Transparent, Additive] {
        assert_eq!(
            phase_for_render_class(class),
            RenderPhase::Transparent,
            "{class:?} is transparent-family"
        );
    }
    let mut water =
        prism_render_material::fallback_material_record(GenerationalHandle::new(90, 1), 1);
    water.features |= prism_render_material::MaterialFeatureFlags::WATER;
    assert_eq!(phase_for_material(&water), RenderPhase::Transparent);
    let water_state = material_pipeline_state(&water);
    assert_eq!(water_state.phase, MaterialRenderPhase::Transparent);
    assert_eq!(water_state.target, MaterialRenderTarget::HdrTransparent);
    assert_eq!(water_state.blend, MaterialBlendMode::PremultipliedAlpha);
    assert_eq!(water_state.depth_test, MaterialDepthTest::LessEqual);
    assert!(!water_state.depth_write);
    water.render_domain = RenderDomain::Hair;
    water.features = prism_render_material::MaterialFeatureFlags::default();
    assert_eq!(phase_for_material(&water), RenderPhase::Opaque);
    water.render_domain = RenderDomain::Volume;
    assert_eq!(phase_for_material(&water), RenderPhase::Custom);
}

/// Mesh specialization builds one pipeline per `(variant, layout)` pair and
/// reuses it.
#[test]
fn mesh_specialization_dedups_by_variant_and_layout() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let descriptor = RenderPipelineDescriptor {
        label: Some("mesh-specialize".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };

    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId(0x55),
        permutation_index: dense(3),
        fallback_permutation: None,
        color_format: Some(TextureFormat::Rgba8Unorm),
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let layout_a = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout_b = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x2],
    );

    let mut specializer = MeshPipelineSpecializer::new();
    let a1 = specializer.specialize(
        &device,
        variant,
        core::slice::from_ref(&layout_a),
        descriptor.clone(),
    );
    let a2 = specializer.specialize(
        &device,
        variant,
        core::slice::from_ref(&layout_a),
        descriptor.clone(),
    );
    assert_eq!(a1, a2, "the same variant + layout reuses the pipeline");
    assert_eq!(specializer.pipeline_count(), 1);

    let b = specializer.specialize(
        &device,
        variant,
        core::slice::from_ref(&layout_b),
        descriptor.clone(),
    );
    assert_ne!(a1, b, "a different layout specializes a new pipeline");
    assert_eq!(specializer.pipeline_count(), 2);

    assert!(specializer.release(&device, variant, core::slice::from_ref(&layout_b)));
    assert_eq!(specializer.pipeline_count(), 1);
    specializer.clear(&device);
    assert_eq!(specializer.pipeline_count(), 0);
}

/// Fallback is declared by the owning package, never inferred from mask bits.
#[test]
fn full_lobe_fallback_uses_the_declared_dense_index() {
    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::SplitResponse,
        response_module_id: ModuleId(17),
        permutation_index: dense(4),
        fallback_permutation: Some(dense(63)),
        color_format: Some(TextureFormat::Rgba8Unorm),
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let fallback = full_lobe_fallback(variant).unwrap();
    assert_eq!(fallback.permutation_index, dense(63));
    assert_eq!(fallback.response_module_id, variant.response_module_id);
    assert_eq!(fallback.execution_family, variant.execution_family);
    assert_eq!(fallback.color_format, variant.color_format);
    assert!(full_lobe_fallback(MeshPipelineKey {
        fallback_permutation: None,
        ..variant
    })
    .is_none());
}

#[test]
fn response_modules_are_interned_dense_checked_and_composition_resident() {
    use crate::mesh_pipelines::{
        ResponseModuleCache, ResponseModuleCacheError, ResponseModuleSpec,
    };

    let adapter = NullInstance::new()
        .request_adapter(&RequestAdapterOptions::default())
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let space = PermutationSpace::try_new([2]).unwrap();
    let descriptor = ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    );
    let spec = ResponseModuleSpec {
        execution_family: ExecutionFamily::SplitResponse,
        identity: ModuleIdentity {
            package: ShaderPackageId::new("app.response.test"),
            digest: ArtifactDigest([9; 32]),
            entry_point: "vs".into(),
            binding_layout_digest: [7; 32],
        },
        permutations: space.clone(),
        full_lobe_fallback: Some(space.check_index(1).unwrap()),
        descriptor: descriptor.clone(),
        builtin: false,
    };
    let mut modules = ResponseModuleCache::new();
    let first = modules.intern(&device, spec.clone()).unwrap();
    assert_eq!(modules.intern(&device, spec.clone()), Ok(first));
    assert_eq!(
        modules.len(),
        1,
        "same package/module identity shares one RHI module"
    );
    let composition = modules.ensure_composition_kernel(&device).unwrap();
    assert_ne!(composition, first);
    assert!(modules.composition_kernel().is_some());
    assert_eq!(
        modules.len(),
        2,
        "composition is a resident module, not a per-material package"
    );

    let mut fused_custom = spec.clone();
    fused_custom.execution_family = ExecutionFamily::FusedBuiltin;
    assert_eq!(
        modules.intern(&device, fused_custom),
        Err(ResponseModuleCacheError::FusedCustom)
    );
    let mut changed_execution = spec.clone();
    changed_execution.execution_family = ExecutionFamily::Composition;
    changed_execution.builtin = true;
    assert_eq!(
        modules.intern(&device, changed_execution),
        Err(ResponseModuleCacheError::ExecutionDeclarationChanged(first))
    );

    let mut specializer = MeshPipelineSpecializer::new();
    specializer.sync_response_modules(&modules);
    let provider = StubProvider::new(&device);
    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::SplitResponse,
        response_module_id: first,
        permutation_index: space.check_index(1).unwrap(),
        fallback_permutation: Some(space.check_index(1).unwrap()),
        color_format: None,
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    assert!(specializer
        .specialize_with_provider(&device, variant, &[], &provider)
        .is_ready());
    let invalid = MeshPipelineKey {
        permutation_index: dense(2),
        ..variant
    };
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        specializer.specialize_with_provider(&device, invalid, &[], &provider);
    }))
    .is_err());
}

/// A cold specialization resolves to the über fallback immediately; the worker
/// result then replaces it on the next lookup.
#[test]
fn async_pipeline_cache_serves_fallback_then_switches() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let mut descriptor = RenderPipelineDescriptor {
        label: Some("async-cache-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout = core::slice::from_ref(&layout);

    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId(1),
        permutation_index: dense(1),
        fallback_permutation: Some(dense(63)),
        color_format: Some(TextureFormat::Rgba8Unorm),
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let fallback = full_lobe_fallback(variant).expect("fallback variant");
    descriptor.vertex.buffers = layout.to_vec();
    let target_key = PipelineKey::from_descriptor(
        variant.execution_family,
        variant.response_module_id,
        variant.permutation_index,
        &descriptor,
    );
    let fallback_key = PipelineKey::from_descriptor(
        fallback.execution_family,
        fallback.response_module_id,
        fallback.permutation_index,
        &descriptor,
    );
    assert_ne!(target_key, fallback_key, "the test uses a partial lobe set");

    let compiler = GateCompiler::new(RenderPipelineId::from_parts(101, 1));
    let mut cache = PipelineCache::with_compiler(compiler.clone());
    let first = cache.resolve_or_request(
        &device,
        target_key.clone(),
        descriptor.clone(),
        fallback_key.clone(),
        descriptor.clone(),
    );
    assert!(
        matches!(first, PipelineResolution::Fallback(_)),
        "a cold permutation must use the fallback immediately"
    );
    assert_eq!(cache.pending_len(), 1);
    compiler.release();
    for _ in 0..10_000 {
        cache.pump(&device);
        if cache.pending_len() == 0 {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(compiler.calls(), 1, "the worker compiles the key once");
    let second = cache.resolve_or_request(
        &device,
        target_key,
        descriptor.clone(),
        fallback_key,
        descriptor,
    );
    assert_eq!(
        second,
        PipelineResolution::Ready(compiler.result),
        "the completed specialization replaces the fallback"
    );
}

/// A frame that discovers more cold permutations than the in-flight bound
/// queues the excess instead of growing the worker channel without limit.
#[test]
fn async_pipeline_cache_bounds_the_in_flight_backlog() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let mut descriptor = RenderPipelineDescriptor {
        label: Some("async-backpressure-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout = core::slice::from_ref(&layout);
    descriptor.vertex.buffers = layout.to_vec();
    let compiler = GateCompiler::new(RenderPipelineId::from_parts(303, 1));
    let mut cache = PipelineCache::with_compiler(compiler.clone());

    let mut keys = Vec::new();
    for bit in 0..5 {
        let variant = MeshPipelineKey {
            execution_family: ExecutionFamily::FusedBuiltin,
            response_module_id: ModuleId(1),
            permutation_index: dense(u64::from(bit as u32) + 1),
            fallback_permutation: Some(dense(63)),
            color_format: Some(TextureFormat::Rgba8Unorm),
            depth_format: None,
            sample_count: 1,
            topology: PrimitiveTopology::TriangleList,
        };
        let fallback = full_lobe_fallback(variant).expect("fallback variant");
        let key = PipelineKey::from_descriptor(
            variant.execution_family,
            variant.response_module_id,
            variant.permutation_index,
            &descriptor,
        );
        let fallback_key = PipelineKey::from_descriptor(
            fallback.execution_family,
            fallback.response_module_id,
            fallback.permutation_index,
            &descriptor,
        );
        assert!(matches!(
            cache.resolve_or_request(
                &device,
                key.clone(),
                descriptor.clone(),
                fallback_key,
                descriptor.clone(),
            ),
            PipelineResolution::Fallback(_)
        ));
        keys.push(key);
    }
    assert_eq!(cache.pending_len(), 5);
    assert_eq!(
        cache.waiting_len(),
        1,
        "five cold jobs with a four-job in-flight bound leave one queued"
    );

    compiler.release();
    for _ in 0..20_000 {
        cache.pump(&device);
        if cache.pending_len() == 0 {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(cache.waiting_len(), 0);
    assert_eq!(compiler.calls(), 5);
}

/// Archetype/CI warmup queues hot keys through the same worker path and leaves
/// them ready for the first real lookup.
#[test]
fn pipeline_prewarm_queues_hot_variants() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let mut descriptor = RenderPipelineDescriptor {
        label: Some("prewarm-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout = core::slice::from_ref(&layout);
    descriptor.vertex.buffers = layout.to_vec();
    let compiler = GateCompiler::new(RenderPipelineId::from_parts(404, 1));
    let mut cache = PipelineCache::with_compiler(compiler.clone());

    let mut requests = Vec::new();
    let mut keys = Vec::new();
    for bit in 0..3 {
        let variant = MeshPipelineKey {
            execution_family: ExecutionFamily::FusedBuiltin,
            response_module_id: ModuleId(1),
            permutation_index: dense(u64::from(bit as u32) + 1),
            fallback_permutation: Some(dense(63)),
            color_format: Some(TextureFormat::Rgba8Unorm),
            depth_format: None,
            sample_count: 1,
            topology: PrimitiveTopology::TriangleList,
        };
        let fallback = full_lobe_fallback(variant).expect("fallback variant");
        let key = PipelineKey::from_descriptor(
            variant.execution_family,
            variant.response_module_id,
            variant.permutation_index,
            &descriptor,
        );
        keys.push(key.clone());
        requests.push((
            key,
            descriptor.clone(),
            PipelineKey::from_descriptor(
                fallback.execution_family,
                fallback.response_module_id,
                fallback.permutation_index,
                &descriptor,
            ),
            descriptor.clone(),
        ));
    }
    cache.prewarm(&device, requests);
    assert_eq!(cache.pending_len(), 3);
    assert_eq!(cache.waiting_len(), 0);

    compiler.release();
    for _ in 0..20_000 {
        cache.pump(&device);
        if cache.pending_len() == 0 {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(cache.pending_len(), 0);
    assert_eq!(compiler.calls(), 3);
    for key in keys {
        assert_eq!(
            cache.resolve_or_request(
                &device,
                key.clone(),
                descriptor.clone(),
                key,
                descriptor.clone(),
            ),
            PipelineResolution::Ready(compiler.result)
        );
    }
}

/// The mesh specializer wires the same fallback/switch behavior around the
/// provider's descriptors.
#[test]
fn mesh_specialization_uses_the_full_lobe_fallback_while_compiling() {
    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let descriptor = RenderPipelineDescriptor {
        label: Some("mesh-async-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    };
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout = core::slice::from_ref(&layout);

    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId(1),
        permutation_index: dense(1),
        fallback_permutation: Some(dense(63)),
        color_format: Some(TextureFormat::Rgba8Unorm),
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let compiler = GateCompiler::new(RenderPipelineId::from_parts(202, 1));
    let mut specializer = MeshPipelineSpecializer::with_compiler(compiler.clone());

    let first = specializer.specialize_with(&device, variant, layout, |_| descriptor.clone());
    assert!(matches!(first, PipelineResolution::Fallback(_)));
    assert_eq!(specializer.pending_pipeline_count(), 1);
    compiler.release();
    for _ in 0..10_000 {
        specializer.pump(&device);
        if specializer.pending_pipeline_count() == 0 {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(specializer.pending_pipeline_count(), 0);
    let second = specializer.specialize_with(&device, variant, layout, |_| descriptor.clone());
    assert_eq!(second, PipelineResolution::Ready(compiler.result));
}

/// The real backend proof for P1-d: a cold specialization draws with the
/// full-lobe fallback while the worker compiles the exact PSO on a live device.
#[test]
fn wgpu_pipeline_worker_compiles_a_cold_specialization_in_the_background() {
    let extent = Extent3d::new_2d(4, 4);
    if RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }
    let runtime = RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent)
        .expect("the probe above succeeded");
    let device = runtime.device();
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n\
         @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
    ));
    let descriptor = RenderPipelineDescriptor {
        label: Some("wgpu-async-pipeline-test".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module,
            entry_point: "fs".into(),
            targets: vec![Some(ColorTargetState::opaque(TextureFormat::Rgba8Unorm))],
        }),
    };
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );
    let layout = core::slice::from_ref(&layout);

    let variant = MeshPipelineKey {
        execution_family: ExecutionFamily::FusedBuiltin,
        response_module_id: ModuleId(1),
        permutation_index: dense(1),
        fallback_permutation: Some(dense(63)),
        color_format: Some(TextureFormat::Rgba8Unorm),
        depth_format: None,
        sample_count: 1,
        topology: PrimitiveTopology::TriangleList,
    };
    let mut specializer = MeshPipelineSpecializer::with_worker(runtime.device_handle());
    let first = specializer.specialize_with(device, variant, layout, |_| descriptor.clone());
    assert!(
        matches!(first, PipelineResolution::Fallback(_)),
        "the first cold request must bind the fallback"
    );
    for _ in 0..100_000 {
        specializer.pump(device);
        if specializer.pending_pipeline_count() == 0 {
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(
        specializer.pending_pipeline_count(),
        0,
        "the background worker must finish the exact PSO"
    );
    let second = specializer.specialize_with(device, variant, layout, |_| descriptor.clone());
    assert!(
        matches!(second, PipelineResolution::Ready(_)),
        "the exact PSO replaces the fallback once compiled"
    );
    specializer.clear(device);
}

/// The render world materializes the frame's view family from the extracted
/// viewport, and a minimized frame disables (rather than removes) the view.
#[test]
fn render_view_family_tracks_the_frame() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.update();

    let render = app
        .get_sub_app(RenderApp)
        .expect("the plugin registers the render sub-app");
    let views = render
        .world
        .get_resource::<RenderViews>()
        .expect("the plugin installs the view family");
    assert_eq!(views.registry().len(), 1, "one primary view");
    let handle = views.primary_view().expect("the primary view was built");
    let entry = views
        .registry()
        .get(handle)
        .expect("the view is registered");
    assert_eq!(
        entry.kind,
        ViewKind::Main,
        "the primary view is the Main kind"
    );
    assert!(entry.enabled, "a non-empty frame enables the view");

    // A zero-sized frame disables the view but keeps its handle.
    app.world_mut().resource_mut::<RenderIntent>().viewport = RenderViewport::new(0, 0);
    app.update();

    let views = app
        .get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .get_resource::<RenderViews>()
        .expect("the view family");
    assert_eq!(views.registry().len(), 1, "the view is kept, not removed");
    let entry = views
        .registry()
        .get(views.primary_view().expect("the handle survives"))
        .expect("the view is still registered");
    assert!(!entry.enabled, "a minimized frame disables the view");
}

/// Records the order render systems ran in, for the set-ordering test.
#[derive(Resource, Default)]
struct OrderLog(Vec<&'static str>);

fn mark_prepare(mut log: ResMut<OrderLog>) {
    log.0.push("prepare");
}

fn mark_queue(mut log: ResMut<OrderLog>) {
    log.0.push("queue");
}

fn mark_opaque(mut log: ResMut<OrderLog>) {
    log.0.push("opaque");
}

fn mark_queue_meshes(mut log: ResMut<OrderLog>) {
    log.0.push("queue-meshes");
}

fn mark_prepare_bind_groups(mut log: ResMut<OrderLog>) {
    log.0.push("prepare-bind-groups");
}

/// The render stages and phases order systems whether or not the registering
/// plugin knows about the others: queueing precedes GPU-resource preparation
/// (the renderer's real order — preparation walks the queued order), mesh
/// queueing nests inside queueing, and the `Opaque` phase records after both.
#[test]
fn render_sets_order_stages_and_phases() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    {
        let render = app
            .sub_app_mut(RenderApp)
            .expect("the plugin registers the render sub-app");
        render.world.insert_resource(OrderLog::default());
        let schedule = render
            .world
            .resource_mut::<Schedules>()
            .get_mut(Render)
            .expect("the plugin registers the Render schedule");
        // Registered out of order on purpose: the sets must impose the order.
        schedule.add_systems(mark_queue.in_set(RenderSystems::Queue));
        schedule.add_systems(mark_queue_meshes.in_set(RenderSystems::QueueMeshes));
        schedule.add_systems(mark_opaque.in_set(RenderPhase::Opaque));
        schedule.add_systems(mark_prepare.in_set(RenderSystems::Prepare));
        schedule.add_systems(mark_prepare_bind_groups.in_set(RenderSystems::PrepareBindGroups));
    }

    app.update();

    let log = app
        .get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .get_resource::<OrderLog>()
        .expect("the order log");
    assert_eq!(
        log.0,
        [
            "queue",
            "queue-meshes",
            "prepare",
            "prepare-bind-groups",
            "opaque"
        ],
        "queueing precedes preparation, mesh queueing nests inside queueing, \
         bind groups nest inside preparation, and the Opaque phase records last"
    );
}

/// The frame count the headless tests drive.
const FRAMES: u64 = 5;

fn mark_graph_begin(mut log: ResMut<OrderLog>) {
    log.0.push("graph-begin");
}

fn mark_graph_render(mut log: ResMut<OrderLog>) {
    log.0.push("graph-render");
}

fn mark_graph_submit(mut log: ResMut<OrderLog>) {
    log.0.push("graph-submit");
}

fn mark_graph_finish(mut log: ResMut<OrderLog>) {
    log.0.push("graph-finish");
}

/// The render graph's own sets order node systems: the graph crate carries the
/// policy as data (it cannot name `prism_ecs`'s `SystemSet`), and the renderer
/// makes it schedulable — so a node registers `in_set(RenderGraphSet(..))` and
/// gets the order without wiring edges by hand.
#[test]
fn render_graph_sets_order_node_systems() {
    use crate::sets::{configure_render_graph_sets, RenderGraphSet};
    use prism_ecs::schedule::IntoSystemConfigs;

    let mut world = prism_ecs::world::World::new();
    world.insert_resource(OrderLog::default());
    let mut schedule = prism_ecs::schedule::Schedule::new();
    configure_render_graph_sets(&mut schedule);
    // Registered in reverse, so only the set policy can produce the order.
    schedule.add_systems(mark_graph_finish.in_set(RenderGraphSet(
        prism_render_graph::RenderGraphSystems::Finish,
    )));
    schedule.add_systems(mark_graph_submit.in_set(RenderGraphSet(
        prism_render_graph::RenderGraphSystems::Submit,
    )));
    schedule.add_systems(mark_graph_render.in_set(RenderGraphSet(
        prism_render_graph::RenderGraphSystems::Render,
    )));
    schedule.add_systems(mark_graph_begin.in_set(RenderGraphSet(
        prism_render_graph::RenderGraphSystems::Begin,
    )));

    schedule.run(&mut world);

    let log = world.resource::<OrderLog>();
    assert_eq!(
        log.0,
        [
            "graph-begin",
            "graph-render",
            "graph-submit",
            "graph-finish"
        ],
        "the graph's begin → render → submit → finish order is imposed by the sets"
    );
}

/// The handles of the views a per-view system saw, in the order it saw them.
#[derive(Default, Resource)]
struct ViewLog(Vec<prism_render_architecture::view_family::ViewHandle>);

/// A render system in the ported style: it reads the view it is recording for
/// through the view query instead of looking the view up itself.
fn record_view(mut log: ResMut<ViewLog>, view: Option<crate::ViewQuery<&crate::RenderView>>) {
    let Some(view) = view else {
        return;
    };
    log.0.push(view.into_inner().handle);
}

/// Each live view is backed by one render entity, and the entity outlives a
/// frame that merely stops rendering the view.
#[test]
fn the_view_family_materializes_a_render_entity_per_view() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let primary = render
        .world
        .resource::<RenderViews>()
        .primary_view()
        .expect("the frame built a primary view");
    let entity = render
        .world
        .resource::<RenderViews>()
        .entity(primary)
        .expect("the primary view has a render entity");
    let view = render
        .world
        .resource::<RenderViews>()
        .entities()
        .find(|(candidate, _)| *candidate == entity)
        .map(|(_, view)| view)
        .expect("the entity is in the family");
    assert_eq!(view.handle, primary);
    assert_eq!(view.kind, ViewKind::Main);
    assert!(view.enabled, "a non-empty frame enables the view");

    // A zero-sized frame disables the view but keeps its entity.
    app.world_mut().resource_mut::<RenderIntent>().viewport = RenderViewport::new(0, 0);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let views = render.world.resource::<RenderViews>();
    assert_eq!(
        views.entity(primary),
        Some(entity),
        "the entity survives a skipped frame"
    );
    assert!(
        !views
            .entities()
            .find(|(candidate, _)| *candidate == entity)
            .expect("the entity is still in the family")
            .1
            .enabled,
        "the view's entity records that it is not rendering this frame"
    );
}

/// Per-view work runs once per view with that view as the current one: a system
/// taking the view query sees its own view, and no view is left current after the
/// walk (a later system must not read a stale one).
#[test]
fn per_view_work_sees_its_own_view_and_clears_it_afterwards() {
    use crate::view_driver::for_each_view;
    use crate::view_query::CurrentView;
    use prism_render_architecture::view_family::ViewKind;

    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    {
        // A second view of another kind, on top of the primary one.
        let render = app
            .sub_app_mut(RenderApp)
            .expect("the plugin registers the render sub-app");
        render
            .world
            .resource_mut::<RenderViews>()
            .registry_mut()
            .register(ViewKind::Shadow);
    }
    app.update();

    let world = &mut app
        .sub_app_mut(RenderApp)
        .expect("the render sub-app")
        .world;
    world.insert_resource(ViewLog::default());
    let mut schedule = prism_ecs::schedule::Schedule::new();
    schedule.add_systems(record_view);

    let seen = std::cell::Cell::new(0_usize);
    for_each_view(world, |world, _entity, _view| {
        schedule.run(world);
        seen.set(seen.get() + 1);
    });

    assert_eq!(seen.get(), 2, "the walk visits every materialized view");
    let log = world.resource::<ViewLog>();
    assert_eq!(log.0.len(), 2, "the system ran once per view");
    log.0.iter().for_each(|handle| {
        assert!(
            world.resource::<RenderViews>().registry().contains(*handle),
            "each recorded handle is a live view"
        );
    });
    assert_ne!(log.0[0], log.0[1], "the two views are distinct");
    assert!(
        world.get_resource::<CurrentView>().is_none(),
        "no view is left current after the walk"
    );
}

/// A small, non-square frame so a swapped axis cannot pass by accident.
const EXTENT: Extent3d = Extent3d::new_2d(64, 48);

/// An app with the plugin built on the headless null backend.
fn app_on_null_backend(config: RenderAppConfig) -> App {
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(NullInstance::new(), config));
    app
}

/// Publishes the canonical execution table used by the fallback material.
///
/// The frame executor admits a lighting composite only when both halves of
/// the material ABI have been completion-published. These plugin tests do not
/// author a material, but they still exercise the production composite graph,
/// so install the real empty canonical table before the first render frame.
fn install_lighting_test_material_tables(app: &mut App) {
    let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
    render
        .world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .install_execution_tables(&MaterialExecutionTables::new())
        .expect("the fallback material accepts the canonical execution table");
}

/// Rebinds the authoritative main-world scene fixture to one builtin response
/// before extraction. The render-world SceneRegistry, material ABI and builtin
/// execution binding must be produced by the production reconcile stage.
fn install_native_builtin_scene_material(app: &mut App, program_kind: BuiltinProgram) {
    let handle = GenerationalHandle::new(2, 1);
    let mut record = fallback_material_record(handle, 2);
    record.response_plan = ShadingPlan::single_builtin(program_kind);
    record.surface.base_color = [1.0; 4];

    app.world_mut()
        .resource_mut::<crate::visibility::PrismRenderScene>()
        .insert_material(record.clone());
}

/// Publishes `count` canonical material rows and returns their row indices.
///
/// The composite maps each lighting surface to one material row and rejects a
/// frame whose mapping names the same row twice
/// (`LightingUploadError::DuplicateSurfaceMaterialMapping`), so a fixture with
/// several GI surfaces must publish a row per surface. Handles are allocated
/// from the canonical registry, which makes the handle index the ABI row index.
fn install_native_builtin_scene_materials(
    app: &mut App,
    program_kind: BuiltinProgram,
    count: usize,
) -> Vec<u32> {
    let handles = {
        let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
        let mut materials = render.world.resource_mut::<RenderMaterials>();
        let registry = materials.registry_mut();
        (0..count)
            .map(|_| {
                registry
                    .allocate()
                    .expect("the canonical material registry allocates a row")
            })
            .collect::<Vec<_>>()
    };
    let tables = MaterialExecutionTables::builtin();
    let scene = app
        .world_mut()
        .resource_mut::<crate::visibility::PrismRenderScene>();
    for handle in &handles {
        let mut record = fallback_material_record(*handle, 2);
        record.response_plan = ShadingPlan::single_builtin(program_kind);
        record.surface.base_color = [1.0; 4];
        scene
            .publish_material_bundle(record, DynamicChannels::NONE, tables.clone())
            .expect("the builtin material bundle publishes");
    }
    handles.iter().map(|handle| handle.index).collect()
}

/// Run extraction/reconcile once and wait for any queued publication before the
/// frame assertions below. The builtin table is installed by the production
/// plugin; this helper does not write render-world state directly.
pub(crate) fn warm_native_execution_tables(app: &mut App) {
    app.update();
    let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
    assert!(
        render
            .world
            .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>()
            .runtime()
            .wait_idle(),
        "native execution-table upload completes"
    );
    render.world.insert_resource(RenderFrameStats::default());
}

#[test]
fn lighting_extraction_does_not_create_a_missing_canonical_scene() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    assert!(
        app.world_mut()
            .get_resource::<crate::LightingLightScene>()
            .is_none(),
        "the application must explicitly publish the canonical light scene"
    );

    app.update();

    assert!(
        app.world_mut()
            .get_resource::<crate::LightingLightScene>()
            .is_none(),
        "lighting extraction must not install an implicit authority"
    );
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.stats.lights, 0);
    assert!(extracted.directionals.is_empty());
    assert!(extracted.punctuals.is_empty());
    assert!(extracted.areas.is_empty());
    assert_eq!(extracted.light_scene_identity, 0);
    assert_eq!(extracted.light_scene_sequence, 0);
    assert_eq!(extracted.light_scene_epoch, 0);
    assert_eq!(extracted.light_scene_error, None);
}

/// Whether a missing adapter must fail a GPU-gated test instead of skipping it.
pub(crate) fn require_gpu() -> bool {
    std::env::var_os("PRISM_REQUIRE_GPU").is_some()
}

/// Uploads one covered material sample to the real frame target's GBuffer.
/// Albedo is quantized through the target's sRGB8 format, and the returned
/// surface carries the decoded value used by the per-pixel CPU oracle.
pub(super) fn write_lighting_test_gbuffer_pixel(
    queue: &impl RenderQueue,
    target: &RenderTarget,
    x: u32,
    y: u32,
    mut surface: LightingSurfaceInput,
    surface_id: u32,
) -> LightingSurfaceInput {
    fn encode_srgb8(linear: f32) -> u8 {
        let linear = linear.clamp(0.0, 1.0);
        let encoded = if linear <= 0.003_130_8 {
            linear * 12.92
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (encoded * 255.0).round() as u8
    }

    fn decode_srgb8(encoded: u8) -> f32 {
        let encoded = f32::from(encoded) / 255.0;
        if encoded <= 0.040_45 {
            encoded / 12.92
        } else {
            ((encoded + 0.055) / 1.055).powf(2.4)
        }
    }

    fn exact_axis_half(value: f32) -> u16 {
        if value == 0.0 {
            0x0000
        } else if value == 1.0 {
            0x3c00
        } else if value == -1.0 {
            0xbc00
        } else {
            panic!("GBuffer fixture normal must use exact axis values, got {value}");
        }
    }

    let mut upload = |texture, bytes: &[u8]| {
        queue.write_texture(
            TextureWrite {
                texture,
                mip_level: 0,
                origin: [x, y, 0],
                size: Extent3d::new_2d(1, 1),
            },
            bytes,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(bytes.len() as u32),
                rows_per_image: Some(1),
            },
        );
    };

    for (texture, value) in [
        (target.position_x_texture(), surface.position[0]),
        (target.position_y_texture(), surface.position[1]),
        (target.position_z_texture(), surface.position[2]),
    ] {
        upload(texture, &value.to_le_bytes());
    }
    let normal = [
        exact_axis_half(surface.normal[0]),
        exact_axis_half(surface.normal[1]),
        exact_axis_half(surface.normal[2]),
        0x3c00,
    ];
    let normal_bytes = normal
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    upload(target.normal_texture(), &normal_bytes);

    let encoded_albedo = surface.albedo.map(encode_srgb8);
    let mut albedo_bytes = encoded_albedo.to_vec();
    albedo_bytes.push(255);
    upload(target.albedo_texture(), &albedo_bytes);
    surface.albedo = encoded_albedo.map(decode_srgb8);
    upload(target.surface_id_texture(), &surface_id.to_le_bytes());
    // Composite validates the complete SurfaceData attachment before it
    // shades a covered pixel.  A fixture that only writes position/normal/
    // albedo/id therefore looks like an uncovered sample and silently
    // produces transparent black.  Keep the canonical UV/tangent/footprint
    // values simple while still satisfying the production contract.
    let surface_data = [0x0000_u16, 0x0000, 0x0000, 0x3c00]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    upload(target.surface_data_texture(), &surface_data);

    // Keep the sampled-material planes populated like the neutral material
    // producer. C is Rgba8Unorm, so its alpha also proves that the plane was
    // written rather than merely being a zero-initialized attachment.
    let half_rgba = |values: [f32; 4]| {
        values
            .into_iter()
            .flat_map(|value| {
                prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(value)
                    .to_le_bytes()
            })
            .collect::<Vec<_>>()
    };
    upload(
        target.surface_material_a_texture(),
        &half_rgba([0.0, 0.0, 0.0, 0.0]),
    );
    upload(
        target.surface_material_b_texture(),
        &half_rgba([0.3, 1.0, 0.0, 0.0]),
    );

    let length = surface
        .normal
        .iter()
        .map(|component| component * component)
        .sum::<f32>()
        .sqrt();
    let normal = if length > 1.0e-12 {
        surface.normal.map(|component| component / length)
    } else {
        [0.0, 1.0, 0.0]
    };
    let l1 = (normal[0].abs() + normal[1].abs() + normal[2].abs()).max(1.0e-8);
    let mut oct = [normal[0] / l1, normal[1] / l1];
    if normal[2] < 0.0 {
        oct = [
            (1.0 - oct[1].abs()) * if oct[0] >= 0.0 { 1.0 } else { -1.0 },
            (1.0 - oct[0].abs()) * if oct[1] >= 0.0 { 1.0 } else { -1.0 },
        ];
    }
    // The material-C plane packs (coat oct x, coat oct y, coat roughness, flags).
    // The composite rejects a sample whose flag word carries bits outside the
    // declared mask, and then requires SURFACE_VALID | TEXTURE_CONTRACT_VALID |
    // UV_GRADIENTS_VALID, so a fixture that leaves the flag byte at its clear
    // value looks like an uncovered sample and silently produces transparent
    // black.
    const COMPOSITE_MATERIAL_C_FLAG_SURFACE_VALID: u32 = 1;
    const COMPOSITE_MATERIAL_C_FLAG_TEXTURE_CONTRACT_VALID: u32 = 2;
    const COMPOSITE_MATERIAL_C_FLAG_UV_GRADIENTS_VALID: u32 = 16;
    let material_c_flags = COMPOSITE_MATERIAL_C_FLAG_SURFACE_VALID
        | COMPOSITE_MATERIAL_C_FLAG_TEXTURE_CONTRACT_VALID
        | COMPOSITE_MATERIAL_C_FLAG_UV_GRADIENTS_VALID;
    let coat_roughness_byte = (0.5_f32 * 255.0).round() as u32;
    let sampled_material_c = (u32::from(((oct[0] * 0.5 + 0.5) * 255.0).round() as u8)
        | (u32::from(((oct[1] * 0.5 + 0.5) * 255.0).round() as u8) << 8)
        | (coat_roughness_byte << 16)
        | (material_c_flags << 24))
        .to_le_bytes();
    upload(target.surface_material_c_texture(), &sampled_material_c);
    surface
}

/// Executes the production composite pipeline against one target's actual
/// GBuffer bindings, without invoking the frame graph's GBuffer clear first.
pub(super) fn dispatch_lighting_test_composite<I>(
    lighting: &LightingGpuState<I>,
    plan: &LightingPlan,
    target: &RenderTarget,
    runtime: &RenderRuntime<I>,
) where
    I: prism_render_driver::Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: prism_render_driver::FrameSync,
{
    run_lighting_test_composite(lighting, plan, target, runtime);
}

fn run_lighting_test_composite<I>(
    lighting: &LightingGpuState<I>,
    plan: &LightingPlan,
    target: &RenderTarget,
    runtime: &RenderRuntime<I>,
) where
    I: prism_render_driver::Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: prism_render_driver::FrameSync,
{
    use prism_render_driver::{BufferUsages, CommandEncoder, ComputeCommand};

    // Production composite bind-group layout includes canonical material
    // snapshots even when this focused test only exercises direct/GI math.
    // Build and retain real snapshots for the entire submission instead of
    // dispatching an incomplete test-only pipeline binding set.
    let mut registry = lighting_builtin_material_registry(BuiltinProgram::Lit);
    let device = runtime.device_handle();
    let mut material_buffers =
        MaterialParameterBuffers::new_owned(device.clone(), 2, 1, 1, BufferUsages::NONE);
    let dirty = registry.take_dirty();
    material_buffers.sync_registry(runtime.device(), runtime.queue(), &registry, dirty);
    let mut execution_buffers = crate::material::NativeExecutionTableBuffers::new();
    execution_buffers
        .sync_registry(device, runtime.queue(), &registry)
        .expect("canonical execution-table upload is available");
    assert!(runtime.wait_idle(), "material snapshots publish on GPU");
    let material_snapshot = material_buffers
        .snapshot()
        .expect("material allocation snapshot");
    let execution_snapshot = execution_buffers.snapshot().expect("execution snapshot");
    let material_bindings = crate::lighting_gpu::LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: material_snapshot.execution_table_version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    lighting.set_composite_material_resources(Some(test_composite_material_resources(
        runtime,
        &material_snapshot,
        &execution_snapshot,
    )));
    let pass = lighting
        .target_pass(plan, target, runtime, [0.0; 3], material_bindings, None)
        .expect("prepared lighting plan binds to the real GBuffer target and material tables");
    let target_bind_group = pass
        .composite_target_bind_group
        .expect("target-aware lighting pass owns its GBuffer bindings");
    let extent = target.viewport().extent();
    // The composite consumes the post-raster material identity tuple, not the
    // raw surface-id texel alone.  Reconstruct it after the fixture writes its
    // GBuffer sample, exactly as the production frame graph does between raster
    // and composite, and submit it as its own pass so an observer can read the
    // tuple before the composite zeroes the slot it rejects.
    let mut identity_encoder = CommandEncoder::new();
    identity_encoder.push_compute_pass(
        Some("prism-test-lighting-identity".into()),
        vec![
            ComputeCommand::SetPipeline(pass.surface_identity_pipeline),
            ComputeCommand::SetBindGroup {
                index: 0,
                bind_group: pass
                    .surface_identity_bind_group
                    .expect("target-aware lighting pass owns identity bindings"),
                dynamic_offsets: Vec::new(),
            },
            ComputeCommand::Dispatch {
                x: extent
                    .width
                    .div_ceil(crate::lighting_gpu::COMPOSITE_WORKGROUP_X),
                y: extent
                    .height
                    .div_ceil(crate::lighting_gpu::COMPOSITE_WORKGROUP_Y),
                z: 1,
            },
        ],
    );
    runtime.queue().submit(&[identity_encoder.finish()]);
    assert!(
        runtime.wait_idle(),
        "the test identity pass completes on the GPU"
    );
    let mut encoder = CommandEncoder::new();
    encoder.push_compute_pass(
        Some("prism-test-lighting-composite".into()),
        vec![
            ComputeCommand::SetPipeline(pass.composite_pipeline),
            ComputeCommand::SetBindGroup {
                index: 0,
                bind_group: pass.composite_bind_group,
                dynamic_offsets: Vec::new(),
            },
            ComputeCommand::SetBindGroup {
                index: 1,
                bind_group: target_bind_group,
                dynamic_offsets: Vec::new(),
            },
            ComputeCommand::SetBindGroup {
                index: crate::lighting_gpu::LightingGpuPass::composite_material_group(),
                bind_group: pass
                    .composite_material_bind_group
                    .expect("composite requires canonical material bindings"),
                dynamic_offsets: Vec::new(),
            },
            // Group 3 is part of the production composite layout, so a pass
            // that omits it fails validation before it can dispatch. The
            // shadowless fixture binds the resident 1x1 fallback visibility.
            ComputeCommand::SetBindGroup {
                index: crate::lighting_gpu::LightingGpuPass::composite_shadow_group(),
                bind_group: pass.composite_shadow_bind_group,
                dynamic_offsets: Vec::new(),
            },
            ComputeCommand::Dispatch {
                x: extent
                    .width
                    .div_ceil(crate::lighting_gpu::COMPOSITE_WORKGROUP_X),
                y: extent
                    .height
                    .div_ceil(crate::lighting_gpu::COMPOSITE_WORKGROUP_Y),
                z: 1,
            },
        ],
    );
    // Bind groups refer to external canonical buffers, so keep their owners
    // alive through queue completion just as the host graph does.
    runtime.queue().submit(&[encoder.finish()]);
    assert!(
        runtime.wait_idle(),
        "lighting composite completes on the GPU"
    );
    drop((
        material_snapshot,
        execution_snapshot,
        material_buffers,
        execution_buffers,
        registry,
    ));
}

fn test_composite_material_resources<I>(
    runtime: &RenderRuntime<I>,
    material: &crate::material::MaterialBufferSnapshot,
    execution: &crate::material::NativeExecutionTableSnapshot,
) -> crate::lighting_gpu::LightingCompositeMaterialResourceIds
where
    I: prism_render_driver::Instance + 'static,
    I::Device: Send + Sync + 'static,
{
    let device = runtime.device();
    let vt_page_table = device.create_buffer(&prism_render_driver::BufferDescriptor::new(
        16,
        prism_render_driver::BufferUsages::STORAGE,
    ));
    let vt_config = device.create_buffer(&prism_render_driver::BufferDescriptor::new(
        32,
        prism_render_driver::BufferUsages::STORAGE | prism_render_driver::BufferUsages::UNIFORM,
    ));
    let atlas = device.create_texture(&prism_render_driver::TextureDescriptor {
        label: Some("test-composite-vt-atlas".into()),
        size: prism_render_driver::Extent3d::new_2d(1, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: prism_render_driver::TextureDimension::D2,
        format: prism_render_driver::TextureFormat::Rgba8Unorm,
        usage: prism_render_driver::TextureUsages::TEXTURE_BINDING,
    });
    let atlas_view = device.create_texture_view(
        atlas,
        &prism_render_driver::TextureViewDescriptor {
            dimension: prism_render_driver::TextureViewDimension::D2Array,
            ..Default::default()
        },
    );
    let sampler = device.create_sampler(&prism_render_driver::SamplerDescriptor::default());
    crate::lighting_gpu::LightingCompositeMaterialResourceIds {
        headers: material.headers(),
        parameters: material.parameters(),
        execution_plans: execution.plan_buffer(),
        execution_programs: execution.program_buffer(),
        optical_programs: execution.optical_program_buffer(),
        optical_programs_size_bytes: execution.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: execution.optical_node_buffer(),
        optical_nodes_size_bytes: execution.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        texture_rows: material.textures(),
        texture_rows_size_bytes: u64::from(material.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        vt_page_table,
        vt_page_table_size_bytes: 16,
        vt_config,
        vt_config_size_bytes: 32,
        vt_atlas_view: atlas_view,
        vt_sampler: sampler,
        device_generation: runtime.device_generation(),
        publication_generation: 1,
        material_version: material.execution_table_version(),
        execution_version: execution.version(),
        material_epoch: material.material_epoch(),
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    }
}

/// Captures one completion-published canonical material generation for tests
/// that record the production lighting graph directly.
fn lighting_test_material_bindings<I>(
    runtime: &RenderRuntime<I>,
) -> (
    crate::lighting_gpu::LightingCompositeMaterialBuffers,
    crate::material::MaterialBufferSnapshot,
    crate::material::NativeExecutionTableSnapshot,
    crate::lighting_gpu::LightingCompositeMaterialResourceIds,
)
where
    I: prism_render_driver::Instance + 'static,
    I::Device: Send + Sync + 'static,
    I::Queue: prism_render_driver::FrameSync,
{
    let mut registry = lighting_test_material_registry();
    let device = runtime.device_handle();
    let mut material_buffers = MaterialParameterBuffers::new_owned(
        device.clone(),
        2,
        1,
        1,
        prism_render_driver::BufferUsages::NONE,
    );
    let dirty = registry.take_dirty();
    material_buffers.sync_registry(runtime.device(), runtime.queue(), &registry, dirty);
    let mut execution_buffers = crate::material::NativeExecutionTableBuffers::new();
    execution_buffers
        .sync_registry(device, runtime.queue(), &registry)
        .expect("canonical execution-table upload is available");
    assert!(runtime.wait_idle(), "material snapshots publish on GPU");

    let material_snapshot = material_buffers
        .snapshot()
        .expect("material allocation snapshot");
    let execution_snapshot = execution_buffers
        .snapshot()
        .expect("execution-table snapshot");
    let bindings = crate::lighting_gpu::LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: material_snapshot.execution_table_version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    let resources =
        test_composite_material_resources(runtime, &material_snapshot, &execution_snapshot);
    (bindings, material_snapshot, execution_snapshot, resources)
}

/// The render schedule runs every frame, the extract feeds it, and the runtime
/// submits one frame per `App::update`.
#[test]
fn render_schedule_runs_each_frame_and_submits_a_frame() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));

    for _ in 0..FRAMES {
        app.update();
    }

    let render = app
        .get_sub_app(RenderApp)
        .expect("the plugin registers the render sub-app");
    let stats = render
        .world
        .get_resource::<RenderFrameStats>()
        .expect("the plugin installs the stats resource");
    assert_eq!(
        stats.frames_submitted, FRAMES,
        "one frame is submitted per App::update"
    );
    assert_eq!(stats.frames_failed, 0, "no frame failed to record");
    assert_eq!(
        stats.frames_skipped, 0,
        "every frame had a non-empty viewport"
    );
    // Derive the per-frame count from the receipt instead of pinning a
    // literal: an empty frame declares its scene clears (`scene_passes`, which
    // already accounts for the geometry/material GBuffer split and the missing
    // lighting pass), no trace or lighting dispatches, and the display
    // transform. All `FRAMES` updates are identical empty frames.
    let stages = stats
        .execution_trace
        .graph
        .expect("each submitted frame publishes its graph receipt");
    let per_frame = u64::from(
        stages.scene_passes + stages.trace_dispatches + stages.lighting_dispatches + 1,
    );
    assert_eq!(
        stats.passes_declared,
        u64::from(FRAMES) * per_frame,
        "each update declares the same clear plus display-transform passes"
    );
    assert_eq!(stats.last_viewport, RenderViewport::from_extent(EXTENT));

    let record = *render
        .world
        .get_resource::<RenderRecord>()
        .expect("the plugin installs the render record");
    assert_eq!(
        record.frame_index, FRAMES,
        "the extract ran once per frame and advanced the record"
    );
    assert_eq!(record.viewport, RenderViewport::from_extent(EXTENT));
    let plan = render
        .world
        .get_resource::<LightingPlanState>()
        .expect("the render world owns the unified lighting plan");
    assert_eq!(plan.compile_count, FRAMES);
    assert_eq!(stats.lighting_plan_compiles, FRAMES);
    assert_eq!(
        stats.lighting_recipes_selected,
        plan.plan.recipes.len() as u64
    );
    assert_eq!(
        stats.lighting_recipes_rejected,
        plan.plan.rejected.len() as u64
    );
}

#[test]
fn lighting_plan_uses_host_caps_scene_stats_and_budget() {
    let config = RenderAppConfig::new(EXTENT)
        .with_lighting_scene_stats(SceneStats {
            lights: 256,
            punctual_max: 8,
            npr_materials: 3,
            proxy_page_ratio: 0.5,
            triangle_density: 4.0,
        })
        .with_lighting_budget(FrameResourceBudget {
            gpu_ms: 0.5,
            bandwidth: 8 * 1024 * 1024,
            resident_bytes: 16 * 1024 * 1024,
            io_ops: 16,
            shading_rate_budget: 0.5,
        })
        .with_lighting_caps(PlanCaps {
            ray_tracing: false,
            virtual_shadow: false,
            offline: false,
            deterministic_npr: false,
            prefiltered_environment: false,
        })
        .with_lighting_tier(Tier::Preview);
    let mut app = app_on_null_backend(config);
    app.update();
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let state = render
        .world
        .get_resource::<LightingPlanState>()
        .expect("lighting plan state");
    assert_eq!(state.scene_stats.lights, 256);
    assert_eq!(state.plan.tier, Tier::Preview);
    assert!(state
        .plan
        .rejected
        .iter()
        .any(|rejection| matches!(rejection, Rejection::Budget(_))));
    assert!(state
        .plan
        .rejected
        .iter()
        .any(|rejection| matches!(rejection, Rejection::Unsupported(_))));
    assert!(state
        .plan
        .rejected
        .iter()
        .any(|rejection| matches!(rejection, Rejection::Unavailable(_))));
    assert!(state.plan.explain().contains("tier=Preview"));
}

fn lighting_candidate_test_capabilities() -> prism_render_driver::DeviceCapabilities {
    prism_render_driver::DeviceCapabilities {
        backend: prism_render_driver::Backend::Noop,
        features: prism_render_driver::Features::from_bits_truncate(0),
        limits: prism_render_driver::Limits::baseline(),
    }
}

fn lighting_candidate_test_trace_scene(surface_count: usize) -> crate::LightingTraceSceneInput {
    use prism_render_architecture::ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };

    let triangle = Triangle::new([-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, -1.0], 73);
    // A GI hit is only shadeable while it carries the complete canonical
    // material snapshot identity: `RayHitAttributeRecord::validate_secondary`
    // rejects a geometry-only `RayHitIdentity`, and the packed radiance table
    // must name that exact snapshot per primitive.
    let proof = crate::LightingMaterialProof {
        primitive_id: 73,
        material_handle: GenerationalHandle::new(1, 1),
        material_revision: 0,
        material_epoch: 1,
        execution_binding: [0; 5],
    };
    let identity = RayHitIdentity::new(1, 73, 1).with_material_proof(
        proof.material_handle.index,
        proof.material_revision,
        proof.material_epoch,
        proof.execution_binding,
    );
    let packed_bvh = GpuBvhBuffers::from_bvh(&Bvh::build(&[triangle]))
        .with_hit_attributes(vec![RayHitAttributeRecord::new(
            identity,
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            [[0.0, 0.0, 1.0]; 3],
        )])
        .expect("valid lighting trace hit attributes");
    let mut input = crate::LightingTraceSceneInput::new(
        Arc::new(packed_bvh),
        (0..surface_count).map(|index| index as u64 + 100).collect(),
        LightingReceiverFootprints::Explicit(vec![None; surface_count].into()),
        1,
        0.001,
        10.0,
        Arc::from([crate::LightingTriangleRadiance {
            primitive_id: 73,
            rgb: [4.0, 2.0, 1.0],
        }]),
        1,
    );
    input.material_proofs = Arc::from([proof]);
    input
}

#[test]
fn lighting_candidate_availability_is_missing_without_a_producer() {
    let caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::Missing
    );
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::Missing
    );
}

#[test]
fn lighting_candidate_availability_accepts_host_batches_aligned_with_surfaces() {
    let caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    let candidate = LightingGiCandidateInput {
        target_pdf: 1.0,
        radiance: [1.0; 3],
        ..LightingGiCandidateInput::default()
    };
    // The empty batch is an explicit, valid zero-proposal surface.
    inputs.gi_candidates = vec![vec![candidate], Vec::new()];
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::HostProvided
    );
    inputs.gi_candidates = vec![Vec::new(); inputs.surfaces.len()];
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::HostProvided
    );
}

#[test]
fn lighting_candidate_availability_rejects_misaligned_or_invalid_host_batches() {
    let caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    inputs.gi_candidates = vec![Vec::new()];
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::Rejected(GiCandidateRejection::InvalidInputs)
    );
    inputs.gi_candidates = vec![Vec::new(); inputs.surfaces.len()];
    inputs.gi_candidates[1].push(LightingGiCandidateInput {
        source_pdf: f32::NAN,
        ..LightingGiCandidateInput::default()
    });
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::Rejected(GiCandidateRejection::InvalidInputs)
    );
}

#[test]
fn lighting_candidate_availability_accepts_software_bvh_without_hardware_ray_tracing() {
    let mut caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    inputs.trace_scene = Some(lighting_candidate_test_trace_scene(inputs.surfaces.len()));
    // A valid trace request takes precedence over a valid host producer.
    inputs.gi_candidates = vec![Vec::new(); inputs.surfaces.len()];
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::SoftwareBvhGpu
    );
    caps.features |= prism_render_driver::Features::RAY_TRACING;
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::SoftwareBvhGpu
    );
    inputs.gi_candidates.clear();
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::SoftwareBvhGpu
    );
}

include!("../text/unit/lighting_receiver_candidate.rs");

#[test]
fn lighting_candidate_availability_rejects_invalid_trace_without_host_fallback() {
    let caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    inputs.gi_candidates = vec![Vec::new(); inputs.surfaces.len()];
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::HostProvided
    );

    let valid = lighting_candidate_test_trace_scene(inputs.surfaces.len());
    let mut invalid = Vec::new();
    let mut scene = valid.clone();
    scene.surface_ids.pop();
    invalid.push(("surface ID count", scene));
    let mut scene = valid.clone();
    scene.receiver_footprints = LightingReceiverFootprints::Explicit(Arc::from([None]));
    invalid.push(("explicit receiver footprint count", scene));
    let mut scene = valid.clone();
    scene.surface_ids[1] = scene.surface_ids[0];
    invalid.push(("duplicate surface ID", scene));
    let mut scene = valid.clone();
    scene.rays_per_surface = 0;
    invalid.push(("zero rays", scene));
    let mut scene = valid.clone();
    scene.rays_per_surface = crate::lighting_gpu::GI_CANDIDATES_PER_SURFACE as u32 + 1;
    invalid.push(("ray capacity", scene));
    let mut scene = valid.clone();
    scene.ray_epsilon = f32::NAN;
    invalid.push(("non-finite ray epsilon", scene));
    let mut scene = valid.clone();
    scene.ray_tmax = scene.ray_epsilon;
    invalid.push(("invalid ray interval", scene));
    let mut scene = valid.clone();
    scene.outgoing_radiance = Arc::from([]);
    invalid.push(("radiance count", scene));
    let mut scene = valid.clone();
    scene.outgoing_radiance = Arc::from([crate::LightingTriangleRadiance {
        primitive_id: 74,
        rgb: [1.0; 3],
    }]);
    invalid.push(("radiance primitive ID", scene));
    let mut scene = valid;
    scene.outgoing_radiance = Arc::from([crate::LightingTriangleRadiance {
        primitive_id: 73,
        rgb: [f32::NAN, 1.0, 1.0],
    }]);
    invalid.push(("non-finite radiance", scene));

    for (case, scene) in invalid {
        inputs.trace_scene = Some(scene);
        assert_eq!(
            inputs.candidate_availability(&caps),
            GiCandidateAvailability::Rejected(GiCandidateRejection::InvalidInputs),
            "{case}: a malformed trace request must not fall back to valid host candidates"
        );
    }
}

#[test]
fn lighting_candidate_availability_checks_device_limits_for_host_and_trace() {
    let caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    inputs.gi_candidates = vec![Vec::new(); inputs.surfaces.len()];
    let valid_trace = lighting_candidate_test_trace_scene(inputs.surfaces.len());

    let mut cases = Vec::new();
    let mut limited = caps;
    limited.limits.max_storage_buffer_binding_size = 0;
    cases.push((
        "storage binding",
        limited,
        GiCandidateRejection::DeviceLimits,
    ));
    let mut limited = caps;
    limited.limits.max_uniform_buffer_binding_size = 0;
    cases.push((
        "uniform binding",
        limited,
        GiCandidateRejection::DeviceLimits,
    ));
    let mut limited = caps;
    limited.limits.max_compute_workgroups_per_dimension = 0;
    cases.push((
        "dispatch workgroups",
        limited,
        GiCandidateRejection::DeviceLimits,
    ));
    let mut limited = caps;
    limited.limits.max_compute_invocations_per_workgroup = 63;
    cases.push((
        "workgroup invocations",
        limited,
        GiCandidateRejection::TraceBackendUnavailable,
    ));
    let mut limited = caps;
    limited.limits.max_bind_groups = 0;
    cases.push((
        "bind groups",
        limited,
        GiCandidateRejection::TraceBackendUnavailable,
    ));
    let mut limited = caps;
    limited.limits.max_bindings_per_bind_group = 6;
    cases.push((
        "bindings per group",
        limited,
        GiCandidateRejection::TraceBackendUnavailable,
    ));

    for trace_enabled in [false, true] {
        inputs.trace_scene = trace_enabled.then(|| valid_trace.clone());
        assert_eq!(
            inputs.candidate_availability(&caps),
            if trace_enabled {
                GiCandidateAvailability::SoftwareBvhGpu
            } else {
                GiCandidateAvailability::HostProvided
            }
        );
        for (case, limited, reason) in &cases {
            assert_eq!(
                inputs.candidate_availability(limited),
                GiCandidateAvailability::Rejected(*reason),
                "{case}, trace_enabled={trace_enabled}"
            );
        }
    }
}

#[test]
fn lighting_candidate_availability_checks_trace_workgroups_and_radiance_storage() {
    let mut caps = lighting_candidate_test_capabilities();
    let mut inputs = ExtractedLightingInputs::default();
    inputs.surfaces = vec![LightingSurfaceInput::default(); 2];
    inputs.gi_candidates = vec![Vec::new(); inputs.surfaces.len()];
    caps.limits.max_compute_workgroups_per_dimension = 1;
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::HostProvided
    );
    let mut trace = lighting_candidate_test_trace_scene(inputs.surfaces.len());
    trace.rays_per_surface = crate::lighting_gpu::GI_CANDIDATES_PER_SURFACE as u32;
    inputs.trace_scene = Some(trace);
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::Rejected(GiCandidateRejection::DeviceLimits),
        "two surfaces fit lighting dispatch but 128 trace rays need two workgroups"
    );

    caps = lighting_candidate_test_capabilities();
    caps.limits.max_storage_buffer_binding_size = crate::lighting_gpu::TRACE_RADIANCE_BYTES - 1;
    inputs.trace_scene = None;
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::HostProvided
    );
    inputs.trace_scene = Some(lighting_candidate_test_trace_scene(inputs.surfaces.len()));
    assert_eq!(
        inputs.candidate_availability(&caps),
        GiCandidateAvailability::Rejected(GiCandidateRejection::DeviceLimits),
        "the trace radiance binding must fit the actual device limit"
    );
}

#[test]
fn lighting_candidate_plugin_source_switches_keep_plan_debug_and_graph_in_the_same_frame() {
    use crate::lighting_trace_gpu::{LightingTraceState, TracePreparationStatus};

    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    // Exercise the submitted lighting graph, including its target-aware
    // surface-identity pass. Without a validated native view the production
    // scheduler correctly builds only the clear graph because no finite
    // camera position is available for the lighting target binding.
    queue_scene_fixture(&mut app);
    install_lighting_test_material_tables(&mut app);
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput::default()];
        // queue_scene_fixture's visible raster work uses the canonical slot 2.
        inputs.surface_material_indices = vec![2];
        inputs.gi_candidates = vec![Vec::new()];
    }
    let mut trace_dispatches = 0;
    let mut lighting_dispatches = 0;

    for (index, source) in [
        GiCandidateSource::HostProvided,
        GiCandidateSource::SoftwareBvhGpu,
        GiCandidateSource::Disabled,
        GiCandidateSource::SoftwareBvhGpu,
        GiCandidateSource::Disabled,
        GiCandidateSource::HostProvided,
    ]
    .into_iter()
    .enumerate()
    {
        let frame = index as u64 + 1;
        match index {
            0 => {}
            1 | 3 => {
                app.world_mut()
                    .insert_resource(lighting_candidate_test_trace_scene(1));
            }
            2 => {
                app.world_mut()
                    .remove_resource::<crate::LightingTraceSceneInput>();
                app.world_mut()
                    .resource_mut::<LightingSceneInputs>()
                    .gi_candidates
                    .clear();
            }
            4 => {
                // Reject an explicit invalid trace even though host batches are valid again.
                app.world_mut()
                    .resource_mut::<LightingSceneInputs>()
                    .gi_candidates = vec![Vec::new()];
                app.world_mut()
                    .resource_mut::<crate::LightingTraceSceneInput>()
                    .surface_ids
                    .clear();
            }
            5 => {
                app.world_mut()
                    .remove_resource::<crate::LightingTraceSceneInput>();
            }
            _ => unreachable!(),
        }
        app.world_mut()
            .resource_mut::<LightingSceneInputs>()
            .mark_changed(frame, ChangeFields::LIGHTING);
        app.update();

        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let plan = render.world.resource::<LightingPlanState>();
        let debug = render.world.resource::<LightingDebugViewState>();
        let extracted = render.world.resource::<ExtractedLightingInputs>();
        let record = render.world.resource::<RenderRecord>();
        assert_eq!(record.frame_index, frame);
        assert_eq!(plan.compiled_frame, frame);
        assert_eq!(plan.compile_count, frame);
        assert_eq!(plan.plan.candidate_source, source);
        let gi_admitted = source != GiCandidateSource::Disabled;
        assert_eq!(
            plan.plan.recipes.contains(&RecipeId::WorldRestir),
            gi_admitted
        );
        assert_eq!(plan.journal_snapshot, extracted.journal_snapshot);
        assert_eq!(debug.compiled_frame, frame);
        assert_eq!(debug.plan_compile_count, frame);
        assert_eq!(debug.explain, plan.explain);
        assert_eq!(
            debug.rejection_explanations,
            plan.plan.rejection_explanations()
        );
        assert_eq!(
            debug
                .selected_recipes
                .iter()
                .map(|entry| entry.recipe)
                .collect::<Vec<_>>(),
            plan.plan.recipes
        );
        if !gi_admitted {
            let reason = if index == 2 {
                GiCandidateRejection::MissingInputs
            } else {
                GiCandidateRejection::InvalidInputs
            };
            assert!(plan.plan.rejected.contains(&Rejection::CandidateSource {
                recipe: RecipeId::WorldRestir,
                reason
            }));
        }

        let trace_status = render.world.resource::<LightingTraceState>().status();
        let expected_trace = u32::from(source == GiCandidateSource::SoftwareBvhGpu);
        if expected_trace == 1 {
            assert_eq!(
                trace_status,
                TracePreparationStatus::Prepared {
                    rays: 1,
                    frame_index: frame
                }
            );
        } else {
            assert_eq!(trace_status, TracePreparationStatus::Disabled);
        }
        let stats = render.world.resource::<RenderFrameStats>();
        assert_eq!(stats.frames_submitted, frame);
        assert_eq!(stats.frames_failed, 0);
        assert_eq!(stats.lighting_plan_compiles, frame);
        assert_eq!(stats.lighting_debug_updates, frame);
        assert_eq!(stats.execution_trace.frame_index, frame);
        assert_eq!(
            stats.execution_trace.journal_snapshot,
            extracted.journal_snapshot
        );
        let stages = stats
            .execution_trace
            .graph
            .expect("submitted host graph publishes stages");
        stages.assert_contract();
        assert_eq!(stages.gi_recipes, u32::from(gi_admitted));
        assert_eq!(stages.trace_dispatches, expected_trace);
        assert_eq!(stages.candidate_build_dispatches, expected_trace);
        assert_eq!(
            stages.surface_identity_passes, stages.composite_passes,
            "every admitted lighting graph records its surface-identity pass"
        );
        let surface_stages = stats
            .execution_trace
            .surface_graph
            .as_ref()
            .expect("submitted surface graph publishes aggregate stages");
        surface_stages.assert_contract();
        assert_eq!(
            surface_stages.surface_identity_passes, surface_stages.composite_passes,
            "the aggregate multi-view graph keeps identity and composite pass counts aligned"
        );
        lighting_dispatches += u64::from(surface_stages.lighting_dispatches);
        assert_eq!(stats.lighting_gpu_passes_recorded, lighting_dispatches);
        trace_dispatches += u64::from(expected_trace);
        assert_eq!(stats.trace_gpu_dispatches_recorded, trace_dispatches);
    }
}

#[test]
fn lighting_candidate_plugin_disables_valid_trace_when_gi_exceeds_budget() {
    use crate::lighting_trace_gpu::{LightingTraceState, TracePreparationStatus};

    let config = RenderAppConfig::new(EXTENT).with_lighting_budget(FrameResourceBudget {
        gpu_ms: 1.0,
        ..RenderAppConfig::DEFAULT.lighting_budget
    });
    let mut app = app_on_null_backend(config);
    install_lighting_test_material_tables(&mut app);
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput::default()];
        inputs.surface_material_indices = vec![0];
    }
    app.world_mut()
        .insert_resource(lighting_candidate_test_trace_scene(1));
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let inputs = render.world.resource::<ExtractedLightingInputs>();
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<NullInstance>>()
        .runtime();
    assert_eq!(
        inputs.candidate_availability(runtime.device().capabilities()),
        GiCandidateAvailability::SoftwareBvhGpu
    );
    let plan = render.world.resource::<LightingPlanState>();
    assert_eq!(plan.plan.candidate_source, GiCandidateSource::Disabled);
    assert!(!plan.plan.recipes.contains(&RecipeId::WorldRestir));
    assert!(plan
        .plan
        .rejected
        .contains(&Rejection::Budget(RecipeId::WorldRestir)));
    let debug = render.world.resource::<LightingDebugViewState>();
    assert_eq!(debug.compiled_frame, plan.compiled_frame);
    assert_eq!(
        debug.rejection_explanations,
        plan.plan.rejection_explanations()
    );
    assert_eq!(
        render.world.resource::<LightingTraceState>().status(),
        TracePreparationStatus::Disabled
    );
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 1);
    assert_eq!(stats.frames_failed, 0);
    assert_eq!(stats.trace_gpu_dispatches_recorded, 0);
    let stages = stats
        .execution_trace
        .graph
        .expect("submitted host graph publishes stages");
    stages.assert_contract();
    assert_eq!(stages.trace_dispatches, 0);
    assert_eq!(stages.candidate_build_dispatches, 0);
    assert_eq!(stages.gi_recipes, 0);
}

#[test]
fn deterministic_gi_oracle_selects_valid_reservoir_sample() {
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.5, 0.25, 1.0],
        ..LightingSurfaceInput::default()
    };
    let candidate = LightingGiCandidateInput {
        position: [0.0, 2.0, 0.0],
        source_pdf: 1.0,
        normal: [0.0, -1.0, 0.0],
        target_pdf: 1.0,
        radiance: [2.0, 4.0, 8.0],
        selection_u01: 0.25,
        visibility: 0.75,
        ..LightingGiCandidateInput::default()
    };
    let result = evaluate_deterministic_gi(surface, &[candidate]);
    let expected = [0.75, 0.75, 6.0].map(|value| value / core::f32::consts::PI);
    for (actual, expected) in result.into_iter().zip(expected) {
        assert!((actual - expected).abs() < 1.0e-6);
    }
}

#[test]
fn deterministic_gi_ris_counts_zero_contribution_proposals_in_normalization() {
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        ..LightingSurfaceInput::default()
    };
    let contributing = LightingGiCandidateInput {
        position: [0.0, 2.0, 0.0],
        source_pdf: 1.0,
        normal: [0.0, -1.0, 0.0],
        target_pdf: 2.0,
        radiance: [1.0; 3],
        selection_u01: 0.0,
        visibility: 1.0,
        ..LightingGiCandidateInput::default()
    };
    let miss = LightingGiCandidateInput {
        source_pdf: 0.25,
        target_pdf: 0.0,
        ..LightingGiCandidateInput::default()
    };
    let one_proposal = evaluate_deterministic_gi(surface, &[contributing]);
    let two_proposals = evaluate_deterministic_gi(surface, &[contributing, miss]);
    for (one, two) in one_proposal.into_iter().zip(two_proposals) {
        assert!((two * 2.0 - one).abs() < 1.0e-6);
    }
}

#[test]
fn deterministic_gi_oracle_ignores_invalid_and_primary_backfacing_candidates() {
    let surface = LightingSurfaceInput::default();
    let invalid = LightingGiCandidateInput {
        source_pdf: 0.0,
        target_pdf: 1.0,
        ..LightingGiCandidateInput::default()
    };
    // With the solid-angle measure the candidate normal is not part of the
    // Lambert directional integrand. A sample is rejected here only because
    // its direction is behind the owning surface normal.
    let primary_backfacing = LightingGiCandidateInput {
        position: [0.0, -2.0, 0.0],
        normal: [0.0, -1.0, 0.0],
        source_pdf: 1.0,
        target_pdf: 1.0,
        radiance: [10.0; 3],
        ..LightingGiCandidateInput::default()
    };
    assert_eq!(
        evaluate_deterministic_gi(surface, &[invalid, primary_backfacing]),
        [0.0; 3]
    );
}

#[test]
fn lighting_inputs_extract_stats_and_field_epochs_into_the_render_world() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    let mut inputs = LightingSceneInputs::with_stats(SceneStats {
        lights: 12,
        punctual_max: 4,
        ..SceneStats::default()
    });
    app.world_mut().insert_resource(inputs);
    {
        use prism_render_architecture::lighting::{
            LightClass, LightClassification, LightEmission, LightGeometry, LightMobility,
            LightRecord, LightUnit,
        };
        let mut scene = app.world_mut().resource_mut::<crate::LightingLightScene>();
        for _ in 0..2 {
            scene
                .scene
                .insert(
                    LightRecord::new(
                        LightClassification {
                            class: LightClass::Directional,
                            mobility: LightMobility::Static,
                        },
                        LightEmission::new([1.0; 3], 1.0, LightUnit::Lux),
                        LightGeometry::Directional {
                            direction: [0.0, -1.0, 0.0],
                        },
                    ),
                    1,
                )
                .expect("insert directional");
        }
        for index in 0..10 {
            scene
                .scene
                .insert(
                    LightRecord::new(
                        LightClassification {
                            class: LightClass::Point,
                            mobility: LightMobility::Dynamic,
                        },
                        LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
                        LightGeometry::Point {
                            position: [index as f32, 1.0, 0.0],
                            radius: 0.1,
                            range: 10.0,
                        },
                    ),
                    1,
                )
                .expect("insert point");
        }
    }
    app.world_mut()
        .resource_mut::<LightingSceneInputs>()
        .mark_changed(1, ChangeFields::LIGHTING);

    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.stats.lights, 12);
    assert_eq!(extracted.directionals.len(), 2);
    assert_eq!(extracted.punctuals.len(), 10);
    assert_eq!(extracted.light_scene_sequence, 12);
    assert_eq!(extracted.light_scene_epoch, 12);
    assert_eq!(extracted.light_scene_error, None);
    assert_eq!(extracted.journal_snapshot.sequence, 1);
    assert_eq!(extracted.journal_snapshot.epoch.lighting, 1);

    let state = render.world.resource::<LightingPlanState>();
    assert_eq!(state.scene_stats.lights, 12);
    assert_eq!(state.journal_snapshot, extracted.journal_snapshot);
    assert_eq!(state.executions.len(), state.plan.recipes.len());
    assert_eq!(state.explain, state.plan.explain());
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.lighting_cache_invalidations, 1);
    assert_eq!(
        stats.lighting_executions_planned,
        state.executions.len() as u64
    );
}

#[test]
fn canonical_light_scene_insert_update_remove_are_extracted_with_freshness() {
    use prism_render_architecture::lighting::{
        LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightPatch,
        LightRecord, LightUnit,
    };
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    let (handle, _) = app
        .world_mut()
        .resource_mut::<crate::LightingLightScene>()
        .scene
        .insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Point,
                    mobility: LightMobility::Dynamic,
                },
                LightEmission::new([1.0; 3], 2.0, LightUnit::Candela),
                LightGeometry::Point {
                    position: [0.0, 2.0, 0.0],
                    radius: 0.1,
                    range: 8.0,
                },
            ),
            1,
        )
        .expect("insert");
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let extracted = render.world.resource::<ExtractedLightingInputs>();
        assert_eq!(extracted.light_scene_sequence, 1);
        assert_eq!(extracted.punctuals.len(), 1);
        assert_eq!(extracted.punctuals[0].intensity, [2.0; 3]);
        assert_eq!(extracted.light_scene_error, None);
        let state = render.world.resource::<LightingPlanState>();
        assert_eq!(state.light_scene_sequence, extracted.light_scene_sequence);
        assert_eq!(state.light_scene_epoch, extracted.light_scene_epoch);
    }

    app.world_mut()
        .resource_mut::<crate::LightingLightScene>()
        .scene
        .update(
            handle,
            LightPatch::new().with_emission(LightEmission::new([0.5; 3], 4.0, LightUnit::Candela)),
            2,
        )
        .expect("update");
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let extracted = render.world.resource::<ExtractedLightingInputs>();
        assert_eq!(extracted.light_scene_sequence, 2);
        assert_eq!(extracted.punctuals[0].intensity, [2.0; 3]);
        assert_eq!(
            render
                .world
                .resource::<RenderFrameStats>()
                .lighting_cache_invalidations,
            1
        );
    }

    app.world_mut()
        .resource_mut::<crate::LightingLightScene>()
        .scene
        .remove(handle, 3)
        .expect("remove");
    app.update();
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.light_scene_sequence, 3);
    assert_eq!(extracted.light_scene_epoch, 3);
    assert!(extracted.punctuals.is_empty());
    assert_eq!(
        render
            .world
            .resource::<RenderFrameStats>()
            .lighting_cache_invalidations,
        1
    );
}

#[test]
fn replacing_light_scene_lineage_with_matching_epochs_refreshes_derived_lights() {
    use prism_render_architecture::lighting::{
        LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightRecord,
        LightScene, LightUnit,
    };
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    let make_scene = |intensity| {
        let mut scene = LightScene::new();
        scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Point,
                        mobility: LightMobility::Dynamic,
                    },
                    LightEmission::new([1.0; 3], intensity, LightUnit::Candela),
                    LightGeometry::Point {
                        position: [0.0, 2.0, 0.0],
                        radius: 0.1,
                        range: 8.0,
                    },
                ),
                1,
            )
            .expect("insert light");
        scene
    };
    let first_scene = make_scene(2.0);
    let first_identity = first_scene.identity();
    app.world_mut()
        .resource_mut::<crate::LightingLightScene>()
        .scene = first_scene;
    app.update();

    let replacement = make_scene(7.0);
    assert_ne!(replacement.identity(), first_identity);
    assert_eq!(replacement.sequence(), 1);
    assert_eq!(replacement.scene_epoch(), 1);
    app.world_mut()
        .resource_mut::<crate::LightingLightScene>()
        .scene = replacement;
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.light_scene_sequence, 1);
    assert_eq!(extracted.light_scene_epoch, 1);
    assert_ne!(extracted.light_scene_identity, first_identity);
    assert_eq!(extracted.punctuals[0].intensity, [7.0; 3]);
    let state = render.world.resource::<LightingPlanState>();
    assert_eq!(state.light_scene_identity, extracted.light_scene_identity);
    assert_eq!(
        render
            .world
            .resource::<RenderFrameStats>()
            .lighting_cache_invalidations,
        1
    );
}

#[test]
fn mixed_canonical_scene_preserves_supported_lights_and_submits_with_emitter_rejections() {
    use prism_render_architecture::lighting::{
        LightClass, LightClassification, LightEmission, LightFlags, LightGeometry, LightMobility,
        LightRecord, LightUnit, LightVisibility,
    };
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    let (
        directional_handle,
        point_handle,
        spot_handle,
        rect_handle,
        disk_handle,
        capsule_handle,
        sky_handle,
        emissive_handle,
        unit_handle,
        layer_handle,
        flags_handle,
    ) = {
        let scene = app.world_mut().resource_mut::<crate::LightingLightScene>();
        let mut frame = 1_u64;
        let mut insert = |record, description| {
            let handle = scene
                .scene
                .insert(record, frame)
                .unwrap_or_else(|error| panic!("{description}: {error:?}"))
                .0;
            frame += 1;
            handle
        };
        let directional_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Directional,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Lux),
                LightGeometry::Directional {
                    direction: [0.0, -1.0, 0.0],
                },
            ),
            "supported directional",
        );
        let point_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Point,
                    mobility: LightMobility::Dynamic,
                },
                LightEmission::new([1.0; 3], 2.0, LightUnit::Candela),
                LightGeometry::Point {
                    position: [1.0, 2.0, 3.0],
                    radius: 0.1,
                    range: 10.0,
                },
            ),
            "supported point",
        );
        let spot_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Spot,
                    mobility: LightMobility::Dynamic,
                },
                LightEmission::new([1.0; 3], 3.0, LightUnit::Candela),
                LightGeometry::Spot {
                    position: [0.0, 3.0, 0.0],
                    direction: [0.0, -1.0, 0.0],
                    inner_angle: 0.2,
                    outer_angle: 0.6,
                    radius: 0.1,
                    range: 12.0,
                },
            ),
            "supported spot",
        );
        let rect_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Rect,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Nits),
                LightGeometry::Rect {
                    position: [0.0; 3],
                    direction: [0.0, -1.0, 0.0],
                    right: [1.0, 0.0, 0.0],
                    up: [0.0, 0.0, 1.0],
                    width: 1.0,
                    height: 1.0,
                },
            ),
            "unsupported rect",
        );
        let disk_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Disk,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Nits),
                LightGeometry::Disk {
                    position: [0.0; 3],
                    direction: [0.0, -1.0, 0.0],
                    radius: 0.5,
                },
            ),
            "unsupported disk",
        );
        let capsule_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Capsule,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Nits),
                LightGeometry::Capsule {
                    a: [-0.5, 0.0, 0.0],
                    b: [0.5, 0.0, 0.0],
                    radius: 0.1,
                },
            ),
            "unsupported capsule",
        );
        let sky_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Sky,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Radiance),
                LightGeometry::Sky {
                    rotation: [0.0, 0.0, 0.0, 1.0],
                },
            ),
            "unsupported sky",
        );
        let emissive_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Emissive,
                    mobility: LightMobility::Static,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Radiance),
                LightGeometry::Emissive { emitter_id: 7 },
            ),
            "unsupported emissive",
        );
        let unit_handle = insert(
            LightRecord::new(
                LightClassification {
                    class: LightClass::Point,
                    mobility: LightMobility::Dynamic,
                },
                LightEmission::new([1.0; 3], 1.0, LightUnit::Unitless),
                LightGeometry::Point {
                    position: [0.0; 3],
                    radius: 0.0,
                    range: 4.0,
                },
            ),
            "unsupported direct-light unit",
        );
        let mut layered = LightRecord::new(
            LightClassification {
                class: LightClass::Point,
                mobility: LightMobility::Dynamic,
            },
            LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
            LightGeometry::Point {
                position: [0.0; 3],
                radius: 0.0,
                range: 4.0,
            },
        );
        layered.visibility = LightVisibility {
            enabled: true,
            layer_mask: 1,
        };
        let layer_handle = insert(layered, "unsupported layer mask");
        let mut flagged = LightRecord::new(
            LightClassification {
                class: LightClass::Point,
                mobility: LightMobility::Dynamic,
            },
            LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
            LightGeometry::Point {
                position: [0.0; 3],
                radius: 0.0,
                range: 4.0,
            },
        );
        flagged.flags = LightFlags::CAST_SHADOW;
        let flags_handle = insert(flagged, "unsupported renderer flags");
        (
            directional_handle,
            point_handle,
            spot_handle,
            rect_handle,
            disk_handle,
            capsule_handle,
            sky_handle,
            emissive_handle,
            unit_handle,
            layer_handle,
            flags_handle,
        )
    };
    app.update();
    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.light_scene_error, None);
    assert_eq!(extracted.directional_handles, vec![directional_handle]);
    assert_eq!(extracted.punctual_handles, vec![point_handle, spot_handle]);
    assert_eq!(
        extracted.area_handles,
        vec![rect_handle, disk_handle, capsule_handle]
    );
    assert_eq!(extracted.directionals.len(), 1);
    assert_eq!(extracted.punctuals.len(), 2);
    assert_eq!(extracted.areas.len(), 3);
    assert_eq!(
        extracted.light_scene_rejections,
        vec![
            crate::LightingSceneExtractError::UnsupportedClass {
                handle: sky_handle,
                class: LightClass::Sky,
            },
            crate::LightingSceneExtractError::UnsupportedClass {
                handle: emissive_handle,
                class: LightClass::Emissive,
            },
            crate::LightingSceneExtractError::UnsupportedUnit {
                handle: unit_handle,
                unit: LightUnit::Unitless,
            },
            crate::LightingSceneExtractError::UnsupportedLayerMask {
                handle: layer_handle,
                mask: 1,
            },
            crate::LightingSceneExtractError::UnsupportedFlags {
                handle: flags_handle,
                bits: LightFlags::CAST_SHADOW.bits(),
            },
        ]
    );
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.frames_submitted, 1);
    assert_eq!(stats.frames_failed, 0);
    assert_eq!(stats.lighting_input_error, None);
}

#[test]
fn lighting_debug_view_snapshot_consumes_selected_metadata_and_rejections() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let plan = render.world.resource::<LightingPlanState>();
    let debug = render.world.resource::<LightingDebugViewState>();
    assert_eq!(debug.compiled_frame, plan.compiled_frame);
    assert_eq!(debug.plan_compile_count, plan.compile_count);
    assert_eq!(debug.explain, plan.explain);
    assert_eq!(
        debug.rejection_explanations,
        plan.plan.rejection_explanations()
    );
    assert_eq!(debug.selected_recipes.len(), plan.plan.recipes.len());
    let direct = debug
        .selected_recipes
        .iter()
        .find(|entry| entry.recipe == RecipeId::SpecializedDeterministic)
        .expect("the default plan selects the deterministic direct recipe");
    assert_eq!(direct.meta, direct.recipe.debug_meta());
    assert!(direct.views.contains(&DebugView::Visibility));
    assert!(direct.views.contains(&DebugView::BudgetUsage));

    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.lighting_debug_updates, 1);
    assert_eq!(
        stats.lighting_debug_selected_recipes,
        debug.selected_recipes.len() as u64
    );
    assert_eq!(
        stats.lighting_debug_rejections,
        debug.rejection_explanations.len() as u64
    );
}

#[test]
fn lighting_debug_view_resynchronizes_as_the_plan_changes() {
    let config = RenderAppConfig::new(EXTENT).with_lighting_caps(PlanCaps {
        ray_tracing: true,
        virtual_shadow: true,
        offline: true,
        deterministic_npr: false,
        prefiltered_environment: false,
    });
    let mut app = app_on_null_backend(config);
    app.update();

    app.world_mut()
        .insert_resource(LightingSceneInputs::with_stats(SceneStats {
            lights: 4096,
            punctual_max: 1,
            ..SceneStats::default()
        }));
    app.world_mut()
        .resource_mut::<LightingSceneInputs>()
        .mark_changed(2, ChangeFields::LIGHTING);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let plan = render.world.resource::<LightingPlanState>();
    let debug = render.world.resource::<LightingDebugViewState>();
    assert_eq!(debug.compiled_frame, plan.compiled_frame);
    assert_eq!(debug.plan_compile_count, plan.compile_count);
    assert_eq!(debug.selected_recipes.len(), plan.plan.recipes.len());
    assert_eq!(
        debug.rejection_explanations,
        plan.plan.rejection_explanations()
    );
    assert!(debug
        .rejection_explanations
        .iter()
        .any(|rejection| rejection.recipe == RecipeId::DirectDeterministicCsm));
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.lighting_debug_updates, 2);
}

#[test]
fn deterministic_direct_cpu_oracle_accumulates_all_light_terms() {
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.5, 0.25, 1.0],
        ambient: [1.0, 2.0, 3.0],
    };
    let directionals = [LightingDirectionalInput {
        direction_to_light: [0.0, 1.0, 0.0],
        visibility: 0.5,
        illuminance: [2.0, 4.0, 8.0],
        _padding: 0.0,
    }];
    let punctuals = [LightingPunctualInput {
        position: [0.0, 2.0, 0.0],
        intensity: [4.0, 8.0, 16.0],
        ..LightingPunctualInput::default()
    }];
    let actual = evaluate_deterministic_direct(surface, &directionals, &punctuals, &[]);
    for (actual, irradiance_times_albedo) in actual.into_iter().zip([1.5, 1.5, 11.0]) {
        let expected = irradiance_times_albedo / core::f32::consts::PI;
        assert!((actual - expected).abs() <= 1.0e-6);
    }
}

#[test]
fn deterministic_direct_lambert_normalizes_ambient_directional_and_point_independently() {
    let pi = core::f32::consts::PI;
    let surface = LightingSurfaceInput {
        albedo: [1.0, 0.5, 0.25],
        ..LightingSurfaceInput::default()
    };
    // Each fixture independently supplies PI irradiance at normal incidence.
    // Expectations do not call the CPU oracle or duplicate the shader formula.
    let ambient = evaluate_deterministic_direct(
        LightingSurfaceInput {
            ambient: [pi; 3],
            ..surface
        },
        &[],
        &[],
        &[],
    );
    let directional = evaluate_deterministic_direct(
        surface,
        &[LightingDirectionalInput {
            illuminance: [pi; 3],
            ..Default::default()
        }],
        &[],
        &[],
    );
    let point = LightingPunctualInput {
        position: [0.0, 2.0, 0.0],
        intensity: [4.0 * pi; 3],
        ..Default::default()
    };
    let punctual = evaluate_deterministic_direct(surface, &[], &[point], &[]);
    for result in [ambient, directional, punctual] {
        for (actual, expected) in result.into_iter().zip(surface.albedo) {
            assert!((actual - expected).abs() <= 1.0e-6);
        }
    }
    let twice_distance = evaluate_deterministic_direct(
        surface,
        &[],
        &[LightingPunctualInput {
            position: [0.0, 4.0, 0.0],
            ..point
        }],
        &[],
    );
    for (actual, albedo) in twice_distance.into_iter().zip(surface.albedo) {
        assert!((actual - albedo * 0.25).abs() <= 1.0e-6);
    }
}

#[test]
fn deterministic_direct_rect_lambert_matches_analytic_quadrature() {
    // All four rectangle quadrature points have r²=4+1/6. The receiver and
    // emitter cosines are each 2/r. With area=1 and emitted radiance=PI,
    // outgoing radiance is albedo * 4/r⁴ after the Lambert normalization.
    let surface = LightingSurfaceInput {
        albedo: [1.0, 0.5, 0.25],
        ..Default::default()
    };
    let light = LightingAreaInput {
        origin: [0.0, 2.0, 0.0, 0.0],
        radiance: [core::f32::consts::PI; 4],
        shape: [0.5, 0.5, 0.0, 0.0],
        ..Default::default()
    };
    let actual = evaluate_deterministic_direct(surface, &[], &[], &[light]);
    let geometry = 4.0 / (4.0_f32 + 1.0 / 6.0).powi(2);
    for (actual, albedo) in actual.into_iter().zip(surface.albedo) {
        assert!((actual - albedo * geometry).abs() <= 1.0e-6);
    }
}

#[test]
fn deterministic_direct_cpu_oracle_matches_area_estimators_for_rect_disk_and_capsule() {
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.8, 0.6, 0.4],
        ambient: [0.0; 3],
    };
    let areas = [
        LightingAreaInput {
            origin: [0.0, 3.0, 0.0, 0.0],
            vector_a: [0.0, -1.0, 0.0, 0.0],
            vector_b: [1.0, 0.0, 0.0, 0.0],
            vector_c: [0.0, 0.0, 1.0, 0.0],
            radiance: [2.0, 1.0, 0.5, 0.0],
            shape: [0.75, 0.5, 0.0, 0.0],
            shape_kind: [0, 1, 0, 0],
        },
        LightingAreaInput {
            origin: [2.0, 3.0, 0.0, 0.0],
            vector_a: [0.0, -1.0, 0.0, 0.0],
            vector_b: [0.0; 4],
            vector_c: [0.0; 4],
            radiance: [1.0, 2.0, 3.0, 0.0],
            shape: [0.5, 0.0, 0.0, 0.0],
            shape_kind: [1, 1, 0, 0],
        },
        LightingAreaInput {
            origin: [-2.0, 1.5, 0.0, 0.0],
            vector_a: [-2.0, 3.5, 0.0, 0.0],
            vector_b: [0.0; 4],
            vector_c: [0.0; 4],
            radiance: [0.75, 1.5, 2.25, 0.0],
            shape: [0.4, 0.0, 0.0, 0.0],
            shape_kind: [2, 1, 0, 0],
        },
    ];
    let all = evaluate_deterministic_direct(surface, &[], &[], &areas);
    let mut sum = [0.0; 3];
    for (index, area) in areas.iter().enumerate() {
        let contribution =
            evaluate_deterministic_direct(surface, &[], &[], core::slice::from_ref(area));
        assert!(
            contribution.iter().any(|value| *value > 0.0),
            "area {index} must contribute a positive direct-light sample"
        );
        for channel in 0..3 {
            sum[channel] += contribution[channel];
        }
    }
    for channel in 0..3 {
        assert!((all[channel] - sum[channel]).abs() < 1.0e-6);
    }
}

/// The render sub-app owns the GPU state; the main world never sees it.
#[test]
fn gpu_state_lives_only_in_the_render_world() {
    let app = app_on_null_backend(RenderAppConfig::new(EXTENT));

    assert!(
        app.world()
            .get_resource::<RenderRuntimeResource<NullInstance>>()
            .is_none(),
        "the main world must never hold the render runtime"
    );
    let render = app
        .get_sub_app(RenderApp)
        .expect("render sub-app registered");
    assert!(
        render
            .world
            .get_resource::<RenderRuntimeResource<NullInstance>>()
            .is_some(),
        "the render world owns the render runtime"
    );
    assert!(
        render.world.get_resource::<RenderTarget>().is_some(),
        "the render world owns the frame target"
    );
    assert!(
        app.world().get_resource::<RenderTarget>().is_none(),
        "the frame target must not leak into the main world"
    );
    // The render schedule really is a schedule, not a bare core phase.
    let schedules = render
        .world
        .get_resource::<Schedules>()
        .expect("the render world owns its schedules");
    assert!(
        schedules.contains(Render),
        "the Render schedule is registered"
    );
}

/// Changing the main world's camera resizes the render world's frame target:
/// the extract genuinely drives the renderer rather than merely running.
#[test]
fn extract_resizes_the_frame_target_from_the_main_world() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let target = render
            .world
            .get_resource::<RenderTarget>()
            .expect("frame target");
        assert_eq!(target.viewport(), RenderViewport::from_extent(EXTENT));
    }

    let resized = RenderViewport::new(32, 96);
    *app.world_mut().resource_mut::<RenderIntent>() = RenderIntent::new(resized);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let target = render
        .world
        .get_resource::<RenderTarget>()
        .expect("frame target");
    assert_eq!(
        target.viewport(),
        resized,
        "the extracted camera resized the render target"
    );
    let stats = render
        .world
        .get_resource::<RenderFrameStats>()
        .expect("stats");
    assert_eq!(stats.frames_submitted, 2, "both frames were submitted");
}

/// A zero-sized frame is a successful no-op, not a failed or submitted frame.
#[test]
fn empty_viewport_skips_the_frame() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    *app.world_mut().resource_mut::<RenderIntent>() = RenderIntent::new(RenderViewport::new(0, 0));
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let stats = render
        .world
        .get_resource::<RenderFrameStats>()
        .expect("stats");
    assert_eq!(stats.frames_skipped, 1);
    assert_eq!(stats.frames_submitted, 0);
    assert_eq!(stats.frames_recorded(), 1);
}

/// The seam verified on hardware: the extracted viewport sizes a real GPU
/// frame, and reading it back shows the frame's pass actually wrote the target.
///
/// The target is pre-filled opaque white first (and the pre-fill is itself read
/// back to prove it landed), so the zero HDR result proves the cleared GBuffer
/// was rejected by the composite — a freshly created wgpu texture is already
/// zeroed, so an unfilled target would pass vacuously.
#[test]
fn wgpu_backend_records_and_clears_a_real_frame() {
    const SIZE: u32 = 32;
    let extent = Extent3d::new_2d(SIZE, SIZE);

    // The plugin panics when no adapter exists, so probe first and skip cleanly.
    if RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        prism_render_driver_wgpu::WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    if app
        .world()
        .get_resource::<crate::visibility::PrismRenderScene>()
        .is_none()
    {
        app.add_plugins(crate::visibility::PrismVisibilityPlugin);
    }
    // The target-aware lighting contract requires one finite view position.
    // Keep the camera's work list empty so this remains a clear/composite
    // regression rather than depending on a geometry raster result.
    spawn_queue_camera(&mut app, 1, 0.0);
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.5, 0.25, 1.0],
        ambient: [1.0, 2.0, 3.0],
    };
    let directionals = vec![LightingDirectionalInput {
        direction_to_light: [0.0, 1.0, 0.0],
        visibility: 1.0,
        illuminance: [2.0, 4.0, 8.0],
        _padding: 0.0,
    }];
    let punctuals = vec![LightingPunctualInput {
        position: [0.0, 2.0, 0.0],
        intensity: [4.0, 8.0, 16.0],
        ..LightingPunctualInput::default()
    }];
    let gi_candidates = vec![LightingGiCandidateInput {
        position: [0.0, 2.0, 0.0],
        normal: [0.0, -1.0, 0.0],
        source_pdf: 1.0,
        target_pdf: 1.0,
        radiance: [2.0, 4.0, 8.0],
        selection_u01: 0.25,
        visibility: 0.75,
        ..LightingGiCandidateInput::default()
    }];
    let surface2 = LightingSurfaceInput {
        position: [1.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.25, 0.5, 0.75],
        ambient: [2.0, 1.0, 0.5],
    };
    let mut surfaces = vec![surface, surface2];
    surfaces.extend((0..63).map(|index| LightingSurfaceInput {
        position: [index as f32 * 0.02, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.1 + (index % 9) as f32 * 0.1, 0.6, 0.3],
        ambient: [0.0; 3],
    }));
    // The composite maps every lighting surface to its own canonical material
    // row and rejects a mapping that names one row twice, so this fixture
    // publishes one row per surface instead of reusing a single row.
    let material_rows =
        install_native_builtin_scene_materials(&mut app, BuiltinProgram::Unlit, surfaces.len());
    let gi_candidates_per_surface = surfaces
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let mut candidate = gi_candidates[0];
            let scale = 1.0 + index as f32 * 0.01;
            candidate.radiance = [2.0 * scale, 4.0 * scale, 8.0 * scale];
            vec![candidate]
        })
        .collect::<Vec<_>>();
    let expected_gi = surfaces
        .iter()
        .copied()
        .zip(&gi_candidates_per_surface)
        .map(|(sample, candidates)| evaluate_deterministic_gi(sample, candidates))
        .collect::<Vec<_>>();
    {
        use prism_render_architecture::lighting::{
            LightClass, LightClassification, LightEmission, LightGeometry, LightMobility,
            LightRecord, LightUnit,
        };
        {
            let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
            inputs.surfaces = surfaces.clone();
            // Identity reconstruction and the per-surface GI oracle share the
            // published rows, so no surface names a row that was never
            // published.
            inputs.surface_material_indices = material_rows.clone();
            inputs.gi_candidates = gi_candidates_per_surface;
        }
        let mut lights = app.world_mut().resource_mut::<crate::LightingLightScene>();
        lights
            .scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Directional,
                        mobility: LightMobility::Static,
                    },
                    LightEmission::new([2.0, 4.0, 8.0], 1.0, LightUnit::Lux),
                    LightGeometry::Directional {
                        direction: [0.0, -1.0, 0.0],
                    },
                ),
                1,
            )
            .expect("insert directional");
        lights
            .scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Point,
                        mobility: LightMobility::Dynamic,
                    },
                    LightEmission::new([4.0, 8.0, 16.0], 1.0, LightUnit::Candela),
                    LightGeometry::Point {
                        position: [0.0, 2.0, 0.0],
                        radius: 0.0,
                        range: 0.0,
                    },
                ),
                1,
            )
            .expect("insert point");
    }

    // The canonical execution tables are completion-published: a frame can only
    // admit the composite once the upload of the previous frame's rows has been
    // confirmed. Warm that publication (and reset the stats it records) before
    // the measured frames, exactly like the other hardware frame tests.
    warm_native_execution_tables(&mut app);

    // Pre-fill the offscreen target with opaque white, then prove the upload
    // landed before any frame is rendered.
    // Each RGBA16F channel is little-endian half-float 1.0 (0x3c00).
    let white = [0x00_u8, 0x3c].repeat((SIZE * SIZE * 4) as usize);
    {
        let render = app.get_sub_app(RenderApp).expect("render sub-app");
        let runtime = render
            .world
            .get_resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>()
            .expect("render runtime");
        let target = *render
            .world
            .get_resource::<RenderTarget>()
            .expect("frame target");
        let queue = runtime.runtime().queue();
        queue.write_texture(
            TextureWrite {
                texture: target.texture(),
                mip_level: 0,
                origin: [0, 0, 0],
                size: extent,
            },
            &white,
            ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(SIZE * 8),
                rows_per_image: Some(SIZE),
            },
        );
        assert!(runtime.runtime().wait_idle());
        let prefill = queue
            .read_texture_rgba16f(target.texture(), SIZE, SIZE)
            .expect("pre-fill texture readback must complete");
        assert_eq!(prefill.len(), (SIZE * SIZE) as usize);
        assert!(
            prefill.iter().all(|pixel| *pixel == [1.0; 4]),
            "the white pre-fill landed, so the composite-overwrite assertion below is meaningful"
        );
    }

    // The first frame may only complete the native material/VT publication
    // callback on a real backend. The next frame must then submit the same
    // offscreen graph rather than leaving the poisoned target untouched.
    app.update();
    app.update();

    let render = app.get_sub_app(RenderApp).expect("render sub-app");
    let runtime = render
        .world
        .get_resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>()
        .expect("render runtime");
    assert!(
        runtime.runtime().wait_idle(),
        "the submitted frame completes on the GPU"
    );

    let target = *render
        .world
        .get_resource::<RenderTarget>()
        .expect("frame target");
    assert_eq!(target.viewport(), RenderViewport::from_extent(extent));
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("frame target texture readback must complete");
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(
        stats.surface_view_error, None,
        "a published canonical material row admits the frame: {stats:?}"
    );
    assert_eq!(stats.frames_failed, 0, "the offscreen frame completes: {stats:?}");
    assert!(
        stats.frames_submitted > 0,
        "the offscreen frame submits instead of failing admission: {stats:?}"
    );
    assert!(
        stats.lighting_gpu_passes_recorded > 0,
        "the frame records its identity/composite dispatch: {stats:?}"
    );
    // The queue is empty and the GBuffer was never written, so the composite
    // must reject every pixel: the shader stores transparent black for a
    // cleared coverage plane (no normal alpha, or the `u32::MAX` surface id).
    // The white pre-fill proves the write happened instead of being skipped.
    let first_lit = pixels
        .iter()
        .enumerate()
        .find(|(_, pixel)| **pixel != [0.0; 4]);
    assert!(
        first_lit.is_none(),
        "the composite must reject the cleared GBuffer; first lit={first_lit:?}, lighting_passes={}, submitted={}, failed={}, outcome={:?}, surface_error={:?}, queue_rejection={:?}",
        stats.lighting_gpu_passes_recorded,
        stats.frames_submitted,
        stats.frames_failed,
        stats.execution_trace.outcome,
        stats.surface_view_error,
        stats.view_queue_rejection
    );

    let lighting = render
        .world
        .resource::<LightingGpuState<prism_render_driver_wgpu::WgpuInstance>>();
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(
        extracted.candidate_availability(runtime.runtime().device().capabilities()),
        GiCandidateAvailability::HostProvided
    );
    let plan = render.world.resource::<LightingPlanState>();
    assert_eq!(
        plan.compiled_frame,
        render.world.resource::<RenderRecord>().frame_index
    );
    assert_eq!(plan.plan.candidate_source, GiCandidateSource::HostProvided);
    assert!(plan.plan.recipes.contains(&RecipeId::WorldRestir));
    let gi_values = runtime
        .runtime()
        .queue()
        .read_buffer(
            lighting.gi_output_buffer(),
            crate::lighting_gpu::OUTPUT_BYTES,
        )
        .expect("GI output buffer readback must complete")
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("f32-sized GI output")))
        .collect::<Vec<_>>();
    // The buffer is sized for the largest admitted surface set (the GI cell
    // grid), not for the material table: the published prefix is the material
    // surface count, the tail is whatever the cell mode would own.
    assert_eq!(
        gi_values.len(),
        crate::lighting_gpu::MAX_GI_SURFACES * 4
    );
    for surface_index in 0..surfaces.len() {
        let base = surface_index * 4;
        assert_eq!(gi_values[base + 3], 1.0);
        for channel in 0..3 {
            assert!(
                (gi_values[base + channel] - expected_gi[surface_index][channel]).abs() < 1.0e-4,
                "GPU GI surface {surface_index} channel {channel}: {} vs {}",
                gi_values[base + channel],
                expected_gi[surface_index][channel]
            );
        }
    }
    for tail in (surfaces.len() * 4)..gi_values.len() {
        assert_eq!(gi_values[tail], 0.0, "GI tail is deterministically clear");
    }
    // Per-pixel direct light is covered by
    // `physical_gpu_area_direct_light_matches_cpu_oracle_for_rect_disk_and_capsule`,
    // which drives `dispatch_lighting_test_composite` against its own material
    // registry. Re-dispatching that helper here would need the same canonical
    // rows this frame already published, and the frame path above is the
    // production graph a real application runs.
    assert_eq!(
        render
            .world
            .resource::<RenderFrameStats>()
            .lighting_gpu_passes_recorded,
        10,
        "each submitted frame records its two GBuffer clears plus identity, GI and composite"
    );
}

#[test]
fn physical_gpu_area_direct_light_matches_cpu_oracle_for_rect_disk_and_capsule() {
    use prism_render_architecture::lighting::LightSceneHandle;
    use prism_render_driver::DeviceType;
    use prism_render_driver_wgpu::WgpuInstance;

    let extent = Extent3d::new_2d(1, 1);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but physical GPU runtime creation failed: {error}"
            );
            eprintln!("SKIPPED area direct parity: {error}");
            return;
        }
    };
    if !matches!(
        runtime.adapter_info().device_type,
        DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        eprintln!(
            "SKIPPED area direct parity: adapter is {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        return;
    }

    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        albedo: [0.8, 0.6, 0.4],
        ambient: [0.0; 3],
    };
    let areas = vec![
        LightingAreaInput {
            origin: [0.0, 3.0, 0.0, 0.0],
            vector_a: [0.0, -1.0, 0.0, 0.0],
            vector_b: [1.0, 0.0, 0.0, 0.0],
            vector_c: [0.0, 0.0, 1.0, 0.0],
            radiance: [2.0, 1.0, 0.5, 0.0],
            shape: [0.75, 0.5, 0.0, 0.0],
            shape_kind: [0, 1, 0, 0],
        },
        LightingAreaInput {
            origin: [2.0, 3.0, 0.0, 0.0],
            vector_a: [0.0, -1.0, 0.0, 0.0],
            vector_b: [0.0; 4],
            vector_c: [0.0; 4],
            radiance: [1.0, 2.0, 3.0, 0.0],
            shape: [0.5, 0.0, 0.0, 0.0],
            shape_kind: [1, 1, 0, 0],
        },
        LightingAreaInput {
            origin: [-2.0, 1.5, 0.0, 0.0],
            vector_a: [-2.0, 3.5, 0.0, 0.0],
            vector_b: [0.0; 4],
            vector_c: [0.0; 4],
            radiance: [0.75, 1.5, 2.25, 0.0],
            shape: [0.4, 0.0, 0.0, 0.0],
            shape_kind: [2, 1, 0, 0],
        },
    ];
    let area_handles = [
        LightSceneHandle::new(10, 1),
        LightSceneHandle::new(11, 1),
        LightSceneHandle::new(12, 1),
    ];
    for (index, area) in areas.iter().enumerate() {
        let contribution =
            evaluate_deterministic_direct(surface, &[], &[], std::slice::from_ref(area));
        assert!(
            contribution.iter().any(|value| *value > 0.0),
            "area {index} must contribute a positive direct-light sample"
        );
    }

    let mut inputs = ExtractedLightingInputs::default();
    // The shared prepared bundle currently derives its dispatch width from a
    // non-empty surface batch. Keep that admission row deliberately separate
    // from the GBuffer sample below: direct lighting must not consume it, and
    // this fixture provides no GI candidates or surface/material mapping.
    inputs.surfaces = vec![LightingSurfaceInput::default()];
    inputs.areas = areas.clone();
    inputs.area_handles = area_handles.to_vec();
    let plan = LightingPlan {
        tier: Tier::Balanced,
        candidate_source: GiCandidateSource::Disabled,
        recipes: vec![RecipeId::SpecializedDeterministic],
        partition: Default::default(),
        budget: FrameResourceBudget::default(),
        rejected: Vec::new(),
    };
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    lighting
        .prepare(&plan, &inputs, 0, &runtime)
        .expect("area light tables prepare");
    let pass = lighting
        .pass(&plan)
        .expect("direct area pass must not require host GI surfaces");
    assert!(pass.run_direct);
    assert!(!pass.run_gi);
    assert_eq!(pass.candidate_surface_count, 1);
    let target = RenderTarget::new(runtime.device(), extent);
    let gbuffer_surface =
        write_lighting_test_gbuffer_pixel(runtime.queue(), &target, 0, 0, surface, 1);
    let expected = evaluate_principled_gpu_oracle(
        gbuffer_surface.position,
        [0.0; 3],
        gbuffer_surface.normal,
        gbuffer_surface.albedo,
        &[],
        &[],
        &areas,
    );
    dispatch_lighting_test_composite(&lighting, &plan, &target, &runtime);
    let hdr = runtime
        .queue()
        .read_texture_rgba16f(target.texture(), 1, 1)
        .expect("area-light HDR readback must complete");
    assert_eq!(hdr.len(), 1);
    for channel in 0..3 {
        let expected_bits =
            prism_render_architecture::particle::half_float_f16::f32_to_f16_bits(expected[channel]);
        let expected_quantized =
            prism_render_architecture::particle::half_float_f16::f16_bits_to_f32(expected_bits);
        let exponent = (expected_bits >> 10) & 0x1f;
        let half_ulp = if exponent == 0 {
            2.0_f32.powi(-24)
        } else {
            2.0_f32.powi(exponent as i32 - 25)
        };
        assert!(
            (hdr[0][channel] - expected_quantized).abs() <= half_ulp + 1.0e-6,
            "area composite HDR channel {channel}: GPU {} != CPU {} (unquantized {})",
            hdr[0][channel],
            expected_quantized,
            expected[channel]
        );
    }
    assert_eq!(hdr[0][3], 1.0);
}

/// A `RenderQueue` that captures submitted command buffers instead of issuing
/// them, so a graph recording can be asserted without a GPU.
#[derive(Default)]
struct CapturingQueue {
    buffers: std::cell::RefCell<Vec<CommandBuffer>>,
}

impl CapturingQueue {
    fn take(&self) -> Vec<CommandBuffer> {
        core::mem::take(&mut *self.buffers.borrow_mut())
    }
}

impl RenderQueue for CapturingQueue {
    fn write_buffer(&self, _: BufferId, _: u64, _: &[u8]) {}

    fn write_texture(&self, _: TextureWrite, _: &[u8], _: ImageDataLayout) {}

    fn submit(&self, command_buffers: &[CommandBuffer]) {
        self.buffers.borrow_mut().extend_from_slice(command_buffers);
    }
}

/// `mesh_draw` records a full draw into the real graph recorder: bind the
/// pipeline and group (including every dynamic offset), bind geometry, then
/// issue one indexed draw.
#[test]
fn mesh_draw_records_into_a_graph_pass() {
    use crate::draw::{BindGroupBindingId, RenderBindGroupBinding};
    use prism_render_driver::{CommandBuffer, IndexFormat, Pass, RenderCommand};
    use prism_render_graph::{ImportedTexture, PassFlags, RenderGraph, TextureDesc};

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");

    let vertices = null_vertex_buffer(&device);
    let indices = device.create_buffer(&BufferDescriptor {
        label: Some("test-indices".into()),
        size: 64,
        usage: BufferUsages::INDEX,
        mapped_at_creation: false,
    });
    let target = device.create_texture(&TextureDescriptor::new_2d(
        Extent3d::new_2d(4, 4),
        TextureFormat::Rgba8Unorm,
        TextureUsages::RENDER_ATTACHMENT,
    ));
    let view = device.create_texture_view(target, &Default::default());
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("record-mesh".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    });

    let bind_group = prism_render_driver::BindGroupId::from_parts(6, 1);
    let mut functions = DrawFunctions::new();
    let draw = functions.register_mesh_with_bind_groups(vec![RenderBindGroupBinding {
        identity: BindGroupBindingId(5),
        index: 2,
        bind_group,
        dynamic_offsets: vec![128, 640],
        buffers: Vec::new(),
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    }]);
    assert_eq!(draw, DrawFunctionId(0), "the first registration is id 0");

    let mut queues = RenderQueues::new();
    queues.push(
        RenderPhase::Opaque,
        PhaseItem {
            pipeline,
            draw,
            geometry: GenerationalHandle::new(1, 1),
            vertices: vec![vertices],
            vertex_sizes: vec![64],
            indices: Some((indices, IndexFormat::Uint16)),
            index_size: Some(64),
            first: 0,
            count: 3,
            base_vertex: 0,
            indirect: None,
            lod_level: 0,
            material: GenerationalHandle::new(2, 1),
            scene: GenerationalHandle::new(3, 1),
            order: 0,
        },
    );

    let mut graph = RenderGraph::new(Extent3d::new_2d(4, 4));
    let handle = graph.import_texture(
        "target",
        TextureDesc::color(TextureFormat::Rgba8Unorm),
        ImportedTexture {
            texture: target,
            default_view: view,
            entry_state: prism_render_driver::TextureState::initial(),
            exit_state: prism_render_driver::TextureState::copy_src(),
            mip_levels: 1,
            array_layers: 1,
        },
    );
    graph.add_raster_pass("queue-draw", PassFlags::SIDE_EFFECT, move |builder| {
        let _ = builder.color_attachment(handle);
        move |ctx| queues.record(RenderPhase::Opaque, ctx, &functions)
    });

    let capture = CapturingQueue::default();
    graph
        .execute(&device, &capture)
        .expect("the graph executes")
        // CapturingQueue only clones commands; it never starts GPU work.
        .release(&device);

    let buffers: Vec<CommandBuffer> = capture.take();
    let commands = buffers
        .iter()
        .find_map(|buffer| match buffer.passes.first() {
            Some(Pass::Render { commands, .. }) => Some(commands),
            _ => None,
        })
        .expect("the raster pass was recorded");
    assert!(
        matches!(commands.first(), Some(RenderCommand::SetPipeline(_))),
        "the item's pipeline is bound first"
    );
    assert!(
        matches!(
            commands.get(1),
            Some(RenderCommand::SetBindGroup {
                index: 2,
                bind_group: recorded_bind_group,
                dynamic_offsets,
            }) if *recorded_bind_group == bind_group && dynamic_offsets == &[128, 640]
        ),
        "the render recorder preserves every bind-group dynamic offset"
    );
    assert!(
        matches!(
            commands.get(2),
            Some(RenderCommand::SetVertexBuffer { slot: 0, size: Some(size), .. }) if size.get() == 64
        ),
        "the vertex buffer is bound at slot 0"
    );
    assert!(
        matches!(commands.get(3), Some(RenderCommand::SetIndexBuffer(binding)) if binding.size.is_some_and(|size| size.get() == 64)),
        "the index buffer is bound"
    );
    assert!(
        matches!(commands.get(4), Some(RenderCommand::DrawIndexed { .. })),
        "one indexed draw is issued"
    );
}

/// A forward-lit mesh draw carries one explicit binding contract: the pipeline
/// is recorded first, followed by the declared render bind group, then geometry
/// and the draw. The same contract is visible from the queued item.
#[test]
fn forward_mesh_draw_records_bind_group_and_exposes_identity() {
    use crate::draw::{
        BindGroupBindingId, MeshRecorder, RenderBindGroupBinding, RenderBindGroupBuffer,
        RenderBindGroupBufferAccess,
    };
    use prism_render_driver::{BindGroupId, IndexFormat, RenderPipelineId};

    #[derive(Debug, PartialEq, Eq)]
    enum RecordedDrawCommand {
        Pipeline,
        BindGroup {
            index: u32,
            bind_group: BindGroupId,
            dynamic_offsets: Vec<u32>,
        },
        Vertex,
        Index,
        Draw,
        DrawIndexed,
        DrawIndirect,
        MultiDrawIndirect,
    }

    #[derive(Default)]
    struct Log(Vec<RecordedDrawCommand>);

    impl MeshRecorder for Log {
        fn set_pipeline(&mut self, _: RenderPipelineId) {
            self.0.push(RecordedDrawCommand::Pipeline);
        }

        fn set_render_bind_group(
            &mut self,
            index: u32,
            bind_group: BindGroupId,
            dynamic_offsets: Vec<u32>,
        ) {
            self.0.push(RecordedDrawCommand::BindGroup {
                index,
                bind_group,
                dynamic_offsets,
            });
        }

        fn set_vertex_buffer(
            &mut self,
            _: u32,
            _: BufferId,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
            self.0.push(RecordedDrawCommand::Vertex);
        }

        fn set_index_buffer(
            &mut self,
            _: BufferId,
            _: IndexFormat,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
            self.0.push(RecordedDrawCommand::Index);
        }

        fn draw(&mut self, _: core::ops::Range<u32>, _: core::ops::Range<u32>) {
            self.0.push(RecordedDrawCommand::Draw);
        }

        fn draw_indexed(&mut self, _: core::ops::Range<u32>, _: i32, _: core::ops::Range<u32>) {
            self.0.push(RecordedDrawCommand::DrawIndexed);
        }

        fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {
            self.0.push(RecordedDrawCommand::DrawIndirect);
        }

        fn multi_draw_indirect(
            &mut self,
            _: prism_render_graph::BufferHandle,
            _: u64,
            _: u32,
            _: u32,
        ) {
            self.0.push(RecordedDrawCommand::MultiDrawIndirect);
        }
    }

    let pipeline = RenderPipelineId::from_parts(7, 1);
    let vertices = BufferId::from_parts(8, 1);
    let material_buffer = BufferId::from_parts(9, 1);
    let bind_group = BindGroupId::from_parts(10, 1);
    let binding = RenderBindGroupBinding {
        identity: BindGroupBindingId(42),
        index: 3,
        bind_group,
        dynamic_offsets: vec![256, 768],
        buffers: vec![RenderBindGroupBuffer {
            buffer: material_buffer,
            access: RenderBindGroupBufferAccess::Storage,
        }],
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    };

    let mut functions = DrawFunctions::new();
    let draw = functions.register_mesh_with_bind_groups(vec![binding.clone()]);
    let item = PhaseItem {
        pipeline,
        draw,
        geometry: GenerationalHandle::new(1, 1),
        vertices: vec![vertices],
        vertex_sizes: vec![64],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: GenerationalHandle::new(2, 1),
        scene: GenerationalHandle::new(3, 1),
        order: 0,
    };

    assert_eq!(
        item.bind_group_identity(&functions),
        Some(BindGroupBindingId(42))
    );
    assert_eq!(item.bind_groups(&functions), &[binding]);

    let mut log = Log::default();
    functions.call(draw, &item, &mut log);
    assert_eq!(
        log.0,
        [
            RecordedDrawCommand::Pipeline,
            RecordedDrawCommand::BindGroup {
                index: 3,
                bind_group,
                dynamic_offsets: vec![256, 768],
            },
            RecordedDrawCommand::Vertex,
            RecordedDrawCommand::Draw,
        ]
    );
}

/// Per-draw groups are resolved after the static contract, in contract order,
/// and remain paired with their phase item when queue sorting reorders draws.
#[test]
fn dynamic_bind_groups_follow_items_and_record_after_static_groups() {
    use crate::draw::{
        BindGroupBindingId, MeshRecorder, RenderBindGroupBinding, RenderBindGroupBindingContract,
        RenderBindGroupBuffer, RenderBindGroupBufferAccess,
    };
    use prism_render_driver::{BindGroupId, IndexFormat, RenderPipelineId};

    #[derive(Default)]
    struct Log(Vec<(u32, BindGroupId, Vec<u32>)>);

    impl MeshRecorder for Log {
        fn set_pipeline(&mut self, _: RenderPipelineId) {}

        fn set_render_bind_group(
            &mut self,
            index: u32,
            bind_group: BindGroupId,
            dynamic_offsets: Vec<u32>,
        ) {
            self.0.push((index, bind_group, dynamic_offsets));
        }

        fn set_vertex_buffer(
            &mut self,
            _: u32,
            _: BufferId,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn set_index_buffer(
            &mut self,
            _: BufferId,
            _: IndexFormat,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn draw(&mut self, _: core::ops::Range<u32>, _: core::ops::Range<u32>) {}
        fn draw_indexed(&mut self, _: core::ops::Range<u32>, _: i32, _: core::ops::Range<u32>) {}
        fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {}
        fn multi_draw_indirect(
            &mut self,
            _: prism_render_graph::BufferHandle,
            _: u64,
            _: u32,
            _: u32,
        ) {
        }
    }

    let static_group = RenderBindGroupBinding {
        identity: BindGroupBindingId(1),
        index: 0,
        bind_group: BindGroupId::from_parts(10, 1),
        dynamic_offsets: vec![64, 128],
        buffers: vec![],
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    };
    let material_contract = RenderBindGroupBindingContract {
        identity: BindGroupBindingId(2),
        index: 2,
    };
    let view_contract = RenderBindGroupBindingContract {
        identity: BindGroupBindingId(3),
        index: 1,
    };
    let material_a = RenderBindGroupBinding {
        identity: material_contract.identity,
        index: material_contract.index,
        bind_group: BindGroupId::from_parts(20, 1),
        dynamic_offsets: vec![256, 512],
        buffers: vec![RenderBindGroupBuffer {
            buffer: BufferId::from_parts(30, 1),
            access: RenderBindGroupBufferAccess::Storage,
        }],
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    };
    let view_a = RenderBindGroupBinding {
        identity: view_contract.identity,
        index: view_contract.index,
        bind_group: BindGroupId::from_parts(21, 1),
        dynamic_offsets: vec![1024],
        buffers: vec![RenderBindGroupBuffer {
            buffer: BufferId::from_parts(31, 1),
            access: RenderBindGroupBufferAccess::Uniform,
        }],
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    };
    let mut functions = DrawFunctions::new();
    let draw = functions.register_with_bind_groups_and_dynamic_contract(
        |item, ctx| {
            ctx.set_pipeline(item.pipeline);
            ctx.set_vertex_buffer(0, item.vertices[0], 0, None);
            ctx.draw(0..item.count, 0..1);
        },
        vec![static_group.clone()],
        vec![material_contract, view_contract],
    );

    let item = |order| PhaseItem {
        pipeline: RenderPipelineId::from_parts(40, 1),
        draw,
        geometry: GenerationalHandle::new(1, 1),
        vertices: vec![BufferId::from_parts(41, 1)],
        vertex_sizes: vec![64],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: GenerationalHandle::new(2, 1),
        scene: GenerationalHandle::new(3, 1),
        order,
    };

    let mut queues = RenderQueues::new();
    // Supply the dynamic groups in the opposite order. The contract order
    // must still be slot 2 followed by slot 1 after the static slot 0.
    queues.push_with_bind_groups(
        RenderPhase::Opaque,
        item(2),
        vec![view_a.clone(), material_a.clone()],
    );
    queues.push_with_bind_groups(
        RenderPhase::Opaque,
        item(1),
        vec![material_a.clone(), view_a.clone()],
    );
    queues.sort();

    let mut log = Log::default();
    queues.record(RenderPhase::Opaque, &mut log, &functions);
    assert_eq!(
        log.0,
        vec![
            (0, static_group.bind_group, vec![64, 128]),
            (2, material_a.bind_group, vec![256, 512]),
            (1, view_a.bind_group, vec![1024]),
            (0, static_group.bind_group, vec![64, 128]),
            (2, material_a.bind_group, vec![256, 512]),
            (1, view_a.bind_group, vec![1024]),
        ]
    );
    assert_eq!(
        queues.dynamic_bind_groups(RenderPhase::Opaque, 0),
        &[material_a, view_a]
    );
}

#[test]
#[should_panic(expected = "missing required dynamic render bind groups")]
fn dynamic_bind_group_contract_rejects_missing_binding() {
    use crate::draw::{BindGroupBindingId, MeshRecorder, RenderBindGroupBindingContract};
    use prism_render_driver::{BindGroupId, IndexFormat, RenderPipelineId};
    use std::ops::Range;

    #[derive(Default)]
    struct Noop;
    impl MeshRecorder for Noop {
        fn set_pipeline(&mut self, _: RenderPipelineId) {}
        fn set_render_bind_group(&mut self, _: u32, _: BindGroupId, _: Vec<u32>) {}
        fn set_vertex_buffer(
            &mut self,
            _: u32,
            _: BufferId,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn set_index_buffer(
            &mut self,
            _: BufferId,
            _: IndexFormat,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn draw(&mut self, _: Range<u32>, _: Range<u32>) {}
        fn draw_indexed(&mut self, _: Range<u32>, _: i32, _: Range<u32>) {}
        fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {}
        fn multi_draw_indirect(
            &mut self,
            _: prism_render_graph::BufferHandle,
            _: u64,
            _: u32,
            _: u32,
        ) {
        }
    }

    let mut functions = DrawFunctions::new();
    let draw = functions.register_with_bind_groups_and_dynamic_contract(
        |item, ctx| ctx.set_pipeline(item.pipeline),
        Vec::new(),
        vec![RenderBindGroupBindingContract {
            identity: BindGroupBindingId(7),
            index: 1,
        }],
    );
    let item = PhaseItem {
        pipeline: RenderPipelineId::from_parts(50, 1),
        draw,
        geometry: GenerationalHandle::new(1, 1),
        vertices: vec![BufferId::from_parts(51, 1)],
        vertex_sizes: vec![64],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: GenerationalHandle::new(2, 1),
        scene: GenerationalHandle::new(3, 1),
        order: 0,
    };
    let mut log = Noop;
    functions.call_with_bindings(draw, &item, &[], &mut log);
}

#[test]
#[should_panic(expected = "unknown dynamic render bind group")]
fn dynamic_bind_group_contract_rejects_unknown_binding_with_offsets() {
    use crate::draw::{
        BindGroupBindingId, MeshRecorder, RenderBindGroupBinding, RenderBindGroupBindingContract,
    };
    use prism_render_driver::{BindGroupId, IndexFormat, RenderPipelineId};
    use std::ops::Range;

    #[derive(Default)]
    struct Noop;
    impl MeshRecorder for Noop {
        fn set_pipeline(&mut self, _: RenderPipelineId) {}
        fn set_render_bind_group(&mut self, _: u32, _: BindGroupId, _: Vec<u32>) {}
        fn set_vertex_buffer(
            &mut self,
            _: u32,
            _: BufferId,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn set_index_buffer(
            &mut self,
            _: BufferId,
            _: IndexFormat,
            _: u64,
            _: Option<core::num::NonZeroU64>,
        ) {
        }
        fn draw(&mut self, _: Range<u32>, _: Range<u32>) {}
        fn draw_indexed(&mut self, _: Range<u32>, _: i32, _: Range<u32>) {}
        fn draw_indexed_indirect(&mut self, _: prism_render_graph::BufferHandle, _: u64) {}
        fn multi_draw_indirect(
            &mut self,
            _: prism_render_graph::BufferHandle,
            _: u64,
            _: u32,
            _: u32,
        ) {
        }
    }

    let mut functions = DrawFunctions::new();
    let draw = functions.register_with_bind_groups_and_dynamic_contract(
        |item, ctx| ctx.set_pipeline(item.pipeline),
        Vec::new(),
        vec![RenderBindGroupBindingContract {
            identity: BindGroupBindingId(7),
            index: 1,
        }],
    );
    let item = PhaseItem {
        pipeline: RenderPipelineId::from_parts(52, 1),
        draw,
        geometry: GenerationalHandle::new(1, 1),
        vertices: vec![BufferId::from_parts(53, 1)],
        vertex_sizes: vec![64],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: GenerationalHandle::new(2, 1),
        scene: GenerationalHandle::new(3, 1),
        order: 0,
    };
    let unknown = RenderBindGroupBinding {
        identity: BindGroupBindingId(8),
        index: 1,
        bind_group: BindGroupId::from_parts(54, 1),
        dynamic_offsets: vec![256, 512],
        buffers: Vec::new(),
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    };
    let mut log = Noop;
    functions.call_with_bindings(draw, &item, &[unknown], &mut log);
}

#[test]
fn frame_graph_declares_dynamic_binding_buffers() {
    use crate::draw::{
        BindGroupBindingId, RenderBindGroupBinding, RenderBindGroupBuffer,
        RenderBindGroupBufferAccess,
    };
    use prism_render_driver::{BindGroupId, BufferUsages, RenderPipelineId};

    let extent = Extent3d::new_2d(4, 4);
    let runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let target = RenderTarget::new(runtime.device(), extent);
    let dynamic_buffer = runtime.device().create_buffer(&BufferDescriptor {
        label: Some("dynamic-bind-group-buffer".into()),
        size: 64,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let binding = RenderBindGroupBinding {
        identity: BindGroupBindingId(91),
        index: 1,
        bind_group: BindGroupId::from_parts(92, 1),
        dynamic_offsets: Vec::new(),
        buffers: vec![RenderBindGroupBuffer {
            buffer: dynamic_buffer,
            access: RenderBindGroupBufferAccess::Storage,
        }],
        sampled_textures: Vec::new(),
        external_owners: Vec::new(),
    };
    let mut functions = DrawFunctions::new();
    let draw = functions.register(|item, context| {
        context.set_pipeline(item.pipeline);
        context.set_vertex_buffer(0, item.vertices[0], 0, None);
        context.draw(0..item.count, 0..1);
    });
    let item = PhaseItem {
        pipeline: RenderPipelineId::from_parts(93, 1),
        draw,
        geometry: GenerationalHandle::new(1, 1),
        vertices: vec![],
        vertex_sizes: vec![],
        indices: None,
        index_size: None,
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: GenerationalHandle::new(2, 1),
        scene: GenerationalHandle::new(3, 1),
        order: 0,
    };
    let mut queues = RenderQueues::new();
    queues.push_with_bind_groups(RenderPhase::Opaque, item, vec![binding]);

    let graph = crate::frame::target_graph(&target, &queues, &functions, None);
    let plan = graph.compile().expect("dynamic binding graph compiles");
    assert!(
        plan.used_buffers.iter().any(|used| *used),
        "the frame graph must realize the dynamic binding buffer"
    );
}

/// The lighting plan is recorded as a real compute pass rather than only
/// incrementing a frame statistic: the pass binds its pipeline and resources
/// before dispatching one workgroup.
#[test]
fn lighting_plan_records_compute_pipeline_bind_group_and_dispatch() {
    use prism_render_architecture::lighting::contract::{
        BudgetCompiler, FrameResourceBudget, PlanCaps, Tier,
    };
    use prism_render_driver::{ComputeCommand, Pass};

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    let plan = BudgetCompiler::compile(
        SceneStats::default(),
        FrameResourceBudget {
            gpu_ms: 16.666,
            bandwidth: 512 * 1024 * 1024,
            resident_bytes: 512 * 1024 * 1024,
            io_ops: 4096,
            shading_rate_budget: 1.0,
        },
        PlanCaps {
            ray_tracing: false,
            virtual_shadow: false,
            offline: false,
            deterministic_npr: false,
            prefiltered_environment: false,
        },
        Tier::Balanced,
        GiCandidateAvailability::HostProvided,
    );
    let mut extracted = ExtractedLightingInputs::default();
    extracted.surfaces = vec![LightingSurfaceInput::default()];
    // Slot zero is the reserved fallback row. The production identity and
    // GI paths require a published, executable material row instead.
    extracted.surface_material_indices = vec![1];
    extracted.gi_candidates = vec![Vec::new()];
    lighting
        .prepare(&plan, &extracted, 0, &runtime)
        .expect("lighting tables prepare");
    let target = RenderTarget::new(runtime.device(), extent);
    let queues = RenderQueues::new();
    let functions = DrawFunctions::new();
    let (material_bindings, material_snapshot, execution_snapshot, resources) =
        lighting_test_material_bindings(&runtime);
    lighting.set_composite_material_resources(Some(resources));
    let lighting_pass = lighting
        .target_pass(&plan, &target, &runtime, [0.0; 3], material_bindings, None)
        .expect("prepared lighting plan binds canonical material tables");
    let mut graph = crate::frame::target_graph(&target, &queues, &functions, Some(lighting_pass));
    graph.retain_external_owner(material_snapshot.external_owner());
    graph.retain_external_owner(execution_snapshot.external_owner());
    let stages = *graph
        .blackboard()
        .get::<crate::frame::FrameGraphStages>()
        .expect("lighting graph publishes stage accounting");
    stages.assert_contract();
    assert_eq!(stages.surface_identity_passes, 1);
    assert_eq!(stages.gi_recipes, 1);
    assert_eq!(stages.composite_passes, 1);
    assert_eq!(stages.lighting_dispatches, 3);
    let declared_passes = graph.pass_count();
    let capture = CapturingQueue::default();
    graph
        .execute(runtime.device(), &capture)
        .expect("the lighting graph records on the null backend")
        .release(runtime.device());

    let buffers = capture.take();
    // Two clear passes, not one: a single raster pass cannot carry the ten
    // logical GBuffer planes under the WebGPU minimum
    // `maxColorAttachmentBytesPerSample`, so the port splits them into the five
    // geometry planes (+ depth) and the five material planes. A direct graph
    // carries no shadow context, so no caster pass is declared here; a host
    // frame adds one per cascade layer instead.
    let render_labels = buffers
        .iter()
        .flat_map(|buffer| buffer.passes.iter())
        .filter_map(|pass| match pass {
            Pass::Render { descriptor, .. } => descriptor.label.clone(),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        render_labels,
        [
            "prism-render-app-clear-gbuffer-geometry",
            "prism-render-app-clear-gbuffer-material",
        ]
    );
    let compute_labels = buffers
        .into_iter()
        .flat_map(|buffer| buffer.passes)
        .filter_map(|pass| match pass {
            Pass::Compute { label, commands } => Some((label, commands)),
            _ => None,
        })
        .map(|(label, commands)| {
            let label = label.expect("lighting compute passes are labeled");
            // Assert the recorded command stream against the declaration
            // instead of a frozen length: the pipeline comes first, every bind
            // group is set once in ascending index order, and the dispatch
            // closes the pass. A pass that gains a group needs no edit here.
            assert!(matches!(
                commands.first(),
                Some(ComputeCommand::SetPipeline(_))
            ));
            let groups = commands
                .iter()
                .filter_map(|command| match command {
                    ComputeCommand::SetBindGroup { index, .. } => Some(*index),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert!(
                groups.windows(2).all(|pair| pair[0] < pair[1]),
                "{label} must declare its bind groups once in ascending order: {groups:?}"
            );
            let last = commands
                .last()
                .expect("a compute pass records at least its dispatch");
            assert!(matches!(last, ComputeCommand::Dispatch { .. }));
            assert_eq!(
                groups.len(),
                commands.len() - 2,
                "{label} records only its pipeline, bind groups and dispatch"
            );
            match label.as_str() {
                "prism-surface-identity-fallback" => {
                    assert_eq!(groups, [0], "identity reads one storage buffer");
                }
                "prism-lighting-gi-dispatch" => {
                    assert_eq!(groups, [0], "GI dispatch binds its single group");
                    assert!(matches!(
                        last,
                        ComputeCommand::Dispatch { x: 1, y: 1, z: 1 }
                    ));
                }
                "prism-lighting-composite-dispatch" => {
                    // Group 3 is the cascade-shadow group. It is declared
                    // unconditionally and binds a 1x1 fallback map with
                    // `cascade_count = 0` when no cascade is resident, so the
                    // composite always sees the same four-group layout.
                    assert_eq!(
                        groups,
                        [0, 1, 2, 3],
                        "composite: lighting, target, material, shadow"
                    );
                    assert!(matches!(
                        last,
                        ComputeCommand::Dispatch { x: 1, y: 1, z: 1 }
                    ));
                }
                "prism-lighting-light-cull" => {
                    // One group: params, light tables, the four GBuffer planes
                    // the tile bound reads, the tile list and its counter.
                    assert_eq!(groups, [0], "light cull binds its single group");
                    assert!(matches!(last, ComputeCommand::Dispatch { .. }));
                }
                other => panic!("unexpected lighting compute pass {other}"),
            }
            label
        })
        .collect::<Vec<_>>();
    // The direct graph is built without a native fabric frame, so the identity
    // pass resolves to its CPU fallback rather than the fabric producer.
    assert_eq!(
        compute_labels,
        [
            "prism-surface-identity-fallback",
            "prism-lighting-gi-dispatch",
            "prism-lighting-composite-dispatch",
        ]
    );
    assert_eq!(
        declared_passes,
        render_labels.len() + compute_labels.len(),
        "every declared pass must record exactly once"
    );
}

#[test]
fn frame_graph_records_optional_trace_between_scene_and_gi() {
    use crate::lighting::LightingTraceSceneInput;
    use crate::lighting_trace_gpu::{LightingTraceGpu, PackedTraceScene, TraceRay};
    use prism_render_architecture::lighting::contract::RecipeId;
    use prism_render_architecture::ray_scene::{
        Bvh, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };
    use prism_render_driver::{BufferDescriptor, BufferUsages, Pass};

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    let plan = LightingPlan {
        tier: Tier::Balanced,
        candidate_source: GiCandidateSource::SoftwareBvhGpu,
        recipes: vec![RecipeId::WorldRestir],
        partition: Default::default(),
        budget: FrameResourceBudget::default(),
        rejected: Vec::new(),
    };
    let mut extracted = ExtractedLightingInputs::default();
    extracted.surfaces = vec![LightingSurfaceInput::default()];
    extracted.surface_material_indices = vec![0];

    let triangle = Triangle::new([-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, -1.0], 0);
    let bvh = Bvh::build(&[triangle]);
    // A candidate-build trace requires a shadeable hit: the packed attribute
    // must carry the canonical material snapshot identity, not a geometry-only
    // one, or `validate_secondary_attributes` rejects it before any pass is
    // recorded.
    let packed_bvh = std::sync::Arc::new(
        prism_render_architecture::ray_scene::GpuBvhBuffers::from_bvh(&bvh)
            .with_hit_attributes(vec![RayHitAttributeRecord::new(
                RayHitIdentity::new(1, 0, 1).with_material_proof(1, 0, 1, [0; 5]),
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )])
            .expect("valid trace hit attributes"),
    );
    let scene = PackedTraceScene::from(&*packed_bvh);
    extracted.trace_scene = Some(LightingTraceSceneInput::new(
        packed_bvh,
        vec![1],
        LightingReceiverFootprints::Explicit(Arc::from([None])),
        1,
        0.001,
        10.0,
        std::sync::Arc::from([crate::LightingTriangleRadiance {
            primitive_id: 0,
            rgb: [1.0, 1.0, 1.0],
        }]),
        1,
    ));
    lighting
        .prepare(&plan, &extracted, 0, &runtime)
        .expect("lighting tables prepare");
    let rays = [TraceRay {
        origin: [0.0, 0.0, 0.0],
        t_min: 0.0,
        direction: [0.0, 0.0, -1.0],
        t_max: 10.0,
        direction_pdf: 1.0 / core::f32::consts::PI,
        selection_u01: 0.5,
        differentials: None,
    }];
    let output = runtime.device().create_buffer(&BufferDescriptor::new(
        crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    let mut trace = LightingTraceGpu::new(runtime.device_handle());
    let borrowed_scene = crate::lighting_trace_gpu::BorrowedPackedTraceScene::from(&scene);
    let lighting_pass = lighting.pass(&plan).expect("the GI recipe has a surface");
    let recorder = trace
        .prepare_graph(
            runtime.queue(),
            &borrowed_scene,
            &rays,
            output,
            crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES,
            Some(lighting_pass.gi_candidate_target()),
        )
        .expect("trace inputs prepare without submitting a command buffer");
    let target = RenderTarget::new(runtime.device(), extent);
    let queues = RenderQueues::new();
    let functions = DrawFunctions::new();
    let (material_bindings, material_snapshot, execution_snapshot, resources) =
        lighting_test_material_bindings(&runtime);
    lighting.set_composite_material_resources(Some(resources));

    // The no-trace path must use an admitted host producer; a software-BVH
    // plan cannot be recorded without its trace/candidate-build passes.
    let mut host_plan = plan.clone();
    host_plan.candidate_source = GiCandidateSource::HostProvided;
    extracted.gi_candidates = vec![Vec::new(); extracted.surfaces.len()];
    lighting
        .prepare(&host_plan, &extracted, 0, &runtime)
        .expect("host lighting tables prepare");
    let absent = crate::frame::target_graph(
        &target,
        &queues,
        &functions,
        lighting.target_pass(
            &host_plan,
            &target,
            &runtime,
            [0.0; 3],
            material_bindings,
            None,
        ),
    );
    assert_eq!(
        absent
            .blackboard()
            .get::<crate::frame::FrameGraphStages>()
            .unwrap()
            .trace_dispatches,
        0
    );
    absent
        .blackboard()
        .get::<crate::frame::FrameGraphStages>()
        .unwrap()
        .assert_contract();
    lighting
        .prepare(&plan, &extracted, 0, &runtime)
        .expect("trace lighting tables prepare");

    let graph = crate::frame::target_graph_with_trace(
        &target,
        &queues,
        &functions,
        Some(
            lighting
                .target_pass(&plan, &target, &runtime, [0.0; 3], material_bindings, None)
                .expect("trace lighting pass binds canonical material tables"),
        ),
        Some(recorder),
    );
    // The graph holds physical buffer ids, while these snapshots own the
    // completion-published material buffers for the submission lifetime.
    let mut graph = graph;
    graph.retain_external_owner(material_snapshot.external_owner());
    graph.retain_external_owner(execution_snapshot.external_owner());
    let stages = *graph
        .blackboard()
        .get::<crate::frame::FrameGraphStages>()
        .expect("trace-aware graph publishes stage receipt");
    stages.assert_contract();
    assert_eq!(stages.trace_dispatches, 1);
    assert_eq!(stages.candidate_build_dispatches, 1);
    assert_eq!(stages.gi_recipes, 1);

    let capture = CapturingQueue::default();
    graph
        .execute(runtime.device(), &capture)
        .expect("trace and GI compose on the null graph")
        .release(runtime.device());
    let labels = capture
        .take()
        .into_iter()
        .flat_map(|buffer| buffer.passes)
        .filter_map(|pass| match pass {
            Pass::Render { descriptor, .. } => descriptor.label,
            Pass::Compute { label, .. } => label,
            _ => None,
        })
        .collect::<Vec<_>>();
    // Two clears: the ten GBuffer planes are split into the five geometry
    // planes (+ depth) and the five material planes to stay under the WebGPU
    // minimum `maxColorAttachmentBytesPerSample`, so one clear cannot cover
    // them. Identity is the CPU fallback because this graph is built without a
    // native fabric frame, which is the only producer of the fabric identity
    // pass.
    assert_eq!(
        labels,
        [
            "prism-render-app-clear-gbuffer-geometry",
            "prism-render-app-clear-gbuffer-material",
            "prism-surface-identity-fallback",
            "prism-lighting-trace-dispatch",
            "prism-lighting-gi-candidate-build",
            "prism-lighting-gi-dispatch",
            "prism-lighting-composite-dispatch",
        ]
    );
}

#[test]
fn physical_gpu_offscreen_host_graph_traces_builds_gi_and_composites() {
    use crate::lighting::{LightingTraceSceneInput, LightingTriangleRadiance};
    use crate::lighting_trace_gpu::{
        build_gi_candidates_reference, trace_reference, BorrowedPackedTraceScene, LightingTraceGpu,
        PackedTraceScene, TraceRay,
    };
    use prism_render_architecture::lighting::contract::BudgetCompiler;
    use prism_render_architecture::ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };
    use prism_render_driver::{BufferDescriptor, BufferUsages, DeviceType};
    use prism_render_driver_wgpu::WgpuInstance;

    const FRAME_INDEX: u64 = 19;
    const SURFACE_ID: u64 = 0xA11CE;
    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but physical GPU runtime creation failed: {error}"
            );
            eprintln!("SKIPPED physical host GI graph: {error}");
            return;
        }
    };
    if !matches!(
        runtime.adapter_info().device_type,
        DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        eprintln!(
            "SKIPPED physical host GI graph: adapter is {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        return;
    }

    let triangle = Triangle::new([-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, -1.0], 73);
    let mut material_registry = lighting_test_material_registry();
    let material_record = material_registry
        .record_at(1)
        .expect("lighting fixture publishes the scene material");
    let material_identity = RayHitIdentity::new(11, 73, material_record.handle.generation)
        .with_material_proof(
            material_record.handle.index,
            material_record.revision,
            material_registry.snapshot().epoch,
            material_registry
                .execution_binding_at(material_record.handle.index)
                .expect("lighting fixture installs execution proof")
                .to_words(),
        );
    let bvh = Arc::new(
        GpuBvhBuffers::from_bvh(&Bvh::build(&[triangle]))
            .with_hit_attributes(vec![RayHitAttributeRecord::new(
                material_identity,
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )])
            .expect("valid secondary shading attributes"),
    );
    let packed_scene = PackedTraceScene::from(&*bvh);
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, -1.0],
        albedo: [0.8, 0.5, 0.25],
        ambient: [0.0; 3],
    };
    // The primitive id is deliberately explicit: the per-triangle radiance
    // contract must resolve the packed BVH primitive rather than rely on an
    // accidental vector-index == primitive-id assumption.
    let radiance = vec![LightingTriangleRadiance {
        primitive_id: 73,
        rgb: [4.0, 2.0, 1.0],
    }];
    let trace_scene = LightingTraceSceneInput::new(
        bvh.clone(),
        vec![SURFACE_ID],
        LightingReceiverFootprints::Explicit(Arc::from([None])),
        1,
        0.001,
        10.0,
        Arc::from(radiance.clone()),
        1,
    );
    let rays = [TraceRay {
        origin: surface.position,
        t_min: trace_scene.ray_epsilon,
        direction: [0.0, 0.0, -1.0],
        t_max: trace_scene.ray_tmax,
        direction_pdf: 1.0 / core::f32::consts::PI,
        selection_u01: 0.5,
        differentials: None,
    }];
    let mut extracted = ExtractedLightingInputs::default();
    extracted.surfaces = vec![surface];
    extracted.surface_material_indices = vec![0];
    extracted.trace_scene = Some(trace_scene);
    let availability = extracted.candidate_availability(runtime.device().capabilities());
    assert_eq!(availability, GiCandidateAvailability::SoftwareBvhGpu);
    let config = RenderAppConfig::new(extent);
    let plan = BudgetCompiler::compile(
        extracted.stats,
        config.lighting_budget,
        config.lighting_caps,
        config.lighting_tier,
        availability,
    );
    assert_eq!(plan.candidate_source, GiCandidateSource::SoftwareBvhGpu);
    assert!(plan.recipes.contains(&RecipeId::WorldRestir));
    assert!(plan.recipes.contains(&RecipeId::SpecializedDeterministic));

    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    lighting
        .prepare(&plan, &extracted, FRAME_INDEX, &runtime)
        .expect("lighting tables prepare");
    let target = RenderTarget::new(runtime.device(), extent);
    let device = runtime.device_handle();
    let mut material_buffers =
        MaterialParameterBuffers::new_owned(device.clone(), 2, 1, 1, BufferUsages::NONE);
    let dirty = material_registry.take_dirty();
    material_buffers.sync_registry(runtime.device(), runtime.queue(), &material_registry, dirty);
    let mut execution_buffers = crate::material::NativeExecutionTableBuffers::new();
    execution_buffers
        .sync_registry(device, runtime.queue(), &material_registry)
        .expect("canonical execution-table upload is available");
    assert!(runtime.wait_idle(), "material snapshots publish on GPU");
    let material_snapshot = material_buffers
        .snapshot()
        .expect("material allocation snapshot");
    let execution_snapshot = execution_buffers.snapshot().expect("execution snapshot");
    let material_bindings = crate::lighting_gpu::LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: material_snapshot.execution_table_version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    lighting.set_composite_material_resources(Some(test_composite_material_resources(
        &runtime,
        &material_snapshot,
        &execution_snapshot,
    )));
    let lighting_pass = lighting
        .target_pass(&plan, &target, &runtime, [0.0; 3], material_bindings, None)
        .expect("GI surface admits its target-aware recipe");
    // The host output buffer holds one hit record per ray, plus the GI feedback
    // tail when the evaluator publishes feedback (`HIT_WORDS + 12` words per
    // ray). A 32-word placeholder cannot hold even a single ray's record, so
    // size it the way the production slot does.
    let hit_output_bytes = crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES;
    let hit_output = runtime.device().create_buffer(&BufferDescriptor::new(
        hit_output_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    ));
    let mut trace = LightingTraceGpu::new(runtime.device_handle());
    let recorder = trace
        .prepare_graph(
            runtime.queue(),
            &BorrowedPackedTraceScene::from(&packed_scene),
            &rays,
            hit_output,
            hit_output_bytes,
            Some(lighting_pass.gi_candidate_target()),
        )
        .expect("valid scene, rays, radiance table, and GI targets prepare");

    // This is the same target_graph_with_trace constructor used by the
    // offscreen/window host composition path, not an independently assembled
    // trace/candidate/GI graph.
    let queues = RenderQueues::new();
    let functions = DrawFunctions::new();
    let mut graph = crate::frame::target_graph_with_trace(
        &target,
        &queues,
        &functions,
        Some(lighting_pass),
        Some(recorder),
    );
    graph.retain_external_owner(material_snapshot.external_owner());
    graph.retain_external_owner(execution_snapshot.external_owner());
    let stages = *graph
        .blackboard()
        .get::<crate::frame::FrameGraphStages>()
        .expect("host frame graph publishes its stage receipt");
    stages.assert_contract();
    assert_eq!(stages.trace_dispatches, 1);
    assert_eq!(stages.candidate_build_dispatches, 1);
    assert_eq!(stages.gi_recipes, 1);
    assert_eq!(stages.direct_recipes, 1);
    assert_eq!(stages.composite_passes, 1);
    assert_eq!(
        graph.pass_count(),
        7,
        "host graph includes clear, trace, candidate, direct lighting, GI, and composite stages"
    );
    let recorded = graph
        .execute(runtime.device(), runtime.queue())
        .expect("offscreen host graph submits on the physical GPU");
    assert!(runtime.wait_idle(), "host graph GPU work completes");
    drop(recorded);

    let cpu_hits = trace_reference(&packed_scene, &rays).expect("valid CPU trace oracle");
    assert_eq!(cpu_hits.len(), 1);
    assert!(cpu_hits[0].hit, "fixture ray must hit the packed triangle");
    let outgoing_rgb = radiance.iter().map(|entry| entry.rgb).collect::<Vec<_>>();
    let cpu_candidates = build_gi_candidates_reference(
        &packed_scene,
        &rays,
        &cpu_hits,
        &[surface],
        &[SURFACE_ID],
        FRAME_INDEX,
        &outgoing_rgb,
    )
    .expect("CPU candidate oracle accepts the same authored inputs");
    let expected_gi = evaluate_deterministic_gi(surface, &cpu_candidates[0]);

    let gi = runtime
        .queue()
        .read_buffer(
            lighting.gi_output_buffer(),
            crate::lighting_gpu::OUTPUT_BYTES,
        )
        .expect("host graph GI output readback must complete")
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("f32-sized output")))
        .collect::<Vec<_>>();
    for channel in 0..3 {
        assert!(
            (gi[channel] - expected_gi[channel]).abs() <= 2.0e-4,
            "host graph GI channel {channel}: GPU {} != CPU {}",
            gi[channel],
            expected_gi[channel]
        );
    }

    // This fixture has no raster draw queue, so the same-frame graph composite
    // must preserve the cleared-coverage result. Do not inject a synthetic
    // GBuffer pixel and dispatch a second composite: that would not prove
    // scene -> trace -> GI -> composite parity.
    let hdr = runtime
        .queue()
        .read_texture_rgba16f(target.texture(), extent.width, extent.height)
        .expect("host graph HDR readback must complete");
    assert_eq!(hdr.len(), (extent.width * extent.height) as usize);
    assert!(expected_gi.iter().any(|channel| *channel > 0.0));
    assert!(
        hdr.iter().all(|pixel| *pixel == [0.0; 4]),
        "a host graph with no raster coverage composites cleared pixels"
    );
}

/// The GI lane must *lose* the hit point's direct light, not merely be able to
/// bind a comparison sampler.
///
/// One point light sits on the hit normal's axis, a caster plane is baked into
/// the exact cube face that light owns, and the frame publishes that light's
/// shadow block. Two claims follow, and a sampler-level test can make neither:
///
/// 1. with the caster in the atlas the hit's one-bounce response — and with it
///    `gi_output_buffer()` — falls far below the frame whose atlas holds no
///    caster, because the only light that reached the hit is fully hidden;
/// 2. the same shadow block over a cleared atlas is **bit-identical** to the
///    frame that publishes no shadow block at all, so an unoccluded frame pays
///    nothing and loses nothing.
///
/// The graph is the production `target_graph_with_trace` host graph, so the
/// material evaluator, candidate build, GI recipe, and composite all run in one
/// submission. The atlas is written the way a caster pass writes it (a
/// depth-attachment clear; depth formats reject `write_texture`), with the
/// depth mapping the caster publishes (`point_hardware_depth`) on the face the
/// shader's own face selection picks for this geometry.
#[test]
fn physical_gpu_gi_hit_point_loses_its_punctual_light_to_the_frame_shadow_atlas() {
    use crate::lighting::{
        LightingPunctualInput, LightingTraceSceneInput, LightingTriangleRadiance,
    };
    use crate::lighting_trace_gpu::{
        BorrowedPackedTraceScene, LightingTraceGpu, NativeGiMaterialEvaluatorInput,
        PackedTraceScene, TraceRay,
    };
    use crate::shadow::{ShadowFramePlan, ShadowFramePolicy, ShadowPointLight, ShadowSpotLight};
    use prism_render_architecture::lighting::contract::BudgetCompiler;
    use prism_render_architecture::lighting::shadow_point::{point_hardware_depth, CubeFace};
    use prism_render_architecture::lighting::LightSceneHandle;
    use prism_render_architecture::ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };
    use prism_render_driver::{
        BufferDescriptor, BufferUsages, DeviceType, RenderDevice, RenderQueue,
    };
    use prism_render_driver_wgpu::WgpuInstance;

    use prism_render_driver as rhi;

    const FRAME_INDEX: u64 = 23;
    const SURFACE_ID: u64 = 0x5A11CE;
    /// Atlas edge. The projection is resolution independent, and the fixture
    /// clears whole layers, so a small atlas exercises the same
    /// depth/array/comparison path for a fraction of the memory.
    const ATLAS_EDGE: u32 = 64;
    /// Distance from the emitter to the caster plane along the cube's -Z axis.
    const CASTER_DISTANCE: f32 = 2.0;
    /// Distance from the emitter to the hit point along the same axis.
    const HIT_DISTANCE: f32 = 4.0;
    /// The light sits this far up the hit normal, which is +Z.
    const EMITTER_HEIGHT: f32 = 3.0;

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but physical GPU runtime creation failed: {error}"
            );
            eprintln!("SKIPPED physical host GI shadow graph: {error}");
            return;
        }
    };
    if !matches!(
        runtime.adapter_info().device_type,
        DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        eprintln!(
            "SKIPPED physical host GI shadow graph: adapter is {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        return;
    }

    let triangle = Triangle::new([-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, -1.0], 73);
    let mut material_registry = lighting_test_material_registry();
    let material_record = material_registry
        .record_at(1)
        .expect("lighting fixture publishes the scene material");
    let material_identity = RayHitIdentity::new(11, 73, material_record.handle.generation)
        .with_material_proof(
            material_record.handle.index,
            material_record.revision,
            material_registry.snapshot().epoch,
            material_registry
                .execution_binding_at(material_record.handle.index)
                .expect("lighting fixture installs execution proof")
                .to_words(),
        );
    // The hit point's shading normal is the authored +Z: the ray runs down -Z
    // into the triangle, so `N·L` towards an emitter above the hit point is 1.
    let bvh = Arc::new(
        GpuBvhBuffers::from_bvh(&Bvh::build(&[triangle]))
            .with_hit_attributes(vec![RayHitAttributeRecord::new(
                material_identity,
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )])
            .expect("valid secondary shading attributes"),
    );
    let packed_scene = PackedTraceScene::from(&*bvh);
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, -1.0],
        albedo: [0.8, 0.5, 0.25],
        ambient: [0.0; 3],
    };
    let radiance = vec![LightingTriangleRadiance {
        primitive_id: 73,
        rgb: [4.0, 2.0, 1.0],
    }];
    let trace_scene = LightingTraceSceneInput::new(
        bvh.clone(),
        vec![SURFACE_ID],
        LightingReceiverFootprints::Explicit(Arc::from([None])),
        1,
        0.001,
        10.0,
        Arc::from(radiance.clone()),
        1,
    );
    let rays = [TraceRay {
        origin: surface.position,
        t_min: trace_scene.ray_epsilon,
        direction: [0.0, 0.0, -1.0],
        t_max: trace_scene.ray_tmax,
        direction_pdf: 1.0 / core::f32::consts::PI,
        selection_u01: 0.5,
        differentials: None,
    }];
    // A single point light four units up the hit normal: an unbounded-range,
    // cone-free emitter whose only shadowed path is the point cube.
    let emitter = [0.0, 0.0, EMITTER_HEIGHT];
    let emitter_range = 10.0;
    let punctual = LightingPunctualInput {
        position: emitter,
        range: emitter_range,
        intensity: [1.0, 1.0, 1.0],
        spot_scale: 0.0,
        direction: [0.0, 0.0, -1.0],
        spot_offset: 1.0,
        visibility: 1.0,
        ..LightingPunctualInput::default()
    };
    let mut extracted = ExtractedLightingInputs::default();
    extracted.surfaces = vec![surface];
    extracted.surface_material_indices = vec![0];
    extracted.punctuals = vec![punctual];
    // Stable-slot reconciliation keys the punctual table by scene handle, so the
    // identity list has to cover the payload list even though this fixture never
    // resolves a handle back into a light scene.
    extracted.punctual_handles = vec![LightSceneHandle::new(10, 1)];
    extracted.trace_scene = Some(trace_scene);
    let availability = extracted.candidate_availability(runtime.device().capabilities());
    assert_eq!(availability, GiCandidateAvailability::SoftwareBvhGpu);
    let config = RenderAppConfig::new(extent);
    let plan = BudgetCompiler::compile(
        extracted.stats,
        config.lighting_budget,
        config.lighting_caps,
        config.lighting_tier,
        availability,
    );
    assert!(plan.recipes.contains(&RecipeId::WorldRestir));
    assert!(plan.recipes.contains(&RecipeId::SpecializedDeterministic));

    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    lighting
        .prepare(&plan, &extracted, FRAME_INDEX, &runtime)
        .expect("lighting tables prepare");
    let target = RenderTarget::new(runtime.device(), extent);
    let device_handle = runtime.device_handle();
    let mut material_buffers =
        MaterialParameterBuffers::new_owned(device_handle.clone(), 2, 1, 1, BufferUsages::NONE);
    let dirty = material_registry.take_dirty();
    material_buffers.sync_registry(runtime.device(), runtime.queue(), &material_registry, dirty);
    let mut execution_buffers = crate::material::NativeExecutionTableBuffers::new();
    execution_buffers
        .sync_registry(device_handle.clone(), runtime.queue(), &material_registry)
        .expect("canonical execution-table upload is available");
    assert!(runtime.wait_idle(), "material snapshots publish on GPU");
    let material_snapshot = material_buffers
        .snapshot()
        .expect("material allocation snapshot");
    let execution_snapshot = execution_buffers.snapshot().expect("execution snapshot");
    let material_bindings = crate::lighting_gpu::LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: material_snapshot.execution_table_version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    lighting.set_composite_material_resources(Some(test_composite_material_resources(
        &runtime,
        &material_snapshot,
        &execution_snapshot,
    )));

    // The shadow planner is fed the same punctual table the composite consumes:
    // one point light owns a cube at slot 0, and the spot band holds an inactive
    // place-holder so no later light's index shifts.
    let spots = [ShadowSpotLight::inactive()];
    let points = [ShadowPointLight::new(
        prism_math::Vec3::new(emitter[0], emitter[1], emitter[2]),
        emitter_range,
        1.0,
    )];
    let shadow_plan: ShadowFramePlan = ShadowFramePolicy::default().plan_with_punctuals(
        prism_math::Vec3::ZERO,
        &[],
        &spots,
        &[],
        &points,
    );
    assert!(
        shadow_plan.is_active(),
        "the fitted point light must publish a shadow block"
    );
    let slot = shadow_plan.uniforms.points[0];
    assert_eq!(slot.light_index, 0, "slot 0 shadows punctual row 0");
    assert!(slot.enabled > 0.5, "the cube was fitted this frame");
    // The hit point lies on the light's -Z axis, so the shader's own face
    // selection (largest |axis| of the light-to-point vector, positive first)
    // picks NegativeZ. The caster covers exactly that face.
    let face = CubeFace::NegativeZ;
    let caster_layer = slot.layer_base + face.index() as u32;
    assert!(shadow_plan.layer_count > caster_layer);
    let caster_depth = point_hardware_depth(CASTER_DISTANCE, slot.far);
    let hit_depth = point_hardware_depth(HIT_DISTANCE, slot.far);
    assert!(
        caster_depth < hit_depth,
        "the caster {caster_depth} must stand in front of the hit point {hit_depth}"
    );

    let device = runtime.device();
    let queue = runtime.queue();
    // A depth atlas cannot be uploaded (`write_texture` rejects depth formats),
    // so it is established the way the caster pass establishes it: a clear of
    // the whole array to the far value, then a clear of the one occupied face
    // to the caster plane's depth.
    let bake_atlas = |caster: Option<(u32, f32)>| -> (rhi::TextureId, rhi::TextureViewId) {
        let texture = device.create_texture(&rhi::TextureDescriptor {
            label: Some("gi-hit-shadow-atlas".into()),
            size: Extent3d {
                width: ATLAS_EDGE,
                height: ATLAS_EDGE,
                depth_or_array_layers: shadow_plan.layer_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Depth32Float,
            usage: rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::RENDER_ATTACHMENT,
        });
        let array_view = device.create_texture_view(
            texture,
            &rhi::TextureViewDescriptor {
                label: Some("gi-hit-shadow-atlas-array".into()),
                dimension: rhi::TextureViewDimension::D2Array,
                ..rhi::TextureViewDescriptor::default()
            },
        );
        // A depth attachment cannot span an array (that needs MULTIVIEW), so
        // every layer is cleared through its own single-layer view — the same
        // shape the caster pass records, one pass per cube face.
        let mut encoder = rhi::CommandEncoder::new();
        for layer in 0..shadow_plan.layer_count {
            let clear = match caster {
                Some((caster_layer, depth)) if caster_layer == layer => depth,
                _ => 1.0,
            };
            let layer_view = device.create_texture_view(
                texture,
                &rhi::TextureViewDescriptor {
                    label: Some("gi-hit-shadow-atlas-layer".into()),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..rhi::TextureViewDescriptor::default()
                },
            );
            encoder.push_render_pass(
                rhi::RenderPassDescriptor {
                    label: Some("gi-hit-shadow-atlas-layer".into()),
                    color_attachments: Vec::new(),
                    depth_stencil_attachment: Some(rhi::DepthStencilAttachment {
                        view: layer_view,
                        depth: Some(rhi::DepthOperations {
                            load: rhi::DepthLoadOp::Clear(clear),
                            store: rhi::StoreOp::Store,
                        }),
                        stencil: None,
                    }),
                },
                Vec::new(),
            );
        }
        queue.submit(&[encoder.finish()]);
        (texture, array_view)
    };
    let (_caster_atlas, caster_view) = bake_atlas(Some((caster_layer, caster_depth)));
    let (_empty_atlas, empty_view) = bake_atlas(None);
    assert!(runtime.wait_idle(), "the fixture atlases clear on GPU");
    // `LessEqual` is the comparison the composite's own sampler performs.
    let comparison = device.create_sampler(&rhi::SamplerDescriptor {
        compare: Some(rhi::CompareFunction::LessEqual),
        ..rhi::SamplerDescriptor::default()
    });

    let owner = Arc::new(
        crate::material::MaterialFrameSnapshotBundle::new(
            material_snapshot.clone(),
            execution_snapshot.clone(),
        )
        .expect("coherent material frame"),
    );
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum ShadowState {
        NoBlock,
        Caster,
        ClearedCaster,
    }
    // The evaluator's ABI requires the native lobe budget block, even though
    // this fixture never spends from it.
    let lobe_budget = device.create_buffer(&BufferDescriptor::new(
        32,
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    ));
    runtime
        .queue()
        .write_buffer(lobe_budget, 0, bytemuck::cast_slice(&[0u32; 8]));
    let mut readings = Vec::new();
    for state in [
        ShadowState::NoBlock,
        ShadowState::Caster,
        ShadowState::ClearedCaster,
    ] {
        let mut evaluator = NativeGiMaterialEvaluatorInput::from_material_bundle(&owner)
            .with_scene_lighting(&extracted)
            .with_lobe_sample_budget(lobe_budget);
        match state {
            ShadowState::NoBlock => {}
            ShadowState::Caster => {
                evaluator = evaluator
                    .with_frame_shadow(shadow_plan)
                    .with_shadow_atlas(caster_view, comparison);
            }
            ShadowState::ClearedCaster => {
                evaluator = evaluator
                    .with_frame_shadow(shadow_plan)
                    .with_shadow_atlas(empty_view, comparison);
            }
        }
        let lighting_pass = lighting
            .target_pass(&plan, &target, &runtime, [0.0; 3], material_bindings, None)
            .expect("GI surface admits its target-aware recipe");
        let hit_output = device.create_buffer(&BufferDescriptor::new(
            crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut trace = LightingTraceGpu::new(device_handle.clone());
        let recorder = trace
            .prepare_graph_with_material_evaluator(
                runtime.queue(),
                &BorrowedPackedTraceScene::from(&packed_scene),
                &rays,
                hit_output,
                crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES,
                Some(lighting_pass.gi_candidate_target()),
                Some(evaluator),
                None,
            )
            .expect("material evaluator, shadow atlas, and GI targets prepare");
        let queues = RenderQueues::new();
        let functions = DrawFunctions::new();
        let mut graph = crate::frame::target_graph_with_trace(
            &target,
            &queues,
            &functions,
            Some(lighting_pass),
            Some(recorder),
        );
        graph.retain_external_owner(material_snapshot.external_owner());
        graph.retain_external_owner(execution_snapshot.external_owner());
        let stages = *graph
            .blackboard()
            .get::<crate::frame::FrameGraphStages>()
            .expect("host frame graph publishes its stage receipt");
        stages.assert_contract();
        assert_eq!(stages.trace_dispatches, 1);
        assert_eq!(stages.gi_recipes, 1);
        let recorded = graph
            .execute(runtime.device(), runtime.queue())
            .expect("offscreen host graph submits on the physical GPU");
        assert!(runtime.wait_idle(), "host graph GPU work completes");
        drop(recorded);
        let gi = runtime
            .queue()
            .read_buffer(
                lighting.gi_output_buffer(),
                crate::lighting_gpu::OUTPUT_BYTES,
            )
            .expect("host graph GI output readback must complete")
            .chunks_exact(4)
            .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("f32-sized output")))
            .collect::<Vec<_>>();
        readings.push((state, gi));
    }

    let baseline = &readings[0].1;
    let shadowed = &readings[1].1;
    let cleared = &readings[2].1;
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    let digest = |values: &[f32]| {
        values
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |accumulator, value| {
                (accumulator ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
            })
    };
    eprintln!(
        "GI lane (frame shadow atlas): unshadowed {:?} digest {:#018x}, caster {:?} digest {:#018x}, cleared {:?} digest {:#018x}",
        &baseline[..4],
        digest(baseline),
        &shadowed[..4],
        digest(shadowed),
        &cleared[..4],
        digest(cleared),
    );

    assert!(
        baseline.iter().any(|channel| *channel > 0.0),
        "the unshadowed frame must carry the emitter's light: {baseline:?}"
    );
    // The drop has to be decisive: one fully hidden light, not a partial
    // self-shadowing term. The 1e-4 relative tolerance the Metal fast-math path
    // needs is three orders looser than this bound.
    for channel in 0..3 {
        let lit = baseline[channel];
        let dark = shadowed[channel];
        assert!(
            lit > 1.0e-6,
            "channel {channel}: the unshadowed frame must carry a measurable signal, got {lit}"
        );
        assert!(
            dark < lit * 1.0e-3,
            "channel {channel}: a caster between the emitter and the hit point must darken the GI lane \
             (lit {lit}, shadowed {dark})"
        );
        assert!(
            dark >= 0.0,
            "channel {channel}: radiance cannot go negative"
        );
    }
    // Clearing the caster face is the same frame the code produced before the
    // block existed: bit-for-bit, not merely within tolerance.
    assert_eq!(
        bits(cleared),
        bits(baseline),
        "an unoccluded frame must reproduce the no-shadow-block frame bit for bit \
         (cleared {cleared:?}, baseline {baseline:?})"
    );
}

#[test]
fn offscreen_frame_graph_runs_shared_display_transform_before_terminal_output() {
    use prism_render_architecture::lighting::ocio::{
        OcioDisplayGamut, OcioToneMapping, OcioTransferFunction,
    };
    use prism_render_driver::Pass;

    let extent = Extent3d::new_2d(8, 4);
    let mut runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let target = RenderTarget::new(runtime.device(), extent);
    let config = prism_render_architecture::lighting::ocio::OcioConfig {
        tone_mapping: OcioToneMapping::Aces,
        display_gamut: OcioDisplayGamut::DisplayP3,
        transfer_function: OcioTransferFunction::Gamma22,
        ..Default::default()
    };
    let mut transform = crate::display_transform_gpu::OffscreenDisplayTransform::new(config);
    transform
        .ensure(
            runtime.device_handle(),
            target.view(),
            extent,
            runtime.device_generation(),
        )
        .expect("the display transform resources are prepared");
    let graph = crate::frame::target_graph_with_display_transform(
        &target,
        &RenderQueues::new(),
        &DrawFunctions::new(),
        None,
        &transform,
        runtime.queue(),
    )
    .expect("the configured transform appends to the host graph");
    let stages = *graph
        .blackboard()
        .get::<crate::frame::FrameGraphStages>()
        .expect("the host frame graph publishes its stages");
    stages.assert_contract();
    assert!(transform.output_texture().is_some());
    let capture = CapturingQueue::default();
    graph
        .execute(runtime.device(), &capture)
        .expect("the offscreen transform graph records on the null backend")
        .release(runtime.device());
    let labels = capture
        .take()
        .into_iter()
        .flat_map(|buffer| buffer.passes)
        .filter_map(|pass| match pass {
            Pass::Compute { label, .. } => label,
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(labels, ["ocio-display-transform"]);
}

#[test]
fn lighting_graph_skips_direct_when_only_world_restir_is_admitted() {
    use prism_render_architecture::lighting::contract::RecipeId;
    use prism_render_driver::Pass;

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    let plan = LightingPlan {
        tier: Tier::Balanced,
        candidate_source: GiCandidateSource::HostProvided,
        recipes: vec![RecipeId::WorldRestir],
        partition: Default::default(),
        budget: FrameResourceBudget::default(),
        rejected: Vec::new(),
    };
    let mut extracted = ExtractedLightingInputs::default();
    extracted.surfaces = vec![LightingSurfaceInput::default()];
    extracted.surface_material_indices = vec![0];
    extracted.gi_candidates = vec![Vec::new()];
    lighting
        .prepare(&plan, &extracted, 0, &runtime)
        .expect("lighting tables prepare");

    let target = RenderTarget::new(runtime.device(), extent);
    let (material_bindings, material_snapshot, execution_snapshot, resources) =
        lighting_test_material_bindings(&runtime);
    lighting.set_composite_material_resources(Some(resources));
    let lighting_pass = lighting
        .target_pass(&plan, &target, &runtime, [0.0; 3], material_bindings, None)
        .expect("GI-only lighting pass binds canonical material tables");
    let mut graph = crate::frame::target_graph(
        &target,
        &RenderQueues::new(),
        &DrawFunctions::new(),
        Some(lighting_pass),
    );
    graph.retain_external_owner(material_snapshot.external_owner());
    graph.retain_external_owner(execution_snapshot.external_owner());
    let capture = CapturingQueue::default();
    graph
        .execute(runtime.device(), &capture)
        .expect("the GI-only lighting graph records on the null backend")
        .release(runtime.device());
    let labels = capture
        .take()
        .into_iter()
        .flat_map(|buffer| buffer.passes)
        .filter_map(|pass| match pass {
            Pass::Compute { label, .. } => label,
            _ => None,
        })
        .collect::<Vec<_>>();
    // No fabric frame backs this graph, so identity resolves to the CPU
    // fallback producer.
    assert_eq!(
        labels,
        [
            "prism-surface-identity-fallback",
            "prism-lighting-gi-dispatch",
            "prism-lighting-composite-dispatch",
        ]
    );
}

#[test]
fn lighting_graph_has_no_compute_pass_without_an_admitted_backend() {
    use prism_render_driver::Pass;

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    let plan = LightingPlan {
        tier: Tier::Balanced,
        candidate_source: GiCandidateSource::Disabled,
        recipes: Vec::new(),
        partition: Default::default(),
        budget: FrameResourceBudget::default(),
        rejected: Vec::new(),
    };
    lighting
        .prepare(&plan, &ExtractedLightingInputs::default(), 0, &runtime)
        .expect("lighting tables prepare");

    let target = RenderTarget::new(runtime.device(), extent);
    let graph = crate::frame::target_graph(
        &target,
        &RenderQueues::new(),
        &DrawFunctions::new(),
        lighting.target_pass(
            &plan,
            &target,
            &runtime,
            [0.0; 3],
            LightingCompositeMaterialBuffers::default(),
            None,
        ),
    );
    let capture = CapturingQueue::default();
    graph
        .execute(runtime.device(), &capture)
        .expect("the graph without lighting records on the null backend")
        .release(runtime.device());
    assert!(!capture
        .take()
        .into_iter()
        .flat_map(|buffer| buffer.passes)
        .any(|pass| matches!(pass, Pass::Compute { .. })));
}

#[test]
fn lighting_empty_surface_batch_clears_outputs_without_dispatching() {
    use prism_render_architecture::lighting::contract::RecipeId;
    use prism_render_driver::Pass;

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = RenderRuntime::headless(NullInstance::new(), extent)
        .expect("the null runtime always comes up");
    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    let plan = LightingPlan {
        tier: Tier::Balanced,
        candidate_source: GiCandidateSource::HostProvided,
        recipes: vec![RecipeId::SpecializedDeterministic, RecipeId::WorldRestir],
        partition: Default::default(),
        budget: FrameResourceBudget::default(),
        rejected: Vec::new(),
    };
    let extracted = ExtractedLightingInputs::default();
    lighting
        .prepare(&plan, &extracted, 0, &runtime)
        .expect("lighting tables prepare");
    assert!(
        lighting.pass(&plan).is_some(),
        "empty batches still need the native response/composite pass"
    );

    let target = RenderTarget::new(runtime.device(), extent);
    let graph = crate::frame::target_graph(
        &target,
        &RenderQueues::new(),
        &DrawFunctions::new(),
        lighting.target_pass(
            &plan,
            &target,
            &runtime,
            [0.0; 3],
            LightingCompositeMaterialBuffers::default(),
            None,
        ),
    );
    let capture = CapturingQueue::default();
    graph
        .execute(runtime.device(), &capture)
        .expect("the empty-batch graph records")
        .release(runtime.device());
    assert!(!capture
        .take()
        .into_iter()
        .flat_map(|buffer| buffer.passes)
        .any(|pass| matches!(pass, Pass::Compute { .. })));
}

/// `mesh_bin_draw` records a GPU-driven bin draw: bind the pipeline and
/// geometry, then issue one multi-draw over the item's indirect argument range.
#[test]
fn mesh_bin_draw_records_a_multi_draw() {
    use prism_render_driver::{
        BufferState, BufferUsages, CommandBuffer, IndexFormat, Pass, RenderCommand,
    };
    use prism_render_graph::{
        BufferDesc, ImportedBuffer, ImportedTexture, PassFlags, RenderGraph, TextureDesc,
    };

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, _queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");

    let vertices = null_vertex_buffer(&device);
    let args_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("bin-args".into()),
        size: 64,
        usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let indices = device.create_buffer(&BufferDescriptor {
        label: Some("bin-indices".into()),
        size: 64,
        usage: BufferUsages::INDEX,
        mapped_at_creation: false,
    });
    let target = device.create_texture(&TextureDescriptor::new_2d(
        Extent3d::new_2d(4, 4),
        TextureFormat::Rgba8Unorm,
        TextureUsages::RENDER_ATTACHMENT,
    ));
    let view = device.create_texture_view(target, &Default::default());
    let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
        "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
    ));
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("bin-mesh".into()),
        layout: None,
        vertex: VertexState {
            module,
            entry_point: "vs".into(),
            buffers: vec![],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: None,
    });

    let mut functions = DrawFunctions::new();
    let draw = functions.register(crate::mesh_bin_draw);

    let mut graph = RenderGraph::new(Extent3d::new_2d(4, 4));
    let target = graph.import_texture(
        "target",
        TextureDesc::color(TextureFormat::Rgba8Unorm),
        ImportedTexture {
            texture: target,
            default_view: view,
            entry_state: prism_render_driver::TextureState::initial(),
            exit_state: prism_render_driver::TextureState::copy_src(),
            mip_levels: 1,
            array_layers: 1,
        },
    );
    let args = graph.import_buffer(
        "bin-args",
        BufferDesc::new(64, BufferUsages::INDIRECT),
        ImportedBuffer {
            buffer: args_buffer,
            entry_state: BufferState::initial(),
        },
    );

    let mut queues = RenderQueues::new();
    queues.push(
        RenderPhase::Opaque,
        PhaseItem {
            pipeline,
            draw,
            geometry: GenerationalHandle::new(1, 1),
            vertices: vec![vertices],
            vertex_sizes: vec![64],
            indices: Some((indices, IndexFormat::Uint16)),
            index_size: Some(64),
            first: 0,
            count: 0,
            base_vertex: 0,
            indirect: Some(crate::IndirectArgs {
                args,
                offset: 0,
                count: 1,
                stride: prism_render_driver::DRAW_INDEXED_INDIRECT_ARGS_SIZE,
            }),
            lod_level: 0,
            material: GenerationalHandle::new(2, 1),
            scene: GenerationalHandle::new(3, 1),
            order: 0,
        },
    );

    graph.add_raster_pass("bin-draw", PassFlags::SIDE_EFFECT, move |builder| {
        let _ = builder.color_attachment(target);
        let _ = builder.read_indirect(args);
        move |ctx| queues.record(RenderPhase::Opaque, ctx, &functions)
    });

    let capture = CapturingQueue::default();
    graph
        .execute(&device, &capture)
        .expect("the graph executes")
        // CapturingQueue only clones commands; it never starts GPU work.
        .release(&device);

    let buffers: Vec<CommandBuffer> = capture.take();
    let commands = buffers
        .iter()
        .find_map(|buffer| match buffer.passes.first() {
            Some(Pass::Render { commands, .. }) => Some(commands),
            _ => None,
        })
        .expect("the raster pass was recorded");
    assert!(
        matches!(commands.first(), Some(RenderCommand::SetPipeline(_))),
        "the bin's pipeline is bound first"
    );
    assert!(
        commands
            .iter()
            .any(|command| matches!(command, RenderCommand::MultiDrawIndirect { count: 1, .. })),
        "one multi-draw is issued from the indirect argument range"
    );
}

/// An argument buffer declared in a throwaway graph, for tests that need a
/// graph-owned [`BufferHandle`] without recording a frame.
fn declared_args_buffer(
    device: &prism_render_driver_null::NullDevice,
) -> prism_render_graph::BufferHandle {
    use prism_render_graph::{BufferDesc, ImportedBuffer, RenderGraph};
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some("declared-args".into()),
        size: 128,
        usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut graph = RenderGraph::new(Extent3d::new_2d(4, 4));
    graph.import_buffer(
        "declared-args",
        BufferDesc::new(128, BufferUsages::INDIRECT),
        ImportedBuffer {
            buffer,
            entry_state: prism_render_driver::BufferState::initial(),
        },
    )
}

/// The bin-path fixture: one geometry and mesh class, two materials whose
/// permutation classes differ (lit opaque vs lit transparent), one instance per
/// material, and the work list naming both.
struct BinFixture {
    registry: SceneRegistry,
    meshes: crate::RenderAssets<crate::RenderMesh>,
    instances: CpuRenderScene,
    geometry: GeometryHandle,
    opaque: SceneHandle,
    transparent: SceneHandle,
    work: Vec<GpuRenderWorkItem>,
}

fn bin_fixture(
    device: &prism_render_driver_null::NullDevice,
    queue: &impl RenderQueue,
) -> BinFixture {
    use crate::scene::MeshClass;
    use prism_render_architecture::geometry::{
        GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
    };
    use prism_render_architecture::gpu_scene::{
        InstanceRecord, SceneOperation, SceneTransactionBuilder,
    };
    use prism_render_material::{fallback_material_record, MaterialRenderClass};
    use prism_render_visibility::{
        GpuRenderWorkItem, RenderPassMask, VisibilityStageMask, WorkSortKey,
    };

    let geometry: GeometryHandle = GenerationalHandle::new(1, 1);
    let opaque_material = GenerationalHandle::new(2, 1);
    let transparent_material = GenerationalHandle::new(2, 2);
    let opaque: SceneHandle = GenerationalHandle::new(3, 1);
    let transparent: SceneHandle = GenerationalHandle::new(4, 1);
    let layout = prism_render_driver::VertexBufferLayout::packed(
        prism_render_driver::VertexStepMode::Vertex,
        0,
        &[prism_render_driver::VertexFormat::Float32x3],
    );

    let mut registry = SceneRegistry::new();
    registry.insert_geometry(GeometryRecord {
        handle: geometry,
        revision: 1,
        vertex_buffer_class: 5,
        index_buffer_class: 0,
        primitive_start: 0,
        primitive_count: 1,
        lods: vec![GeometryLodRecord {
            level: 0,
            primitive_kind: GeometryPrimitiveKind::Indexed,
            element_count: 6,
            first_element: 0,
            base_vertex: 0,
            vertex_count: 4,
            screen_error: 0.0,
            resident: true,
            fallback: false,
        }],
    });
    registry.insert_mesh_class(
        5,
        MeshClass::new(vec![layout], PrimitiveTopology::TriangleList),
    );
    // The geometry's own mesh owns the buffers the draws bind.
    let mesh_source = prism_mesh::Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            prism_mesh::MeshVertexAttribute::new(
                "Vertex_Position",
                prism_render_driver::VertexFormat::Float32x3,
                0,
            ),
            prism_mesh::VertexAttributeValues::Float32x3(vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]),
        )
        .expect("positions fit")
        .indexed(prism_mesh::Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
    let mesh_id = prism_asset::AssetId::new(prism_asset::AssetIndex::from_parts(0, 1));
    let mut meshes = crate::RenderAssets::<crate::RenderMesh>::new();
    {
        use crate::render_asset::RenderAsset;
        let prepared = crate::RenderMesh::prepare(&mesh_source, mesh_id, device, queue, None)
            .expect("the fixture mesh prepares");
        meshes.insert(mesh_id, prepared);
    }
    registry.bind_geometry_mesh(geometry, mesh_id);
    registry.insert_material(fallback_material_record(opaque_material, 1));
    let mut clear = fallback_material_record(transparent_material, 1);
    clear.render_class = MaterialRenderClass::Transparent;
    registry.insert_material(clear);

    // Compiled-table handoff is explicit: material records do not smuggle a
    // packed specialization or an implicit fallback into the pipeline cache.
    for (material, module, phase) in [
        (opaque_material, ModuleId(1), RenderPhase::Opaque),
        (transparent_material, ModuleId(2), RenderPhase::Transparent),
    ] {
        registry
            .set_material_passes(
                material,
                vec![crate::PassDescriptor {
                    role: PassRole::Surface,
                    execution_family: ExecutionFamily::FusedBuiltin,
                    response_module_id: module,
                    permutation_index: dense(1),
                    fallback_permutation: Some(dense(63)),
                    render_phase: phase,
                    draw: None,
                    sort_class: crate::PassDescriptorClass::SURFACE,
                    shader_package: None,
                }],
            )
            .unwrap();
    }

    let mut builder = SceneTransactionBuilder::new(0, 1);
    for (handle, material) in [
        (opaque, opaque_material),
        (transparent, transparent_material),
    ] {
        builder.push(SceneOperation::Create {
            handle,
            record: InstanceRecord {
                geometry,
                material,
                ..Default::default()
            },
        });
    }
    let mut instances = CpuRenderScene::default();
    let report = instances.apply(&builder.finish());
    assert_eq!(report.created, 2, "the fixture scene holds both instances");
    assert_eq!(instances.live_count(), 2);

    let item = |scene, material| GpuRenderWorkItem {
        scene,
        geometry,
        material,
        lod_or_cluster: 0,
        pass_mask: RenderPassMask::OPAQUE,
        visibility_stages: VisibilityStageMask::EARLY,
        sort_key: WorkSortKey::new(0, 0, 0, 0, 3),
    };
    let work = vec![
        item(opaque, opaque_material),
        item(transparent, transparent_material),
    ];

    BinFixture {
        registry,
        meshes,
        instances,
        geometry,
        opaque,
        transparent,
        work,
    }
}

/// The bin path end to end: the visible set bins by permutation class, each
/// bin's packed slot range becomes one indirect item in its phase, and the frame
/// records one multi-draw per bin.
#[test]
fn bin_stream_fills_the_indirect_queue_and_records_a_multi_draw() {
    use prism_render_driver::{BufferState, IndexFormat, Pass, RenderCommand};
    use prism_render_graph::{
        BufferDesc, ImportedBuffer, ImportedTexture, PassFlags, RenderGraph, TextureDesc,
    };
    use prism_render_visibility::build_view_draw_bins;

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let mut fixture = bin_fixture(&device, &queue);
    let provider = StubProvider::new(&device);

    let candidates = fixture
        .registry
        .bin_candidates(&fixture.meshes, &fixture.work);
    assert_eq!(candidates.len(), 2, "both instances are drawable");
    let bins = build_view_draw_bins(GenerationalHandle::new(0, 1), 8, candidates);
    assert_eq!(bins.bins.len(), 2, "two permutation classes bin separately");
    assert_eq!(bins.command_count, 2, "one command slot per instance");

    let target = device.create_texture(&TextureDescriptor::new_2d(
        Extent3d::new_2d(4, 4),
        TextureFormat::Rgba8Unorm,
        TextureUsages::RENDER_ATTACHMENT,
    ));
    let target_view = device.create_texture_view(target, &Default::default());
    let args_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("bin-args".into()),
        size: 128,
        usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut graph = RenderGraph::new(Extent3d::new_2d(4, 4));
    let target = graph.import_texture(
        "target",
        TextureDesc::color(TextureFormat::Rgba8Unorm),
        ImportedTexture {
            texture: target,
            default_view: target_view,
            entry_state: prism_render_driver::TextureState::initial(),
            exit_state: prism_render_driver::TextureState::copy_src(),
            mip_levels: 1,
            array_layers: 1,
        },
    );
    let args = graph.import_buffer(
        "bin-args",
        BufferDesc::new(128, BufferUsages::INDIRECT),
        ImportedBuffer {
            buffer: args_buffer,
            entry_state: BufferState::initial(),
        },
    );

    let mut functions = DrawFunctions::new();
    let draw = functions.register(crate::mesh_bin_draw);
    let mut queues = RenderQueues::new();
    let mut specializer = MeshPipelineSpecializer::new();
    let outcome = queues.fill_bins(
        &device,
        &mut specializer,
        &fixture.registry,
        &fixture.meshes,
        &fixture.instances,
        args,
        &bins,
        None,
        1,
        draw,
        &provider,
    );
    assert_eq!(
        outcome,
        crate::BinQueueOutcome {
            queued: 2,
            work_items: 2,
            unknown_class: 0,
            unresolved: 0
        }
    );
    assert_eq!(
        specializer.pipeline_count(),
        4,
        "one pipeline plus fallback per class"
    );

    // Each bin lands in the phase its packed class names, and its argument
    // range is its own slot range in the packed stream.
    let opaque = queues.phase(RenderPhase::Opaque);
    let clear = queues.phase(RenderPhase::Transparent);
    assert_eq!(opaque.len(), 1, "the opaque bin queues in the opaque phase");
    assert_eq!(clear.len(), 1, "the transparent bin is blend-family phased");
    assert_eq!(
        (opaque[0].scene, opaque[0].geometry),
        (fixture.opaque, fixture.geometry),
        "the opaque bin represents the opaque instance's geometry"
    );
    assert_eq!(
        clear[0].scene, fixture.transparent,
        "the transparent bin represents its own instance"
    );
    let opaque_args = opaque[0].indirect.expect("a bin item carries args");
    assert_eq!(opaque_args.offset, 0, "the first bin owns slot 0");
    assert_eq!(opaque_args.count, 1);
    let clear_args = clear[0].indirect.expect("a bin item carries args");
    assert_eq!(clear_args.offset, 20, "the second bin owns slot 1");
    assert_eq!(clear_args.count, 1);
    assert_eq!(
        clear_args.stride,
        prism_render_driver::DRAW_INDEXED_INDIRECT_ARGS_SIZE
    );
    assert_eq!(
        opaque[0].indices.map(|(_, format)| format),
        Some(IndexFormat::Uint16)
    );

    graph.add_raster_pass("bin-draw", PassFlags::SIDE_EFFECT, move |builder| {
        let _ = builder.color_attachment(target);
        let _ = builder.read_indirect(args);
        move |ctx| {
            queues.record(RenderPhase::Opaque, ctx, &functions);
            queues.record(RenderPhase::Transparent, ctx, &functions);
        }
    });

    let capture = CapturingQueue::default();
    graph
        .execute(&device, &capture)
        .expect("the graph executes")
        // CapturingQueue only clones commands; it never starts GPU work.
        .release(&device);
    let buffers: Vec<CommandBuffer> = capture.take();
    let commands = buffers
        .iter()
        .find_map(|buffer| match buffer.passes.first() {
            Some(Pass::Render { commands, .. }) => Some(commands),
            _ => None,
        })
        .expect("the raster pass was recorded");
    let multi: Vec<(u32, u64)> = commands
        .iter()
        .filter_map(|command| match command {
            RenderCommand::MultiDrawIndirect { offset, count, .. } => Some((*count, *offset)),
            _ => None,
        })
        .collect();
    assert_eq!(
        multi,
        vec![(1, 0), (1, 20)],
        "one multi-draw per bin, in packed slot order"
    );
}

/// A split material owns three pass descriptors: both response arms and the
/// resident composition kernel.  The bin path must preserve that pass set,
/// reuse the same indirect range for every item, and never collapse the split
/// material back to one surface pipeline.
#[test]
fn split_bin_expands_to_three_work_items_with_one_indirect_range() {
    use prism_render_visibility::build_view_draw_bins;

    let adapter = NullInstance::new()
        .request_adapter(&RequestAdapterOptions::default())
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let mut fixture = bin_fixture(&device, &queue);
    let material = fixture.work[0].material;
    fixture
        .registry
        .set_material_passes(
            material,
            vec![
                crate::PassDescriptor {
                    role: PassRole::ResponseLeft,
                    execution_family: ExecutionFamily::SplitResponse,
                    response_module_id: ModuleId(10),
                    permutation_index: dense(1),
                    fallback_permutation: Some(dense(63)),
                    render_phase: RenderPhase::Opaque,
                    draw: Some(DrawFunctionId(0)),
                    sort_class: crate::PassDescriptorClass::SURFACE,
                    shader_package: None,
                },
                crate::PassDescriptor {
                    role: PassRole::ResponseRight,
                    execution_family: ExecutionFamily::SplitResponse,
                    response_module_id: ModuleId(11),
                    permutation_index: dense(1),
                    fallback_permutation: Some(dense(63)),
                    render_phase: RenderPhase::Opaque,
                    draw: Some(DrawFunctionId(0)),
                    sort_class: crate::PassDescriptorClass::SURFACE,
                    shader_package: None,
                },
                crate::PassDescriptor {
                    role: PassRole::Composition,
                    execution_family: ExecutionFamily::Composition,
                    response_module_id: ModuleId(12),
                    permutation_index: PermutationIndex::ZERO,
                    fallback_permutation: None,
                    render_phase: RenderPhase::Opaque,
                    draw: Some(DrawFunctionId(1)),
                    sort_class: crate::PassDescriptorClass::SURFACE,
                    shader_package: None,
                },
            ],
        )
        .expect("the split pass set is a valid resident descriptor shape");

    let candidates = fixture
        .registry
        .bin_candidates(&fixture.meshes, &fixture.work);
    let bins = build_view_draw_bins(GenerationalHandle::new(0, 1), 8, candidates);
    assert_eq!(bins.bins.len(), 2, "the split material remains one bin");
    let split_bin = bins
        .bins
        .iter()
        .find(|range| range.representative_scene == fixture.opaque)
        .expect("the split material bin is present");

    let mut queues = RenderQueues::new();
    let mut specializer = MeshPipelineSpecializer::new();
    let provider = StubProvider::new(&device);
    let outcome = queues.fill_bins(
        &device,
        &mut specializer,
        &fixture.registry,
        &fixture.meshes,
        &fixture.instances,
        declared_args_buffer(&device),
        &bins,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );

    assert_eq!(outcome.queued, 2);
    assert_eq!(
        outcome.work_items, 4,
        "one fused bin plus three split items"
    );
    assert_eq!(outcome.unknown_class, 0);
    assert_eq!(outcome.unresolved, 0);

    let split_items: Vec<_> = queues
        .phase(RenderPhase::Opaque)
        .iter()
        .filter(|item| item.scene == fixture.opaque)
        .collect();
    assert_eq!(split_items.len(), 3);
    let expected = bin_indirect_args(
        split_items[0]
            .indirect
            .expect("split item has indirect args")
            .args,
        split_bin,
        bins.command_buffer_start,
    );
    for item in &split_items {
        assert_eq!(item.indirect, Some(expected));
    }
    assert_eq!(
        split_items
            .iter()
            .map(|item| item.draw)
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([DrawFunctionId(0), DrawFunctionId(1)]),
        "the composition item keeps its distinct draw function"
    );
}

/// The invariant that item ④/⑤ exist to preserve: the direct path and the bin
/// path must reach the *same* pipeline for the same material. The bin key only
/// carries the compact class, so a decode that produced a different shader
/// identity would compile a second PSO for identical draws.
#[test]
fn direct_and_bin_paths_specialize_one_pipeline_per_material() {
    use prism_render_visibility::build_view_draw_bins;

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let fixture = bin_fixture(&device, &queue);
    let provider = StubProvider::new(&device);

    let mut queues = RenderQueues::new();
    let mut specializer = MeshPipelineSpecializer::new();
    let queued = queues.fill_from_visibility(
        &device,
        &mut specializer,
        &fixture.registry,
        &fixture.meshes,
        &fixture.work,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );
    assert_eq!(queued, 2);
    assert_eq!(specializer.pipeline_count(), 4);

    let bins = build_view_draw_bins(
        GenerationalHandle::new(0, 1),
        8,
        fixture
            .registry
            .bin_candidates(&fixture.meshes, &fixture.work),
    );
    let outcome = queues.fill_bins(
        &device,
        &mut specializer,
        &fixture.registry,
        &fixture.meshes,
        &fixture.instances,
        declared_args_buffer(&device),
        &bins,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );
    assert_eq!(outcome.queued, 2, "the bin path queues both instances");
    assert_eq!(
        specializer.pipeline_count(),
        4,
        "the bin path reuses the direct path's pipelines and fallbacks instead of compiling more"
    );
}

/// Packing several bin streams into one argument buffer moves each stream's
/// slots past the previous stream's, and the queued range follows the packed
/// base (the same base `GpuDrawBinHeader::from_range_at` publishes).
#[test]
fn packed_bin_streams_offset_the_indirect_arguments() {
    use prism_render_visibility::{build_view_draw_bins, pack_draw_bin_streams};

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let fixture = bin_fixture(&device, &queue);
    let provider = StubProvider::new(&device);

    // Two views seeing the same two instances each: four commands in total.
    let mut first = build_view_draw_bins(
        GenerationalHandle::new(0, 1),
        8,
        fixture
            .registry
            .bin_candidates(&fixture.meshes, &fixture.work),
    );
    let mut second = build_view_draw_bins(
        GenerationalHandle::new(1, 1),
        8,
        fixture
            .registry
            .bin_candidates(&fixture.meshes, &fixture.work),
    );
    pack_draw_bin_streams([&mut first, &mut second]);
    assert_eq!(second.command_buffer_start, first.command_count);

    let mut queues = RenderQueues::new();
    let mut specializer = MeshPipelineSpecializer::new();
    let outcome = queues.fill_bins(
        &device,
        &mut specializer,
        &fixture.registry,
        &fixture.meshes,
        &fixture.instances,
        declared_args_buffer(&device),
        &second,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );
    assert_eq!(outcome.queued, 2);

    // The second stream's bins sit past the first stream's two slots.
    let base = u64::from(first.command_count)
        * u64::from(prism_render_driver::DRAW_INDEXED_INDIRECT_ARGS_SIZE);
    let offsets: Vec<u64> = [RenderPhase::Opaque, RenderPhase::Transparent]
        .into_iter()
        .flat_map(|phase| queues.phase(phase))
        .map(|item| item.indirect.expect("a bin item carries args").offset)
        .collect();
    assert_eq!(offsets, vec![base, base + 20]);
}

/// Unknown descriptor IDs remain drawable through the complete fallback;
/// temporarily absent geometry is still counted as unresolved.
#[test]
fn unknown_class_is_zero_or_loud() {
    use prism_render_visibility::build_view_draw_bins;

    let options = RequestAdapterOptions::default();
    let adapter = NullInstance::new()
        .request_adapter(&options)
        .expect("the null backend always has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device always comes up");
    let mut fixture = bin_fixture(&device, &queue);
    let provider = StubProvider::new(&device);

    let mut candidates = fixture
        .registry
        .bin_candidates(&fixture.meshes, &fixture.work);
    // A foreign descriptor-table ID must never silently drop geometry.
    let mut foreign = candidates[0];
    foreign.key.pipeline_class = u32::MAX;
    let frozen_material = fixture
        .instances
        .get(foreign.scene)
        .expect("bin representative is resident")
        .material;
    fixture.registry.set_material_frozen(frozen_material, true);
    let frozen_bins = build_view_draw_bins(GenerationalHandle::new(0, 1), 8, [foreign]);
    let frozen_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RenderQueues::new().fill_bins(
            &device,
            &mut MeshPipelineSpecializer::new(),
            &fixture.registry,
            &fixture.meshes,
            &fixture.instances,
            declared_args_buffer(&device),
            &frozen_bins,
            None,
            1,
            DrawFunctionId(0),
            &provider,
        )
    }));
    assert!(
        frozen_result.is_err(),
        "a frozen material cannot fall through the unknown-class spine fallback"
    );
    fixture.registry.set_material_frozen(frozen_material, false);
    // A bin whose vertex-buffer class has no resident pipeline inputs.
    let mut orphan = candidates[1];
    orphan.key.vertex_buffer_class = 99;
    candidates.push(orphan);

    let foreign_bins = build_view_draw_bins(GenerationalHandle::new(0, 1), 8, [foreign]);
    let mut foreign_queues = RenderQueues::new();
    let foreign_outcome = foreign_queues.fill_bins(
        &device,
        &mut MeshPipelineSpecializer::new(),
        &fixture.registry,
        &fixture.meshes,
        &fixture.instances,
        declared_args_buffer(&device),
        &foreign_bins,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );
    assert_eq!(
        foreign_outcome.queued, 1,
        "unknown bins use the complete fallback"
    );
    assert_eq!(foreign_outcome.unknown_class, 1);
    assert_eq!(foreign_queues.phase(RenderPhase::Opaque).len(), 1);

    let bins = build_view_draw_bins(GenerationalHandle::new(0, 1), 8, candidates);
    let mut queues = RenderQueues::new();
    let mut specializer = MeshPipelineSpecializer::new();
    let outcome = queues.fill_bins(
        &device,
        &mut specializer,
        &fixture.registry,
        &fixture.meshes,
        &fixture.instances,
        declared_args_buffer(&device),
        &bins,
        None,
        1,
        DrawFunctionId(0),
        &provider,
    );
    assert_eq!(
        outcome.queued, 2,
        "the foreign bin queues through fallback and the resident bin remains drawable"
    );
    assert_eq!(
        outcome.unknown_class, 0,
        "the foreign bin was tested separately"
    );
    assert_eq!(outcome.unresolved, 1, "the orphan class is not drawn");
    assert_eq!(outcome.total(), bins.bins.len());
}

/// What the startup probes recorded: how many times a GPU resource was built,
/// and whether it could see the render runtime while being built.
#[derive(Default, Resource)]
struct StartupLog {
    builds: u32,
    saw_runtime: bool,
}

/// A GPU resource: it must read the render world (the runtime) to exist, which
/// is exactly why it cannot be a `Default` value.
#[derive(Resource)]
struct StartedResource;

impl prism_ecs::resource::FromWorld for StartedResource {
    fn from_world(world: &mut prism_ecs::world::World) -> Self {
        let saw_runtime = world
            .get_resource::<RenderRuntimeResource<NullInstance>>()
            .is_some();
        let log = world.resource_mut::<StartupLog>();
        log.builds += 1;
        log.saw_runtime |= saw_runtime;
        Self
    }
}

/// The startup seam: a registered GPU resource is built once, before the first
/// frame reads it, against the render world that owns the device — and a
/// device-recovery invalidation rebuilds it.
#[test]
fn render_startup_builds_registered_gpu_resources_once_per_device() {
    use crate::startup::{GpuResourceAppExt, RenderStartupState};

    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    {
        let render = app
            .sub_app_mut(RenderApp)
            .expect("the plugin registers the render sub-app");
        render.world.insert_resource(StartupLog::default());
        // Registered *after* the plugin built, as a later renderer plugin would.
        render.init_gpu_resource::<StartedResource>();
    }

    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    assert!(
        render.world.get_resource::<StartedResource>().is_some(),
        "the resource exists before the frame that needs it"
    );
    let log = render.world.resource::<StartupLog>();
    assert_eq!(log.builds, 1, "startup built it exactly once");
    assert!(
        log.saw_runtime,
        "a GPU resource is built against the render world's device"
    );
    assert!(
        render.world.resource::<RenderStartupState>().initialized(),
        "the startup guard is set"
    );

    // Frames after the first must not rebuild anything.
    app.update();
    app.update();
    assert_eq!(
        app.get_sub_app(RenderApp)
            .expect("the render sub-app")
            .world
            .resource::<StartupLog>()
            .builds,
        1,
        "startup is idempotent across frames"
    );

    // Device recovery: invalidating makes the next frame rebuild every resource.
    app.sub_app_mut(RenderApp)
        .expect("the render sub-app")
        .world
        .resource_mut::<RenderStartupState>()
        .invalidate();
    app.update();
    assert_eq!(
        app.get_sub_app(RenderApp)
            .expect("the render sub-app")
            .world
            .resource::<StartupLog>()
            .builds,
        2,
        "an invalidated startup rebuilds against the new device"
    );
}

/// Startup runs before the frame's `Render` schedule, so a render system can
/// read a resource a startup system inserted — regardless of registration order.
#[test]
fn render_startup_runs_before_the_render_schedule() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    {
        let render = app
            .sub_app_mut(RenderApp)
            .expect("the plugin registers the render sub-app");
        let schedules = render.world.resource_mut::<Schedules>();
        schedules
            .get_mut(crate::label::RenderStartup)
            .expect("the plugin registers the RenderStartup schedule")
            .add_systems(insert_startup_value);
        schedules
            .get_mut(Render)
            .expect("the plugin registers the Render schedule")
            .add_systems(assert_startup_value_present);
    }

    // The render schedule asserts the value is present when it runs.
    app.update();
}

/// A resource only a startup system creates, so a render system reading it
/// proves the startup schedule ran first.
#[derive(Resource)]
struct StartupValue(u32);

fn insert_startup_value(world: &mut prism_ecs::world::World) {
    world.insert_resource(StartupValue(7));
}

fn assert_startup_value_present(world: &mut prism_ecs::world::World) {
    assert!(
        world.resource::<StartupValue>().0 == 7,
        "RenderStartup ran before the Render schedule, with its value"
    );
}
/// The frame records what the queue holds: one pass per non-empty phase, every
/// queued draw inside it, and the queue is per-frame state that resets.
#[test]
fn the_frame_records_the_queued_draws() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));

    // A pipeline and geometry from the app's own device, so the ids the queue
    // carries are the ones the frame's runtime knows.
    let (pipeline, vertices, indices) = {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<NullInstance>>();
        let device = runtime.runtime().device();
        let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
            "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
        ));
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("queued-draw".into()),
            layout: None,
            vertex: VertexState {
                module,
                entry_point: "vs".into(),
                buffers: vec![],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: None,
        });
        (
            pipeline,
            null_vertex_buffer(device),
            device.create_buffer(&BufferDescriptor {
                label: Some("queued-indices".into()),
                size: 64,
                usage: BufferUsages::INDEX,
                mapped_at_creation: false,
            }),
        )
    };
    let item = |pipeline, index| PhaseItem {
        pipeline,
        draw: crate::draw::canonical::MESH_UNBOUND,
        geometry: GenerationalHandle::new(1, 1),
        vertices: vec![vertices],
        vertex_sizes: vec![64],
        indices: Some((indices, prism_render_driver::IndexFormat::Uint16)),
        index_size: Some(64),
        first: 0,
        count: 3,
        base_vertex: 0,
        indirect: None,
        lod_level: 0,
        material: GenerationalHandle::new(2, 1),
        scene: GenerationalHandle::new(3, 1),
        order: index,
    };
    {
        let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
        let queues = render.world.resource_mut::<RenderQueues>();
        queues.push(RenderPhase::Opaque, item(pipeline, 0));
        queues.push(RenderPhase::Transparent, item(pipeline, 1));
    }

    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.draws_recorded, 2, "both queued draws were recorded");
    let stages = stats
        .execution_trace
        .graph
        .expect("the submitted frame publishes its graph receipt");
    assert_eq!(
        stats.passes_declared,
        u64::from(stages.scene_passes + stages.trace_dispatches + stages.lighting_dispatches + 1),
        "the frame graph includes trace and display-transform passes in addition to scene and lighting"
    );
    assert!(
        render.world.resource::<RenderQueues>().is_empty(),
        "the queue is per-frame state and resets after recording"
    );
}

/// The render plugin bridges a lost device into the app: reporting a loss on
/// the shared signal surfaces as a `DeviceLost` lifecycle event on the next
/// frame, which `drive_app_lifecycle` folds into `AppLifecycle::Recovering`
/// (design §12/§24.3). The signal is the only channel the render world has back
/// to the main world — the extract seam stays one-way.
#[test]
fn plugin_bridges_device_loss_to_the_app_event() {
    use prism_app::lifecycle::DeviceLost;
    use prism_ecs::event::Events;
    use prism_render_driver::DeviceLostReason;

    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));

    let signal = app
        .world()
        .get_resource::<crate::DeviceLossSignal>()
        .expect("the plugin installs the loss signal")
        .clone();
    assert!(signal.take().is_none(), "no loss before it happens");

    // Simulate the render world recording a loss, then run a frame.
    signal.report(DeviceLostReason::Destroyed);
    app.update();

    let events = app
        .world()
        .get_resource::<Events<DeviceLost>>()
        .expect("the plugin registers the DeviceLost event");
    assert!(
        !events.is_empty(),
        "the loss is bridged to a DeviceLost event"
    );

    // The signal was drained, so a second frame does not re-emit.
    app.update();
    assert!(
        signal.take().is_none(),
        "the bridge drains the signal (no loss reported since)"
    );
}
/// A native scene mesh draws on hardware: a mesh prepared into GPU buffers is queued as a
/// phase item, the frame's opaque pass records it with the layout the mesh
/// derived, and the pixels land where the mesh's vertices say.
///
/// A cleared target is uniformly black, so a red center can only come from the
/// queued draw actually rasterizing the quad.
#[test]
fn the_frame_draws_a_queued_mesh_on_a_gpu() {
    use crate::render_asset::RenderAsset;
    use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};

    const SIZE: u32 = 8;
    let extent = Extent3d::new_2d(SIZE, SIZE);
    if RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        prism_render_driver_wgpu::WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));

    let (pipeline, vertices, indices, index_count) = {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>();
        let device = runtime.runtime().device();
        let queue = runtime.runtime().queue();

        let mesh = Mesh::new(PrimitiveTopology::TriangleList)
            .with_attribute(
                MeshVertexAttribute::new(
                    "Vertex_Position",
                    prism_render_driver::VertexFormat::Float32x3,
                    0,
                ),
                VertexAttributeValues::Float32x3(vec![
                    [-0.5, -0.5, 0.0],
                    [0.5, -0.5, 0.0],
                    [0.5, 0.5, 0.0],
                    [-0.5, 0.5, 0.0],
                ]),
            )
            .expect("positions fit")
            .indexed(Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
        let prepared = crate::RenderMesh::prepare(
            &mesh,
            prism_asset::AssetId::new(prism_asset::AssetIndex::from_parts(0, 1)),
            device,
            queue,
            None,
        )
        .expect("the quad prepares");

        let module = device.create_shader_module(&ShaderModuleDescriptor::wgsl(
            "@vertex fn vs(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {\n\
                 return vec4<f32>(pos, 1.0);\n\
             }\n\
             @fragment fn fs() -> @location(0) vec4<f32> {\n\
                 return vec4<f32>(1.0, 0.0, 0.0, 1.0);\n\
             }",
        ));
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("spine-draw".into()),
            layout: None,
            vertex: VertexState {
                module,
                entry_point: "vs".into(),
                buffers: prepared.layout.clone(),
            },
            primitive: PrimitiveState::default(),
            // The frame has a depth attachment, so a pipeline recorded into it
            // must declare the matching depth state.
            depth_stencil: Some(prism_render_driver::DepthStencilState::reverse_z(
                crate::RENDER_DEPTH_FORMAT,
            )),
            multisample: MultisampleState::default(),
            fragment: Some(prism_render_driver::FragmentState {
                module,
                entry_point: "fs".into(),
                targets: vec![Some(prism_render_driver::ColorTargetState::opaque(
                    crate::RENDER_TARGET_FORMAT,
                ))],
            }),
        });
        let (vertices, indices) = (
            prepared.buffers.vertices.clone(),
            prepared.buffers.indices.expect("the quad is indexed").0,
        );
        (pipeline, vertices, indices, prepared.element_count())
    };

    // A frame that requires a lighting pass also requires a published
    // canonical material row: without one the frame fails admission before the
    // queue stage records anything. The row is irrelevant to the custom
    // pipeline above, but the offscreen graph is not optional.
    if app
        .world()
        .get_resource::<crate::visibility::PrismRenderScene>()
        .is_none()
    {
        app.add_plugins(crate::visibility::PrismVisibilityPlugin);
    }
    install_native_builtin_scene_materials(&mut app, BuiltinProgram::Unlit, 1);
    warm_native_execution_tables(&mut app);

    {
        let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
        render.world.resource_mut::<RenderQueues>().push(
            RenderPhase::Opaque,
            PhaseItem {
                pipeline,
                draw: crate::draw::canonical::MESH_UNBOUND,
                geometry: GenerationalHandle::new(1, 1),
                vertices,
                // The bound range covers all four vertices referenced by the
                // indexed quad; index count is not a vertex-buffer byte size.
                vertex_sizes: vec![4 * core::mem::size_of::<[f32; 3]>() as u64],
                indices: Some((indices, prism_render_driver::IndexFormat::Uint16)),
                index_size: Some(index_count as u64 * 2),
                first: 0,
                count: index_count,
                base_vertex: 0,
                indirect: None,
                lod_level: 0,
                material: GenerationalHandle::new(2, 1),
                scene: GenerationalHandle::new(3, 1),
                order: 0,
            },
        );
    }

    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>();
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        1,
        "the frame recorded the queued mesh"
    );
    assert!(
        runtime.runtime().wait_idle(),
        "the draw completes on the GPU"
    );

    let target = *render.world.resource::<RenderTarget>();
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("mesh HDR target readback must complete");
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    let pixel = |x: u32, y: u32| pixels[(y * SIZE + x) as usize];
    assert_eq!(
        pixel(SIZE / 2, SIZE / 2),
        [1.0, 0.0, 0.0, 1.0],
        "the queued mesh rasterized in the frame's target"
    );
    assert_eq!(
        pixel(0, 0),
        [0.0, 0.0, 0.0, 0.0],
        "outside the quad the frame's transparent clear is what remains"
    );
}
/// Stable identifiers for the real camera/renderable queue fixture.
#[derive(prism_ecs::prelude::Resource)]
pub(super) struct QueueSceneFixtureIdentity {
    pub scene: prism_render_architecture::gpu_scene::SceneHandle,
    pub instance: prism_ecs::prelude::Entity,
}

pub(super) fn queue_scene_handle(app: &App) -> prism_render_architecture::gpu_scene::SceneHandle {
    app.world().resource::<QueueSceneFixtureIdentity>().scene
}

/// The scene fixture the queue-stage tests draw: a real Prism camera and
/// renderable feed native per-view culling; geometry/work-list inputs are
/// registered in the render world while material rows arrive through the
/// production extraction/reconcile path.
///
/// The camera keeps the legacy `[0, 0, 8, 8]` pixel viewport, so a mesh lands in
/// the top-left 8x8 pixels of whatever target the app runs with. Tests that
/// assert against the whole target must use
/// [`queue_scene_fixture_with_viewport`] and pass the target extent instead:
/// a viewport narrower than the target is a real, honoured sub-rect, not a
/// scaling instruction.
pub(super) fn queue_scene_fixture(app: &mut App) -> GenerationalHandle {
    queue_scene_fixture_with_viewport(app, [0, 0, 8, 8])
}

/// [`queue_scene_fixture`] with an explicit camera pixel viewport. Pass the
/// frame target extent when the assertions read the whole target.
pub(super) fn queue_scene_fixture_with_viewport(
    app: &mut App,
    viewport: [u32; 4],
) -> GenerationalHandle {
    use prism_math::{Frustum, Mat4, Plane, Vec3};
    use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
    use prism_render_architecture::geometry::{
        GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
    };
    use prism_render_architecture::gpu_scene::SceneHandle;
    use prism_render_visibility::{
        GeometryLod, GeometryLodChain, GpuRenderWorkItem, RenderPassMask, VisibilityStageMask,
        WorkSortKey,
    };
    use prism_transform::ecs::LocalBounds;
    use prism_transform::{GlobalTransform, Transform};

    let mesh = Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new(
                "Vertex_Position",
                prism_render_driver::VertexFormat::Float32x3,
                0,
            ),
            VertexAttributeValues::Float32x3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ]),
        )
        .expect("positions fit")
        .with_attribute(
            MeshVertexAttribute::new(
                "Vertex_Normal",
                prism_render_driver::VertexFormat::Float32x3,
                1,
            ),
            VertexAttributeValues::Float32x3(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ]),
        )
        .expect("normals fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Uv", prism_render_driver::VertexFormat::Float32x2, 2),
            VertexAttributeValues::Float32x2(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        )
        .expect("UVs fit")
        .indexed(Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
    let mut meshes = prism_asset::Assets::new();
    let mesh_id = meshes.insert(mesh).id();
    app.world_mut().insert_resource(meshes);

    let geometry = GenerationalHandle::new(1, 1);
    let material = GenerationalHandle::new(2, 1);
    if app
        .world()
        .get_resource::<crate::visibility::PrismRenderScene>()
        .is_none()
    {
        app.add_plugins(crate::visibility::PrismVisibilityPlugin);
    }
    {
        let scene = app
            .world_mut()
            .resource_mut::<crate::visibility::PrismRenderScene>();
        scene.insert_geometry(GeometryLodChain {
            geometry,
            lods: vec![GeometryLod {
                level: 0,
                screen_error: 0.0,
                resident: true,
                fallback: true,
            }],
        });
        let mut material_record = prism_render_material::fallback_material_record(material, 1);
        // Keep this raster acceptance fixture independent of scene lighting:
        // the assertion is about mesh/material binding and pixel coverage.
        material_record.response_plan = prism_render_material::ShadingPlan::single_builtin(
            prism_render_material::BuiltinProgram::Unlit,
        );
        material_record.surface.base_color = [1.0; 4];
        scene.insert_material(material_record);
    }
    let mut camera = crate::visibility::PrismCamera::new(Mat4::IDENTITY, viewport);
    camera.layer_mask = 1;
    app.world_mut().spawn((
        camera,
        crate::visibility::PrismFrustum(Frustum::from_planes([
            Plane::new(Vec3::new(1.0, 0.0, 0.0), 10.0),
            Plane::new(Vec3::new(-1.0, 0.0, 0.0), 10.0),
            Plane::new(Vec3::new(0.0, -1.0, 0.0), 10.0),
            Plane::new(Vec3::new(0.0, 1.0, 0.0), 10.0),
            Plane::new(Vec3::new(0.0, 0.0, -1.0), 1.0),
            Plane::new(Vec3::new(0.0, 0.0, 1.0), 100.0),
        ])),
        GlobalTransform::from_transform(&Transform::from_xyz(0.0, 0.0, 0.0)),
    ));
    let mut renderable = crate::visibility::PrismRenderable::new(geometry, material);
    renderable.render_layers = 1;
    let instance = app.world_mut().spawn((
        renderable,
        LocalBounds(prism_math::Aabb3::from_center_half_extents(
            Vec3::ZERO,
            Vec3::splat(0.5),
        )),
        GlobalTransform::IDENTITY,
        crate::visibility::PrismViewVisibility::default(),
    ));
    crate::visibility::sync_scene(app.world_mut());
    let scene_handle = app
        .world()
        .resource::<crate::visibility::PrismRenderScene>()
        .handle_for(instance)
        .expect("the real renderable receives a stable scene identity");
    debug_assert_eq!(scene_handle, SceneHandle::new(1, 1));
    app.world_mut().insert_resource(QueueSceneFixtureIdentity {
        scene: scene_handle,
        instance,
    });
    let render = app
        .sub_app_mut(RenderApp)
        .expect("the plugin registers the render sub-app");
    {
        let registry = render.world.resource_mut::<SceneRegistry>();
        registry.insert_geometry(GeometryRecord {
            handle: geometry,
            revision: 1,
            vertex_buffer_class: 5,
            index_buffer_class: 0,
            primitive_start: 0,
            primitive_count: 1,
            lods: vec![GeometryLodRecord {
                level: 0,
                primitive_kind: GeometryPrimitiveKind::Indexed,
                element_count: 6,
                first_element: 0,
                base_vertex: 0,
                vertex_count: 4,
                screen_error: 0.0,
                resident: true,
                fallback: false,
            }],
        });
        registry.bind_geometry_mesh(geometry, mesh_id);
    }
    render
        .world
        .resource_mut::<VisibilityWorkList>()
        .set(vec![GpuRenderWorkItem {
            scene: scene_handle,
            geometry,
            material,
            lod_or_cluster: 0,
            pass_mask: RenderPassMask::OPAQUE,
            visibility_stages: VisibilityStageMask::EARLY,
            sort_key: WorkSortKey::new(0, 0, 0, 0, 3),
        }]);
    geometry
}

#[test]
fn canonical_default_mesh_binding_uses_material_generation_and_graph_buffers() {
    use crate::mesh_pipelines::MeshPipelines;
    use prism_render_driver::{BufferUsages, DeviceDescriptor, Instance, RequestAdapterOptions};

    let adapter = NullInstance::new()
        .request_adapter(&RequestAdapterOptions::default())
        .expect("the null backend has an adapter");
    let (device, queue) = NullInstance::new()
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("the null device comes up");
    let pipelines = MeshPipelines::surface_encode(&device);
    let mut bindings = CanonicalMaterialBindings::new(4);
    assert!(bindings.ensure_layout(&device, 0, pipelines.surface_bind_group_layout()));
    assert!(bindings.prepare_capacity(&device, 4));
    assert!(!bindings.prepare_frame(&queue, None));
    let view = crate::surface_views::SurfaceView {
        camera: prism_ecs::prelude::Entity::from_bits(1_u64 << 32).unwrap(),
        target: prism_camera::RenderTarget::PrimaryWindow,
        clear: prism_camera::ClearMode::ColorAndDepth,
        order: 0,
        clip_from_world: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        view_position: [0.0; 3],
        previous_clip_from_world: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        viewport: [0, 0, 8, 8],
        history_epoch: 0,
        history_valid: true,
        resolution_scale: 1.0,
        history_frames: 0,
        exposure_stops: 0.0,
    };
    assert!(bindings.prepare_frame(&queue, Some(&view)));

    let mut buffers = MaterialParameterBuffers::new(&device, 4, 64, 4, BufferUsages::NONE);
    let mut registry = prism_render_material::MaterialRegistry::new(1);
    let handle = registry.allocate().unwrap();
    let record = prism_render_material::fallback_material_record(handle, 3);
    registry.publish(record.clone()).unwrap();
    buffers.sync_registry(&device, &queue, &registry, [handle.index]);
    assert!(bindings.prepare_material_buffers(&device, &buffers));

    let binding = bindings
        .binding_for(&queue, handle, &record, &buffers)
        .expect("the live generation/revision resolves to a binding");
    assert_eq!(binding.identity, crate::draw::canonical::SURFACE_MATERIAL);
    assert_eq!(binding.index, crate::draw::canonical::SURFACE_GROUP);
    assert_eq!(binding.dynamic_offsets, vec![0, 256]);
    assert_eq!(binding.buffers.len(), 5);
    assert!(binding.buffers[..2].iter().all(|buffer| matches!(
        buffer.access,
        crate::draw::RenderBindGroupBufferAccess::Uniform
    )));
    assert_ne!(binding.buffers[0].buffer, binding.buffers[1].buffer);
    assert_eq!(
        binding.buffers[2..],
        [
            crate::draw::RenderBindGroupBuffer {
                buffer: buffers.headers().unwrap(),
                access: crate::draw::RenderBindGroupBufferAccess::Storage,
            },
            crate::draw::RenderBindGroupBuffer {
                buffer: buffers.parameters().unwrap(),
                access: crate::draw::RenderBindGroupBufferAccess::Storage,
            },
            crate::draw::RenderBindGroupBuffer {
                buffer: buffers.textures().unwrap(),
                access: crate::draw::RenderBindGroupBufferAccess::Storage,
            },
        ]
    );

    let stale = GenerationalHandle::new(handle.index, handle.generation + 1);
    assert!(bindings
        .binding_for(&queue, stale, &record, &buffers)
        .is_none());
}

#[test]
fn the_queue_stage_turns_the_visible_set_into_draws() {
    let extent = Extent3d::new_2d(8, 8);
    let mut app = app_on_null_backend(RenderAppConfig::new(extent));
    let geometry = queue_scene_fixture(&mut app);
    capture_camera_queues(&mut app);

    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let registry = render.world.resource::<SceneRegistry>();
    assert!(
        registry.mesh_class(5).is_some(),
        "the mesh class was derived from the prepared mesh"
    );
    assert!(
        registry.geometry_mesh(geometry).is_some(),
        "the geometry keeps its mesh binding"
    );
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.draws_queued, 1, "the visible item became a draw");
    assert_eq!(stats.view_queue_rejection, None);
    let snapshot = render.world.resource::<CameraQueueSnapshot>();
    assert!(snapshot.cameras.is_ready());
    assert_eq!(snapshot.cameras.len(), 1);
    assert!(
        snapshot.global.is_empty(),
        "automatic work is not global work"
    );
    let camera = snapshot.cameras.iter().next().unwrap();
    assert_eq!(camera.frame_slot, 0);
    assert_eq!(camera.queues.phase(RenderPhase::Opaque).len(), 1);
    assert_eq!(
        camera.queues.phase(RenderPhase::Opaque)[0].geometry,
        geometry
    );
    assert_eq!(
        camera.queues.dynamic_bind_groups(RenderPhase::Opaque, 0)[0].dynamic_offsets[0],
        0
    );
}

/// Observe Queue before the frame consumer and Cleanup mutate frame-local data.
/// These tests assert queue production, independently of output routing/recording.
#[derive(Default, Resource)]
struct CameraQueueSnapshot {
    cameras: crate::SurfaceViewQueues,
    global: RenderQueues,
    windows: std::collections::BTreeMap<prism_window::WindowId, RenderQueues>,
}

fn snapshot_camera_queues(
    cameras: prism_ecs::prelude::Res<crate::SurfaceViewQueues>,
    global: prism_ecs::prelude::Res<RenderQueues>,
    windows: prism_ecs::prelude::Res<crate::WindowRenderQueues>,
    mut snapshot: ResMut<CameraQueueSnapshot>,
) {
    snapshot.cameras = (*cameras).clone();
    snapshot.global = (*global).clone();
    snapshot.windows = windows.0.clone();
}

fn capture_camera_queues(app: &mut App) {
    let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
    render.world.init_resource::<CameraQueueSnapshot>();
    render
        .world
        .resource_mut::<Schedules>()
        .get_mut(Render)
        .expect("the Render schedule")
        .add_systems(snapshot_camera_queues.in_set(RenderSystems::Prepare));
}

fn spawn_queue_camera(
    app: &mut App,
    layer_mask: u32,
    translation: f32,
) -> prism_ecs::prelude::Entity {
    use prism_math::{Frustum, Mat4, Plane, Vec3, Vec4};

    let mut camera = crate::visibility::PrismCamera::new(
        Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 1.0, 0.0),
            Vec4::new(translation, 0.0, 0.0, 1.0),
        ),
        [0, 0, 4, 8],
    );
    camera.layer_mask = layer_mask;
    app.world_mut().spawn((
        camera,
        crate::visibility::PrismFrustum(Frustum::from_planes([
            Plane::new(Vec3::X, 10.0),
            Plane::new(-Vec3::X, 10.0),
            Plane::new(Vec3::Y, 10.0),
            Plane::new(-Vec3::Y, 10.0),
            Plane::new(-Vec3::Z, 1.0),
            Plane::new(Vec3::Z, 100.0),
        ])),
        prism_transform::GlobalTransform::IDENTITY,
    ))
}

#[test]
fn the_queue_stage_admits_multiple_cameras_including_empty_work() {
    let mut app = app_on_null_backend(RenderAppConfig::new(Extent3d::new_2d(8, 8)));
    queue_scene_fixture(&mut app);
    capture_camera_queues(&mut app);
    // This camera's layer excludes the object. A valid empty camera must still
    // reserve a frame slot, rather than inheriting another camera's draws.
    let second = spawn_queue_camera(&mut app, 2, 0.25);

    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let views = render.world.resource::<ExtractedVisibilityViews>();
    assert_eq!(views.len(), 2, "both validated cameras survive extraction");
    assert_eq!(views.get(second).unwrap().work.len(), 0);
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.draws_queued, 1);
    assert_eq!(stats.view_queue_rejection, None);
    let snapshot = render.world.resource::<CameraQueueSnapshot>();
    assert!(snapshot.cameras.is_ready());
    assert!(snapshot.cameras.rejections().is_empty());
    assert_eq!(snapshot.cameras.len(), 2);
    let cameras: Vec<_> = snapshot.cameras.iter().collect();
    assert!(
        (
            cameras[0].camera().index(),
            cameras[0].camera().generation()
        ) < (
            cameras[1].camera().index(),
            cameras[1].camera().generation()
        )
    );
    assert_eq!([cameras[0].frame_slot, cameras[1].frame_slot], [0, 1]);
    assert_eq!(cameras.iter().map(|v| v.queues.len()).sum::<usize>(), 1);
    let empty = snapshot.cameras.get(second).unwrap();
    assert!(empty.queues.is_empty());
    assert_eq!(empty.surface.viewport, [0, 0, 4, 8]);
    assert_eq!(empty.surface.clip_from_world[3][0], 0.25);
    assert!(snapshot.global.is_empty());
}

#[test]
fn the_queue_stage_shares_materials_but_not_camera_frame_slots() {
    let mut app = app_on_null_backend(RenderAppConfig::new(Extent3d::new_2d(8, 8)));
    queue_scene_fixture(&mut app);
    capture_camera_queues(&mut app);
    let second = spawn_queue_camera(&mut app, 1, 0.25);
    app.update();

    let first_camera = {
        let render = app.get_sub_app(RenderApp).unwrap();
        let snapshot = render.world.resource::<CameraQueueSnapshot>();
        assert!(snapshot.cameras.is_ready());
        assert_eq!(snapshot.cameras.len(), 2);
        let cameras: Vec<_> = snapshot.cameras.iter().collect();
        assert_eq!([cameras[0].frame_slot, cameras[1].frame_slot], [0, 1]);
        for camera in &cameras {
            assert_eq!(camera.queues.phase(RenderPhase::Opaque).len(), 1);
        }
        let a = &cameras[0]
            .queues
            .dynamic_bind_groups(RenderPhase::Opaque, 0)[0];
        let b = &cameras[1]
            .queues
            .dynamic_bind_groups(RenderPhase::Opaque, 0)[0];
        assert_eq!(a.bind_group, b.bind_group);
        assert_eq!(a.buffers, b.buffers, "geometry/material storage is shared");
        assert_eq!(a.dynamic_offsets.len(), 2);
        assert_eq!(b.dynamic_offsets.len(), 2);
        assert_eq!(a.dynamic_offsets[0], 0);
        assert!(b.dynamic_offsets[0] > a.dynamic_offsets[0]);
        assert_eq!(a.dynamic_offsets[1], b.dynamic_offsets[1]);
        assert_ne!(
            cameras[0].surface.clip_from_world,
            cameras[1].surface.clip_from_world
        );
        cameras
            .iter()
            .find(|v| v.camera() != second)
            .unwrap()
            .camera()
    };

    // Removing one camera discards its queue, and a later camera is admitted
    // with current matrices rather than reusing the removed camera's snapshot.
    assert!(app.world_mut().despawn(second));
    app.update();
    {
        let render = app.get_sub_app(RenderApp).unwrap();
        let snapshot = render.world.resource::<CameraQueueSnapshot>();
        assert!(snapshot.cameras.is_ready());
        assert_eq!(snapshot.cameras.len(), 1);
        assert!(snapshot.cameras.get(second).is_none());
        assert_eq!(snapshot.cameras.get(first_camera).unwrap().frame_slot, 0);
    }
    let replacement = spawn_queue_camera(&mut app, 1, -0.25);
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    let snapshot = render.world.resource::<CameraQueueSnapshot>();
    assert!(snapshot.cameras.is_ready());
    assert_eq!(snapshot.cameras.len(), 2);
    assert!(snapshot.cameras.get(second).is_none());
    assert_eq!(
        snapshot
            .cameras
            .get(replacement)
            .unwrap()
            .surface
            .clip_from_world[3][0],
        -0.25
    );
    assert_eq!(
        snapshot
            .cameras
            .iter()
            .map(|v| v.frame_slot)
            .collect::<Vec<_>>(),
        [0, 1]
    );
}

#[test]
fn the_queue_stage_preserves_explicit_global_and_window_producers() {
    let mut app = app_on_null_backend(RenderAppConfig::new(Extent3d::new_2d(8, 8)));
    queue_scene_fixture(&mut app);
    capture_camera_queues(&mut app);
    app.update();
    // Reuse a real prepared draw/binding, so the frame consumer sees valid
    // resources too. Queue must neither replace nor append to this producer.
    let mut explicit = {
        let render = app.get_sub_app(RenderApp).unwrap();
        render
            .world
            .resource::<CameraQueueSnapshot>()
            .cameras
            .iter()
            .next()
            .unwrap()
            .queues
            .clone()
    };
    let original = explicit.phase(RenderPhase::Opaque)[0].clone();
    let bindings = explicit
        .dynamic_bind_groups(RenderPhase::Opaque, 0)
        .to_vec();
    explicit.clear();
    let mut item = original;
    item.order = 777;
    explicit.push_with_bind_groups(RenderPhase::Opaque, item.clone(), bindings.clone());
    {
        let render = app.sub_app_mut(RenderApp).unwrap();
        render.world.insert_resource(explicit.clone());
        let windows = render.world.resource_mut::<crate::WindowRenderQueues>();
        windows.0.insert(prism_window::WindowId(17), explicit);
        windows
            .0
            .insert(prism_window::WindowId(18), RenderQueues::new());
    }
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    let snapshot = render.world.resource::<CameraQueueSnapshot>();
    assert!(snapshot.cameras.is_ready());
    assert_eq!(snapshot.cameras.len(), 1);
    assert_eq!(snapshot.cameras.iter().next().unwrap().queues.len(), 1);
    assert_eq!(snapshot.global.phase(RenderPhase::Opaque), &[item.clone()]);
    assert_eq!(
        snapshot.global.dynamic_bind_groups(RenderPhase::Opaque, 0),
        bindings
    );
    assert_eq!(snapshot.windows.len(), 2);
    let window = &snapshot.windows[&prism_window::WindowId(17)];
    assert_eq!(window.phase(RenderPhase::Opaque), &[item]);
    assert_eq!(window.dynamic_bind_groups(RenderPhase::Opaque, 0), bindings);
    assert!(snapshot.windows[&prism_window::WindowId(18)].is_empty());
}

#[test]
fn the_queue_stage_keeps_valid_camera_when_another_camera_is_invalid() {
    let mut app = app_on_null_backend(RenderAppConfig::new(Extent3d::new_2d(8, 8)));
    queue_scene_fixture(&mut app);
    capture_camera_queues(&mut app);
    let invalid = spawn_queue_camera(&mut app, 1, f32::NAN);
    app.update();
    let render = app.get_sub_app(RenderApp).unwrap();
    let snapshot = render.world.resource::<CameraQueueSnapshot>();
    assert!(snapshot.cameras.is_ready());
    assert_eq!(snapshot.cameras.len(), 1);
    assert!(snapshot.cameras.get(invalid).is_none());
    assert_eq!(snapshot.cameras.iter().next().unwrap().queues.len(), 1);
    assert_eq!(
        render
            .world
            .resource::<RenderFrameStats>()
            .view_queue_rejection,
        None
    );
}

/// The whole spine on hardware: a visible work item in the scene becomes a
/// queued draw, the frame records it with the pipeline the mesh's own layout
/// specialized, and the pixels land in the frame target — no test pushing items
/// into the queue and no test registering a mesh class by hand.
#[test]
fn native_scene_mesh_draws_the_visible_set_on_a_gpu() {
    const SIZE: u32 = 8;
    let extent = Extent3d::new_2d(SIZE, SIZE);
    if RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        prism_render_driver_wgpu::WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    queue_scene_fixture(&mut app);
    install_native_builtin_scene_material(&mut app, BuiltinProgram::Unlit);

    warm_native_execution_tables(&mut app);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.draws_queued, 1, "the visible item became a draw");
    assert_eq!(stats.draws_recorded, 1, "the frame recorded it");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>();
    assert!(
        runtime.runtime().wait_idle(),
        "the draw completes on the GPU"
    );

    // Camera-local graph targets are distinct from the legacy/manual target;
    // inspect the target that actually consumed this camera's queue.
    let target = *render
        .world
        .resource::<crate::surface_view_targets::SurfaceViewTargets<
            prism_render_driver_wgpu::WgpuDevice,
        >>()
        .iter(runtime.runtime())
        .next()
        .map(|(_, target)| target)
        .expect("the camera graph owns a native target");
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("visible mesh HDR target readback must complete");
    let normals = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.normal_texture(), SIZE, SIZE)
        .expect("visible mesh normal readback must complete");
    let albedo = runtime
        .runtime()
        .queue()
        .read_texture_rgba8(target.albedo_texture(), SIZE, SIZE)
        .expect("visible mesh albedo readback must complete");
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    assert_eq!(normals.len(), (SIZE * SIZE) as usize);
    assert_eq!(albedo.len(), (SIZE * SIZE * 4) as usize);
    let pixel = |x: u32, y: u32| pixels[(y * SIZE + x) as usize];
    let normal = |x: u32, y: u32| normals[(y * SIZE + x) as usize];
    let albedo_pixel = |x: u32, y: u32| {
        let start = (y * SIZE + x) as usize * 4;
        [
            albedo[start],
            albedo[start + 1],
            albedo[start + 2],
            albedo[start + 3],
        ]
    };
    assert_eq!(
        normal(SIZE / 2, SIZE / 2),
        [0.0, 0.0, 1.0, 1.0],
        "the visible mesh wrote its native geometry GBuffer"
    );
    assert_eq!(
        albedo_pixel(SIZE / 2, SIZE / 2),
        [255, 255, 255, 255],
        "the visible mesh wrote its native material GBuffer"
    );
    assert_eq!(
        pixel(0, 0),
        [0.0, 0.0, 0.0, 0.0],
        "without a lighting/composite producer the HDR target remains transparent"
    );
}

/// The production native frame must carry the same material/VT snapshot from
/// extraction through Surface identity reconstruction and the final composite.
/// This is separate from the GBuffer-only scene test so a transparent HDR clear
/// cannot masquerade as a successful final-frame response.
#[test]
fn native_scene_mesh_reaches_composite_hdr_on_a_gpu() {
    const SIZE: u32 = 8;
    let extent = Extent3d::new_2d(SIZE, SIZE);
    if RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        prism_render_driver_wgpu::WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    queue_scene_fixture(&mut app);
    // Keep this smoke test independent of scene-light authoring: Unlit must
    // produce authored radiance while still traversing identity and composite.
    install_native_builtin_scene_material(&mut app, BuiltinProgram::Unlit);
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0; 3],
            ambient: [0.0; 3],
        }];
        // queue_scene_fixture publishes the material into canonical slot 2;
        // the identity pass must consume the same explicit mapping.
        inputs.surface_material_indices = vec![2];
        inputs.gi_candidates = vec![Vec::new()];
        inputs.mark_changed(1, ChangeFields::LIGHTING);
    }

    warm_native_execution_tables(&mut app);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.draws_queued, 1);
    assert_eq!(
        stats.draws_recorded, 1,
        "native material frame recorded no draw: {stats:?}"
    );
    assert!(
        stats.lighting_gpu_passes_recorded > 0,
        "the production frame did not record its identity/composite dispatch"
    );
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>();
    assert!(runtime.runtime().wait_idle());
    let target = *render
        .world
        .resource::<crate::surface_view_targets::SurfaceViewTargets<
            prism_render_driver_wgpu::WgpuDevice,
        >>()
        .iter(runtime.runtime())
        .next()
        .map(|(_, target)| target)
        .expect("the camera graph owns a native target");
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("final native HDR readback must complete");
    let center_index = ((SIZE / 2) * SIZE + SIZE / 2) as usize;
    let normals = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.normal_texture(), SIZE, SIZE)
        .expect("native normal GBuffer readback must complete");
    let albedo = runtime
        .runtime()
        .queue()
        .read_texture_rgba8(target.albedo_texture(), SIZE, SIZE)
        .expect("native albedo GBuffer readback must complete");
    let surface_ids = runtime
        .runtime()
        .queue()
        .read_texture_r32uint(target.surface_id_texture(), SIZE, SIZE)
        .expect("native surface identity readback must complete");
    assert_eq!(normals[center_index], [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(
        &albedo[center_index * 4..center_index * 4 + 4],
        &[255, 255, 255, 255]
    );
    assert_eq!(surface_ids[center_index], 2);
    let center = pixels[center_index];
    assert_eq!(center, [1.0, 1.0, 1.0, 1.0]);
}

/// Linear base color from the target's sRGB8 albedo plane.
fn decode_srgb_albedo(encoded: &[u8]) -> [f32; 3] {
    let mut linear = [0.0_f32; 3];
    for (channel, byte) in encoded.iter().take(3).enumerate() {
        let value = f32::from(*byte) / 255.0;
        linear[channel] = if value <= 0.040_45 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        };
    }
    linear
}

/// The builtin Lit response must consume the same native light snapshot as the
/// production composite and produce the CPU-oracle radiance in the HDR target.
#[test]
fn native_scene_mesh_lit_response_reaches_composite_hdr_on_a_gpu() {
    use prism_render_architecture::lighting::{
        LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightRecord,
        LightUnit,
    };
    use prism_render_driver_wgpu::WgpuInstance;

    const SIZE: u32 = 8;
    let extent = Extent3d::new_2d(SIZE, SIZE);
    if RenderRuntime::<WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    queue_scene_fixture(&mut app);
    install_native_builtin_scene_material(&mut app, BuiltinProgram::Lit);
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0; 3],
            ambient: [0.0; 3],
        }];
        inputs.surface_material_indices = vec![2];
        inputs.gi_candidates = vec![Vec::new()];
        inputs.mark_changed(1, ChangeFields::LIGHTING);
    }
    {
        let mut lights = app.world_mut().resource_mut::<crate::LightingLightScene>();
        lights
            .scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Directional,
                        mobility: LightMobility::Static,
                    },
                    LightEmission::new([1.0; 3], 1.0, LightUnit::Lux),
                    LightGeometry::Directional {
                        direction: [0.0, 0.0, -1.0],
                    },
                ),
                1,
            )
            .expect("the Lit fixture directional light inserts");
    }

    warm_native_execution_tables(&mut app);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(stats.draws_queued, 1);
    assert_eq!(stats.draws_recorded, 1);
    assert!(stats.lighting_gpu_passes_recorded > 0);
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.directionals.len(), 1);
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    assert!(runtime.runtime().wait_idle());
    let target = *render
        .world
        .resource::<crate::surface_view_targets::SurfaceViewTargets<
            prism_render_driver_wgpu::WgpuDevice,
        >>()
        .iter(runtime.runtime())
        .next()
        .map(|(_, target)| target)
        .expect("the Lit camera graph owns a native target");
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("Lit HDR readback must complete");
    let normals = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.normal_texture(), SIZE, SIZE)
        .expect("Lit normal readback must complete");
    let position_x = runtime
        .runtime()
        .queue()
        .read_texture_r32float(target.position_x_texture(), SIZE, SIZE)
        .expect("Lit position-x readback must complete");
    let position_y = runtime
        .runtime()
        .queue()
        .read_texture_r32float(target.position_y_texture(), SIZE, SIZE)
        .expect("Lit position-y readback must complete");
    let position_z = runtime
        .runtime()
        .queue()
        .read_texture_r32float(target.position_z_texture(), SIZE, SIZE)
        .expect("Lit position-z readback must complete");
    // The composite consumes base color from the albedo plane; the material-A
    // plane carries the UV Jacobian, not albedo, so an oracle fed with
    // material-A values compares two different surfaces.
    let albedo = runtime
        .runtime()
        .queue()
        .read_texture_rgba8(target.albedo_texture(), SIZE, SIZE)
        .expect("Lit albedo readback must complete");
    let center_index = ((SIZE / 2) * SIZE + SIZE / 2) as usize;
    let center = pixels[center_index];
    let world_position = [
        position_x[center_index],
        position_y[center_index],
        position_z[center_index],
    ];
    let view_position = render
        .world
        .resource::<crate::surface_views::ExtractedSurfaceViews>()
        .iter()
        .next()
        .expect("the Lit camera surface view exists")
        .view_position;
    let expected = evaluate_principled_gpu_oracle(
        world_position,
        view_position,
        [
            normals[center_index][0],
            normals[center_index][1],
            normals[center_index][2],
        ],
        decode_srgb_albedo(&albedo[center_index * 4..center_index * 4 + 3]),
        &extracted.directionals,
        &extracted.punctuals,
        &extracted.areas,
    );
    assert!(expected.iter().any(|value| *value > 0.0));
    for channel in 0..3 {
        assert!(
            (center[channel] - expected[channel]).abs() <= 0.002,
            "Lit HDR channel {channel}: GPU {} != CPU {}",
            center[channel],
            expected[channel]
        );
    }
    assert_eq!(center[3], 1.0);
}

/// One frame of the many-light fixture: the shaded center pixel, the punctual
/// lights the composite consumed, and the frame statistics.
struct RangedFrame {
    center: [f32; 4],
    punctuals: Vec<LightingPunctualInput>,
    areas: Vec<crate::lighting::LightingAreaInput>,
    light_cull_passes: u64,
    /// Tiles that kept the full light list, once the deferred reading landed.
    light_cull_overflow: Option<u32>,
    oracle: [f32; 3],
}

/// Builds a Lit scene whose only varying parameters are how many punctual and
/// how many area lights it holds, then reads the composite result back.
///
/// The lights are laid out deterministically around the shaded surface: punctual
/// lights sit on a ring with a finite range so the far half is analytically dead
/// at the surface, and area lights are rectangles whose emitting boxes are either
/// close to the surface (bright) or far and dim (provably below the area budget).
/// That shape is what makes the frame a culling test: below the token capacity
/// the composite must visit every entry, above it the cull pass must drop only
/// the provably negligible ones, and the oracle — which sums *all* of them — must
/// still match.
fn render_ranged_frame(punctual_count: u32, area_count: u32) -> Option<RangedFrame> {
    use prism_render_architecture::lighting::{
        LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightRecord,
        LightUnit,
    };
    use prism_render_driver_wgpu::WgpuInstance;

    const SIZE: u32 = 8;
    let extent = Extent3d::new_2d(SIZE, SIZE);
    if RenderRuntime::<WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return None;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    queue_scene_fixture(&mut app);
    install_native_builtin_scene_material(&mut app, BuiltinProgram::Lit);
    app.world_mut()
        .insert_resource(crate::LightingLightScene::default());
    {
        let inputs = app.world_mut().resource_mut::<LightingSceneInputs>();
        inputs.surfaces = vec![LightingSurfaceInput {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            albedo: [1.0; 3],
            ambient: [0.0; 3],
        }];
        inputs.surface_material_indices = vec![2];
        inputs.gi_candidates = vec![Vec::new()];
        inputs.mark_changed(1, ChangeFields::LIGHTING);
    }
    {
        let mut lights = app.world_mut().resource_mut::<crate::LightingLightScene>();
        // A directional light keeps the direct lane on for every case, so the
        // punctual count is the only thing the cull decision can see.
        lights
            .scene
            .insert(
                LightRecord::new(
                    LightClassification {
                        class: LightClass::Directional,
                        mobility: LightMobility::Static,
                    },
                    LightEmission::new([0.5; 3], 1.0, LightUnit::Lux),
                    LightGeometry::Directional {
                        direction: [0.0, 0.0, -1.0],
                    },
                ),
                1,
            )
            .expect("the fixture directional light inserts");
        for index in 0..punctual_count {
            let angle = index as f32 * 0.7;
            let radius = 1.0 + (index % 8) as f32 * 0.75;
            lights
                .scene
                .insert(
                    LightRecord::new(
                        LightClassification {
                            class: LightClass::Point,
                            mobility: LightMobility::Static,
                        },
                        LightEmission::new([1.0; 3], 1.0, LightUnit::Candela),
                        LightGeometry::Point {
                            position: [
                                radius * angle.cos(),
                                radius * angle.sin(),
                                0.5 + (index % 4) as f32 * 0.25,
                            ],
                            radius: 0.1,
                            // The window ends before the farthest lights, so the
                            // cull has something provably dead to drop.
                            range: 3.0,
                        },
                    ),
                    100 + u64::from(index),
                )
                .expect("the fixture punctual light inserts");
        }
        for index in 0..area_count {
            // Rectangles facing straight down at the shaded surface, hung above
            // it on a line. Every third one is tiny and far away, so the area
            // budget has something provably negligible to drop while the rest
            // carries the image; the oracle sums all of them either way.
            //
            // The frame must stay right-handed and orthonormal (`direction`,
            // `right`, `up`), which the axis-aligned basis satisfies exactly.
            let dim = index % 3 == 2;
            let position = [
                -1.5 + (index % 7) as f32 * 0.5,
                if dim {
                    6.0
                } else {
                    1.5 + (index % 3) as f32 * 0.5
                },
                0.0,
            ];
            let radiance = if dim { 1.0e-4 } else { 2.0 };
            let size = if dim { 0.05 } else { 0.6 };
            lights
                .scene
                .insert(
                    LightRecord::new(
                        LightClassification {
                            class: LightClass::Rect,
                            mobility: LightMobility::Static,
                        },
                        LightEmission::new([radiance; 3], 1.0, LightUnit::Nits),
                        LightGeometry::Rect {
                            position,
                            direction: [0.0, -1.0, 0.0],
                            right: [1.0, 0.0, 0.0],
                            up: [0.0, 0.0, 1.0],
                            width: size,
                            height: size,
                        },
                    ),
                    10_000 + u64::from(index),
                )
                .expect("the fixture area light inserts");
        }
    }

    warm_native_execution_tables(&mut app);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    let stats = render.world.resource::<RenderFrameStats>();
    let light_cull_passes = stats.light_cull_passes_recorded;
    assert_eq!(stats.draws_recorded, 1);
    let extracted = render.world.resource::<ExtractedLightingInputs>();
    assert_eq!(extracted.punctuals.len() as u32, punctual_count);
    assert_eq!(extracted.areas.len() as u32, area_count);
    let punctuals = extracted.punctuals.clone();
    let directionals = extracted.directionals.clone();
    let areas = extracted.areas.clone();
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<WgpuInstance>>();
    assert!(runtime.runtime().wait_idle());
    let target = *render
        .world
        .resource::<crate::surface_view_targets::SurfaceViewTargets<
            prism_render_driver_wgpu::WgpuDevice,
        >>()
        .iter(runtime.runtime())
        .next()
        .map(|(_, target)| target)
        .expect("the Lit camera graph owns a native target");
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("Lit HDR readback must complete");
    let normals = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.normal_texture(), SIZE, SIZE)
        .expect("Lit normal readback must complete");
    let position_x = runtime
        .runtime()
        .queue()
        .read_texture_r32float(target.position_x_texture(), SIZE, SIZE)
        .expect("Lit position-x readback must complete");
    let position_y = runtime
        .runtime()
        .queue()
        .read_texture_r32float(target.position_y_texture(), SIZE, SIZE)
        .expect("Lit position-y readback must complete");
    let position_z = runtime
        .runtime()
        .queue()
        .read_texture_r32float(target.position_z_texture(), SIZE, SIZE)
        .expect("Lit position-z readback must complete");
    let albedo = runtime
        .runtime()
        .queue()
        .read_texture_rgba8(target.albedo_texture(), SIZE, SIZE)
        .expect("Lit albedo readback must complete");
    let center_index = ((SIZE / 2) * SIZE + SIZE / 2) as usize;
    let world_position = [
        position_x[center_index],
        position_y[center_index],
        position_z[center_index],
    ];
    let view_position = render
        .world
        .resource::<crate::surface_views::ExtractedSurfaceViews>()
        .iter()
        .next()
        .expect("the Lit camera surface view exists")
        .view_position;
    let oracle = evaluate_principled_gpu_oracle(
        world_position,
        view_position,
        [
            normals[center_index][0],
            normals[center_index][1],
            normals[center_index][2],
        ],
        decode_srgb_albedo(&albedo[center_index * 4..center_index * 4 + 3]),
        &directionals,
        &punctuals,
        &areas,
    );
    // The fallback counter is GPU-written and read back asynchronously: it takes
    // one completed copy plus one more submitted frame before the host can see
    // it. Only a frame that dispatched the cull pays for those extra frames.
    let light_cull_overflow = if light_cull_passes == 0 {
        None
    } else {
        {
            let render = app.get_sub_app(RenderApp).expect("the render sub-app");
            let runtime = render
                .world
                .resource::<RenderRuntimeResource<WgpuInstance>>();
            assert!(
                runtime.runtime().wait_idle(),
                "the cull counter copy must complete"
            );
        }
        app.update();
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        render
            .world
            .resource::<RenderFrameStats>()
            .light_cull_overflow_tiles
    };
    Some(RangedFrame {
        center: pixels[center_index],
        punctuals,
        areas,
        light_cull_passes,
        light_cull_overflow,
        oracle,
    })
}

/// The forward+ cull must be invisible at or below one tile's capacity and
/// conservative above it.
///
/// The frame is the same in every case except for the punctual count, and the
/// oracle sums *every* light. So the assertion "GPU matches the all-lights
/// oracle" is exactly the no-light-dropped guarantee, while
/// `light_cull_passes_recorded` is the exact "did the pass dispatch" answer:
/// zero at `cap`, one at `cap + 1`. Together they pin the hard acceptance
/// criterion — below the cap the frame keeps the untouched loop and does not
/// even build the pass — without ever comparing against a stored image.
#[test]
fn light_cull_engages_only_above_the_cap_and_keeps_every_light() {
    use crate::lighting_gpu::{LIGHT_CULL_MIN_ILLUMINANCE, LIGHT_CULL_TOKEN_CAP};

    // A culled frame records the pass once per recorded lighting graph; the
    // count only has to be the same for every above-cap case, so the fixture
    // asserts "zero below, non-zero and stable above" instead of hard-coding a
    // graph count that unrelated host changes could move.
    let cases = [(LIGHT_CULL_TOKEN_CAP + 1, true)];
    let mut culled_dispatches = None;
    let mut collected = Vec::new();
    let mut dead_lights_seen = false;
    for (count, culling) in cases {
        let Some(frame) = render_ranged_frame(count, 0) else {
            return;
        };
        if culling {
            assert!(
                frame.light_cull_passes > 0,
                "{count} punctual lights must dispatch the cull pass"
            );
            match culled_dispatches {
                Some(expected) => assert_eq!(
                    frame.light_cull_passes, expected,
                    "the cull pass count must not depend on the light count"
                ),
                None => culled_dispatches = Some(frame.light_cull_passes),
            }
        } else {
            assert_eq!(
                frame.light_cull_passes, 0,
                "{count} punctual lights must not dispatch the cull pass"
            );
        }
        collected.push((count, frame.center, frame.oracle, frame.light_cull_passes));
        if culling {
            // The fixture's above-cap frame fits every relevant light into one
            // tile list, so the honest reading is "no tile fell back". A `None`
            // here would mean the host never saw the counter at all, which is
            // exactly the silence this field exists to break.
            assert_eq!(
                frame.light_cull_overflow,
                Some(0),
                "{count} punctual lights: no tile may exceed the token budget"
            );
        }
        for channel in 0..3 {
            assert!(
                (frame.center[channel] - frame.oracle[channel]).abs() <= 0.002,
                "{count} punctual lights, channel {channel}: GPU {} != all-lights CPU oracle {}",
                frame.center[channel],
                frame.oracle[channel]
            );
        }
        assert_eq!(frame.center[3], 1.0);
        if culling {
            // Past the cap the cull drops the analytically dead lights; a dropped
            // light that still mattered would move the image, and the oracle check
            // above would fail. Also prove the fixture really contains dead lights
            // at the shaded point, otherwise this case would prove nothing.
            for light in &frame.punctuals {
                let offset = [light.position[0], light.position[1], light.position[2]];
                let distance_squared =
                    offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2];
                let range = light.range;
                if range.is_finite()
                    && range > 0.0
                    && distance_squared >= range * range * (1.0 + 1.0e-3) + 1.0e-6
                {
                    dead_lights_seen = true;
                }
            }
            assert!(
                LIGHT_CULL_MIN_ILLUMINANCE < 1.0e-6,
                "the cull threshold must sit below the drop limit the tests check"
            );
        }
    }
    assert!(
        dead_lights_seen,
        "the 256-light fixture must contain lights whose range window is closed at \
         the shaded surface, otherwise the cull case is vacuous"
    );
}

/// Half-ULP of an `rgba16float` channel at its own magnitude.
///
/// The composite renders into `rgba16float`, so a host can never compare closer
/// than the target can store: the mantissa is 11 bits, which is a relative
/// rounding of `2^-11` at the top of each binade. Every tolerance below is
/// "the requested relative bound, plus the rounding the image itself performs".
fn hdr_rounding(value: f32) -> f32 {
    let magnitude = value.abs();
    if !(magnitude > 0.0) || !magnitude.is_finite() {
        return 0.0;
    }
    let exponent = magnitude.log2().floor();
    // Two half-ULPs of headroom: one for the composite's own f32 sum rounding and
    // one for the store.
    2.0 * 2.0_f32.powf(exponent - 10.0)
}

/// The area-light twin of the punctual acceptance test.
///
/// The area budget is an explicit epsilon, not a cutoff, so the acceptance is
/// stated the only way it can be: below the shared token capacity the frame must
/// not dispatch the cull at all, and above it the cull may drop only lights whose
/// *whole* four-sample contribution is under the budget — which is exactly what
/// "the GPU still matches the oracle that sums every light" proves.
#[test]
fn light_cull_area_lights_are_culled_only_above_the_budget() {
    use crate::lighting_gpu::{LIGHT_CULL_AREA_EPSILON, LIGHT_CULL_TOKEN_CAP};

    // Two rectangles on their own are far under the capacity: no dispatch, and the
    // image must match an oracle that sums both.
    let Some(below) = render_ranged_frame(0, 2) else {
        return;
    };
    assert_eq!(
        below.light_cull_passes, 0,
        "two area lights must not dispatch the cull pass"
    );
    for channel in 0..3 {
        let expected = below.oracle[channel];
        assert!(
            (below.center[channel] - expected).abs()
                <= 1.0e-4 * expected.abs() + hdr_rounding(expected),
            "below the cap, channel {channel}: GPU {} != all-lights CPU oracle {expected}",
            below.center[channel]
        );
    }
    assert!(below.center[3] == 1.0);
    assert!(
        below.areas.len() == 2,
        "the fixture must stage the two area lights the case is about"
    );

    // One more area light than a record can hold, most of them dim and far: the
    // pass must run and the result must still match the all-lights oracle.
    let Some(above) = render_ranged_frame(0, LIGHT_CULL_TOKEN_CAP + 1) else {
        return;
    };
    assert!(
        above.light_cull_passes > 0,
        "{} area lights must dispatch the cull pass",
        above.areas.len()
    );
    assert_eq!(
        above.areas.len() as u32,
        LIGHT_CULL_TOKEN_CAP + 1,
        "the fixture must stage every area light the case is about"
    );
    for channel in 0..3 {
        let expected = above.oracle[channel];
        assert!(
            (above.center[channel] - expected).abs()
                <= 1.0e-4 * expected.abs() + hdr_rounding(expected),
            "above the cap, channel {channel}: GPU {} != all-lights CPU oracle {expected}",
            above.center[channel]
        );
    }
    assert!(above.center[3] == 1.0);

    // The fixture must actually contain area lights the budget can drop and area
    // lights it must keep, otherwise the above-cap case proves nothing.
    let mut droppable = 0usize;
    let mut significant = 0usize;
    for light in &above.areas {
        let luminance = 0.2126 * light.radiance[0]
            + 0.7152 * light.radiance[1]
            + 0.0722 * light.radiance[2];
        let measure = 4.0 * light.shape[0] * light.shape[1];
        let origin = [light.origin[0], light.origin[1], light.origin[2]];
        let distance_squared = origin[0] * origin[0] + origin[1] * origin[1] + origin[2] * origin[2];
        let bound = luminance * measure / distance_squared.max(1.0e-4);
        if bound < LIGHT_CULL_AREA_EPSILON {
            droppable += 1;
        } else {
            significant += 1;
        }
    }
    assert!(
        droppable > 0,
        "the {}-area fixture must contain lights below the area budget",
        above.areas.len()
    );
    assert!(
        significant > 0,
        "the {}-area fixture must contain lights the area budget keeps",
        above.areas.len()
    );
}

/// The token budget is shared, so the two tables can push a frame over the
/// capacity neither of them reaches alone.
#[test]
fn light_cull_shared_budget_counts_punctuals_and_areas_together() {
    use crate::lighting_gpu::LIGHT_CULL_TOKEN_CAP;

    // 63 punctuals plus one area lamp is exactly the capacity: the frame must keep
    // the untouched loops and dispatch nothing.
    let Some(exactly_at) = render_ranged_frame(LIGHT_CULL_TOKEN_CAP - 1, 1) else {
        return;
    };
    assert_eq!(
        exactly_at.light_cull_passes, 0,
        "63 punctuals plus one area is exactly the shared capacity"
    );
    for channel in 0..3 {
        let expected = exactly_at.oracle[channel];
        assert!(
            (exactly_at.center[channel] - expected).abs()
                <= 1.0e-4 * expected.abs() + hdr_rounding(expected),
            "at the capacity, channel {channel}: GPU {} != all-lights CPU oracle {expected}",
            exactly_at.center[channel]
        );
    }

    // One more punctual crosses it: 64 punctuals and one area is 65 tokens, even
    // though neither table alone exceeds 64.
    let Some(over) = render_ranged_frame(LIGHT_CULL_TOKEN_CAP, 1) else {
        return;
    };
    assert!(
        over.light_cull_passes > 0,
        "64 punctuals plus one area must dispatch the cull pass: the budget is shared"
    );
    for channel in 0..3 {
        let expected = over.oracle[channel];
        assert!(
            (over.center[channel] - expected).abs()
                <= 1.0e-4 * expected.abs() + hdr_rounding(expected),
            "over the capacity, channel {channel}: GPU {} != all-lights CPU oracle {expected}",
            over.center[channel]
        );
    }
}

fn mark_prepare_assets(mut log: ResMut<OrderLog>) {
    log.0.push("prepare-assets");
}

/// A stage with no systems in it must not break the chain around it.
///
/// Set-ordering edges expand against concrete members, so an adjacent-only chain
/// would silently disconnect the stages on either side of an empty one — which is
/// not hypothetical: `PrepareAssets` and `PrepareViews` are usually empty, and the
/// asset stage must still run before the queue stage.
#[test]
fn an_empty_stage_does_not_break_the_stage_chain() {
    let mut app = app_on_null_backend(RenderAppConfig::new(EXTENT));
    {
        let render = app
            .sub_app_mut(RenderApp)
            .expect("the plugin registers the render sub-app");
        render.world.insert_resource(OrderLog::default());
        let schedule = render
            .world
            .resource_mut::<Schedules>()
            .get_mut(Render)
            .expect("the plugin registers the Render schedule");
        // Nothing is registered in CreateViews or PrepareViews here.
        schedule.add_systems(mark_queue.in_set(RenderSystems::Queue));
        schedule.add_systems(mark_prepare_assets.in_set(RenderSystems::PrepareAssets));
    }

    app.update();

    let log = app
        .get_sub_app(RenderApp)
        .expect("the render sub-app")
        .world
        .resource::<OrderLog>();
    let prepare = log
        .0
        .iter()
        .position(|entry| *entry == "prepare-assets")
        .expect("the asset stage ran");
    let queue = log
        .0
        .iter()
        .position(|entry| *entry == "queue")
        .expect("the queue stage ran");
    assert!(
        prepare < queue,
        "the asset stage still precedes the queue stage across the empty stages"
    );
}
/// A provider that gives one colour per material permutation class, so a test
/// can tell two draws apart by their pixels.
struct ModuleColourPipeline {
    lit: RenderPipelineDescriptor,
    stylized: RenderPipelineDescriptor,
}

impl crate::mesh_pipeline::MeshPipelineProvider for ModuleColourPipeline {
    fn descriptor(&self, variant: &MeshPipelineKey) -> RenderPipelineDescriptor {
        if variant.response_module_id == ModuleId(2) {
            self.stylized.clone()
        } else {
            self.lit.clone()
        }
    }
}

/// Depth resolves occlusion, and it does so *by depth*, not by draw order: two
/// overlapping quads are drawn far-last (which would overwrite the near one if
/// nothing tested depth), and the near quad's colour must survive.
///
/// This is also what pins the engine's depth *convention*: reversed-Z with the
/// clear at the far plane (0). Clearing to 1 would reject every fragment, and a
/// pipeline without depth state would let the far quad win — either way the
/// centre pixel would not be the near quad's colour.
#[test]
fn depth_resolves_occlusion_on_a_gpu() {
    use crate::mesh_pipelines::MeshPipelines;
    use prism_render_architecture::geometry::{
        GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
    };
    use prism_render_material::MaterialRenderClass;
    use prism_render_visibility::{GeometryLod, GeometryLodChain};

    const SIZE: u32 = 8;
    let extent = Extent3d::new_2d(SIZE, SIZE);
    if RenderRuntime::<prism_render_driver_wgpu::WgpuInstance>::wgpu(extent).is_err() {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU is set but no adapter was found"
        );
        return;
    }

    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        prism_render_driver_wgpu::WgpuInstance::new(),
        RenderAppConfig::new(extent),
    ));
    app.add_plugins(crate::visibility::PrismVisibilityPlugin);

    // Two quads over the same screen area, one nearer (reversed-Z: bigger depth).
    let quad = |depth: f32| {
        prism_mesh::Mesh::new(PrimitiveTopology::TriangleList)
            .with_attribute(
                prism_mesh::MeshVertexAttribute::new(
                    "Vertex_Position",
                    prism_render_driver::VertexFormat::Float32x3,
                    0,
                ),
                prism_mesh::VertexAttributeValues::Float32x3(vec![
                    [-0.5, -0.5, depth],
                    [0.5, -0.5, depth],
                    [0.5, 0.5, depth],
                    [-0.5, 0.5, depth],
                ]),
            )
            .expect("positions fit")
            .indexed(prism_mesh::Indices::Uint16(vec![0, 1, 2, 0, 2, 3]))
    };
    let mut meshes = prism_asset::Assets::new();
    let near_mesh = meshes.insert(quad(0.9)).id();
    let far_mesh = meshes.insert(quad(0.1)).id();
    app.world_mut().insert_resource(meshes);

    let near_geometry = GenerationalHandle::new(1, 1);
    let far_geometry = GenerationalHandle::new(2, 1);
    // Material handles must come from the render world's allocator: native
    // material extraction fails closed on a handle the registry never issued.
    let (near_material, far_material) = {
        let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
        let mut materials = render.world.resource_mut::<RenderMaterials>();
        let registry = materials.registry_mut();
        (
            registry.allocate().expect("near material slot"),
            registry.allocate().expect("far material slot"),
        )
    };
    // Two permutations, so the two draws specialize to different pipelines.
    let mut near_record = prism_render_material::fallback_material_record(near_material, 1);
    near_record.response_plan =
        prism_render_material::ShadingPlan::single_builtin(BuiltinProgram::Lit);
    let mut far_record = prism_render_material::fallback_material_record(far_material, 1);
    far_record.render_class = MaterialRenderClass::Opaque;
    far_record.response_plan =
        prism_render_material::ShadingPlan::single_builtin(BuiltinProgram::Lit);
    {
        let scene = app
            .world_mut()
            .resource_mut::<crate::visibility::PrismRenderScene>();
        for (geometry, material) in [
            (near_geometry, near_record.clone()),
            (far_geometry, far_record.clone()),
        ] {
            scene.insert_geometry(GeometryLodChain {
                geometry,
                lods: vec![GeometryLod {
                    level: 0,
                    screen_error: 0.0,
                    resident: true,
                    fallback: true,
                }],
            });
            scene
                .publish_material_bundle(
                    material,
                    prism_render_material::DynamicChannels::NONE,
                    prism_render_material::MaterialExecutionTables::builtin(),
                )
                .expect("the depth fixture publishes a canonical material row");
        }
    }
    app.world_mut().spawn((
        crate::visibility::PrismCamera::new(prism_math::Mat4::IDENTITY, [0, 0, SIZE, SIZE]),
        crate::visibility::PrismFrustum(prism_math::Frustum::from_planes([
            prism_math::Plane::new(prism_math::Vec3::X, 10.0),
            prism_math::Plane::new(-prism_math::Vec3::X, 10.0),
            prism_math::Plane::new(prism_math::Vec3::Y, 10.0),
            prism_math::Plane::new(-prism_math::Vec3::Y, 10.0),
            prism_math::Plane::new(-prism_math::Vec3::Z, 1.0),
            prism_math::Plane::new(prism_math::Vec3::Z, 100.0),
        ])),
        prism_transform::GlobalTransform::from_transform(&prism_transform::Transform::from_xyz(
            0.0, 0.0, 1.5,
        )),
    ));
    for (geometry, material, depth) in [
        (near_geometry, near_material, 0.9),
        (far_geometry, far_material, 0.1),
    ] {
        app.world_mut().spawn((
            crate::visibility::PrismRenderable::new(geometry, material),
            prism_transform::ecs::LocalBounds(prism_math::Aabb3::from_center_half_extents(
                prism_math::Vec3::new(0.0, 0.0, depth),
                prism_math::Vec3::new(0.5, 0.5, 0.01),
            )),
            prism_transform::GlobalTransform::IDENTITY,
            crate::visibility::PrismViewVisibility::default(),
        ));
    }

    let (device, colour_pipelines) = {
        let render = app.get_sub_app(RenderApp).expect("the render sub-app");
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>();
        let device = runtime.runtime().device();
        let descriptor = |rgb: &str| {
            let source = format!(
                "@vertex fn vs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {{\n\
                     return vec4<f32>(position, 1.0);\n\
                 }}\n\
                 @fragment fn fs() -> @location(0) vec4<f32> {{\n\
                     return vec4<f32>({rgb});\n\
                 }}"
            );
            let module = device.create_shader_module(&ShaderModuleDescriptor {
                label: Some("depth-test".into()),
                source: prism_render_driver::ShaderSource::Wgsl(alloc::borrow::Cow::Owned(source)),
            });
            RenderPipelineDescriptor {
                label: Some("depth-test".into()),
                layout: None,
                vertex: VertexState {
                    module,
                    entry_point: "vs".into(),
                    buffers: vec![],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: Some(prism_render_driver::DepthStencilState::reverse_z(
                    crate::RENDER_DEPTH_FORMAT,
                )),
                multisample: MultisampleState::default(),
                fragment: Some(prism_render_driver::FragmentState {
                    module,
                    entry_point: "fs".into(),
                    targets: vec![Some(prism_render_driver::ColorTargetState::opaque(
                        crate::RENDER_TARGET_FORMAT,
                    ))],
                }),
            }
        };
        (
            device,
            ModuleColourPipeline {
                lit: descriptor("1.0, 0.0, 0.0, 1.0"),
                stylized: descriptor("0.0, 0.0, 1.0, 1.0"),
            },
        )
    };
    let _ = device;

    let render = app.sub_app_mut(RenderApp).expect("the render sub-app");
    render
        .world
        .insert_resource(MeshPipelines::new(colour_pipelines));
    {
        let registry = render.world.resource_mut::<SceneRegistry>();
        // Both quads share class 5: they share a vertex stage while each binds
        // its own mesh's buffers.
        for (geometry, mesh) in [(near_geometry, near_mesh), (far_geometry, far_mesh)] {
            registry.insert_geometry(GeometryRecord {
                handle: geometry,
                revision: 1,
                vertex_buffer_class: 5,
                index_buffer_class: 0,
                primitive_start: 0,
                primitive_count: 1,
                lods: vec![GeometryLodRecord {
                    level: 0,
                    primitive_kind: GeometryPrimitiveKind::Indexed,
                    element_count: 6,
                    first_element: 0,
                    base_vertex: 0,
                    vertex_count: 4,
                    screen_error: 0.0,
                    resident: true,
                    fallback: false,
                }],
            });
            registry.bind_geometry_mesh(geometry, mesh);
        }
        registry.insert_material(near_record);
        registry.insert_material(far_record);
        for (handle, module) in [(near_material, ModuleId(1)), (far_material, ModuleId(2))] {
            registry
                .set_material_passes(
                    handle,
                    vec![crate::PassDescriptor {
                        role: PassRole::Surface,
                        execution_family: ExecutionFamily::FusedBuiltin,
                        response_module_id: module,
                        permutation_index: PermutationIndex::ZERO,
                        fallback_permutation: None,
                        render_phase: RenderPhase::Opaque,
                        draw: None,
                        sort_class: crate::PassDescriptorClass::SURFACE,
                        shader_package: None,
                    }],
                )
                .unwrap();
        }
    }
    warm_native_execution_tables(&mut app);
    app.update();

    let render = app.get_sub_app(RenderApp).expect("the render sub-app");
    assert_eq!(
        render.world.resource::<RenderFrameStats>().draws_recorded,
        2,
        "both quads were drawn"
    );
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<prism_render_driver_wgpu::WgpuInstance>>();
    assert!(runtime.runtime().wait_idle(), "the draws complete");
    let target = *render.world.resource::<RenderTarget>();
    let pixels = runtime
        .runtime()
        .queue()
        .read_texture_rgba16f(target.texture(), SIZE, SIZE)
        .expect("depth-order HDR target readback must complete");
    assert_eq!(pixels.len(), (SIZE * SIZE) as usize);
    let centre = (SIZE / 2 * SIZE + SIZE / 2) as usize;
    assert_eq!(
        pixels[centre],
        [1.0, 0.0, 0.0, 1.0],
        "the nearer quad survives the later, farther draw"
    );
}

/// The directional half of the hit-point shadow path: a secondary hit under a
/// sun loses its light to the cascade the *composite* would have sampled, and
/// nothing changes unless the frame published both a cascade set and the camera
/// that set was fitted around.
#[test]
fn physical_gpu_gi_hit_loses_its_directional_light_to_the_cascade_the_camera_picks() {
    use crate::lighting::{
        LightingDirectionalInput, LightingTraceSceneInput, LightingTriangleRadiance,
    };
    use crate::lighting_trace_gpu::{
        BorrowedPackedTraceScene, LightingTraceGpu, NativeGiMaterialEvaluatorInput,
        PackedTraceScene, TraceRay,
    };
    use crate::shadow::{ShadowDirectional, ShadowFramePlan, ShadowFramePolicy};
    use prism_render_architecture::lighting::contract::BudgetCompiler;
    use prism_render_architecture::lighting::LightSceneHandle;
    use prism_render_architecture::ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle,
    };
    use prism_render_driver::{
        BufferDescriptor, BufferUsages, DeviceType, RenderDevice, RenderQueue,
    };
    use prism_render_driver_wgpu::WgpuInstance;

    use prism_render_driver as rhi;

    const FRAME_INDEX: u64 = 29;
    const SURFACE_ID: u64 = 0x5A11CF;
    const ATLAS_EDGE: u32 = 64;
    /// The camera the cascade set is fitted around, ten units along +Z from the
    /// shaded surface. `distance(world_position, camera_position)` is what the
    /// composite selects a cascade by, so the fixture has to name it.
    const CAMERA_POSITION: [f32; 3] = [0.0, 0.0, 10.0];
    /// The caster stands this far in front of the hit point, along the light.
    const CASTER_DISTANCE: f32 = 5.0;

    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(error) => {
            assert!(
                !require_gpu(),
                "PRISM_REQUIRE_GPU=1 but physical GPU runtime creation failed: {error}"
            );
            eprintln!("SKIPPED physical host GI directional shadow graph: {error}");
            return;
        }
    };
    if !matches!(
        runtime.adapter_info().device_type,
        DeviceType::IntegratedGpu | DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_gpu(),
            "PRISM_REQUIRE_GPU=1 requires a physical GPU, found {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        eprintln!(
            "SKIPPED physical host GI directional shadow graph: adapter is {:?} ({})",
            runtime.adapter_info().device_type,
            runtime.adapter_info().name
        );
        return;
    }

    let triangle = Triangle::new([-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [0.0, 1.0, -1.0], 73);
    let mut material_registry = lighting_test_material_registry();
    let material_record = material_registry
        .record_at(1)
        .expect("lighting fixture publishes the scene material");
    let material_identity = RayHitIdentity::new(11, 73, material_record.handle.generation)
        .with_material_proof(
            material_record.handle.index,
            material_record.revision,
            material_registry.snapshot().epoch,
            material_registry
                .execution_binding_at(material_record.handle.index)
                .expect("lighting fixture installs execution proof")
                .to_words(),
        );
    // The hit point's shading normal is the authored +Z, and the sun comes from
    // +Z, so `N·L` is 1: the only term that can darken the lane is the cascade
    // map.
    let bvh = Arc::new(
        GpuBvhBuffers::from_bvh(&Bvh::build(&[triangle]))
            .with_hit_attributes(vec![RayHitAttributeRecord::new(
                material_identity,
                [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )])
            .expect("valid secondary shading attributes"),
    );
    let packed_scene = PackedTraceScene::from(&*bvh);
    let surface = LightingSurfaceInput {
        position: [0.0, 0.0, 0.0],
        normal: [0.0, 0.0, -1.0],
        albedo: [0.8, 0.5, 0.25],
        ambient: [0.0; 3],
    };
    let radiance = vec![LightingTriangleRadiance {
        primitive_id: 73,
        rgb: [4.0, 2.0, 1.0],
    }];
    let trace_scene = LightingTraceSceneInput::new(
        bvh.clone(),
        vec![SURFACE_ID],
        LightingReceiverFootprints::Explicit(Arc::from([None])),
        1,
        0.001,
        10.0,
        Arc::from(radiance.clone()),
        1,
    );
    let rays = [TraceRay {
        origin: surface.position,
        t_min: trace_scene.ray_epsilon,
        direction: [0.0, 0.0, -1.0],
        t_max: trace_scene.ray_tmax,
        direction_pdf: 1.0 / core::f32::consts::PI,
        selection_u01: 0.5,
        differentials: None,
    }];
    // One infinite sun straight down -Z toward the surface. No punctual light is
    // present, so any change in the lane is the cascade map's.
    let sun = [0.0, 0.0, 1.0];
    let directional = LightingDirectionalInput {
        direction_to_light: sun,
        visibility: 1.0,
        illuminance: [1.0, 1.0, 1.0],
        _padding: 0.0,
    };
    let mut extracted = ExtractedLightingInputs::default();
    extracted.surfaces = vec![surface];
    extracted.surface_material_indices = vec![0];
    extracted.directionals = vec![directional];
    extracted.directional_handles = vec![LightSceneHandle::new(7, 1)];
    extracted.trace_scene = Some(trace_scene);
    let availability = extracted.candidate_availability(runtime.device().capabilities());
    assert_eq!(availability, GiCandidateAvailability::SoftwareBvhGpu);
    let config = RenderAppConfig::new(extent);
    let plan = BudgetCompiler::compile(
        extracted.stats,
        config.lighting_budget,
        config.lighting_caps,
        config.lighting_tier,
        availability,
    );
    assert!(plan.recipes.contains(&RecipeId::WorldRestir));
    assert!(plan.recipes.contains(&RecipeId::SpecializedDeterministic));

    let lighting = LightingGpuState::new(&mut runtime).expect("lighting GPU bundle");
    lighting
        .prepare(&plan, &extracted, FRAME_INDEX, &runtime)
        .expect("lighting tables prepare");
    let target = RenderTarget::new(runtime.device(), extent);
    let device_handle = runtime.device_handle();
    let mut material_buffers =
        MaterialParameterBuffers::new_owned(device_handle.clone(), 2, 1, 1, BufferUsages::NONE);
    let dirty = material_registry.take_dirty();
    material_buffers.sync_registry(runtime.device(), runtime.queue(), &material_registry, dirty);
    let mut execution_buffers = crate::material::NativeExecutionTableBuffers::new();
    execution_buffers
        .sync_registry(device_handle.clone(), runtime.queue(), &material_registry)
        .expect("canonical execution-table upload is available");
    assert!(runtime.wait_idle(), "material snapshots publish on GPU");
    let material_snapshot = material_buffers
        .snapshot()
        .expect("material allocation snapshot");
    let execution_snapshot = execution_buffers.snapshot().expect("execution snapshot");
    let material_bindings = crate::lighting_gpu::LightingCompositeMaterialBuffers {
        headers: Some(material_snapshot.headers()),
        headers_size_bytes: u64::from(material_snapshot.header_capacity())
            * core::mem::size_of::<prism_render_material::GpuMaterialHeader>() as u64,
        parameters: Some(material_snapshot.parameters()),
        parameters_size_bytes: u64::from(material_snapshot.parameter_capacity_words()) * 4,
        texture_rows: Some(material_snapshot.textures()),
        texture_rows_size_bytes: u64::from(material_snapshot.texture_capacity_rows())
            * core::mem::size_of::<prism_render_material::GpuMaterialTexture>() as u64,
        execution_plans: Some(execution_snapshot.plan_buffer()),
        execution_plans_size_bytes: execution_snapshot.plan_rows().len() as u64
            * (prism_render_material::EXECUTION_PLAN_ROW_WORDS * 4) as u64,
        execution_programs: Some(execution_snapshot.program_buffer()),
        execution_programs_size_bytes: execution_snapshot.program_rows().len() as u64 * 20,
        optical_programs: Some(execution_snapshot.optical_program_buffer()),
        optical_programs_size_bytes: execution_snapshot.optical_program_rows().len() as u64
            * (prism_render_material::OPTICAL_PROGRAM_ROW_WORDS * 4) as u64,
        optical_nodes: Some(execution_snapshot.optical_node_buffer()),
        optical_nodes_size_bytes: execution_snapshot.optical_node_rows().len() as u64
            * (prism_render_material::OPTICAL_NODE_ROW_WORDS * 4) as u64,
        material_version: material_snapshot.execution_table_version(),
        execution_version: execution_snapshot.version(),
        material_epoch: material_snapshot.material_epoch(),
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    lighting.set_composite_material_resources(Some(test_composite_material_resources(
        &runtime,
        &material_snapshot,
        &execution_snapshot,
    )));

    // The shadow planner is fed the same sun the evaluator shades with, plus the
    // camera the cascade fit is centred on.
    let shadow_plan: ShadowFramePlan = ShadowFramePolicy::default().plan_with_punctuals(
        prism_math::Vec3::new(CAMERA_POSITION[0], CAMERA_POSITION[1], CAMERA_POSITION[2]),
        &[ShadowDirectional {
            direction_to_light: prism_math::Vec3::new(sun[0], sun[1], sun[2]),
            cast_shadows: true,
        }],
        &[],
        &[],
        &[],
    );
    assert!(
        shadow_plan.is_active(),
        "the fitted sun must publish a shadow block: {:?}",
        shadow_plan.fallback
    );
    let uniforms = &shadow_plan.uniforms;
    assert_eq!(
        uniforms.directional_count, 1,
        "slot 0 shadows directional row 0"
    );
    assert!(uniforms.cascade_count > 0, "at least one cascade was fitted");
    // The receiver is the hit point on the triangle's plane.
    let receiver = prism_math::Vec3::new(0.0, 0.0, -1.0);
    let distance = (receiver - prism_math::Vec3::new(CAMERA_POSITION[0], CAMERA_POSITION[1], CAMERA_POSITION[2]))
        .length();
    // The composite's own selection, reproduced: stop at the first enabled
    // cascade whose far split still contains the receiver, i.e. the tightest map
    // fitted for this distance.
    let mut chosen: Option<usize> = None;
    for index in 0..uniforms.cascade_count as usize {
        let candidate = uniforms.cascades[index];
        if candidate.enabled > 0.5 && distance <= candidate.split_far {
            chosen = Some(index);
            break;
        }
    }
    let chosen = chosen.unwrap_or_else(|| {
        panic!(
            "a receiver {distance} from the camera must fall inside one of the {} fitted cascades",
            uniforms.cascade_count
        )
    });
    let slot = uniforms.cascades[chosen];
    // The selection has to be the *tight* one: the receiver fits this cascade and
    // does not fit any cascade below it, so a run that resolved to the widest
    // resident map (the old, non-breaking loop) fails here instead of quietly
    // shading the hit out of the coarsest texels.
    assert!(
        distance <= slot.split_far,
        "the receiver must fit the resolved cascade: distance {distance}, split_far {}",
        slot.split_far
    );
    if chosen > 0 {
        assert!(
            distance > uniforms.cascades[chosen - 1].split_far,
            "cascade {chosen} was not the tightest fit: distance {distance}, tighter split_far {}",
            uniforms.cascades[chosen - 1].split_far
        );
    }
    let caster_layer = slot.layer_base as u32 + chosen as u32;
    assert!(
        shadow_plan.layer_count > caster_layer,
        "the atlas must span the resolved cascade's layer"
    );
    let matrix = prism_math::Mat4::from_cols_array(
        &shadow_plan.matrices[chosen * 16..chosen * 16 + 16]
            .try_into()
            .expect("one 4x4 cascade matrix"),
    );
    let project = |world: prism_math::Vec3| {
        let clip = matrix * world.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        prism_math::Vec3::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z)
    };
    let hit = project(receiver);
    assert!(
        hit.x >= 0.0 && hit.x <= 1.0 && hit.y >= 0.0 && hit.y <= 1.0 && hit.z >= 0.0 && hit.z <= 1.0,
        "the receiver must project inside the cascade: {hit:?}"
    );
    let caster_depth = project(receiver + prism_math::Vec3::new(sun[0], sun[1], sun[2]) * CASTER_DISTANCE).z;
    // `N·L` is 1, so the slope term is zero and the shader compares against
    // `hit.z - depth_bias`.
    let reference = hit.z - slot.depth_bias;
    assert!(
        caster_depth <= reference,
        "the caster {caster_depth} must stand in front of the biased receiver {reference}"
    );

    let device = runtime.device();
    let queue = runtime.queue();
    // A depth atlas cannot be uploaded, so it is established the way the caster
    // pass establishes it: a clear of the array to the far value, then a clear of
    // the resolved cascade's layer to the caster plane's depth.
    let bake_atlas = |caster: Option<(u32, f32)>| -> (rhi::TextureId, rhi::TextureViewId) {
        let texture = device.create_texture(&rhi::TextureDescriptor {
            label: Some("gi-hit-cascade-atlas".into()),
            size: Extent3d {
                width: ATLAS_EDGE,
                height: ATLAS_EDGE,
                depth_or_array_layers: shadow_plan.layer_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: rhi::TextureDimension::D2,
            format: rhi::TextureFormat::Depth32Float,
            usage: rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::RENDER_ATTACHMENT,
        });
        let array_view = device.create_texture_view(
            texture,
            &rhi::TextureViewDescriptor {
                label: Some("gi-hit-cascade-atlas-array".into()),
                dimension: rhi::TextureViewDimension::D2Array,
                ..rhi::TextureViewDescriptor::default()
            },
        );
        let mut encoder = rhi::CommandEncoder::new();
        for layer in 0..shadow_plan.layer_count {
            let clear = match caster {
                Some((caster_layer, depth)) if caster_layer == layer => depth,
                _ => 1.0,
            };
            let layer_view = device.create_texture_view(
                texture,
                &rhi::TextureViewDescriptor {
                    label: Some("gi-hit-cascade-atlas-layer".into()),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                    ..rhi::TextureViewDescriptor::default()
                },
            );
            encoder.push_render_pass(
                rhi::RenderPassDescriptor {
                    label: Some("gi-hit-cascade-atlas-layer".into()),
                    color_attachments: Vec::new(),
                    depth_stencil_attachment: Some(rhi::DepthStencilAttachment {
                        view: layer_view,
                        depth: Some(rhi::DepthOperations {
                            load: rhi::DepthLoadOp::Clear(clear),
                            store: rhi::StoreOp::Store,
                        }),
                        stencil: None,
                    }),
                },
                Vec::new(),
            );
        }
        queue.submit(&[encoder.finish()]);
        (texture, array_view)
    };
    let (_caster_atlas, caster_view) = bake_atlas(Some((caster_layer, caster_depth)));
    let (_empty_atlas, empty_view) = bake_atlas(None);
    assert!(runtime.wait_idle(), "the fixture atlases clear on GPU");
    let comparison = device.create_sampler(&rhi::SamplerDescriptor {
        compare: Some(rhi::CompareFunction::LessEqual),
        ..rhi::SamplerDescriptor::default()
    });
    // The composite samples `camera_view.position` out of this exact block; the
    // evaluator binds the same 16 bytes at group 0 binding 3.
    let camera_buffer = device.create_buffer(&BufferDescriptor::new(
        crate::lighting_gpu::CAMERA_VIEW_BYTES,
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    ));
    runtime.queue().write_buffer(
        camera_buffer,
        0,
        bytemuck::cast_slice(&[CAMERA_POSITION[0], CAMERA_POSITION[1], CAMERA_POSITION[2], 0.0]),
    );

    let owner = Arc::new(
        crate::material::MaterialFrameSnapshotBundle::new(
            material_snapshot.clone(),
            execution_snapshot.clone(),
        )
        .expect("coherent material frame"),
    );
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum ShadowState {
        NoBlock,
        NoCamera,
        Caster,
        ClearedCaster,
    }
    let lobe_budget = device.create_buffer(&BufferDescriptor::new(
        32,
        BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    ));
    runtime
        .queue()
        .write_buffer(lobe_budget, 0, bytemuck::cast_slice(&[0u32; 8]));
    let mut readings = Vec::new();
    for state in [
        ShadowState::NoBlock,
        ShadowState::NoCamera,
        ShadowState::Caster,
        ShadowState::ClearedCaster,
    ] {
        let mut evaluator = NativeGiMaterialEvaluatorInput::from_material_bundle(&owner)
            .with_scene_lighting(&extracted)
            .with_lobe_sample_budget(lobe_budget);
        match state {
            ShadowState::NoBlock => {}
            ShadowState::NoCamera => {
                // A published cascade set with no camera: the band has to refuse
                // before it reads the map, so this frame is the pre-shadow frame.
                evaluator = evaluator
                    .with_frame_shadow(shadow_plan)
                    .with_shadow_atlas(caster_view, comparison);
            }
            ShadowState::Caster => {
                evaluator = evaluator
                    .with_frame_shadow(shadow_plan)
                    .with_shadow_atlas(caster_view, comparison)
                    .with_camera_view(camera_buffer);
            }
            ShadowState::ClearedCaster => {
                evaluator = evaluator
                    .with_frame_shadow(shadow_plan)
                    .with_shadow_atlas(empty_view, comparison)
                    .with_camera_view(camera_buffer);
            }
        }
        let lighting_pass = lighting
            .target_pass(&plan, &target, &runtime, [0.0; 3], material_bindings, None)
            .expect("GI surface admits its target-aware recipe");
        let hit_output = device.create_buffer(&BufferDescriptor::new(
            crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES,
            BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        ));
        let mut trace = LightingTraceGpu::new(device_handle.clone());
        let recorder = trace
            .prepare_graph_with_material_evaluator(
                runtime.queue(),
                &BorrowedPackedTraceScene::from(&packed_scene),
                &rays,
                hit_output,
                crate::lighting_trace_gpu::HOST_TRACE_OUTPUT_BYTES,
                Some(lighting_pass.gi_candidate_target()),
                Some(evaluator),
                None,
            )
            .expect("material evaluator, cascade atlas, and GI targets prepare");
        let queues = RenderQueues::new();
        let functions = DrawFunctions::new();
        let mut graph = crate::frame::target_graph_with_trace(
            &target,
            &queues,
            &functions,
            Some(lighting_pass),
            Some(recorder),
        );
        graph.retain_external_owner(material_snapshot.external_owner());
        graph.retain_external_owner(execution_snapshot.external_owner());
        let stages = *graph
            .blackboard()
            .get::<crate::frame::FrameGraphStages>()
            .expect("host frame graph publishes its stage receipt");
        stages.assert_contract();
        assert_eq!(stages.trace_dispatches, 1);
        assert_eq!(stages.gi_recipes, 1);
        let recorded = graph
            .execute(runtime.device(), runtime.queue())
            .expect("offscreen host graph submits on the physical GPU");
        assert!(runtime.wait_idle(), "host graph GPU work completes");
        drop(recorded);
        let gi = runtime
            .queue()
            .read_buffer(
                lighting.gi_output_buffer(),
                crate::lighting_gpu::OUTPUT_BYTES,
            )
            .expect("host graph GI output readback must complete")
            .chunks_exact(4)
            .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("f32-sized output")))
            .collect::<Vec<_>>();
        readings.push((state, gi));
    }

    let baseline = &readings[0].1;
    let no_camera = &readings[1].1;
    let shadowed = &readings[2].1;
    let cleared = &readings[3].1;
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u32>>()
    };
    let digest = |values: &[f32]| {
        values
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |accumulator, value| {
                (accumulator ^ u64::from(value.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
            })
    };
    eprintln!(
        "GI lane (cascade atlas, cascade {chosen} of {} at layer {caster_layer} of layer_base {}, caster depth {caster_depth}, receiver depth {}): unshadowed {:?} digest {:#018x}, no-camera {:?} digest {:#018x}, caster {:?} digest {:#018x}, cleared {:?} digest {:#018x}",
        uniforms.cascade_count,
        slot.layer_base,
        hit.z,
        &baseline[..4],
        digest(baseline),
        &no_camera[..4],
        digest(no_camera),
        &shadowed[..4],
        digest(shadowed),
        &cleared[..4],
        digest(cleared),
    );

    assert!(
        baseline.iter().any(|channel| *channel > 0.0),
        "the unshadowed frame must carry the sun: {baseline:?}"
    );
    for channel in 0..3 {
        let lit = baseline[channel];
        let dark = shadowed[channel];
        assert!(
            lit > 1.0e-6,
            "channel {channel}: the unshadowed frame must carry a measurable signal, got {lit}"
        );
        assert!(
            dark < lit * 1.0e-3,
            "channel {channel}: a caster in the resolved cascade must darken the GI lane \
             (lit {lit}, shadowed {dark})"
        );
        assert!(dark >= 0.0, "channel {channel}: radiance cannot go negative");
    }
    // A frame that cannot name the camera is the frame the code produced before
    // the cascade band existed: bit-for-bit, not merely within tolerance.
    assert_eq!(
        bits(no_camera),
        bits(baseline),
        "a cascade set without a camera must leave the lane bit-identical to the no-shadow frame \
         (no-camera {no_camera:?}, baseline {baseline:?})"
    );
    // Clearing the resolved cascade is likewise the pre-shadow frame.
    assert_eq!(
        bits(cleared),
        bits(baseline),
        "an unoccluded frame must reproduce the no-shadow-block frame bit for bit \
         (cleared {cleared:?}, baseline {baseline:?})"
    );
}
