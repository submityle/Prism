//! Native non-empty scene lifecycle acceptance.
//!
//! The test uses a real wgpu device and queue.  The queue wrapper delays only
//! Prism's completion proof, so the first frame can be read back from hardware
//! while a resize still has to fail closed until that proof is released.
#![forbid(unsafe_code)]

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use prism_app::App;
use prism_asset::{AssetId, Assets};
use prism_ecs::prelude::Entity;
use prism_math::{Aabb3, Frustum, Mat4, Plane, Vec3};
use prism_mesh::{Indices, Mesh, MeshVertexAttribute, VertexAttributeValues};
use prism_render_app::surface_view_targets::{SurfaceViewTargetKey, SurfaceViewTargets};
use prism_render_app::visibility::{
    sync_scene, GeometryHandle, LocalBounds, PrismCamera, PrismFrustum, PrismRenderScene,
    PrismRenderable, PrismVisibilityPlugin,
};
use prism_render_app::{
    LightingLightScene, NativeFrameExecution, NativeFramePhase, PrismRenderPlugin, RenderApp,
    RenderAppConfig, RenderFrameStats, RenderMaterials, RenderRuntimeResource, SceneRegistry,
    VisibilityWorkList,
};
use prism_render_architecture::geometry::{
    GeometryLodRecord, GeometryPrimitiveKind, GeometryRecord,
};
use prism_render_architecture::gpu_scene::{SceneHandle, SceneMaterialHandle};
use prism_render_architecture::lighting::{
    LightClass, LightClassification, LightEmission, LightGeometry, LightMobility, LightRecord,
    LightUnit,
};
use prism_render_architecture::reference_pt::{layered::TerminalResponse, Vec3 as ReferenceVec3};
use prism_render_architecture::shader_package::{
    ArtifactDigest, ManifestExpectation, ModuleId, PermutationSpace, ShaderPackageId,
    ShaderPackageManifest, ShaderPackageRegistry, ShaderPackageVariantManifest,
};
use prism_render_driver as rhi;
use prism_render_driver::{Adapter, FrameSync, Instance, PrimitiveTopology, RenderQueue};
use prism_render_driver_wgpu::{
    require_hardware_gpu, WgpuAdapter, WgpuDevice, WgpuInstance, WgpuQueue, WgpuSurface,
};
use prism_render_material::{
    fallback_material_record, BlendDomain, BuiltinProgram, ChannelMask, ClosureKind,
    ClosureSchemaId, CompiledEntry, DynamicChannels, ExecutionFamily, GpuSurfaceParameters,
    MaterialExecutionTables, MaterialGraph, MaterialNode, MaterialNodeId, MaterialValue,
    OpticalGraph, OpticalGraphBuilder, OpticalNode, OpticalNodeId, OpticalOp, OpticalProgram,
    OpticalTerminalPayload, ProgramId, ProgramRef, ResponseMaskSource, ShadingPlan,
};
use prism_render_material_authoring::{
    parse_materialx, MaterialArtifact, MaterialArtifactRequest, OpticalParameterPayload,
    OpticalParameterSchema, OpticalParameterValue, SchemaAwareTerminalResolver,
};
use prism_render_shading::{
    evaluate_principled_direct_channels_with_budget, principled_pre,
    surface_sample_from_parameters, DirectLightSample, LobeSampleBudget, ShadingFrame,
};
use prism_render_visibility::{
    GeometryLod, GeometryLodChain, GpuRenderWorkItem, RenderPassMask, VisibilityStageMask,
    WorkSortKey,
};
use prism_transform::{GlobalTransform, Transform};

const INITIAL_WIDTH: u32 = 8;
const INITIAL_HEIGHT: u32 = 8;
const RESIZED_WIDTH: u32 = 4;
const RESIZED_HEIGHT: u32 = 6;

#[derive(Default)]
struct CompletionGate {
    released: AtomicBool,
    callbacks: Mutex<Vec<Box<dyn FnOnce() + Send + 'static>>>,
    pipelines: Mutex<Vec<SubmittedPipeline>>,
    /// Every submitted compute dispatch with the frame-graph pass it ran in.
    ///
    /// `SetPipeline` only carries the pipeline id, and the test-side device
    /// never sees the pipeline's creation label, so the pass label is the only
    /// runtime identity a dispatch exposes. Tests that assert *which* dispatches
    /// ran read it from here instead of guessing from ids.
    compute_passes: Mutex<Vec<(rhi::ComputePipelineId, Option<String>)>>,
    texture_writes: Mutex<Vec<(rhi::TextureWrite, usize)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubmittedPipeline {
    Compute(rhi::ComputePipelineId),
    Render(rhi::RenderPipelineId),
}

impl CompletionGate {
    fn record_pipelines(&self, buffers: &[rhi::CommandBuffer]) {
        let mut pipelines = self.pipelines.lock().expect("submitted pipeline lock");
        let mut compute_passes = self
            .compute_passes
            .lock()
            .expect("submitted compute pass lock");
        for buffer in buffers {
            for pass in &buffer.passes {
                match pass {
                    rhi::Pass::Compute { label, commands } => {
                        for command in commands {
                            if let rhi::ComputeCommand::SetPipeline(pipeline) = command {
                                pipelines.push(SubmittedPipeline::Compute(*pipeline));
                                compute_passes.push((*pipeline, label.clone()));
                            }
                        }
                    }
                    rhi::Pass::Render { commands, .. } => {
                        for command in commands {
                            if let rhi::RenderCommand::SetPipeline(pipeline) = command {
                                pipelines.push(SubmittedPipeline::Render(*pipeline));
                            }
                        }
                    }
                    rhi::Pass::Transfer { .. } => {}
                }
            }
        }
    }

    fn take_pipelines(&self) -> Vec<SubmittedPipeline> {
        core::mem::take(&mut *self.pipelines.lock().expect("submitted pipeline lock"))
    }

    fn take_compute_passes(&self) -> Vec<(rhi::ComputePipelineId, Option<String>)> {
        core::mem::take(
            &mut *self
                .compute_passes
                .lock()
                .expect("submitted compute pass lock"),
        )
    }

    fn take_texture_writes(&self) -> Vec<(rhi::TextureWrite, usize)> {
        core::mem::take(&mut *self.texture_writes.lock().expect("texture upload lock"))
    }
    fn is_released(&self) -> bool {
        self.released.load(Ordering::Acquire)
    }

    fn block(&self) {
        self.released.store(false, Ordering::Release);
    }

    fn release(&self, queue: &WgpuQueue) {
        self.released.store(true, Ordering::Release);
        let callbacks = self
            .callbacks
            .lock()
            .expect("completion callback lock")
            .drain(..)
            .collect::<Vec<_>>();
        for callback in callbacks {
            queue.on_submitted_work_done(callback);
        }
    }

    fn register(&self, queue: &WgpuQueue, callback: Box<dyn FnOnce() + Send + 'static>) {
        if self.is_released() {
            queue.on_submitted_work_done(callback);
            return;
        }
        let mut callbacks = self.callbacks.lock().expect("completion callback lock");
        if self.is_released() {
            drop(callbacks);
            queue.on_submitted_work_done(callback);
        } else {
            callbacks.push(callback);
        }
    }
}

struct DelayedQueue {
    inner: WgpuQueue,
    gate: Arc<CompletionGate>,
}

impl DelayedQueue {
    fn read_texture_rgba16f(
        &self,
        texture: rhi::TextureId,
        width: u32,
        height: u32,
    ) -> Result<Vec<[f32; 4]>, rhi::ReadbackError> {
        self.inner.read_texture_rgba16f(texture, width, height)
    }

    fn read_texture_rgba8(
        &self,
        texture: rhi::TextureId,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, rhi::ReadbackError> {
        self.inner.read_texture_rgba8(texture, width, height)
    }
}

impl RenderQueue for DelayedQueue {
    fn write_buffer(&self, buffer: rhi::BufferId, offset: u64, data: &[u8]) {
        self.inner.write_buffer(buffer, offset, data);
    }

    fn write_texture(
        &self,
        destination: rhi::TextureWrite,
        data: &[u8],
        layout: rhi::ImageDataLayout,
    ) {
        self.gate
            .texture_writes
            .lock()
            .expect("texture upload lock")
            .push((destination, data.len()));
        self.inner.write_texture(destination, data, layout);
    }

    fn submit(&self, command_buffers: &[rhi::CommandBuffer]) {
        self.gate.record_pipelines(command_buffers);
        self.inner.submit(command_buffers);
    }

    fn request_buffer_readback(
        &self,
        ranges: &[rhi::BufferReadbackRange],
        max_bytes: u64,
    ) -> Result<Box<dyn rhi::BufferReadback>, rhi::BufferReadbackError> {
        self.inner.request_buffer_readback(ranges, max_bytes)
    }
}

impl FrameSync for DelayedQueue {
    fn submit_tracked(&self, command_buffers: &[rhi::CommandBuffer]) -> rhi::CompletionToken {
        self.gate.record_pipelines(command_buffers);
        Box::new(self.inner.submit_tracked(command_buffers))
    }

    fn wait_for(&self, token: &(dyn core::any::Any + Send + Sync)) -> bool {
        self.gate.is_released() && self.inner.wait_for(token)
    }

    fn wait_idle(&self) -> bool {
        self.gate.is_released() && self.inner.wait_idle()
    }

    fn on_submitted_work_done(&self, callback: Box<dyn FnOnce() + Send + 'static>) {
        self.gate.register(&self.inner, callback);
    }
}

struct DelayedInstance {
    inner: WgpuInstance,
    gate: Arc<CompletionGate>,
    hardware_only: bool,
}

impl DelayedInstance {
    fn new(gate: Arc<CompletionGate>, hardware_only: bool) -> Self {
        Self {
            inner: WgpuInstance::new(),
            gate,
            hardware_only,
        }
    }

    fn adapters(&self) -> Vec<WgpuAdapter> {
        <WgpuInstance as Instance>::enumerate_adapters(&self.inner)
    }
}

impl Instance for DelayedInstance {
    type Adapter = WgpuAdapter;
    type Device = WgpuDevice;
    type Queue = DelayedQueue;
    type Surface = WgpuSurface;

    fn enumerate_adapters(&self) -> Vec<Self::Adapter> {
        self.adapters()
    }

    fn request_adapter(&self, options: &rhi::RequestAdapterOptions) -> Option<Self::Adapter> {
        if self.hardware_only {
            self.adapters().into_iter().find(|adapter| {
                matches!(
                    adapter.info().device_type,
                    rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
                )
            })
        } else {
            <WgpuInstance as Instance>::request_adapter(&self.inner, options)
        }
    }

    fn request_adapter_for_surface(
        &self,
        options: &rhi::RequestAdapterOptions,
        _surface: &Self::Surface,
    ) -> Option<Self::Adapter> {
        self.request_adapter(options)
    }

    fn create_device(
        &self,
        adapter: &Self::Adapter,
        descriptor: &rhi::DeviceDescriptor,
    ) -> Result<(Self::Device, Self::Queue), rhi::DeviceError> {
        let (device, queue) =
            <WgpuInstance as Instance>::create_device(&self.inner, adapter, descriptor)?;
        Ok((
            device,
            DelayedQueue {
                inner: queue,
                gate: Arc::clone(&self.gate),
            },
        ))
    }

    fn create_surface<W>(
        &self,
        _window: Arc<W>,
        _device: &Self::Device,
        _queue: &Self::Queue,
    ) -> Result<Self::Surface, rhi::SurfaceError>
    where
        W: raw_window_handle::HasWindowHandle
            + raw_window_handle::HasDisplayHandle
            + Send
            + Sync
            + 'static,
    {
        Err(rhi::SurfaceError::Unsupported)
    }
}

struct SceneFixture {
    camera: Entity,
    material: SceneMaterialHandle,
}

fn broad_frustum() -> PrismFrustum {
    PrismFrustum(Frustum::from_planes([
        Plane::new(Vec3::X, 10.0),
        Plane::new(-Vec3::X, 10.0),
        Plane::new(Vec3::Y, 10.0),
        Plane::new(-Vec3::Y, 10.0),
        Plane::new(Vec3::Z, 10.0),
        Plane::new(-Vec3::Z, 10.0),
    ]))
}

fn scene_fixture(app: &mut App) -> SceneFixture {
    scene_fixture_with_material(
        app,
        ShadingPlan::single_builtin(BuiltinProgram::Unlit),
        MaterialExecutionTables::builtin(),
        DynamicChannels {
            wetness: 0.5,
            ..DynamicChannels::NONE
        },
        None,
    )
}

fn full_openpbr_surface() -> GpuSurfaceParameters {
    GpuSurfaceParameters {
        base_color: [0.37, 0.22, 0.61, 1.0],
        emission_color: [0.08, 0.12, 0.2, 1.0],
        emission_luminance: 0.35,
        base_metalness: 0.15,
        specular_roughness: 0.32,
        specular_weight: 0.82,
        ambient_occlusion: 0.91,
        base_weight: 0.86,
        base_diffuse_roughness: 0.41,
        specular_color: [0.91, 0.82, 0.73, 1.0],
        specular_ior: 1.6,
        geometry_opacity: 1.0,
        transmission_weight: 0.18,
        thickness: 0.7,
        coat_weight: 0.34,
        coat_roughness: 0.21,
        coat_ior: 1.45,
        coat_color: [0.96, 0.88, 0.78, 1.0],
        coat_roughness_anisotropy: 0.37,
        coat_darkening: 0.23,
        anisotropy: 0.42,
        anisotropy_rotation: 0.17,
        fuzz_weight: 0.27,
        fuzz_roughness: 0.63,
        fuzz_color: [0.78, 0.84, 0.93, 1.0],
        subsurface_weight: 0.22,
        subsurface_color: [0.92, 0.48, 0.31, 1.0],
        subsurface_radius: 0.74,
        subsurface_radius_scale: [0.9, 0.62, 0.33, 1.0],
        subsurface_scatter_anisotropy: -0.18,
        index_of_refraction: 1.48,
        transmission_dispersion_scale: 0.24,
        transmission_color: [0.84, 0.93, 1.0, 1.0],
        transmission_scatter: [0.12, 0.19, 0.24, 1.0],
        thin_film_weight: 0.31,
        thin_film_thickness: 0.42,
        thin_film_ior: 1.38,
        transmission_scatter_anisotropy: 0.16,
        transmission_dispersion_abbe_number: 28.0,
        ..GpuSurfaceParameters::default()
    }
}

fn full_openpbr_closure_mask() -> u32 {
    [
        ClosureKind::Diffuse,
        ClosureKind::Emission,
        ClosureKind::ClearCoat,
        ClosureKind::Sheen,
        ClosureKind::Subsurface,
        ClosureKind::Transmission,
    ]
    .into_iter()
    .fold(0_u32, |mask, kind| mask | (1_u32 << kind as u32))
}

fn scene_fixture_with_material(
    app: &mut App,
    response_plan: ShadingPlan,
    execution_tables: MaterialExecutionTables,
    dynamic_channels: DynamicChannels,
    optical_program: Option<OpticalProgram>,
) -> SceneFixture {
    scene_fixture_with_surface(
        app,
        response_plan,
        execution_tables,
        dynamic_channels,
        optical_program,
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            ..GpuSurfaceParameters::default()
        },
        1 << ClosureKind::Diffuse as u32,
    )
}

fn scene_fixture_with_surface(
    app: &mut App,
    response_plan: ShadingPlan,
    execution_tables: MaterialExecutionTables,
    dynamic_channels: DynamicChannels,
    optical_program: Option<OpticalProgram>,
    surface: GpuSurfaceParameters,
    closure_mask: u32,
) -> SceneFixture {
    scene_fixture_with_record(app, execution_tables, dynamic_channels, |material| {
        let mut record = fallback_material_record(material, 1);
        record.response_plan = response_plan;
        record.optical_program = optical_program;
        record.closure_mask = closure_mask;
        record.surface = surface;
        record
    })
}

fn scene_fixture_with_record(
    app: &mut App,
    execution_tables: MaterialExecutionTables,
    dynamic_channels: DynamicChannels,
    make_record: impl FnOnce(SceneMaterialHandle) -> prism_render_material::MaterialRecord,
) -> SceneFixture {
    let mesh = Mesh::new(PrimitiveTopology::TriangleList)
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Position", rhi::VertexFormat::Float32x3, 0),
            VertexAttributeValues::Float32x3(vec![
                [-0.5, -0.5, 0.0],
                [0.5, -0.5, 0.0],
                [0.5, 0.5, 0.0],
                [-0.5, 0.5, 0.0],
            ]),
        )
        .expect("positions fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Normal", rhi::VertexFormat::Float32x3, 1),
            VertexAttributeValues::Float32x3(vec![[0.0, 0.0, 1.0]; 4]),
        )
        .expect("normals fit")
        .with_attribute(
            MeshVertexAttribute::new("Vertex_Uv", rhi::VertexFormat::Float32x2, 2),
            VertexAttributeValues::Float32x2(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        )
        .expect("UVs fit")
        .indexed(Indices::Uint16(vec![0, 1, 2, 0, 2, 3]));
    let mut meshes = Assets::new();
    let mesh_id: AssetId<Mesh> = meshes.insert(mesh).id();
    app.world_mut().insert_resource(meshes);

    let geometry = GeometryHandle::new(1, 1);
    let material = app
        .sub_app_mut(RenderApp)
        .expect("the native render sub-app")
        .world
        .resource_mut::<RenderMaterials>()
        .registry_mut()
        .allocate()
        .expect("the native material fixture allocates a stable handle");
    let record = make_record(material);
    assert_eq!(record.handle, material);
    let has_mask_blend = matches!(record.response_plan, ShadingPlan::MaskBlend { .. });
    let has_lit_program = matches!(
        record.response_plan,
        ShadingPlan::Single {
            program: ProgramRef::Builtin(BuiltinProgram::Lit)
        }
    );
    let has_optical_program = record.optical_program.is_some();
    {
        let scene = app.world_mut().resource_mut::<PrismRenderScene>();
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
            .publish_material_bundle(record, dynamic_channels, execution_tables)
            .expect("material bundle publishes");
    }

    // The Lit/NPR composition slice needs a nonzero direct-light sample; keep
    // the light in the main-world canonical lighting scene so extraction owns
    // the same path as production content.
    if has_mask_blend || has_lit_program {
        app.insert_resource(LightingLightScene::default());
        app.world_mut()
            .resource_mut::<LightingLightScene>()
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
            .expect("MaskBlend fixture publishes a directional light");
    }

    let camera_transform = if has_optical_program || has_lit_program {
        GlobalTransform::from_transform(&Transform::from_xyz(0.0, 0.0, 2.0))
    } else {
        GlobalTransform::IDENTITY
    };
    let camera = app.world_mut().spawn((
        PrismCamera::new(Mat4::IDENTITY, [0, 0, INITIAL_WIDTH, INITIAL_HEIGHT]),
        broad_frustum(),
        camera_transform,
    ));
    let instance = app.world_mut().spawn((
        PrismRenderable::new(geometry, material),
        LocalBounds(Aabb3::from_center_half_extents(
            Vec3::ZERO,
            Vec3::splat(0.5),
        )),
        GlobalTransform::from_transform(&Transform::from_xyz(0.0, 0.0, 0.0)),
        prism_render_app::visibility::PrismViewVisibility::default(),
    ));
    sync_scene(app.world_mut());
    let scene_handle = app
        .world()
        .resource::<PrismRenderScene>()
        .handle_for(instance)
        .expect("the renderable receives a stable native scene identity");
    assert_eq!(scene_handle, SceneHandle::new(1, 1));

    let render = app
        .sub_app_mut(RenderApp)
        .expect("the native render sub-app");
    render
        .world
        .resource_mut::<SceneRegistry>()
        .insert_geometry(GeometryRecord {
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
    render
        .world
        .resource_mut::<SceneRegistry>()
        .bind_geometry_mesh(geometry, mesh_id);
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

    SceneFixture { camera, material }
}

fn optical_layer_scene_material() -> (ShadingPlan, MaterialExecutionTables, OpticalProgram) {
    let mut builder = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(0x4f50_5449_4341_4c01);
    let top = builder
        .surface_with_content_hash(schema, 0x11)
        .expect("optical top terminal");
    let bottom = builder
        .surface_with_content_hash(schema, 0x22)
        .expect("optical bottom terminal");
    let interface = builder.interface(1.0, 1.0).expect("unit interface");
    let medium = builder
        .medium([0.0, 0.0, 0.0], 0.0)
        .expect("clear optical medium");
    let root = builder
        .layer(top, bottom, interface, medium)
        .expect("optical layer");
    let optical = builder
        .finish(root, Default::default())
        .expect("admitted optical layer");

    let mut tables = MaterialExecutionTables::builtin();
    let optical_index = tables
        .register_optical_program_with_resolver(optical.clone(), &|schema, hash| {
            if schema != ClosureSchemaId::new(0x4f50_5449_4341_4c01) {
                return None;
            }
            match hash {
                0x11 => OpticalTerminalPayload::new([0.2; 3], [0.7; 3]).ok(),
                0x22 => OpticalTerminalPayload::new([0.1; 3], [0.8; 3]).ok(),
                _ => None,
            }
        })
        .expect("optical source is statically linkable");
    let response_plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
    let base = tables
        .binding_for_plan(&response_plan)
        .expect("builtin unlit binding");
    tables
        .register_plan_with_optical_program(
            response_plan.clone(),
            base.response_program_index,
            None,
            ExecutionFamily::SplitResponse,
            ChannelMask::default(),
            Some(optical_index),
        )
        .expect("optical plan enters the execution catalog");
    (response_plan, tables, optical)
}

struct QuadraticTransportSchema;

impl OpticalParameterSchema for QuadraticTransportSchema {
    fn evaluate(
        &self,
        payload: &OpticalParameterPayload,
    ) -> Result<TerminalResponse, prism_render_material_authoring::OpticalSchemaError> {
        let roughness = payload.scalar("roughness").ok_or_else(|| {
            prism_render_material_authoring::OpticalSchemaError::TypeMismatch {
                field: "roughness".into(),
            }
        })?;
        let reflectance = roughness * roughness;
        Ok(TerminalResponse::new(
            ReferenceVec3::splat(reflectance),
            ReferenceVec3::splat(1.0 - reflectance),
        ))
    }
}

fn optical_parameter_blend_scene_material() -> (ShadingPlan, MaterialExecutionTables, OpticalProgram)
{
    let document = parse_materialx(
        r#"<materialx><nodegraph name="surface"><open_pbr_surface name="surface"/></nodegraph></materialx>"#,
    )
    .expect("parameter-blend surface parses");
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface"),
        [],
    )
    .expect("parameter-blend artifact builds");
    artifact.plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
    let output = MaterialNodeId(1);
    let schema = ClosureSchemaId::new(0x5041_5241_4d01);
    let left = OpticalNodeId::new(0);
    let right = OpticalNodeId::new(1);
    let weight = OpticalNodeId::new(2);
    let optical_root = OpticalNodeId::new(3);
    let optical_graph = OpticalGraph::new(
        vec![
            OpticalNode::new(
                left,
                OpticalOp::SurfaceClosure {
                    schema,
                    content_hash: 0x31,
                },
            ),
            OpticalNode::new(
                right,
                OpticalOp::SurfaceClosure {
                    schema,
                    content_hash: 0x32,
                },
            ),
            OpticalNode::new(weight, OpticalOp::ScalarConstant { value: 0.5 }),
            OpticalNode::new(
                optical_root,
                OpticalOp::ParameterBlend {
                    a: left,
                    b: right,
                    weight,
                },
            ),
        ],
        optical_root,
    )
    .expect("admitted parameter blend");
    artifact.procedural_graph = Some(MaterialGraph {
        nodes: std::collections::BTreeMap::from([
            (
                output,
                MaterialNode::Closure {
                    kind: prism_render_material::ClosureKind::Diffuse,
                    inputs: vec![MaterialNodeId(2)],
                },
            ),
            (
                MaterialNodeId(2),
                MaterialNode::Constant(MaterialValue::Scalar(1.0)),
            ),
        ]),
        output: Some(output),
        plan: Some(ShadingPlan::single_builtin(BuiltinProgram::Unlit)),
        optical_graph: Some(optical_graph),
        ..Default::default()
    });
    let mut resolver = SchemaAwareTerminalResolver::new();
    resolver
        .register_schema(schema, QuadraticTransportSchema)
        .expect("parameter-blend schema registration");
    resolver
        .register_terminal(
            schema,
            0x31,
            OpticalParameterPayload::new()
                .with_field("roughness", OpticalParameterValue::Scalar(0.0))
                .expect("left authored payload"),
        )
        .expect("left authored terminal registration");
    resolver
        .register_terminal(
            schema,
            0x32,
            OpticalParameterPayload::new()
                .with_field("roughness", OpticalParameterValue::Scalar(1.0))
                .expect("right authored payload"),
        )
        .expect("right authored terminal registration");
    let response = artifact
        .compile_runtime_response_with_optical_resolver(
            prism_render_architecture::gpu_scene::SceneMaterialHandle::new(1, 1),
            1,
            &resolver,
        )
        .expect("authoring artifact lowers parameter blend into static source");
    let optical = response
        .optical_program
        .clone()
        .expect("artifact response carries optical program");
    let source = response
        .optical_response_source
        .clone()
        .expect("artifact response carries static optical source");
    let response_plan = response.record.response_plan.clone();
    let mut tables = MaterialExecutionTables::builtin();
    let optical_index = tables
        .register_optical_program_with_sources(optical.clone(), source, None)
        .expect("authoring source is statically linkable");
    let base = tables
        .binding_for_plan(&response_plan)
        .expect("builtin unlit binding");
    tables
        .register_plan_with_optical_program(
            response_plan.clone(),
            base.response_program_index,
            None,
            ExecutionFamily::SplitResponse,
            ChannelMask::default(),
            Some(optical_index),
        )
        .expect("parameter-blend plan enters the execution catalog");
    (response_plan, tables, optical)
}

fn registered_scene_material() -> (ShadingPlan, MaterialExecutionTables) {
    let permutations = PermutationSpace::new([1]);
    let manifest = ShaderPackageManifest {
        id: ShaderPackageId::new("native-main-world-registered-response"),
        source_revision: "native-main-world-registered-response-v1".into(),
        entry_point: "main".into(),
        abi_version: prism_render_architecture::abi::AbiVersion::from_parts(1, 0),
        abi_hash: prism_render_architecture::abi::AbiHash::from_bytes(
            prism_render_material::response_source::RESPONSE_FUNCTION_ABI.as_bytes(),
        ),
        variants: ShaderPackageVariantManifest::from_digests(
            &permutations,
            [ArtifactDigest([0x41; 32])],
        )
        .expect("registered response manifest has one permutation"),
    };
    let compiled = CompiledEntry::from_response_wgsl(
        manifest.clone(),
        vec!["return RegisteredResponse(
                vec3<f32>(0.25, 0.50, 0.75),
                vec3<f32>(0.0),
                vec3<f32>(0.0),
                vec3<f32>(0.0),
                vec3<f32>(0.0),
                1.0
            );"
        .into()],
    )
    .expect("registered response source validates against the production ABI");
    let mut packages = ShaderPackageRegistry::new();
    packages
        .register_verified(compiled.artifact().clone())
        .expect("registered response artifact is verified");
    packages
        .validate(
            &manifest.id,
            &ManifestExpectation::new(manifest.abi_version, manifest.abi_hash),
        )
        .expect("registered response package satisfies the ABI");

    let mut tables = MaterialExecutionTables::new();
    let package = tables
        .register_package(&compiled, &packages)
        .expect("registered response package enters the execution table");
    let program = tables
        .register_program(
            ProgramRef::Registered(ProgramId(41)),
            &compiled,
            package,
            ModuleId(0),
            permutations,
        )
        .expect("registered response program enters the execution table");
    let plan = ShadingPlan::Single {
        program: ProgramRef::Registered(ProgramId(41)),
    };
    tables
        .register_plan(
            plan.clone(),
            program,
            None,
            ExecutionFamily::SplitResponse,
            ChannelMask::default(),
        )
        .expect("registered response plan enters the execution table");
    (plan, tables)
}

fn target_snapshot(app: &App) -> (SurfaceViewTargetKey, prism_render_app::RenderTarget) {
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let runtime = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>();
    let targets = render
        .world
        .resource::<SurfaceViewTargets<WgpuDevice>>()
        .iter(runtime.runtime())
        .next()
        .map(|(key, target)| (key, *target));
    targets.expect("camera-local target exists")
}

fn assert_mesh_readback(
    queue: &DelayedQueue,
    target: prism_render_app::RenderTarget,
    width: u32,
    height: u32,
) {
    let normals = queue
        .read_texture_rgba16f(target.normal_texture(), width, height)
        .expect("native resized normal readback must complete");
    let albedo = queue
        .read_texture_rgba8(target.albedo_texture(), width, height)
        .expect("native resized albedo readback must complete");
    let hdr = queue
        .read_texture_rgba16f(target.texture(), width, height)
        .expect("native composite HDR readback must complete");
    let center = ((height / 2) * width + width / 2) as usize;
    assert_eq!(normals[center], [0.0, 0.0, 1.0, 1.0]);
    assert_eq!(&albedo[center * 4..center * 4 + 4], &[255, 255, 255, 255]);
    for (channel, value) in hdr[center].into_iter().enumerate() {
        assert!(
            (value - 1.0).abs() <= 0.002,
            "native composite HDR channel {channel}: expected 1.0, got {value}"
        );
    }
}

fn center_response_readback(
    queue: &DelayedQueue,
    target: prism_render_app::RenderTarget,
    width: u32,
    height: u32,
) -> [f32; 16] {
    let center = ((height / 2) * width + width / 2) as usize;
    response_readback(queue, target)[center]
}

fn response_readback(
    queue: &DelayedQueue,
    target: prism_render_app::RenderTarget,
) -> Vec<[f32; 16]> {
    let bytes = queue
        .inner
        .read_buffer(
            target.surface_identity_buffer(),
            target.surface_identity_size_bytes(),
        )
        .expect("Native ResponseOutput readback must complete");
    let (pixels, remainder) = bytes.as_chunks::<{ 16 * size_of::<f32>() }>();
    assert!(remainder.is_empty(), "partial ResponseOutput row");
    pixels
        .iter()
        .map(|pixel| {
            let (words, _) = pixel.as_chunks::<{ size_of::<f32>() }>();
            core::array::from_fn(|index| f32::from_le_bytes(words[index]))
        })
        .collect()
}

fn require_adapter() -> Option<(Arc<CompletionGate>, DelayedInstance)> {
    let gate = Arc::new(CompletionGate::default());
    let instance = DelayedInstance::new(Arc::clone(&gate), require_hardware_gpu());
    let adapters = instance.adapters();
    if adapters.is_empty() {
        assert!(
            !require_hardware_gpu(),
            "PRISM_REQUIRE_GPU=1: no physical GPU adapter was found"
        );
        eprintln!("SKIPPED native lifecycle acceptance: no wgpu adapter");
        return None;
    }
    if require_hardware_gpu() {
        assert!(
            adapters.iter().any(|adapter| {
                matches!(
                    adapter.info().device_type,
                    rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
                )
            }),
            "PRISM_REQUIRE_GPU=1: no physical GPU adapter was found"
        );
    }
    Some((gate, instance))
}

#[test]
fn native_nonempty_resize_preserves_old_target_until_completion_then_reclaims_it() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let fixture = scene_fixture(&mut app);

    // The execution-table upload is a real queue publication. Warm that cold
    // material generation once with completion open, then close the gate so
    // the frame under test still exercises deferred submission retirement.
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        gate.release(&queue.inner);
    }
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let materials = render.world.resource::<RenderMaterials>();
        assert_eq!(
            materials
                .registry()
                .record_at(fixture.material.index)
                .expect("main-world material extraction must publish the native row")
                .handle,
            fixture.material
        );
        assert_eq!(
            materials
                .registry()
                .dynamic_channels_at(fixture.material.index),
            DynamicChannels {
                wetness: 0.5,
                ..DynamicChannels::NONE
            },
            "dynamic channels must cross the main/render world boundary"
        );
    }
    {
        let render = app.sub_app_mut(RenderApp).expect("native render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle(),
            "the cold execution-table upload must complete before the deferred frame"
        );
    }
    gate.block();
    {
        let render = app.sub_app_mut(RenderApp).expect("native render sub-app");
        render.world.insert_resource(RenderFrameStats::default());
        render
            .world
            .insert_resource(NativeFrameExecution::default());
    }

    app.update();
    let (old_key, old_target) = target_snapshot(&app);
    let first_stats = app
        .get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<RenderFrameStats>();
    assert_eq!(first_stats.draws_queued, 1, "the native mesh was queued");
    assert_eq!(
        first_stats.draws_recorded, 1,
        "the native mesh was recorded"
    );
    let first_lifecycle = app
        .get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<NativeFrameExecution>();
    assert!(matches!(
        first_lifecycle.phase(),
        NativeFramePhase::Submitted | NativeFramePhase::Completed
    ));
    assert_eq!(first_lifecycle.graph_count(), 1);
    assert!(first_lifecycle.compiled_passes() > 0);
    assert!(first_lifecycle.prepared_passes() > 0);
    assert!(first_lifecycle.recorded_passes() > 0);
    assert_eq!(first_lifecycle.submissions(), 1);
    assert_eq!(old_key.width, INITIAL_WIDTH);
    assert_eq!(old_key.height, INITIAL_HEIGHT);
    assert_eq!(old_target.viewport().extent().width, INITIAL_WIDTH);
    assert_eq!(old_target.viewport().extent().height, INITIAL_HEIGHT);
    let first_queue = app
        .get_sub_app(RenderApp)
        .expect("native render sub-app")
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    assert_mesh_readback(&first_queue, old_target, INITIAL_WIDTH, INITIAL_HEIGHT);
    assert!(
        !gate.is_released(),
        "the first submission is still logically in flight"
    );

    app.world_mut()
        .get_mut::<PrismCamera>(fixture.camera)
        .expect("fixture camera")
        .viewport = [0, 0, RESIZED_WIDTH, RESIZED_HEIGHT];
    app.update();

    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let blocked_stats = render.world.resource::<RenderFrameStats>();
    assert_eq!(blocked_stats.frames_submitted, 1);
    assert_eq!(blocked_stats.frames_failed, 1);
    assert_eq!(blocked_stats.frames_recorded(), 2);
    let blocked_lifecycle = render.world.resource::<NativeFrameExecution>();
    assert_eq!(blocked_lifecycle.phase(), NativeFramePhase::AdmissionFailed);
    assert_eq!(blocked_lifecycle.graph_count(), 0);
    assert_eq!(blocked_lifecycle.submissions(), 0);
    assert!(blocked_lifecycle.failure().is_some());
    let (blocked_key, blocked_target) = target_snapshot(&app);
    assert_eq!(
        blocked_key, old_key,
        "resize did not publish an unconfirmed target"
    );
    assert_eq!(blocked_target.texture(), old_target.texture());
    assert_eq!(
        render
            .world
            .resource::<SurfaceViewTargets<WgpuDevice>>()
            .quarantined_len(),
        0,
        "the old active target is not moved or reclaimed before completion"
    );
    let blocked_queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    assert_mesh_readback(&blocked_queue, old_target, INITIAL_WIDTH, INITIAL_HEIGHT);

    gate.release(&blocked_queue.inner);
    app.update();

    let (new_key, new_target) = target_snapshot(&app);
    let final_render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let final_stats = final_render.world.resource::<RenderFrameStats>();
    assert_eq!(final_stats.frames_submitted, 2);
    assert_eq!(final_stats.frames_failed, 1);
    // The rejected resize attempt still reaches queue admission, so it is
    // counted here even though graph recording remains fail-closed.
    assert_eq!(final_stats.draws_queued, 3);
    assert_eq!(final_stats.draws_recorded, 2);
    assert!(matches!(
        final_render
            .world
            .resource::<NativeFrameExecution>()
            .phase(),
        NativeFramePhase::Submitted | NativeFramePhase::Completed
    ));
    assert_eq!(new_key.width, RESIZED_WIDTH);
    assert_eq!(new_key.height, RESIZED_HEIGHT);
    assert_eq!(new_target.viewport().extent().width, RESIZED_WIDTH);
    assert_eq!(new_target.viewport().extent().height, RESIZED_HEIGHT);
    assert_ne!(new_target.texture(), old_target.texture());
    let final_queue = final_render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    assert_mesh_readback(&final_queue, new_target, RESIZED_WIDTH, RESIZED_HEIGHT);
    assert!(
        final_queue
            .read_texture_rgba16f(old_target.normal_texture(), INITIAL_WIDTH, INITIAL_HEIGHT)
            .is_err(),
        "the old target texture was reclaimed only after completion"
    );
}

#[test]
fn native_main_world_mask_blend_consumes_dynamic_channel_and_matches_endpoints() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let fixture = scene_fixture_with_material(
        &mut app,
        ShadingPlan::MaskBlend {
            left: ProgramRef::Builtin(BuiltinProgram::Lit),
            right: ProgramRef::Builtin(BuiltinProgram::Npr),
            mask: ResponseMaskSource::Channel("wetness".into()),
            domain: BlendDomain::DirectOnly,
        },
        MaterialExecutionTables::builtin_with_mask_blends(),
        DynamicChannels {
            wetness: 0.5,
            ..DynamicChannels::NONE
        },
        None,
    );

    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        gate.release(&queue.inner);
    }
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle(),
            "initial material/execution publication must complete"
        );
    }
    app.update();

    let sample = |app: &mut App, wetness: f32| {
        assert!(
            app.world_mut()
                .resource_mut::<PrismRenderScene>()
                .set_material_dynamic_channels(
                    fixture.material,
                    DynamicChannels {
                        wetness,
                        ..DynamicChannels::NONE
                    },
                ),
            "the main-world material must accept dynamic-channel updates"
        );
        app.update();
        let (key, target) = target_snapshot(app);
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        let hdr = queue
            .read_texture_rgba16f(target.texture(), key.width, key.height)
            .expect("MaskBlend HDR readback must complete");
        let center = ((key.height / 2) * key.width + key.width / 2) as usize;
        (
            hdr[center],
            center_response_readback(queue, target, key.width, key.height),
        )
    };

    let (left_hdr, left_response) = sample(&mut app, 0.0);
    let (right_hdr, right_response) = sample(&mut app, 1.0);
    let (mid_hdr, mid_response) = sample(&mut app, 0.5);

    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let materials = render.world.resource::<RenderMaterials>();
        let record = materials
            .registry()
            .record_at(fixture.material.index)
            .expect("main-world MaskBlend record must be extracted");
        assert!(matches!(
            record.response_plan,
            ShadingPlan::MaskBlend { .. }
        ));
        assert_eq!(
            materials
                .registry()
                .dynamic_channels_at(fixture.material.index),
            DynamicChannels {
                wetness: 0.5,
                ..DynamicChannels::NONE
            }
        );
    }

    for channel in 0..3 {
        let expected_response = (left_response[channel] + right_response[channel]) * 0.5;
        assert!(
            (mid_response[channel] - expected_response).abs() <= 0.003,
            "main-world MaskBlend response lane {channel}: GPU {} != endpoint average {expected_response}",
            mid_response[channel]
        );
        let expected_hdr = (left_hdr[channel] + right_hdr[channel]) * 0.5;
        assert!(
            (mid_hdr[channel] - expected_hdr).abs() <= 0.003,
            "main-world MaskBlend HDR channel {channel}: GPU {} != endpoint average {expected_hdr}",
            mid_hdr[channel]
        );
    }
    for channel in 3..16 {
        assert!(
            (mid_response[channel] - left_response[channel]).abs() <= 0.003,
            "DirectOnly MaskBlend changed unrelated response lane {channel}"
        );
    }
    assert!(
        (left_response[0] - right_response[0]).abs() > 0.005
            || (left_response[1] - right_response[1]).abs() > 0.005
            || (left_response[2] - right_response[2]).abs() > 0.005,
        "Lit and NPR endpoint responses must differ so the dynamic mask is observable"
    );
    assert_eq!(mid_response[15], 1.0);
}

#[test]
fn native_main_world_full_openpbr_surface_matches_cpu_response_channels() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let surface = full_openpbr_surface();
    let fixture = scene_fixture_with_surface(
        &mut app,
        ShadingPlan::single_builtin(BuiltinProgram::Lit),
        MaterialExecutionTables::builtin(),
        DynamicChannels::NONE,
        None,
        surface,
        full_openpbr_closure_mask(),
    );

    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        gate.release(&queue.inner);
    }
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle(),
            "full OpenPBR material publication must complete before the draw"
        );
    }
    app.update();

    let (key, target) = target_snapshot(&app);
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .expect("full OpenPBR HDR readback must complete");
    let response = response_readback(queue, target);
    assert_eq!(hdr.len(), (key.width * key.height) as usize);
    assert_eq!(response.len(), hdr.len());

    let sample = surface_sample_from_parameters(&surface);
    let light = DirectLightSample {
        direction: [0.0, 0.0, 1.0],
        illuminance: [1.0; 3],
        visibility: 1.0,
    };
    // The standalone Native composite has an explicit lowest legal budget in
    // its shader ABI; use the same budget for the CPU golden instead of hiding
    // a quality-tier mismatch behind an aggregate radiance comparison.
    let budget = LobeSampleBudget {
        sss_separable_taps: 3,
        sss_preintegration_steps: 16,
        translucency_profile_samples: 8,
        multiscatter_dir_samples: 4,
        multiscatter_march_samples: 8,
    };
    let mut covered = 0;
    for (index, (gpu_hdr, gpu_response)) in hdr.iter().zip(response).enumerate() {
        // Identity clip-from-world and a quad on z=0 give analytic pixel
        // centers. Derive coverage independently of the GPU's alpha output.
        let (x, y) = (index as u32 % key.width, index as u32 / key.width);
        let world_x = 2.0 * (x as f32 + 0.5) / key.width as f32 - 1.0;
        let world_y = 1.0 - 2.0 * (y as f32 + 0.5) / key.height as f32;
        if world_x.abs() >= 0.5 || world_y.abs() >= 0.5 {
            assert_eq!(*gpu_hdr, [0.0; 4], "background HDR at ({x}, {y})");
            assert_eq!(gpu_response, [0.0; 16], "background response at ({x}, {y})");
            continue;
        }
        covered += 1;
        let frame = ShadingFrame {
            normal: [0.0, 0.0, 1.0],
            view: [-world_x, -world_y, 2.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
        };
        let pre = principled_pre(&sample, &frame);
        let channels =
            evaluate_principled_direct_channels_with_budget(sample, frame, light, &pre, &budget);
        let mut expected_response = [0.0_f32; 16];
        expected_response[0..3].copy_from_slice(&channels.direct);
        expected_response[9..12].copy_from_slice(&channels.transmission);
        expected_response[12..15].copy_from_slice(&sample.emissive);
        expected_response[15] = 1.0;
        for (lane, (gpu, cpu)) in gpu_response.into_iter().zip(expected_response).enumerate() {
            assert!(
                (gpu - cpu).abs() <= 0.004,
                "full OpenPBR ResponseOutput at ({x}, {y}), lane {lane}: GPU {gpu} != CPU {cpu}"
            );
        }
        let expected_hdr = core::array::from_fn::<_, 4, _>(|channel| {
            if channel == 3 {
                1.0
            } else {
                channels.direct[channel] + channels.transmission[channel] + sample.emissive[channel]
            }
        });
        for (lane, (gpu, cpu)) in gpu_hdr.iter().zip(expected_hdr).enumerate() {
            assert!(
                (gpu - cpu).abs() <= 0.004,
                "full OpenPBR HDR at ({x}, {y}), lane {lane}: GPU {gpu} != CPU {cpu}"
            );
        }
    }
    assert_eq!(covered, 16);

    let materials = render.world.resource::<RenderMaterials>();
    let record = materials
        .registry()
        .record_at(fixture.material.index)
        .expect("full OpenPBR material must be extracted");
    assert_eq!(record.surface, surface);
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::EMISSION));
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::CLEARCOAT));
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::SHEEN));
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::SUBSURFACE));
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::TRANSMISSION));
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::ANISOTROPY));
    assert!(record
        .lobe_mask()
        .contains(prism_render_material::LobeMask::THIN_FILM));
}

#[test]
fn native_main_world_registered_response_reaches_hdr_and_matches_cpu_golden() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let (plan, tables) = registered_scene_material();
    let fixture = scene_fixture_with_material(&mut app, plan, tables, DynamicChannels::NONE, None);

    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        gate.release(&queue.inner);
    }
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle(),
            "registered response publication must complete before the draw"
        );
    }
    app.update();

    let (key, target) = target_snapshot(&app);
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .expect("registered response HDR readback must complete");
    let response = center_response_readback(queue, target, key.width, key.height);
    let center = ((key.height / 2) * key.width + key.width / 2) as usize;

    for (channel, expected) in [0.25_f32, 0.50, 0.75].into_iter().enumerate() {
        assert!(
            (hdr[center][channel] - expected).abs() <= 0.003,
            "registered HDR channel {channel}: GPU {} != CPU {expected}",
            hdr[center][channel]
        );
        assert!(
            (response[channel] - expected).abs() <= 0.003,
            "registered ResponseOutput channel {channel}: GPU {} != CPU {expected}",
            response[channel]
        );
    }
    assert_eq!(hdr[center][3], 1.0, "registered response coverage");
    assert_eq!(response[15], 1.0, "registered response alpha");
    for (channel, value) in response.iter().enumerate().take(15).skip(3) {
        assert_eq!(
            *value, 0.0,
            "registered response lane {channel} must be zero"
        );
    }
    let covered_pixels = hdr.iter().filter(|pixel| **pixel != [0.0; 4]).count();
    assert!(
        covered_pixels > 1,
        "registered mesh produced only one covered pixel"
    );
    for (index, pixel) in hdr.iter().enumerate() {
        if *pixel != [0.0; 4] {
            assert_eq!(pixel[0], 0.25, "registered red response at pixel {index}");
            assert_eq!(pixel[1], 0.5, "registered green response at pixel {index}");
            assert_eq!(pixel[2], 0.75, "registered blue response at pixel {index}");
            assert_eq!(pixel[3], 1.0, "registered coverage at pixel {index}");
        }
    }

    let materials = render.world.resource::<RenderMaterials>();
    let record = materials
        .registry()
        .record_at(fixture.material.index)
        .expect("registered main-world material must be extracted");
    assert!(matches!(
        record.response_plan,
        ShadingPlan::Single {
            program: ProgramRef::Registered(ProgramId(41))
        }
    ));
}

#[test]
fn native_main_world_optical_layer_consumes_static_response_link() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let (plan, tables, optical) = optical_layer_scene_material();
    let fixture = scene_fixture_with_material(
        &mut app,
        plan,
        tables,
        DynamicChannels::NONE,
        Some(optical.clone()),
    );

    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        gate.release(&queue.inner);
    }
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle(),
            "optical material publication must complete before the draw"
        );
    }
    app.update();

    let (key, target) = target_snapshot(&app);
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .expect("optical material HDR readback must complete");
    let response = center_response_readback(queue, target, key.width, key.height);
    let center = ((key.height / 2) * key.width + key.width / 2) as usize;
    let expected = 0.25_f32;
    for channel in 0..3 {
        assert!(
            (hdr[center][channel] - expected).abs() <= 0.003,
            "optical HDR channel {channel}: GPU {} != CPU {expected}",
            hdr[center][channel]
        );
        assert!(
            (response[channel] - expected).abs() <= 0.003,
            "optical ResponseOutput channel {channel}: GPU {} != CPU {expected}",
            response[channel]
        );
    }
    assert_eq!(hdr[center][3], 1.0, "optical coverage");
    assert_eq!(response[15], 1.0, "optical response alpha");
    for (channel, value) in response.iter().enumerate().take(15).skip(3) {
        assert_eq!(*value, 0.0, "optical response lane {channel} must be zero");
    }
    for (index, pixel) in hdr.iter().enumerate() {
        if *pixel != [0.0; 4] {
            for channel in 0..3 {
                assert!(
                    (pixel[channel] - expected).abs() <= 0.003,
                    "optical HDR channel {channel} at pixel {index}: {} != {expected}",
                    pixel[channel]
                );
            }
            assert_eq!(pixel[3], 1.0, "optical coverage at pixel {index}");
        }
    }

    let materials = render.world.resource::<RenderMaterials>();
    let record = materials
        .registry()
        .record_at(fixture.material.index)
        .expect("optical main-world material must be extracted");
    assert_eq!(record.optical_program.as_ref(), Some(&optical));
    assert!(
        materials
            .registry()
            .execution_binding_at(fixture.material.index)
            .is_some(),
        "optical material must receive a verified dense execution binding"
    );
}

#[test]
fn native_main_world_optical_parameter_blend_consumes_static_response_link() {
    let Some((gate, instance)) = require_adapter() else {
        return;
    };
    let mut app = App::new();
    app.add_plugins(PrismRenderPlugin::with_config(
        instance,
        RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
    ));
    app.add_plugins(PrismVisibilityPlugin);
    let (plan, tables, optical) = optical_parameter_blend_scene_material();
    let fixture = scene_fixture_with_material(
        &mut app,
        plan,
        tables,
        DynamicChannels::NONE,
        Some(optical.clone()),
    );

    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        gate.release(&queue.inner);
    }
    app.update();
    {
        let render = app.get_sub_app(RenderApp).expect("native render sub-app");
        assert!(
            render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .wait_idle(),
            "parameter-blend publication must complete before the draw"
        );
    }
    app.update();

    let (key, target) = target_snapshot(&app);
    let render = app.get_sub_app(RenderApp).expect("native render sub-app");
    let queue = render
        .world
        .resource::<RenderRuntimeResource<DelayedInstance>>()
        .runtime()
        .queue();
    let hdr = queue
        .read_texture_rgba16f(target.texture(), key.width, key.height)
        .expect("parameter-blend HDR readback must complete");
    let response = center_response_readback(queue, target, key.width, key.height);
    let center = ((key.height / 2) * key.width + key.width / 2) as usize;
    let expected = 0.25_f32;
    for channel in 0..3 {
        assert!(
            (hdr[center][channel] - expected).abs() <= 0.003,
            "parameter-blend HDR channel {channel}: GPU {} != CPU {expected}",
            hdr[center][channel]
        );
        assert!(
            (response[channel] - expected).abs() <= 0.003,
            "parameter-blend ResponseOutput channel {channel}: GPU {} != CPU {expected}",
            response[channel]
        );
    }
    assert_eq!(hdr[center][3], 1.0, "parameter-blend coverage");
    assert_eq!(response[15], 1.0, "parameter-blend response alpha");
    for (channel, value) in response.iter().enumerate().take(15).skip(3) {
        assert_eq!(
            *value, 0.0,
            "parameter-blend response lane {channel} must be zero"
        );
    }
    for (index, pixel) in hdr.iter().enumerate() {
        if *pixel != [0.0; 4] {
            for channel in 0..3 {
                assert!(
                    (pixel[channel] - expected).abs() <= 0.003,
                    "parameter-blend HDR channel {channel} at pixel {index}: {} != {expected}",
                    pixel[channel]
                );
            }
            assert_eq!(pixel[3], 1.0, "parameter-blend coverage at pixel {index}");
        }
    }

    let materials = render.world.resource::<RenderMaterials>();
    let record = materials
        .registry()
        .record_at(fixture.material.index)
        .expect("parameter-blend material must be extracted");
    assert_eq!(record.optical_program.as_ref(), Some(&optical));
    assert!(
        materials
            .registry()
            .execution_binding_at(fixture.material.index)
            .is_some(),
        "parameter-blend material must receive a verified dense execution binding"
    );
}

mod bound_layers {
    use super::*;
    include!("support/native_bound_layers.rs");
}

mod material_coverage {
    use super::*;
    include!("support/native_material_coverage.rs");
}

#[path = "../text/integration/native_receiver_projection.rs"]
mod native_receiver_projection;

#[path = "../text/integration/native_gi_vt_feedback.rs"]
mod native_gi_vt_feedback;

#[path = "../text/integration/native_camera_world_origin.rs"]
mod native_camera_world_origin;
