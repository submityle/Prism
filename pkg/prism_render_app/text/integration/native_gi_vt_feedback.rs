//! Default App acceptance for VT demand from real pre-coverage secondary hits.
//! The sole raster material has no textures. Only the published ray scene can
//! request this image; sources, atlas pages, hits and candidates are never seeded.

use super::native_receiver_projection::*;
use super::*;

use prism_ecs::{
    prelude::{Res, ResMut, Resource},
    schedule::{IntoSystemConfigs, Schedules},
};
use prism_image::{
    AlphaCoveragePolicy, Image, ImageMipChain, ImageMipLevel, MipGenerationSettings,
    TextureSemantic,
};
use prism_render_app::{
    ExtractedLightingInputs, LightingMaterialProof, LightingPlanState, LightingReceiverFootprints,
    LightingSceneInputs, LightingTraceSceneInput, LightingTraceState, LightingTriangleRadiance,
    MaterialParameterBuffers, NativeMaterialVt, NativeVtFeedbackStatus, NativeVtScheduler,
    NativeVtSourceStatus, NativeVtSources, Render, RenderSystems, TextureRequest,
    TracePreparationStatus,
};
use prism_render_architecture::{
    lighting::contract::{ChangeFields, GiCandidateSource},
    ray_scene::{
        Bvh, GpuBvhBuffers, RayHitAttributeRecord, RayHitIdentity, Triangle, TRIANGLE_WORDS,
    },
    texture_streaming::TexturePageKey,
};
use prism_render_material::{
    MaterialRenderClass, MaterialVtFormat, MaterialVtSourceDescriptor, MaterialVtSourceSnapshot,
    NO_VIRTUAL_TEXTURE,
};
use prism_render_material_authoring::MaterialVtAuthoringBinding;

const RED: [u8; 4] = [240, 8, 8, 255];
const GREEN: [u8; 4] = [8, 240, 8, 255];
const BLUE: [u8; 4] = [8, 8, 240, 255];
const SETTLE_FRAMES: usize = 96;

fn feedback(app: &App) -> &NativeVtFeedbackStatus {
    app.get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<NativeVtFeedbackStatus>()
}

fn gi_counts(app: &App) -> (u64, u64) {
    // Keep the producer/consumer observability seam in this one place.
    let status = feedback(app);
    (status.gi_submissions, status.gi_samples)
}

fn mip_image(fine: [u8; 4], masked: bool) -> Image {
    // Deliberately authored mip colors make a coarse fallback observable even
    // when all levels fit one source page. The masked tail rejects every ray.
    let levels = (0..3)
        .map(|mip| {
            let edge = 4 >> mip;
            let mut texel = if mip == 0 { fine } else { BLUE };
            if masked && mip != 0 {
                texel[3] = 0;
            }
            ImageMipLevel::new(edge, edge, texel.repeat((edge * edge) as usize)).unwrap()
        })
        .collect();
    let chain = ImageMipChain::from_levels(
        levels,
        TextureSemantic::ColorLinear,
        AlphaCoveragePolicy::Preserve,
        MipGenerationSettings::default(),
    )
    .unwrap();
    Image::from_mip_chain(
        &chain,
        rhi::TextureFormat::Rgba8Unorm,
        rhi::SamplerDescriptor::default(),
    )
    .unwrap()
}

#[derive(Resource)]
struct RaySceneProducer {
    receiver: SceneMaterialHandle,
    secondary: SceneMaterialHandle,
    background: Option<SceneMaterialHandle>,
    published: Option<LightingTraceSceneInput>,
}

fn material_proof(
    materials: &RenderMaterials,
    buffers: &MaterialParameterBuffers,
    handle: SceneMaterialHandle,
    primitive_id: u32,
) -> Option<LightingMaterialProof> {
    let registry = materials.registry();
    let record = registry.get(handle)?;
    let header = buffers.header(handle.index)?;
    if header.is_active != 1
        || header.generation != handle.generation
        || header.revision != record.revision
    {
        return None;
    }
    let material_epoch =
        u64::from(header.material_epoch_low) | (u64::from(header.material_epoch_high) << 32);
    // Quiet material rows retain their own publication stamp when another
    // material becomes dirty. In particular the textureless receiver must not
    // be restamped with the secondary material's newer VT publication epoch.
    assert!(material_epoch <= registry.snapshot().epoch);
    let execution_binding = registry.execution_binding_at(handle.index)?.to_words();
    assert_eq!(
        execution_binding,
        [
            header.execution_plan_index,
            header.execution_program_index,
            header.execution_package_index,
            header.execution_permutation_low,
            header.execution_permutation_high,
        ],
        "ray attributes must use the same verified binding as the uploaded header"
    );
    Some(LightingMaterialProof {
        primitive_id,
        material_handle: record.handle,
        material_revision: record.revision,
        material_epoch,
        execution_binding,
    })
}

fn attributed_scene(proofs: Vec<LightingMaterialProof>) -> LightingTraceSceneInput {
    let mut triangles = vec![
        Triangle::new([-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], 11),
        Triangle::new([-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], 12),
    ];
    // The camera is at Z=2 looking toward the receiver at Z=0. These ray-only
    // surfaces are behind it, face the receiver, and have no raster draw.
    for (z, first) in [(3.0, 21), (5.0, 31)] {
        if first == 31 && proofs.len() == 4 {
            continue;
        }
        triangles.extend([
            Triangle::new([-16.0, -16.0, z], [-16.0, 16.0, z], [16.0, 16.0, z], first),
            Triangle::new(
                [-16.0, -16.0, z],
                [16.0, 16.0, z],
                [16.0, -16.0, z],
                first + 1,
            ),
        ]);
    }
    let packed = GpuBvhBuffers::from_bvh(&Bvh::build(&triangles));
    let attributes = packed
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .map(|triangle| {
            let primitive = triangle[9];
            let proof = proofs
                .iter()
                .find(|proof| proof.primitive_id == primitive)
                .unwrap();
            let (instance, geometry, uv, normal) = match primitive {
                11 => (1, 1, [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [0.0, 0.0, 1.0]),
                12 => (1, 1, [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]], [0.0, 0.0, 1.0]),
                21 | 31 => (
                    primitive / 10,
                    primitive / 10,
                    [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                    [0.0, 0.0, -1.0],
                ),
                22 | 32 => (
                    primitive / 10,
                    primitive / 10,
                    [[0.0, 0.0], [1.0, 1.0], [1.0, 0.0]],
                    [0.0, 0.0, -1.0],
                ),
                _ => unreachable!(),
            };
            let identity =
                RayHitIdentity::new(instance, geometry, proof.material_handle.generation)
                    .with_material_proof(
                        proof.material_handle.index,
                        proof.material_revision,
                        proof.material_epoch,
                        proof.execution_binding,
                    );
            RayHitAttributeRecord::new(identity, uv, [normal; 3])
        })
        .collect();
    let revision = proofs
        .iter()
        .map(|proof| proof.material_epoch)
        .max()
        .unwrap();
    let radiance = proofs
        .iter()
        .map(|proof| LightingTriangleRadiance {
            primitive_id: proof.primitive_id,
            // Any observed GI must come from the authoritative material evaluator.
            rgb: [0.0; 3],
        })
        .collect::<Vec<_>>();
    let mut scene = LightingTraceSceneInput::new(
        Arc::new(packed.with_hit_attributes(attributes).unwrap()),
        vec![101],
        LightingReceiverFootprints::NativeView {
            reference_camera: None,
        },
        RECEIVER_RAYS,
        0.001,
        64.0,
        radiance.into(),
        revision,
    );
    scene.material_proofs = proofs.into();
    scene
}

fn current_scene(
    producer: &RaySceneProducer,
    materials: &RenderMaterials,
    buffers: &MaterialParameterBuffers,
) -> Option<LightingTraceSceneInput> {
    let mut bindings = vec![
        (11, producer.receiver),
        (12, producer.receiver),
        (21, producer.secondary),
        (22, producer.secondary),
    ];
    if let Some(background) = producer.background {
        bindings.extend([(31, background), (32, background)]);
    }
    let proofs = bindings
        .into_iter()
        .map(|(primitive, material)| material_proof(materials, buffers, material, primitive))
        .collect::<Option<Vec<_>>>()?;
    if let Some(published) = &producer.published {
        if published.material_proofs.as_ref() == proofs.as_slice() {
            return Some(published.clone());
        }
    }
    Some(attributed_scene(proofs))
}

fn publish_prepared_ray_scene(
    mut producer: ResMut<RaySceneProducer>,
    materials: Res<RenderMaterials>,
    buffers: Res<MaterialParameterBuffers>,
    mut inputs: ResMut<ExtractedLightingInputs>,
) {
    if inputs.trace_scene.is_none() {
        return;
    }
    // This is the fixture's authored ray-scene producer, after real VT row
    // publication and material sync. It never modifies material GPU state or
    // invents hit/evaluator/candidate data. A revoked header stays unavailable.
    if let Some(scene) = current_scene(&producer, &materials, &buffers) {
        producer.published = Some(scene.clone());
        inputs.trace_scene = Some(scene);
    }
}

struct Fixture {
    app: App,
    gate: Arc<CompletionGate>,
    receiver: SceneFixture,
    secondary: SceneMaterialHandle,
    image: AssetId<Image>,
    baseline: [f32; 4],
    masked: bool,
    baseline_pipelines: Vec<SubmittedPipeline>,
    source_publication_floor: u64,
}

impl Fixture {
    fn new(masked: bool) -> Option<Self> {
        let (mut app, gate, receiver, baseline) = projection_app()?;
        app.world_mut().remove_resource::<LightingTraceSceneInput>();
        let image = mip_image(RED, masked);
        let mut images = Assets::new();
        let image_id = images.insert(image.clone()).id();
        app.world_mut().insert_resource(images);
        let secondary = app
            .sub_app_mut(RenderApp)
            .unwrap()
            .world
            .resource_mut::<RenderMaterials>()
            .registry_mut()
            .allocate()
            .unwrap();
        assert_ne!(secondary, receiver.material);
        let page_size = app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderAppConfig>()
            .material_virtual_texture
            .page_size;
        let document = parse_materialx(r#"<materialx><nodegraph name="surface">
          <image name="color" type="color3" file="gi-only.png"/>
          <open_pbr_surface name="surface"><input name="base_color" type="color3" nodename="color"/></open_pbr_surface>
          </nodegraph></materialx>"#).unwrap();
        let mut artifact = MaterialArtifact::build(
            &document,
            MaterialArtifactRequest::surface("surface", "surface"),
            [MaterialVtAuthoringBinding {
                graph: "surface".into(),
                node: "color".into(),
                semantic: 0,
                bindless_index: 90,
                generation: 7,
                sampler_index: 90,
                source: MaterialVtSourceSnapshot::new(
                    MaterialVtSourceDescriptor::new(
                        900,
                        4,
                        4,
                        1,
                        page_size,
                        3,
                        MaterialVtFormat::Rgba8Unorm,
                    )
                    .unwrap(),
                    (0..image.mip_level_count())
                        .flat_map(|mip| image.mip_data(mip).unwrap().iter().copied())
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            }],
        )
        .unwrap();
        artifact.plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
        let mut response = artifact.compile_runtime_response(secondary, 1).unwrap();
        response.record.surface.base_color = [1.0; 4];
        if masked {
            response.record.render_class = MaterialRenderClass::Masked;
            response.record.surface.alpha_cutoff = 0.5;
        }
        app.world_mut()
            .resource_mut::<PrismRenderScene>()
            .publish_material_runtime_response_with_textures(
                response,
                DynamicChannels::NONE,
                MaterialExecutionTables::builtin(),
                vec![(0, TextureRequest::Image(image_id))],
            )
            .unwrap();
        let background = masked.then(|| {
            let handle = app
                .sub_app_mut(RenderApp)
                .unwrap()
                .world
                .resource_mut::<RenderMaterials>()
                .registry_mut()
                .allocate()
                .unwrap();
            let mut record = fallback_material_record(handle, 1);
            record.response_plan = ShadingPlan::single_builtin(BuiltinProgram::Unlit);
            record.surface.base_color = GREEN.map(|value| f32::from(value) / 255.0);
            app.world_mut()
                .resource_mut::<PrismRenderScene>()
                .publish_material_bundle(
                    record,
                    DynamicChannels::NONE,
                    MaterialExecutionTables::builtin(),
                )
                .unwrap();
            handle
        });
        let render = app.sub_app_mut(RenderApp).unwrap();
        render.world.insert_resource(RaySceneProducer {
            receiver: receiver.material,
            secondary,
            background,
            published: None,
        });
        render
            .world
            .resource_mut::<Schedules>()
            .get_mut(Render)
            .unwrap()
            .add_systems(publish_prepared_ray_scene.in_set(RenderSystems::PrepareResourcesFlush));
        let mut fixture = Self {
            app,
            gate,
            receiver,
            secondary,
            image: image_id,
            baseline,
            masked,
            baseline_pipelines: Vec::new(),
            source_publication_floor: 0,
        };
        for _ in 0..SETTLE_FRAMES {
            fixture.tick();
            let render = fixture.app.get_sub_app(RenderApp).unwrap();
            let owner = render.world.resource::<NativeMaterialVt<WgpuDevice>>();
            if render.world.resource::<NativeVtScheduler>().is_ready()
                && fixture.current_source_is_published()
                && owner.active_residency().is_some_and(|residency| {
                    residency.portable.is_empty()
                        && residency.pages.len() == 1
                        && residency.pages[0].0 == fixture.page(2)
                })
                && matches!(
                    render.world.resource::<NativeFrameExecution>().phase(),
                    NativeFramePhase::Submitted | NativeFramePhase::Completed
                )
            {
                fixture.assert_camera_has_no_texture();
                fixture.assert_secondary_vt_published("initial tail publication");
                assert_eq!(gi_counts(&fixture.app), (0, 0));
                assert_eq!(
                    feedback(&fixture.app).requests,
                    0,
                    "a textureless raster camera must not request the offscreen image"
                );
                fixture.gate.take_pipelines();
                fixture.tick();
                fixture.baseline_pipelines = fixture.gate.take_pipelines();
                return Some(fixture);
            }
        }
        panic!(
            "GI-only source never published its tail: {:?}",
            feedback(&fixture.app)
        );
    }

    fn page(&self, mip: u8) -> TexturePageKey {
        let render = self.app.get_sub_app(RenderApp).unwrap();
        TexturePageKey {
            texture: render
                .world
                .resource::<RenderMaterials>()
                .texture_slot(self.image)
                .unwrap()
                .index,
            mip,
            layer: 0,
            x: 0,
            y: 0,
        }
    }

    fn tick(&mut self) {
        self.app.update();
        projection_wait(&self.app);
    }

    fn enable_trace(&mut self) {
        let render = self.app.get_sub_app(RenderApp).unwrap();
        let scene = current_scene(
            render.world.resource::<RaySceneProducer>(),
            render.world.resource::<RenderMaterials>(),
            render.world.resource::<MaterialParameterBuffers>(),
        )
        .expect("published registry proof");
        self.app.insert_resource(scene);
        let frame = projection_frame(&self.app) + 1;
        self.app
            .world_mut()
            .resource_mut::<LightingSceneInputs>()
            .mark_changed(frame, ChangeFields::LIGHTING);
        self.gate.take_pipelines();
    }

    fn assert_camera_has_no_texture(&self) {
        let render = self.app.get_sub_app(RenderApp).unwrap();
        let materials = render.world.resource::<RenderMaterials>();
        assert!(materials
            .registry()
            .get(self.receiver.material)
            .unwrap()
            .textures
            .is_empty());
        let inputs = render.world.resource::<ExtractedLightingInputs>();
        assert_eq!(
            inputs.surface_material_indices,
            [self.receiver.material.index]
        );
        assert!(inputs.gi_candidates.is_empty(), "no host candidates");
        let (key, target) = target_snapshot(&self.app);
        let queue = projection_queue(&self.app);
        let ids = queue
            .inner
            .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
            .unwrap();
        let normals = queue
            .read_texture_rgba16f(target.normal_texture(), key.width, key.height)
            .unwrap();
        let mut covered = 0;
        for (id, normal) in ids.into_iter().zip(normals) {
            assert_ne!(
                id, self.secondary.index,
                "secondary must be absent from every raster pixel"
            );
            if normal[3] > 0.0 {
                covered += 1;
                assert_eq!(id, self.receiver.material.index);
            }
        }
        assert!(covered > 0, "a real raster receiver must exist");
    }

    fn current_source_is_published(&self) -> bool {
        let render = self.app.get_sub_app(RenderApp).unwrap();
        let materials = render.world.resource::<RenderMaterials>();
        let Some(slot) = materials.texture_slot(self.image) else {
            return false;
        };
        let Some(source) = render.world.resource::<NativeVtSources>().get(slot.index) else {
            return false;
        };
        let Some(record) = materials.registry().get(self.secondary) else {
            return false;
        };
        let Some(row) = record.textures.first() else {
            return false;
        };
        let buffers = render.world.resource::<MaterialParameterBuffers>();
        let owner = render.world.resource::<NativeMaterialVt<WgpuDevice>>();
        let publication = owner.publication_generation();
        // A retained old slice can still contain the exact same page key after
        // content replacement or revocation. It is not a publication of this
        // source until its VT row and synced GPU mirror name a newer atlas.
        source.image() == self.image
            && !render
                .world
                .resource::<NativeVtSourceStatus>()
                .issues()
                .contains_key(&self.image)
            && row.index == slot.index
            && row.generation == slot.generation
            && row.virtual_texture_id == slot.index
            && row.virtual_texture_width == 4
            && row.virtual_texture_height == 4
            && row.virtual_texture_page_size
                == render
                    .world
                    .resource::<RenderAppConfig>()
                    .material_virtual_texture
                    .page_size
            && publication > self.source_publication_floor
            && buffers
                .snapshot()
                .is_some_and(|snapshot| snapshot.vt_publication_generation() == publication)
            && buffers.textures_of(self.secondary.index) == Some(record.textures.as_slice())
    }

    #[track_caller]
    fn assert_secondary_vt_published(&self, phase: &str) {
        let render = self.app.get_sub_app(RenderApp).unwrap();
        let materials = render.world.resource::<RenderMaterials>();
        let row = materials.registry().get(self.secondary).unwrap().textures[0];
        assert_eq!(
            row.virtual_texture_id,
            self.page(0).texture,
            "{phase}: a portable/direct image cannot stand in for actual VT residency"
        );
        assert_eq!(
            render
                .world
                .resource::<NativeVtSourceStatus>()
                .requested_images(),
            1
        );
        assert_eq!(
            render
                .world
                .resource::<NativeVtSources>()
                .get(self.page(0).texture)
                .unwrap()
                .image(),
            self.image
        );
        assert!(
            self.current_source_is_published(),
            "{phase}: current source, VT publication and synced GPU texture row must agree"
        );
    }

    fn signal(&self) -> ([f32; 3], [f32; 4]) {
        let (key, target) = target_snapshot(&self.app);
        let response =
            center_response_readback(projection_queue(&self.app), target, key.width, key.height);
        let hdr = projection_center(&self.app);
        assert!(response.iter().all(|value| value.is_finite()));
        assert_eq!(response[15], 1.0);
        let indirect = [response[3], response[4], response[5]];
        for channel in 0..3 {
            assert!((response[channel]).abs() <= 0.003, "direct must stay dark");
            assert!((response[12 + channel] - self.baseline[channel]).abs() <= 0.003);
            assert!(
                (hdr[channel]
                    - response[channel]
                    - response[3 + channel]
                    - response[6 + channel]
                    - response[9 + channel]
                    - response[12 + channel])
                    .abs()
                    <= 0.006,
                "HDR must consume the actual GPU response: {response:?}, {hdr:?}"
            );
        }
        (indirect, hdr)
    }

    fn assert_trace_frame(&self, phase: &str) {
        assert_projection_source(&self.app);
        let render = self.app.get_sub_app(RenderApp).unwrap();
        let frame = render.world.resource::<NativeFrameExecution>();
        assert!(
            matches!(
                frame.phase(),
                NativeFramePhase::Submitted | NativeFramePhase::Completed
            ),
            "{phase}: {:?}",
            frame.failure()
        );
        assert_eq!(
            render.world.resource::<LightingTraceState>().status(),
            TracePreparationStatus::Prepared {
                rays: RECEIVER_RAYS,
                frame_index: frame.frame_index()
            }
        );
        self.assert_camera_has_no_texture();
        self.assert_secondary_vt_published(phase);
    }

    fn first_trace(&mut self) -> [f32; 3] {
        let before = projection_counters(&self.app);
        self.enable_trace();
        self.tick();
        self.assert_trace_frame("first cold secondary trace");
        assert_eq!(projection_counters(&self.app).2, before.2 + 1);
        let pipelines = self.gate.take_pipelines();
        let extra_compute = pipelines
            .iter()
            .filter(|pipeline| {
                matches!(pipeline, SubmittedPipeline::Compute(_))
                    && !self.baseline_pipelines.contains(pipeline)
            })
            .count();
        assert!(
            extra_compute >= 3,
            "actual covered trace/evaluator/candidate pipelines must submit: {pipelines:?}"
        );
        assert!(
            !self.fine_is_active(),
            "the first secondary trace must consume the cold tail"
        );
        self.signal().0
    }

    fn fine_is_active(&self) -> bool {
        let render = self.app.get_sub_app(RenderApp).unwrap();
        let owner = render.world.resource::<NativeMaterialVt<WgpuDevice>>();
        render.world.resource::<NativeVtScheduler>().is_ready()
            && self.current_source_is_published()
            && owner.active_residency().is_some_and(|residency| {
                residency.portable.is_empty()
                    && residency.pages.iter().any(|(key, _)| *key == self.page(0))
            })
    }

    fn settle_fine(&mut self, dominant: usize, phase: &str) -> [f32; 3] {
        eprintln!("GI VT acceptance phase: {phase}");
        for _ in 0..SETTLE_FRAMES {
            self.tick();
            let render = self.app.get_sub_app(RenderApp).unwrap();
            if self.fine_is_active()
                && matches!(
                    render.world.resource::<NativeFrameExecution>().phase(),
                    NativeFramePhase::Submitted | NativeFramePhase::Completed
                )
            {
                self.assert_trace_frame(phase);
                let signal = self.signal().0;
                if signal[dominant] > 0.03
                    && (0..3)
                        .filter(|&channel| channel != dominant)
                        .all(|channel| signal[dominant] > signal[channel] * 4.0)
                {
                    let (submissions, samples) = gi_counts(&self.app);
                    assert!(submissions > 0 && samples > 0, "{:?}", feedback(&self.app));
                    assert!(
                        feedback(&self.app).requests > 0,
                        "a real readback must deliver the offscreen texture's page demand"
                    );
                    assert!(
                        render
                            .world
                            .resource::<NativeVtScheduler>()
                            .plan()
                            .unwrap()
                            .stats
                            .satisfied_demand
                            > 0
                    );
                    assert_eq!(feedback(&self.app).errors, 0, "{:?}", feedback(&self.app));
                    return signal;
                }
            }
        }
        panic!(
            "{phase}: GI-only fine page/response never converged; current source published={}; feedback {:?}; plan {:?}",
            self.current_source_is_published(),
            feedback(&self.app),
            self.app
                .get_sub_app(RenderApp)
                .unwrap()
                .world
                .resource::<NativeVtScheduler>()
                .plan()
        );
    }

    fn replace(&mut self, fine: [u8; 4]) {
        self.source_publication_floor = self
            .app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<NativeMaterialVt<WgpuDevice>>()
            .publication_generation();
        *self
            .app
            .world_mut()
            .resource_mut::<Assets<Image>>()
            .get_mut(self.image)
            .unwrap() = mip_image(fine, self.masked);
    }
}

#[test]
fn native_default_app_gi_only_vt_demand_refines_offscreen_secondary_hdr() {
    let Some(mut fixture) = Fixture::new(false) else {
        return;
    };
    let cold = fixture.first_trace();
    assert!(
        cold[2] > 0.03 && cold[2] > cold[0] * 4.0,
        "blue tail GI: {cold:?}"
    );
    let fine = fixture.settle_fine(0, "opaque GI-only refinement");
    assert!(
        fine[0] > cold[0] + 0.03 && cold[2] > fine[2] + 0.03,
        "offscreen VT refinement must change actual GI/HDR: {cold:?} -> {fine:?}"
    );
}

#[test]
fn native_default_app_cold_masked_secondary_requests_vt_before_coverage_rejection() {
    let Some(mut fixture) = Fixture::new(true) else {
        return;
    };
    let cold = fixture.first_trace();
    assert!(
        cold[1] > 0.03 && cold[1] > cold[0] * 4.0,
        "the cold alpha hole must reach the green rear boundary: {cold:?}"
    );
    let fine = fixture.settle_fine(0, "masked foreground recovery");
    assert!(
        fine[0] > cold[0] + 0.03 && cold[1] > fine[1] + 0.03,
        "pre-coverage demand must recover the red foreground boundary: {cold:?} -> {fine:?}"
    );
}

#[test]
fn native_default_app_gi_vt_completion_source_replacement_and_dead_input_fail_closed() {
    let Some(mut fixture) = Fixture::new(false) else {
        return;
    };
    fixture.first_trace();
    fixture.settle_fine(0, "lifecycle initial refinement");
    let texture = fixture.page(0).texture;
    let (old_source, old_table) = {
        let render = fixture.app.get_sub_app(RenderApp).unwrap();
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime();
        (
            Arc::clone(
                render
                    .world
                    .resource::<NativeVtSources>()
                    .get(texture)
                    .unwrap(),
            ),
            render
                .world
                .resource::<NativeMaterialVt<WgpuDevice>>()
                .active_binding(runtime)
                .unwrap()
                .unwrap()
                .page_table(),
        )
    };
    fixture.gate.block();
    fixture.app.update();
    // Physical readback completion is deliberately insufficient to release
    // Prism's old submission or authorize a replacement VT publication.
    fixture.signal();
    let blocked_submissions = gi_counts(&fixture.app).0;
    assert!(
        feedback(&fixture.app).pending > 0,
        "source replacement must race an actual outstanding feedback ticket"
    );
    let discarded = feedback(&fixture.app).discarded_batches;
    fixture.replace(GREEN);
    for _ in 0..2 {
        fixture.app.update();
        let render = fixture.app.get_sub_app(RenderApp).unwrap();
        let runtime = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime();
        let source = render
            .world
            .resource::<NativeVtSources>()
            .get(texture)
            .unwrap();
        assert!(!Arc::ptr_eq(source, &old_source));
        assert!(source.revision() > old_source.revision());
        let owner = render.world.resource::<NativeMaterialVt<WgpuDevice>>();
        assert_eq!(
            owner.active_binding(runtime).unwrap().unwrap().page_table(),
            old_table
        );
        assert!(!render.world.resource::<NativeVtScheduler>().is_ready());
        assert_eq!(
            render
                .world
                .resource::<NativeFrameExecution>()
                .submissions(),
            0
        );
        assert_eq!(
            gi_counts(&fixture.app).0,
            blocked_submissions,
            "unconfirmed completion cannot authorize a fresh GI capture"
        );
    }
    assert!(
        feedback(&fixture.app).discarded_batches > discarded,
        "an old-content capture must be discarded with its original source identity"
    );
    fixture.gate.release(&projection_queue(&fixture.app).inner);
    projection_wait(&fixture.app);
    fixture.settle_fine(1, "completion and source replacement recovery");
    assert!(gi_counts(&fixture.app).0 > blocked_submissions);

    // Invalid content at the same asset ID must revoke its source, rather than
    // revive the old image or consume stale raw samples from the old origin.
    *fixture
        .app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .get_mut(fixture.image)
        .unwrap() = Image::new(
        rhi::Extent3d::new_2d(1, 1),
        rhi::TextureFormat::Rgba32Float,
        vec![0; 16],
    )
    .unwrap();
    let before_invalid = gi_counts(&fixture.app).0;
    eprintln!("GI VT acceptance phase: invalid source must remain revoked and unsubmitted");
    for _ in 0..3 {
        fixture.tick();
        let render = fixture.app.get_sub_app(RenderApp).unwrap();
        assert!(render
            .world
            .resource::<NativeVtSources>()
            .get(texture)
            .is_none());
        assert!(render
            .world
            .resource::<NativeVtSourceStatus>()
            .issues()
            .contains_key(&fixture.image));
        assert_eq!(
            render
                .world
                .resource::<RenderMaterials>()
                .registry()
                .get(fixture.secondary)
                .unwrap()
                .textures[0]
                .virtual_texture_id,
            NO_VIRTUAL_TEXTURE,
            "invalid source must revoke its old VT row"
        );
        assert!(!render.world.resource::<NativeVtScheduler>().is_ready());
        assert_eq!(
            render
                .world
                .resource::<NativeFrameExecution>()
                .submissions(),
            0
        );
        assert_eq!(gi_counts(&fixture.app).0, before_invalid);
    }
    fixture.replace(GREEN);
    fixture.settle_fine(1, "invalid-source recovery");
    assert!(fixture
        .app
        .get_sub_app(RenderApp)
        .unwrap()
        .world
        .resource::<NativeVtSourceStatus>()
        .issues()
        .is_empty());

    eprintln!("GI VT acceptance phase: dead trace input must release detail demand");
    fixture
        .app
        .world_mut()
        .remove_resource::<LightingTraceSceneInput>();
    let frame = projection_frame(&fixture.app) + 1;
    let inputs = fixture
        .app
        .world_mut()
        .resource_mut::<LightingSceneInputs>();
    inputs.gi_candidates = vec![Vec::new()];
    inputs.mark_changed(frame, ChangeFields::LIGHTING);
    let trace_dispatches = projection_counters(&fixture.app).2;
    // Retire real pending tickets and let the bounded working-set TTL expire.
    for _ in 0..48 {
        fixture.tick();
        assert_eq!(projection_counters(&fixture.app).2, trace_dispatches);
    }
    let stopped = gi_counts(&fixture.app);
    for _ in 0..4 {
        fixture.tick();
        assert_eq!(
            gi_counts(&fixture.app),
            stopped,
            "dead input cannot replay stale GI samples"
        );
    }
    let render = fixture.app.get_sub_app(RenderApp).unwrap();
    assert_eq!(
        render
            .world
            .resource::<LightingPlanState>()
            .plan
            .candidate_source,
        GiCandidateSource::HostProvided
    );
    assert_eq!(
        render.world.resource::<LightingTraceState>().status(),
        TracePreparationStatus::Disabled
    );
    let residency = render
        .world
        .resource::<NativeMaterialVt<WgpuDevice>>()
        .active_residency()
        .unwrap();
    assert_eq!(
        residency.pages.len(),
        1,
        "dead GI input must not sustain detail demand; frame={} plan={:?} feedback={:?}",
        projection_frame(&fixture.app),
        render.world.resource::<NativeVtScheduler>().plan(),
        feedback(&fixture.app),
    );
    assert_eq!(residency.pages[0].0, fixture.page(2));
    let (indirect, hdr) = fixture.signal();
    assert!(
        indirect.iter().all(|value| value.abs() <= 0.003),
        "{indirect:?}"
    );
    assert!((0..3).all(|channel| (hdr[channel] - fixture.baseline[channel]).abs() <= 0.006));
}
