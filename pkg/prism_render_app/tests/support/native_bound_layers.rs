use prism_render_app::MaterialParameterBuffers;
use prism_render_material::directional_codegen::DirectionalOpticalTerminal;
use prism_render_material::directional_parameters::{
    DirectionalInputValue, DirectionalParameterBlock,
};
use prism_render_material_authoring::MaterialRuntimeResponse;
use prism_render_shading::layered::{
    CompiledLayeredResponse, LayeredShadingContext, LayeredSurfaceProvider, LayeredTerminal,
};

mod parameter_blend_oracle {
    include!("../../text/unit/parameter_blend_oracle.rs");
}

mod terminal_alpha {
    use super::*;
    include!("../../text/integration/native_terminal_alpha.rs");
}

fn parameter_blend_asset(swapped: bool) -> (MaterialArtifact, [DirectionalOpticalTerminal; 3]) {
    let (mut artifact, mut terminals) = layered_asset(swapped);
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(71);
    let a = b.surface_with_content_hash(schema, 1).unwrap();
    let metal = b.surface_with_content_hash(schema, 2).unwrap();
    let z = b.surface_with_content_hash(schema, 3).unwrap();
    let w = b.scalar(0.25).unwrap();
    let (top, second) = if swapped { (a, z) } else { (z, a) };
    let mixed = b.parameter_blend(top, second, w).unwrap();
    let interface = b.interface(1.0, 1.3).unwrap();
    let medium = b.medium([0.05, 0.3, 0.1], 0.4).unwrap();
    let layer = b.layer(mixed, metal, interface, medium).unwrap();
    let mask = b.coverage_mask(1.0).unwrap();
    let root = b.coverage(layer, mask).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    artifact.procedural_graph.as_mut().unwrap().optical_graph =
        Some(OpticalGraph::new(program.nodes().to_vec(), program.root()).unwrap());
    terminals[0].parameters.emission_color = [1.0, 0.0, 0.0, 1.0];
    terminals[0].parameters.emission_luminance = 1.0;
    terminals[2].parameters.emission_color = [0.0, 0.0, 1.0, 1.0];
    terminals[2].parameters.emission_luminance = 3.0;
    (artifact, terminals)
}

struct OpenPbrAssetResolver([DirectionalOpticalTerminal; 3]);
impl prism_render_material::directional_codegen::DirectionalOpticalResolver
    for OpenPbrAssetResolver
{
    fn terminal(&self, schema: ClosureSchemaId, hash: u64) -> Option<DirectionalOpticalTerminal> {
        if schema != ClosureSchemaId::new(71) {
            return None;
        }
        self.0.get(hash.checked_sub(1)? as usize).copied()
    }
    fn parameter_blend(
        &self,
        _: &OpticalProgram,
        _: OpticalNodeId,
    ) -> Option<DirectionalOpticalTerminal> {
        None
    }
    fn parameter_blend_schema(
        &self,
        schema: ClosureSchemaId,
    ) -> Option<prism_render_material::directional_codegen::DirectionalParameterBlendSchema> {
        (schema==ClosureSchemaId::new(71)).then_some(prism_render_material::directional_codegen::DirectionalParameterBlendSchema::OpenPbrSurface)
    }
}

fn layered_asset(swapped: bool) -> (MaterialArtifact, [DirectionalOpticalTerminal; 3]) {
    let document = parse_materialx(r#"<materialx><nodegraph name="surface"><open_pbr_surface name="surface"/></nodegraph></materialx>"#).unwrap();
    let mut artifact = MaterialArtifact::build(
        &document,
        MaterialArtifactRequest::surface("surface", "surface"),
        [],
    )
    .unwrap();
    let mut b = OpticalGraphBuilder::new();
    let schema = ClosureSchemaId::new(71);
    let coat_a = b.surface_with_content_hash(schema, 1).unwrap();
    let metal = b.surface_with_content_hash(schema, 2).unwrap();
    let coat_b = b.surface_with_content_hash(schema, 3).unwrap();
    let lower_boundary = b.interface(1.0, 1.1).unwrap();
    let upper_boundary = b.interface(1.0, 1.3).unwrap();
    let lower_medium = b.medium([0.2, 0.05, 0.4], 0.7).unwrap();
    let upper_medium = b.medium([0.05, 0.3, 0.1], 0.4).unwrap();
    let (top, second) = if swapped {
        (coat_a, coat_b)
    } else {
        (coat_b, coat_a)
    };
    let lower = b
        .layer(second, metal, lower_boundary, lower_medium)
        .unwrap();
    let layers = b.layer(top, lower, upper_boundary, upper_medium).unwrap();
    let weight = b.scalar(0.0).unwrap();
    let mixed = b.mix(layers, metal, weight).unwrap();
    let coverage = b.coverage_mask(1.0).unwrap();
    let root = b.coverage(mixed, coverage).unwrap();
    let program = b.finish(root, Default::default()).unwrap();
    let plan = ShadingPlan::single_builtin(BuiltinProgram::Lit);
    artifact.plan = plan.clone();
    artifact.procedural_graph = Some(MaterialGraph {
        nodes: std::collections::BTreeMap::from([
            (
                MaterialNodeId(1),
                MaterialNode::Closure {
                    kind: ClosureKind::Diffuse,
                    inputs: vec![MaterialNodeId(2)],
                },
            ),
            (
                MaterialNodeId(2),
                MaterialNode::Constant(MaterialValue::Scalar(1.0)),
            ),
        ]),
        output: Some(MaterialNodeId(1)),
        plan: Some(plan),
        optical_graph: Some(OpticalGraph::new(program.nodes().to_vec(), program.root()).unwrap()),
        ..Default::default()
    });
    let a = DirectionalOpticalTerminal::new(
        GpuSurfaceParameters {
            base_color: [0.32, 0.24, 0.12, 1.0],
            base_weight: 0.2,
            specular_roughness: 0.34,
            ..Default::default()
        },
        [0.7; 3],
    )
    .unwrap();
    let metal = DirectionalOpticalTerminal::new(
        GpuSurfaceParameters {
            base_color: [0.17, 0.38, 0.71, 1.0],
            base_metalness: 1.0,
            specular_roughness: 0.6,
            anisotropy: 0.35,
            emission_color: [0.2, 0.1, 0.3, 1.0],
            emission_luminance: 0.5,
            ..Default::default()
        },
        [0.0; 3],
    )
    .unwrap();
    let mut z = DirectionalOpticalTerminal::new(
        GpuSurfaceParameters {
            base_color: [0.05, 0.15, 0.25, 1.0],
            base_weight: 0.12,
            specular_roughness: 0.39,
            ..Default::default()
        },
        [0.85, 0.75, 0.6],
    )
    .unwrap();
    z.normal = [-0.3, 0.4, 0.8660254];
    (artifact, [a, metal, z])
}

fn table_for_response(response: &MaterialRuntimeResponse) -> MaterialExecutionTables {
    let mut tables = MaterialExecutionTables::builtin();
    let optical = response
        .publish_optical_program(&mut tables)
        .unwrap()
        .unwrap();
    let base = tables
        .binding_for_plan(&response.record.response_plan)
        .unwrap();
    let family = tables.execution_family_for_binding(base).unwrap();
    tables
        .register_plan_with_optical_program(
            response.record.response_plan.clone(),
            base.response_program_index,
            None,
            family,
            ChannelMask::default(),
            Some(optical),
        )
        .unwrap();
    tables
}

struct AssetProvider<'a> {
    program: &'a OpticalProgram,
    block: &'a DirectionalParameterBlock,
}

impl LayeredSurfaceProvider for AssetProvider<'_> {
    fn terminal(
        &self,
        schema: ClosureSchemaId,
        hash: u64,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        let index = self.block.layout().slots().iter().position(|slot| {
            self.program.nodes().iter().any(|node| node.id == slot.node && matches!(node.op,
                OpticalOp::SurfaceClosure { schema: s, content_hash: h } if s == schema && h == hash))
        })?;
        let terminal = self.block.terminals()[index];
        LayeredTerminal::from_sampled_parameters(
            &terminal.parameters, terminal.normal, terminal.tangent, terminal.beam_transmittance,
        ).ok()
    }
    fn parameter_blend(
        &self,
        program: &OpticalProgram,
        node: OpticalNodeId,
        inputs: Option<&DirectionalParameterBlock>,
        _: &LayeredShadingContext,
    ) -> Option<LayeredTerminal> {
        let block = inputs.unwrap_or(self.block);
        let (terminal, variance) = parameter_blend_oracle::resolve(
            program,
            node,
            Some(block),
            &|schema, hash| {
                let index=block.layout().slots().iter().position(|slot|program.nodes().iter().any(|n|
                n.id==slot.node && matches!(n.op,OpticalOp::SurfaceClosure {schema:s,content_hash:h} if s==schema && h==hash)))?;
                Some((block.terminals()[index], 0.0))
            },
        )?;
        let mut layer = LayeredTerminal::from_sampled_parameters(
            &terminal.parameters, terminal.normal, terminal.tangent, terminal.beam_transmittance,
        ).ok()?;
        layer.surface.normal_variance = variance;
        Some(layer)
    }
}

fn reference_pixels(response: &MaterialRuntimeResponse, width: u32, height: u32) -> Vec<[f32; 16]> {
    let program = response.optical_program.as_ref().unwrap();
    let block = response.record.optical_parameters.as_ref().unwrap();
    let provider = AssetProvider { program, block };
    reference_pixels_with_provider(response, width, height, &provider)
}

fn reference_pixels_with_provider(
    response: &MaterialRuntimeResponse,
    width: u32,
    height: u32,
    provider: &impl LayeredSurfaceProvider,
) -> Vec<[f32; 16]> {
    let program = response.optical_program.as_ref().unwrap();
    let block = response.record.optical_parameters.as_ref().unwrap();
    let compiled = CompiledLayeredResponse::compile(program.clone()).unwrap();
    let mut workspace = compiled.workspace();
    let mut image = vec![[0.0; 16]; (width * height) as usize];
    for (index, pixel) in image.iter_mut().enumerate() {
        let x = 2.0 * (index as u32 % width) as f32 / width as f32 + 1.0 / width as f32 - 1.0;
        let y = 1.0 - 2.0 * (index as u32 / width) as f32 / height as f32 - 1.0 / height as f32;
        if x.abs() >= 0.5 || y.abs() >= 0.5 {
            continue;
        }
        let context = LayeredShadingContext {
            frame: ShadingFrame {
                normal: [0.0, 0.0, 1.0],
                view: [-x, -y, 2.0],
                tangent: [1.0, 0.0, 0.0],
                bitangent: [0.0, 1.0, 0.0],
            },
            geometry_normal: [0.0, 0.0, 1.0],
            position: [x, y, 0.0],
            uv: [x + 0.5, y + 0.5],
            uv_footprint: Some([[2.0 / width as f32, 0.0], [0.0, -2.0 / height as f32]]),
            uv_footprint_area: Some(4.0 / (width * height) as f32),
        };
        compiled
            .prepare_with_inputs(&mut workspace, provider, &context, block)
            .unwrap();
        let value = compiled
            .integrate_direct_samples(
                &mut workspace,
                [DirectLightSample {
                    direction: [0.0, 0.0, 1.0],
                    illuminance: [1.0; 3],
                    visibility: 1.0,
                }],
                1,
                &LobeSampleBudget::default(),
            )
            .unwrap();
        pixel[0..3].copy_from_slice(&value.direct);
        pixel[9..12].copy_from_slice(&value.transmission);
        pixel[12..15].copy_from_slice(&value.emission);
        pixel[15] = value.alpha;
    }
    image
}

mod textures {
    use super::*;
    include!("native_bound_layer_textures.rs");
}

fn edit_response(
    base: &MaterialRuntimeResponse,
    step: u32,
    swapped: bool,
) -> MaterialRuntimeResponse {
    let mut response = base.clone();
    response.record.revision += step;
    let block = response.record.optical_parameters.as_mut().unwrap();
    let top_hash = if swapped { 1 } else { 3 };
    let program = response.optical_program.as_ref().unwrap();
    let terminal = block.layout().slots().iter().position(|slot| program.nodes().iter().any(|n|
        n.id == slot.node && matches!(n.op, OpticalOp::SurfaceClosure { content_hash, .. } if content_hash == top_hash))).unwrap();
    if step == 1 || step == 2 {
        let mut t = block.terminals()[terminal];
        if step == 1 {
            t.parameters.base_weight = 0.0;
            t.parameters.specular_weight = 0.0;
            t.beam_transmittance = [1.0; 3];
        } else {
            t.normal = [0.6, 0.0, 0.8];
        }
        block.set_terminal(terminal, t).unwrap();
    }
    let inputs = block.layout().inputs().to_vec();
    for slot in inputs {
        let value = match (step, slot.default) {
            (1, DirectionalInputValue::Interface { eta_b: 1.3, .. }) => {
                Some(DirectionalInputValue::Interface {
                    eta_a: 1.0,
                    eta_b: 1.0,
                    roughness: 0.0,
                    normal_variance: 0.0,
                })
            }
            (1, DirectionalInputValue::Medium { thickness: 0.4, .. }) => {
                Some(DirectionalInputValue::Medium {
                    absorption: [0.0; 3],
                    thickness: 0.0,
                })
            }
            (3, DirectionalInputValue::Medium { thickness, .. }) => {
                Some(DirectionalInputValue::Medium {
                    absorption: [0.0; 3],
                    thickness,
                })
            }
            (4, DirectionalInputValue::Interface { eta_b: 1.3, .. }) => {
                Some(DirectionalInputValue::Interface {
                    eta_a: 1.4,
                    eta_b: 1.1,
                    roughness: 0.0,
                    normal_variance: 0.0,
                })
            }
            (5, DirectionalInputValue::Scalar(_)) => Some(DirectionalInputValue::Scalar(0.65)),
            (6, DirectionalInputValue::Coverage(_)) => Some(DirectionalInputValue::Coverage(0.4)),
            _ => None,
        };
        if let Some(value) = value {
            block.set_input(slot.node, value).unwrap();
        }
    }
    response
}

#[test]
fn native_main_world_bound_directional_asset_updates_and_pins_inflight_bytes() {
    run_bound_directional_asset(false);
}

#[test]
fn native_main_world_runtime_parameter_blend_updates_fields_before_lighting() {
    run_bound_directional_asset(true);
}

fn run_bound_directional_asset(parameter_blend: bool) {
    let mut order_baselines = Vec::new();
    for swapped in [false, true] {
        let Some((gate, instance)) = require_adapter() else {
            return;
        };
        let mut app = App::new();
        app.add_plugins(PrismRenderPlugin::with_config(
            instance,
            RenderAppConfig::new(rhi::Extent3d::new_2d(INITIAL_WIDTH, INITIAL_HEIGHT)),
        ));
        app.add_plugins(PrismVisibilityPlugin);
        // Add copy-source observation to the normal producer allocation before
        // any frame. The production sync, ownership, COW and graph paths remain
        // responsible for every byte; this test never writes a GPU material row.
        {
            let render = app.sub_app_mut(RenderApp).unwrap();
            let device = render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .device_handle();
            let previous = render
                .world
                .resource::<MaterialParameterBuffers>()
                .snapshot()
                .unwrap();
            let observable = MaterialParameterBuffers::new_owned(
                device,
                previous.header_capacity(),
                previous.parameter_capacity_words(),
                previous.texture_capacity_rows(),
                rhi::BufferUsages::COPY_SRC,
            );
            render.world.insert_resource(observable);
        }
        let (artifact, terminals) = if parameter_blend {
            parameter_blend_asset(swapped)
        } else {
            layered_asset(swapped)
        };
        let response = artifact
            .compile_runtime_response_with_bound_directional_resolver(
                SceneMaterialHandle::new(1, 1),
                1,
                &OpenPbrAssetResolver(terminals),
            )
            .unwrap();
        let tables = table_for_response(&response);
        let fixture =
            scene_fixture_with_record(&mut app, tables.clone(), DynamicChannels::NONE, |handle| {
                assert_eq!(handle, response.record.handle);
                response.record.clone()
            });
        let publish = |app: &mut App, response: MaterialRuntimeResponse| {
            app.world_mut()
                .resource_mut::<PrismRenderScene>()
                .publish_material_runtime_response(response, DynamicChannels::NONE, tables.clone())
                .unwrap();
        };
        publish(&mut app, response.clone());
        {
            let render = app.get_sub_app(RenderApp).unwrap();
            let queue = render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .queue();
            gate.release(&queue.inner);
        }
        app.update();
        assert!(app
            .get_sub_app(RenderApp)
            .unwrap()
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .wait_idle());
        app.update();
        let execution_epoch = app.world().resource::<PrismRenderScene>().execution_epoch();
        let render = app.get_sub_app(RenderApp).unwrap();
        assert!(render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .wait_idle());
        let pinned = render
            .world
            .resource::<MaterialParameterBuffers>()
            .snapshot()
            .unwrap();
        let queue = render
            .world
            .resource::<RenderRuntimeResource<DelayedInstance>>()
            .runtime()
            .queue();
        let old_headers = queue
            .inner
            .read_buffer(
                pinned.headers(),
                u64::from(pinned.header_capacity())
                    * size_of::<prism_render_material::GpuMaterialHeader>() as u64,
            )
            .unwrap();
        let old_parameters = queue
            .inner
            .read_buffer(
                pinned.parameters(),
                u64::from(pinned.parameter_capacity_words()) * 4,
            )
            .unwrap();
        let mut baseline_pipelines = None;
        let mut baseline_response = None::<Vec<[f32; 16]>>;
        for step in 0..=6 {
            let updated = edit_response(&response, step, swapped);
            if step > 0 {
                publish(&mut app, updated.clone());
            }
            assert_eq!(
                app.world().resource::<PrismRenderScene>().execution_epoch(),
                execution_epoch
            );
            if step == 0 {
                gate.block();
            }
            gate.take_pipelines();
            {
                let render = app.sub_app_mut(RenderApp).unwrap();
                render.world.insert_resource(RenderFrameStats::default());
                render
                    .world
                    .insert_resource(NativeFrameExecution::default());
            }
            app.update();
            let mut pipelines = gate.take_pipelines();
            if step == 1 {
                // Queue buffers have an explicit completion gate. The new
                // material allocation may upload while the previous graph is
                // logically in flight, but the next draw must wait for that
                // graph's proof before reusing its queue resources.
                {
                    let render = app.get_sub_app(RenderApp).unwrap();
                    assert!(pipelines.is_empty());
                    assert_eq!(
                        render.world.resource::<NativeFrameExecution>().phase(),
                        NativeFramePhase::AdmissionFailed
                    );
                    assert_eq!(
                        render
                            .world
                            .resource::<prism_render_app::SurfaceViewQueues>()
                            .error(),
                        Some(prism_render_app::SurfaceViewQueueError::CompletionUnconfirmed)
                    );
                    let buffers = render.world.resource::<MaterialParameterBuffers>();
                    let pending = buffers.snapshot().unwrap();
                    assert_ne!(pending.parameters(), pinned.parameters());
                    assert_eq!(
                        pending.execution_table_version(),
                        pinned.execution_table_version()
                    );
                    assert_eq!(
                        buffers.header(fixture.material.index).unwrap().revision,
                        updated.record.revision
                    );
                    let runtime = render
                        .world
                        .resource::<RenderRuntimeResource<DelayedInstance>>()
                        .runtime();
                    let queue = runtime.queue();
                    assert_eq!(
                        queue
                            .inner
                            .read_buffer(pinned.headers(), old_headers.len() as u64)
                            .unwrap(),
                        old_headers
                    );
                    assert_eq!(
                        queue
                            .inner
                            .read_buffer(pinned.parameters(), old_parameters.len() as u64)
                            .unwrap(),
                        old_parameters
                    );
                    let header = buffers.header(fixture.material.index).unwrap();
                    let actual = queue
                        .inner
                        .read_buffer(
                            pending.parameters(),
                            u64::from(pending.parameter_capacity_words()) * 4,
                        )
                        .unwrap();
                    let expected = updated
                        .record
                        .optical_parameters
                        .as_ref()
                        .unwrap()
                        .pack_for_owner(
                            header.parameter_offset,
                            header.texture_offset,
                            header.generation,
                            header.revision,
                        );
                    let offset = header.optical_parameter_offset as usize * 4;
                    assert_eq!(
                        actual[offset..offset + expected.len() * 4],
                        bytemuck::cast_slice::<u32, u8>(&expected)[..]
                    );
                    gate.release(&queue.inner);
                    assert!(runtime.wait_idle());
                }
                {
                    let render = app.sub_app_mut(RenderApp).unwrap();
                    render.world.insert_resource(RenderFrameStats::default());
                    render
                        .world
                        .insert_resource(NativeFrameExecution::default());
                }
                app.update();
                pipelines = gate.take_pipelines();
            }
            assert!(
                pipelines
                    .iter()
                    .any(|p| matches!(p, SubmittedPipeline::Compute(_))),
                "step={step}, frame={:?}, stats={:?}, uploads={:?}",
                app.get_sub_app(RenderApp)
                    .unwrap()
                    .world
                    .resource::<NativeFrameExecution>(),
                app.get_sub_app(RenderApp)
                    .unwrap()
                    .world
                    .resource::<RenderFrameStats>(),
                app.get_sub_app(RenderApp)
                    .unwrap()
                    .world
                    .resource::<prism_render_app::MaterialUploadStats>()
            );
            assert!(pipelines
                .iter()
                .any(|p| matches!(p, SubmittedPipeline::Render(_))));
            if let Some(expected) = &baseline_pipelines {
                assert_eq!(
                    &pipelines, expected,
                    "numeric edits must reuse submitted pipeline identities"
                );
            } else {
                baseline_pipelines = Some(pipelines);
            }
            let (key, target) = target_snapshot(&app);
            let render = app.get_sub_app(RenderApp).unwrap();
            let stats = render.world.resource::<RenderFrameStats>();
            assert_eq!((stats.draws_queued, stats.draws_recorded), (1, 1));
            let lifecycle = render.world.resource::<NativeFrameExecution>();
            assert_eq!(lifecycle.graph_count(), 1);
            assert!(matches!(
                lifecycle.phase(),
                NativeFramePhase::Submitted | NativeFramePhase::Completed
            ));
            if step == 0 {
                assert_eq!(lifecycle.phase(), NativeFramePhase::Submitted);
            }
            let buffers = render.world.resource::<MaterialParameterBuffers>();
            let live = buffers.snapshot().unwrap();
            assert_eq!(
                live.execution_table_version(),
                pinned.execution_table_version()
            );
            let header = buffers.header(fixture.material.index).unwrap();
            assert_eq!(header.revision, updated.record.revision);
            let queue = render
                .world
                .resource::<RenderRuntimeResource<DelayedInstance>>()
                .runtime()
                .queue();
            let header_bytes = queue
                .inner
                .read_buffer(
                    live.headers(),
                    u64::from(live.header_capacity())
                        * size_of::<prism_render_material::GpuMaterialHeader>() as u64,
                )
                .unwrap();
            let offset = fixture.material.index as usize
                * size_of::<prism_render_material::GpuMaterialHeader>();
            let gpu_header: prism_render_material::GpuMaterialHeader = bytemuck::pod_read_unaligned(
                &header_bytes
                    [offset..offset + size_of::<prism_render_material::GpuMaterialHeader>()],
            );
            assert_eq!(&gpu_header, header);
            let words = queue
                .inner
                .read_buffer(
                    live.parameters(),
                    u64::from(live.parameter_capacity_words()) * 4,
                )
                .unwrap();
            let expected_words = updated
                .record
                .optical_parameters
                .as_ref()
                .unwrap()
                .pack_for_owner(
                    header.parameter_offset,
                    header.texture_offset,
                    header.generation,
                    header.revision,
                );
            let offset = header.optical_parameter_offset as usize * 4;
            assert_eq!(
                words[offset..offset + expected_words.len() * 4],
                bytemuck::cast_slice::<u32, u8>(&expected_words)[..]
            );
            if step > 0 {
                assert_ne!(
                    live.parameters(),
                    pinned.parameters(),
                    "old frame owns a distinct immutable allocation"
                );
                assert_eq!(
                    queue
                        .inner
                        .read_buffer(pinned.headers(), old_headers.len() as u64)
                        .unwrap(),
                    old_headers
                );
                assert_eq!(
                    queue
                        .inner
                        .read_buffer(pinned.parameters(), old_parameters.len() as u64)
                        .unwrap(),
                    old_parameters
                );
            }
            let hdr = queue
                .read_texture_rgba16f(target.texture(), key.width, key.height)
                .unwrap();
            let actual = response_readback(queue, target);
            let ids = queue
                .inner
                .read_texture_r32uint(target.surface_id_texture(), key.width, key.height)
                .unwrap();
            let expected = reference_pixels(&updated, key.width, key.height);
            let mut covered = 0;
            for (index, (gpu, cpu)) in actual.iter().zip(&expected).enumerate() {
                if cpu[15] != 0.0 {
                    covered += 1;
                    assert_eq!(ids[index], fixture.material.index);
                }
                for lane in 0..16 {
                    assert!(
                        (gpu[lane] - cpu[lane]).abs() <= 0.003,
                        "swapped={swapped}, step={step}, pixel={index}, lane={lane}: GPU {} CPU {}",
                        gpu[lane],
                        cpu[lane]
                    );
                }
                for lane in 0..4 {
                    let value = if lane == 3 {
                        cpu[15]
                    } else {
                        cpu[lane] + cpu[9 + lane] + cpu[12 + lane]
                    };
                    assert!((hdr[index][lane] - value).abs() <= 0.004, "HDR swapped={swapped}, step={step}, pixel={index}, lane={lane}: GPU {} CPU {value}", hdr[index][lane]);
                }
            }
            assert_eq!(covered, 16);
            if step == 0 {
                baseline_response = Some(actual.clone());
                order_baselines.push(actual.clone());
            } else {
                let lanes = if step == 6 { 15..16 } else { 0..15 };
                assert!(
                    actual
                        .iter()
                        .zip(baseline_response.as_ref().unwrap())
                        .any(|(a, b)| lanes.clone().any(|lane| (a[lane] - b[lane]).abs() > 1.0e-5)),
                    "step {step} must visibly change its declared channels"
                );
            }
            assert_eq!(
                render
                    .world
                    .resource::<RenderMaterials>()
                    .registry()
                    .record_at(fixture.material.index),
                Some(&updated.record)
            );
        }
    }
    assert!(
        order_baselines[0]
            .iter()
            .zip(&order_baselines[1])
            .any(|(a, b)| (0..15).any(|lane| (a[lane] - b[lane]).abs() > 0.001)),
        "interchanging the coats must change the rendered image"
    );
}
