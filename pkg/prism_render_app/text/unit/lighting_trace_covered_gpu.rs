// Physical visibility acceptance: only production traversal writes the hits.
use super::*;
use prism_render_architecture::ray_scene::RayHitIdentity;

mod resource_lifetime_tests {
    use super::*;
    include!("lighting_trace_covered_lifetime.rs");
}
mod snapshot_tests {
    use super::*;
    include!("lighting_trace_covered_snapshots.rs");
}

const COVERED_EPOCH: u64 = 23;
const COVERED_REVISION: u32 = 11;
const COVERED_PRIMITIVE_BASE: u32 = 1000;

// Both resource layouts must parse and resolve the actual linked library.
// Physical tests below additionally validate types and dispatch on Metal.
#[test]
fn covered_traversal_links_the_shipping_material_and_geometry_libraries() {
    let link = prism_render_material::response_source::linked_registered_response_wgsl(&[]);
    for bindless in [false, true] {
        let source = super::super::covered_gpu::shader_source(&link, bindless);
        let mut module: wesl::syntax::TranslationUnit = source
            .parse()
            .unwrap_or_else(|error| panic!("WGSL syntax: {error:?}"));
        wesl::SyntaxUtil::retarget_idents(&mut module);
        wesl::validate_wgsl(&module).unwrap_or_else(|error| panic!("WGSL linkage: {error:?}"));
    }
}

#[derive(Clone, Copy, Debug)]
enum Boundary {
    Hole,
    Opaque,
    Invalid,
    Dissolved,
    Fractional,
}

impl Boundary {
    fn slot(self) -> u32 {
        match self {
            Self::Hole => 0,
            Self::Opaque => 1,
            Self::Invalid => 2,
            Self::Dissolved => 3,
            Self::Fractional => 4,
        }
    }
}

fn covered_scene(planes: &[(f32, Boundary)], internal_nodes: bool) -> PackedTraceScene {
    assert!(!planes.is_empty());
    let triangles = planes
        .iter()
        .enumerate()
        .map(|(index, &(distance, _))| {
            Triangle::new(
                [-1.0, -1.0, -distance],
                [1.0, -1.0, -distance],
                [0.0, 1.0, -distance],
                COVERED_PRIMITIVE_BASE + index as u32,
            )
        })
        .collect::<Vec<_>>();
    let bvh = Bvh::build_with(
        &triangles,
        BvhBuildConfig {
            max_leaf_primitives: if internal_nodes { 1 } else { triangles.len() },
            ..Default::default()
        },
    );
    let attributes = bvh
        .primitives()
        .iter()
        .map(|triangle| {
            let index = (triangle.primitive - COVERED_PRIMITIVE_BASE) as usize;
            let slot = planes[index].1.slot();
            // Distinct UVs distinguish the selected boundary from a front hole.
            let uv_base = (index % 7) as f32 * 0.125;
            RayHitAttributeRecord::new(
                RayHitIdentity::new(17, triangle.primitive, 7 + slot).with_material_proof(
                    slot,
                    COVERED_REVISION,
                    COVERED_EPOCH,
                    [0; 5],
                ),
                [[uv_base, 0.0], [uv_base + 1.0, 0.0], [uv_base, 1.0]],
                [[0.0, 0.0, 1.0]; 3],
            )
        })
        .collect();
    let packed = GpuBvhBuffers::from_bvh(&bvh)
        .with_hit_attributes(attributes)
        .expect("coverage scene has an attribute record for every packed triangle");
    let scene = PackedTraceScene::from(&packed);
    scene.validate().unwrap();
    validate_secondary_attributes(&scene).unwrap();
    if internal_nodes {
        assert!(scene
            .nodes
            .chunks_exact(NODE_WORDS)
            .any(|node| node[8] == 0));
    } else {
        assert_eq!(scene.nodes.len(), NODE_WORDS);
        assert_eq!(scene.nodes[8] as usize, planes.len());
        // Tests of invalid-before-opaque and coplanar permutations require
        // this exact leaf order, rather than an incidental builder ordering.
        for (index, triangle) in scene.triangles.chunks_exact(TRIANGLE_WORDS).enumerate() {
            assert_eq!(triangle[9], COVERED_PRIMITIVE_BASE + index as u32);
        }
    }
    scene
}

fn covered_rays(count: usize) -> Vec<TraceRay> {
    (0..count)
        .map(|index| TraceRay {
            origin: [(index % 129) as f32 / 256.0 - 0.25, 0.0, 0.0],
            direction: [0.0, 0.0, -1.0],
            t_min: 0.0,
            t_max: 256.0,
            direction_pdf: 1.0,
            selection_u01: 0.5,
            differentials: None,
        })
        .collect()
}

// Lower advertised limits force the real hardware path through split scene
// admission and across texture rows/layers, without substituting a null device.
struct CoveredLimitsDevice {
    inner: Arc<prism_render_driver_wgpu::WgpuDevice>,
    capabilities: rhi::DeviceCapabilities,
}

macro_rules! covered_forward_device_calls {
    ($($name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)?;)*) => {
        $(fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
            self.inner.$name($($arg),*)
        })*
    };
}

impl RenderDevice for CoveredLimitsDevice {
    fn capabilities(&self) -> &rhi::DeviceCapabilities {
        &self.capabilities
    }

    covered_forward_device_calls! {
        create_buffer(descriptor: &rhi::BufferDescriptor) -> rhi::BufferId;
        create_texture(descriptor: &rhi::TextureDescriptor) -> rhi::TextureId;
        create_texture_view(texture: rhi::TextureId, descriptor: &rhi::TextureViewDescriptor) -> rhi::TextureViewId;
        create_sampler(descriptor: &rhi::SamplerDescriptor) -> rhi::SamplerId;
        create_shader_module(descriptor: &rhi::ShaderModuleDescriptor) -> rhi::ShaderModuleId;
        create_bind_group_layout(descriptor: &rhi::BindGroupLayoutDescriptor) -> rhi::BindGroupLayoutId;
        create_bind_group(descriptor: &rhi::BindGroupDescriptor) -> rhi::BindGroupId;
        create_pipeline_layout(descriptor: &rhi::PipelineLayoutDescriptor) -> rhi::PipelineLayoutId;
        create_render_pipeline(descriptor: &rhi::RenderPipelineDescriptor) -> rhi::RenderPipelineId;
        create_compute_pipeline(descriptor: &rhi::ComputePipelineDescriptor) -> rhi::ComputePipelineId;
        destroy_buffer(id: rhi::BufferId);
        destroy_texture(id: rhi::TextureId);
        destroy_texture_view(id: rhi::TextureViewId);
        destroy_sampler(id: rhi::SamplerId);
        destroy_shader_module(id: rhi::ShaderModuleId);
        destroy_bind_group_layout(id: rhi::BindGroupLayoutId);
        destroy_bind_group(id: rhi::BindGroupId);
        destroy_pipeline_layout(id: rhi::PipelineLayoutId);
        destroy_render_pipeline(id: rhi::RenderPipelineId);
        destroy_compute_pipeline(id: rhi::ComputePipelineId);
    }
}

struct CoveredGpuFixture {
    trace: Option<LightingTraceGpu>,
    input: NativeGiMaterialEvaluatorInput<'static>,
    buffers: Vec<rhi::BufferId>,
    device: Arc<prism_render_driver_wgpu::WgpuDevice>,
    queue: prism_render_driver_wgpu::WgpuQueue,
    constrained: bool,
    hit_output: Option<TraceGraphBuffer>,
}

impl CoveredGpuFixture {
    fn new(constrained: bool) -> Option<Self> {
        Self::new_with_portable(constrained, false)
    }

    fn new_with_portable(constrained: bool, portable: bool) -> Option<Self> {
        let (device, queue) = match WgpuInstance::new().request_default_hardware_device() {
            Ok(pair) => pair,
            Err(HardwareDeviceError::NoAdapter) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 requires a physical covered-trace adapter"
                );
                eprintln!("SKIPPED physical covered-trace acceptance: no adapter");
                return None;
            }
            Err(HardwareDeviceError::NonHardware(evidence)) => {
                assert!(
                    !require_hardware_gpu(),
                    "PRISM_REQUIRE_GPU=1 requires physical covered trace: {evidence}"
                );
                eprintln!("SKIPPED physical covered-trace acceptance: {evidence}");
                return None;
            }
            Err(HardwareDeviceError::Device(error)) => {
                panic!("physical covered-trace device creation failed: {error}");
            }
        };
        let device = Arc::new(device);
        let erased: Arc<dyn RenderDevice + Send + Sync> = if constrained || portable {
            let mut capabilities = *device.capabilities();
            if constrained {
                assert!(capabilities.limits.max_storage_buffer_binding_size >= 32_768);
                assert!(capabilities.limits.max_texture_dimension_2d >= 16);
                assert!(capabilities.limits.max_texture_array_layers >= 8);
                capabilities.limits.max_storage_buffer_binding_size = 32_768;
                capabilities.limits.max_texture_dimension_2d = 16;
            }
            if portable {
                // Exercise the portable shader on every hardware adapter,
                // including adapters whose native capabilities are bindless.
                capabilities.features.remove(rhi::Features::BINDLESS);
            }
            Arc::new(CoveredLimitsDevice {
                inner: device.clone(),
                capabilities,
            })
        } else {
            device.clone()
        };
        let mut headers = Vec::new();
        let mut parameters = Vec::new();
        for boundary in [
            Boundary::Hole,
            Boundary::Opaque,
            Boundary::Invalid,
            Boundary::Dissolved,
            Boundary::Fractional,
        ] {
            let slot = boundary.slot();
            let mut record = prism_render_material::fallback_material_record(
                prism_render_architecture::abi::GenerationalHandle::new(slot, 7 + slot),
                u64::from(COVERED_REVISION),
            );
            record.closure_mask = 1 << prism_render_material::ClosureKind::Emission as u32;
            record.surface = prism_render_material::GpuSurfaceParameters::default();
            record.surface.alpha_cutoff = 0.5;
            record.surface.geometry_opacity = if matches!(boundary, Boundary::Hole) {
                0.0
            } else {
                1.0
            };
            record.surface.base_color[3] = if matches!(boundary, Boundary::Fractional) {
                0.25
            } else {
                1.0
            };
            let mut header = record.header(parameters.len() as u32, 0, COVERED_EPOCH);
            header.execution_plan_index = 0;
            header.execution_program_index = 0;
            header.execution_package_index = 0;
            header.execution_permutation_low = 0;
            header.execution_permutation_high = 0;
            header.render_class = match boundary {
                Boundary::Hole => 2,
                Boundary::Fractional => 4,
                _ => 0,
            };
            if matches!(boundary, Boundary::Dissolved) {
                header.dynamic_dissolve = 1.0f32.to_bits();
            }
            if matches!(boundary, Boundary::Invalid) {
                // Geometry proof is complete; the real header disagrees with
                // its generation. This is uncertainty, never a transparent hole.
                header.generation += 1;
            }
            parameters.extend(record.packed_parameters().pack());
            headers.push(header);
        }
        // Builtin Unlit uses the split-response family and no optical program.
        let plans = vec![[0, u32::MAX, 1, 0, 0, 0, 0, u32::MAX]];
        let programs = vec![[2, 0, 1, 0, 2]];
        let texture_row = prism_render_material::GpuMaterialTexture::default();
        let mut buffers = Vec::new();
        let mut upload = |label: &str, bytes: &[u8], usage: BufferUsages| {
            let id = device.create_buffer(&BufferDescriptor {
                label: Some(label.into()),
                ..BufferDescriptor::new(bytes.len() as u64, usage | BufferUsages::COPY_DST)
            });
            queue.write_buffer(id, 0, bytes);
            buffers.push(id);
            TraceGraphBuffer {
                id,
                size_bytes: bytes.len() as u64,
            }
        };
        let material_headers = upload(
            "covered-real-headers",
            bytemuck::cast_slice(&headers),
            BufferUsages::STORAGE,
        );
        let material_parameters = upload(
            "covered-real-parameters",
            bytemuck::cast_slice(&parameters),
            BufferUsages::STORAGE,
        );
        let material_texture_rows = upload(
            "covered-empty-texture-table",
            bytemuck::bytes_of(&texture_row),
            BufferUsages::STORAGE,
        );
        let execution_plans = upload(
            "covered-real-plans",
            bytemuck::cast_slice(&plans),
            BufferUsages::STORAGE,
        );
        let execution_programs = upload(
            "covered-real-programs",
            bytemuck::cast_slice(&programs),
            BufferUsages::STORAGE,
        );
        let lobe_sample_budget = upload(
            "covered-lobe-budget",
            bytemuck::cast_slice(&[0u32; 8]),
            BufferUsages::UNIFORM,
        );
        let direct_textures = erased
            .capabilities()
            .features
            .contains(rhi::Features::BINDLESS)
            .then(|| {
                NativeMaterialTextureBindingOwner::build(
                    erased.clone(),
                    &queue,
                    &crate::RenderAssets::<crate::GpuImage>::new(),
                    &crate::TextureSlotHeap::new(MATERIAL_TEXTURE_HEAP_CAPACITY),
                )
                .expect("bindless covered trace needs an actual generation-owned empty heap")
            });
        let input = NativeGiMaterialEvaluatorInput {
            frame_owner: None,
            incident_lighting: NativeGiIncidentLighting::UnitNormalProbe,
            config: NativeGiMaterialEvaluatorConfig {
                abi_version: NATIVE_GI_MATERIAL_EVALUATOR_ABI_VERSION,
                material_epoch_low: COVERED_EPOCH as u32,
                material_epoch_high: 0,
                execution_table_version: 1,
                vt_generation_low: 0,
                vt_generation_high: 0,
                material_header_count: headers.len() as u32,
                parameter_word_count: parameters.len() as u32,
                texture_row_count: 1,
                execution_plan_count: 1,
                execution_program_count: 1,
                texture_slot_count: 0,
                vt_page_table_word_count: 0,
                lighting_mode: 2,
                _padding: [0; 2],
            },
            material_headers,
            material_parameters,
            material_texture_rows,
            execution_plans,
            execution_programs,
            execution_plan_rows: Arc::new(plans),
            execution_program_rows: Arc::new(programs),
            registered_response_wgsl: Arc::from(
                prism_render_material::response_source::linked_registered_response_wgsl(&[]),
            ),
            vt: None,
            direct_textures: None,
            lobe_sample_budget: Some(lobe_sample_budget),
            camera_view: None,
        frame_shadow: None,
        shadow_atlas: None,
        shadow_sampler: None,
        }
        .with_direct_textures(direct_textures);
        Some(Self {
            trace: Some(LightingTraceGpu::new(erased)),
            input,
            buffers,
            device,
            queue,
            constrained,
            hit_output: None,
        })
    }

    fn trace(&mut self, scene: &PackedTraceScene, rays: &[TraceRay]) -> Vec<u32> {
        self.trace_borrowed(&BorrowedPackedTraceScene::from(scene), rays)
    }

    fn trace_borrowed(
        &mut self,
        scene: &BorrowedPackedTraceScene<'_>,
        rays: &[TraceRay],
    ) -> Vec<u32> {
        assert_eq!(HIT_WORDS, 44);
        let size = (rays.len() * 44 * 4) as u64;
        if self
            .hit_output
            .is_none_or(|output| output.size_bytes < size)
        {
            let id = self.device.create_buffer(&BufferDescriptor::new(
                size,
                BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            ));
            self.buffers.push(id);
            self.hit_output = Some(TraceGraphBuffer {
                id,
                size_bytes: size,
            });
        }
        let output = self.hit_output.unwrap().id;
        let recorder = self
            .trace
            .as_mut()
            .unwrap()
            .prepare_graph_with_material_evaluator(
                &self.queue,
                scene,
                rays,
                output,
                size,
                None,
                Some(self.input.clone()),
                None,
            )
            .expect("real geometry and material tables must admit fused coverage");
        assert_eq!(recorder.hits.size_bytes, size);
        let textures = recorder
            .covered_scene_textures
            .expect("material input must configure fused coverage textures");
        if self.constrained {
            let layout = self.trace.as_ref().unwrap().scene_layout.unwrap();
            assert!(
                layout.size > 32_768,
                "fixture must exceed one storage binding"
            );
            assert!(layout.ranges.iter().all(|range| range.size <= 32_768));
            assert!(textures
                .iter()
                .all(|t| t.extent.width <= 16 && t.extent.height <= 16));
            assert!(
                textures[2].extent.depth_or_array_layers > 1,
                "attribute reads must cross array layers"
            );
        }
        let mut encoder = rhi::CommandEncoder::new();
        // No seed, CPU hit upload, or separate evaluator dispatch can affect
        // visibility: production record() alone must find the covered boundary.
        recorder.record(&mut encoder);
        self.queue.submit(&[encoder.finish()]);
        let bytes = self
            .queue
            .read_buffer(output, size)
            .expect("physical covered-trace output must finish readback");
        assert_eq!(bytes.len(), size as usize);
        bytemuck::try_cast_slice::<u8, u32>(&bytes)
            .unwrap()
            .to_vec()
    }
}

// This CPU/RHI fixture publishes real shader inputs. It does not exercise the
// production VT producer or certify its publication/retirement lifecycle.
// The input lease owns this allocation, so it survives every trace readback
// and is destroyed only after the fixture and all retained leases release it.
struct CoveredAlphaAtlas {
    device: Arc<dyn RenderDevice + Send + Sync>,
    pages: rhi::BufferId,
    config: rhi::BufferId,
    texture: rhi::TextureId,
    view: rhi::TextureViewId,
    sampler: rhi::SamplerId,
}

impl CoveredAlphaAtlas {
    fn upload_alpha(&self, queue: &dyn RenderQueue, alpha: u8) {
        queue.write_texture(
            rhi::TextureWrite {
                texture: self.texture,
                mip_level: 0,
                origin: [0; 3],
                size: rhi::Extent3d::new_2d(1, 1),
            },
            &[255u8, 255, 255, alpha],
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
        );
    }
}

impl Drop for CoveredAlphaAtlas {
    fn drop(&mut self) {
        self.device.destroy_sampler(self.sampler);
        self.device.destroy_texture_view(self.view);
        self.device.destroy_texture(self.texture);
        self.device.destroy_buffer(self.config);
        self.device.destroy_buffer(self.pages);
    }
}

#[test]
fn hardware_covered_trace_reads_real_alpha_and_blocks_unproven_texture_inputs() {
    let Some(mut gpu) = CoveredGpuFixture::new_with_portable(false, true) else {
        return;
    };
    let device = gpu.trace.as_ref().unwrap().device.clone();
    assert!(!device
        .capabilities()
        .features
        .contains(rhi::Features::BINDLESS));
    assert!(gpu.input.direct_textures.is_none());
    assert_eq!(gpu.input.config.texture_slot_count, 0);

    let texture = device.create_texture(&rhi::TextureDescriptor {
        label: Some("covered-real-alpha-portable-atlas".into()),
        size: rhi::Extent3d::new_2d(1, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: rhi::TextureDimension::D2,
        format: rhi::TextureFormat::Rgba8Unorm,
        usage: rhi::TextureUsages::TEXTURE_BINDING | rhi::TextureUsages::COPY_DST,
    });
    let atlas = Arc::new(CoveredAlphaAtlas {
        pages: device.create_buffer(&BufferDescriptor::new(
            16,
            BufferUsages::STORAGE | BufferUsages::COPY_DST,
        )),
        config: device.create_buffer(&BufferDescriptor::new(
            32,
            BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        )),
        texture,
        view: device.create_texture_view(
            texture,
            &rhi::TextureViewDescriptor {
                dimension: rhi::TextureViewDimension::D2Array,
                ..Default::default()
            },
        ),
        sampler: device.create_sampler(&rhi::SamplerDescriptor::default()),
        device: device.clone(),
    });
    gpu.queue.write_buffer(
        atlas.config,
        0,
        bytemuck::cast_slice(&[1u32, 1, 1, 1, 1, 1, 0, 0]),
    );
    let lease = MaterialVtLeaseSnapshot::for_test(
        atlas.clone(),
        device,
        atlas.pages,
        atlas.config,
        atlas.view,
        atlas.sampler,
        1,
        7,
    );
    gpu.input.vt = Some(NativeGiMaterialEvaluatorVtInput::from_lease(&lease));
    gpu.input.config.vt_generation_low = 7;
    gpu.input.config.vt_page_table_word_count = 4;
    drop(lease);

    let scene = covered_scene(&[(1.0, Boundary::Hole), (2.0, Boundary::Opaque)], false);
    let mut rays = covered_rays(131);
    for ray in &mut rays {
        ray.differentials = Some(
            PathRayDifferential::from_unit_ray(
                ray.origin,
                ray.direction,
                [[0.0; 3]; 2],
                [[0.0; 3]; 2],
            )
            .unwrap(),
        );
    }
    let unknown = rays
        .iter()
        .map(|ray| TraceRay {
            differentials: None,
            ..*ray
        })
        .collect::<Vec<_>>();
    let mut front = prism_render_material::fallback_material_record(
        prism_render_architecture::abi::GenerationalHandle::new(0, 7),
        u64::from(COVERED_REVISION),
    );
    front.closure_mask = 1 << prism_render_material::ClosureKind::Emission as u32;
    front.surface = prism_render_material::GpuSurfaceParameters::default();
    front.surface.geometry_opacity = 1.0;
    front.surface.base_color[3] = 1.0;
    front.surface.alpha_cutoff = 0.5;
    let parameter_words = front.packed_parameters().pack();
    gpu.queue.write_buffer(
        gpu.input.material_parameters.id,
        0,
        bytemuck::cast_slice(&parameter_words),
    );

    // Test both page-table VT and source-backed portable-atlas addressing.
    // The wrapper selects the shipping non-bindless specialization on either
    // kind of adapter; the hardware device and queue remain real throughout.
    for row in [
        prism_render_material::GpuMaterialTexture::with_virtual_texture(0, 1, 0, 0, 100, 1, 1, 1),
        prism_render_material::GpuMaterialTexture::with_portable_atlas(0, 1, 0, 0, 1, 1, 1),
    ] {
        front.textures = vec![row];
        let mut header = front.header(0, 0, COVERED_EPOCH);
        header.execution_plan_index = 0;
        header.execution_program_index = 0;
        header.execution_package_index = 0;
        header.execution_permutation_low = 0;
        header.execution_permutation_high = 0;
        header.render_class = 2; // Masked, with geometry opacity exactly one.
        gpu.queue.write_buffer(
            gpu.input.material_headers.id,
            0,
            bytemuck::bytes_of(&header),
        );
        gpu.queue.write_buffer(
            gpu.input.material_texture_rows.id,
            0,
            bytemuck::bytes_of(&row),
        );
        gpu.queue
            .write_buffer(atlas.pages, 0, bytemuck::cast_slice(&[100u32, 0, 0, 0]));
        atlas.upload_alpha(&gpu.queue, 0);
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 1, 1);
        // Only the uploaded alpha changes: the same front material, geometry,
        // texture row and output allocation must now select the front plane.
        atlas.upload_alpha(&gpu.queue, 255);
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 0, 1);
        atlas.upload_alpha(&gpu.queue, 0);
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 1, 1);
        assert_alpha_boundary(&gpu.trace(&scene, &unknown), &scene, &unknown, 0, 2);
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 1, 1);

        // An unpublished texture generation cannot turn alpha=0 into a hole.
        let mut unpublished = row;
        unpublished.generation = 0;
        gpu.queue.write_buffer(
            gpu.input.material_texture_rows.id,
            0,
            bytemuck::bytes_of(&unpublished),
        );
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 0, 2);
        gpu.queue.write_buffer(
            gpu.input.material_texture_rows.id,
            0,
            bytemuck::bytes_of(&row),
        );
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 1, 1);
        // A valid-looking row from a different publication cannot borrow this
        // page/slot's zero alpha. VT has a different texture ID; the portable
        // atlas row references a physical slot outside this one-tile atlas.
        let mut stale_row = row;
        if row.virtual_texture_id == 100 {
            stale_row.virtual_texture_id = 101;
        } else {
            stale_row.index = 1;
        }
        gpu.queue.write_buffer(
            gpu.input.material_texture_rows.id,
            0,
            bytemuck::bytes_of(&stale_row),
        );
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 0, 2);
        gpu.queue.write_buffer(
            gpu.input.material_texture_rows.id,
            0,
            bytemuck::bytes_of(&row),
        );
        assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 1, 1);
        if row.virtual_texture_id == 100 {
            // A stale table for another texture is structurally well formed
            // but cannot prove this texture's requested page is resident.
            gpu.queue
                .write_buffer(atlas.pages, 0, bytemuck::cast_slice(&[99u32, 0, 0, 0]));
            assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 0, 2);
            gpu.queue
                .write_buffer(atlas.pages, 0, bytemuck::cast_slice(&[100u32, 0, 0, 0]));
            assert_alpha_boundary(&gpu.trace(&scene, &rays), &scene, &rays, 1, 1);
        }
        assert!(
            Arc::strong_count(&atlas) > 1,
            "input lease survives completed readbacks"
        );
    }
    let retired = Arc::downgrade(&atlas);
    drop(atlas);
    assert!(
        retired.upgrade().is_some(),
        "fixture retains the leased atlas"
    );
    drop(gpu);
    assert!(
        retired.upgrade().is_none(),
        "fixture releases all atlas allocations"
    );
}

fn assert_alpha_boundary(
    words: &[u32],
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    plane: usize,
    state: u32,
) {
    assert_eq!(words.len(), rays.len() * HIT_WORDS);
    let primitive = COVERED_PRIMITIVE_BASE + plane as u32;
    let triangle = scene
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .position(|record| record[9] == primitive)
        .unwrap();
    let identity = scene.hit_attributes.as_ref().unwrap()[triangle];
    for (index, (hit, ray)) in words.chunks_exact(HIT_WORDS).zip(rays).enumerate() {
        assert_eq!(hit[0], state, "ray {index}: alpha boundary state");
        assert_eq!(
            hit[1], primitive,
            "ray {index}: never leak through an invalid front"
        );
        assert_eq!(hit[2], (plane as f32 + 1.0).to_bits());
        assert_eq!(hit[5], triangle as u32);
        assert_eq!(
            &hit[6..13],
            &[
                17,
                primitive,
                identity.material_index,
                identity.material_generation,
                COVERED_REVISION,
                COVERED_EPOCH as u32,
                0,
            ]
        );
        assert_eq!(
            &hit[13..18],
            &[
                identity.execution_plan_index,
                identity.execution_program_index,
                identity.execution_package_index,
                identity.execution_permutation_low,
                identity.execution_permutation_high,
            ]
        );
        let uv = [plane as f32 * 0.125 + 0.25 + ray.origin[0] * 0.5, 0.5];
        for channel in 0..2 {
            assert!(
                (f32::from_bits(hit[18 + channel]) - uv[channel]).abs() <= 2e-6,
                "ray {index}: alpha boundary UV channel {channel}"
            );
        }
        assert!(
            hit[36..41].iter().all(|word| f32::from_bits(*word) == 0.0),
            "point Jacobian and area"
        );
        assert_eq!(
            hit[41],
            u32::from(ray.differentials.is_some()),
            "explicit footprint validity"
        );
        if ray.differentials.is_none() {
            assert_eq!(&hit[36..44], &[0; 8], "canonical unknown footprint");
        }
        assert_eq!(&hit[42..44], &[0; 2]);
    }
}

impl Drop for CoveredGpuFixture {
    fn drop(&mut self) {
        // Every dispatch has completed a blocking readback before destruction.
        drop(self.trace.take());
        for buffer in self.buffers.drain(..) {
            self.device.destroy_buffer(buffer);
        }
    }
}

fn assert_covered_boundary(
    words: &[u32],
    scene: &PackedTraceScene,
    rays: &[TraceRay],
    plane: usize,
    distance: f32,
    state: u32,
) {
    let primitive = COVERED_PRIMITIVE_BASE + plane as u32;
    let triangle = scene
        .triangles
        .chunks_exact(TRIANGLE_WORDS)
        .position(|record| record[9] == primitive)
        .unwrap();
    assert_eq!(words.len(), rays.len() * 44);
    for (index, (hit, ray)) in words.chunks_exact(44).zip(rays).enumerate() {
        assert_eq!(hit[0], state, "ray {index}: boundary state");
        assert_eq!(hit[1], primitive, "ray {index}: covered primitive");
        assert_eq!(
            hit[5], triangle as u32,
            "ray {index}: original packed triangle index"
        );
        assert_eq!(
            hit[2],
            distance.to_bits(),
            "ray {index}: exact intersection distance"
        );
        let uv = [(plane % 7) as f32 * 0.125 + 0.25 + ray.origin[0] * 0.5, 0.5];
        for channel in 0..2 {
            assert!(
                (f32::from_bits(hit[18 + channel]) - uv[channel]).abs() <= 2e-6,
                "ray {index}: boundary UV channel {channel}"
            );
        }
        assert_eq!(hit[6], 17);
        assert_eq!(hit[7], primitive);
        let identity = scene.hit_attributes.as_ref().unwrap()[triangle];
        assert_eq!(hit[8], identity.material_index);
        assert_eq!(hit[9], identity.material_generation);
        assert_eq!(hit[10], COVERED_REVISION);
        assert_eq!(&hit[11..13], &[COVERED_EPOCH as u32, 0]);
        for (offset, expected) in [
            identity.execution_plan_index,
            identity.execution_program_index,
            identity.execution_package_index,
            identity.execution_permutation_low,
            identity.execution_permutation_high,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(
                hit[13 + offset],
                expected,
                "ray {index}: execution word {offset}"
            );
        }
        assert_eq!(
            &hit[36..44],
            &[0; 8],
            "untextured ray footprint remains explicitly unknown"
        );
    }
}

#[test]
fn hardware_covered_trace_preserves_coplanar_one_ulp_and_invalid_blockers() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let next = f32::from_bits(1.0f32.to_bits() + 1);
    let cases = [
        (
            vec![(1.0, Boundary::Hole), (1.0, Boundary::Opaque)],
            1,
            1.0,
            1,
        ),
        (
            vec![(1.0, Boundary::Opaque), (1.0, Boundary::Hole)],
            0,
            1.0,
            1,
        ),
        (
            vec![
                (1.0, Boundary::Hole),
                (1.0, Boundary::Dissolved),
                (1.0, Boundary::Hole),
                (1.0, Boundary::Hole),
                (1.0, Boundary::Opaque),
            ],
            4,
            1.0,
            1,
        ),
        (
            vec![(1.0, Boundary::Hole), (next, Boundary::Opaque)],
            1,
            next,
            1,
        ),
        (
            vec![(1.0, Boundary::Invalid), (1.0, Boundary::Opaque)],
            0,
            1.0,
            2,
        ),
        (
            vec![(1.0, Boundary::Opaque), (1.0, Boundary::Invalid)],
            1,
            1.0,
            2,
        ),
        (
            vec![
                (0.5, Boundary::Hole),
                (1.0, Boundary::Invalid),
                (2.0, Boundary::Opaque),
            ],
            1,
            1.0,
            2,
        ),
        // The far invalid is visited first in this single leaf. It must not
        // terminate traversal before the strictly nearer opaque is examined.
        (
            vec![
                (3.0, Boundary::Invalid),
                (1.0, Boundary::Opaque),
                (0.5, Boundary::Hole),
            ],
            1,
            1.0,
            1,
        ),
        (
            vec![(1.0, Boundary::Dissolved), (2.0, Boundary::Opaque)],
            1,
            2.0,
            1,
        ),
        (
            vec![(1.0, Boundary::Fractional), (2.0, Boundary::Opaque)],
            0,
            1.0,
            1,
        ),
    ];
    // Keep publications alive across runs; recycled CPU addresses cannot stand
    // in for an immutable scene identity in this visibility acceptance test.
    let scenes = cases
        .iter()
        .map(|(planes, ..)| covered_scene(planes, false))
        .collect::<Vec<_>>();
    let rays = covered_rays(131);
    for ((_, plane, distance, state), scene) in cases.iter().zip(&scenes) {
        let words = gpu.trace(scene, &rays);
        assert_covered_boundary(&words, scene, &rays, *plane, *distance, *state);
    }
    // Both ends of the original interval are closed. Origin stepping or an
    // exclusive lower bound would lose the coplanar accepted boundary.
    let mut closed = covered_rays(1);
    closed[0].t_min = 1.0;
    closed[0].t_max = 1.0;
    let words = gpu.trace(&scenes[0], &closed);
    assert_covered_boundary(&words, &scenes[0], &closed, 1, 1.0, 1);
}

#[test]
fn hardware_covered_trace_crosses_130_holes_and_clears_all_hole_misses_across_workgroups() {
    let Some(mut gpu) = CoveredGpuFixture::new(true) else {
        return;
    };
    let mut planes = (0..130)
        .map(|index| (1.0 + index as f32, Boundary::Hole))
        .collect::<Vec<_>>();
    planes.push((131.0, Boundary::Opaque));
    let covered = covered_scene(&planes, true);
    let all_holes = covered_scene(
        &planes
            .iter()
            .map(|&(t, _)| (t, Boundary::Hole))
            .collect::<Vec<_>>(),
        true,
    );
    let rays = covered_rays(131);
    assert!(rays.len() > 2 * WORKGROUP_SIZE as usize);
    let geometric = trace_reference(&covered, &rays).unwrap();
    assert!(geometric
        .iter()
        .all(|hit| hit.hit && hit.primitive == COVERED_PRIMITIVE_BASE));
    let words = gpu.trace(&covered, &rays);
    assert_covered_boundary(&words, &covered, &rays, 130, 131.0, 1);
    let words = gpu.trace(&all_holes, &rays);
    for (index, hit) in words.chunks_exact(44).enumerate() {
        assert_eq!(
            hit[0], 0,
            "ray {index}: 131 proven holes must become a miss"
        );
        assert_eq!(hit[1], u32::MAX);
        assert_eq!(hit[5], u32::MAX);
        assert!(
            hit[18..].iter().all(|word| *word == 0),
            "ray {index}: miss cannot retain covered UV/geometry"
        );
    }
    // Reusing the same publication after an all-hole dispatch must recover
    // the true far boundary, including the third workgroup's final ray.
    let words = gpu.trace(&covered, &rays);
    assert_covered_boundary(&words, &covered, &rays, 130, 131.0, 1);
}

#[test]
fn hardware_covered_trace_evaluator_candidate_chain_selects_back_material_and_clears_reuse() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let mut planes = (0..130)
        .map(|index| (1.0 + index as f32, Boundary::Hole))
        .collect::<Vec<_>>();
    planes.push((131.0, Boundary::Opaque));
    let covered = covered_scene(&planes, true);
    let all_holes = covered_scene(
        &planes
            .iter()
            .map(|&(t, _)| (t, Boundary::Hole))
            .collect::<Vec<_>>(),
        true,
    );
    let mut stale_planes = planes.clone();
    stale_planes[65].1 = Boundary::Invalid;
    let stale = covered_scene(&stale_planes, true);
    let mut rays = covered_rays(131);
    for (index, ray) in rays.iter_mut().enumerate() {
        ray.direction_pdf = 0.25;
        ray.selection_u01 = (index as f32 + 0.5) / 132.0;
    }
    assert!(rays.len() > 2 * WORKGROUP_SIZE as usize);

    // Change only this test's behind material. Its Unlit CPU oracle is base
    // color plus emission color times luminance, independent of incident light.
    let slot = Boundary::Opaque.slot();
    let mut behind = prism_render_material::fallback_material_record(
        prism_render_architecture::abi::GenerationalHandle::new(slot, 7 + slot),
        u64::from(COVERED_REVISION),
    );
    behind.closure_mask = 1 << prism_render_material::ClosureKind::Emission as u32;
    behind.surface.base_color = [0.125, 0.25, 0.5, 1.0];
    behind.surface.emission_color = [0.5, 0.25, 0.125, 1.0];
    behind.surface.emission_luminance = 8.0;
    let expected_rgb: [f32; 3] = core::array::from_fn(|axis| {
        behind.surface.base_color[axis]
            + behind.surface.emission_color[axis] * behind.surface.emission_luminance
    });
    let packed = behind.packed_parameters().pack();
    assert_eq!(
        gpu.input.config.parameter_word_count as usize,
        packed.len() * 5
    );
    gpu.queue.write_buffer(
        gpu.input.material_parameters.id,
        u64::from(slot) * packed.len() as u64 * 4,
        bytemuck::cast_slice(&packed),
    );

    let albedo = [0.8f32, 0.5, 0.25];
    let mut surface_words = Vec::<u32>::with_capacity(rays.len() * 20);
    for (index, ray) in rays.iter().enumerate() {
        for lane in [
            [ray.origin[0], ray.origin[1], ray.origin[2], 0.0],
            [0.0, 0.0, -1.0, 0.0],
            [albedo[0], albedo[1], albedo[2], 1.0],
            [0.0; 4],
        ] {
            surface_words.extend(lane.map(f32::to_bits));
        }
        surface_words.extend_from_slice(&[index as u32, 1, 0, 0]);
    }
    let mut allocate = |size, usage| {
        let id = gpu
            .device
            .create_buffer(&BufferDescriptor::new(size, usage));
        gpu.buffers.push(id);
        id
    };
    let hit_bytes = (rays.len() * HIT_WORDS * 4) as u64;
    let hits = allocate(hit_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let surface_bytes = (surface_words.len() * 4) as u64;
    let surfaces = allocate(
        surface_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    );
    let params = allocate(32, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let candidate_bytes = (rays.len() * core::mem::size_of::<LightingGiCandidateInput>()) as u64;
    let candidates = allocate(
        candidate_bytes,
        BufferUsages::STORAGE | BufferUsages::COPY_SRC,
    );
    let radiance = allocate(16, BufferUsages::STORAGE | BufferUsages::COPY_DST);
    gpu.queue
        .write_buffer(surfaces, 0, bytemuck::cast_slice(&surface_words));
    gpu.queue.write_buffer(
        params,
        0,
        bytemuck::cast_slice(&[
            rays.len() as u32,
            0,
            0,
            1,
            0,
            0,
            0,
            (covered.triangles.len() / TRIANGLE_WORDS) as u32,
        ]),
    );
    // This deliberately different trace-only radiance must never reach a
    // candidate: only the material evaluator's output is authoritative.
    gpu.queue.write_buffer(
        radiance,
        0,
        bytemuck::cast_slice(&[99.0f32, 88.0, 77.0, 1.0]),
    );
    let target = LightingGiCandidateTarget {
        candidates,
        candidates_size_bytes: candidate_bytes,
        surface_count: rays.len() as u32,
        rays_per_surface: 1,
        surfaces,
        surfaces_size_bytes: surface_bytes,
        params,
        params_size_bytes: 32,
        radiance,
        radiance_size_bytes: 16,
    };
    let expected_target = (albedo[0] * expected_rgb[0] * 0.2126
        + albedo[1] * expected_rgb[1] * 0.7152
        + albedo[2] * expected_rgb[2] * 0.0722)
        / core::f32::consts::PI;
    let mut evaluation_id = None;
    // Every miss/invalid run follows a populated run, using identical output
    // allocations. The final covered run also proves recovery after invalid.
    for (scene, state) in [
        (&covered, 1),
        (&all_holes, 0),
        (&covered, 1),
        (&stale, 2),
        (&covered, 1),
    ] {
        let recorder = gpu
            .trace
            .as_mut()
            .unwrap()
            .prepare_graph_with_material_evaluator(
                &gpu.queue,
                &BorrowedPackedTraceScene::from(scene),
                &rays,
                hits,
                hit_bytes,
                Some(target),
                Some(gpu.input.clone()),
                None,
            )
            .expect("covered trace/evaluator/candidate chain must be admitted");
        assert!(recorder.covered_dispatch.is_some());
        assert_eq!(recorder.workgroups, 3);
        assert_eq!(recorder.evaluator_workgroups, 3);
        assert_eq!(recorder.candidate_workgroups, 3);
        assert_eq!(recorder.hits.id, hits);
        assert_eq!(recorder.candidates.unwrap().id, candidates);
        let evaluations = recorder
            .material_evaluations
            .expect("real evaluator output");
        if let Some(previous) = evaluation_id.replace(evaluations.id) {
            assert_eq!(
                evaluations.id, previous,
                "reuse the populated evaluation allocation"
            );
        }
        let mut encoder = rhi::CommandEncoder::new();
        // All three passes consume this one production recorder. No hits,
        // evaluations or candidates are seeded or uploaded by this fixture.
        recorder.record(&mut encoder);
        let mut evaluation_commands = vec![rhi::ComputeCommand::SetPipeline(
            recorder
                .evaluator_pipeline
                .expect("production evaluator pipeline"),
        )];
        for (index, bind_group) in recorder
            .evaluator_bind_groups
            .expect("production evaluator bindings")
            .into_iter()
            .enumerate()
        {
            evaluation_commands.push(rhi::ComputeCommand::SetBindGroup {
                index: index as u32,
                bind_group,
                dynamic_offsets: vec![],
            });
        }
        evaluation_commands.push(rhi::ComputeCommand::Dispatch {
            x: recorder.evaluator_workgroups,
            y: 1,
            z: 1,
        });
        encoder.push_compute_pass(
            Some("covered-chain-material-evaluator".into()),
            evaluation_commands,
        );
        encoder.push_compute_pass(
            Some("covered-chain-material-candidates".into()),
            vec![
                rhi::ComputeCommand::SetPipeline(
                    recorder
                        .material_candidate_pipeline
                        .expect("evaluator-aware candidate pipeline"),
                ),
                rhi::ComputeCommand::SetBindGroup {
                    index: 0,
                    bind_group: recorder
                        .material_candidate_bind_group
                        .expect("evaluator-aware candidate bindings"),
                    dynamic_offsets: vec![],
                },
                rhi::ComputeCommand::Dispatch {
                    x: recorder.candidate_workgroups,
                    y: 1,
                    z: 1,
                },
            ],
        );
        gpu.queue.submit(&[encoder.finish()]);
        let hit_readback = gpu
            .queue
            .read_buffer(hits, hit_bytes)
            .expect("real trace readback");
        let evaluation_readback = gpu
            .queue
            .read_buffer(
                evaluations.id,
                (rays.len() * core::mem::size_of::<NativeGiMaterialEvaluationRecord>()) as u64,
            )
            .expect("real evaluator readback");
        let candidate_readback = gpu
            .queue
            .read_buffer(candidates, candidate_bytes)
            .expect("real candidate readback");
        let hit_words: &[u32] = bytemuck::cast_slice(&hit_readback);
        let results: &[NativeGiMaterialEvaluationRecord] =
            bytemuck::cast_slice(&evaluation_readback);
        let proposals: &[LightingGiCandidateInput] = bytemuck::cast_slice(&candidate_readback);
        assert_eq!(hit_words.len(), rays.len() * HIT_WORDS);
        assert_eq!(results.len(), rays.len());
        assert_eq!(proposals.len(), rays.len());
        if state != 0 {
            let (plane, distance) = if state == 1 { (130, 131.0) } else { (65, 66.0) };
            assert_covered_boundary(hit_words, scene, &rays, plane, distance, state);
        }
        for (index, ((hit, result), candidate)) in hit_words
            .chunks_exact(HIT_WORDS)
            .zip(results)
            .zip(proposals)
            .enumerate()
        {
            assert_eq!(hit[0], state, "ray {index}: traced boundary state");
            assert_eq!(candidate.source_pdf, rays[index].direction_pdf);
            assert_eq!(candidate.selection_u01, rays[index].selection_u01);
            assert_eq!(candidate._padding, [0.0; 3]);
            let evaluation_words: &[u32] = bytemuck::cast_slice(bytemuck::bytes_of(result));
            if state == 1 {
                result
                    .validate()
                    .expect("selected behind material must evaluate");
                assert_eq!(
                    &evaluation_words[4..16],
                    &hit[6..18],
                    "ray {index}: full identity proof"
                );
                assert_eq!(result.material_index, slot);
                assert_eq!(result.response_kind, 2);
                assert_eq!(result.execution_family, 1);
                assert_eq!(result.blended_channels, 0);
                assert_eq!(result.response_program_id, 2);
                assert_eq!(candidate.visibility, 1.0);
                assert_eq!(candidate.normal, [0.0, 0.0, 1.0]);
                for axis in 0..3 {
                    let position = rays[index].origin[axis] + rays[index].direction[axis] * 131.0;
                    assert!(
                        (candidate.position[axis] - position).abs() <= 1e-5,
                        "ray {index}: selected position axis {axis}"
                    );
                    assert!(
                        (result.response_rgb[axis] - expected_rgb[axis]).abs() <= 2e-5,
                        "ray {index}: behind material color axis {axis}"
                    );
                    assert!(
                        (candidate.radiance[axis] - expected_rgb[axis]).abs() <= 2e-5,
                        "ray {index}: evaluated candidate radiance axis {axis}"
                    );
                }
                assert!(
                    (candidate.target_pdf - expected_target).abs() <= 2e-6,
                    "ray {index}: CPU Lambert target density"
                );
            } else {
                assert_eq!(
                    &evaluation_words[..4],
                    &[0; 4],
                    "ray {index}: clear prior response"
                );
                assert!(
                    evaluation_words[4..].iter().all(|word| *word == u32::MAX),
                    "ray {index}: invalidate every prior evaluator identity field"
                );
                assert_eq!(
                    candidate.visibility,
                    if state == 0 { 0.0 } else { -1.0 },
                    "ray {index}: stale header blocks rather than exposing the behind object"
                );
                assert_eq!(candidate.position, [0.0; 3]);
                assert_eq!(candidate.normal, [0.0, 1.0, 0.0]);
                assert_eq!(candidate.target_pdf, 0.0);
                assert_eq!(candidate.radiance, [0.0; 3]);
                if state == 0 {
                    assert_eq!(hit[1], u32::MAX);
                    assert_eq!(hit[5], u32::MAX);
                    assert_eq!(&hit[2..5], &[0; 3]);
                    assert!(
                        hit[18..].iter().all(|word| *word == 0),
                        "ray {index}: clear prior hit geometry and footprint"
                    );
                }
            }
        }
    }
}

#[test]
fn hardware_covered_trace_reuses_arc_owner_and_reuploads_in_place_borrowed_edits() {
    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    let scene = covered_scene(&[(1.0, Boundary::Hole), (2.0, Boundary::Opaque)], false);
    let rays = covered_rays(131);
    let mut owner = Arc::new(GpuBvhBuffers {
        nodes: scene.nodes.clone(),
        triangles: scene.triangles.clone(),
        hit_attributes: scene.hit_attributes.clone(),
    });
    let words = gpu.trace_borrowed(&BorrowedPackedTraceScene::from(&owner), &rays);
    assert_covered_boundary(&words, &scene, &rays, 1, 2.0, 1);
    let first = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(first.covered_scene_uploads, 1);
    assert!(first.covered_texture_bytes > 0);
    assert!(
        Arc::get_mut(&mut owner).is_none(),
        "the GPU publication must retain the scene Arc"
    );
    let same_owner = Arc::clone(&owner);
    let repeated = gpu.trace_borrowed(&BorrowedPackedTraceScene::from(&same_owner), &rays);
    assert_eq!(repeated, words);
    let reused = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(reused.covered_scene_uploads, first.covered_scene_uploads);
    assert_eq!(reused.scene_uploads, first.scene_uploads);
    assert_eq!(reused.scene_validations, first.scene_validations);
    assert_eq!(reused.allocations, first.allocations);
    assert_eq!(reused.covered_texture_bytes, first.covered_texture_bytes);
    eprintln!("covered stable scene: first={first:?}; reused={reused:?}");
    assert_eq!(
        reused.retired_covered_texture_bytes,
        first.retired_covered_texture_bytes
    );

    // The low-level path deliberately has no Arc publication. Lengths and
    // addresses stay identical while the front boundary changes material.
    let mut borrowed = scene.clone();
    let addresses = |scene: &PackedTraceScene| {
        let attributes = scene.hit_attributes.as_ref().unwrap();
        [
            (scene.nodes.as_ptr() as usize, scene.nodes.len()),
            (scene.triangles.as_ptr() as usize, scene.triangles.len()),
            (attributes.as_ptr() as usize, attributes.len()),
        ]
    };
    let original_addresses = addresses(&borrowed);
    let before = gpu.trace(&borrowed, &rays);
    assert_covered_boundary(&before, &borrowed, &rays, 1, 2.0, 1);
    let before_edit = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(
        before_edit.covered_scene_uploads,
        reused.covered_scene_uploads + 1
    );
    let front = &mut borrowed.hit_attributes.as_mut().unwrap()[0];
    front.material_index = Boundary::Opaque.slot();
    front.material_generation = 7 + Boundary::Opaque.slot();
    assert_eq!(addresses(&borrowed), original_addresses);
    let after = gpu.trace(&borrowed, &rays);
    assert_covered_boundary(&after, &borrowed, &rays, 0, 1.0, 1);
    assert_ne!(
        after, before,
        "same-address edits must change the actual traversed boundary"
    );
    let updated = gpu.trace.as_ref().unwrap().buffer_capacity_stats();
    assert_eq!(
        updated.covered_scene_uploads,
        before_edit.covered_scene_uploads + 1
    );
    assert_eq!(
        updated.covered_texture_bytes,
        before_edit.covered_texture_bytes
    );
    assert_eq!(
        updated.retired_covered_texture_bytes, before_edit.retired_covered_texture_bytes,
        "completed recorders release their snapshot so the same allocation can be updated"
    );
    assert_eq!(updated.allocations, before_edit.allocations);
    assert_eq!(updated.upload_snapshots, 1);
    let repeated = gpu.trace(&borrowed, &rays);
    assert_eq!(repeated, after);
    assert_eq!(
        gpu.trace
            .as_ref()
            .unwrap()
            .buffer_capacity_stats()
            .covered_scene_uploads,
        updated.covered_scene_uploads,
        "unchanged borrowed words must also reuse their texture generation"
    );
}

#[test]
fn hardware_covered_trace_consumes_compiled_optical_holes_without_evaluating_response() {
    use prism_render_material::directional_codegen::{
        compile_directional_optical_coverage_body, DirectionalOpticalTerminal,
    };
    use prism_render_material::response_source::{
        linked_registered_response_wgsl_with_optical, OpticalResponseSource,
    };
    use prism_render_material::{ClosureSchemaId, GpuSurfaceParameters, OpticalGraphBuilder};

    let Some(mut gpu) = CoveredGpuFixture::new(false) else {
        return;
    };
    // The front's ordinary geometry is fully opaque. Only its independently
    // compiled optical coverage may expose the fractional boundary behind it.
    let mut scene = covered_scene(
        &[(1.0, Boundary::Opaque), (2.0, Boundary::Fractional)],
        false,
    );
    let front = scene
        .hit_attributes
        .as_mut()
        .unwrap()
        .iter_mut()
        .find(|attribute| attribute.material_index == Boundary::Opaque.slot())
        .unwrap();
    front.execution_plan_index = 1;
    let mut record = prism_render_material::fallback_material_record(
        prism_render_architecture::abi::GenerationalHandle::new(1, 8),
        u64::from(COVERED_REVISION),
    );
    record.closure_mask = 1 << prism_render_material::ClosureKind::Emission as u32;
    record.surface = GpuSurfaceParameters::default();
    record.surface.alpha_cutoff = 0.5;
    let parameter_words = record.packed_parameters().pack().len() as u32;
    let mut header = record.header(parameter_words, 0, COVERED_EPOCH);
    header.execution_plan_index = 1;
    header.execution_program_index = 0;
    header.execution_package_index = 0;
    header.execution_permutation_low = 0;
    header.execution_permutation_high = 0;
    header.render_class = 0;
    gpu.queue.write_buffer(
        gpu.input.material_headers.id,
        core::mem::size_of_val(&header) as u64,
        bytemuck::bytes_of(&header),
    );
    let plans = vec![
        [0, u32::MAX, 1, 0, 0, 0, 0, u32::MAX],
        [0, u32::MAX, 1, 0, 0, 0, 0, 0],
    ];
    let plan_buffer = gpu.device.create_buffer(&BufferDescriptor::new(
        64,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    gpu.queue
        .write_buffer(plan_buffer, 0, bytemuck::cast_slice(&plans));
    gpu.buffers.push(plan_buffer);
    gpu.input.execution_plans = TraceGraphBuffer {
        id: plan_buffer,
        size_bytes: 64,
    };
    gpu.input.execution_plan_rows = Arc::new(plans);
    gpu.input.config.execution_plan_count = 2;
    let rays = covered_rays(131);
    for mask in [0.0, 1.0] {
        let mut builder = OpticalGraphBuilder::new();
        let leaf = builder
            .surface_with_content_hash(ClosureSchemaId::new(7), 1)
            .unwrap();
        let coverage_mask = builder.coverage_mask(mask).unwrap();
        let root = builder.coverage(leaf, coverage_mask).unwrap();
        let program = builder.finish(root, Default::default()).unwrap();
        let terminal = DirectionalOpticalTerminal::new(record.surface, [0.0; 3]).unwrap();
        let coverage =
            compile_directional_optical_coverage_body(&program, &|_, _| Some(terminal)).unwrap();
        gpu.input.registered_response_wgsl =
            Arc::from(linked_registered_response_wgsl_with_optical(
                &[],
                &[OpticalResponseSource::new(
                    0,
                    // Full response is deliberately invalid: visibility must not
                    // use it to decide whether the geometric boundary exists.
                    "return RegisteredOpticalResponse();".into(),
                    Some(coverage),
                )],
            ));
        let hits = gpu.trace(&scene, &rays);
        if mask == 0.0 {
            assert_covered_boundary(&hits, &scene, &rays, 1, 2.0, 1);
        } else {
            assert_covered_boundary(&hits, &scene, &rays, 0, 1.0, 1);
        }
    }
    // A response-only program cannot masquerade as a known hole.
    gpu.input.registered_response_wgsl = Arc::from(linked_registered_response_wgsl_with_optical(
        &[],
        &[OpticalResponseSource::new(
            0,
            "return RegisteredOpticalResponse();".into(),
            None,
        )],
    ));
    let invalid = gpu.trace(&scene, &rays);
    assert_covered_boundary(&invalid, &scene, &rays, 0, 1.0, 2);
}

#[test]
fn covered_word_texture_extent_pages_without_overflow_or_extra_storage_bindings() {
    use super::super::covered_gpu::word_texture_extent;
    for words in [0, 1, 3, 4, 5, 255, 256, 257, 767, 768] {
        let (width, height, depth) = word_texture_extent(words, 8, 3).unwrap();
        assert!((1..=8).contains(&width));
        assert!((1..=8).contains(&height));
        assert!((1..=3).contains(&depth));
        let texels = words.div_ceil(4).max(1) as u64;
        let capacity = u64::from(width) * u64::from(height) * u64::from(depth);
        assert!(capacity >= texels);
        if words > 256 {
            assert!(depth > 1, "2D overflow must use array layers");
        }
    }
    assert_eq!(word_texture_extent(768, 8, 3).unwrap(), (8, 8, 3));
    for (words, limit, layers) in [(769, 8, 3), (1, 0, 3), (1, 8, 0), (13, 1, 3)] {
        assert!(
            word_texture_extent(words, limit, layers).is_err(),
            "invalid word texture shape: {words}/{limit}/{layers}"
        );
    }
    assert_eq!(word_texture_extent(12, 1, 3).unwrap(), (1, 1, 3));
    assert!(
        word_texture_extent(4, u32::MAX, u32::MAX).is_err(),
        "advertised row pitch cannot overflow its u32 byte representation"
    );
    // These are layout calculations only; no giant CPU/GPU allocation occurs.
    for words in [
        1_000_000usize * NODE_WORDS,
        2_000_000 * TRIANGLE_WORDS,
        2_000_000 * RayHitAttributeRecord::WORDS,
    ] {
        let (w, h, d) = word_texture_extent(words, 1024, 256).unwrap();
        assert!(u64::from(w) * u64::from(h) * u64::from(d) * 4 >= words as u64);
    }
    #[cfg(target_pointer_width = "64")]
    {
        assert!(word_texture_extent(usize::MAX, u32::MAX, u32::MAX).is_err());
        assert!(word_texture_extent(u32::MAX as usize + 1, 16384, 256).is_err());
        let (w, h, d) = word_texture_extent(u32::MAX as usize, 16384, 256).unwrap();
        assert!(u64::from(w) * u64::from(h) * u64::from(d) * 4 >= u64::from(u32::MAX));
    }
}

mod gi_feedback_tests {
    use super::*;
    include!("lighting_trace_gi_feedback.rs");
}
