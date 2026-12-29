// Physical-GPU acceptance for the environment reflection lane.
//
// This is a reader of the real composite pipeline, not a shader-string check:
// the fixture below allocates the same group 0 / group 1 / group 2 / group 3
// objects the production pass uses, dispatches the composite compute, and reads
// back both the Rgba16Float target and the 16-word `ResponseOutput` record. The
// four gates are the ones the task board asks for: absent environment, white
// furnace, gi_output=0 lane identity, and roughness monotonicity.
//
// Run with `PRISM_REQUIRE_GPU=1` on a machine with a Metal adapter; without a
// hardware adapter the tests print a SKIP and return, exactly like the sibling
// GBuffer contract tests.

use crate::lighting::{ExtractedLightingInputs, LightingDirectionalInput, LightingSurfaceInput};
use crate::lighting_gpu::{
    LightingCompositeMaterialBuffers, LightingCompositeMaterialResourceIds, LightingGpuPass,
    LightingGpuState, MATERIAL_OPTICAL_NODE_ROW_BYTES, MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
    MATERIAL_PLAN_ROW_BYTES, MATERIAL_PROGRAM_ROW_BYTES, MATERIAL_TEXTURE_ROW_BYTES,
    MATERIAL_VT_CONFIG_BYTES, MATERIAL_VT_PAGE_TABLE_BYTES,
};
use crate::reflection::bake::BakedEnvironment;
use crate::reflection::composite::ReflectionUniforms;
use crate::target::RenderTarget;
use bytemuck::cast_slice;
use prism_render_architecture::lighting::contract::{
    GiCandidateSource, LightingPlan, RecipeId, Tier,
};
use prism_render_architecture::lighting::LightSceneHandle;
use prism_render_architecture::particle::half_float_f16::f32_to_f16_bits;
use prism_render_driver::{
    self as rhi, BufferDescriptor, BufferId, BufferUsages, CommandEncoder, ComputeCommand,
    Extent3d, RenderDevice, RenderQueue, SamplerDescriptor, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDescriptor, TextureViewDimension,
};
use prism_render_driver_wgpu::{require_hardware_gpu, WgpuInstance};
use prism_render_material::{
    GpuMaterialHeader, GpuSurfaceParameters, LobeMask, SurfaceParameterBlock,
};
use prism_render_runtime::RenderRuntime;

/// The fixture's target extent; the composite dispatches one 8x8 workgroup per
/// region and only pixel (0,0) is fully authored.
const WIDTH: u32 = 9;
const HEIGHT: u32 = 7;

/// The camera looks straight down +Y at the authored pixel, so the shader's
/// `frame.view` is exactly the surface normal (`NoV = 1`) instead of the
/// undefined `normalize(vec3(0.0))` a zero camera position would produce.
const CAMERA: [f32; 3] = [0.0, 4.0, 0.0];

fn half_rgba_bytes(values: [f32; 4]) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| f32_to_f16_bits(value).to_le_bytes())
        .collect()
}

/// The canonical composite dispatch: identity pass, then the composite with its
/// four groups. Group 3 is part of the layout, so the shadow fallback group is
/// always bound, exactly like production.
fn composite_commands(pass: LightingGpuPass) -> Vec<ComputeCommand> {
    let [x, y, z] = [WIDTH.div_ceil(8), HEIGHT.div_ceil(8), 1];
    vec![
        ComputeCommand::SetPipeline(pass.surface_identity_pipeline),
        ComputeCommand::SetBindGroup {
            index: 0,
            bind_group: pass.surface_identity_bind_group.expect("identity group"),
            dynamic_offsets: vec![],
        },
        ComputeCommand::Dispatch { x, y, z },
        ComputeCommand::SetPipeline(pass.composite_pipeline),
        ComputeCommand::SetBindGroup {
            index: 0,
            bind_group: pass.composite_bind_group,
            dynamic_offsets: vec![],
        },
        ComputeCommand::SetBindGroup {
            index: 1,
            bind_group: pass.composite_target_bind_group.expect("target group"),
            dynamic_offsets: vec![],
        },
        ComputeCommand::SetBindGroup {
            index: 2,
            bind_group: pass.composite_material_bind_group.expect("material group"),
            dynamic_offsets: vec![],
        },
        ComputeCommand::SetBindGroup {
            index: LightingGpuPass::composite_shadow_group(),
            bind_group: pass.composite_shadow_bind_group,
            dynamic_offsets: vec![],
        },
        ComputeCommand::Dispatch { x, y, z },
    ]
}

/// The pre-wiring direct-light golden for the fixture's pixel (0,0): a white
/// Lit surface under `[4, 2, 1]` illuminance along +Y, viewed along +Y, at the
/// sampled perceptual roughness the composite reads from `surface_material_b`.
fn direct_oracle_at(roughness: f32) -> [f32; 3] {
    use prism_render_shading::{
        evaluate_principled_direct, surface_sample_from_parameters, DirectLightSample, ShadingFrame,
    };
    let normal = [0.0, 1.0, 0.0];
    let frame = ShadingFrame {
        normal,
        view: normal,
        tangent: [1.0, 0.0, 0.0],
        bitangent: [0.0, 0.0, 1.0],
    };
    // The composite takes `base_color` from the sampled albedo plane, which
    // this fixture writes as `[255, 255, 255, 255]` (linear 1.0). The parameter
    // heap carries the same value so the two folds agree.
    let parameters = GpuSurfaceParameters {
        base_color: [1.0; 4],
        specular_roughness: roughness,
        ..GpuSurfaceParameters::default()
    };
    evaluate_principled_direct(
        surface_sample_from_parameters(&parameters),
        frame,
        DirectLightSample {
            direction: [0.0, 1.0, 0.0],
            illuminance: [4.0, 2.0, 1.0],
            visibility: 1.0,
        },
    )
}

/// One composite frame with the reflection environment under test control.
struct ReflectionFixture {
    runtime: RenderRuntime<WgpuInstance>,
    lighting: LightingGpuState<WgpuInstance>,
    target: RenderTarget,
    pass: LightingGpuPass,
    headers: BufferId,
    parameters: BufferId,
    plan: LightingPlan,
    buffers: LightingCompositeMaterialBuffers,
    sampled_roughness: f32,
}

/// A direction on the cube face lattice; mirrors `reflection::env`'s private
/// mapping so a test environment is defined in the same basis the baker uses.
fn face_direction(face: u32, u: f32, v: f32) -> [f32; 3] {
    match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    }
}

fn normalize(direction: [f32; 3]) -> [f32; 3] {
    let length =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    [
        direction[0] / length,
        direction[1] / length,
        direction[2] / length,
    ]
}

/// Bake a production-geometry environment from a radiance function.
fn bake_environment(radiance: impl Fn([f32; 3]) -> [f32; 3]) -> BakedEnvironment {
    let edge = crate::reflection::REFLECTION_ENV_CUBE_EDGE;
    let texels = (edge * edge) as usize;
    let mut faces: [Vec<[f32; 3]>; 6] = core::array::from_fn(|_| vec![[0.0; 3]; texels]);
    for (face, face_texels) in faces.iter_mut().enumerate() {
        for y in 0..edge {
            for x in 0..edge {
                let u = ((x as f32 + 0.5) / edge as f32) * 2.0 - 1.0;
                let v = ((y as f32 + 0.5) / edge as f32) * 2.0 - 1.0;
                let direction = normalize(face_direction(face as u32, u, v));
                face_texels[(y * edge + x) as usize] = radiance(direction);
            }
        }
    }
    BakedEnvironment::from_radiance_cube(
        edge,
        faces,
        crate::reflection::REFLECTION_ENV_MIP_COUNT,
        crate::reflection::REFLECTION_DFG_SIZE,
    )
    .expect("the test environment is baked at production geometry")
}

/// `authored` feeds the shade-time parameter heap (so metallic/base color/f0
/// come from the same path production uses); `sampled_roughness` feeds the
/// sampled `surface_material_b` texel the composite consumes per pixel.
fn reflection_fixture(
    authored: GpuSurfaceParameters,
    sampled_roughness: f32,
    light_visibility: f32,
) -> Option<ReflectionFixture> {
    let extent = Extent3d::new_2d(WIDTH, HEIGHT);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED reflection GPU acceptance: no adapter");
            return None;
        }
        Err(error) => panic!("reflection GPU device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "reflection acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED reflection GPU acceptance: non-hardware adapter");
        return None;
    }
    eprintln!(
        "reflection acceptance adapter: {:?}",
        runtime.adapter_info()
    );
    let lighting = LightingGpuState::new(&mut runtime).unwrap();
    let plan = LightingPlan {
        tier: Tier::Balanced,
        recipes: vec![RecipeId::SpecializedDeterministic],
        candidate_source: GiCandidateSource::Disabled,
        partition: Default::default(),
        budget: Default::default(),
        rejected: Vec::new(),
    };
    lighting
        .prepare(
            &plan,
            &ExtractedLightingInputs {
                directional_handles: vec![LightSceneHandle::new(0, 1)],
                directionals: vec![LightingDirectionalInput {
                    direction_to_light: [0.0, 1.0, 0.0],
                    visibility: light_visibility,
                    illuminance: [4.0, 2.0, 1.0],
                    _padding: 0.0,
                }],
                surfaces: (0..3)
                    .map(|_| LightingSurfaceInput {
                        position: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        albedo: [0.18, 0.32, 0.72],
                        ambient: [0.0, 0.0, 0.0],
                    })
                    .collect(),
                surface_material_indices: vec![1, 2, 3],
                ..Default::default()
            },
            1,
            &runtime,
        )
        .unwrap();
    let target = RenderTarget::new(runtime.device(), extent);

    let block = SurfaceParameterBlock::from_full(&authored, LobeMask::EMISSION);
    let packed = block.pack();
    let mut heap = vec![0x7fc0_0000_u32; 7];
    let header = GpuMaterialHeader {
        generation: 0x8123_4567,
        revision: 0x9234_5678,
        is_active: 1,
        lobe_mask: block.lobe_mask.bits(),
        parameter_offset: heap.len() as u32,
        parameter_size: (packed.len() * 4) as u32,
        execution_plan_index: 0,
        execution_program_index: 0,
        ..GpuMaterialHeader::default()
    };
    heap.extend(packed);
    let heap_words = heap.len().max(7 + prism_render_material::SURFACE_MAX_WORDS) as u64;
    let headers = runtime.device().create_buffer(&BufferDescriptor::new(
        (4 * core::mem::size_of::<GpuMaterialHeader>()) as u64,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    runtime
        .queue()
        .write_buffer(headers, 0, cast_slice(&[header; 4]));
    let parameters = runtime.device().create_buffer(&BufferDescriptor::new(
        core::mem::size_of::<u32>() as u64 * heap_words,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    runtime
        .queue()
        .write_buffer(parameters, 0, cast_slice(&heap));
    let execution_plans = runtime.device().create_buffer(&BufferDescriptor::new(
        MATERIAL_PLAN_ROW_BYTES * 3,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    runtime.queue().write_buffer(
        execution_plans,
        0,
        cast_slice(&[
            0u32,
            u32::MAX,
            0,
            0,
            0,
            0,
            0,
            u32::MAX,
            1,
            u32::MAX,
            1,
            0,
            0,
            0,
            0,
            u32::MAX,
            2,
            0,
            0,
            1,
            5,
            0,
            1,
            u32::MAX,
        ]),
    );
    let execution_programs = runtime.device().create_buffer(&BufferDescriptor::new(
        MATERIAL_PROGRAM_ROW_BYTES * 3,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    runtime.queue().write_buffer(
        execution_programs,
        0,
        cast_slice(&[0u32, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0]),
    );
    let texture_rows = runtime.device().create_buffer(&BufferDescriptor::new(
        MATERIAL_TEXTURE_ROW_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    let vt_page_table = runtime.device().create_buffer(&BufferDescriptor::new(
        MATERIAL_VT_PAGE_TABLE_BYTES,
        BufferUsages::STORAGE | BufferUsages::COPY_DST,
    ));
    let vt_config = runtime.device().create_buffer(&BufferDescriptor::new(
        MATERIAL_VT_CONFIG_BYTES,
        BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::COPY_DST,
    ));
    let vt_atlas = runtime.device().create_texture(&TextureDescriptor {
        label: Some("reflection-test-vt-atlas".into()),
        size: Extent3d::new_2d(1, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
    });
    let vt_atlas_view = runtime.device().create_texture_view(
        vt_atlas,
        &TextureViewDescriptor {
            dimension: TextureViewDimension::D2Array,
            ..TextureViewDescriptor::default()
        },
    );
    let vt_sampler = runtime
        .device()
        .create_sampler(&SamplerDescriptor::default());
    runtime
        .queue()
        .write_buffer(vt_page_table, 0, cast_slice(&[0u32, 0, 0, 0]));
    runtime
        .queue()
        .write_buffer(vt_config, 0, cast_slice(&[1u32, 1, 1, 1, 1, 1, 0, 0]));
    runtime.queue().write_texture(
        rhi::TextureWrite {
            texture: vt_atlas,
            mip_level: 0,
            origin: [0, 0, 0],
            size: Extent3d::new_2d(1, 1),
        },
        &[128, 128, 128, 255],
        rhi::ImageDataLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
    );
    lighting.set_composite_material_resources(Some(LightingCompositeMaterialResourceIds {
        headers,
        parameters,
        execution_plans,
        execution_programs,
        optical_programs: execution_plans,
        optical_programs_size_bytes: MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
        optical_nodes: execution_programs,
        optical_nodes_size_bytes: MATERIAL_OPTICAL_NODE_ROW_BYTES,
        texture_rows,
        texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES,
        vt_page_table,
        vt_page_table_size_bytes: MATERIAL_VT_PAGE_TABLE_BYTES,
        vt_config,
        vt_config_size_bytes: MATERIAL_VT_CONFIG_BYTES,
        vt_atlas_view,
        vt_sampler,
        device_generation: runtime.device_generation(),
        publication_generation: 1,
        material_version: 1,
        execution_version: 1,
        material_epoch: 1,
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    }));
    let buffers = LightingCompositeMaterialBuffers {
        headers: Some(headers),
        headers_size_bytes: (4 * core::mem::size_of::<GpuMaterialHeader>()) as u64,
        parameters: Some(parameters),
        parameters_size_bytes: core::mem::size_of::<u32>() as u64 * heap_words,
        texture_rows: Some(texture_rows),
        texture_rows_size_bytes: MATERIAL_TEXTURE_ROW_BYTES,
        execution_plans: Some(execution_plans),
        execution_plans_size_bytes: MATERIAL_PLAN_ROW_BYTES * 3,
        execution_programs: Some(execution_programs),
        execution_programs_size_bytes: MATERIAL_PROGRAM_ROW_BYTES * 3,
        optical_programs: Some(execution_plans),
        optical_programs_size_bytes: MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
        optical_nodes: Some(execution_programs),
        optical_nodes_size_bytes: MATERIAL_OPTICAL_NODE_ROW_BYTES,
        material_version: 1,
        execution_version: 1,
        material_epoch: 1,
        vt_publication_generation: 1,
        texture_binding_version: 1,
        texture_image_version: 1,
    };
    let mut pass = lighting
        .target_pass(&plan, &target, &runtime, CAMERA, buffers, None)
        .unwrap();
    pass.run_gi = false;

    // Pixel (0,0) is the only fully authored pixel; the sibling contract tests
    // read the same index for the same reason.
    let queue = runtime.queue();
    let write = |texture, bytes: &[u8]| {
        queue.write_texture(
            rhi::TextureWrite {
                texture,
                mip_level: 0,
                origin: [0, 0, 0],
                size: Extent3d::new_2d(1, 1),
            },
            bytes,
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(bytes.len() as u32),
                rows_per_image: Some(1),
            },
        );
    };
    for texture in [
        target.position_x_texture(),
        target.position_y_texture(),
        target.position_z_texture(),
    ] {
        write(texture, &0.0_f32.to_le_bytes());
    }
    write(
        target.normal_texture(),
        &half_rgba_bytes([0.0, 1.0, 0.0, 1.0]),
    );
    write(target.albedo_texture(), &[255, 255, 255, 255]);
    write(target.surface_id_texture(), &1_u32.to_le_bytes());
    write(
        target.surface_data_texture(),
        &half_rgba_bytes([0.0, 0.0, 0.0, 1.0]),
    );
    write(
        target.surface_material_a_texture(),
        &half_rgba_bytes([0.0, 0.0, 0.0, 0.0]),
    );
    write(
        target.surface_material_b_texture(),
        &half_rgba_bytes([sampled_roughness, 1.0, 0.0, 0.0]),
    );
    write(
        target.surface_material_c_texture(),
        &0x13008080_u32.to_le_bytes(),
    );

    Some(ReflectionFixture {
        runtime,
        lighting,
        target,
        pass,
        headers,
        parameters,
        plan,
        buffers,
        sampled_roughness,
    })
}

impl ReflectionFixture {
    /// Re-run `target_pass` so the reflection revision (uniform, cube views and
    /// the camera group that embeds them) is picked up before the next dispatch.
    fn reframe(&mut self) {
        self.pass = self
            .lighting
            .target_pass(
                &self.plan,
                &self.target,
                &self.runtime,
                [0.0; 3],
                self.buffers,
                None,
            )
            .expect("the reflection frame must prepare a composite pass");
        self.pass.run_gi = false;
    }

    fn set_roughness(&mut self, sampled_roughness: f32) {
        self.sampled_roughness = sampled_roughness;
        self.runtime.queue().write_texture(
            rhi::TextureWrite {
                texture: self.target.surface_material_b_texture(),
                mip_level: 0,
                origin: [0, 0, 0],
                size: Extent3d::new_2d(1, 1),
            },
            &half_rgba_bytes([sampled_roughness, 1.0, 0.0, 0.0]),
            rhi::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
        );
    }

    /// Dispatch the composite compute and read back the HDR target plus the
    /// canonical 16-word response record.
    fn dispatch(&self) -> (Vec<[f32; 4]>, Vec<f32>) {
        let queue = self.runtime.queue();
        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(self.pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "the reflection dispatch must retire");
        let hdr = queue
            .read_texture_rgba16f(self.target.texture(), WIDTH, HEIGHT)
            .expect("reflection HDR readback must complete");
        let bytes = queue
            .read_buffer(
                self.pass.response_output,
                self.pass.response_output_size_bytes,
            )
            .expect("reflection ResponseOutput readback must complete");
        let words = bytes
            .chunks_exact(core::mem::size_of::<f32>())
            .map(|word| f32::from_le_bytes(word.try_into().expect("f32 response word")))
            .collect();
        (hdr, words)
    }

    /// The uniform buffer the shader reads, decoded as the CPU twin describes it.
    fn uniforms(&self) -> ReflectionUniforms {
        let bytes = self
            .runtime
            .queue()
            .read_buffer(
                self.pass.reflection.uniforms,
                crate::reflection::REFLECTION_UNIFORM_BYTES,
            )
            .expect("the reflection uniform is a readback-visible copy destination");
        ReflectionUniforms {
            mip_count: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            irradiance_edge: u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
            flags: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            lod_bias: f32::from_le_bytes(bytes[12..16].try_into().unwrap()),
        }
    }
}

/// Acceptance (a): with no environment authored the provider's first branch
/// returns `vec3(0.0)`, so the reflection words are exactly zero and the direct
/// lane is unchanged by the wiring. A black (but resident) environment must
/// produce the same bits, which is the "the lane cannot shadow direct light"
/// half of the gate.
#[test]
fn physical_gpu_absent_environment_keeps_the_reflection_lane_at_zero() {
    let Some(mut fixture) = reflection_fixture(
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            ..GpuSurfaceParameters::default()
        },
        0.4,
        1.0,
    ) else {
        return;
    };
    let absent = fixture.uniforms();
    assert_eq!(
        absent.flags, 0,
        "an unwired frame must declare no reflection flags"
    );
    let (absent_hdr, absent_words) = fixture.dispatch();
    let baseline: Vec<f32> = absent_words[..16].to_vec();
    for word in &baseline[6..9] {
        assert_eq!(
            word.to_bits(),
            0.0_f32.to_bits(),
            "absent environment must return exactly vec3(0.0)"
        );
    }
    // The direct lane must still match the CPU oracle it matched before the
    // reflection lane existed; the fixture samples roughness 0.4, so the oracle
    // must use the same sampled roughness the composite consumes.
    let oracle = direct_oracle_at(0.4);
    for (channel, expected) in oracle.into_iter().enumerate() {
        assert!(
            (baseline[channel] - expected).abs() <= 0.004,
            "direct channel {channel}: GPU {} != CPU {expected}",
            baseline[channel]
        );
    }

    // A resident black environment takes the provider's full code path (cube
    // sampling, DFG lookup, multiscatter) and must still be exactly zero.
    fixture
        .lighting
        .set_environment(Some(bake_environment(|_| [0.0; 3])))
        .expect("a black environment is a valid bake");
    fixture.reframe();
    let resident = fixture.uniforms();
    assert_eq!(
        resident.flags,
        crate::reflection::composite::REFLECTION_FLAG_ENVIRONMENT
            | crate::reflection::composite::REFLECTION_FLAG_MULTISCATTER
            | crate::reflection::composite::REFLECTION_FLAG_DFG,
        "a resident bake must set every provider flag"
    );
    let (black_hdr, black_words) = fixture.dispatch();
    for word in &black_words[6..9] {
        assert_eq!(
            word.to_bits(),
            0.0_f32.to_bits(),
            "a black environment must contribute exactly zero radiance"
        );
    }
    for (index, word) in baseline.iter().enumerate() {
        assert_eq!(
            word.to_bits(),
            black_words[index].to_bits(),
            "response word {index} must be bit-identical whether the environment \
             is absent or resident-black"
        );
    }
    for channel in 0..3 {
        assert!(
            (absent_hdr[0][channel] - black_hdr[0][channel]).abs() <= f32::EPSILON,
            "the direct HDR lane must not move when the reflection bindings change"
        );
    }
}

/// Acceptance (b): a white furnace at `F0 = 1` returns unit radiance across the
/// roughness ladder, because the DFG lattice is baked so `scale + bias == E_ss`
/// and multiscatter adds the `1 - E_ss` remainder.
#[test]
fn physical_gpu_white_furnace_returns_unit_radiance() {
    let Some(mut fixture) = reflection_fixture(
        GpuSurfaceParameters {
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_metalness: 1.0,
            specular_roughness: 0.4,
            ..GpuSurfaceParameters::default()
        },
        0.4,
        0.0,
    ) else {
        return;
    };
    fixture
        .lighting
        .set_environment(Some(bake_environment(|_| [1.0; 3])))
        .expect("a white furnace is a valid bake");
    fixture.reframe();
    for roughness in [0.05_f32, 0.2, 0.4, 0.6, 0.8, 1.0] {
        fixture.set_roughness(roughness);
        let (hdr, words) = fixture.dispatch();
        for channel in 0..3 {
            assert_eq!(
                words[channel].to_bits(),
                0.0_f32.to_bits(),
                "the furnace disables direct light (roughness {roughness}, channel {channel})"
            );
            let reflection = words[6 + channel];
            eprintln!(
                "white furnace roughness {roughness} channel {channel}: reflection {reflection}, radiance {}",
                hdr[0][channel]
            );
            assert!(
                (0.9..=1.05).contains(&reflection),
                "white furnace reflection at roughness {roughness} channel {channel} is {reflection}"
            );
            assert!(
                (0.9..=1.05).contains(&hdr[0][channel]),
                "white furnace radiance at roughness {roughness} channel {channel} is {}",
                hdr[0][channel]
            );
        }
    }
}

/// Acceptance (c): with `run_gi = false` the indirect-diffuse lane is zero, so
/// the radiance at pixel (0,0) is exactly the reflection lane of the response
/// record (within the target's binary16 quantization).
#[test]
fn physical_gpu_reflection_words_equal_the_radiance_when_gi_is_off() {
    let Some(mut fixture) = reflection_fixture(
        GpuSurfaceParameters {
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_metalness: 1.0,
            specular_roughness: 0.3,
            ..GpuSurfaceParameters::default()
        },
        0.3,
        0.0,
    ) else {
        return;
    };
    let environment = bake_environment(|direction| {
        let up = direction[1].max(0.0);
        let side = (-direction[0]).max(0.0);
        [
            0.05 + 0.5 * up + 0.2 * side,
            0.04 + 0.3 * up,
            0.03 + 0.1 * side,
        ]
    });
    fixture
        .lighting
        .set_environment(Some(environment))
        .expect("the gradient environment is a valid bake");
    fixture.reframe();
    let (hdr, words) = fixture.dispatch();
    assert!(!fixture.pass.run_gi, "this gate requires gi_output = 0");
    for lane in [0usize, 3, 9, 12] {
        for channel in 0..3 {
            assert_eq!(
                words[lane + channel].to_bits(),
                0.0_f32.to_bits(),
                "lane {lane} channel {channel} must be dark for the lane-identity gate"
            );
        }
    }
    assert_eq!(words[15], 1.0, "the surface is opaque");
    let reflection = &words[6..9];
    assert!(
        reflection.iter().any(|value| *value > 0.01),
        "the gate needs a non-trivial reflection lane, got {reflection:?}"
    );
    for channel in 0..3 {
        // The target stores Rgba16Float: allow one binary16 ulp at this scale,
        // not a lane-sized tolerance.
        let tolerance =
            f32::max(hdr[0][channel].abs(), reflection[channel].abs()) * 1.0e-3 + 1.0e-4;
        assert!(
            (hdr[0][channel] - reflection[channel]).abs() <= tolerance,
            "radiance channel {channel} is {}, reflection word is {}",
            hdr[0][channel],
            reflection[channel]
        );
    }
}

/// Acceptance (d): for a smooth environment the reflected radiance is
/// non-increasing as roughness grows, over the same ladder the composite reads.
#[test]
fn physical_gpu_reflection_radiance_is_monotonic_in_roughness() {
    let Some(mut fixture) = reflection_fixture(
        GpuSurfaceParameters {
            base_color: [1.0, 1.0, 1.0, 1.0],
            base_metalness: 1.0,
            specular_roughness: 0.5,
            ..GpuSurfaceParameters::default()
        },
        0.5,
        0.0,
    ) else {
        return;
    };
    let environment = bake_environment(|direction| {
        let up = direction[1].max(0.0);
        let side = (direction[0] * 0.5 + direction[2] * 0.5).max(0.0);
        [0.05 + 0.35 * up + 0.15 * side; 3]
    });
    fixture
        .lighting
        .set_environment(Some(environment))
        .expect("the monotonicity environment is a valid bake");
    fixture.reframe();

    let mut previous = f32::INFINITY;
    let mut ladder = Vec::new();
    for roughness in [0.05_f32, 0.15, 0.3, 0.45, 0.6, 0.8, 1.0] {
        fixture.set_roughness(roughness);
        let (hdr, words) = fixture.dispatch();
        ladder.push((roughness, words[6], words[7], hdr[0][0]));
        assert!(
            words[6] <= previous + 1.0e-3,
            "reflection radiance rose from {previous} to {} at roughness {roughness}",
            words[6]
        );
        previous = words[6];
    }
    eprintln!("reflection roughness ladder (roughness, r, g, hdr r): {ladder:?}");
}
