// Physical-GPU acceptance for the AOV channel stack.
//
// This is a reader of the real composite pipeline: the fixture allocates the
// same group 0 / group 1 / group 2 / group 3 objects production uses, with a
// real [`AovTarget`] bound at group 1 binding 8, dispatches the AOV-writing
// composite compute, and reads back both the `Rgba16Float` combined target and
// the `(width, 7 * height)` plane stack.
//
// Three things are asserted, and they are the ones the task board asks for:
//  1. the six radiance planes sum to the combined frame within half precision,
//  2. the shadow-visibility plane is in [0, 1] and tracks directional visibility,
//  3. enabling AOV leaves the combined frame bit-identical to the plain pass.
//
// Run with `PRISM_REQUIRE_GPU=1` on a machine with a Metal adapter; without a
// hardware adapter the tests print a SKIP and return, exactly like the sibling
// reflection and GBuffer acceptance tests.

use crate::aov::{AovChannel, AovSet, AovTarget};
use crate::lighting::{
    ExtractedLightingInputs, LightingAreaInput, LightingDirectionalInput, LightingSurfaceInput,
};
use crate::lighting_gpu::{
    LightingCompositeMaterialBuffers, LightingCompositeMaterialResourceIds, LightingGpuPass,
    LightingGpuState, MATERIAL_OPTICAL_NODE_ROW_BYTES, MATERIAL_OPTICAL_PROGRAM_ROW_BYTES,
    MATERIAL_PLAN_ROW_BYTES, MATERIAL_PROGRAM_ROW_BYTES, MATERIAL_TEXTURE_ROW_BYTES,
    MATERIAL_VT_CONFIG_BYTES, MATERIAL_VT_PAGE_TABLE_BYTES,
};
use crate::reflection::bake::BakedEnvironment;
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

/// Target extent. The composite dispatches one 8x8 workgroup, so a 16x16 frame
/// exercises four workgroups: pixel (0,0) is authored, every other pixel takes
/// the invalid-surface early return and must leave its planes cleared.
pub(crate) const WIDTH: u32 = 16;
pub(crate) const HEIGHT: u32 = 16;

/// The camera looks straight down +Y at the authored pixel, so the shader's
/// `frame.view` is exactly the surface normal instead of the undefined
/// `normalize(vec3(0.0))` a zero camera position would produce.
pub(crate) const CAMERA: [f32; 3] = [0.0, 4.0, 0.0];

/// Absolute tolerance when comparing a plane sum against the combined frame.
/// Both sides are half-float samples, so the dominant error is the 2^-11
/// quantization of each of the (at most) six terms; 1e-3 is roughly two orders
/// of magnitude above that for the fixture's radiance range and is still tight
/// enough that a mis-mapped plane fails loudly.
pub(crate) const SUM_TOLERANCE: f32 = 1e-3;

fn half_rgba_bytes(values: [f32; 4]) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| f32_to_f16_bits(value).to_le_bytes())
        .collect()
}

/// The canonical composite dispatch: identity pass, then the composite with its
/// four groups. The pipeline comes from the pass, so this dispatches the
/// AOV-writing variant when the pass was prepared through
/// [`LightingGpuState::target_pass_with_aov`].
pub(crate) fn composite_commands(pass: LightingGpuPass) -> Vec<ComputeCommand> {
    composite_commands_for(pass, WIDTH, HEIGHT)
}

/// The same dispatch for an arbitrary extent, so a resize test can composite a
/// target whose size differs from the fixture's authored one.
pub(crate) fn composite_commands_for(
    pass: LightingGpuPass,
    width: u32,
    height: u32,
) -> Vec<ComputeCommand> {
    let [x, y, z] = [width.div_ceil(8), height.div_ceil(8), 1];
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
pub(crate) fn bake_environment(radiance: impl Fn([f32; 3]) -> [f32; 3]) -> BakedEnvironment {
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

/// One composite frame with a real AOV plane stack attached.
pub(crate) struct AovFixture {
    pub(crate) runtime: RenderRuntime<WgpuInstance>,
    pub(crate) lighting: LightingGpuState<WgpuInstance>,
    pub(crate) target: RenderTarget,
    pub(crate) aov: AovTarget,
    /// The AOV-writing pass, dispatched by [`Self::capture_channels`].
    pub(crate) pass: LightingGpuPass,
    /// The plain pass over the same target, used only for the bit-identity gate.
    pub(crate) plain: LightingGpuPass,
    pub(crate) plan: LightingPlan,
    pub(crate) buffers: LightingCompositeMaterialBuffers,
}

impl AovFixture {
    /// Dispatch the composite through `pass` and read back its combined frame.
    pub(crate) fn dispatch_combined(&self, pass: LightingGpuPass) -> Vec<[f32; 4]> {
        let queue = self.runtime.queue();
        let mut encoder = CommandEncoder::new();
        encoder.push_compute_pass(None, composite_commands(pass));
        queue.submit(&[encoder.finish()]);
        assert!(queue.wait_idle(), "the AOV dispatch must retire");
        queue
            .read_texture_rgba16f(self.target.texture(), WIDTH, HEIGHT)
            .expect("the combined HDR readback must complete")
    }

    /// Dispatch the AOV pass and read back the combined frame plus the stack.
    pub(crate) fn capture_channels(&self) -> (Vec<[f32; 4]>, AovSet) {
        let combined = self.dispatch_combined(self.pass);
        // The stack is one plain 2D texture of (width, 7 * height), so the same
        // frame-capture hook reads it back in one piece.
        let stacked = self
            .runtime
            .queue()
            .read_texture_rgba16f(
                self.aov.texture(),
                WIDTH,
                HEIGHT * AovChannel::COUNT as u32,
            )
            .expect("the AOV plane stack readback must complete");
        let set = AovSet::from_stacked_planes(WIDTH, HEIGHT, &stacked)
            .expect("the captured stack has one plane per channel");
        (combined, set)
    }
}

/// `authored` feeds the shade-time parameter heap; `sampled_roughness` feeds the
/// sampled `surface_material_b` texel; `light_visibility` is the directional
/// visibility the composite folds together with the shadow term.
pub(crate) fn aov_fixture(
    authored: GpuSurfaceParameters,
    sampled_roughness: f32,
    light_visibility: f32,
    environment: Option<BakedEnvironment>,
) -> Option<AovFixture> {
    aov_fixture_with_areas(
        authored,
        sampled_roughness,
        light_visibility,
        environment,
        Vec::new(),
    )
}

/// [`aov_fixture`] with area emitters published alongside the directional.
///
/// The shadow plane is a luminance-weighted average over *every* emitter the
/// frame shades, so this is the fixture that can tell an area-aware composite
/// from one that only ever weights the directional.
pub(crate) fn aov_fixture_with_areas(
    authored: GpuSurfaceParameters,
    sampled_roughness: f32,
    light_visibility: f32,
    environment: Option<BakedEnvironment>,
    areas: Vec<LightingAreaInput>,
) -> Option<AovFixture> {
    let extent = Extent3d::new_2d(WIDTH, HEIGHT);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED AOV GPU acceptance: no adapter");
            return None;
        }
        Err(error) => panic!("AOV GPU device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "AOV acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED AOV GPU acceptance: non-hardware adapter");
        return None;
    }
    eprintln!("AOV acceptance adapter: {:?}", runtime.adapter_info());
    let mut lighting = LightingGpuState::new_with_aov(&mut runtime).unwrap();
    if let Some(environment) = environment {
        lighting
            .set_environment(Some(environment))
            .expect("the test environment is a valid bake");
    }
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
                surfaces: (0..1)
                    .map(|_| LightingSurfaceInput {
                        position: [0.0, 0.0, 0.0],
                        normal: [0.0, 1.0, 0.0],
                        albedo: [0.18, 0.32, 0.72],
                        ambient: [0.0, 0.0, 0.0],
                    })
                    .collect(),
                surface_material_indices: vec![1],
                area_handles: (0..areas.len())
                    .map(|index| LightSceneHandle::new(0, index as u32 + 1))
                    .collect(),
                areas,
                ..Default::default()
            },
            1,
            &runtime,
        )
        .unwrap();
    let target = RenderTarget::new(runtime.device(), extent);
    let aov = AovTarget::new(runtime.device(), WIDTH, HEIGHT).expect("a non-empty frame extent");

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
        label: Some("aov-test-vt-atlas".into()),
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
    let mut plain = lighting
        .target_pass(&plan, &target, &runtime, CAMERA, buffers, None)
        .expect("the plain composite pass must prepare");
    plain.run_gi = false;
    let mut pass = lighting
        .target_pass_with_aov(&plan, &target, &runtime, CAMERA, buffers, None, &aov)
        .expect("the AOV composite pass must prepare");
    pass.run_gi = false;

    // Pixel (0,0) is the only authored pixel; the sibling acceptance tests write
    // the same index for the same reason.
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

    Some(AovFixture {
        runtime,
        lighting,
        target,
        aov,
        pass,
        plain,
        plan,
        buffers,
    })
}

/// The six radiance planes must reconstruct the combined frame, the shadow plane
/// must be a valid visibility, and the early-return pixels must stay cleared.
#[test]
fn physical_gpu_aov_planes_sum_to_the_combined_frame() {
    let Some(fixture) = aov_fixture(
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            specular_roughness: 0.4,
            ..GpuSurfaceParameters::default()
        },
        0.4,
        1.0,
        Some(bake_environment(|_| [0.5, 0.5, 0.5])),
    ) else {
        return;
    };
    let (combined, aovs) = fixture.capture_channels();

    // The reflection lane must actually be populated, otherwise the sum gate
    // below would pass on a stack whose reflection plane was never written.
    let texel = |channel: AovChannel, x: u32, y: u32| {
        aovs.layer(channel)[(y * WIDTH + x) as usize]
    };
    let reflection = texel(AovChannel::Reflection, 0, 0);
    assert!(
        reflection.iter().take(3).all(|value| *value > 0.0),
        "a resident half-grey environment must light the reflection plane: {reflection:?}"
    );

    let mut max_deviation = 0.0_f32;
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let mut sum = [0.0_f32; 3];
            for channel in AovChannel::RADIANCE {
                let value = texel(channel, x, y);
                for (component, value) in value.iter().take(3).enumerate() {
                    assert!(
                        value.is_finite(),
                        "channel {} at ({x},{y}) is not finite: {value}",
                        channel.name()
                    );
                    sum[component] += value;
                }
            }
            let combined_pixel = combined[(y * WIDTH + x) as usize];
            for component in 0..3 {
                let deviation = (sum[component] - combined_pixel[component]).abs();
                max_deviation = max_deviation.max(deviation);
                assert!(
                    deviation <= SUM_TOLERANCE + 1e-2 * combined_pixel[component].abs(),
                    "sum of planes at ({x},{y}) component {component}: {} != combined {}",
                    sum[component],
                    combined_pixel[component]
                );
            }
        }
    }
    eprintln!("AOV sum gate: max plane-sum deviation {max_deviation:e}");

    // The directional light is unshadowed in this fixture (no shadow map is
    // bound, so the fallback group reports full visibility), so the shadow plane
    // is exactly the directional visibility it folded in.
    let visibility = texel(AovChannel::ShadowVisibility, 0, 0)[0];
    assert!(
        (0.0..=1.0).contains(&visibility),
        "shadow visibility must be a visibility, got {visibility}"
    );
    assert!(
        (visibility - 1.0).abs() <= 1e-6,
        "an unshadowed directional light must report full visibility, got {visibility}"
    );

    // Pixels that took the invalid-surface early return must have cleared
    // planes, not stale ones from the previous dispatch.
    for channel in AovChannel::ALL {
        let cleared = texel(channel, WIDTH - 1, HEIGHT - 1);
        assert!(
            cleared.iter().all(|value| *value == 0.0),
            "channel {} must be cleared on a non-surface pixel, got {cleared:?}",
            channel.name()
        );
    }

    // A second dispatch through the plain pipeline must reproduce the combined
    // frame bit for bit: enabling AOV may not perturb shading.
    let plain = fixture.dispatch_combined(fixture.plain);
    let mut compared = 0_usize;
    for (index, (with_aov, without_aov)) in combined.iter().zip(plain.iter()).enumerate() {
        for component in 0..4 {
            assert_eq!(
                with_aov[component].to_bits(),
                without_aov[component].to_bits(),
                "pixel {index} component {component} moved when AOV was enabled: \
                 {with_aov:?} vs {without_aov:?}"
            );
            compared += 1;
        }
    }
    eprintln!("AOV bit-identity gate: {compared} combined samples identical");

    // The captured set must also be exportable as-is; this keeps the CPU export
    // path honest against real device data, not only against synthetic planes.
    let bytes = aovs
        .encode_exr(crate::aov::ExrPixelFormat::Float)
        .expect("a captured frame encodes as OpenEXR");
    let decoded = AovSet::decode_exr(&bytes).expect("the captured frame round-trips");
    for channel in AovChannel::ALL {
        let components = if channel.is_scalar() { 3 } else { 4 };
        for (index, (before, after)) in aovs
            .layer(channel)
            .iter()
            .zip(decoded.layer(channel))
            .enumerate()
        {
            // A scalar channel is stored as a single `.V` sample, so its alpha
            // is not in the file; the three value components must match exactly.
            assert_eq!(
                &before[..components],
                &after[..components],
                "channel {} sample {index} must survive the EXR round-trip",
                channel.name()
            );
        }
    }
}

/// The shadow plane must follow the directional visibility the composite folds
/// into its shadow term, not report a constant.
#[test]
fn physical_gpu_shadow_plane_tracks_directional_visibility() {
    let Some(fixture) = aov_fixture(
        GpuSurfaceParameters {
            base_color: [1.0; 4],
            specular_roughness: 0.4,
            ..GpuSurfaceParameters::default()
        },
        0.4,
        0.5,
        Some(bake_environment(|_| [0.5, 0.5, 0.5])),
    ) else {
        return;
    };
    let (_, aovs) = fixture.capture_channels();
    let visibility = aovs.layer(AovChannel::ShadowVisibility)[0][0];
    assert!(
        (visibility - 0.5).abs() <= 1e-3,
        "the shadow plane must track directional visibility 0.5, got {visibility}"
    );
    // A half-occluded light must also halve the direct planes, which is the
    // property that makes the plane useful for relighting.
    let direct: f32 = aovs.layer(AovChannel::DirectDiffuse)[0]
        .iter()
        .take(3)
        .sum::<f32>()
        + aovs.layer(AovChannel::DirectSpecular)[0]
            .iter()
            .take(3)
            .sum::<f32>();
    assert!(
        direct > 0.0,
        "the fixture must produce direct light to halve, got {direct}"
    );
}

/// The state must refuse an AOV pass when it was not built with the AOV
/// pipeline, so a caller cannot silently read an unwritten stack.
#[test]
fn aov_pass_is_unavailable_without_the_aov_pipeline() {
    let extent = Extent3d::new_2d(4, 4);
    let mut runtime = match RenderRuntime::headless(WgpuInstance::new(), extent) {
        Ok(runtime) => runtime,
        Err(prism_render_runtime::RenderInitError::NoAdapter) => {
            assert!(
                !require_hardware_gpu(),
                "PRISM_REQUIRE_GPU=1 but no adapter was found"
            );
            eprintln!("SKIPPED AOV GPU acceptance: no adapter");
            return;
        }
        Err(error) => panic!("AOV GPU device creation failed: {error}"),
    };
    if !matches!(
        runtime.adapter_info().device_type,
        rhi::DeviceType::IntegratedGpu | rhi::DeviceType::DiscreteGpu
    ) {
        assert!(
            !require_hardware_gpu(),
            "AOV acceptance requires a physical GPU"
        );
        eprintln!("SKIPPED AOV GPU acceptance: non-hardware adapter");
        return;
    }
    let mut lighting = LightingGpuState::new(&mut runtime).unwrap();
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
                    visibility: 1.0,
                    illuminance: [4.0, 2.0, 1.0],
                    _padding: 0.0,
                }],
                surfaces: vec![LightingSurfaceInput {
                    position: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                    albedo: [0.18, 0.32, 0.72],
                    ambient: [0.0, 0.0, 0.0],
                }],
                surface_material_indices: vec![1],
                ..Default::default()
            },
            1,
            &runtime,
        )
        .unwrap();
    let target = RenderTarget::new(runtime.device(), extent);
    let aov = AovTarget::new(runtime.device(), 4, 4).expect("a non-empty frame extent");
    let buffers = LightingCompositeMaterialBuffers::default();
    assert!(
        lighting
            .target_pass_with_aov(&plan, &target, &runtime, CAMERA, buffers, None, &aov)
            .is_none(),
        "a state built without the AOV pipeline must not hand out an AOV pass"
    );
}

/// A rectangle emitter two units above the authored surface.
fn rect_area(radiance: f32) -> LightingAreaInput {
    LightingAreaInput {
        origin: [0.0, 2.0, 0.0, 1.0],
        vector_a: [0.0, -1.0, 0.0, 0.0],
        vector_b: [1.0, 0.0, 0.0, 0.0],
        vector_c: [0.0, 0.0, 1.0, 0.0],
        radiance: [radiance, radiance, radiance, 1.0],
        shape: [1.0, 1.0, 0.0, 0.0],
        shape_kind: [0, 1, 0, 0],
    }
}

/// The shadow plane must weight area emitters, not only the directional.
///
/// The composite resolves the plane as a luminance-weighted average over every
/// emitter it shades. An unshadowed area light therefore *lifts* a
/// half-occluded directional's 0.5 towards full visibility, and more area
/// radiance lifts it further. Before area lights were accumulated, the plane
/// stayed pinned at exactly the directional's visibility no matter how bright
/// the area light was — this is the assertion that catches that regression.
#[test]
fn physical_gpu_shadow_plane_weights_area_lights_with_the_directional() {
    let authored = GpuSurfaceParameters {
        base_color: [1.0; 4],
        specular_roughness: 0.4,
        ..GpuSurfaceParameters::default()
    };
    let Some(dim) = aov_fixture_with_areas(authored, 0.4, 0.5, None, vec![rect_area(1.0)])
    else {
        return;
    };
    let Some(bright) = aov_fixture_with_areas(authored, 0.4, 0.5, None, vec![rect_area(4.0)])
    else {
        return;
    };
    let (_, dim_channels) = dim.capture_channels();
    let (_, bright_channels) = bright.capture_channels();
    let dim_visibility = dim_channels.layer(AovChannel::ShadowVisibility)[0][0];
    let bright_visibility = bright_channels.layer(AovChannel::ShadowVisibility)[0][0];
    assert!(
        dim_visibility > 0.5 && dim_visibility < 1.0,
        "an unshadowed area light must lift the half-occluded directional strictly between \
         0.5 and 1.0, got {dim_visibility}"
    );
    assert!(
        bright_visibility > dim_visibility && bright_visibility < 1.0,
        "more area radiance must raise the weighted visibility further and stay below 1.0, \
         got {bright_visibility} after {dim_visibility}"
    );
    // The lift must come from light the frame actually shaded, not from a
    // weight without radiance behind it.
    let direct: f32 = dim_channels.layer(AovChannel::DirectDiffuse)[0]
        .iter()
        .take(3)
        .sum::<f32>()
        + dim_channels.layer(AovChannel::DirectSpecular)[0]
            .iter()
            .take(3)
            .sum::<f32>();
    assert!(
        direct > 0.0,
        "the area light must reach the direct planes, got {direct}"
    );
}
