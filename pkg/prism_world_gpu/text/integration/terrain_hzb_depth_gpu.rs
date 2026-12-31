//! Physical-GPU evidence that the depth target is a real source for the chain.
//!
//! `text/unit/terrain_hzb_depth.rs` proves the word rule, the block geometry and
//! the budgets on the host. This file proves what only a device can: that a
//! preprocessing pass reading a depth attachment writes level 0 such that the
//! existing reduction produces **byte-identical** chain words to the host
//! `upload_seed` path over the same input, for several grids and levels, for a
//! target finer and coarser than the grid, and for a multisampled target whose
//! resolve rule is "nearest sample".
//!
//! The equivalence is the whole point. Level 0 used to be expanded on the host
//! from a `u32` grid; if the device path is to replace it, the only acceptable
//! result is the same bytes — otherwise every downstream occlusion answer would
//! silently change. So the tests assert bytes, not "close enough".
//!
//! The test skips cleanly when the machine has no adapter and refuses a
//! software-only adapter. `PRISM_REQUIRE_GPU=1` turns the skip into a failure so
//! a CI run cannot silently lose its device coverage.

#![cfg(feature = "planet_terrain_rhi")]

use std::time::Instant;

use prism_world_gpu::{
    GpuContext, GpuTerrainHzbChain, GpuTerrainHzbDepthPrepass, TerrainHzbBudget,
    TerrainHzbDepthBudget, TerrainHzbDepthCounters, TerrainHzbDepthError,
    TerrainHzbDepthGraphTarget, TerrainHzbDepthSampling, TerrainHzbDepthTarget, TerrainHzbLayout,
    TERRAIN_HZB_DEPTH_MAX_SOURCE, TERRAIN_HZB_LAYOUT_ROW,
};

#[path = "../reference/terrain_hzb.rs"]
mod twin;

/// The depth format every fixture uses: 32-bit float, which is what a normalised
/// depth target holds and the only format whose words the fold compares directly.
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Returns a hardware adapter, or `None` when the machine has none.
fn context() -> Option<GpuContext> {
    let acquired = GpuContext::try_headless_with_limits(wgpu::Limits {
        max_storage_buffers_per_shader_stage: 8,
        ..wgpu::Limits::downlevel_defaults()
    });
    match acquired {
        Ok(Some(context)) if context.evidence().is_hardware() => {
            eprintln!(
                "[prism_world_gpu::terrain_hzb_depth] {:?}",
                context.evidence()
            );
            Some(context)
        }
        Ok(Some(context)) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "a software adapter was selected and PRISM_REQUIRE_GPU=1 forbids skipping: {:?}",
                context.evidence()
            );
            eprintln!(
                "[prism_world_gpu::terrain_hzb_depth] skipping, software adapter {:?}",
                context.evidence()
            );
            None
        }
        Ok(None) => {
            assert!(
                std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
                "no adapter was available and PRISM_REQUIRE_GPU=1 forbids skipping"
            );
            eprintln!("[prism_world_gpu::terrain_hzb_depth] skipping, no adapter");
            None
        }
        Err(error) => panic!("headless device request failed: {error}"),
    }
}

/// A deterministic source of depth patterns, spread over the legal range.
fn texels(source: [u32; 2], seed: u32) -> Vec<u32> {
    let count = (source[0] * source[1]) as usize;
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Below `1.0` so every fixture stays inside the legal range, and above
        // zero so a cell is never mistaken for "unrecorded".
        out.push(state % 0x3F80_0000);
    }
    out
}

/// The 144-byte cull uniform block with only the layout row filled.
///
/// The reduction reads the grid extent and the level count from this row, so a
/// standalone chain needs the same block the cull stage would own.
fn uniform_bytes(layout: &TerrainHzbLayout) -> Vec<u8> {
    let mut bytes = vec![0_u8; 144];
    let row = layout.uniform_row();
    for (index, value) in row.iter().enumerate() {
        let at = (TERRAIN_HZB_LAYOUT_ROW * 4 + index) * 4;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Creates the chain stage for `cells` with a budget that exactly admits it.
fn stage(
    context: &GpuContext,
    cells: [u32; 2],
) -> (GpuTerrainHzbChain, TerrainHzbLayout, TerrainHzbBudget) {
    let layout = TerrainHzbLayout::new(cells).expect("a legal level-0 grid");
    let budget = TerrainHzbBudget::for_cells_and_queries(cells, 0);
    let admission = TerrainHzbBudget::bytes_for(cells, 0).expect("the grid fits the budget");
    let uniforms = context.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain_hzb_depth_fixture_uniforms"),
        size: 144,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context
        .queue()
        .write_buffer(&uniforms, 0, &uniform_bytes(&layout));
    let chain = GpuTerrainHzbChain::new(context.device(), &uniforms, layout.clone(), admission)
        .expect("the chain stage compiles");
    (chain, layout, budget)
}

/// Creates a depth target of `extent` with `samples` samples.
fn depth_texture(context: &GpuContext, extent: [u32; 2], samples: u32) -> wgpu::Texture {
    context.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain_hzb_depth_fixture"),
        size: wgpu::Extent3d {
            width: extent[0],
            height: extent[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: samples,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// Fills a depth target with the given bit patterns.
///
/// A depth texture cannot be written by a copy — the WebGPU copy rules forbid
/// writing any depth/stencil format — so the fixture is *rendered*: one
/// full-screen triangle whose fragment shader reads the pattern for its own texel
/// out of a storage buffer and returns it as `frag_depth`. That is also closer to
/// how a real frame fills the target, and for a multisampled target it writes the
/// same value into every sample of a texel, which is exactly the "equal samples"
/// case the resolve rule is contrasted with.
fn fill_depth(context: &GpuContext, texture: &wgpu::Texture, extent: [u32; 2], patterns: &[u32]) {
    let device = context.device();
    let geometry = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain_hzb_depth_fixture_geometry"),
        size: 16,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.queue().write_buffer(
        &geometry,
        0,
        &[
            extent[0].to_le_bytes(),
            extent[1].to_le_bytes(),
            [0; 4],
            [0; 4],
        ]
        .concat(),
    );
    let source = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("terrain_hzb_depth_fixture_patterns"),
        size: (patterns.len() as u64 * 4).max(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context
        .queue()
        .write_buffer(&source, 0, bytemuck::cast_slice(patterns));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("terrain_hzb_depth_fixture_fill"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@group(0) @binding(0) var<uniform> geometry: vec4<u32>;
@group(0) @binding(1) var<storage, read> patterns: array<u32>;

@vertex
fn vs_fill(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    // One triangle large enough to cover the whole target.
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return vec4<f32>(corners[index], 0.0, 1.0);
}

@fragment
fn fs_fill(@builtin(position) position: vec4<f32>) -> @builtin(frag_depth) f32 {
    // `position` is the texel centre, so truncation is the texel index.
    let x = u32(position.x);
    let y = u32(position.y);
    return bitcast<f32>(patterns[y * geometry.x + x]);
}
"#
            .into(),
        ),
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("terrain_hzb_depth_fixture_fill_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("terrain_hzb_depth_fixture_fill_bind_group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: geometry.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: source.as_entire_binding(),
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("terrain_hzb_depth_fixture_fill_pipeline_layout"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("terrain_hzb_depth_fixture_fill_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some("vs_fill"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some("fs_fill"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            // Depth only: the fixture's whole output is the depth plane.
            targets: &[],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            // Every texel is written by its own fragment, so the test must never
            // be masked by an earlier value.
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: texture.sample_count(),
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("terrain_hzb_depth_fixture_fill_encoder"),
    });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain_hzb_depth_fixture_fill_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    context.queue().submit(core::iter::once(encoder.finish()));
    context.wait();
}

/// The chain the host seed path produces: one `write_buffer` of level 0, then
/// the device reduction.
fn host_seed_chain(context: &GpuContext, chain: &GpuTerrainHzbChain, depths: &[u32]) -> Vec<u8> {
    chain.upload_seed(context.queue(), depths).expect("seeded");
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_hzb_depth_seed_encoder"),
        });
    chain.record_reduce(&mut encoder);
    context.queue().submit(core::iter::once(encoder.finish()));
    context.wait();
    chain
        .readback(context)
        .expect("the seeded chain reads back")
        .bytes
}

/// The chain the device path produces: one encoder carrying the preprocessing
/// pass and every reduction pass, then one read-back.
///
/// Nothing between the passes leaves the device: the depth target is sampled by
/// the kernel and the only copy is the final chain read-back the test needs.
fn device_chain(
    context: &GpuContext,
    chain: &GpuTerrainHzbChain,
    view: &wgpu::TextureView,
    budget: &TerrainHzbDepthBudget,
    counters: &mut TerrainHzbDepthCounters,
) -> (Vec<u8>, TerrainHzbDepthSampling) {
    let source = [view.texture().width(), view.texture().height()];
    let samples = view.texture().sample_count();
    let prepass = GpuTerrainHzbDepthPrepass::new(
        context.device(),
        context.queue(),
        budget,
        chain,
        &TerrainHzbDepthTarget::new(source, samples, view),
        counters,
    )
    .expect("the target is admitted");
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_hzb_depth_build_encoder"),
        });
    prepass.record_build_from_depth(&mut encoder, chain);
    context.queue().submit(core::iter::once(encoder.finish()));
    context.wait();
    let bytes = chain
        .readback(context)
        .expect("the device chain reads back")
        .bytes;
    (bytes, *prepass.sampling())
}

/// Reduces level-0 words to the whole chain through the independent twin.
fn reduce_with_twin(cells: [u32; 2], level_zero: &[u32]) -> Vec<u32> {
    let mut chain = vec![0_u32; twin::word_count(cells) as usize];
    chain[..level_zero.len()].copy_from_slice(level_zero);
    twin::reduce_chain(cells, &mut chain);
    chain
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

// ---------------------------------------------------------------------------
// Evidence 1: the device chain is the host seed chain, byte for byte
// ---------------------------------------------------------------------------

#[test]
fn a_device_written_chain_is_byte_identical_to_the_host_seed_chain() {
    let Some(context) = context() else {
        return;
    };
    // Every grid is sampled at its own resolution, so level 0 is one texel per
    // cell and the host seed of the same texels is the exact thing to match. The
    // cases span a shallow chain, a deep one, and two oblong grids whose row
    // pitch is not a multiple of the copy alignment.
    for cells in [[8_u32, 8_u32], [64, 64], [12, 20], [17, 5]] {
        let (chain, layout, _) = stage(&context, cells);
        let patterns = texels(cells, 0x1234 ^ cells[0] ^ (cells[1] << 8));
        let texture = depth_texture(&context, cells, 1);
        fill_depth(&context, &texture, cells, &patterns);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        // The host path: level 0 expanded to `(depth, depth)` on the host.
        let seed_started = Instant::now();
        let host = host_seed_chain(&context, &chain, &patterns);
        let host_elapsed = seed_started.elapsed();

        // The device path: level 0 folded from the depth target on device.
        let mut counters = TerrainHzbDepthCounters::default();
        let device_started = Instant::now();
        let (device, sampling) = device_chain(
            &context,
            &chain,
            &view,
            &TerrainHzbDepthBudget::for_layout_and_source(&layout, cells, 1)
                .expect("the fixture fits"),
            &mut counters,
        );
        let device_elapsed = device_started.elapsed();

        assert_eq!(
            device, host,
            "the device chain over {cells:?} is not the host seed chain byte for byte"
        );
        // Restate it in words so a failure names the first differing word.
        let device_words = words_of(&device);
        let host_words = words_of(&host);
        for (index, (actual, expected)) in device_words.iter().zip(&host_words).enumerate() {
            assert_eq!(
                actual, expected,
                "chain word {index} over {cells:?} differs between the two sources"
            );
        }
        // And the chain is the one the layout advertises: level 0 is the fold of
        // exactly one texel per cell, which is why the two paths can be equal.
        assert_eq!(sampling.source(), sampling.cells(), "one texel per cell");
        assert_eq!(sampling.sample_count(), 1);
        assert_eq!(device.len() as u64, layout.bytes(), "the whole chain");
        assert_eq!(counters.stages_built, 1, "one prepass was built");
        assert_eq!(counters.stages_refused, 0);
        let admission = chain.admission();
        eprintln!(
            "[hzb-depth] {cells:?}: {} levels, {} chain bytes, level-0 {} bytes, \
             {} dispatches (1 prepass + {} reductions), {} samples, host {:?} vs device {:?}",
            admission.levels,
            admission.chain_bytes,
            sampling.entries() as u64 * 8,
            admission.reduce_dispatches + 1,
            admission.reduce_dispatches,
            sampling.total_samples(),
            host_elapsed,
            device_elapsed
        );
    }
}

// ---------------------------------------------------------------------------
// Evidence 2: a target finer or coarser than the grid still folds to the host
// ---------------------------------------------------------------------------

#[test]
fn a_target_that_is_not_the_grid_folds_to_the_host_fold_on_the_device() {
    let Some(context) = context() else {
        return;
    };
    // The kernel's block geometry is the interesting part here: for a coarser
    // target each cell reads a superset of its centre texels, so the words must
    // match the host fold rather than the seed words.
    for (source, cells) in [
        ([64_u32, 64_u32], [8_u32, 8_u32]),
        ([100, 37], [16, 8]),
        ([37, 41], [4, 6]),
    ] {
        let (chain, layout, _) = stage(&context, cells);
        let patterns = texels(source, 0xD00D ^ source[0] ^ (source[1] << 4));
        let texture = depth_texture(&context, source, 1);
        fill_depth(&context, &texture, source, &patterns);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let sampling =
            TerrainHzbDepthSampling::for_layout(&layout, source, 1).expect("a legal mapping");
        let level_zero = sampling
            .words(&patterns)
            .expect("the fold reads one texel per cell");
        let expected = reduce_with_twin(cells, &level_zero);

        let (device, seen) = device_chain(
            &context,
            &chain,
            &view,
            &TerrainHzbDepthBudget::for_layout_and_source(&layout, source, 1)
                .expect("the fixture fits"),
            &mut TerrainHzbDepthCounters::default(),
        );
        assert_eq!(seen, sampling, "the device sampling is the host sampling");
        assert_eq!(
            words_of(&device),
            expected,
            "the device fold over {source:?} -> {cells:?} differs from the host fold"
        );
        // The block is a superset of the centre block, so at least one cell must
        // read more texels than it owns — otherwise this fixture is not testing
        // the coarse path at all.
        if source[0] > cells[0] {
            let block = sampling.block(0, 0).expect("cell 0 exists");
            assert!(
                block.1[0] + 1 > block.0[0] + 1 || block.1[1] + 1 > block.0[1] + 1,
                "a coarser target gives cell 0 a multi-texel block"
            );
        }
        eprintln!(
            "[hzb-depth] {source:?} -> {cells:?}: block {}x{}, {} samples, {} chain bytes",
            sampling.block_extent()[0],
            sampling.block_extent()[1],
            sampling.total_samples(),
            chain.admission().chain_bytes
        );
    }
}

// ---------------------------------------------------------------------------
// Evidence 3: determinism
// ---------------------------------------------------------------------------

#[test]
fn two_device_builds_of_one_target_are_byte_identical() {
    let Some(context) = context() else {
        return;
    };
    let cells = [16_u32, 16_u32];
    let source = [64_u32, 64_u32];
    let (chain, layout, _) = stage(&context, cells);
    let patterns = texels(source, 0xFEED);
    let texture = depth_texture(&context, source, 1);
    fill_depth(&context, &texture, source, &patterns);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let budget =
        TerrainHzbDepthBudget::for_layout_and_source(&layout, source, 1).expect("the fixture fits");

    let first = device_chain(
        &context,
        &chain,
        &view,
        &budget,
        &mut TerrainHzbDepthCounters::default(),
    );
    let second = device_chain(
        &context,
        &chain,
        &view,
        &budget,
        &mut TerrainHzbDepthCounters::default(),
    );
    assert_eq!(
        first.0, second.0,
        "two builds of one target are the same bytes"
    );
    // A build replaces level 0 and every reduction, so the second pass runs over
    // a chain that already held the answer: equality proves the reduction is a
    // function of its input, not of the buffer's history.
    assert_eq!(
        words_of(&first.0),
        reduce_with_twin(
            cells,
            &TerrainHzbDepthSampling::for_layout(&layout, source, 1)
                .expect("a legal mapping")
                .words(&patterns)
                .expect("one texel per cell")
        ),
        "the repeated build is still the host fold"
    );
    eprintln!(
        "[hzb-depth] determinism over {source:?} -> {cells:?}: {} chain bytes twice",
        first.0.len()
    );
}

// ---------------------------------------------------------------------------
// Evidence 4: the multisample resolve rule, on device
// ---------------------------------------------------------------------------

/// A depth-only multisample pipeline whose fragment shader chooses the depth.
fn depth_only_pipeline(
    context: &GpuContext,
    module: &wgpu::ShaderModule,
    vertex: &str,
    fragment: &str,
    samples: u32,
    compare: wgpu::CompareFunction,
) -> wgpu::RenderPipeline {
    context
        .device()
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("terrain_hzb_depth_msaa_fixture"),
            layout: None,
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vertex),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fragment),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                // Only the depth plane is written: the fixture measures the depth
                // target, so a colour target would be dead weight.
                targets: &[],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        })
}

#[test]
fn a_multisampled_target_resolves_to_the_nearest_sample_on_the_device() {
    let Some(context) = context() else {
        return;
    };
    // The fixture makes the samples of the single texel differ, which is the only
    // way to tell a per-sample read from a resolved one. A full-target triangle
    // writes 0.75 at every sample, then a triangle covering the lower-left half
    // writes 0.25 over the samples it covers. The backend's sample positions are
    // backend-defined, so the test does not assume two-and-two; it asserts the
    // *fold*: near = min over the samples present, far = max over them.
    //
    // The four hypotheses give four distinct answers, so the assertion is
    // decisive:
    //
    //   near = min, far = max   [0.25, 0.75]
    //   average resolve         [0.5,  0.5 ]
    //   sample 0 only           [0.25, 0.25] or [0.75, 0.75]
    //
    // Storing the nearest *and* the farthest is the rule that keeps the chain's
    // own invariant (a level's near is the minimum of its children and its far is
    // their maximum). Resolving to one value would under-report the far of a cell
    // that straddles an edge, and an under-reported far lets the cull rule discard
    // a cell whose geometry is partly in front of the occluder — a hole in the
    // frame rather than a missed optimisation.
    let module = context
        .device()
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("terrain_hzb_depth_msaa_fixture"),
            source: wgpu::ShaderSource::Wgsl(
                r#"
struct Out {
    @builtin(position) clip: vec4<f32>,
};

// Whole target.
@vertex
fn vs_full(@builtin(vertex_index) index: u32) -> Out {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
    return Out(vec4<f32>(corners[index], 0.0, 1.0));
}

// Lower-left half: the hypotenuse crosses the single texel diagonally, so it
// covers some samples and not others.
@vertex
fn vs_half(@builtin(vertex_index) index: u32) -> Out {
    var corners = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0));
    return Out(vec4<f32>(corners[index], 0.0, 1.0));
}

@fragment
fn fs_near() -> @builtin(frag_depth) f32 {
    return 0.25;
}

@fragment
fn fs_far() -> @builtin(frag_depth) f32 {
    return 0.75;
}
"#
                .into(),
            ),
        });
    // `Always` so neither draw can be rejected by the depth test: each one writes
    // exactly the samples it covers.
    let far = depth_only_pipeline(
        &context,
        &module,
        "vs_full",
        "fs_far",
        4,
        wgpu::CompareFunction::Always,
    );
    let near = depth_only_pipeline(
        &context,
        &module,
        "vs_half",
        "fs_near",
        4,
        wgpu::CompareFunction::Always,
    );

    let target = depth_texture(&context, [1, 1], 4);
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_hzb_depth_msaa_encoder"),
        });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain_hzb_depth_msaa_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&far);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(&near);
        pass.draw(0..3, 0..1);
    }
    context.queue().submit(core::iter::once(encoder.finish()));
    context.wait();

    let (chain, layout, _) = stage(&context, [1, 1]);
    let (bytes, sampling) = device_chain(
        &context,
        &chain,
        &view,
        &TerrainHzbDepthBudget::for_layout_and_source(&layout, [1, 1], 4)
            .expect("the fixture fits"),
        &mut TerrainHzbDepthCounters::default(),
    );
    assert_eq!(sampling.sample_count(), 4, "the target is multisampled");
    assert!(
        sampling.is_multisampled(),
        "four samples select the MSAA kernel"
    );
    // The budget's sample count is the superset the kernel steps over: a 2x2
    // block (clamped to the single texel) at four samples each.
    assert_eq!(
        sampling.total_samples(),
        16,
        "4 block steps x 4 depth samples is the sampled count"
    );

    let nearest = 0x3E80_0000_u32; // 0.25
    let average = 0x3F00_0000_u32; // 0.5
    let farthest = 0x3F40_0000_u32; // 0.75
    let level_zero = words_of(&bytes);
    assert_eq!(
        &level_zero[..2],
        &[nearest, farthest],
        "a texel holding nearer and farther samples folds to near = min and far = max"
    );
    assert_ne!(level_zero[0], average, "the near word is not an average");
    assert_ne!(level_zero[1], average, "the far word is not an average");
    assert_ne!(
        level_zero[1], nearest,
        "the far word is not the nearest sample"
    );

    // A single-sampled control holding the nearest depth: its chain is the MSAA
    // chain with every sample equal, so the near word must agree and the far word
    // must be the same value — the rule is "min for near, max for far", and with
    // one sample both are that sample.
    let single = depth_texture(&context, [1, 1], 1);
    fill_depth(&context, &single, [1, 1], &[nearest]);
    let single_view = single.create_view(&wgpu::TextureViewDescriptor::default());
    let (single_bytes, single_sampling) = device_chain(
        &context,
        &chain,
        &single_view,
        &TerrainHzbDepthBudget::for_layout_and_source(&layout, [1, 1], 1)
            .expect("the fixture fits"),
        &mut TerrainHzbDepthCounters::default(),
    );
    assert!(!single_sampling.is_multisampled());
    assert_eq!(
        words_of(&single_bytes),
        vec![nearest, nearest],
        "the single-sampled control folds to its one sample"
    );
    assert_eq!(
        level_zero[0],
        words_of(&single_bytes)[0],
        "the multisampled near word is the nearest sample, which the control reproduces"
    );

    // And a multisampled target whose samples are all equal produces exactly the
    // chain of a single-sampled target holding that value: the resolve rule changes
    // nothing when there is nothing to resolve, so the two sources are
    // interchangeable for the common "cleared, flat" region.
    let flat = 0x3F20_0000_u32; // 0.625
    let flat_msaa = depth_texture(&context, [1, 1], 4);
    let flat_view = flat_msaa.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_hzb_depth_flat_encoder"),
        });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("terrain_hzb_depth_flat_pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &flat_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(f32::from_bits(flat)),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
    }
    let flat_single = depth_texture(&context, [1, 1], 1);
    fill_depth(&context, &flat_single, [1, 1], &[flat]);
    let flat_single_view = flat_single.create_view(&wgpu::TextureViewDescriptor::default());
    context.queue().submit(core::iter::once(encoder.finish()));
    context.wait();
    let (flat_msaa_bytes, _) = device_chain(
        &context,
        &chain,
        &flat_view,
        &TerrainHzbDepthBudget::for_layout_and_source(&layout, [1, 1], 4)
            .expect("the fixture fits"),
        &mut TerrainHzbDepthCounters::default(),
    );
    let (flat_single_bytes, _) = device_chain(
        &context,
        &chain,
        &flat_single_view,
        &TerrainHzbDepthBudget::for_layout_and_source(&layout, [1, 1], 1)
            .expect("the fixture fits"),
        &mut TerrainHzbDepthCounters::default(),
    );
    assert_eq!(
        flat_msaa_bytes, flat_single_bytes,
        "four equal samples fold to the same chain as one sample of that value"
    );
    assert_eq!(
        words_of(&flat_msaa_bytes),
        vec![flat, flat],
        "the flat fixture really holds 0.625"
    );
    eprintln!(
        "[hzb-depth] MSAA 4x: per-sample [near {nearest:#010x}, far {farthest:#010x}] \
         (average {average:#010x} excluded); four equal samples == one sample at {flat:#010x}"
    );
}

// ---------------------------------------------------------------------------
// Evidence 5: fail-closed budgets, on device
// ---------------------------------------------------------------------------

#[test]
fn a_budget_one_short_refuses_before_any_gpu_write() {
    let Some(context) = context() else {
        return;
    };
    let cells = [8_u32, 8_u32];
    let source = [64_u32, 64_u32];
    let (chain, layout, _) = stage(&context, cells);
    let patterns = texels(cells, 0x5151);
    let texture = depth_texture(&context, source, 1);
    fill_depth(&context, &texture, source, &patterns);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    // Baseline: the host seed path owns the chain, so any device write would be
    // visible as a changed byte.
    let baseline = host_seed_chain(&context, &chain, &patterns);
    let exact =
        TerrainHzbDepthBudget::for_layout_and_source(&layout, source, 1).expect("the fixture fits");

    // Each field, one short. The four refusals must be the four distinct budget
    // errors: a budget that refused for the wrong reason would still be closed,
    // but it would mean the fields are not independent.
    let cases: [(&str, TerrainHzbDepthBudget, TerrainHzbDepthError); 4] = [
        (
            "preprocess bytes",
            TerrainHzbDepthBudget {
                max_preprocess_bytes: exact.max_preprocess_bytes - 1,
                ..exact
            },
            TerrainHzbDepthError::PreprocessBytesExceedBudget {
                required: exact.max_preprocess_bytes,
                limit: exact.max_preprocess_bytes - 1,
            },
        ),
        (
            "staging bytes",
            TerrainHzbDepthBudget {
                max_staging_bytes: exact.max_staging_bytes - 1,
                ..exact
            },
            TerrainHzbDepthError::StagingBytesExceedBudget {
                required: exact.max_staging_bytes,
                limit: exact.max_staging_bytes - 1,
            },
        ),
        (
            "dispatches",
            TerrainHzbDepthBudget {
                max_dispatches: exact.max_dispatches - 1,
                ..exact
            },
            TerrainHzbDepthError::DispatchCountExceedsBudget {
                required: exact.max_dispatches,
                limit: exact.max_dispatches - 1,
            },
        ),
        (
            "samples",
            TerrainHzbDepthBudget {
                max_samples: exact.max_samples - 1,
                ..exact
            },
            TerrainHzbDepthError::SampleCountExceedsBudget {
                required: exact.max_samples,
                limit: exact.max_samples - 1,
            },
        ),
    ];

    let mut counters = TerrainHzbDepthCounters::default();
    for (index, (what, budget, expected)) in cases.into_iter().enumerate() {
        let built = GpuTerrainHzbDepthPrepass::new(
            context.device(),
            context.queue(),
            &budget,
            &chain,
            &TerrainHzbDepthTarget::new(source, 1, &view),
            &mut counters,
        );
        assert_eq!(built.err(), Some(expected), "the {what} budget refuses");
        assert_eq!(
            counters.stages_refused,
            index as u64 + 1,
            "the {what} refusal is counted"
        );
        assert_eq!(counters.stages_built, 0, "no prepass was built");
        // Refusal happens before `create_buffer`, so nothing was written: the
        // chain still holds exactly the host seed bytes.
        let after = chain
            .readback(&context)
            .expect("the chain still reads back");
        assert_eq!(
            after.bytes, baseline,
            "the {what} refusal wrote nothing into the chain"
        );
    }

    // And the exact budget is admitted, so the refusals above are one byte short
    // rather than a stopped clock.
    let (bytes, _) = device_chain(&context, &chain, &view, &exact, &mut counters);
    assert_eq!(counters.stages_built, 1, "the exact budget builds");
    assert_ne!(
        bytes, baseline,
        "the device build over a coarser target changes level 0, so the parity of the \
         refusal checks above is not vacuous"
    );
    eprintln!(
        "[hzb-depth] budgets: preprocess {}, staging {}, dispatches {}, samples {} — each -1 refused",
        exact.max_preprocess_bytes, exact.max_staging_bytes, exact.max_dispatches, exact.max_samples
    );
}

// ---------------------------------------------------------------------------
// Evidence 6: a target that is not the sampled plane is refused
// ---------------------------------------------------------------------------

#[test]
fn a_target_that_is_not_the_sampled_plane_is_refused_on_the_device() {
    let Some(context) = context() else {
        return;
    };
    let cells = [8_u32, 8_u32];
    let (chain, layout, _) = stage(&context, cells);
    let budget = TerrainHzbDepthBudget::for_layout_and_source(&layout, [64, 64], 1)
        .expect("the fixture fits");
    let mut counters = TerrainHzbDepthCounters::default();

    // Wrong extent: the description says 64x64, the texture is 16x16.
    let small = depth_texture(&context, [16, 16], 1);
    let view = small.create_view(&wgpu::TextureViewDescriptor::default());
    let refused = GpuTerrainHzbDepthPrepass::new(
        context.device(),
        context.queue(),
        &budget,
        &chain,
        &TerrainHzbDepthTarget::new([64, 64], 1, &view),
        &mut counters,
    );
    assert_eq!(
        refused.err(),
        Some(TerrainHzbDepthError::TargetExtentMismatch {
            expected: [64, 64],
            actual: [16, 16],
        }),
        "the extent is checked against the real texture"
    );

    // Wrong sample count: the caller says 4, the texture is single-sampled.
    let plain = depth_texture(&context, [64, 64], 1);
    let view = plain.create_view(&wgpu::TextureViewDescriptor::default());
    let refused = GpuTerrainHzbDepthPrepass::new(
        context.device(),
        context.queue(),
        &budget,
        &chain,
        &TerrainHzbDepthTarget::new([64, 64], 4, &view),
        &mut counters,
    );
    assert_eq!(
        refused.err(),
        Some(TerrainHzbDepthError::TargetSampleMismatch {
            expected: 4,
            actual: 1,
        }),
        "the sample count is checked against the real texture"
    );

    // Not a depth texture at all.
    let colour = context.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("terrain_hzb_depth_fixture_colour"),
        size: wgpu::Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let view = colour.create_view(&wgpu::TextureViewDescriptor::default());
    let refused = GpuTerrainHzbDepthPrepass::new(
        context.device(),
        context.queue(),
        &budget,
        &chain,
        &TerrainHzbDepthTarget::new([64, 64], 1, &view),
        &mut counters,
    );
    assert_eq!(
        refused.err(),
        Some(TerrainHzbDepthError::TargetIsNotDepth),
        "a colour target has no depth plane to fold"
    );
    assert_eq!(counters.stages_built, 0, "no prepass was built");
    assert_eq!(counters.stages_refused, 3, "three refusals were counted");
    eprintln!(
        "[hzb-depth] target checks: extent, sample count and depth aspect all refuse before \
         allocation ({} refusals)",
        counters.stages_refused
    );
}

// ---------------------------------------------------------------------------
// Evidence 7: the render-graph target is a first-class source
// ---------------------------------------------------------------------------

#[test]
fn a_graph_depth_target_builds_the_same_chain_as_the_numeric_entry_point() {
    let Some(context) = context() else {
        return;
    };
    let cells = [8_u32, 8_u32];
    let (chain, layout, _) = stage(&context, cells);
    let patterns = texels(cells, 0x6A6A);
    let texture = depth_texture(&context, cells, 1);
    fill_depth(&context, &texture, cells, &patterns);
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let budget =
        TerrainHzbDepthBudget::for_layout_and_source(&layout, cells, 1).expect("the fixture fits");
    let (numeric, _) = device_chain(
        &context,
        &chain,
        &view,
        &budget,
        &mut TerrainHzbDepthCounters::default(),
    );

    // The same build, driven by the graph's depth-target description instead of
    // the numbers: the graph resolves the extent from its `SizeClass`, so the
    // prepass geometry cannot drift from the attachment the pass renders into.
    let target = prism_world_gpu::planet_terrain_render_graph::PlanetTerrainTarget {
        descriptor: prism_render_graph::TextureDesc::depth(
            prism_render_driver::TextureFormat::Depth32Float,
        )
        .with_size(prism_render_graph::SizeClass::absolute_2d(
            cells[0], cells[1],
        )),
        imported: prism_render_graph::ImportedTexture {
            texture: prism_render_driver::TextureId::from_parts(1, 1),
            default_view: prism_render_driver::TextureViewId::from_parts(1, 1),
            entry_state: prism_render_driver::TextureState::initial(),
            exit_state: prism_render_driver::TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        },
    };
    let mut counters = TerrainHzbDepthCounters::default();
    let prepass = GpuTerrainHzbDepthPrepass::for_graph_target(
        context.device(),
        context.queue(),
        &budget,
        &chain,
        &TerrainHzbDepthGraphTarget::new(
            &target,
            prism_render_driver::Extent3d {
                width: 1920,
                height: 1080,
                depth_or_array_layers: 1,
            },
            &view,
        ),
        &mut counters,
    )
    .expect("the graph target is admitted");
    assert_eq!(
        prepass.sampling().source(),
        cells,
        "the sampling follows the graph's absolute extent, not the swapchain"
    );
    let mut encoder = context
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("terrain_hzb_depth_graph_encoder"),
        });
    prepass.record_build_from_depth(&mut encoder, &chain);
    context.queue().submit(core::iter::once(encoder.finish()));
    context.wait();
    let graph = chain
        .readback(&context)
        .expect("the graph chain reads back")
        .bytes;
    assert_eq!(
        graph, numeric,
        "the graph-driven build is the numeric build byte for byte"
    );
    assert_eq!(counters.stages_built, 1, "one graph-driven prepass");
    eprintln!(
        "[hzb-depth] graph target {}x{}: {} chain bytes, identical to the numeric entry point",
        cells[0],
        cells[1],
        graph.len()
    );
}

// A compile-time guard: the fixtures must stay inside the documented cap, so a
// later widening of the cap cannot leave this file silently untested.
const _: () = assert!(TERRAIN_HZB_DEPTH_MAX_SOURCE >= 100);
