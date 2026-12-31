//! Null-driver tests for the water-surface render-graph lowering.
//!
//! These run without a GPU. They prove that the declared pass, its imported
//! resources, and the recorded command stream are exactly what the cache
//! reports, and that every malformed frame fails closed before the graph is
//! mutated. The physical-GPU twin lives in
//! `text/integration/water_render_graph_gpu.rs`.

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, DepthLoadOp, DeviceDescriptor, Extent3d, IndexFormat,
    Instance, LoadOp, Pass, RenderCommand, RenderPipelineId, RequestAdapterOptions, StoreOp,
    TextureFormat, TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance};
use prism_render_graph::{ImportedBuffer, ImportedTexture, RenderGraph, TextureDesc};
use prism_world_gpu::water_render_graph::{
    build_water_surface_render_graph, water_surface_command_count, WaterSurfaceDrawStage,
    WaterSurfaceFrame, WaterSurfaceGeometry, WaterSurfaceGraphError, WaterSurfaceGraphLimits,
    WaterSurfaceImportedBuffer, WaterSurfaceTarget, WaterSurfaceTargets,
    WATER_SURFACE_GRAPH_BIND_COMMANDS, WATER_SURFACE_GRAPH_PASS_NAME,
};
use prism_world_gpu::{
    WaterCellCoord, WaterCellSample, WaterSurfaceBudget, WaterSurfaceMesh, WaterSurfaceProfile,
    WaterSurfaceWorld, WATER_SURFACE_STRIP_BYTES, WATER_SURFACE_VERTEX_BYTES,
};

const EXTENT: Extent3d = Extent3d::new_2d(320, 200);
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

/// Vertex buffer identity: it must not collide with any other role.
const VERTEX_BUFFER: u32 = 10;
/// Index buffer identity.
const INDEX_BUFFER: u32 = 11;
/// Colour target identity.
const COLOR_TEXTURE: u32 = 20;
/// Depth target identity.
const DEPTH_TEXTURE: u32 = 21;

fn sample(x: i32, z: i32) -> WaterCellSample {
    WaterCellSample::new(WaterCellCoord::new(x, z), 4, 512, 0, 1_024, 0)
}

/// Two one-cell reaches, and optionally one pond cell: three strips total.
fn surface_world(with_pond: bool) -> WaterSurfaceWorld {
    let mut world = WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0)])
        .with_reach(vec![WaterCellCoord::new(1, 0)])
        .with_sample(sample(0, 0))
        .with_sample(sample(1, 0));
    if with_pond {
        world = world
            .with_pond(WaterCellCoord::new(0, 1))
            .with_sample(sample(0, 1));
    }
    world
}

fn mesh(with_pond: bool) -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(
        &surface_world(with_pond),
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("water surface mesh")
}

fn imported(index: u32, bytes: u64) -> WaterSurfaceImportedBuffer {
    WaterSurfaceImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn target(texture: u32, depth: bool) -> WaterSurfaceTarget {
    let format = if depth {
        TextureFormat::Depth32Float
    } else {
        TextureFormat::Rgba8Unorm
    };
    WaterSurfaceTarget {
        descriptor: if depth {
            TextureDesc::depth(format)
        } else {
            TextureDesc::color(format)
        },
        imported: ImportedTexture {
            texture: TextureId::from_parts(texture, 1),
            default_view: TextureViewId::from_parts(texture, 1),
            entry_state: TextureState::initial(),
            exit_state: TextureState::initial(),
            mip_levels: 1,
            array_layers: 1,
        },
    }
}

fn targets() -> WaterSurfaceTargets {
    WaterSurfaceTargets {
        color: target(COLOR_TEXTURE, false),
        depth: target(DEPTH_TEXTURE, true),
    }
}

fn stage() -> WaterSurfaceDrawStage {
    WaterSurfaceDrawStage {
        pipeline: PIPELINE,
        bind_group: BIND_GROUP,
    }
}

fn frame() -> WaterSurfaceFrame {
    WaterSurfaceFrame {
        view_projection: imported(0, 64),
        params: imported(1, 32),
    }
}

/// The geometry the caller would have uploaded for `mesh`.
fn geometry(mesh: &WaterSurfaceMesh) -> WaterSurfaceGeometry<'_> {
    WaterSurfaceGeometry {
        mesh,
        vertices: imported(VERTEX_BUFFER, vertex_bytes(mesh)),
        indices: imported(INDEX_BUFFER, index_bytes(mesh)),
    }
}

fn vertex_bytes(mesh: &WaterSurfaceMesh) -> u64 {
    u64::try_from(mesh.vertices().len()).expect("vertex count") * WATER_SURFACE_VERTEX_BYTES
}

fn index_bytes(mesh: &WaterSurfaceMesh) -> u64 {
    u64::try_from(mesh.indices().len()).expect("index count") * 4
}

fn null_device() -> NullDevice {
    let instance = NullInstance::new();
    let adapter = instance
        .request_adapter(&RequestAdapterOptions::default())
        .expect("null adapter");
    instance
        .create_device(&adapter, &DeviceDescriptor::default())
        .expect("null device")
        .0
}

fn build_with(
    mesh: &WaterSurfaceMesh,
    surface: WaterSurfaceGeometry<'_>,
    limits: WaterSurfaceGraphLimits,
) -> Result<RenderGraph, WaterSurfaceGraphError> {
    let _ = mesh;
    build_water_surface_render_graph(EXTENT, targets(), stage(), frame(), surface, limits)
}

fn build(
    mesh: &WaterSurfaceMesh,
    limits: WaterSurfaceGraphLimits,
) -> Result<RenderGraph, WaterSurfaceGraphError> {
    build_with(mesh, geometry(mesh), limits)
}

/// Erases the compiled graph so an `assert_eq!` can compare outcomes: a
/// `RenderGraph` is neither `Debug` nor `PartialEq`, and a test that only wants
/// the error should not have to pretend otherwise.
fn outcome(
    result: Result<RenderGraph, WaterSurfaceGraphError>,
) -> Result<(), WaterSurfaceGraphError> {
    result.map(|_| ())
}

/// A frame whose limits admit exactly one `mesh`.
fn exact_limits(mesh: &WaterSurfaceMesh) -> WaterSurfaceGraphLimits {
    WaterSurfaceGraphLimits {
        max_draws: u64::try_from(mesh.strips().len()).expect("strip count"),
        max_unique_buffers: WATER_SURFACE_GRAPH_BIND_COMMANDS,
        max_vertex_bytes: vertex_bytes(mesh),
        max_strip_bytes: u64::try_from(mesh.strips().len()).expect("strip count")
            * WATER_SURFACE_STRIP_BYTES,
    }
}

#[test]
fn an_empty_surface_yields_a_pass_free_graph() {
    let mesh = WaterSurfaceMesh::build(
        &WaterSurfaceWorld::new(),
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("empty mesh");
    assert!(
        mesh.strips().is_empty(),
        "no reach and no pond means no draw"
    );

    // Zero-length buffers are the honest description of an empty upload, and
    // they are admitted here precisely because nothing is drawn.
    let graph = build_with(
        &mesh,
        WaterSurfaceGeometry {
            mesh: &mesh,
            vertices: imported(VERTEX_BUFFER, 0),
            indices: imported(INDEX_BUFFER, 0),
        },
        WaterSurfaceGraphLimits::DEFAULT,
    )
    .expect("empty frame is legal");
    let recorded = graph.record(&null_device()).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
    assert!(recorded.commands().passes.is_empty());
}

#[test]
fn a_saturated_surface_records_the_strip_command_stream() {
    let mesh = mesh(true);
    assert_eq!(mesh.strips().len(), 3, "two reaches and one pond strip");
    let graph = build(&mesh, exact_limits(&mesh)).expect("graph declaration");
    let recorded = graph.record(&null_device()).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("expected a single raster pass");
    };
    assert_eq!(
        descriptor.label.as_deref(),
        Some(WATER_SURFACE_GRAPH_PASS_NAME)
    );

    let draws = u64::try_from(mesh.strips().len()).expect("strip count");
    assert_eq!(
        u64::try_from(commands.len()).expect("command count"),
        water_surface_command_count(draws),
        "the stream is four bindings plus one draw per strip"
    );

    assert!(matches!(&commands[0], RenderCommand::SetPipeline(id) if *id == PIPELINE));
    assert!(matches!(
        &commands[1],
        RenderCommand::SetBindGroup {
            index: 0,
            bind_group,
            dynamic_offsets,
        } if *bind_group == BIND_GROUP && dynamic_offsets.is_empty()
    ));
    assert!(matches!(
        &commands[2],
        RenderCommand::SetVertexBuffer {
            slot: 0,
            buffer,
            offset: 0,
            size,
        } if *buffer == BufferId::from_parts(VERTEX_BUFFER, 1)
            && *size == std::num::NonZeroU64::new(vertex_bytes(&mesh))
    ));
    assert!(matches!(
        &commands[3],
        RenderCommand::SetIndexBuffer(binding)
            if binding.buffer == BufferId::from_parts(INDEX_BUFFER, 1)
                && binding.format == IndexFormat::Uint32
                && binding.offset == 0
                && binding.size == std::num::NonZeroU64::new(index_bytes(&mesh))
    ));

    for (position, strip) in mesh.strips().iter().enumerate() {
        match &commands
            [usize::try_from(WATER_SURFACE_GRAPH_BIND_COMMANDS).expect("offset") + position]
        {
            RenderCommand::DrawIndexed {
                indices,
                base_vertex,
                instances,
            } => {
                assert_eq!(indices, &(strip.first_index..strip.end_index()));
                assert_eq!(*base_vertex, 0, "welded vertices need no base offset");
                assert_eq!(instances, &(0..1));
            }
            other => panic!("strip {position} must record one indexed draw, got {other:?}"),
        }
    }
}

#[test]
fn water_composes_without_clearing_colour_or_depth() {
    let mesh = mesh(true);
    let graph = build(&mesh, exact_limits(&mesh)).expect("graph declaration");
    let recorded = graph.record(&null_device()).expect("null recording");
    let Pass::Render { descriptor, .. } = &recorded.commands().passes[0] else {
        panic!("expected a single raster pass");
    };
    assert_eq!(descriptor.color_attachments.len(), 1);
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(
        color.load,
        LoadOp::Load,
        "water is an overlay: clearing here would black out every earlier pass"
    );
    assert_eq!(color.store, StoreOp::Store);
    let depth = descriptor
        .depth_stencil_attachment
        .as_ref()
        .expect("depth attachment");
    assert_eq!(
        depth.depth.expect("depth operations").load,
        DepthLoadOp::Load,
        "submerged terrain must keep occluding the water recorded above it"
    );
}

#[test]
fn every_strip_shares_one_vertex_and_one_index_binding() {
    let mesh = mesh(true);
    assert_eq!(mesh.strips().len(), 3);
    let graph = build(&mesh, exact_limits(&mesh)).expect("graph declaration");
    let recorded = graph.record(&null_device()).expect("null recording");
    let Pass::Render { commands, .. } = &recorded.commands().passes[0] else {
        panic!("expected a single raster pass");
    };
    let mut vertex_binds = 0;
    let mut index_binds = 0;
    for command in commands {
        match command {
            RenderCommand::SetVertexBuffer { .. } => vertex_binds += 1,
            RenderCommand::SetIndexBuffer(_) => index_binds += 1,
            _ => {}
        }
    }
    assert_eq!(
        vertex_binds, 1,
        "the welded lattice is one buffer for every strip"
    );
    assert_eq!(
        index_binds, 1,
        "strips cut one index buffer, so it binds once"
    );
    assert_eq!(
        u64::try_from(commands.len()).expect("command count"),
        WATER_SURFACE_GRAPH_BIND_COMMANDS + 3
    );
}

#[test]
fn aliased_buffers_and_textures_are_rejected() {
    let mesh = mesh(true);
    let limits = exact_limits(&mesh);

    let mut aliased = geometry(&mesh);
    aliased.indices = imported(VERTEX_BUFFER, index_bytes(&mesh));
    assert_eq!(
        outcome(build_with(&mesh, aliased, limits)),
        Err(WaterSurfaceGraphError::AliasedBuffer {
            resource: "water surface indices",
            other: "water surface vertices",
        })
    );

    // A uniform that reuses the vertex buffer is the same class of mistake: the
    // import cannot know which sub-range each role owns.
    let graph = build_water_surface_render_graph(
        EXTENT,
        targets(),
        stage(),
        WaterSurfaceFrame {
            view_projection: imported(VERTEX_BUFFER, 64),
            params: imported(1, 32),
        },
        geometry(&mesh),
        limits,
    );
    assert_eq!(
        outcome(graph),
        Err(WaterSurfaceGraphError::AliasedBuffer {
            resource: "water surface view-projection uniform",
            other: "water surface vertices",
        })
    );

    let mut aliased_targets = targets();
    aliased_targets.depth.imported.texture = aliased_targets.color.imported.texture;
    assert_eq!(
        outcome(build_water_surface_render_graph(
            EXTENT,
            aliased_targets,
            stage(),
            frame(),
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::AliasedTexture)
    );
}

#[test]
fn each_budget_dimension_rejects_one_unit_over() {
    let mesh = mesh(true);
    let exact = exact_limits(&mesh);
    build(&mesh, exact).expect("a frame exactly at every limit is admitted");

    let draws = exact.max_draws;
    assert_eq!(
        outcome(build(
            &mesh,
            WaterSurfaceGraphLimits {
                max_draws: draws - 1,
                ..exact
            }
        )),
        Err(WaterSurfaceGraphError::DrawBudgetExceeded {
            draws,
            limit: draws - 1,
        })
    );

    let buffers = exact.max_unique_buffers;
    assert_eq!(
        outcome(build(
            &mesh,
            WaterSurfaceGraphLimits {
                max_unique_buffers: buffers - 1,
                ..exact
            }
        )),
        Err(WaterSurfaceGraphError::UniqueBufferBudgetExceeded {
            buffers,
            limit: buffers - 1,
        })
    );

    let vertices = exact.max_vertex_bytes;
    assert_eq!(
        outcome(build(
            &mesh,
            WaterSurfaceGraphLimits {
                max_vertex_bytes: vertices - 1,
                ..exact
            }
        )),
        Err(WaterSurfaceGraphError::VertexBudgetExceeded {
            bytes: vertices,
            limit: vertices - 1,
        })
    );

    let strips = exact.max_strip_bytes;
    assert_eq!(
        outcome(build(
            &mesh,
            WaterSurfaceGraphLimits {
                max_strip_bytes: strips - 1,
                ..exact
            }
        )),
        Err(WaterSurfaceGraphError::StripBudgetExceeded {
            bytes: strips,
            limit: strips - 1,
        })
    );
}

#[test]
fn degenerate_budgets_admit_nothing() {
    let mesh = mesh(true);
    let exact = exact_limits(&mesh);
    let cases = [
        (
            WaterSurfaceGraphLimits {
                max_draws: 0,
                ..exact
            },
            WaterSurfaceGraphError::DegenerateDrawBudget { max_draws: 0 },
        ),
        (
            WaterSurfaceGraphLimits {
                max_unique_buffers: 0,
                ..exact
            },
            WaterSurfaceGraphError::DegenerateBufferBudget {
                max_unique_buffers: 0,
            },
        ),
        (
            WaterSurfaceGraphLimits {
                max_vertex_bytes: 0,
                ..exact
            },
            WaterSurfaceGraphError::DegenerateVertexBudget {
                max_vertex_bytes: 0,
            },
        ),
        (
            WaterSurfaceGraphLimits {
                max_strip_bytes: 0,
                ..exact
            },
            WaterSurfaceGraphError::DegenerateStripBudget { max_strip_bytes: 0 },
        ),
    ];
    for (limits, expected) in cases {
        assert_eq!(outcome(build(&mesh, limits)), Err(expected));
    }
}

#[test]
fn buffers_must_be_big_enough_aligned_and_present() {
    let mesh = mesh(true);
    let limits = exact_limits(&mesh);
    let vertices = vertex_bytes(&mesh);
    let indices = index_bytes(&mesh);

    let mut surface = geometry(&mesh);
    surface.vertices = imported(VERTEX_BUFFER, vertices + 1);
    assert_eq!(
        outcome(build_with(&mesh, surface, limits)),
        Err(WaterSurfaceGraphError::MisalignedVertexBuffer {
            bytes: vertices + 1,
        })
    );

    let mut surface = geometry(&mesh);
    surface.indices = imported(INDEX_BUFFER, indices + 2);
    assert_eq!(
        outcome(build_with(&mesh, surface, limits)),
        Err(WaterSurfaceGraphError::MisalignedIndexBuffer { bytes: indices + 2 })
    );

    let mut surface = geometry(&mesh);
    surface.vertices = imported(VERTEX_BUFFER, vertices - WATER_SURFACE_VERTEX_BYTES);
    assert_eq!(
        outcome(build_with(&mesh, surface, limits)),
        Err(WaterSurfaceGraphError::BufferSizeMismatch {
            resource: "water surface vertices",
            buffer_bytes: vertices - WATER_SURFACE_VERTEX_BYTES,
            required: vertices,
        })
    );

    let mut surface = geometry(&mesh);
    surface.indices = imported(INDEX_BUFFER, indices - 4);
    assert_eq!(
        outcome(build_with(&mesh, surface, limits)),
        Err(WaterSurfaceGraphError::BufferSizeMismatch {
            resource: "water surface indices",
            buffer_bytes: indices - 4,
            required: indices,
        })
    );

    let mut surface = geometry(&mesh);
    surface.vertices = imported(VERTEX_BUFFER, 0);
    assert_eq!(
        outcome(build_with(&mesh, surface, limits)),
        Err(WaterSurfaceGraphError::EmptyBuffer {
            resource: "water surface vertices",
        })
    );

    let mut surface = geometry(&mesh);
    surface.indices = imported(INDEX_BUFFER, 0);
    assert_eq!(
        outcome(build_with(&mesh, surface, limits)),
        Err(WaterSurfaceGraphError::EmptyBuffer {
            resource: "water surface indices",
        })
    );
}

#[test]
fn invalid_extents_targets_and_uniforms_are_rejected() {
    let mesh = mesh(true);
    let limits = exact_limits(&mesh);

    assert_eq!(
        outcome(build_water_surface_render_graph(
            Extent3d::new_2d(0, 200),
            targets(),
            stage(),
            frame(),
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::InvalidExtent {
            width: 0,
            height: 200,
            layers: 1,
        })
    );
    assert_eq!(
        outcome(build_water_surface_render_graph(
            Extent3d::new_2d(320, 0),
            targets(),
            stage(),
            frame(),
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::InvalidExtent {
            width: 320,
            height: 0,
            layers: 1,
        })
    );
    assert_eq!(
        outcome(build_water_surface_render_graph(
            Extent3d {
                width: 320,
                height: 200,
                depth_or_array_layers: 2
            },
            targets(),
            stage(),
            frame(),
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::InvalidExtent {
            width: 320,
            height: 200,
            layers: 2,
        })
    );

    let mut layered = targets();
    layered.depth.imported.mip_levels = 0;
    assert_eq!(
        outcome(build_water_surface_render_graph(
            EXTENT,
            layered,
            stage(),
            frame(),
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::InvalidTarget {
            resource: "water surface depth target",
        })
    );

    let mut layered = targets();
    layered.color.imported.array_layers = 2;
    assert_eq!(
        outcome(build_water_surface_render_graph(
            EXTENT,
            layered,
            stage(),
            frame(),
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::InvalidTarget {
            resource: "water surface colour target",
        })
    );

    assert_eq!(
        outcome(build_water_surface_render_graph(
            EXTENT,
            targets(),
            stage(),
            WaterSurfaceFrame {
                view_projection: imported(0, 0),
                params: imported(1, 32),
            },
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::EmptyBuffer {
            resource: "water surface view-projection uniform",
        })
    );

    assert_eq!(
        outcome(build_water_surface_render_graph(
            EXTENT,
            targets(),
            stage(),
            WaterSurfaceFrame {
                view_projection: imported(0, 64),
                params: imported(1, 0),
            },
            geometry(&mesh),
            limits,
        )),
        Err(WaterSurfaceGraphError::EmptyBuffer {
            resource: "water surface parameters uniform",
        })
    );
}

#[test]
fn command_count_prices_a_frame_without_building_one() {
    assert_eq!(
        water_surface_command_count(0),
        WATER_SURFACE_GRAPH_BIND_COMMANDS
    );
    assert_eq!(water_surface_command_count(1), 5);
    assert_eq!(water_surface_command_count(3), 7);
    assert_eq!(water_surface_command_count(u64::MAX), u64::MAX);
}
