//! Null-driver tests for the water-shading composite pass.
//!
//! These prove the parts of the pass a device cannot: that the command stream is
//! a constant four bindings plus one draw per strip, that the attachments are
//! loaded and never cleared, that the frame uniform's byte layout is the one the
//! shader documents, and that every budget and ABI refusal happens before the
//! graph is mutated. The physical-GPU twin lives in
//! `text/integration/water_shading_pass_gpu.rs`.

use prism_render_driver::{
    BindGroupId, BufferId, BufferState, DepthLoadOp, DeviceDescriptor, Extent3d, Instance, LoadOp,
    Pass, RenderCommand, RenderPipelineId, RequestAdapterOptions, StoreOp, TextureFormat,
    TextureId, TextureState, TextureViewId,
};
use prism_render_driver_null::{NullDevice, NullInstance};
use prism_render_graph::{ImportedBuffer, ImportedTexture, RenderGraph, TextureDesc};
use prism_world_gpu::{
    build_water_shading_render_graph, plan_water_shading_frame, water_shading_pass_command_count,
    WaterCellCoord, WaterCellSample, WaterShadingCellGrid, WaterShadingField,
    WaterShadingImportedBuffer, WaterShadingPassBudget, WaterShadingPassError,
    WaterShadingPassFrame, WaterShadingPassPlan, WaterShadingPassStage, WaterShadingPassStyle,
    WaterShadingPassTargets, WaterShadingPassUniform, WaterShadingSource, WaterShadingTarget,
    WaterShadingView, WaterSurfaceBudget, WaterSurfaceMesh, WaterSurfaceProfile, WaterSurfaceWorld,
    WATER_SHADING_DEFAULT_F0_Q16, WATER_SHADING_PASS_AMBIENT_Q16, WATER_SHADING_PASS_BASE_Q16,
    WATER_SHADING_PASS_BIND_COMMANDS, WATER_SHADING_PASS_DIFFUSE_Q16, WATER_SHADING_PASS_DRY_SLOT,
    WATER_SHADING_PASS_GRID_BYTES, WATER_SHADING_PASS_INDEX_BYTES, WATER_SHADING_PASS_NAME,
    WATER_SHADING_PASS_Q16_ONE, WATER_SHADING_PASS_RECORD_BYTES, WATER_SHADING_PASS_SKY_Q16,
    WATER_SHADING_PASS_UNIFORM_BYTES, WATER_SHADING_RECORD_BYTES, WATER_SURFACE_VERTEX_BYTES,
};

const EXTENT: Extent3d = Extent3d::new_2d(320, 200);

/// The fixture cell edge, in millimetres.
const CELL_MM: i32 = 1_000;

/// The water-surface index ABI is `u32`, so four bytes per index.
const INDEX_BYTES: u64 = 4;
const PIPELINE: RenderPipelineId = RenderPipelineId::from_parts(0, 1);
const BIND_GROUP: BindGroupId = BindGroupId::from_parts(0, 1);

/// Vertex buffer identity.
const VERTEX_BUFFER: u32 = 10;
/// Index buffer identity.
const INDEX_BUFFER: u32 = 11;
/// Shading record buffer identity.
const RECORD_BUFFER: u32 = 12;
/// Cell-grid buffer identity.
const GRID_BUFFER: u32 = 13;
/// Parameter uniform identity.
const PARAM_BUFFER: u32 = 14;
/// Colour target identity.
const COLOR_TEXTURE: u32 = 20;
/// Depth target identity.
const DEPTH_TEXTURE: u32 = 21;

fn sample(x: i32, z: i32, elevation: i32) -> WaterCellSample {
    WaterCellSample::new(WaterCellCoord::new(x, z), elevation, 512, 0, 1_024, 0)
}

/// Two two-cell reaches plus one isolated pond: five cells, three strips.
fn world() -> WaterSurfaceWorld {
    WaterSurfaceWorld::new()
        .with_reach(vec![WaterCellCoord::new(0, 0), WaterCellCoord::new(1, 0)])
        .with_reach(vec![WaterCellCoord::new(0, 1), WaterCellCoord::new(1, 1)])
        .with_pond(WaterCellCoord::new(4, 4))
        .with_sample(sample(0, 0, 0))
        .with_sample(sample(1, 0, 1))
        .with_sample(sample(0, 1, 1))
        .with_sample(sample(1, 1, 2))
        .with_sample(sample(4, 4, 0))
}

fn mesh_of(world: &WaterSurfaceWorld) -> WaterSurfaceMesh {
    WaterSurfaceMesh::build(
        world,
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain")
}

fn mesh() -> WaterSurfaceMesh {
    mesh_of(&world())
}

fn field_of(mesh: &WaterSurfaceMesh, view: WaterShadingView) -> WaterShadingField {
    WaterShadingField::build(
        mesh,
        CELL_MM,
        view,
        WATER_SHADING_DEFAULT_F0_Q16,
        &prism_world_gpu::WaterShadingBudget::unlimited(),
    )
    .expect("the fixture is inside every admitted domain")
}

fn imported(index: u32, bytes: u64) -> WaterShadingImportedBuffer {
    WaterShadingImportedBuffer {
        imported: ImportedBuffer {
            buffer: BufferId::from_parts(index, 1),
            entry_state: BufferState::initial(),
        },
        bytes,
    }
}

fn target(texture: u32, depth: bool) -> WaterShadingTarget {
    WaterShadingTarget {
        descriptor: if depth {
            TextureDesc::depth(TextureFormat::Depth32Float)
        } else {
            TextureDesc::color(TextureFormat::Rgba8Unorm)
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

fn targets() -> WaterShadingPassTargets {
    WaterShadingPassTargets {
        color: target(COLOR_TEXTURE, false),
        depth: target(DEPTH_TEXTURE, true),
    }
}

fn stage() -> WaterShadingPassStage {
    WaterShadingPassStage {
        pipeline: PIPELINE,
        bind_group: BIND_GROUP,
    }
}

fn frame() -> WaterShadingPassFrame {
    WaterShadingPassFrame {
        uniforms: imported(PARAM_BUFFER, WATER_SHADING_PASS_UNIFORM_BYTES),
    }
}

/// The identity view-projection: the uniform tests only care about the lanes
/// after it.
const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn uniform(grid: &WaterShadingCellGrid, records: u32) -> WaterShadingPassUniform {
    WaterShadingPassUniform::try_new(
        IDENTITY,
        WaterShadingPassStyle::DEFAULT,
        u32::try_from(CELL_MM).expect("cell size"),
        grid,
        records,
    )
    .expect("the fixture uniform is in domain")
}

fn vertex_bytes(mesh: &WaterSurfaceMesh) -> u64 {
    u64::try_from(mesh.vertices().len()).expect("vertex count") * WATER_SURFACE_VERTEX_BYTES
}

fn index_bytes(mesh: &WaterSurfaceMesh) -> u64 {
    u64::try_from(mesh.indices().len()).expect("index count") * INDEX_BYTES
}

fn record_bytes(field: &WaterShadingField) -> u64 {
    u64::try_from(field.attributes().len()).expect("record count")
        * u64::try_from(WATER_SHADING_RECORD_BYTES).expect("record bytes")
}

fn source<'a>(
    mesh: &'a WaterSurfaceMesh,
    field: &'a WaterShadingField,
    grid: &'a WaterShadingCellGrid,
) -> WaterShadingSource<'a> {
    WaterShadingSource {
        field,
        grid,
        mesh,
        vertices: imported(VERTEX_BUFFER, vertex_bytes(mesh)),
        indices: imported(INDEX_BUFFER, index_bytes(mesh)),
        records: imported(RECORD_BUFFER, record_bytes(field)),
        grid_buffer: imported(GRID_BUFFER, grid.bytes()),
    }
}

fn build(
    mesh: &WaterSurfaceMesh,
    field: &WaterShadingField,
    grid: &WaterShadingCellGrid,
    budget: WaterShadingPassBudget,
) -> Result<RenderGraph, WaterShadingPassError> {
    build_water_shading_render_graph(
        EXTENT,
        targets(),
        stage(),
        frame(),
        source(mesh, field, grid),
        budget,
    )
}

/// Erases the compiled graph so an `assert_eq!` can compare outcomes: a
/// `RenderGraph` is neither `Debug` nor `PartialEq`.
fn outcome(
    result: Result<RenderGraph, WaterShadingPassError>,
) -> Result<(), WaterShadingPassError> {
    result.map(|_| ())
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

#[test]
fn the_command_stream_is_four_bindings_and_one_draw_per_strip() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let graph = build(&mesh, &field, &grid, WaterShadingPassBudget::unlimited())
        .expect("graph declaration");
    let recorded = graph.record(&null_device()).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 1);
    let Pass::Render {
        descriptor,
        commands,
    } = &recorded.commands().passes[0]
    else {
        panic!("expected a single raster pass");
    };
    assert_eq!(descriptor.label.as_deref(), Some(WATER_SHADING_PASS_NAME));

    let draws = u64::try_from(mesh.strips().len()).expect("strip count");
    assert_eq!(draws, 3, "two reaches and one pond strip");
    assert_eq!(
        u64::try_from(commands.len()).expect("command count"),
        water_shading_pass_command_count(draws),
        "the stream is four bindings plus one draw per strip"
    );
    assert_eq!(
        u64::try_from(commands.len()).expect("command count"),
        WATER_SHADING_PASS_BIND_COMMANDS + draws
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
    for (position, strip) in mesh.strips().iter().enumerate() {
        match &commands
            [usize::try_from(WATER_SHADING_PASS_BIND_COMMANDS).expect("offset") + position]
        {
            RenderCommand::DrawIndexed {
                indices,
                base_vertex,
                instances,
            } => {
                assert_eq!(indices, &(strip.first_index..strip.end_index()));
                assert_eq!(*base_vertex, 0, "welded vertices need no base offset");
                assert_eq!(instances, &(0..1), "one instance per strip");
            }
            other => panic!("strip {position} must record one indexed draw, got {other:?}"),
        }
    }
}

#[test]
fn the_command_stream_does_not_depend_on_the_shading_values() {
    let mesh = mesh();
    let flat = field_of(&mesh, WaterShadingView::UP);
    // A different view direction changes every record's cosine and Fresnel, and
    // the sloped fixture changes the normals too: none of that may move a draw.
    let oblique = field_of(
        &mesh,
        WaterShadingView::from_mm([1, 1, 0]).expect("oblique view"),
    );
    let flat_grid = WaterShadingCellGrid::build(&flat).expect("grid");
    let oblique_grid = WaterShadingCellGrid::build(&oblique).expect("grid");
    assert_ne!(
        flat.attributes_bytes(),
        oblique.attributes_bytes(),
        "the two fixtures really do carry different shading records"
    );

    let first = build(
        &mesh,
        &flat,
        &flat_grid,
        WaterShadingPassBudget::unlimited(),
    )
    .expect("graph declaration")
    .record(&null_device())
    .expect("null recording");
    let second = build(
        &mesh,
        &oblique,
        &oblique_grid,
        WaterShadingPassBudget::unlimited(),
    )
    .expect("graph declaration")
    .record(&null_device())
    .expect("null recording");

    let Pass::Render {
        commands: first, ..
    } = &first.commands().passes[0]
    else {
        panic!("expected a raster pass");
    };
    let Pass::Render {
        commands: second, ..
    } = &second.commands().passes[0]
    else {
        panic!("expected a raster pass");
    };
    assert_eq!(
        first.len(),
        second.len(),
        "one draw per strip regardless of what the records say"
    );
    for (left, right) in first.iter().zip(second.iter()) {
        match (left, right) {
            (
                RenderCommand::DrawIndexed {
                    indices: a_indices,
                    base_vertex: a_base,
                    instances: a_instances,
                },
                RenderCommand::DrawIndexed {
                    indices: b_indices,
                    base_vertex: b_base,
                    instances: b_instances,
                },
            ) => {
                assert_eq!(a_indices, b_indices);
                assert_eq!(a_base, b_base);
                assert_eq!(a_instances, b_instances);
            }
            (RenderCommand::SetPipeline(a), RenderCommand::SetPipeline(b)) => assert_eq!(a, b),
            (RenderCommand::SetVertexBuffer { .. }, RenderCommand::SetVertexBuffer { .. })
            | (RenderCommand::SetIndexBuffer(_), RenderCommand::SetIndexBuffer(_))
            | (RenderCommand::SetBindGroup { .. }, RenderCommand::SetBindGroup { .. }) => {}
            _ => panic!("the two frames must record the same shape"),
        }
    }
}

#[test]
fn shading_composes_without_clearing_colour_or_depth() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let recorded = build(&mesh, &field, &grid, WaterShadingPassBudget::unlimited())
        .expect("graph declaration")
        .record(&null_device())
        .expect("null recording");
    let Pass::Render { descriptor, .. } = &recorded.commands().passes[0] else {
        panic!("expected a raster pass");
    };
    assert_eq!(descriptor.color_attachments.len(), 1);
    let color = descriptor.color_attachments[0]
        .as_ref()
        .expect("colour attachment");
    assert_eq!(
        color.load,
        LoadOp::Load,
        "shading is an overlay: clearing would erase the earlier water/terrain pass"
    );
    assert_eq!(color.store, StoreOp::Store);
    let depth = descriptor
        .depth_stencil_attachment
        .as_ref()
        .expect("depth attachment");
    assert_eq!(
        depth.depth.expect("depth operations").load,
        DepthLoadOp::Load,
        "terrain recorded earlier must keep occluding the water above it"
    );
}

#[test]
fn an_empty_field_or_an_empty_strip_list_yields_a_pass_free_graph() {
    let empty_mesh = WaterSurfaceMesh::build(
        &WaterSurfaceWorld::new(),
        &WaterSurfaceProfile::baseline(),
        &WaterSurfaceBudget::unlimited(),
    )
    .expect("empty mesh");
    let empty_field = field_of(&empty_mesh, WaterShadingView::UP);
    let empty_grid = WaterShadingCellGrid::build(&empty_field).expect("empty grid");
    assert!(empty_field.attributes().is_empty());
    assert!(empty_mesh.strips().is_empty());

    // Zero-length buffers are the honest description of an empty upload, and they
    // are admitted precisely because nothing is drawn.
    let graph = build_water_shading_render_graph(
        EXTENT,
        targets(),
        stage(),
        WaterShadingPassFrame {
            uniforms: imported(PARAM_BUFFER, WATER_SHADING_PASS_UNIFORM_BYTES),
        },
        WaterShadingSource {
            field: &empty_field,
            grid: &empty_grid,
            mesh: &empty_mesh,
            vertices: imported(VERTEX_BUFFER, 0),
            indices: imported(INDEX_BUFFER, 0),
            records: imported(RECORD_BUFFER, 0),
            grid_buffer: imported(GRID_BUFFER, 0),
        },
        WaterShadingPassBudget::unlimited(),
    )
    .expect("an empty frame is legal");
    let recorded = graph.record(&null_device()).expect("null recording");
    assert_eq!(recorded.plan().pass_count(), 0);
    assert!(recorded.commands().passes.is_empty());
    assert_eq!(
        plan_water_shading_frame(
            &WaterShadingSource {
                field: &empty_field,
                grid: &empty_grid,
                mesh: &empty_mesh,
                vertices: imported(VERTEX_BUFFER, 0),
                indices: imported(INDEX_BUFFER, 0),
                records: imported(RECORD_BUFFER, 0),
                grid_buffer: imported(GRID_BUFFER, 0),
            },
            &WaterShadingPassFrame {
                uniforms: imported(PARAM_BUFFER, WATER_SHADING_PASS_UNIFORM_BYTES),
            },
            WaterShadingPassBudget::unlimited(),
        )
        .expect("an empty frame plans to zero"),
        WaterShadingPassPlan {
            records: 0,
            vertices: 0,
            draws: 0,
            bytes: 0,
        }
    );
}

#[test]
fn every_buffer_role_is_imported_once() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let graph = build(&mesh, &field, &grid, WaterShadingPassBudget::unlimited())
        .expect("graph declaration");
    // Two textures plus five buffers: vertices, indices, records, grid, params.
    assert_eq!(graph.imported_resource_count(), 7);
    for index in [
        VERTEX_BUFFER,
        INDEX_BUFFER,
        RECORD_BUFFER,
        GRID_BUFFER,
        PARAM_BUFFER,
    ] {
        assert!(
            graph.has_imported_buffer(BufferId::from_parts(index, 1)),
            "buffer {index} must be imported exactly once"
        );
    }

    // The frame binds each buffer once even though every strip draws: dedup is by
    // buffer identity, not by draw.
    let recorded = graph.record(&null_device()).expect("null recording");
    let Pass::Render { commands, .. } = &recorded.commands().passes[0] else {
        panic!("expected a raster pass");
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
    assert_eq!(vertex_binds, 1, "the welded lattice binds once");
    assert_eq!(index_binds, 1, "strips cut one index buffer");
}

#[test]
fn the_uniform_lane_layout_is_the_documented_one() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let uniform =
        WaterShadingPassUniform::try_new(IDENTITY, WaterShadingPassStyle::DEFAULT, 1_000, &grid, 7)
            .expect("uniform");
    assert_eq!(
        uniform.grid,
        [
            grid.origin()[0],
            grid.origin()[1],
            grid.width() as i32,
            grid.height() as i32
        ],
        "the grid lane is the shading grid, not a caller-supplied rectangle"
    );
    let bytes = uniform.to_bytes();
    assert_eq!(
        bytes.len(),
        usize::try_from(WATER_SHADING_PASS_UNIFORM_BYTES).expect("uniform bytes")
    );
    let lane = |offset: usize| -> u32 {
        u32::from_le_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    };
    // View-projection first: 16 lanes of f32, row major, one row per lane group.
    assert_eq!(
        lane(0),
        1.0f32.to_bits(),
        "row 0, column 0 is the fixture 1.0"
    );
    assert_eq!(lane(4 * 4), 0.0f32.to_bits());
    // Then base rgb with ambient in w, sky rgb with diffuse in w.
    for (channel, expected) in WATER_SHADING_PASS_BASE_Q16.iter().enumerate() {
        assert_eq!(lane(64 + 4 * channel), *expected, "base channel {channel}");
    }
    assert_eq!(lane(76), WATER_SHADING_PASS_AMBIENT_Q16);
    for (channel, expected) in WATER_SHADING_PASS_SKY_Q16.iter().enumerate() {
        assert_eq!(lane(80 + 4 * channel), *expected, "sky channel {channel}");
    }
    assert_eq!(lane(92), WATER_SHADING_PASS_DIFFUSE_Q16);
    // Grid lane, then meta.
    assert_eq!(lane(96), uniform.grid[0] as u32);
    assert_eq!(lane(100), uniform.grid[1] as u32);
    assert_eq!(lane(104), uniform.grid[2] as u32);
    assert_eq!(lane(108), uniform.grid[3] as u32);
    assert_eq!(lane(112), 1_000, "cell size in millimetres");
    assert_eq!(lane(116), 7, "record count");
    assert_eq!(lane(120), 1, "ABI version");
    assert_eq!(lane(124), 0, "reserved lane stays zero");
}

#[test]
fn the_grid_biases_wet_cells_and_leaves_dry_ones_zero() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    // The fixture spans x 0..=4 and z 0..=4, so the bounding box is 5x5 even
    // though only five of its cells hold water.
    assert_eq!(grid.origin(), [0, 0]);
    assert_eq!(grid.width(), 5);
    assert_eq!(grid.height(), 5);
    assert_eq!(grid.cells(), 25);
    assert_eq!(
        u64::from(grid.cells()) * WATER_SHADING_PASS_GRID_BYTES,
        grid.bytes()
    );
    for (index, cell) in field.cells().iter().enumerate() {
        assert_eq!(
            grid.slot(cell.x, cell.z),
            u32::try_from(index + 1).expect("slot"),
            "the record index is stored biased so zero can mean dry"
        );
        assert_eq!(
            grid.record_index(cell.x, cell.z),
            u32::try_from(index).ok(),
            "and reads back as the record index"
        );
    }
    // Cell (2, 2) is inside the bounding box but holds no water.
    assert_eq!(grid.slot(2, 2), WATER_SHADING_PASS_DRY_SLOT);
    assert!(grid.record_index(2, 2).is_none());
    // Outside the box is dry rather than out of bounds.
    assert_eq!(grid.slot(-1, 0), WATER_SHADING_PASS_DRY_SLOT);
    assert_eq!(grid.slot(0, 5), WATER_SHADING_PASS_DRY_SLOT);
    // The wire form is the slot table, little endian, one word per slot.
    let wire = grid.to_bytes();
    assert_eq!(
        wire.len(),
        usize::try_from(grid.bytes()).expect("grid bytes")
    );
    let first = u32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]);
    assert_eq!(
        first,
        grid.slot(0, 0),
        "slot zero of the wire form is slot zero of the grid"
    );
}

#[test]
fn the_plan_is_the_closed_form_of_the_frame() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let source = source(&mesh, &field, &grid);
    let plan = plan_water_shading_frame(&source, &frame(), WaterShadingPassBudget::unlimited())
        .expect("the fixture is in budget");
    let records = u64::try_from(field.attributes().len()).expect("records");
    let vertices = u64::try_from(mesh.vertices().len()).expect("vertices");
    let draws = u64::try_from(mesh.strips().len()).expect("draws");
    assert_eq!(plan.records, records);
    assert_eq!(plan.vertices, vertices);
    assert_eq!(plan.draws, draws);
    assert_eq!(
        plan.bytes,
        records * WATER_SHADING_PASS_RECORD_BYTES
            + vertices * WATER_SURFACE_VERTEX_BYTES
            + u64::try_from(mesh.indices().len()).expect("indices")
                * WATER_SHADING_PASS_INDEX_BYTES
            + u64::from(grid.cells()) * WATER_SHADING_PASS_GRID_BYTES
            + WATER_SHADING_PASS_UNIFORM_BYTES,
        "the price is every byte the frame binds, allocated once"
    );
    // The graph builder admits the same plan, so the two entry points agree.
    let graph = build(&mesh, &field, &grid, WaterShadingPassBudget::unlimited())
        .expect("graph declaration");
    assert_eq!(
        graph
            .record(&null_device())
            .expect("recording")
            .plan()
            .pass_count(),
        1
    );
}

#[test]
fn each_budget_dimension_refuses_one_unit_short_and_admits_exactly_at_the_limit() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let source = source(&mesh, &field, &grid);
    let plan = plan_water_shading_frame(&source, &frame(), WaterShadingPassBudget::unlimited())
        .expect("the fixture is in budget");

    let exact =
        WaterShadingPassBudget::try_new(plan.records, plan.vertices, plan.bytes, plan.draws)
            .expect("non-zero ceilings");
    assert_eq!(
        plan_water_shading_frame(&source, &frame(), exact),
        Ok(plan),
        "exactly at the limit is admitted"
    );

    let short = [
        (
            WaterShadingPassBudget::try_new(plan.records - 1, u64::MAX, u64::MAX, u64::MAX)
                .expect("ceilings"),
            WaterShadingPassError::RecordBudgetExceeded {
                records: plan.records,
                limit: plan.records - 1,
            },
        ),
        (
            WaterShadingPassBudget::try_new(u64::MAX, plan.vertices - 1, u64::MAX, u64::MAX)
                .expect("ceilings"),
            WaterShadingPassError::VertexBudgetExceeded {
                vertices: plan.vertices,
                limit: plan.vertices - 1,
            },
        ),
        (
            WaterShadingPassBudget::try_new(u64::MAX, u64::MAX, plan.bytes - 1, u64::MAX)
                .expect("ceilings"),
            WaterShadingPassError::ByteBudgetExceeded {
                bytes: plan.bytes,
                limit: plan.bytes - 1,
            },
        ),
        (
            WaterShadingPassBudget::try_new(u64::MAX, u64::MAX, u64::MAX, plan.draws - 1)
                .expect("ceilings"),
            WaterShadingPassError::DrawBudgetExceeded {
                draws: plan.draws,
                limit: plan.draws - 1,
            },
        ),
    ];
    for (budget, expected) in short {
        assert_eq!(
            plan_water_shading_frame(&source, &frame(), budget),
            Err(expected.clone()),
            "{expected:?} must be refused by the planner"
        );
        assert_eq!(
            outcome(build(&mesh, &field, &grid, budget)),
            Err(expected),
            "and by the graph builder, before the first buffer was declared"
        );
    }
}

#[test]
fn a_zero_ceiling_budget_is_refused_rather_than_drawing_nothing() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    assert_eq!(
        outcome(build(&mesh, &field, &grid, WaterShadingPassBudget::ZERO)),
        Err(WaterShadingPassError::DegenerateBudget {
            dimension: "max_records"
        })
    );
    assert_eq!(
        WaterShadingPassBudget::try_new(1, 0, 1, 1),
        Err(WaterShadingPassError::DegenerateBudget {
            dimension: "max_vertices"
        })
    );
    assert_eq!(
        WaterShadingPassBudget::try_new(1, 1, 0, 1),
        Err(WaterShadingPassError::DegenerateBudget {
            dimension: "max_bytes"
        })
    );
    assert_eq!(
        WaterShadingPassBudget::try_new(1, 1, 1, 0),
        Err(WaterShadingPassError::DegenerateBudget {
            dimension: "max_draws"
        })
    );
}

#[test]
fn the_record_buffer_must_be_a_whole_number_of_records() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let mut ragged = source(&mesh, &field, &grid);
    ragged.records = imported(RECORD_BUFFER, record_bytes(&field) + 4);
    assert_eq!(
        outcome(build_water_shading_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            ragged,
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::MisalignedRecordBuffer {
            bytes: record_bytes(&field) + 4
        })
    );

    // A short record buffer is a different refusal: it cannot hold what the field
    // uploaded.
    let mut stale = source(&mesh, &field, &grid);
    stale.records = imported(
        RECORD_BUFFER,
        record_bytes(&field) - WATER_SHADING_PASS_RECORD_BYTES,
    );
    assert_eq!(
        outcome(build_water_shading_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            stale,
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::BufferSizeMismatch {
            resource: "water shading records",
            buffer_bytes: record_bytes(&field) - WATER_SHADING_PASS_RECORD_BYTES,
            required: record_bytes(&field),
        })
    );
}

#[test]
fn aliased_buffer_roles_and_aliased_targets_are_refused() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");

    let mut aliased = source(&mesh, &field, &grid);
    aliased.grid_buffer = aliased.records;
    assert_eq!(
        outcome(build_water_shading_render_graph(
            EXTENT,
            targets(),
            stage(),
            frame(),
            aliased,
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::AliasedBuffer {
            resource: "water shading grid",
            other: "water shading records",
        })
    );

    let mut aliased_targets = targets();
    aliased_targets.depth.imported.texture = aliased_targets.color.imported.texture;
    assert_eq!(
        outcome(build_water_shading_render_graph(
            EXTENT,
            aliased_targets,
            stage(),
            frame(),
            source(&mesh, &field, &grid),
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::AliasedTexture)
    );

    let mut swapped = targets();
    swapped.color = target(COLOR_TEXTURE, true);
    swapped.color.descriptor.usage = TextureDesc::depth(TextureFormat::Depth32Float).usage;
    assert_eq!(
        outcome(build_water_shading_render_graph(
            EXTENT,
            swapped,
            stage(),
            frame(),
            source(&mesh, &field, &grid),
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::InvalidTarget {
            resource: "water shading colour target"
        })
    );
}

#[test]
fn a_style_outside_the_documented_domain_is_refused() {
    let over = WaterShadingPassStyle {
        base_q16: [WATER_SHADING_PASS_Q16_ONE as u32 + 1, 0, 0],
        ..WaterShadingPassStyle::DEFAULT
    };
    assert_eq!(
        over.validate(),
        Err(WaterShadingPassError::ColourOutOfDomain {
            channel: "base",
            value: WATER_SHADING_PASS_Q16_ONE as u32 + 1
        })
    );
    let dim = WaterShadingPassStyle {
        ambient_q16: WATER_SHADING_PASS_Q16_ONE as u32 - 1,
        diffuse_q16: 2,
        ..WaterShadingPassStyle::DEFAULT
    };
    assert_eq!(
        dim.validate(),
        Err(WaterShadingPassError::LightOutOfDomain {
            ambient: WATER_SHADING_PASS_Q16_ONE as u32 - 1,
            diffuse: 2
        }),
        "ambient plus diffuse above one could push the light term past the clamp"
    );
    assert_eq!(WaterShadingPassStyle::DEFAULT.validate(), Ok(()));
}

#[test]
fn the_uniform_refuses_a_cell_size_outside_the_shading_abi() {
    let empty = WaterShadingCellGrid::empty();
    for cell_mm in [0, 15, 17, 4_097] {
        assert_eq!(
            WaterShadingPassUniform::try_new(
                IDENTITY,
                WaterShadingPassStyle::DEFAULT,
                cell_mm,
                &empty,
                1,
            ),
            Err(WaterShadingPassError::CellSizeOutOfDomain { cell_mm }),
            "the shader divides by the cell size, so an odd or zero size is refused"
        );
    }
    assert!(WaterShadingPassUniform::try_new(
        IDENTITY,
        WaterShadingPassStyle::DEFAULT,
        16,
        &empty,
        0,
    )
    .is_ok());
}

#[test]
fn a_frame_without_a_colour_target_is_refused() {
    let mesh = mesh();
    let field = field_of(&mesh, WaterShadingView::UP);
    let grid = WaterShadingCellGrid::build(&field).expect("grid");
    let mut broken = targets();
    broken.color.descriptor.mip_level_count = 0;
    assert_eq!(
        outcome(build_water_shading_render_graph(
            EXTENT,
            broken,
            stage(),
            frame(),
            source(&mesh, &field, &grid),
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::InvalidTarget {
            resource: "water shading colour target"
        })
    );
    assert_eq!(
        outcome(build_water_shading_render_graph(
            Extent3d::new_2d(0, 200),
            targets(),
            stage(),
            frame(),
            source(&mesh, &field, &grid),
            WaterShadingPassBudget::unlimited(),
        )),
        Err(WaterShadingPassError::InvalidExtent {
            width: 0,
            height: 200,
            layers: 1
        })
    );
    assert_eq!(
        uniform(&grid, 5).meta[0],
        u32::try_from(CELL_MM).expect("cell size"),
        "the fixture uploads the mesh's own cell size"
    );
}
