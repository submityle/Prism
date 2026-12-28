//! Real-device verification of the resident cloth topology rebuild.
//!
//! Every test acquires a headless device with `GpuContext::try_headless()` and
//! skips cleanly when no adapter is available, so the suite is a no-op rather
//! than a failure off a real `GPU`.
//!
//! Three properties are pinned here, and each of them is a property the earlier
//! draft of this module only *claimed*:
//!
//! * **Parity.** `ClothTopologyResident::record` must produce the byte-for-byte
//!   same generation as its host twin [`cpu_rebuild_topology`]: the same counter
//!   block, the same dense particle and constraint tables, and the same forward
//!   maps. Every value either side moves is an integer or a copied float, so the
//!   comparison is exact — no tolerance anywhere.
//! * **No silent growth loss.** The rebuild visits each table over its *table*
//!   capacity, not the authored capacity, so a generation that grew past the
//!   authored vertex count keeps its own duplicates on the next pass. The
//!   scripted split chain walks a nine-particle patch past the authored
//!   capacity of sixteen and checks every single generation.
//! * **Fail-closed mutation.** A rebuild the device cannot honour — a split of a
//!   particle an earlier rebuild deleted, an appended constraint onto such a
//!   particle, a table that would overflow, a tear-flag buffer that does not
//!   cover the live edges — publishes nothing. The tables stay byte-identical,
//!   the reason is recorded in the counters, and the epoch still advances
//!   because the host did record the attempt.
//!
//! No host round-trip is allowed on the mutation path itself, so the suites
//! assert `sync_count()` at zero across every rebuild and only expect it to move
//! once a snapshot is taken for verification.

use glam::Vec3;
use prism_physics_gpu::buffer;
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::{
    cpu_rebuild_topology, split_endpoint, ClothTopologyResident, RejectReason, TopologyAppend,
    TopologyCounts, TopologyEdge, TopologyError, TopologyInput, TopologyPlan, TopologySnapshot,
    TopologySplit, TopologyVertex,
};
use wgpu::Buffer;

/// Grid columns of the fixture patch.
const COLS: u32 = 3;
/// Grid rows of the fixture patch.
const ROWS: u32 = 3;
/// Particles in the fixture patch.
const VERTEX_COUNT: usize = (COLS * ROWS) as usize;
/// Constraints in the fixture patch: 6 horizontal, 6 vertical, 4 diagonal.
const EDGE_COUNT: usize = 16;
/// Rest length of one grid step.
const REST: f32 = 1.0;
/// Rest length of a grid diagonal.
///
/// Written as `sqrt(2)` rather than a rounded literal so the fixture and any
/// reader agree on the value to within an ULP; clippy rejects a literal that is
/// merely an approximation of a standard constant.
const DIAGONAL: f32 = std::f32::consts::SQRT_2;

/// A patch generation: the live particle table and the live constraint table.
#[derive(Clone, Debug)]
struct Patch {
    /// Live particle payloads, in slot order.
    vertices: Vec<TopologyVertex>,
    /// Live distance constraints, in slot order.
    edges: Vec<TopologyEdge>,
}

/// Acquires a headless device, or reports that this machine has no adapter.
#[expect(
    clippy::print_stderr,
    reason = "the suite is a deliberate no-op when no GPU adapter is present"
)]
fn headless() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            eprintln!("skipping cloth topology resident: no GPU adapter available");
            None
        }
    }
}

/// A three-by-three patch of unit quads with one diagonal per cell.
///
/// The payloads carry a distinct velocity and the authored `root` of every
/// particle, so a renumbering that lost or duplicated a record would show up in
/// the parity comparison rather than hiding behind identical positions.
fn patch() -> Patch {
    let mut vertices = Vec::with_capacity(VERTEX_COUNT);
    for row in 0..ROWS {
        for col in 0..COLS {
            let slot = row * COLS + col;
            let position = Vec3::new(col as f32, row as f32, 0.0);
            let velocity = Vec3::new(0.0, 0.0, 0.25 * slot as f32);
            vertices.push(TopologyVertex::new(position, velocity, 1.0, 0.0, slot));
        }
    }
    let slot = |row: u32, col: u32| row * COLS + col;
    let mut edges = Vec::with_capacity(EDGE_COUNT);
    for row in 0..ROWS {
        for col in 0..COLS {
            if col + 1 < COLS {
                edges.push(TopologyEdge::new(slot(row, col), slot(row, col + 1), REST, 0.0));
            }
            if row + 1 < ROWS {
                edges.push(TopologyEdge::new(slot(row, col), slot(row + 1, col), REST, 0.0));
            }
            if row + 1 < ROWS && col + 1 < COLS {
                edges.push(TopologyEdge::new(
                    slot(row, col),
                    slot(row + 1, col + 1),
                    DIAGONAL,
                    0.25,
                ));
            }
        }
    }
    assert_eq!(vertices.len(), VERTEX_COUNT);
    assert_eq!(edges.len(), EDGE_COUNT);
    Patch { vertices, edges }
}

/// The fixture plan: sixteen authored particles, four split slots, eight
/// appended constraints.
fn plan(ctx: &GpuContext) -> TopologyPlan {
    TopologyPlan::for_context(ctx, 16, 32, 4, 8).expect("fixture plan must fit the device")
}

/// Uploads one tear-flag word per live edge.
fn tear_flags(ctx: &GpuContext, values: &[u32]) -> Buffer {
    let mut data = values.to_vec();
    if data.is_empty() {
        data.push(0);
    }
    buffer::storage_read(ctx.device(), "prism_cloth_topology_test_flags", &data)
}

/// Records one rebuild, submits it, and returns the published generation.
///
/// The resident requires the caller to submit before the next call: a rebuild
/// reads the front generation, which only exists once the previous encoder ran.
fn rebuild(
    resident: &mut ClothTopologyResident,
    ctx: &GpuContext,
    input: TopologyInput<'_>,
) -> prism_physics_gpu::TopologyTables {
    let mut encoder = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("prism_cloth_topology_test_rebuild"),
    });
    let tables = resident
        .record(ctx, &mut encoder, input)
        .expect("host admission must accept the scripted records");
    ctx.queue().submit([encoder.finish()]);
    tables
}

/// Compares one published generation against the host twin, exactly.
fn assert_parity(
    plan: TopologyPlan,
    previous: TopologyCounts,
    table: &Patch,
    tear_flags: &[u32],
    splits: &[TopologySplit],
    appends: &[TopologyAppend],
    snapshot: &TopologySnapshot,
) {
    let cpu = cpu_rebuild_topology(
        previous,
        plan,
        &table.vertices,
        &table.edges,
        tear_flags,
        splits,
        appends,
    );
    assert_eq!(
        cpu.counts, snapshot.counts,
        "counter block must match the CPU twin exactly"
    );
    let live_vertices = snapshot.counts.live_vertices as usize;
    let live_edges = snapshot.counts.live_edges as usize;
    assert_eq!(
        &cpu.vertices[..live_vertices],
        &snapshot.vertices[..],
        "live particle table must match the CPU twin exactly"
    );
    assert_eq!(
        &cpu.edges[..live_edges],
        &snapshot.edges[..],
        "live constraint table must match the CPU twin exactly"
    );
    assert_eq!(
        cpu.vertex_forward, snapshot.vertex_forward,
        "particle forward map must match the CPU twin exactly"
    );
    assert_eq!(
        cpu.edge_forward, snapshot.edge_forward,
        "constraint forward map must match the CPU twin exactly"
    );
}

/// Unwraps a refusal, requiring the resident to have been rejected.
#[expect(
    clippy::panic,
    reason = "an admitted malformed generation is a test failure, not a runtime condition"
)]
fn refused(
    result: Result<ClothTopologyResident, TopologyError>,
    what: &str,
) -> TopologyError {
    match result {
        Ok(_) => panic!("{what}"),
        Err(error) => error,
    }
}

/// Reads the current generation, costing the one round-trip verification needs.
fn snapshot(resident: &mut ClothTopologyResident, ctx: &GpuContext) -> TopologySnapshot {
    resident.read_snapshot(ctx)
}

#[test]
fn identity_rebuild_matches_cpu_twin() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let patch = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &patch.edges)
        .expect("fixture generation must be admitted");
    let previous = resident.observed_counts();
    assert_eq!(previous.live_vertices as usize, VERTEX_COUNT);
    assert_eq!(previous.live_edges as usize, EDGE_COUNT);
    assert_eq!(previous.version, 0, "the seed generation is epoch zero");

    let flags = tear_flags(&ctx, &[0; EDGE_COUNT]);
    let tables = rebuild(&mut resident, &ctx, TopologyInput::from_flags(&flags));
    assert!(tables.is_current(&resident));
    assert_eq!(tables.version, 1);
    assert_eq!(resident.sync_count(), 0, "a rebuild must not read back");

    let after = snapshot(&mut resident, &ctx);
    assert_eq!(resident.sync_count(), 1, "one snapshot, one round-trip");
    assert_parity(plan, previous, &patch, &[0; EDGE_COUNT], &[], &[], &after);
    assert_eq!(
        after.counts.version, 1,
        "the epoch the host wrote must be the epoch the device publishes"
    );
    assert!(after.counts.is_exact(), "a no-op rebuild drops nothing");
    assert_eq!(after.counts.splits, 0);
    assert_eq!(after.counts.appends, 0);
    assert_eq!(after.counts.live_vertices as usize, VERTEX_COUNT);
    assert_eq!(after.counts.live_edges as usize, EDGE_COUNT);
}

#[test]
fn tear_sequence_matches_cpu_twin() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let mut table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    let mut previous = resident.observed_counts();

    // Three generations, each tearing constraints that are still live when the
    // generation runs: one edge, then two, then the two trailing ones.
    let scripts: [&[usize]; 3] = [&[0], &[3, 7], &[10, 12]];
    for (step, torn) in scripts.iter().enumerate() {
        let live_edges = previous.live_edges as usize;
        let mut flags = vec![0u32; live_edges];
        for &edge in *torn {
            if edge < flags.len() {
                flags[edge] = 1;
            }
        }
        let tables = rebuild(
            &mut resident,
            &ctx,
            TopologyInput {
                tear_flags: &tear_flags(&ctx, &flags),
                splits: &[],
                appends: &[],
            },
        );
        assert_eq!(tables.version, previous.version + 1, "epoch step {step}");
        let after = snapshot(&mut resident, &ctx);
        assert_parity(plan, previous, &table, &flags, &[], &[], &after);
        assert_eq!(
            after.counts.live_edges as usize,
            live_edges - torn.len(),
            "step {step}: every torn constraint is removed exactly once"
        );
        assert!(
            after.counts.dropped_edges == 0,
            "step {step}: a torn constraint is removed, not dropped"
        );
        previous = after.counts;
        table = Patch {
            vertices: after.vertices.clone(),
            edges: after.edges.clone(),
        };
    }
    assert_eq!(resident.sync_count(), 3, "three snapshots, three readbacks");
}

/// Walks a nine-particle patch past its authored capacity of sixteen, one split
/// duplicate and one appended constraint per generation.
///
/// This is the regression that the visit domain has to be the *table* capacity:
/// with the authored capacity as the domain, the duplicates that pushed the live
/// region past sixteen would vanish from the table on the next pass while the
/// constraints naming them were dropped as out-of-range — silently, and with the
/// host twin reproducing the same mistake, so a parity check alone would agree.
#[test]
fn split_chain_grows_past_the_authored_capacity() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    assert_eq!(plan.vertex_capacity(), 16);
    assert_eq!(plan.vertex_table_capacity(), 20);
    let mut table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    let mut previous = resident.observed_counts();

    for step in 0..11u32 {
        let live_edges = previous.live_edges as usize;
        let flags = vec![0u32; live_edges];
        let source = 8 + step; // the newest duplicate, always live
        let splits = [TopologySplit::new(source, 100 + step)];
        let appends = [TopologyAppend::new(0, split_endpoint(0), REST, 0.0)];
        let tables = rebuild(
            &mut resident,
            &ctx,
            TopologyInput {
                tear_flags: &tear_flags(&ctx, &flags),
                splits: &splits,
                appends: &appends,
            },
        );
        assert_eq!(tables.version, previous.version + 1, "step {step}");
        let after = snapshot(&mut resident, &ctx);
        assert_parity(plan, previous, &table, &flags, &splits, &appends, &after);
        let expected_vertices = VERTEX_COUNT + step as usize + 1;
        assert_eq!(
            after.counts.live_vertices as usize, expected_vertices,
            "step {step}: the duplicate must survive into the next generation"
        );
        assert_eq!(
            after.counts.live_edges as usize,
            EDGE_COUNT + step as usize + 1,
            "step {step}: the appended constraint must survive"
        );
        assert!(
            after.counts.is_exact(),
            "step {step}: growth past the authored capacity may not drop anything"
        );
        // The duplicate the append names must actually be in the live table and
        // carry the caller's root, so consumers keyed by root never collide.
        let duplicate = after.vertices[expected_vertices - 1];
        assert_eq!(duplicate.root, 100 + step, "step {step}: duplicate root");
        let appended = after.edges[after.counts.live_edges as usize - 1];
        assert_eq!(
            appended.b as usize,
            expected_vertices - 1,
            "step {step}: the appended constraint must name the duplicate slot"
        );
        previous = after.counts;
        table = Patch {
            vertices: after.vertices.clone(),
            edges: after.edges.clone(),
        };
    }
    assert_eq!(previous.live_vertices as usize, 20, "the table is now full");

    // One more duplicate cannot fit: the device refuses wholesale, and the
    // generation it refuses to publish leaves the tables untouched.
    let before = snapshot(&mut resident, &ctx);
    let flags = vec![0u32; before.counts.live_edges as usize];
    let splits = [TopologySplit::new(19, 999)];
    let appends = [TopologyAppend::new(0, split_endpoint(0), REST, 0.0)];
    let tables = rebuild(
        &mut resident,
        &ctx,
        TopologyInput {
            tear_flags: &tear_flags(&ctx, &flags),
            splits: &splits,
            appends: &appends,
        },
    );
    assert_eq!(
        tables.version,
        before.counts.version + 1,
        "an attempt the device refuses still consumes the epoch the host recorded"
    );
    let after = snapshot(&mut resident, &ctx);
    assert_eq!(
        after.counts.rejection(),
        Some(prism_physics_gpu::TopologyRejection {
            reason: RejectReason::VertexCapacity,
            record: 0,
        }),
        "over-capacity must be a typed, observable rejection"
    );
    assert_eq!(
        after.counts.version,
        before.counts.version + 1,
        "a refused attempt still publishes the epoch the host recorded"
    );
    assert_eq!(after.counts.live_vertices, before.counts.live_vertices);
    assert_eq!(after.counts.live_edges, before.counts.live_edges);
    assert_eq!(after.counts.splits, 0, "an aborted epoch applied no split");
    assert_eq!(after.counts.appends, 0, "an aborted epoch applied no append");
    assert_eq!(
        after.vertices, before.vertices,
        "a refused rebuild may not touch the particle table"
    );
    assert_eq!(
        after.edges, before.edges,
        "a refused rebuild may not touch the constraint table"
    );
    assert_eq!(
        after.vertex_forward, before.vertex_forward,
        "a refused rebuild may not touch the particle forward map"
    );
    assert_eq!(
        after.edge_forward, before.edge_forward,
        "a refused rebuild may not touch the constraint forward map"
    );
}

/// Tears every constraint of the last particle, so the next rebuild compacts it
/// away and the slot above the live count stops naming anything.
fn drop_trailing_particle(
    resident: &mut ClothTopologyResident,
    ctx: &GpuContext,
    plan: TopologyPlan,
    table: &mut Patch,
) -> TopologySnapshot {
    let flags: Vec<u32> = table
        .edges
        .iter()
        .map(|edge| u32::from(edge.a == 8 || edge.b == 8))
        .collect();
    let previous = resident.observed_counts();
    rebuild(
        resident,
        ctx,
        TopologyInput {
            tear_flags: &tear_flags(ctx, &flags),
            splits: &[],
            appends: &[],
        },
    );
    let after = snapshot(resident, ctx);
    assert_parity(plan, previous, table, &flags, &[], &[], &after);
    assert_eq!(
        after.counts.live_vertices as usize,
        VERTEX_COUNT - 1,
        "the isolated particle must be compacted away"
    );
    *table = Patch {
        vertices: after.vertices.clone(),
        edges: after.edges.clone(),
    };
    after
}

#[test]
fn split_of_a_deleted_particle_is_refused_on_device() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let mut table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    let before = drop_trailing_particle(&mut resident, &ctx, plan, &mut table);

    // Slot eight is now above the live count: it names nothing, which the host
    // cannot know without device state, so the device has to refuse it.
    let flags = vec![0u32; before.counts.live_edges as usize];
    let splits = [TopologySplit::new(8, 500)];
    let tables = rebuild(
        &mut resident,
        &ctx,
        TopologyInput {
            tear_flags: &tear_flags(&ctx, &flags),
            splits: &splits,
            appends: &[],
        },
    );
    assert_eq!(tables.version, before.counts.version + 1);
    let after = snapshot(&mut resident, &ctx);
    assert_eq!(
        after.counts.rejection(),
        Some(prism_physics_gpu::TopologyRejection {
            reason: RejectReason::SplitSourceDead,
            record: 0,
        }),
        "a split of a deleted particle must be refused, not copied from stale data"
    );
    assert_eq!(after.vertices, before.vertices, "no partial mutation");
    assert_eq!(after.edges, before.edges, "no partial mutation");
    assert_eq!(after.counts.live_vertices, before.counts.live_vertices);
}

#[test]
fn append_of_a_deleted_endpoint_is_refused_on_device() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let mut table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    let before = drop_trailing_particle(&mut resident, &ctx, plan, &mut table);

    // An appended constraint onto the deleted slot would otherwise resolve to
    // `DEAD` through the forward map and point a live constraint at nothing.
    let flags = vec![0u32; before.counts.live_edges as usize];
    let appends = [TopologyAppend::new(0, 8, REST, 0.0)];
    rebuild(
        &mut resident,
        &ctx,
        TopologyInput {
            tear_flags: &tear_flags(&ctx, &flags),
            splits: &[],
            appends: &appends,
        },
    );
    let after = snapshot(&mut resident, &ctx);
    assert_eq!(
        after.counts.rejection(),
        Some(prism_physics_gpu::TopologyRejection {
            reason: RejectReason::AppendEndpointDead,
            record: 0,
        }),
        "an append onto a deleted particle must be refused, not remapped to DEAD"
    );
    assert_eq!(after.vertices, before.vertices, "no partial mutation");
    assert_eq!(after.edges, before.edges, "no partial mutation");
}

#[test]
fn a_short_tear_flag_buffer_is_refused_on_device() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    let before = snapshot(&mut resident, &ctx);

    // Host admission can only prove the binding is non-empty; whether it covers
    // every live edge needs the live count, so the device must refuse instead of
    // reading past the end of the flag buffer.
    let flags = tear_flags(&ctx, &[0]);
    rebuild(&mut resident, &ctx, TopologyInput::from_flags(&flags));
    let after = snapshot(&mut resident, &ctx);
    assert_eq!(
        after.counts.rejection(),
        Some(prism_physics_gpu::TopologyRejection {
            reason: RejectReason::TearFlagsTooShort,
            record: 0,
        })
    );
    assert_eq!(after.edges, before.edges, "no partial mutation");
}

#[test]
fn duplicate_split_is_refused_on_the_host() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    let flags = tear_flags(&ctx, &[0; EDGE_COUNT]);
    let splits = [TopologySplit::new(1, 10), TopologySplit::new(1, 11)];
    let mut encoder = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("prism_cloth_topology_duplicate_split"),
    });
    let error = resident
        .record(
            &ctx,
            &mut encoder,
            TopologyInput {
                tear_flags: &flags,
                splits: &splits,
                appends: &[],
            },
        )
        .expect_err("two splits of one particle must be refused");
    assert!(
        matches!(
            error,
            TopologyError::DuplicateSplit {
                index: 1,
                source: 1
            }
        ),
        "unexpected error: {error}"
    );
    assert_eq!(
        resident.version(),
        0,
        "a host-refused rebuild consumes no epoch"
    );
    assert_eq!(resident.sync_count(), 0);
}

#[test]
fn malformed_initial_records_are_refused_typed() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let patch = patch();

    let mut nan_rest = patch.edges.clone();
    nan_rest[0].rest_length = f32::NAN;
    let error = refused(
        ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &nan_rest),
        "a NaN rest length cannot be repaired by renumbering",
    );
    assert!(
        matches!(error, TopologyError::DegenerateRest { index: 0, .. }),
        "unexpected error: {error}"
    );

    let mut zero_rest = patch.edges.clone();
    zero_rest[2].rest_length = 0.0;
    let error = refused(
        ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &zero_rest),
        "a degenerate rest length must be refused, not clamped",
    );
    assert!(
        matches!(error, TopologyError::DegenerateRest { index: 2, .. }),
        "unexpected error: {error}"
    );

    let mut negative_compliance = patch.edges.clone();
    negative_compliance[1].compliance = -1.0;
    let error = refused(
        ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &negative_compliance),
        "a negative compliance is not a stiffness",
    );
    assert!(
        matches!(
            error,
            TopologyError::InvalidCompliance { index: 1, .. }
        ),
        "unexpected error: {error}"
    );

    let mut out_of_range = patch.edges.clone();
    out_of_range[4].b = 9;
    let error = refused(
        ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &out_of_range),
        "an endpoint past the generation is a caller bug",
    );
    assert!(
        matches!(
            error,
            TopologyError::EdgeEndpointOutOfRange {
                index: 4,
                endpoint: 9,
                vertex_count: 9,
            }
        ),
        "unexpected error: {error}"
    );

    let mut self_edge = patch.edges.clone();
    self_edge[5].b = self_edge[5].a;
    let error = refused(
        ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &self_edge),
        "a self constraint has no rest length to preserve",
    );
    assert!(
        matches!(error, TopologyError::SelfEdge { index: 5 }),
        "unexpected error: {error}"
    );
}

#[test]
fn mutation_path_never_synchronises() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let table = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &table.vertices, &table.edges)
        .expect("fixture generation must be admitted");
    // Eight rebuilds, each submitted before the next: the mutation path may not
    // read a single byte back, so the counter has to stay at zero throughout.
    // Nothing is torn and every generation adds exactly one duplicate and one
    // appended constraint, so the expected live counts are known without a
    // readback — which is the point: the host can keep sizing the buffers it
    // uploads from its own bookkeeping instead of asking the device.
    let (mut live_vertices, mut live_edges) = (VERTEX_COUNT, EDGE_COUNT);
    for step in 0..8u32 {
        let flags = tear_flags(&ctx, &vec![0u32; live_edges]);
        let splits = [TopologySplit::new(8 + step, 700 + step)];
        let appends = [TopologyAppend::new(0, split_endpoint(0), REST, 0.0)];
        rebuild(
            &mut resident,
            &ctx,
            TopologyInput {
                tear_flags: &flags,
                splits: &splits,
                appends: &appends,
            },
        );
        assert_eq!(
            resident.sync_count(),
            0,
            "step {step}: the mutation path must not wait on the device"
        );
        assert_eq!(resident.version(), step + 1, "step {step}: epoch");
        live_vertices += 1;
        live_edges += 1;
    }
    let counters = resident.read_counts(&ctx);
    assert_eq!(resident.sync_count(), 1, "one explicit read, one wait");
    assert_eq!(
        counters.reject_reason, 0,
        "no rejected rebuild in the chain: {:?}",
        counters.rejection()
    );
    assert_eq!(counters.live_vertices as usize, live_vertices);
    assert_eq!(counters.live_edges as usize, live_edges);
}

#[test]
fn stale_tables_are_detected() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let patch = patch();
    let mut resident = ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &patch.edges)
        .expect("fixture generation must be admitted");
    let flags = tear_flags(&ctx, &[0; EDGE_COUNT]);
    let first = rebuild(&mut resident, &ctx, TopologyInput::from_flags(&flags));
    assert!(first.is_current(&resident));

    let second = rebuild(&mut resident, &ctx, TopologyInput::from_flags(&flags));
    assert_eq!(second.version, first.version + 1);
    assert!(second.is_current(&resident));
    assert!(
        !first.is_current(&resident),
        "a handle from an older generation must not silently pass for current"
    );
}

#[test]
fn independent_residents_publish_identical_generations() {
    let Some(ctx) = headless() else {
        return;
    };
    let plan = plan(&ctx);
    let patch = patch();

    let run = |resident: &mut ClothTopologyResident| -> TopologySnapshot {
        let mut table = Patch {
            vertices: patch.vertices.clone(),
            edges: patch.edges.clone(),
        };
        let mut previous = resident.observed_counts();
        for step in 0..4u32 {
            let flags: Vec<u32> = (0..previous.live_edges as usize)
                .map(|edge| u32::from(edge % 5 == step as usize % 5))
                .collect();
            let splits = [TopologySplit::new(step, 900 + step)];
            let appends = [TopologyAppend::new(step, split_endpoint(0), REST, 0.0)];
            rebuild(
                resident,
                &ctx,
                TopologyInput {
                    tear_flags: &tear_flags(&ctx, &flags),
                    splits: &splits,
                    appends: &appends,
                },
            );
            let after = snapshot(resident, &ctx);
            assert_parity(plan, previous, &table, &flags, &splits, &appends, &after);
            previous = after.counts;
            table = Patch {
                vertices: after.vertices.clone(),
                edges: after.edges.clone(),
            };
        }
        snapshot(resident, &ctx)
    };

    let mut first = ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &patch.edges)
        .expect("fixture generation must be admitted");
    let mut second = ClothTopologyResident::new(&ctx, &plan, &patch.vertices, &patch.edges)
        .expect("fixture generation must be admitted");
    let a = run(&mut first);
    let b = run(&mut second);
    assert_eq!(
        a.counts.as_words(),
        b.counts.as_words(),
        "two independent residents must agree on the counter block"
    );
    assert_eq!(
        a.vertices, b.vertices,
        "two independent residents must agree on the particle table"
    );
    assert_eq!(
        a.edges, b.edges,
        "two independent residents must agree on the constraint table"
    );
    assert_eq!(a.vertex_forward, b.vertex_forward);
    assert_eq!(a.edge_forward, b.edge_forward);
}
