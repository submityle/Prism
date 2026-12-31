//! Zero-copy instance publication: the device-side pass that mirrors each body's
//! world transform into the buffer a renderer binds where its transform table
//! lives.
//!
//! The renderer's table is `GpuSceneTransform { rows: [[f32; 4]; 3] }` — 48 bytes,
//! row-major affine 3×4, translation in the fourth column
//! (`pkg/prism_render_architecture/src/gpu_scene/upload.rs`). This crate cannot
//! depend on that struct, so it replicates the layout and pins it with
//! `instance.rs`'s hand-written unit tests. These tests defend the *device* side
//! of that contract: the shader that writes the table reproduces the CPU
//! reference bit for bit (within float comparison), a row that is not mapped is
//! never touched, the published revision advances exactly once per frame, and the
//! whole facility costs nothing — no bytes, no dispatches, no host synchronisation
//! — when a scene does not opt in.
//!
//! The properties under test, in the order they appear below:
//!
//! 1. After any number of frames, every mapped row equals the affine matrix of the
//!    body `read_bodies()` reports, and the step path still takes no host sync.
//! 2. A row that leaves the map keeps whatever the last publish pass wrote into it.
//! 3. The revision advances exactly once per frame, and stays zero — because the
//!    pass does not launch — while no map is authored.
//! 4. `instance_capacity: 0` allocates nothing, rejects authoring, and leaves the
//!    simulation bit-identical to a world that merely has the capacity and never
//!    authoring it: the pass is free, not merely cheap.
//! 5. Every rejection leaves the previous map in force and the world still steps.
//! 6. Two runs of the same script publish bit-identical tables.

#![expect(
    clippy::print_stdout,
    reason = "the no-adapter path prints why it is skipping, as the sibling resident tests do"
)]

use std::time::Instant;

use glam::{Quat, Vec3};
use prism_physics_gpu::context::GpuContext;
use prism_physics_gpu::rigid::resident::{
    GpuResidentRigidWorld, ResidentBody, ResidentBodySnapshot, ResidentInstanceMapping,
    ResidentInstanceRow, ResidentRigidError, ResidentWorldConfig,
};

/// Float tolerance for a published row against the CPU reference.
///
/// The shader expands the quaternion into a matrix with the same algebra glam
/// uses, so the two agree far more closely than this; the tolerance exists because
/// the shader is not required to fuse the operations in the same order.
const TOLERANCE: f32 = 1.0e-6;

/// The world's device, or `None` when this machine has no adapter.
fn context() -> Option<GpuContext> {
    match GpuContext::try_headless() {
        Some(ctx) => Some(ctx),
        None => {
            println!("no compute adapter available; skipping the resident instance publish test");
            None
        }
    }
}

/// A config with `instance_capacity` scene rows, no gravity and sleeping disabled.
///
/// Gravity is off and the bodies are spread far apart so that a scene here is a
/// set of independently drifting, independently spinning bodies: no contacts, no
/// broad-phase work, nothing to disturb the poses the publish pass is being
/// measured against.
fn floating_config(instance_capacity: u32) -> ResidentWorldConfig {
    ResidentWorldConfig {
        gravity: Vec3::ZERO,
        sleep_time: 1.0e6,
        instance_capacity,
        ..ResidentWorldConfig::default()
    }
}

/// `count` spheres ten metres apart, each drifting and spinning at a different
/// rate, so no two bodies ever publish the same matrix.
fn drifting_bodies(count: usize) -> Vec<ResidentBody> {
    (0..count)
        .map(|index| {
            let n = index as f32;
            ResidentBody::solid_sphere(Vec3::new(n * 10.0, 0.0, 0.0), 0.5, 1000.0).with_velocities(
                Vec3::new(0.25 * (n + 1.0), 0.1 * n, 0.0),
                Vec3::new(0.0, 0.4 * (n + 1.0), 0.2 * n),
            )
        })
        .collect()
}

/// Steps `frames` times, ignoring the returned metrics.
fn advance(world: &mut GpuResidentRigidWorld, frames: usize) {
    for _ in 0..frames {
        world.step().expect("a supported scene never faults");
    }
}

/// Two spheres, ten metres apart, that never start moving: no gravity, no
/// contacts, no velocity, so their poses are the poses they were built with however
/// many frames run.
fn resting_pair() -> Vec<ResidentBody> {
    vec![
        ResidentBody::solid_sphere(Vec3::ZERO, 0.5, 1000.0),
        ResidentBody::solid_sphere(Vec3::new(10.0, 0.0, 0.0), 0.5, 1000.0),
    ]
}

/// Drains the metrics ring until it has seen `expected` (or a later) revision and
/// returns the newest revision observed.
///
/// The ring holds several frames and a slot can complete out of order, so a single
/// poll may hand back any of the last few frames; polling until the cumulative
/// lane reaches the expected value is what makes the assertion about the lane
/// rather than about slot timing. Passing `0` returns immediately, which is how the
/// "no map, no pass" case is checked without waiting for something that never
/// arrives.
fn newest_revision(world: &mut GpuResidentRigidWorld, expected: u32) -> u32 {
    let mut newest = 0;
    for _ in 0..400 {
        while let Some(metrics) = world.poll_metrics() {
            newest = newest.max(metrics.published_revision);
        }
        if newest >= expected {
            return newest;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("the publish lane never reached revision {expected}, newest {newest}");
}

/// The matrix `body` must publish, computed on the host from the pose the device
/// reports.
fn expected_row(body: &ResidentBodySnapshot) -> ResidentInstanceRow {
    ResidentInstanceRow::from_pose(body.position, body.orientation)
}

/// Asserts a published row matches `expected` within [`TOLERANCE`], naming the row
/// and the offending component when it does not.
fn assert_row(actual: &ResidentInstanceRow, expected: &ResidentInstanceRow, row: u32, what: &str) {
    for r in 0..3 {
        for c in 0..4 {
            let (got, want) = (actual.rows[r][c], expected.rows[r][c]);
            assert!(
                (got - want).abs() <= TOLERANCE,
                "{what}: row {row} component [{r}][{c}] is {got}, expected {want} (full actual {:?}, expected {:?})",
                actual.rows,
                expected.rows
            );
        }
    }
}

/// Every bit of every published row, in row order.
fn row_bits(rows: &[ResidentInstanceRow]) -> Vec<u32> {
    rows.iter()
        .flat_map(|row| row.rows.iter().flatten().map(|value| value.to_bits()))
        .collect()
}

/// Every bit of every body's pose, in body order.
fn pose_bits(bodies: &[ResidentBodySnapshot]) -> Vec<u32> {
    bodies
        .iter()
        .flat_map(|body| {
            body.position
                .to_array()
                .map(f32::to_bits)
                .into_iter()
                .chain(body.orientation.to_array().map(f32::to_bits))
        })
        .collect()
}

#[test]
fn published_rows_follow_the_bodies_without_a_host_sync() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_bodies(6);
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(6))
        .expect("six spheres and six scene rows are a supported scene");

    // Rows are deliberately not body indices, and only half the bodies publish:
    // the mapping is a table, not an identity, and an unmapped body must not be
    // mistaken for one mapped to its own index.
    let mapping = [
        ResidentInstanceMapping {
            body: 0,
            scene_row: 3,
        },
        ResidentInstanceMapping {
            body: 2,
            scene_row: 0,
        },
        ResidentInstanceMapping {
            body: 4,
            scene_row: 5,
        },
    ];
    world
        .author_instance_rows(&mapping)
        .expect("three distinct bodies on three distinct rows is a valid map");
    assert_eq!(world.instance_capacity(), 6);
    assert_eq!(world.instance_row_of(2), Some(0));
    assert_eq!(
        world.instance_row_of(1),
        None,
        "unmapped bodies publish nothing"
    );
    assert_eq!(world.instance_row_of(5), None);

    // Authoring changes device state, not host state: it is one ordered upload.
    assert_eq!(
        world.host_sync_count(),
        0,
        "authoring the map must not synchronise"
    );

    // The step path stays free of host synchronisation even with a map authored.
    advance(&mut world, 20);
    assert_eq!(
        world.host_sync_count(),
        0,
        "twenty frames of publishing must not take one host sync"
    );

    let snapshot = world.read_bodies().expect("readback never faults");
    let published = world.read_instances().expect("readback never faults");
    assert_eq!(published.len(), 6, "the table has one row per scene row");

    for mapping in mapping {
        let row = world
            .instance_row_of(mapping.body)
            .expect("mapped just above");
        assert_eq!(row, mapping.scene_row);
        assert_row(
            &published[row as usize],
            &expected_row(&snapshot[mapping.body as usize]),
            row,
            "a mapped body's row mirrors its world transform",
        );
    }

    // A body that is not mapped publishes nothing, so its row is whatever the
    // pass that never ran left there: zeros, since the buffer is zero-initialised.
    for row in [1u32, 2, 4] {
        assert!(
            published[row as usize]
                .rows
                .iter()
                .flatten()
                .all(|v| *v == 0.0),
            "row {row} belongs to no body and must stay as it was allocated: {:?}",
            published[row as usize].rows
        );
    }
}

#[test]
fn a_row_that_leaves_the_map_keeps_its_last_published_contents() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_bodies(3);
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(4))
        .expect("three spheres and four scene rows are a supported scene");

    world
        .author_instance_rows(&[
            ResidentInstanceMapping {
                body: 0,
                scene_row: 1,
            },
            ResidentInstanceMapping {
                body: 1,
                scene_row: 2,
            },
        ])
        .expect("a valid map");

    advance(&mut world, 10);
    let first = world.read_instances().expect("readback never faults");
    let row_one = first[1];
    let row_two = first[2];
    assert!(
        row_one.rows.iter().flatten().any(|v| *v != 0.0),
        "the mapped row must have been written: {:?}",
        row_one.rows
    );

    // Drop body 1 from the map; row 2 now has no writer.
    world
        .author_instance_rows(&[ResidentInstanceMapping {
            body: 0,
            scene_row: 1,
        }])
        .expect("a one-entry map is valid");
    assert_eq!(world.instance_row_of(1), None);

    advance(&mut world, 10);
    let second = world.read_instances().expect("readback never faults");
    assert_row(
        &second[2],
        &row_two,
        2,
        "a row with no writer keeps what the last publish handed the renderer",
    );
    assert!(
        second[1].rows != row_one.rows,
        "row 1 is still mapped, and body 0 has moved since"
    );

    // And the pose does match: row 1 tracks body 0, not the pose it had before.
    let snapshot = world.read_bodies().expect("readback never faults");
    assert_row(
        &second[1],
        &expected_row(&snapshot[0]),
        1,
        "a still-mapped row follows its body",
    );

    // Clearing the map stops all publishing without touching the table.
    world
        .clear_instance_rows()
        .expect("clearing an authored map is valid");
    assert_eq!(world.instance_row_of(0), None);
    advance(&mut world, 5);
    let third = world.read_instances().expect("readback never faults");
    assert_eq!(
        third[1].rows, second[1].rows,
        "a cleared map leaves every row exactly as the last publish left it"
    );
}

#[test]
fn the_revision_advances_exactly_once_per_step() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_bodies(2);

    // With a map authored: one increment per frame, each frame.
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(2)).expect("a supported scene");
    world
        .author_instance_rows(&[ResidentInstanceMapping {
            body: 0,
            scene_row: 0,
        }])
        .expect("a valid map");

    world.step().expect("a supported scene never faults");
    assert_eq!(
        newest_revision(&mut world, 1),
        1,
        "the first frame publishes revision one"
    );

    advance(&mut world, 4);
    assert_eq!(
        newest_revision(&mut world, 5),
        5,
        "four more frames publish revision five"
    );

    // A settled scene still publishes: the pass is not behind the movement gate,
    // because the revision has to advance for the frame the renderer is drawing.
    // Bodies that never move prove the pass runs regardless of what the solver did.
    let mut settled = GpuResidentRigidWorld::new(&ctx, &resting_pair(), floating_config(2))
        .expect("a supported scene");
    settled
        .author_instance_rows(&[ResidentInstanceMapping {
            body: 0,
            scene_row: 0,
        }])
        .expect("a valid map");
    advance(&mut settled, 3);
    let revision = newest_revision(&mut settled, 3);
    assert_eq!(revision, 3, "a motionless scene publishes once per frame");

    // With the capacity but no map: the pass launches no workgroup, so nothing
    // increments the lane and nothing is written.
    let mut unmapped =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(2)).expect("a supported scene");
    advance(&mut unmapped, 3);
    assert_eq!(
        newest_revision(&mut unmapped, 0),
        0,
        "an un-authored map launches no publish pass at all"
    );
    let rows = unmapped.read_instances().expect("readback never faults");
    assert!(
        rows.iter()
            .flat_map(|row| row.rows.iter().flatten())
            .all(|value| *value == 0.0),
        "and writes nothing into the table"
    );
}

#[test]
fn zero_capacity_allocates_nothing_and_steps_identically() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_bodies(4);

    // The default: not one byte, not one dispatch.
    let mut none =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(0)).expect("a supported scene");
    assert_eq!(none.instance_capacity(), 0);
    assert!(
        none.instance_buffer().is_none(),
        "a world without instance capacity owns no instance buffer"
    );
    assert!(
        none.read_instances()
            .expect("readback never faults")
            .is_empty(),
        "and reads back an empty table"
    );
    assert_eq!(
        none.host_sync_count(),
        0,
        "reading an absent table is not a host sync"
    );
    let err = none
        .author_instance_rows(&[ResidentInstanceMapping {
            body: 0,
            scene_row: 0,
        }])
        .expect_err("a world with no table cannot be authored");
    assert!(
        matches!(err, ResidentRigidError::InvalidInput { .. }),
        "authoring without a table is an invalid input, got {err:?}"
    );

    // A world that has the capacity but never authors a map must simulate
    // identically: the publish pass is skipped, not run cheaply, so it cannot even
    // perturb the arithmetic.
    let mut capacity_only =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(4)).expect("a supported scene");
    assert!(capacity_only.instance_buffer().is_some());

    advance(&mut none, 30);
    advance(&mut capacity_only, 30);

    let a = none.read_bodies().expect("readback never faults");
    let b = capacity_only.read_bodies().expect("readback never faults");
    assert_eq!(
        pose_bits(&a),
        pose_bits(&b),
        "an un-authored publish pass must not change one bit of the simulation"
    );
    assert!(
        capacity_only.device_bytes() > none.device_bytes(),
        "the capacity does cost storage: {} bytes with it, {} without",
        capacity_only.device_bytes(),
        none.device_bytes()
    );
}

#[test]
fn misuse_is_rejected_and_the_previous_map_stays_in_force() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_bodies(3);
    let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(3))
        .expect("three spheres and three scene rows are a supported scene");
    world
        .author_instance_rows(&[ResidentInstanceMapping {
            body: 1,
            scene_row: 2,
        }])
        .expect("a valid map");
    advance(&mut world, 3);
    let before = world.read_instances().expect("readback never faults")[2];

    let rejected: [(&str, ResidentInstanceMapping); 4] = [
        (
            "a body outside the world",
            ResidentInstanceMapping {
                body: 3,
                scene_row: 0,
            },
        ),
        (
            "a row outside the table",
            ResidentInstanceMapping {
                body: 0,
                scene_row: 3,
            },
        ),
        (
            "a body mapped twice",
            ResidentInstanceMapping {
                body: 1,
                scene_row: 0,
            },
        ),
        (
            "a row claimed twice",
            ResidentInstanceMapping {
                body: 0,
                scene_row: 2,
            },
        ),
    ];
    for (what, mapping) in rejected {
        // Every case needs a second entry to be a duplicate at all; the first
        // entry is always a legal one on its own.
        let request = [
            ResidentInstanceMapping {
                body: 1,
                scene_row: 2,
            },
            mapping,
        ];
        let err = world.author_instance_rows(&request).expect_err(what);
        assert!(
            matches!(err, ResidentRigidError::InvalidInput { .. }),
            "{what} must be an invalid input, got {err:?}"
        );
        assert_eq!(
            world.instance_row_of(1),
            Some(2),
            "{what}: a rejected map leaves the previous map in force"
        );
        assert_eq!(
            world.instance_row_of(0),
            None,
            "{what}: and must not half-apply the rejected request"
        );
    }

    // The world still steps and still publishes the surviving map.
    advance(&mut world, 5);
    let snapshot = world.read_bodies().expect("readback never faults");
    let after = world.read_instances().expect("readback never faults");
    assert_row(
        &after[2],
        &expected_row(&snapshot[1]),
        2,
        "the map in force still publishes after rejected authoring",
    );
    assert!(
        after[2].rows != before.rows,
        "and the body has moved since the earlier sample"
    );
}

#[test]
fn two_runs_publish_bit_identical_tables() {
    let Some(ctx) = context() else {
        return;
    };

    let bodies = drifting_bodies(5);
    let mapping = [
        ResidentInstanceMapping {
            body: 0,
            scene_row: 4,
        },
        ResidentInstanceMapping {
            body: 1,
            scene_row: 2,
        },
        ResidentInstanceMapping {
            body: 3,
            scene_row: 0,
        },
    ];

    let run = || {
        let mut world = GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(5))
            .expect("a supported scene");
        world.author_instance_rows(&mapping).expect("a valid map");
        advance(&mut world, 15);
        let rows = world.read_instances().expect("readback never faults");
        let snapshot = world.read_bodies().expect("readback never faults");
        (rows, snapshot)
    };

    let (first_rows, first_poses) = run();
    let (second_rows, second_poses) = run();
    assert_eq!(
        row_bits(&first_rows),
        row_bits(&second_rows),
        "two identical runs must publish bit-identical tables"
    );
    assert_eq!(
        pose_bits(&first_poses),
        pose_bits(&second_poses),
        "and the poses they mirror must be bit-identical too"
    );

    // The published table is the affine composition of the reported poses, so the
    // determinism above is determinism of the render-side artifact, not just of an
    // internal buffer.
    for mapping in mapping {
        assert_row(
            &first_rows[mapping.scene_row as usize],
            &expected_row(&first_poses[mapping.body as usize]),
            mapping.scene_row,
            "the published row is the pose recomposed",
        );
    }
}

#[test]
fn a_quarter_turn_publishes_the_rotation_columns_a_renderer_expects() {
    let Some(ctx) = context() else {
        return;
    };

    // One body, one row, posed by hand: 90° about +y maps +x to -z, so the first
    // column of the affine matrix must be (0, 0, -1) and the translation must sit
    // in the fourth column. This is the layout contract, checked on the device
    // rather than only in `instance.rs`'s unit tests.
    let orientation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    let position = Vec3::new(1.0, 2.0, 3.0);
    let bodies = vec![
        ResidentBody::solid_sphere(Vec3::ZERO, 0.5, 1000.0).with_pose(position, orientation),
        ResidentBody::solid_sphere(Vec3::new(10.0, 0.0, 0.0), 0.5, 1000.0),
    ];
    let mut world =
        GpuResidentRigidWorld::new(&ctx, &bodies, floating_config(2)).expect("a supported scene");
    world
        .author_instance_rows(&[ResidentInstanceMapping {
            body: 0,
            scene_row: 0,
        }])
        .expect("a valid map");
    world.step().expect("a supported scene never faults");

    let published = world.read_instances().expect("readback never faults");
    let row = published[0];
    let snapshot = world.read_bodies().expect("readback never faults");
    assert_row(
        &row,
        &expected_row(&snapshot[0]),
        0,
        "the device agrees with the host reference for a quarter turn",
    );
    let translation = [row.rows[0][3], row.rows[1][3], row.rows[2][3]];
    assert!(
        (translation[0] - snapshot[0].position.x).abs() <= TOLERANCE
            && (translation[1] - snapshot[0].position.y).abs() <= TOLERANCE
            && (translation[2] - snapshot[0].position.z).abs() <= TOLERANCE,
        "the translation must be the fourth column, got {translation:?}"
    );
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// Bodies in each measured scene, excluding the ground.
const BENCH_BODIES: usize = 10_000;

/// Frames discarded before measuring, to reach a steady state.
const BENCH_WARMUP: usize = 60;

/// Frames measured.
const BENCH_FRAMES: usize = 200;

/// A resting grid: every sphere sits on the ground a hair above contact.
fn bench_resting_bodies() -> Vec<ResidentBody> {
    bench_grid(0.5, 0.5)
}

/// An awake grid: two stacked layers, so every body is moving or in contact for the
/// whole measured window.
fn bench_awake_bodies() -> Vec<ResidentBody> {
    bench_grid(1.2, 2.6)
}

/// `BENCH_BODIES` spheres on a 100×100 grid at `low` or `high` height, plus a
/// halfspace, matching `resident_rigid_bench`'s scenes so the numbers here are
/// comparable with `# Measured cost`.
fn bench_grid(low: f32, high: f32) -> Vec<ResidentBody> {
    let mut bodies = Vec::with_capacity(BENCH_BODIES + 1);
    let side = 100_usize;
    let spacing = 1.05_f32;
    for index in 0..BENCH_BODIES {
        let x = (index % side) as f32 * spacing;
        let z = (index / side) as f32 * spacing;
        let layer = index / (BENCH_BODIES / 2);
        let height = if layer == 0 { low } else { high };
        bodies.push(ResidentBody::solid_sphere(
            Vec3::new(x, height, z),
            0.5,
            1000.0,
        ));
    }
    bodies.push(ResidentBody::halfspace(Vec3::Y, 0.0));
    bodies
}

/// Mean, P50 and P95 of `samples`, in milliseconds.
fn percentiles(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("finite frame times"));
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let pick = |quantile: f64| {
        let index = ((samples.len() as f64 - 1.0) * quantile).round() as usize;
        samples[index]
    };
    (mean, pick(0.50), pick(0.95))
}

/// Builds, warms up and measures one scene under one instance configuration,
/// printing a frame-time summary.
///
/// Every measured frame is followed by a device poll, so the reported time is a
/// complete frame — encode, submit and device execution — exactly as
/// `resident_rigid_bench` reports it. The poll is the instrument; the step path
/// itself still takes no host sync, which is asserted at the end.
fn measure_publish(
    label: &str,
    ctx: &GpuContext,
    bodies: &[ResidentBody],
    config: ResidentWorldConfig,
    mapping: Option<&[ResidentInstanceMapping]>,
) {
    let mut world = GpuResidentRigidWorld::new(ctx, bodies, config).expect("supported scene");
    if let Some(mapping) = mapping {
        world
            .author_instance_rows(mapping)
            .expect("the identity map over the scene's own bodies is valid");
    }
    println!(
        "{label}: {} bodies, instance capacity {}, device bytes {}",
        world.body_count(),
        world.instance_capacity(),
        world.device_bytes()
    );

    for _ in 0..BENCH_WARMUP {
        world.step().expect("no fault");
    }
    ctx.wait();

    let mut samples = Vec::with_capacity(BENCH_FRAMES);
    for _ in 0..BENCH_FRAMES {
        let start = Instant::now();
        world.step().expect("no fault");
        ctx.wait();
        samples.push(start.elapsed().as_secs_f64() * 1.0e3);
    }

    let (mean, p50, p95) = percentiles(&mut samples);
    println!("{label}: mean {mean:.3} ms, P50 {p50:.3} ms, P95 {p95:.3} ms");
    assert_eq!(
        world.host_sync_count(),
        0,
        "the measured loop must not synchronise"
    );
}

/// Measures what the publish pass costs at ten thousand bodies: the same scene with
/// no instance capacity, with the capacity but no map (no dispatch), and with every
/// body mapped to its own row (the maximum the pass can ever do).
#[test]
#[ignore = "measurement; run explicitly with --ignored --nocapture"]
fn ten_thousand_bodies_publish_cost() {
    let Some(ctx) = context() else {
        return;
    };
    println!("adapter: {}", ctx.adapter().get_info().name);

    let resting = bench_resting_bodies();
    let awake = bench_awake_bodies();
    let capacity = u32::try_from(BENCH_BODIES).expect("ten thousand fits in u32");
    let identity: Vec<ResidentInstanceMapping> = (0..capacity)
        .map(|index| ResidentInstanceMapping {
            body: index,
            scene_row: index,
        })
        .collect();

    let resting_awake_config = || ResidentWorldConfig {
        sleep_time: f32::MAX,
        ..ResidentWorldConfig::default()
    };

    for (name, bodies) in [("resting", &resting), ("awake", &awake)] {
        let base = if name == "awake" {
            resting_awake_config()
        } else {
            ResidentWorldConfig::default()
        };
        measure_publish(
            &format!("{name}/no-instances"),
            &ctx,
            bodies,
            ResidentWorldConfig {
                instance_capacity: 0,
                ..base
            },
            None,
        );
        measure_publish(
            &format!("{name}/capacity-unmapped"),
            &ctx,
            bodies,
            ResidentWorldConfig {
                instance_capacity: capacity,
                ..base
            },
            None,
        );
        measure_publish(
            &format!("{name}/capacity-mapped"),
            &ctx,
            bodies,
            ResidentWorldConfig {
                instance_capacity: capacity,
                ..base
            },
            Some(&identity),
        );
    }
}
