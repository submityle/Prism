//! Benchmark for the motion-matching query.
//!
//! Builds a 20,000-frame, 48-dimensional synthetic database and times 200
//! queries with `k = 8` twice: once with uniformly random queries, which have no
//! near neighbour and are therefore the hardest case for the early-abandon
//! cutoff, and once with queries that are a stored frame plus a small
//! perturbation, which is what real motion matching feeds the scan. Each line
//! prints ns/query and the mean match cost, so a query that finds nothing cannot
//! look fast.
//!
//! ```text
//! cargo run --release -p prism_anim_motion_matching --example mm_bench
//! ```
//!
//! The design budget is `0.15 ms` per character at `k = 8` and `dim <= 48`
//! (design section 15.5), that is `150_000` ns/query.
//!
//! Query time is reported as the cheapest timed chunk divided by the chunk
//! length, alongside the plain wall-clock average. The machine this runs on is
//! shared, and a heavily loaded core can inflate a wall-clock average several
//! times over; the cheapest chunk is the closest wall-clock estimate of the
//! uncontended cost, and the gap between the two numbers is the contention.

use std::io::Write;
use std::time::{Duration, Instant};

use prism_anim_core::{ClipId, Tick};
use prism_anim_motion_matching::{
    FeatureDescriptor, FeatureKind, FeatureSchema, FeatureVector, MotionDatabase, QueryOptions,
};

/// Frames loaded into the synthetic database.
const FRAMES: usize = 20_000;
/// Queries timed per measurement.
const QUERIES: usize = 200;
/// Frames per synthetic clip, so ticks stay increasing inside one clip.
const FRAMES_PER_CLIP: usize = 100;
/// Neighbours requested per query.
const NEIGHBOURS: usize = 8;
/// Queries per timed chunk; the cheapest chunk is reported as the estimate.
const CHUNK: usize = 5;
/// Raw value range of the synthetic features.
const VALUE_RANGE: f32 = 100.0;
/// Perturbation applied to a stored frame for the realistic query set.
const PERTURBATION: f32 = 30.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let schema = bench_schema();
    let dim = schema.dim();
    let mut state = 0x0bad_c0de_dead_beefu64;
    let mut raw_frames: Vec<Vec<f32>> = Vec::with_capacity(FRAMES);
    let mut database = MotionDatabase::with_capacity(schema, FRAMES);
    for index in 0..FRAMES {
        let values: Vec<f32> = (0..dim).map(|_| sample(&mut state)).collect();
        database.push_frame(
            FeatureVector::new(values.clone()),
            ClipId::new((index / FRAMES_PER_CLIP) as u32),
            Tick::new(index as i64 * 16_666),
        )?;
        raw_frames.push(values);
    }
    database.normalize()?;
    let options = QueryOptions::default().with_k(NEIGHBOURS);

    let uniform: Vec<FeatureVector> = (0..QUERIES)
        .map(|_| FeatureVector::new((0..dim).map(|_| sample(&mut state)).collect()))
        .collect();
    let near: Vec<FeatureVector> = (0..QUERIES)
        .map(|slot| {
            let base = &raw_frames[(slot * 97) % FRAMES];
            let values = base
                .iter()
                .map(|value| value + (unit_sample(&mut state) * 2.0 - 1.0) * PERTURBATION)
                .collect();
            FeatureVector::new(values)
        })
        .collect();

    for query in uniform.iter().take(3).chain(near.iter().take(3)) {
        let _ = database.query_top_k(query, options)?;
    }
    let (uniform_best, uniform_elapsed, uniform_cost) = measure(&database, &uniform, options)?;
    let (near_best, near_elapsed, near_cost) = measure(&database, &near, options)?;

    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "frames {FRAMES}, dim {dim}, queries {QUERIES}, k {NEIGHBOURS}, chunk {CHUNK}"
    )?;
    writeln!(
        out,
        "uniform queries: {:>9.1} ns/query best-of-chunk, {:>9.1} ns/query average (mean cost {uniform_cost:.3})",
        per_query(uniform_best, CHUNK),
        per_query(uniform_elapsed, QUERIES)
    )?;
    writeln!(
        out,
        "near queries   : {:>9.1} ns/query best-of-chunk, {:>9.1} ns/query average (mean cost {near_cost:.3})",
        per_query(near_best, CHUNK),
        per_query(near_elapsed, QUERIES)
    )?;
    writeln!(out, "design budget  : {:>9} ns/query", 150_000)?;
    Ok(())
}

/// `48` dimensions: `10` trajectory positions, `4` trajectory velocities, one
/// foot contact block and two hip-speed scalars.
fn bench_schema() -> FeatureSchema {
    const POSITION_NAMES: [&str; 10] = [
        "traj_00", "traj_01", "traj_02", "traj_03", "traj_04", "traj_05", "traj_06", "traj_07",
        "traj_08", "traj_09",
    ];
    const VELOCITY_NAMES: [&str; 4] = ["vel_00", "vel_01", "vel_02", "vel_03"];
    let mut descriptors = Vec::with_capacity(17);
    for (slot, name) in POSITION_NAMES.into_iter().enumerate() {
        let weight = 0.5 + slot as f32 * 0.25;
        descriptors.push(FeatureDescriptor::new(name, FeatureKind::Position).with_weight(weight));
    }
    for (slot, name) in VELOCITY_NAMES.into_iter().enumerate() {
        let weight = 1.5 - slot as f32 * 0.25;
        descriptors.push(FeatureDescriptor::new(name, FeatureKind::Velocity).with_weight(weight));
    }
    descriptors.push(FeatureDescriptor::new("foot_0", FeatureKind::FootContact).with_weight(0.0));
    descriptors.push(FeatureDescriptor::new("speed_0", FeatureKind::HipSpeed));
    descriptors.push(FeatureDescriptor::new("speed_1", FeatureKind::HipSpeed).with_weight(2.0));
    FeatureSchema::new(descriptors).expect("bench schema is valid")
}

/// One seeded sample in `[-VALUE_RANGE / 2, VALUE_RANGE / 2)`.
fn sample(state: &mut u64) -> f32 {
    (unit_sample(state) - 0.5) * VALUE_RANGE
}

/// One seeded sample in `[0, 1)`.
fn unit_sample(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 40) as f32) / 16_777_215.0
}

/// Times `queries` in chunks and returns the cheapest chunk, the total elapsed
/// time and the mean match cost.
fn measure(
    database: &MotionDatabase,
    queries: &[FeatureVector],
    options: QueryOptions,
) -> Result<(Duration, Duration, f32), Box<dyn std::error::Error>> {
    let overall = Instant::now();
    let mut best = Duration::MAX;
    let mut cost_sum = 0.0f32;
    let mut found = 0usize;
    for chunk in queries.chunks(CHUNK) {
        let start = Instant::now();
        for query in chunk {
            for result in database.query_top_k(query, options)? {
                cost_sum += result.cost;
                found += 1;
            }
        }
        best = best.min(start.elapsed());
    }
    let elapsed = overall.elapsed();
    let mean_cost = if found == 0 {
        0.0
    } else {
        cost_sum / found as f32
    };
    Ok((best, elapsed, mean_cost))
}

/// Nanoseconds per query over `count` queries.
fn per_query(elapsed: Duration, count: usize) -> f64 {
    elapsed.as_secs_f64() * 1.0e9 / count as f64
}
