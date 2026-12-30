//! Wall-clock comparison of the broad phase with an exhaustive sphere-by-cell
//! scan over the same resident set.
//!
//! Both sides use exactly the same inclusive-AABB overlap predicate, so the pair
//! counts must agree; the count assertion is the soundness check, the timing
//! difference is the performance claim. Run with:
//!
//! ```text
//! cargo test -p prism_world_physics_bridge --offline --test sdf_broad_phase_bench \
//!     -- --ignored --nocapture
//! ```
//!
//! Numbers are from the unoptimized `test` profile on purpose: the harness is
//! meant to run inside the normal verification command, not to flatter the
//! implementation with `--release`.

use std::io::{self, Write};
use std::time::Instant;

use prism_world_physics_bridge::{
    SdfBroadPhase, SdfBroadPhaseCell, SdfBroadPhaseConfig, SdfBroadPhaseLimits, SdfBroadPhaseSphere,
};
use prism_world_residency::BrickCoord;

const BRICK_EDGE_MM: i64 = 1_024;
const GRID_EDGE_MM: u32 = 2_048;
const BRICKS_X: i64 = 20;
const BRICKS_Y: i64 = 4;
const BRICKS_Z: i64 = 20;
const SPHERES_PER_AXIS: i64 = 8;
const SPHERE_RADIUS_MM: u32 = 300;
const PADDING_MM: u32 = 100;
const ITERATIONS: usize = 3;

fn cells() -> Vec<SdfBroadPhaseCell> {
    let mut cells = Vec::with_capacity((BRICKS_X * BRICKS_Y * BRICKS_Z) as usize);
    let mut id = 0_u32;
    for z in 0..BRICKS_Z {
        for y in 0..BRICKS_Y {
            for x in 0..BRICKS_X {
                let min = [x * BRICK_EDGE_MM, y * BRICK_EDGE_MM, z * BRICK_EDGE_MM];
                let max = min.map(|value| value + BRICK_EDGE_MM - 1);
                let coord = BrickCoord::new(
                    i32::try_from(x).expect("x"),
                    i32::try_from(y).expect("y"),
                    i32::try_from(z).expect("z"),
                    0,
                );
                cells.push(SdfBroadPhaseCell::new(id, coord, min, max));
                id += 1;
            }
        }
    }
    cells
}

fn spheres() -> Vec<SdfBroadPhaseSphere> {
    let mut spheres = Vec::with_capacity((SPHERES_PER_AXIS.pow(3)) as usize);
    let mut id = 0_u32;
    // Spread over the full brick volume: 2.5 m spacing in x/z, 0.5 m in y.
    let step_xz = 2_500_i64;
    let step_y = (BRICKS_Y * BRICK_EDGE_MM) / SPHERES_PER_AXIS;
    for z in 0..SPHERES_PER_AXIS {
        for y in 0..SPHERES_PER_AXIS {
            for x in 0..SPHERES_PER_AXIS {
                let center = [
                    x * step_xz + 200,
                    y * step_y + step_y / 2,
                    z * step_xz + 200,
                ];
                spheres.push(
                    SdfBroadPhaseSphere::new(id, center, SPHERE_RADIUS_MM).padded(PADDING_MM),
                );
                id += 1;
            }
        }
    }
    spheres
}

fn overlaps(min: [i64; 3], max: [i64; 3], cell: &SdfBroadPhaseCell) -> bool {
    (0..3).all(|axis| min[axis] <= cell.max_mm[axis] && max[axis] >= cell.min_mm[axis])
}

/// Exhaustive reference: every sphere against every resident cell.
fn brute_force(cells: &[SdfBroadPhaseCell], spheres: &[SdfBroadPhaseSphere]) -> usize {
    let mut pairs = 0_usize;
    for sphere in spheres {
        let reach = i64::from(sphere.radius_mm + sphere.padding_mm);
        let min = sphere.center_mm.map(|value| value - reach);
        let max = sphere.center_mm.map(|value| value + reach);
        for cell in cells {
            if overlaps(min, max, cell) {
                pairs += 1;
            }
        }
    }
    pairs
}

#[test]
#[ignore = "wall-clock comparison; run with --ignored --nocapture"]
fn broad_phase_reduces_the_candidate_cross_product() {
    let cells = cells();
    let spheres = spheres();
    let mut best_build = u128::MAX;
    let mut best_query = u128::MAX;
    let mut candidates = 0_usize;
    let mut report = None;

    for _ in 0..ITERATIONS {
        let mut phase = SdfBroadPhase::new(
            SdfBroadPhaseConfig::new(GRID_EDGE_MM),
            SdfBroadPhaseLimits::new(4_096, 4_096, 32, 1 << 20, 1 << 22),
        )
        .expect("broad phase");

        let start = Instant::now();
        phase.update(&cells).expect("update");
        best_build = best_build.min(start.elapsed().as_nanos());

        let start = Instant::now();
        candidates = phase.query(&spheres).expect("query").len();
        best_query = best_query.min(start.elapsed().as_nanos());
        report = Some(phase.report());
    }

    let start = Instant::now();
    let brute = brute_force(&cells, &spheres);
    let best_brute = start.elapsed().as_nanos();

    let report = report.expect("report");
    // Same predicate on both sides, so the exhaustive count and the deduplicated
    // candidate count must agree exactly.
    assert_eq!(candidates, brute);

    let cross_product = cells.len() * spheres.len();
    assert!(candidates > 0);
    let mut out = io::stdout();
    writeln!(
        out,
        "SDF broad phase benchmark (unoptimized test profile, best of {ITERATIONS})"
    )
    .expect("stdout");
    writeln!(
        out,
        "  resident cells      : {} ({}x{}x{} bricks, {} mm edge)",
        cells.len(),
        BRICKS_X,
        BRICKS_Y,
        BRICKS_Z,
        BRICK_EDGE_MM
    )
    .expect("stdout");
    writeln!(out, "  spheres             : {}", spheres.len()).expect("stdout");
    writeln!(
        out,
        "  grid edge / buckets : {} mm / {} ({} occupied)",
        GRID_EDGE_MM, report.buckets, report.grid_cells
    )
    .expect("stdout");
    writeln!(out, "  exhaustive pairs    : {cross_product}").expect("stdout");
    writeln!(out, "  candidate pairs     : {candidates}").expect("stdout");
    writeln!(
        out,
        "  pair reduction      : {:.1}x fewer candidates",
        cross_product as f64 / candidates as f64
    )
    .expect("stdout");
    writeln!(out, "  brute scan          : {} us", best_brute / 1_000).expect("stdout");
    writeln!(
        out,
        "  broad phase build   : {} us (update once over {} cells)",
        best_build / 1_000,
        report.cells
    )
    .expect("stdout");
    writeln!(
        out,
        "  broad phase query   : {} us ({} probes + {} scans = {} work)",
        best_query / 1_000,
        report.probes,
        report.scanned,
        report.work
    )
    .expect("stdout");
    writeln!(
        out,
        "  query speedup       : {:.1}x over the exhaustive scan",
        best_brute as f64 / best_query.max(1) as f64
    )
    .expect("stdout");
    std::hint::black_box((candidates, brute, best_build));
}
