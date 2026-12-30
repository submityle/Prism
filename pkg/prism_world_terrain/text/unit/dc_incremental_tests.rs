//! Unit tests for brick-local incremental dual-contouring re-extraction.
//!
//! Everything is checked from the outside through the public ABI, and the expected
//! values are re-derived here instead of being read back from the module under
//! test:
//!
//! * the brick partition covers the cell domain exactly once, with the far brick of
//!   each axis truncated rather than padded;
//! * a full store assembled from blocks is **bit-identical** to
//!   [`DualContouringMesh::build`] — positions and normals compared as
//!   `f32::to_bits`, plus indices and triangle order;
//! * the re-extraction set of a dirty report is exactly the one-layer brick closure
//!   recomputed by brute force here, clamped at the brick-grid edge and independent
//!   of the report's order and repetition;
//! * an independent from-scratch store on the mutated grid is the ground truth for
//!   *which* blocks actually changed, and that set is always covered by the planned
//!   closure — no missed brick, and retained blocks keep their exact previous block;
//! * a brick report and a sample change log plan the same closure;
//! * the four budgets each fail closed one unit below the measured demand, leaving
//!   the previously published store bit-identical;
//! * two incremental runs are bit-identical, including the `f32::to_bits` of every
//!   position and normal.

use super::*;
use alloc::vec::Vec;
use core::convert::Infallible;

/// Bricks are four cells wide on every axis, so the cell domain splits evenly.
const CELLS_PER_BRICK: u32 = 4;
/// Grid samples per axis; the sphere and both local blobs fit comfortably inside.
const DIMENSION: u32 = 17;
/// Cells per axis, one fewer than the samples.
const CELL_DIMENSION: u32 = DIMENSION - 1;
/// Bricks per axis for this fixture.
const BRICKS_PER_AXIS: u32 = CELL_DIMENSION / CELLS_PER_BRICK;
/// The blob centred between samples two and three, in doubled coordinates.
const BLOB_LOW: [i64; 3] = [5, 5, 5];
/// The blob centred between samples thirteen and fourteen.
const BLOB_HIGH: [i64; 3] = [27, 27, 27];

/// Failure of a test-driven invariant, or of the code under test.
enum TestError {
    /// The incremental extractor rejected an input the test expected it to accept.
    Incremental(DcIncrementalError),
    /// The reference full-grid extractor rejected the fixture.
    Contouring(DualContouringError),
    /// Baking or resampling the fixture failed.
    Volume(VolumeError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Incremental(error) => write!(formatter, "incremental error: {error:?}"),
            Self::Contouring(error) => write!(formatter, "contouring error: {error:?}"),
            Self::Volume(error) => write!(formatter, "volume error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<DcIncrementalError> for TestError {
    fn from(error: DcIncrementalError) -> Self {
        Self::Incremental(error)
    }
}

impl From<DualContouringError> for TestError {
    fn from(error: DualContouringError) -> Self {
        Self::Contouring(error)
    }
}

impl From<VolumeError> for TestError {
    fn from(error: VolumeError) -> Self {
        Self::Volume(error)
    }
}

impl From<VolumeBakeError<Infallible>> for TestError {
    fn from(error: VolumeBakeError<Infallible>) -> Self {
        match error {
            VolumeBakeError::Volume(error) => Self::Volume(error),
            VolumeBakeError::Sample(never) => match never {},
        }
    }
}

/// Returns `Err(Invariant)` when `condition` is false.
fn invariant(condition: bool, message: &'static str) -> Result<(), TestError> {
    if condition {
        Ok(())
    } else {
        Err(TestError::Invariant(message))
    }
}

/// A quadratic sphere plus up to two small quadratic blobs, in Q16.16 samples.
///
/// Each blob is an exact signed field of its own, so resampling one blob locally
/// leaves every other sample bitwise untouched.
struct Field {
    spec: SdfSpec,
    blobs: [Option<[i64; 3]>; 2],
}

impl SdfField for Field {
    type Error = Infallible;

    fn spec(&self) -> SdfSpec {
        self.spec
    }

    fn sample_q16(&self, coordinate: [u32; 3]) -> Result<i32, Self::Error> {
        let [x, y, z] = coordinate.map(i64::from);
        let mut distance = (x - 8) * (x - 8) + (y - 8) * (y - 8) + (z - 8) * (z - 8) - 30;
        for blob in self.blobs.iter().flatten() {
            let [bx, by, bz] = *blob;
            let doubled = (2 * x - bx) * (2 * x - bx)
                + (2 * y - by) * (2 * y - by)
                + (2 * z - bz) * (2 * z - bz);
            distance = distance.min(doubled - 6);
        }
        Ok((distance * 65_536) as i32)
    }
}

fn spec() -> Result<SdfSpec, TestError> {
    SdfSpec::new([DIMENSION; 3], CELLS_PER_BRICK, 1)
        .map_err(|_| TestError::Invariant("the fixture SDF specification is valid"))
}

fn field(blobs: [Option<[i64; 3]>; 2]) -> Result<Field, TestError> {
    Ok(Field {
        spec: spec()?,
        blobs,
    })
}

fn bake_limits() -> VolumeBakeLimits {
    VolumeBakeLimits {
        max_dimensions: [DIMENSION; 3],
        max_samples: (DIMENSION * DIMENSION * DIMENSION) as usize,
        max_bytes: (DIMENSION * DIMENSION * DIMENSION * 4) as usize,
    }
}

fn resample_limits() -> VolumeBakeLimits {
    VolumeBakeLimits {
        max_dimensions: [DIMENSION; 3],
        max_samples: 27,
        max_bytes: 27 * 4 + 4 * (DIMENSION * DIMENSION * DIMENSION) as usize,
    }
}

fn geometry() -> Result<DualContouringGeometry, TestError> {
    Ok(DualContouringGeometry::new([0; 3], [0; 3], [1000; 3], 1.0)?)
}

fn full_limits() -> DualContouringLimits {
    DualContouringLimits {
        max_cells: (CELL_DIMENSION * CELL_DIMENSION * CELL_DIMENSION) as usize,
        max_work_units: 100_000,
        max_vertices: 4096,
        max_triangles: 8192,
        max_bytes: 2_000_000,
    }
}

fn incremental_limits() -> DcIncrementalLimits {
    DcIncrementalLimits {
        max_bricks: (BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize,
        max_samples: 40_000,
        max_work_units: 1_000_000,
        max_bytes: 8_000_000,
    }
}

fn layout() -> Result<DcBrickLayout, TestError> {
    Ok(DcBrickLayout::new([CELL_DIMENSION; 3], CELLS_PER_BRICK)?)
}

fn brick(coords: [u32; 3]) -> DcBrickId {
    DcBrickId::new(coords)
}

fn sphere_grid() -> Result<SdfGrid, TestError> {
    Ok(SdfGrid::bake(&field([None, None])?, bake_limits())?)
}

/// Resamples one local box so `blobs` becomes the new field inside it.
fn resample(
    grid: &mut SdfGrid,
    blobs: [Option<[i64; 3]>; 2],
    min: [u32; 3],
    end: [u32; 3],
) -> Result<VolumeRegion, TestError> {
    let region = VolumeRegion::new(min, end)?;
    grid.resample(region, &field(blobs)?, resample_limits())?;
    Ok(region)
}

fn build_store(grid: &SdfGrid) -> Result<DcBrickStore, TestError> {
    Ok(DcBrickStore::build(
        grid,
        layout()?,
        geometry()?,
        incremental_limits(),
    )?)
}

/// The one-layer brick closure, recomputed here by brute force.
fn closure(dirty: &[DcBrickId]) -> Result<Vec<DcBrickId>, TestError> {
    let mut expected = Vec::new();
    for candidate in layout()?.all_bricks()? {
        let near = dirty.iter().any(|dirty| {
            let d = dirty.coords();
            let c = candidate.coords();
            (0..3).all(|axis| d[axis].abs_diff(c[axis]) <= 1)
        });
        if near {
            expected.push(candidate);
        }
    }
    // The plan publishes the closure in the brick identifier's canonical order, not
    // in lattice order, so the reference is sorted the same way before comparing.
    expected.sort_unstable();
    Ok(expected)
}

/// Asserts an assembled block surface is bit-identical to a full extraction.
fn same_surface(assembly: &DcBrickAssembly, mesh: &DualContouringMesh) -> Result<(), TestError> {
    invariant(
        assembly.vertex_count() == mesh.positions().len(),
        "assembled vertex count matches the full extraction",
    )?;
    invariant(
        assembly.triangle_count() == mesh.indices().len() / 3,
        "assembled triangle count matches the full extraction",
    )?;
    invariant(
        assembly.triangle_bricks().len() == assembly.triangle_count(),
        "every triangle names exactly one owning brick",
    )?;
    for (assembled, reference) in assembly.positions().iter().zip(mesh.positions()) {
        for axis in 0..3 {
            invariant(
                assembled[axis].to_bits() == reference[axis].to_bits(),
                "position bits match the full extraction",
            )?;
        }
    }
    for (assembled, reference) in assembly.normals().iter().zip(mesh.normals()) {
        for axis in 0..3 {
            invariant(
                assembled[axis].to_bits() == reference[axis].to_bits(),
                "normal bits match the full extraction",
            )?;
        }
    }
    for (assembled, reference) in assembly.indices().iter().zip(mesh.indices()) {
        invariant(
            assembled == reference,
            "index stream matches the full extraction",
        )?;
    }
    Ok(())
}

/// The bricks whose block actually changed, using a from-scratch store as truth.
fn changed_blocks(
    before: &DcBrickStore,
    after: &DcBrickStore,
) -> Result<Vec<DcBrickId>, TestError> {
    let mut changed = Vec::new();
    for candidate in layout()?.all_bricks()? {
        if before.block(candidate) != after.block(candidate) {
            changed.push(candidate);
        }
    }
    Ok(changed)
}

#[test]
fn cell_domain_is_partitioned_exactly_once() -> Result<(), TestError> {
    let layout = layout()?;
    invariant(
        layout.brick_dims() == [BRICKS_PER_AXIS; 3],
        "brick counts divide the cell domain evenly for this fixture",
    )?;
    invariant(
        layout.brick_count() == (BRICKS_PER_AXIS * BRICKS_PER_AXIS * BRICKS_PER_AXIS) as usize,
        "canonical brick count is the lattice volume",
    )?;
    let mut covered = 0u32;
    for (index, candidate) in layout.all_bricks()?.into_iter().enumerate() {
        invariant(
            layout.brick_index(candidate) == Some(index),
            "linear index round-trips through the brick lattice",
        )?;
        let cells = layout
            .cells_of(candidate)
            .ok_or(TestError::Invariant("a lattice brick has a cell box"))?;
        covered += cells
            .min()
            .iter()
            .zip(cells.end())
            .map(|(min, end)| end - min)
            .product::<u32>();
        let window = layout
            .sample_window(candidate)
            .ok_or(TestError::Invariant("a lattice brick has a sample window"))?;
        invariant(
            window
                .end()
                .iter()
                .zip([DIMENSION; 3])
                .all(|(end, dim)| *end <= dim),
            "a brick's sample window stays inside the sample domain",
        )?;
        invariant(
            window.min().iter().zip(cells.min()).all(|(a, b)| *a == b),
            "a brick's sample window starts at its first cell",
        )?;
    }
    invariant(
        covered == CELL_DIMENSION * CELL_DIMENSION * CELL_DIMENSION,
        "bricks partition the cell domain without overlap or padding",
    )?;
    let far = layout
        .from_index(layout.brick_count() - 1)
        .ok_or(TestError::Invariant("the last lattice index maps back"))?;
    invariant(
        layout
            .cells_of(far)
            .ok_or(TestError::Invariant("the far brick has a cell box"))?
            .end()
            == [CELL_DIMENSION; 3],
        "the far brick ends exactly at the cell domain edge",
    )
}

#[test]
fn full_store_assembly_matches_full_extraction() -> Result<(), TestError> {
    let grid = sphere_grid()?;
    let layout = layout()?;
    let store = build_store(&grid)?;
    invariant(store.is_complete(), "a full build extracts every brick")?;
    invariant(
        store.blocks().count() == layout.brick_count(),
        "every brick has exactly one non-empty block",
    )?;
    let assembly = store.assemble()?;
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&assembly, &mesh)?;
    invariant(
        assembly.revision() == grid.revision(),
        "the assembly reports the grid revision it solved",
    )?;
    let mut owned = alloc::vec![0usize; layout.brick_count()];
    for owner in assembly.triangle_bricks() {
        let index = layout
            .brick_index(*owner)
            .ok_or(TestError::Invariant("a triangle owner is on the lattice"))?;
        owned[index] += 1;
    }
    invariant(
        owned.iter().sum::<usize>() == assembly.triangle_count(),
        "triangle ownership is a partition of the index stream",
    )?;
    invariant(
        owned.contains(&0),
        "a sphere on a four-brick lattice leaves some bricks empty",
    )
}

#[test]
fn single_dirty_brick_reextracts_exactly_its_one_layer_closure() -> Result<(), TestError> {
    let mut grid = sphere_grid()?;
    let mut store = build_store(&grid)?;
    let before = store.clone();
    resample(&mut grid, [Some(BLOB_LOW), None], [1, 1, 1], [4, 4, 4])?;
    let dirty = [brick([0, 0, 0])];
    let output = store.refresh(&grid, &dirty, incremental_limits())?;
    let expected = closure(&dirty)?;
    invariant(
        output.replaced() == expected.as_slice(),
        "a single dirty brick re-extracts exactly its one-layer closure",
    )?;
    invariant(
        output.plan().dirty() == dirty.as_slice(),
        "the plan reports the canonical dirty set",
    )?;
    invariant(
        output.retained().count() == layout()?.brick_count() - expected.len(),
        "the retained set is the complement of the closure",
    )?;
    for retained in output.retained() {
        invariant(
            store.block(retained) == before.block(retained),
            "a retained brick keeps its exact previous block",
        )?;
    }
    // Independent truth: a from-scratch store on the mutated grid.
    let fresh = build_store(&grid)?;
    let changed = changed_blocks(&before, &fresh)?;
    invariant(
        !changed.is_empty(),
        "the local blob actually moved the surface",
    )?;
    for moved in &changed {
        invariant(
            output.plan().is_reextracted(*moved),
            "every block that actually changed is inside the closure",
        )?;
    }
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&store.assemble()?, &mesh)
}

#[test]
fn corner_dirty_bricks_clamp_and_never_miss_a_changed_block() -> Result<(), TestError> {
    let mut grid = sphere_grid()?;
    let mut store = build_store(&grid)?;
    let before = store.clone();
    resample(&mut grid, [Some(BLOB_LOW), None], [1, 1, 1], [4, 4, 4])?;
    resample(
        &mut grid,
        [Some(BLOB_LOW), Some(BLOB_HIGH)],
        [12, 12, 12],
        [15, 15, 15],
    )?;
    // Two bricks in opposite corners of the lattice, so both closures clamp.
    let dirty = [brick([0, 0, 0]), brick([3, 3, 3])];
    let output = store.refresh(&grid, &dirty, incremental_limits())?;
    let expected = closure(&dirty)?;
    invariant(
        expected.len() == 16,
        "a clamped corner closure is a two-by-two-by-two corner block",
    )?;
    invariant(
        output.replaced() == expected.as_slice(),
        "boundary bricks expand conservatively against the lattice edge",
    )?;
    invariant(
        output.replaced().len() < layout()?.brick_count(),
        "a clamped closure is still a strict subset of the lattice",
    )?;
    let fresh = build_store(&grid)?;
    for moved in changed_blocks(&before, &fresh)? {
        invariant(
            output.plan().is_reextracted(moved),
            "no changed block is missed at a lattice boundary",
        )?;
    }
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&store.assemble()?, &mesh)
}

#[test]
fn no_dirty_bricks_reextract_nothing() -> Result<(), TestError> {
    let grid = sphere_grid()?;
    let mut store = build_store(&grid)?;
    let before = store.clone();
    let output = store.refresh(&grid, &[], incremental_limits())?;
    invariant(output.replaced().is_empty(), "nothing is replaced")?;
    invariant(output.plan().dirty().is_empty(), "the dirty set is empty")?;
    invariant(
        output.retained().count() == layout()?.brick_count(),
        "every brick is retained",
    )?;
    let stats = output.stats();
    invariant(
        stats.bricks == 0
            && stats.samples == 0
            && stats.cells == 0
            && stats.work_units == 0
            && stats.vertices == 0
            && stats.triangles == 0
            && stats.peak_bytes == 0,
        "an empty dirty report costs no work",
    )?;
    invariant(
        store.fingerprint() == before.fingerprint(),
        "an empty dirty report leaves every block bit-identical",
    )?;
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&store.assemble()?, &mesh)
}

#[test]
fn sparse_far_apart_dirty_bricks_form_a_union_and_ignore_order() -> Result<(), TestError> {
    let mut grid = sphere_grid()?;
    let pristine = build_store(&grid)?;
    resample(&mut grid, [Some(BLOB_LOW), None], [1, 1, 1], [4, 4, 4])?;
    resample(
        &mut grid,
        [Some(BLOB_LOW), Some(BLOB_HIGH)],
        [12, 12, 12],
        [15, 15, 15],
    )?;
    let low = brick([0, 0, 0]);
    let high = brick([3, 3, 3]);
    let mut forward = pristine.clone();
    let first = forward.refresh(&grid, &[low, high], incremental_limits())?;
    let mut shuffled = pristine;
    let second = shuffled.refresh(&grid, &[high, low, high, low, high], incremental_limits())?;
    let expected = closure(&[low, high])?;
    invariant(
        first.replaced() == expected.as_slice(),
        "two far dirty bricks plan the union of both closures",
    )?;
    invariant(
        first.plan() == second.plan(),
        "the plan ignores report order and repetition",
    )?;
    invariant(
        first.stats() == second.stats(),
        "the work accounting ignores report order",
    )?;
    invariant(
        forward.fingerprint() == shuffled.fingerprint(),
        "both orders publish the same blocks",
    )?;
    invariant(
        forward.assemble()? == shuffled.assemble()?,
        "both orders assemble the same surface",
    )?;
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&forward.assemble()?, &mesh)
}

#[test]
fn brick_report_and_change_log_plan_the_same_closure() -> Result<(), TestError> {
    let mut grid = sphere_grid()?;
    let pristine = build_store(&grid)?;
    let low = resample(&mut grid, [Some(BLOB_LOW), None], [1, 1, 1], [4, 4, 4])?;
    let high = resample(
        &mut grid,
        [Some(BLOB_LOW), Some(BLOB_HIGH)],
        [12, 12, 12],
        [15, 15, 15],
    )?;
    let layout = layout()?;
    // Re-derive the bricks a change log touches: a changed sample reaches the cells
    // that read it as a corner, and every brick spanned by those cells is dirty.
    let touched = |region: VolumeRegion| -> Result<Vec<DcBrickId>, TestError> {
        let mut bricks = Vec::new();
        let min = region.min();
        let end = region.end();
        for z in min[2].saturating_sub(1)..end[2] {
            for y in min[1].saturating_sub(1)..end[1] {
                for x in min[0].saturating_sub(1)..end[0] {
                    let owner = layout
                        .brick_of_cell([x, y, z])
                        .ok_or(TestError::Invariant("a touched cell is on the lattice"))?;
                    bricks.push(owner);
                }
            }
        }
        bricks.sort_unstable();
        bricks.dedup();
        Ok(bricks)
    };
    invariant(
        touched(low)?.as_slice() == [brick([0, 0, 0])],
        "the low blob's change log touches exactly one brick",
    )?;
    let mut both = touched(low)?;
    both.extend(touched(high)?);
    both.sort_unstable();
    both.dedup();
    let from_log = layout.plan_from_samples(&[low, high])?;
    invariant(
        from_log == layout.plan(&both)?,
        "a sample change log plans the same closure as its brick report",
    )?;
    invariant(
        from_log.reextract() == closure(&both)?.as_slice(),
        "the change-log closure is the brute-force one-layer closure",
    )?;
    let mut from_bricks = pristine.clone();
    from_bricks.refresh(&grid, &both, incremental_limits())?;
    let mut from_samples = pristine;
    from_samples.refresh_from_samples(&grid, &[low, high], incremental_limits())?;
    invariant(
        from_bricks.fingerprint() == from_samples.fingerprint(),
        "both dirty-report forms publish the same blocks",
    )?;
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&from_samples.assemble()?, &mesh)
}

#[test]
fn each_budget_minus_one_is_rejected_without_partial_publication() -> Result<(), TestError> {
    let mut grid = sphere_grid()?;
    let mut store = build_store(&grid)?;
    resample(&mut grid, [Some(BLOB_LOW), None], [1, 1, 1], [4, 4, 4])?;
    let dirty = [brick([0, 0, 0])];
    let published = store.refresh(&grid, &dirty, incremental_limits())?;
    let stats = published.stats();
    invariant(
        stats.bricks > 0 && stats.samples > 0 && stats.work_units > 0 && stats.peak_bytes > 0,
        "the measured demand is strictly positive on all four budgets",
    )?;
    let mut retry = store.clone();
    let mut tight = incremental_limits();
    tight.max_bricks = stats.bricks - 1;
    invariant(
        matches!(
            retry.refresh(&grid, &dirty, tight),
            Err(DcIncrementalError::BrickLimit)
        ),
        "one brick below the closure is rejected",
    )?;
    tight = incremental_limits();
    tight.max_samples = stats.samples - 1;
    invariant(
        matches!(
            retry.refresh(&grid, &dirty, tight),
            Err(DcIncrementalError::SampleLimit)
        ),
        "one sample below the window demand is rejected",
    )?;
    tight = incremental_limits();
    tight.max_work_units = stats.work_units - 1;
    invariant(
        matches!(
            retry.refresh(&grid, &dirty, tight),
            Err(DcIncrementalError::WorkLimit)
        ),
        "one work unit below the demand is rejected",
    )?;
    tight = incremental_limits();
    tight.max_bytes = stats.peak_bytes - 1;
    invariant(
        matches!(
            retry.refresh(&grid, &dirty, tight),
            Err(DcIncrementalError::ByteLimit)
        ),
        "one byte below the payload demand is rejected",
    )?;
    // A rejected publication changes nothing: no block, no revision, no surface.
    invariant(
        retry.fingerprint() == store.fingerprint(),
        "a rejected publication leaves every block bit-identical",
    )?;
    invariant(
        retry.assemble()? == store.assemble()?,
        "a rejected publication leaves the published surface unchanged",
    )?;
    // The exact demand is admitted, which proves the checks are not off by one in
    // the accepting direction either.
    let exact = DcIncrementalLimits {
        max_bricks: stats.bricks,
        max_samples: stats.samples,
        max_work_units: stats.work_units,
        max_bytes: stats.peak_bytes,
    };
    let admitted = retry.refresh(&grid, &dirty, exact)?;
    invariant(
        admitted.stats() == stats,
        "the exact demand reproduces the measured statistics",
    )?;
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&retry.assemble()?, &mesh)
}

#[test]
fn two_incremental_runs_are_bit_identical() -> Result<(), TestError> {
    let mut grid = sphere_grid()?;
    let mut first = build_store(&grid)?;
    let mut second = build_store(&grid)?;
    resample(
        &mut grid,
        [Some(BLOB_LOW), Some(BLOB_HIGH)],
        [1, 1, 1],
        [4, 4, 4],
    )?;
    let dirty = [brick([0, 0, 0]), brick([1, 1, 1])];
    let left = first.refresh(&grid, &dirty, incremental_limits())?;
    let right = second.refresh(&grid, &dirty, incremental_limits())?;
    invariant(left == right, "two runs plan and account identically")?;
    invariant(
        first.fingerprint() == second.fingerprint(),
        "two runs publish bit-identical blocks",
    )?;
    let left_assembly = first.assemble()?;
    let right_assembly = second.assemble()?;
    invariant(
        left_assembly == right_assembly,
        "two runs assemble the same surface",
    )?;
    for (a, b) in left_assembly
        .positions()
        .iter()
        .zip(right_assembly.positions())
    {
        for axis in 0..3 {
            invariant(
                a[axis].to_bits() == b[axis].to_bits(),
                "vertex positions are bit-identical across runs",
            )?;
        }
    }
    for (a, b) in left_assembly.normals().iter().zip(right_assembly.normals()) {
        for axis in 0..3 {
            invariant(
                a[axis].to_bits() == b[axis].to_bits(),
                "vertex normals are bit-identical across runs",
            )?;
        }
    }
    let mesh = DualContouringMesh::build(&grid, geometry()?, full_limits())?;
    same_surface(&left_assembly, &mesh)
}

#[test]
fn foreign_grid_and_stray_brick_are_rejected() -> Result<(), TestError> {
    let grid = sphere_grid()?;
    let mut store = build_store(&grid)?;
    invariant(
        matches!(
            store.refresh(
                &grid,
                &[brick([BRICKS_PER_AXIS, 0, 0])],
                incremental_limits()
            ),
            Err(DcIncrementalError::BrickOutOfBounds)
        ),
        "a brick off the lattice is rejected",
    )?;
    // A grid with a different cell domain cannot be refreshed against this layout.
    let other = SdfGrid::bake(
        &Field {
            spec: SdfSpec::new([DIMENSION - 1; 3], CELLS_PER_BRICK, 1)
                .map_err(|_| TestError::Invariant("the second fixture spec is valid"))?,
            blobs: [None, None],
        },
        bake_limits(),
    )?;
    invariant(
        matches!(
            store.refresh(&other, &[brick([0, 0, 0])], incremental_limits()),
            Err(DcIncrementalError::GridMismatch)
        ),
        "a grid whose cell domain differs is rejected",
    )?;
    // A change region outside the sample domain is rejected rather than clamped.
    let outside = VolumeRegion::new([0, 0, 0], [DIMENSION + 1, 1, 1])?;
    invariant(
        matches!(
            layout()?.plan_from_samples(&[outside]),
            Err(DcIncrementalError::SampleRegionOutOfBounds)
        ),
        "a change region outside the sample domain is rejected",
    )
}
