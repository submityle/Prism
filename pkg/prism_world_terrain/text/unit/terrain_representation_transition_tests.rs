//! Unit tests for the terrain representation transition layer: the switch
//! contract, the two transition policies, and the atomicity of the commit.
//!
//! Every claim below is checked from the outside through the public ABI, and the
//! key numbers are re-derived here from the shipped closed forms instead of being
//! read back from the module:
//!
//! * a heightfield surface's boundary row is *derived* from its own baked lattice,
//!   sample for sample and bit for bit, on all four edges - so the heightfield
//!   side of a seam can never be supplied from outside;
//! * a shared-vertex switch identifies every paired sample onto one pool and
//!   emits no triangle: both sides find their own boundary vertex in the pool with
//!   `f32` equality, so a crack is structurally impossible;
//! * a generated band emits exactly `3 * S * (2^d - 1)` triangles and
//!   `S * (2^(d+1) - 1) + (d + 1)` pooled vertices, measured against the shipped
//!   statistics and re-derived from `S` and `d`;
//! * the two policies are mutually exclusive on one edge: a pool has zero
//!   triangles and disjoint-pair identification, a band has zero shared vertices
//!   and disjoint maps, so no edge is stitched twice;
//! * `A -> B -> A` rebuilds the first seam bit for bit, because neither
//!   representation is reconstructed from the previous step;
//! * every budget field, minus one, is refused, and a refused switch leaves both
//!   the region and the caller's buffers bitwise untouched;
//! * two runs of the same sequence are bitwise identical.
//!
//! Kept outside `src/` per `docs/CODE_RULES.md`; `src/lib.rs` wires this file in
//! with `#[cfg(test)] #[path = "../text/unit/terrain_representation_transition_tests.rs"]`.

use super::*;

use alloc::vec::Vec;

/// The six cube faces, in declaration order.
const FACES: [CubeFace; 6] = [
    CubeFace::PositiveX,
    CubeFace::NegativeX,
    CubeFace::PositiveY,
    CubeFace::NegativeY,
    CubeFace::PositiveZ,
    CubeFace::NegativeZ,
];

/// The four face edges, in `planet_mesh` sampling order.
const EDGES: [TileEdge; 4] = [
    TileEdge::West,
    TileEdge::East,
    TileEdge::South,
    TileEdge::North,
];

/// The edge every switch test stitches.
const EDGE: TileEdge = TileEdge::South;

/// Failure of a test-driven invariant, or of the code under test.
enum TestError {
    /// The transition layer rejected an input the test expected it to accept.
    Transition(RepresentationTransitionError),
    /// The shipped seam surface rejected an input the test expected it to accept.
    Seam(FaceSeamError),
    /// The shipped tile table rejected a key the test built.
    Tile(TileError),
    /// The shipped cube-sphere map rejected a coordinate the test built.
    Sphere(CubeSphereError),
    /// The shipped representation contract rejected a spec the test built.
    Representation(RepresentationError),
    /// The shipped bake rejected a fixture the test built.
    Bake(BakeError<core::convert::Infallible>),
    /// The shipped encoder rejected the fixture's samples.
    Import(HeightfieldImportError),
    /// A checked invariant does not hold.
    Invariant(&'static str),
}

// The runtime prints a failing test's `Debug` output, so the message carries the
// underlying error instead of a bare variant name.
impl core::fmt::Debug for TestError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Transition(error) => write!(formatter, "transition error: {error:?}"),
            Self::Seam(error) => write!(formatter, "seam error: {error:?}"),
            Self::Tile(error) => write!(formatter, "tile error: {error:?}"),
            Self::Sphere(error) => write!(formatter, "cube-sphere error: {error:?}"),
            Self::Representation(error) => write!(formatter, "representation error: {error:?}"),
            Self::Bake(error) => write!(formatter, "bake error: {error:?}"),
            Self::Import(error) => write!(formatter, "heightfield import error: {error:?}"),
            Self::Invariant(message) => write!(formatter, "invariant violated: {message}"),
        }
    }
}

impl From<RepresentationTransitionError> for TestError {
    fn from(error: RepresentationTransitionError) -> Self {
        Self::Transition(error)
    }
}

impl From<FaceSeamError> for TestError {
    fn from(error: FaceSeamError) -> Self {
        Self::Seam(error)
    }
}

impl From<TileError> for TestError {
    fn from(error: TileError) -> Self {
        Self::Tile(error)
    }
}

impl From<CubeSphereError> for TestError {
    fn from(error: CubeSphereError) -> Self {
        Self::Sphere(error)
    }
}

impl From<RepresentationError> for TestError {
    fn from(error: RepresentationError) -> Self {
        Self::Representation(error)
    }
}

impl From<BakeError<core::convert::Infallible>> for TestError {
    fn from(error: BakeError<core::convert::Infallible>) -> Self {
        Self::Bake(error)
    }
}

impl From<HeightfieldImportError> for TestError {
    fn from(error: HeightfieldImportError) -> Self {
        Self::Import(error)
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

/// Generous budgets; a test that is about a budget tightens exactly one field.
fn limits() -> FaceSeamLimits {
    FaceSeamLimits {
        max_vertices: 1 << 20,
        max_triangles: 1 << 20,
        max_work_units: 1 << 24,
        max_bytes: 1 << 26,
        max_abs_coordinate: 8.0,
        max_seam_gap: 0.0,
        min_normal_cos: 0.999,
    }
}

/// The raw bits of a position, for no-epsilon comparisons.
fn bits(position: [f32; 3]) -> [u32; 3] {
    position.map(f32::to_bits)
}

/// The raw bits of a whole stream.
fn stream_bits(stream: &[[f32; 3]]) -> Vec<[u32; 3]> {
    stream.iter().map(|position| bits(*position)).collect()
}

/// The bits of everything a switch published into the caller's stream.
fn published(out: &TransitionBuffers) -> (Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
    (
        stream_bits(out.positions()),
        stream_bits(out.normals()),
        out.indices().to_vec(),
    )
}

/// The bits of a surface, so a refused switch can be compared bit for bit.
fn surface_bits(surface: &RegionSurface) -> (Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
    (
        stream_bits(surface.positions()),
        stream_bits(surface.normals()),
        surface.indices().to_vec(),
    )
}

/// The next representable `f32` below `value`, for a positive `value`.
fn next_down(value: f32) -> f32 {
    f32::from_bits(value.to_bits() - 1)
}

/// The dot product of two vectors.
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The cross product of two vectors.
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The distance between two points.
fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let delta = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    libm::sqrtf(dot(delta, delta))
}

/// The unit vector along `vector`.
fn unit(vector: [f32; 3]) -> [f32; 3] {
    let length = libm::sqrtf(dot(vector, vector));
    if length > 0.0 {
        [vector[0] / length, vector[1] / length, vector[2] / length]
    } else {
        vector
    }
}

/// The face-local coordinate of lattice sample `index` of `segments` cells.
fn axis(index: usize, segments: u32) -> f32 {
    2.0 * index as f32 / segments as f32 - 1.0
}

/// The lattice offsets of one edge's samples, in [`FaceSeamRow`] order.
fn edge_offsets(edge: TileEdge, side: usize) -> Vec<usize> {
    let last = side - 1;
    (0..side)
        .map(|index| match edge {
            TileEdge::West => index * side,
            TileEdge::East => index * side + last,
            TileEdge::South => index,
            TileEdge::North => last * side + index,
        })
        .collect()
}

/// Positions, normals and triangle indices of a square lattice.
type Lattice = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>);

/// A square lattice of unit-sphere samples on one cube face, `z * side + x` order.
fn sphere_lattice(face: CubeFace, lod: u32) -> Result<Lattice, TestError> {
    let segments = 1u32 << lod;
    let side = segments as usize + 1;
    let mut positions = Vec::new();
    for z in 0..side {
        for x in 0..side {
            let uv = FaceUv::new(face, axis(x, segments), axis(z, segments))?;
            positions.push(face_uv_to_direction(uv).components());
        }
    }
    let normals = positions.clone();
    let mut indices = Vec::new();
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let base = (z * side + x) as u32;
            let step = side as u32;
            indices.extend_from_slice(&[
                base,
                base + step,
                base + 1,
                base + 1,
                base + step,
                base + step + 1,
            ]);
        }
    }
    Ok((positions, normals, indices))
}

/// A heightfield region on a sphere lattice, stitched across `edge`.
fn sphere_region(tile: TileKey, edge: TileEdge) -> Result<RegionSurface, TestError> {
    let (positions, normals, indices) = sphere_lattice(tile.face(), u32::from(tile.level()))?;
    Ok(RegionSurface::heightfield(
        tile, positions, normals, indices, edge,
    )?)
}

/// The neighbour's row for the paired edge, sampled from `row`'s own samples.
///
/// The paired edge walks the same lattice points in the opposite direction when
/// the pairing is mirrored, so this is the row a neighbour that samples the same
/// points would publish - bitwise, since every sample is copied, not recomputed.
fn paired_row(row: &FaceSeamRow, lod: u32) -> Result<FaceSeamRow, TestError> {
    let pairing = face_seam_neighbor(row.edge());
    let reversed = pairing.orientation().reversed();
    let source_segments = row.segments();
    let target_segments = 1u32 << lod;
    if target_segments == 0 || !source_segments.is_multiple_of(target_segments) {
        return Err(TestError::Invariant("the row lattice refines the target"));
    }
    let stride = source_segments / target_segments;
    let mut vertices = Vec::new();
    for index in 0..=target_segments {
        let mirrored = if reversed {
            target_segments - index
        } else {
            index
        };
        let sample = row
            .vertices()
            .get((mirrored * stride) as usize)
            .ok_or(TestError::Invariant("the paired sample is in range"))?;
        vertices.push(*sample);
    }
    Ok(FaceSeamRow::new(pairing.face_edge(), lod, vertices)?)
}

/// The same row with every position nudged and every normal tilted, so the weld's
/// gap and normal admission have something to measure.
fn perturbed_row(row: &FaceSeamRow, edge: FaceEdge, shift: f32) -> Result<FaceSeamRow, TestError> {
    let mut vertices = Vec::new();
    for sample in row.vertices() {
        vertices.push(FaceSeamVertex {
            position: [
                sample.position[0] + shift,
                sample.position[1],
                sample.position[2],
            ],
            normal: [0.6, 0.8, 0.0],
        });
    }
    Ok(FaceSeamRow::new(edge, row.lod(), vertices)?)
}

/// A coarse row for the same edge: the same lattice parameters, but with the
/// vertices placed where a coarser block's own dual vertices sit.
///
/// A band is only meaningful when the two rails are *different* curves: a coarse
/// rail that merely subsamples the fine one leaves zero-area triangles at the
/// T-junctions, which the shipped ladder refuses. A decimated block publishes its
/// boundary vertices from its own (coarser) cells, so they are offset laterally
/// within the face by a fraction of a cell and radially by the height error. The
/// lateral component dominates so that the band triangles keep a well-defined
/// facing; a purely radial offset would leave them edge-on to the surface.
fn coarse_row(
    row: &FaceSeamRow,
    lod: u32,
    lateral: f32,
    radial: f32,
) -> Result<FaceSeamRow, TestError> {
    let paired = paired_row(row, lod)?;
    let count = paired.vertices().len();
    if count < 2 {
        return Err(TestError::Invariant("a coarse row has two samples"));
    }
    let mut vertices = Vec::new();
    for (index, sample) in paired.vertices().iter().enumerate() {
        let before = paired.vertices()[index.saturating_sub(1)];
        let after = paired.vertices()[(index + 1).min(count - 1)];
        let tangent = unit([
            after.position[0] - before.position[0],
            after.position[1] - before.position[1],
            after.position[2] - before.position[2],
        ]);
        let normal = unit(sample.normal);
        let inward = unit(cross(normal, tangent));
        vertices.push(FaceSeamVertex {
            position: [
                sample.position[0] + lateral * inward[0] + radial * normal[0],
                sample.position[1] + lateral * inward[1] + radial * normal[1],
                sample.position[2] + lateral * inward[2] + radial * normal[2],
            ],
            normal: sample.normal,
        });
    }
    Ok(FaceSeamRow::new(paired.edge(), lod, vertices)?)
}

/// A dual-contoured surface for `region`'s tile that keeps the region's boundary
/// row verbatim and lowers the interior, so the switch really changes geometry.
fn dual_contouring_from(
    region: &RegionSurface,
    edge: TileEdge,
) -> Result<RegionSurface, TestError> {
    let row = region
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let side = (1usize << region.lod()) + 1;
    let mut positions = region.positions().to_vec();
    for position in &mut positions {
        position[1] *= 0.5;
    }
    for (sample, offset) in edge_offsets(edge, side).iter().enumerate() {
        positions[*offset] = row
            .vertices()
            .get(sample)
            .ok_or(TestError::Invariant("the boundary sample is in range"))?
            .position;
    }
    Ok(RegionSurface::dual_contouring(
        region.tile(),
        positions,
        region.normals().to_vec(),
        region.indices().to_vec(),
    )?
    .with_boundary_row(row)?)
}

/// The largest absolute coordinate of the two rows, which bounds every pooled
/// vertex because a blend is a convex combination.
fn max_abs_coordinate(region: &FaceSeamRow, neighbor: &FaceSeamRow) -> f32 {
    let mut largest = 0.0f32;
    for row in [region, neighbor] {
        for sample in row.vertices() {
            for coordinate in sample.position {
                if coordinate.abs() > largest {
                    largest = coordinate.abs();
                }
            }
        }
    }
    largest
}

/// The tightest gap the weld measured over the paired samples.
fn measured_gap(region: &FaceSeamRow, neighbor: &FaceSeamRow) -> Result<f32, TestError> {
    let pairing = face_seam_neighbor(neighbor.edge());
    let mut largest = 0.0f32;
    for (index, sample) in neighbor.vertices().iter().enumerate() {
        let mapped = pairing.map_lattice(index as u32, neighbor.segments(), region.segments())?;
        let pooled = region
            .vertices()
            .get(mapped as usize)
            .ok_or(TestError::Invariant("the paired sample is in range"))?;
        let gap = distance(sample.position, pooled.position);
        if gap > largest {
            largest = gap;
        }
    }
    Ok(largest)
}

/// The smallest normal cosine the weld measured over the paired samples.
fn measured_cosine(region: &FaceSeamRow, neighbor: &FaceSeamRow) -> Result<f32, TestError> {
    let pairing = face_seam_neighbor(neighbor.edge());
    let mut smallest = 1.0f32;
    for (index, sample) in neighbor.vertices().iter().enumerate() {
        let mapped = pairing.map_lattice(index as u32, neighbor.segments(), region.segments())?;
        let pooled = region
            .vertices()
            .get(mapped as usize)
            .ok_or(TestError::Invariant("the paired sample is in range"))?;
        let cosine = dot(unit(sample.normal), unit(pooled.normal));
        if cosine < smallest {
            smallest = cosine;
        }
    }
    Ok(smallest)
}

/// A baked heightfield mesh and the spec it was baked from.
fn baked_mesh(tile: TileKey, side: usize) -> Result<(HeightfieldMesh, HeightfieldSpec), TestError> {
    let spec = HeightfieldSpec::new(side as u32, 1_000)?;
    let mut samples = Vec::new();
    for z in 0..side {
        for x in 0..side {
            samples.push(((x * x + z * z) * 10) as i16);
        }
    }
    let limits = BakeLimits {
        max_samples: 1 << 20,
        max_bytes: 1 << 26,
    };
    let field = HeightfieldTile::from_encoded_samples(tile, spec, 7, samples, limits)?;
    Ok((HeightfieldMesh::build(&field, [2.0, 2.0], limits)?, spec))
}

/// One traced switch sequence: everything a caller can observe, in bit form.
#[derive(Debug, PartialEq)]
struct Trace {
    /// The active representation after each step.
    states: Vec<RegionRepresentation>,
    /// The published pool bits after each step.
    pools: Vec<Vec<[u32; 3]>>,
    /// The published transition triangles after each step.
    triangles: Vec<Vec<u32>>,
    /// The region-side maps after each step.
    region_maps: Vec<Vec<u32>>,
    /// The neighbour-side maps after each step.
    neighbor_maps: Vec<Vec<u32>>,
    /// The transition triangle counts after each step.
    triangle_counts: Vec<usize>,
    /// The identified sample counts after each step.
    shared_counts: Vec<usize>,
    /// The pooled vertex counts after each step.
    pool_counts: Vec<usize>,
    /// The peak byte counts after each step.
    peak_bytes: Vec<usize>,
    /// The active surface after each step.
    surfaces: Vec<RegionSurface>,
}

/// Runs `X -> A -> B -> A` and records every observable, one fresh buffer per step.
fn trace_sequence() -> Result<Trace, TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let initial = RegionSurface::dual_contouring(
        tile,
        dual.positions().to_vec(),
        dual.normals().to_vec(),
        dual.indices().to_vec(),
    )?;
    let neighbor = paired_row(
        heightfield
            .boundary_row()
            .ok_or(TestError::Invariant("the heightfield publishes a row"))?,
        heightfield.lod(),
    )?;

    let mut state = RepresentationSwitchState::new(initial);
    let mut trace = Trace {
        states: Vec::new(),
        pools: Vec::new(),
        triangles: Vec::new(),
        region_maps: Vec::new(),
        neighbor_maps: Vec::new(),
        triangle_counts: Vec::new(),
        shared_counts: Vec::new(),
        pool_counts: Vec::new(),
        peak_bytes: Vec::new(),
        surfaces: Vec::new(),
    };
    for target in [heightfield.clone(), dual, heightfield] {
        let mut out = TransitionBuffers::new();
        let receipt = switch_representation(
            &mut state,
            target,
            &neighbor,
            TransitionBandPolicy::SharedVertices,
            limits(),
            &mut out,
        )?;
        trace.states.push(state.representation());
        let (positions, _normals, indices) = published(&out);
        trace.pools.push(positions);
        trace.triangles.push(indices);
        trace.region_maps.push(receipt.region_to_pool().to_vec());
        trace
            .neighbor_maps
            .push(receipt.neighbor_to_pool().to_vec());
        trace.triangle_counts.push(receipt.band_triangles());
        trace.shared_counts.push(receipt.shared_vertices());
        trace.pool_counts.push(receipt.pool_vertices());
        trace.peak_bytes.push(receipt.stats().peak_bytes);
        trace.surfaces.push(state.surface().clone());
    }
    Ok(trace)
}

#[test]
fn heightfield_row_is_derived_from_the_baked_lattice() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let side = 5usize;
    let (mesh, spec) = baked_mesh(tile, side)?;
    invariant(
        spec.samples_per_edge() == 5u32,
        "the fixture bakes the region's lattice",
    )?;
    invariant(
        mesh.positions().len() == side * side,
        "the bake covers the whole lattice",
    )?;
    for edge in EDGES {
        let surface = RegionSurface::heightfield(
            tile,
            mesh.positions().to_vec(),
            mesh.normals().to_vec(),
            mesh.indices().to_vec(),
            edge,
        )?;
        let row = surface
            .boundary_row()
            .ok_or(TestError::Invariant("a heightfield publishes a row"))?;
        invariant(row.lod() == 2, "the row is sampled at the region's LOD")?;
        invariant(row.edge().edge() == edge, "the row names its edge")?;
        invariant(row.vertices().len() == side, "the row covers the edge")?;
        for (sample, offset) in edge_offsets(edge, side).iter().enumerate() {
            let vertex = row
                .vertices()
                .get(sample)
                .ok_or(TestError::Invariant("the row sample is in range"))?;
            invariant(
                bits(vertex.position) == bits(mesh.positions()[*offset]),
                "the row position is the lattice position bit for bit",
            )?;
            invariant(
                bits(vertex.normal) == bits(mesh.normals()[*offset]),
                "the row normal is the lattice normal bit for bit",
            )?;
        }
    }
    Ok(())
}

#[test]
fn heightfield_lattice_must_match_the_region_lod() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let (positions, normals, indices) = sphere_lattice(tile.face(), 1)?;
    // A level-2 region owns a 5x5 lattice; a level-1 lattice is 3x3.
    let error = RegionSurface::heightfield(tile, positions, normals, indices, EDGE)
        .err()
        .ok_or(TestError::Invariant("a mismatched lattice is refused"))?;
    invariant(
        matches!(error, RepresentationTransitionError::NotASquareLattice),
        "the refusal names the lattice",
    )?;

    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let (positions, normals, indices) = sphere_lattice(tile.face(), 2)?;
    let mut truncated = positions;
    truncated.pop();
    let error = RegionSurface::heightfield(tile, truncated, normals, indices, EDGE)
        .err()
        .ok_or(TestError::Invariant("a short stream is refused"))?;
    invariant(
        matches!(error, RepresentationTransitionError::NotASquareLattice),
        "a partially filled lattice is refused",
    )?;
    Ok(())
}

#[test]
fn shared_vertices_switch_shares_every_boundary_vertex_bitwise() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = paired_row(&region_row, heightfield.lod())?;

    let mut state = RepresentationSwitchState::new(heightfield);
    let mut out = TransitionBuffers::new();
    let receipt = switch_representation(
        &mut state,
        dual,
        &neighbor,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut out,
    )?;

    invariant(
        receipt.stitch() == TransitionStitch::SharedPool,
        "the policy selects the shared pool",
    )?;
    invariant(
        receipt.band_triangles() == 0,
        "a shared pool emits no triangle",
    )?;
    invariant(
        out.indices().is_empty(),
        "nothing is published as triangles",
    )?;
    invariant(
        receipt.shared_vertices() == region_row.vertices().len(),
        "every sample is identified across the seam",
    )?;
    invariant(receipt.lod_delta() == 0, "the rows share a LOD")?;
    invariant(receipt.max_seam_gap() == 0.0, "the rows agree exactly")?;
    invariant(
        receipt.pool_vertices() == region_row.vertices().len(),
        "the pool is one row",
    )?;
    invariant(
        receipt.pool_base() == 0 && out.len() == receipt.pool_vertices(),
        "the pool lands at the caller's base",
    )?;

    // Each side finds its own boundary vertex in the pool with `f32` equality, so
    // there is no second position for the seam to disagree with.
    for (sample, vertex) in region_row.vertices().iter().enumerate() {
        let pooled = receipt
            .region_to_pool()
            .get(sample)
            .copied()
            .ok_or(TestError::Invariant("the region map covers the row"))?;
        invariant(
            bits(out.positions()[pooled as usize]) == bits(vertex.position),
            "the region's sample is the pooled vertex bit for bit",
        )?;
        let mirrored = receipt
            .neighbor_to_pool()
            .get(sample)
            .copied()
            .ok_or(TestError::Invariant("the neighbour map covers the row"))?;
        invariant(
            bits(out.positions()[mirrored as usize])
                == bits(
                    neighbor
                        .vertices()
                        .get(sample)
                        .ok_or(TestError::Invariant("the neighbour sample is in range"))?
                        .position,
                ),
            "the neighbour's sample is a pooled vertex bit for bit",
        )?;
    }
    Ok(())
}

#[test]
fn generated_band_counts_match_the_closed_form() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 4, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();

    for delta in 1..=3u32 {
        let neighbor = coarse_row(&region_row, heightfield.lod() - delta, 2.0e-2, 2.0e-3)?;
        let mut state = RepresentationSwitchState::new(heightfield.clone());
        let mut out = TransitionBuffers::new();
        let receipt = switch_representation(
            &mut state,
            dual.clone(),
            &neighbor,
            TransitionBandPolicy::GeneratedBand,
            limits(),
            &mut out,
        )?;

        // Re-derived here from the shipped closed forms, not read back.
        let coarse_segments = 1usize << (heightfield.lod() - delta);
        let scale = 1usize << delta;
        let triangles = 3 * coarse_segments * (scale - 1);
        let vertices = coarse_segments * (2 * scale - 1) + (delta as usize + 1);

        invariant(
            receipt.stitch() == TransitionStitch::MultiLevelBand,
            "the policy selects the band",
        )?;
        invariant(
            receipt.lod_delta() == delta,
            "the band spans the LOD distance",
        )?;
        invariant(
            receipt.band_triangles() == triangles,
            "the band emits exactly 3 * S * (2^d - 1) triangles",
        )?;
        invariant(
            out.indices().len() == triangles * 3,
            "the published triangle stream matches the count",
        )?;
        invariant(
            receipt.pool_vertices() == vertices,
            "the band pools S * (2^(d+1) - 1) + (d + 1) vertices",
        )?;
        invariant(
            out.len() == vertices,
            "the published pool matches the count",
        )?;
        invariant(
            receipt.shared_vertices() == 0,
            "a band identifies no vertex, so it is not a weld",
        )?;
        invariant(
            receipt.region_to_pool().len() == region_row.vertices().len(),
            "the region map covers the row",
        )?;
        invariant(
            receipt.neighbor_to_pool().len() == neighbor.vertices().len(),
            "the neighbour map covers the row",
        )?;
    }
    Ok(())
}

#[test]
fn one_edge_is_stitched_by_exactly_one_mechanism() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let pooled_neighbor = paired_row(&region_row, heightfield.lod() - 1)?;
    let banded_neighbor = coarse_row(&region_row, heightfield.lod() - 1, 2.0e-2, 2.0e-3)?;

    // The same edge, two policies: exactly one mechanism runs, and the two
    // statistics are mutually exclusive.
    let mut pooled = RepresentationSwitchState::new(heightfield.clone());
    let mut pooled_out = TransitionBuffers::new();
    let pool = switch_representation(
        &mut pooled,
        dual.clone(),
        &pooled_neighbor,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut pooled_out,
    )?;

    let mut banded = RepresentationSwitchState::new(heightfield);
    let mut banded_out = TransitionBuffers::new();
    let band = switch_representation(
        &mut banded,
        dual,
        &banded_neighbor,
        TransitionBandPolicy::GeneratedBand,
        limits(),
        &mut banded_out,
    )?;

    invariant(pool.band_triangles() == 0, "a pool has no triangle")?;
    invariant(pool.shared_vertices() > 0, "a pool identifies samples")?;
    invariant(band.band_triangles() > 0, "a band emits triangles")?;
    invariant(band.shared_vertices() == 0, "a band identifies nothing")?;

    // The maps tell the same story: a pool names one vertex from both sides, a
    // band keeps the two rails disjoint.
    let pool_vertex = pool
        .region_to_pool()
        .first()
        .copied()
        .ok_or(TestError::Invariant("the region map is populated"))?;
    invariant(
        pool.neighbor_to_pool().contains(&pool_vertex),
        "the pool is shared, so one vertex is named by both sides",
    )?;
    for mapped in band.region_to_pool() {
        invariant(
            !band.neighbor_to_pool().contains(mapped),
            "a band keeps the rails disjoint, so no vertex is shared",
        )?;
    }
    Ok(())
}

#[test]
fn band_is_refused_across_equal_lods() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = paired_row(&region_row, heightfield.lod())?;

    let mut state = RepresentationSwitchState::new(heightfield);
    let mut out = TransitionBuffers::new();
    let error = switch_representation(
        &mut state,
        dual,
        &neighbor,
        TransitionBandPolicy::GeneratedBand,
        limits(),
        &mut out,
    )
    .err()
    .ok_or(TestError::Invariant("a band across equal LODs is refused"))?;
    invariant(
        error == RepresentationTransitionError::Seam(FaceSeamError::LodDeltaZero),
        "the shipped seam names the zero LOD distance",
    )?;
    invariant(out.is_empty(), "a refused switch publishes nothing")?;
    Ok(())
}

#[test]
fn band_fills_the_offset_that_the_pool_refuses() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let shifted = coarse_row(&region_row, heightfield.lod() - 1, 2.0e-2, 2.0e-3)?;

    // A shared pool states that the vertices are the same ones; a gap is refused.
    let mut pooled = RepresentationSwitchState::new(heightfield.clone());
    let mut pooled_out = TransitionBuffers::new();
    let refused = switch_representation(
        &mut pooled,
        dual.clone(),
        &shifted,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut pooled_out,
    );
    invariant(
        refused
            == Err(RepresentationTransitionError::Seam(
                FaceSeamError::SeamGapExceedsLimit,
            )),
        "a shared pool refuses the offset rows",
    )?;

    // A band is the policy for rows that legitimately differ.
    let mut banded = RepresentationSwitchState::new(heightfield);
    let mut banded_out = TransitionBuffers::new();
    let receipt = switch_representation(
        &mut banded,
        dual,
        &shifted,
        TransitionBandPolicy::GeneratedBand,
        limits(),
        &mut banded_out,
    )?;
    let delta = receipt.lod_delta();
    let segments = 1usize << (region_row.lod() - delta);
    invariant(
        receipt.band_triangles() == 3 * segments * ((1usize << delta) - 1),
        "the band still emits its closed form",
    )?;
    Ok(())
}

#[test]
fn switch_refuses_the_active_representation() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = paired_row(&region_row, heightfield.lod())?;

    let mut state = RepresentationSwitchState::new(heightfield.clone());
    let mut out = TransitionBuffers::new();
    let before = surface_bits(state.surface());
    let error = switch_representation(
        &mut state,
        heightfield,
        &neighbor,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut out,
    )
    .err()
    .ok_or(TestError::Invariant(
        "an unchanged representation is refused",
    ))?;
    invariant(
        error == RepresentationTransitionError::RepresentationUnchanged,
        "the refusal names the no-op",
    )?;
    invariant(
        surface_bits(state.surface()) == before,
        "the state is untouched",
    )?;
    invariant(out.is_empty(), "nothing is published")?;
    Ok(())
}

#[test]
fn switch_refuses_another_region() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let other = TileKey::new(CubeFace::PositiveY, 2, 1, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let foreign = dual_contouring_from(&sphere_region(other, EDGE)?, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = paired_row(&region_row, heightfield.lod())?;

    let mut state = RepresentationSwitchState::new(heightfield);
    let mut out = TransitionBuffers::new();
    let error = switch_representation(
        &mut state,
        foreign,
        &neighbor,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut out,
    )
    .err()
    .ok_or(TestError::Invariant("a foreign surface is refused"))?;
    invariant(
        error == RepresentationTransitionError::TileMismatch,
        "the refusal names the region",
    )?;
    invariant(out.is_empty(), "nothing is published")?;
    Ok(())
}

#[test]
fn switch_refuses_a_surface_without_a_boundary_row() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let bare = RegionSurface::dual_contouring(
        tile,
        dual.positions().to_vec(),
        dual.normals().to_vec(),
        dual.indices().to_vec(),
    )?;
    invariant(bare.boundary_row().is_none(), "the bare surface has no row")?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = paired_row(&region_row, heightfield.lod())?;

    let mut state = RepresentationSwitchState::new(heightfield);
    let mut out = TransitionBuffers::new();
    let error = switch_representation(
        &mut state,
        bare,
        &neighbor,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut out,
    )
    .err()
    .ok_or(TestError::Invariant("a surface without a row is refused"))?;
    invariant(
        error == RepresentationTransitionError::MissingBoundaryRow,
        "the refusal names the missing row",
    )?;
    invariant(out.is_empty(), "nothing is published")?;
    Ok(())
}

#[test]
fn boundary_row_must_match_the_region_face_and_lod() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let bare = RegionSurface::dual_contouring(
        tile,
        dual.positions().to_vec(),
        dual.normals().to_vec(),
        dual.indices().to_vec(),
    )?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();

    // A row from another face is refused, so a caller cannot stitch two edges
    // with one row.
    let foreign_face = FaceEdge::new(CubeFace::NegativeY, EDGE);
    let mut vertices = Vec::new();
    for sample in region_row.vertices() {
        vertices.push(*sample);
    }
    let foreign = FaceSeamRow::new(foreign_face, region_row.lod(), vertices)?;
    let error = bare
        .clone()
        .with_boundary_row(foreign)
        .err()
        .ok_or(TestError::Invariant("a foreign face is refused"))?;
    invariant(
        error == RepresentationTransitionError::BoundaryEdgeMismatch,
        "the refusal names the edge",
    )?;

    // A row at another LOD is refused, so the seam lattice stays the region's.
    let mut vertices = Vec::new();
    for index in 0..=(1u32 << (region_row.lod() - 1)) {
        let sample = region_row
            .vertices()
            .get((index * 2) as usize)
            .ok_or(TestError::Invariant("the decimated sample is in range"))?;
        vertices.push(*sample);
    }
    let coarse = FaceSeamRow::new(region_row.edge(), region_row.lod() - 1, vertices)?;
    let error = bare
        .clone()
        .with_boundary_row(coarse)
        .err()
        .ok_or(TestError::Invariant("a foreign LOD is refused"))?;
    invariant(
        error == RepresentationTransitionError::BoundaryLodMismatch,
        "the refusal names the LOD",
    )?;

    // A surface that already carries a row refuses a second one.
    let error = dual
        .with_boundary_row(region_row)
        .err()
        .ok_or(TestError::Invariant("a second row is refused"))?;
    invariant(
        error == RepresentationTransitionError::BoundaryAlreadySet,
        "the refusal names the existing row",
    )?;
    Ok(())
}

#[test]
fn shared_pool_budget_minus_one_is_refused() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let exact = paired_row(&region_row, heightfield.lod())?;

    // One admitted switch, so every budget below is measured, not guessed.
    let mut state = RepresentationSwitchState::new(heightfield.clone());
    let mut out = TransitionBuffers::new();
    let receipt = switch_representation(
        &mut state,
        dual.clone(),
        &exact,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut out,
    )?;
    let stats = receipt.stats();

    // The float fields need a pair the weld can actually measure.
    let pairing = face_seam_neighbor(region_row.edge());
    let shifted = perturbed_row(&exact, pairing.face_edge(), 1.0e-3)?;
    let gap = measured_gap(&region_row, &shifted)?;
    let cosine = measured_cosine(&region_row, &shifted)?;
    invariant(gap > 0.0, "the perturbed fixture has a gap")?;
    invariant(cosine < 1.0, "the perturbed fixture disagrees in normal")?;

    let mut tightened = [limits(); 6];
    tightened[0].max_vertices = stats.welded_vertices - 1;
    tightened[1].max_work_units = stats.work_units - 1;
    tightened[2].max_bytes = stats.peak_bytes - 1;
    tightened[3].max_abs_coordinate = next_down(max_abs_coordinate(&region_row, &exact));
    // A float budget cannot be tightened by one ulp: the seam recomputes the
    // distance and the dot product, and one ulp is inside that rounding. Half the
    // measured margin is unambiguously below (and, for the cosine, above) the
    // measurement, so the refusal is about the budget and not about rounding.
    tightened[4].max_seam_gap = 0.5 * gap;
    // The gap is measured on the same rows, so it must stay admissible; only the
    // normal cosine is tightened here.
    tightened[5].max_seam_gap = 2.0 * gap;
    tightened[5].min_normal_cos = 0.5 * (1.0 + cosine);

    let expected = [
        RepresentationTransitionError::Seam(FaceSeamError::VertexLimit),
        RepresentationTransitionError::Seam(FaceSeamError::WorkLimit),
        RepresentationTransitionError::Seam(FaceSeamError::ByteLimit),
        RepresentationTransitionError::Seam(FaceSeamError::CoordinateRange),
        RepresentationTransitionError::Seam(FaceSeamError::SeamGapExceedsLimit),
        RepresentationTransitionError::Seam(FaceSeamError::NormalMismatch),
    ];
    let messages = [
        "the refused vertex budget is named",
        "the refused work budget is named",
        "the refused byte budget is named",
        "the refused coordinate budget is named",
        "the refused gap budget is named",
        "the refused normal budget is named",
    ];

    // The priming step is a real switch in the other direction, so the refused
    // step that follows is a real switch too and the buffer already holds a pool.
    let initial = RegionSurface::dual_contouring(
        tile,
        heightfield.positions().to_vec(),
        heightfield.normals().to_vec(),
        heightfield.indices().to_vec(),
    )?;

    for (index, budget) in tightened.iter().enumerate() {
        let neighbor = if index >= 4 { &shifted } else { &exact };
        let mut state = RepresentationSwitchState::new(initial.clone());
        let mut out = TransitionBuffers::new();
        // The priming step uses the exactly agreeing rows, so it is admissible at
        // any full budget and the pool it leaves behind has the same length.
        let primed = switch_representation(
            &mut state,
            heightfield.clone(),
            &exact,
            TransitionBandPolicy::SharedVertices,
            limits(),
            &mut out,
        );
        invariant(
            primed.is_ok(),
            "the buffer is primed before the refused switch",
        )?;
        let primed_bits = published(&out);
        let before_state = surface_bits(state.surface());

        let error = switch_representation(
            &mut state,
            dual.clone(),
            neighbor,
            TransitionBandPolicy::SharedVertices,
            *budget,
            &mut out,
        )
        .err()
        .ok_or(TestError::Invariant(
            "one less than the measured budget is refused",
        ))?;
        invariant(error == expected[index], messages[index])?;
        invariant(
            published(&out) == primed_bits,
            "a refused switch leaves the output buffers bitwise unchanged",
        )?;
        invariant(
            surface_bits(state.surface()) == before_state,
            "the region kept the surface it had",
        )?;
        invariant(
            state.representation() == RegionRepresentation::Heightfield,
            "the region kept the representation it had",
        )?;
    }
    Ok(())
}

#[test]
fn band_budget_minus_one_is_refused() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 4, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = coarse_row(&region_row, heightfield.lod() - 2, 2.0e-2, 2.0e-3)?;

    let mut state = RepresentationSwitchState::new(heightfield.clone());
    let mut out = TransitionBuffers::new();
    let receipt = switch_representation(
        &mut state,
        dual.clone(),
        &neighbor,
        TransitionBandPolicy::GeneratedBand,
        limits(),
        &mut out,
    )?;
    let stats = receipt.stats();
    invariant(stats.triangles > 0, "the band fixture emits triangles")?;

    let mut tightened = [limits(); 5];
    tightened[0].max_vertices = stats.welded_vertices - 1;
    tightened[1].max_triangles = stats.triangles - 1;
    tightened[2].max_work_units = stats.work_units - 1;
    tightened[3].max_bytes = stats.peak_bytes - 1;
    tightened[4].max_abs_coordinate = next_down(max_abs_coordinate(&region_row, &neighbor));

    let expected = [
        RepresentationTransitionError::Seam(FaceSeamError::VertexLimit),
        RepresentationTransitionError::Seam(FaceSeamError::TriangleLimit),
        RepresentationTransitionError::Seam(FaceSeamError::WorkLimit),
        RepresentationTransitionError::Seam(FaceSeamError::ByteLimit),
        RepresentationTransitionError::Seam(FaceSeamError::CoordinateRange),
    ];
    let messages = [
        "the refused vertex budget is named",
        "the refused triangle budget is named",
        "the refused work budget is named",
        "the refused byte budget is named",
        "the refused coordinate budget is named",
    ];

    let initial = RegionSurface::dual_contouring(
        tile,
        heightfield.positions().to_vec(),
        heightfield.normals().to_vec(),
        heightfield.indices().to_vec(),
    )?;

    for (index, budget) in tightened.iter().enumerate() {
        let mut state = RepresentationSwitchState::new(initial.clone());
        let mut out = TransitionBuffers::new();
        let primed = switch_representation(
            &mut state,
            heightfield.clone(),
            &neighbor,
            TransitionBandPolicy::GeneratedBand,
            limits(),
            &mut out,
        );
        invariant(primed.is_ok(), "the buffer is primed before the refusal")?;
        let primed_bits = published(&out);

        let error = switch_representation(
            &mut state,
            dual.clone(),
            &neighbor,
            TransitionBandPolicy::GeneratedBand,
            *budget,
            &mut out,
        )
        .err()
        .ok_or(TestError::Invariant(
            "one less than the measured budget is refused",
        ))?;
        invariant(error == expected[index], messages[index])?;
        invariant(
            published(&out) == primed_bits,
            "a refused switch leaves the output buffers bitwise unchanged",
        )?;
    }
    Ok(())
}

#[test]
fn a_refused_switch_leaves_the_region_bitwise() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let heightfield = sphere_region(tile, EDGE)?;
    let dual = dual_contouring_from(&heightfield, EDGE)?;
    let region_row = heightfield
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let neighbor = paired_row(&region_row, heightfield.lod())?;
    let pairing = face_seam_neighbor(region_row.edge());
    let shifted = perturbed_row(&neighbor, pairing.face_edge(), 1.0e-1)?;

    let mut state = RepresentationSwitchState::new(heightfield);
    let mut out = TransitionBuffers::new();
    let before_state = surface_bits(state.surface());
    let before_representation = state.representation();
    let before_tile = state.tile();

    let error = switch_representation(
        &mut state,
        dual,
        &shifted,
        TransitionBandPolicy::SharedVertices,
        limits(),
        &mut out,
    )
    .err()
    .ok_or(TestError::Invariant("the offset rows are refused"))?;
    invariant(
        error == RepresentationTransitionError::Seam(FaceSeamError::SeamGapExceedsLimit),
        "the refusal names the gap",
    )?;
    invariant(
        surface_bits(state.surface()) == before_state,
        "the surface is bitwise unchanged",
    )?;
    invariant(
        state.representation() == before_representation,
        "the representation is unchanged",
    )?;
    invariant(state.tile() == before_tile, "the region is unchanged")?;
    invariant(out.is_empty(), "nothing is published")?;
    Ok(())
}

#[test]
fn reverse_switch_reproduces_the_first_seam_bitwise() -> Result<(), TestError> {
    let trace = trace_sequence()?;
    invariant(trace.pools.len() == 3, "the sequence switches three times")?;
    invariant(
        trace.states
            == [
                RegionRepresentation::Heightfield,
                RegionRepresentation::DualContouring,
                RegionRepresentation::Heightfield,
            ],
        "the representations alternate",
    )?;
    // `A -> B -> A` publishes the first seam again, bit for bit: nothing is
    // reconstructed from the previous step, so the round trip is lossless.
    invariant(
        trace.pools[0] == trace.pools[2],
        "the pool is bitwise identical",
    )?;
    invariant(
        trace.triangles[0] == trace.triangles[2],
        "the transition triangles are bitwise identical",
    )?;
    invariant(
        trace.region_maps[0] == trace.region_maps[2],
        "the region map is identical",
    )?;
    invariant(
        trace.neighbor_maps[0] == trace.neighbor_maps[2],
        "the neighbour map is identical",
    )?;
    invariant(
        trace.triangle_counts[0] == trace.triangle_counts[2],
        "the counts are identical",
    )?;
    invariant(
        trace.surfaces[0] == trace.surfaces[2],
        "the committed surface is identical",
    )?;
    // The heightfield surfaces are the same value, so the interior is not rebuilt.
    invariant(
        trace.surfaces[0].positions() == trace.surfaces[2].positions(),
        "the geometry is the same stream",
    )?;
    Ok(())
}

#[test]
fn two_runs_are_bitwise_identical() -> Result<(), TestError> {
    let first = trace_sequence()?;
    let second = trace_sequence()?;
    invariant(
        first == second,
        "the whole traced sequence is deterministic",
    )?;
    Ok(())
}

#[test]
fn every_face_edge_transitions_deterministically() -> Result<(), TestError> {
    for face in FACES {
        let tile = TileKey::new(face, 2, 0, 0)?;
        for edge in EDGES {
            let heightfield = sphere_region(tile, edge)?;
            let dual = dual_contouring_from(&heightfield, edge)?;
            let region_row = heightfield
                .boundary_row()
                .ok_or(TestError::Invariant("the heightfield publishes a row"))?;
            let neighbor = paired_row(region_row, heightfield.lod())?;

            let mut state = RepresentationSwitchState::new(heightfield.clone());
            let mut out = TransitionBuffers::new();
            let receipt = switch_representation(
                &mut state,
                dual.clone(),
                &neighbor,
                TransitionBandPolicy::SharedVertices,
                limits(),
                &mut out,
            )?;
            invariant(
                receipt.band_triangles() == 0,
                "a shared pool never emits a triangle on any face",
            )?;
            invariant(
                receipt.pool_vertices() == region_row.vertices().len(),
                "the pool covers the edge on every face",
            )?;
            invariant(
                receipt.max_seam_gap() == 0.0,
                "the paired rows agree exactly on every face",
            )?;

            // The reverse direction is the same statement.
            let mut back = RepresentationSwitchState::new(dual);
            let mut back_out = TransitionBuffers::new();
            let reverse = switch_representation(
                &mut back,
                heightfield,
                &neighbor,
                TransitionBandPolicy::SharedVertices,
                limits(),
                &mut back_out,
            )?;
            invariant(
                reverse.band_triangles() == 0,
                "the reverse switch is a pool too",
            )?;
        }
    }
    Ok(())
}
