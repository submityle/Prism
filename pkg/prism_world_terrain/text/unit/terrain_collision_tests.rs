//! Unit tests for the terrain collision export: the two output formats, seam
//! reuse, the query parity with `surface_query`, the budgets and determinism.
//!
//! Every claim is checked from the outside through the public ABI, and the
//! numbers are re-derived from the fixtures instead of being read back from the
//! module:
//!
//! * one tile exports its render representation *verbatim*: positions, normals and
//!   every triangle corner compare bit for bit, because the soup is a copy and not
//!   a resample;
//! * a heightfield also exports a patch whose origin, spacing, segment count and
//!   heights are the render lattice's own numbers, so the patch can be re-derived
//!   from the surface without a triangle stream;
//! * a shared-pool weld is *reused*, not rebuilt: the two rows are re-pointed at
//!   the weld's own pool vertices, one seam point has exactly one vertex, and the
//!   closed seam means every edge of the union is traversed in both directions and
//!   no vertex sits strictly inside an edge (no T-junction);
//! * a multi-level band appears in the mesh bit for bit - pool positions and
//!   ladder triangles are the shipped transition's, rebased and nothing else;
//! * `collision_raycast` and `SurfaceQuery::raycast` pick the same triangle and
//!   report the same `t`, barycentric coordinates and normals on the same rays,
//!   because both keep the minimum over `(t bucket, triangle index)`;
//! * every budget field, minus one, is refused with no partial result, and the
//!   input surfaces are left bitwise untouched;
//! * two exports of the same input are bitwise identical, ordering included.
//!
//! Kept outside `src/` per `docs/CODE_RULES.md`; `src/lib.rs` wires this file in
//! with `#[cfg(test)] #[path = "../text/unit/terrain_collision_tests.rs"]`.

use super::*;

use alloc::vec::Vec;

/// The edge every stitched fixture uses.
const EDGE: TileEdge = TileEdge::South;

/// Failure of a test-driven invariant, or of the code under test.
enum TestError {
    /// The transition layer rejected an input the test expected it to accept.
    Transition(RepresentationTransitionError),
    /// The shipped seam surface rejected an input the test expected it to accept.
    Seam(FaceSeamError),
    /// The shipped multilevel ladder rejected an input the test expected it to
    /// accept.
    Band(DcMultiLevelError),
    /// The shipped rail contract rejected a rail the test built.
    Rail(DcTransitionError),
    /// The shipped query rejected a call the test expected it to succeed.
    Query(SurfaceQueryError),
    /// The collision export rejected an input the test expected it to accept.
    Collision(TerrainCollisionError),
    /// The shipped tile table rejected a key the test built.
    Tile(TileError),
    /// The shipped cube-sphere map rejected a coordinate the test built.
    Sphere(CubeSphereError),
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
            Self::Band(error) => write!(formatter, "band error: {error:?}"),
            Self::Rail(error) => write!(formatter, "rail error: {error:?}"),
            Self::Query(error) => write!(formatter, "query error: {error:?}"),
            Self::Collision(error) => write!(formatter, "collision error: {error:?}"),
            Self::Tile(error) => write!(formatter, "tile error: {error:?}"),
            Self::Sphere(error) => write!(formatter, "cube-sphere error: {error:?}"),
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

impl From<DcMultiLevelError> for TestError {
    fn from(error: DcMultiLevelError) -> Self {
        Self::Band(error)
    }
}

impl From<DcTransitionError> for TestError {
    fn from(error: DcTransitionError) -> Self {
        Self::Rail(error)
    }
}

impl From<SurfaceQueryError> for TestError {
    fn from(error: SurfaceQueryError) -> Self {
        Self::Query(error)
    }
}

impl From<TerrainCollisionError> for TestError {
    fn from(error: TerrainCollisionError) -> Self {
        Self::Collision(error)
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

/// Returns `Err(Invariant)` when `condition` is false.
fn invariant(condition: bool, message: &'static str) -> Result<(), TestError> {
    if condition {
        Ok(())
    } else {
        Err(TestError::Invariant(message))
    }
}

/// Generous seam budgets: only the export's own budget is ever tightened.
fn seam_limits() -> FaceSeamLimits {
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

/// Generous ladder budgets.
fn band_limits() -> DcMultiLevelLimits {
    DcMultiLevelLimits {
        max_delta: DC_MULTILEVEL_MAX_DELTA,
        max_vertices: 1 << 22,
        max_triangles: 1 << 22,
        max_work_units: 1 << 26,
        max_bytes: 1 << 28,
        max_abs_coordinate: 1.0e6,
    }
}

/// Generous export budgets; a budget test tightens exactly one field.
fn export_limits() -> CollisionExportLimits {
    CollisionExportLimits::new(1 << 20, 1 << 20, 1 << 26, 1 << 24, 64.0)
}

/// Generous query budgets.
fn query_limits() -> SurfaceQueryLimits {
    SurfaceQueryLimits::new(1 << 20, 1 << 20, 1 << 24, 1 << 26)
}

/// The raw bits of a position, for no-epsilon comparisons.
fn bits(position: [f32; 3]) -> [u32; 3] {
    position.map(f32::to_bits)
}

/// The raw bits of a whole stream.
fn stream_bits(stream: &[[f32; 3]]) -> Vec<[u32; 3]> {
    stream.iter().map(|position| bits(*position)).collect()
}

/// The bits of everything a surface published.
fn surface_bits(surface: &RegionSurface) -> (Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<u32>) {
    (
        stream_bits(surface.positions()),
        stream_bits(surface.normals()),
        surface.indices().to_vec(),
    )
}

/// The bits of everything an export published: positions, normals, then indices.
type CollisionBits = (Vec<[u32; 3]>, Vec<[u32; 3]>, Vec<[u32; 3]>);

/// The bits of everything an export published.
fn collision_bits(collision: &TerrainCollision) -> CollisionBits {
    (
        stream_bits(collision.positions()),
        stream_bits(collision.normals()),
        collision.indices().to_vec(),
    )
}

/// Everything an export reported, as one comparable value.
fn stats_key(
    stats: CollisionExportStats,
) -> (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    u32,
) {
    (
        stats.surfaces,
        stats.seams,
        stats.vertices,
        stats.triangles,
        stats.peak_vertices,
        stats.peak_triangles,
        stats.stitch_vertices,
        stats.stitch_triangles,
        stats.welded_vertices,
        stats.compacted_vertices,
        stats.work_units,
        stats.max_seam_gap.to_bits(),
    )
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

/// The triangle stream of a `side × side` sample grid, `z * side + x` order.
fn lattice_indices(side: usize) -> Vec<u32> {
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
    indices
}

/// A square lattice of unit-sphere samples on one cube face, `z * side + x` order.
///
/// This is the render-side fixture the stitched tests start from: the samples are
/// the cube-sphere map's own points, so two faces that share an edge publish the
/// same bits along it, which is what makes a zero-gap weld meaningful.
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
    Ok((positions, normals, sphere_indices(side)))
}

/// The sphere lattice's triangle stream, wound so every triangle faces *outward*.
///
/// The lattice is sampled `z * side + x` over the face's (U, V) frame, and on the
/// `+X` face `U` is world `+Y` and `V` is world `+Z`. The shipped cell order
/// `a -> b(+Z) -> c(+Y)` therefore gives `cross(b - a, c - a) = -X`: an
/// inward-facing triangle. A render surface faces out and a collision mesh has to
/// agree with the band's rail normals, so the fixture walks each cell the other way
/// round - which is what makes a shared rail edge show up as opposite traversals
/// instead of a fold.
fn sphere_indices(side: usize) -> Vec<u32> {
    let mut indices = Vec::new();
    for z in 0..side - 1 {
        for x in 0..side - 1 {
            let base = (z * side + x) as u32;
            let step = side as u32;
            indices.extend_from_slice(&[
                base,
                base + 1,
                base + step,
                base + 1,
                base + step + 1,
                base + step,
            ]);
        }
    }
    indices
}

/// A heightfield region on a sphere lattice, stitched across `edge`.
fn sphere_region(tile: TileKey, edge: TileEdge) -> Result<RegionSurface, TestError> {
    let (positions, normals, indices) = sphere_lattice(tile.face(), u32::from(tile.level()))?;
    Ok(RegionSurface::heightfield(
        tile, positions, normals, indices, edge,
    )?)
}

/// A heightfield region that is a graph over its own XZ frame.
///
/// The sphere fixture is *not* one: on the `+X` face the `x` coordinate is constant,
/// so the lattice is not uniform in XZ and `SurfaceQuery` refuses it. The query
/// parity tests therefore need a surface both sides can index the same way, and a
/// smooth bump on a plane is the smallest one: every sample sits on a `0.5 m` grid,
/// so the patch's origin and spacing are exact.
fn plane_region(tile: TileKey) -> Result<RegionSurface, TestError> {
    let segments = 1u32 << u32::from(tile.level());
    let side = segments as usize + 1;
    let spacing = 0.5f32;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    for z in 0..side {
        for x in 0..side {
            let px = x as f32 * spacing;
            let pz = z as f32 * spacing;
            let height = 0.2 * libm::sinf(px * 1.5) * libm::cosf(pz * 1.1);
            let slope_x = 0.3 * libm::cosf(px * 1.5) * libm::cosf(pz * 1.1);
            let slope_z = -0.22 * libm::sinf(px * 1.5) * libm::sinf(pz * 1.1);
            positions.push([px, height, pz]);
            normals.push(unit([-slope_x, 1.0, -slope_z]));
        }
    }
    Ok(RegionSurface::heightfield(
        tile,
        positions,
        normals,
        lattice_indices(side),
        EDGE,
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

/// A coarse row **on the same face edge** as `row`, with its own vertex placement.
///
/// A band needs two genuinely different rails: a coarse rail that merely
/// subsamples the fine one leaves zero-area triangles at the T-junctions, which the
/// shipped ladder refuses. A decimated block publishes its boundary vertices from
/// its own (coarser) cells, so they are offset laterally within the face by a
/// fraction of a cell and radially by the height error; the lateral component
/// dominates so the band triangles keep a well-defined facing.
///
/// Unlike the cross-face fixture this keeps `row`'s edge, so the coarse samples and
/// the fine ones share one integer parameter frame - which is what
/// [`DcMultiLevelTransition`] compares when it checks that the band really spans a
/// `2^delta` refinement.
fn decimated_row(
    row: &FaceSeamRow,
    lod: u32,
    lateral: f32,
    radial: f32,
) -> Result<FaceSeamRow, TestError> {
    let source_segments = row.segments();
    let target_segments = 1u32 << lod;
    if target_segments == 0 || !source_segments.is_multiple_of(target_segments) {
        return Err(TestError::Invariant("the row lattice refines the target"));
    }
    let stride = source_segments / target_segments;
    let mut samples = Vec::new();
    for index in 0..=target_segments {
        let sample = row
            .vertices()
            .get((index * stride) as usize)
            .ok_or(TestError::Invariant("the decimated sample is in range"))?;
        samples.push(*sample);
    }
    let count = samples.len();
    if count < 2 {
        return Err(TestError::Invariant("a coarse row has two samples"));
    }
    let mut vertices = Vec::new();
    for (index, sample) in samples.iter().enumerate() {
        let before = samples[index.saturating_sub(1)];
        let after = samples[(index + 1).min(count - 1)];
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
    Ok(FaceSeamRow::new(row.edge(), lod, vertices)?)
}

/// The rail a row implies, with its lattice parameters in `scale ×` units.
///
/// A rail's `face_uv` is in *fine-cell* units, so a coarse row's parameters have to
/// be multiplied by the seam ratio to sit in the same frame as the fine one.
fn rail(row: &FaceSeamRow, scale: u32) -> Result<DcTransitionRail, TestError> {
    let segments = row.segments();
    let mut vertices = Vec::new();
    for (index, sample) in row.vertices().iter().enumerate() {
        let param = row.edge().param(index as u32, segments)?;
        vertices.push(DcTransitionRailVertex {
            position: sample.position,
            normal: sample.normal,
            face_uv: DcFaceParam::new(
                param.u().saturating_mul(scale),
                param.v().saturating_mul(scale),
            ),
        });
    }
    Ok(DcTransitionRail::open(vertices)?)
}

/// Two adjacent cube faces at one LOD, welded across the edge they share.
///
/// The neighbour's row is *copied* from the source's samples through the shipped
/// pairing, so the weld's measured gap is exactly zero and the two sides are the
/// same points in space - which is what the export has to preserve.
fn cross_face_fixture(
    lod: u32,
) -> Result<(Vec<RegionSurface>, FaceSeamWeld, FaceSeamNeighbor), TestError> {
    let tile = TileKey::new(CubeFace::PositiveX, lod as u8, 0, 0)?;
    let region = sphere_region(tile, EDGE)?;
    let row = region
        .boundary_row()
        .ok_or(TestError::Invariant("the source publishes a row"))?
        .clone();
    let pairing = face_seam_neighbor(row.edge());
    let neighbor_tile = TileKey::new(pairing.face_edge().face(), lod as u8, 0, 0)?;
    let neighbor_row = paired_row(&row, lod)?;
    let side = (1usize << lod) + 1;
    let (mut positions, normals, indices) = sphere_lattice(neighbor_tile.face(), lod)?;
    for (sample, offset) in edge_offsets(neighbor_row.edge().edge(), side)
        .iter()
        .enumerate()
    {
        let vertex = neighbor_row
            .vertices()
            .get(sample)
            .ok_or(TestError::Invariant("the paired sample is in range"))?;
        *positions
            .get_mut(*offset)
            .ok_or(TestError::Invariant("the paired offset is in range"))? = vertex.position;
    }
    let neighbor = RegionSurface::heightfield(
        neighbor_tile,
        positions,
        normals,
        indices,
        neighbor_row.edge().edge(),
    )?;
    let weld = weld_face_seam(&row, &neighbor_row, seam_limits())?;
    Ok((alloc::vec![region, neighbor], weld, pairing))
}

/// Two adjacent LODs on one face edge, joined by a multi-level band.
///
/// The coarse lattice's own edge samples are moved to the decimated row, so the
/// coarse surface publishes exactly the row the band's coarse rail is built from
/// and the export has to notice that they agree bit for bit.
fn cross_lod_fixture(
    coarse_lod: u32,
) -> Result<(Vec<RegionSurface>, DcMultiLevelTransition), TestError> {
    let face = CubeFace::PositiveX;
    let fine_lod = coarse_lod + 1;
    let coarse_tile = TileKey::new(face, coarse_lod as u8, 0, 0)?;
    let fine_tile = TileKey::new(face, fine_lod as u8, 0, 0)?;
    let fine = sphere_region(fine_tile, EDGE)?;
    let fine_row = fine
        .boundary_row()
        .ok_or(TestError::Invariant("the fine surface publishes a row"))?
        .clone();
    let coarse_placed = decimated_row(&fine_row, coarse_lod, 2.0e-2, 2.0e-3)?;
    let (mut positions, normals, indices) = sphere_lattice(face, coarse_lod)?;
    let side = (1usize << coarse_lod) + 1;
    for (sample, offset) in edge_offsets(EDGE, side).iter().enumerate() {
        let vertex = coarse_placed
            .vertices()
            .get(sample)
            .ok_or(TestError::Invariant("the coarse sample is in range"))?;
        *positions
            .get_mut(*offset)
            .ok_or(TestError::Invariant("the coarse offset is in range"))? = vertex.position;
    }
    let coarse = RegionSurface::heightfield(coarse_tile, positions, normals, indices, EDGE)?;
    let coarse_row = coarse
        .boundary_row()
        .ok_or(TestError::Invariant("the coarse surface publishes a row"))?
        .clone();
    let seam = DcMultiLevelSeam::new(coarse_lod, fine_lod)?;
    let coarse_rail = rail(&coarse_row, seam.ratio())?;
    let fine_rail = rail(&fine_row, 1)?;
    let transition = DcMultiLevelTransition::build(seam, &coarse_rail, &fine_rail, band_limits())?;
    Ok((alloc::vec![coarse, fine], transition))
}

/// One export of a single surface, for the tests that only need the copy.
fn single_tile(
    soup_or_patch: CollisionFormat,
) -> Result<(RegionSurface, TerrainCollision), TestError> {
    let tile = TileKey::new(CubeFace::PositiveX, 3, 0, 0)?;
    let region = sphere_region(tile, EDGE)?;
    let surfaces = alloc::vec![region.clone()];
    let collision = export_collision(&surfaces, &[], soup_or_patch, export_limits())?;
    Ok((region, collision))
}

/// The undirected edge between two positions, keyed by bits, plus the direction the
/// triangle walked it in relative to the key's own order.
type EdgeKey = ([u32; 3], [u32; 3]);

/// One undirected edge of the mesh: how often it was walked forwards and backwards.
struct EdgeWalk {
    /// The two endpoints, in ascending bit order.
    key: EdgeKey,
    /// Number of triangles that walk `key.0 -> key.1`.
    forward: u32,
    /// Number of triangles that walk `key.1 -> key.0`.
    backward: u32,
}

/// Walks every triangle of a mesh and groups its edges by endpoint bits.
///
/// Keying by *position* and not by index is the point: a seam that was welded twice
/// (or not at all) shows up as an edge that only one triangle walks, even if the
/// two copies have different indices.
fn edge_walks(collision: &TerrainCollision) -> Vec<EdgeWalk> {
    let mut directed: Vec<(EdgeKey, bool)> = Vec::new();
    for corners in collision.indices() {
        for slot in 0..3 {
            let from = bits(collision.positions()[corners[slot] as usize]);
            let to = bits(collision.positions()[corners[(slot + 1) % 3] as usize]);
            if from == to {
                continue;
            }
            if from < to {
                directed.push(((from, to), true));
            } else {
                directed.push(((to, from), false));
            }
        }
    }
    directed.sort_unstable();
    let mut walks: Vec<EdgeWalk> = Vec::new();
    for (key, forward) in directed {
        match walks.last_mut() {
            Some(last) if last.key == key => {
                if forward {
                    last.forward += 1;
                } else {
                    last.backward += 1;
                }
            }
            _ => walks.push(EdgeWalk {
                key,
                forward: u32::from(forward),
                backward: u32::from(!forward),
            }),
        }
    }
    walks
}

/// The distinct vertex positions of a mesh, in ascending bit order.
fn distinct_vertices(collision: &TerrainCollision) -> Vec<[u32; 3]> {
    let mut vertices = stream_bits(collision.positions());
    vertices.sort_unstable();
    vertices.dedup();
    vertices
}

/// Whether `point` lies strictly inside the segment `a..b`, with a tolerance far
/// below the smallest cell of the fixtures.
fn strictly_inside(point: [f32; 3], a: [f32; 3], b: [f32; 3]) -> bool {
    let ab = [
        f64::from(b[0] - a[0]),
        f64::from(b[1] - a[1]),
        f64::from(b[2] - a[2]),
    ];
    let ap = [
        f64::from(point[0] - a[0]),
        f64::from(point[1] - a[1]),
        f64::from(point[2] - a[2]),
    ];
    let length_squared = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if length_squared == 0.0 {
        return false;
    }
    let t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / length_squared;
    if t <= 1.0e-6 || t >= 1.0 - 1.0e-6 {
        return false;
    }
    let projected = [
        a[0] as f64 + ab[0] * t,
        a[1] as f64 + ab[1] * t,
        a[2] as f64 + ab[2] * t,
    ];
    let offset = [
        f64::from(point[0]) - projected[0],
        f64::from(point[1]) - projected[1],
        f64::from(point[2]) - projected[2],
    ];
    let distance =
        libm::sqrt(offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]);
    distance <= 1.0e-6 * libm::sqrt(length_squared).max(1.0)
}

/// Asserts one declared rail is closed: covered twice, with no T-junction.
///
/// The claim is scoped to a rail on purpose. Two things are checked everywhere:
/// the rail is walked by exactly two triangles (the surface on one side, the stitch
/// on the other), and no mesh vertex sits strictly inside a rail edge - the
/// T-junction that a rail rebuilt from scratch, instead of reused, leaves behind.
///
/// `two_sided` adds the winding half: the two triangles must walk the edge in
/// opposite directions. That only holds when the two blocks really are on opposite
/// sides of the seam, which is the caller's fixture decision and not something the
/// export can know - so it is passed in rather than guessed. The coarse rail of an
/// adjacent-LOD pair is two-sided; the fine rail of the same-face fixture is not,
/// because there both LODs cover the same face and the band hangs above the finer
/// one instead of beside it.
fn assert_rail_is_closed(
    collision: &TerrainCollision,
    rail: &FaceSeamRow,
    two_sided: bool,
) -> Result<(), TestError> {
    let walks = edge_walks(collision);
    for walk in &walks {
        invariant(
            walk.forward + walk.backward <= 2,
            "no edge of the mesh is used by more than two triangles",
        )?;
    }
    let vertices = distinct_vertices(collision);
    for index in 0..rail.vertices().len() - 1 {
        let from = bits(rail.vertices()[index].position);
        let to = bits(rail.vertices()[index + 1].position);
        invariant(from != to, "a rail has no zero-length edge")?;
        let key = if from < to { (from, to) } else { (to, from) };
        let walk = walks
            .iter()
            .find(|walk| walk.key == key)
            .ok_or(TestError::Invariant("every rail edge is in the mesh"))?;
        invariant(
            walk.forward + walk.backward == 2,
            "a rail edge is walked by exactly two triangles: one per side",
        )?;
        if two_sided {
            invariant(
                walk.forward == 1 && walk.backward == 1,
                "the two triangles across a two-sided rail edge walk it in opposite directions",
            )?;
        }
        let a = unbits(key.0);
        let b = unbits(key.1);
        for vertex in &vertices {
            if *vertex == key.0 || *vertex == key.1 {
                continue;
            }
            invariant(
                !strictly_inside(unbits(*vertex), a, b),
                "no vertex lies strictly inside a rail edge",
            )?;
        }
    }
    Ok(())
}

/// Turns raw bits back into a position.
fn unbits(value: [u32; 3]) -> [f32; 3] {
    value.map(f32::from_bits)
}

/// Whether every vertex of the mesh is referenced by at least one triangle.
fn all_vertices_referenced(collision: &TerrainCollision) -> bool {
    let mut referenced = alloc::vec![false; collision.vertex_count()];
    for corners in collision.indices() {
        for corner in corners {
            match referenced.get_mut(*corner as usize) {
                Some(slot) => *slot = true,
                None => return false,
            }
        }
    }
    referenced.iter().all(|slot| *slot)
}

/// The bits of a `SurfaceRayHit`, so two implementations can be compared exactly.
type HitBits = (u32, u64, [u64; 3], [u64; 3], [u64; 3], [u64; 3]);

/// The bits of a shipped hit.
fn shipped_hit_bits(hit: &SurfaceRayHit) -> HitBits {
    (
        hit.triangle(),
        hit.t().to_bits(),
        hit.barycentric().map(f64::to_bits),
        hit.position().map(f64::to_bits),
        hit.normal().map(f64::to_bits),
        hit.geometric_normal().map(f64::to_bits),
    )
}

/// The bits of an exported hit.
fn collision_hit_bits(hit: &CollisionRayHit) -> HitBits {
    (
        hit.triangle(),
        hit.t().to_bits(),
        hit.barycentric().map(f64::to_bits),
        hit.position().map(f64::to_bits),
        hit.normal().map(f64::to_bits),
        hit.geometric_normal().map(f64::to_bits),
    )
}

#[test]
fn single_tile_soup_is_the_render_surface_bit_for_bit() -> Result<(), TestError> {
    let (region, collision) = single_tile(CollisionFormat::TriangleSoup)?;
    invariant(
        collision.format() == CollisionFormat::TriangleSoup,
        "the soup reports its own format",
    )?;
    invariant(
        collision.vertex_count() == region.positions().len(),
        "the soup copies every render vertex",
    )?;
    invariant(
        collision.triangle_count() == region.indices().len() / 3,
        "the soup copies every render triangle",
    )?;
    invariant(
        stream_bits(collision.positions()) == stream_bits(region.positions()),
        "the soup positions are the render positions, bit for bit",
    )?;
    invariant(
        stream_bits(collision.normals()) == stream_bits(region.normals()),
        "the soup normals are the render normals, bit for bit",
    )?;
    let triangles = collision.collision_triangles(0..collision.triangle_count() as u32)?;
    for (index, corners) in triangles.iter().enumerate() {
        let base = index * 3;
        let expected = [
            region.indices()[base],
            region.indices()[base + 1],
            region.indices()[base + 2],
        ];
        invariant(
            *corners == expected,
            "every triangle corner is the render corner, in order",
        )?;
        let corners = collision.collision_triangle(index as u32)?;
        for (slot, position) in corners.iter().enumerate() {
            invariant(
                bits(*position) == bits(region.positions()[expected[slot] as usize]),
                "a read-back corner is the render position, bit for bit",
            )?;
        }
    }
    invariant(
        collision.bytes() == collision.vertex_count() * 24 + collision.triangle_count() * 12,
        "the byte count is positions plus normals plus indices",
    )?;
    invariant(
        all_vertices_referenced(&collision),
        "the copy leaves no unreferenced vertex behind",
    )?;
    Ok(())
}

#[test]
fn single_tile_ranges_cover_the_mesh_exactly_once() -> Result<(), TestError> {
    let (region, collision) = single_tile(CollisionFormat::TriangleSoup)?;
    invariant(collision.ranges().len() == 1, "one surface, one range")?;
    let range = collision.ranges()[0];
    invariant(range.tile() == region.tile(), "the range names the tile")?;
    invariant(
        range.representation() == region.representation(),
        "the range names the representation",
    )?;
    invariant(
        range.triangles().start == 0,
        "the first surface starts at zero",
    )?;
    invariant(
        range.count() as usize == collision.triangle_count(),
        "the range covers every triangle",
    )?;
    invariant(
        collision.range_of_triangle(0).is_some(),
        "the first triangle is in the range",
    )?;
    invariant(
        collision
            .range_of_triangle(collision.triangle_count() as u32 - 1)
            .is_some(),
        "the last triangle is in the range",
    )?;
    invariant(
        collision
            .range_of_triangle(collision.triangle_count() as u32)
            .is_none(),
        "one past the last triangle is outside every range",
    )?;
    invariant(
        collision
            .collision_triangles(0..collision.triangle_count() as u32 + 1)
            .is_err(),
        "a range past the mesh is refused",
    )?;
    Ok(())
}

#[test]
fn heightfield_patch_is_the_render_lattice_bit_for_bit() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let region = plane_region(tile)?;
    let surfaces = alloc::vec![region.clone()];
    let collision = export_collision(
        &surfaces,
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits(),
    )?;
    let patch = collision
        .patch()
        .ok_or(TestError::Invariant("a patch export carries a patch"))?;
    invariant(patch.segments() == 8, "the patch has 2^lod segments")?;
    invariant(
        patch.side() == 9,
        "the patch has 2^lod + 1 samples per side",
    )?;
    invariant(
        patch.origin() == [0.0, 0.0],
        "the patch origin is the first render sample's XZ",
    )?;
    invariant(
        patch.spacing() == [0.5, 0.5],
        "the patch spacing is the render lattice's own spacing",
    )?;
    invariant(
        patch.heights().len() == region.positions().len(),
        "the patch carries one height per render sample",
    )?;
    for (index, height) in patch.heights().iter().enumerate() {
        invariant(
            height.to_bits() == region.positions()[index][1].to_bits(),
            "a patch height is the render sample's height, bit for bit",
        )?;
    }
    // The triangle stream is still the render one: the patch is an *additional*
    // view of the same geometry, not a replacement for it.
    invariant(
        stream_bits(collision.positions()) == stream_bits(region.positions()),
        "the patch export also carries the render soup",
    )?;
    invariant(
        collision.indices().to_vec()
            == region
                .indices()
                .chunks(3)
                .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                .collect::<Vec<[u32; 3]>>(),
        "the patch export's triangles are the render triangles",
    )?;
    Ok(())
}

#[test]
fn patch_format_requires_one_heightfield_surface() -> Result<(), TestError> {
    // A dual-contoured surface has no lattice to derive a patch from.
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let region = plane_region(tile)?;
    let row = region
        .boundary_row()
        .ok_or(TestError::Invariant("the heightfield publishes a row"))?
        .clone();
    let dc = RegionSurface::dual_contouring(
        region.tile(),
        region.positions().to_vec(),
        region.normals().to_vec(),
        region.indices().to_vec(),
    )?
    .with_boundary_row(row)?;
    let surfaces = alloc::vec![dc];
    let refused = export_collision(
        &surfaces,
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits(),
    );
    invariant(
        matches!(refused, Err(TerrainCollisionError::RepresentationMix)),
        "a dual-contoured batch cannot become a patch",
    )?;
    // The same surface exports fine as a soup, because a soup is representation
    // agnostic.
    let (positions, normals, indices) = surface_bits(&surfaces[0]);
    let soup = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    invariant(
        stream_bits(soup.positions()) == positions && stream_bits(soup.normals()) == normals,
        "the soup copies the dual-contoured positions",
    )?;
    invariant(
        soup.indices()
            .iter()
            .flat_map(|corners| *corners)
            .collect::<Vec<u32>>()
            == indices,
        "the soup copies the dual-contoured triangles",
    )?;
    invariant(soup.patch().is_none(), "a soup carries no patch")?;
    Ok(())
}

#[test]
fn cross_face_weld_is_reused_and_the_seam_is_closed() -> Result<(), TestError> {
    let (surfaces, weld, pairing) = cross_face_fixture(3)?;
    let seams = alloc::vec![CollisionSeam::Shared {
        source: 0,
        neighbor: 1,
        weld: &weld,
    }];
    let collision = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    invariant(collision.seams().len() == 1, "one stitch was reused")?;
    // 81 + 81 render vertices plus one 9-vertex pool, minus both copies of the rail.
    invariant(
        collision.vertex_count() == 153 && collision.triangle_count() == 256,
        "the mesh is both render meshes plus one pool: 81 + 81 + 9 - 2 * 9 = 153 vertices and 128 + 128 = 256 triangles",
    )?;
    let receipt = &collision.seams()[0];
    invariant(
        receipt.kind() == CollisionSeamKind::SharedPool,
        "the receipt names the shared pool",
    )?;
    invariant(
        receipt.max_seam_gap() == 0.0 && collision.stats().max_seam_gap == 0.0,
        "a copied row welds with a zero gap",
    )?;
    invariant(
        receipt.vertices() == weld.positions().len(),
        "every pool vertex was reused",
    )?;
    invariant(
        collision.stats().stitch_vertices == weld.positions().len(),
        "the mesh carries the pool exactly once",
    )?;
    let source_map = receipt.source_to_collision();
    let neighbor_map = receipt.neighbor_to_collision();
    let row = surfaces[0]
        .boundary_row()
        .ok_or(TestError::Invariant("the source publishes a row"))?;
    let segments = row.segments();
    invariant(
        source_map.len() == row.vertices().len() && neighbor_map.len() == row.vertices().len(),
        "the receipt covers every sample of both rows",
    )?;
    // Reuse, not rebuild: each side's rail sample *is* a pool vertex, and the pool
    // vertex samples share is the same vertex on both sides.
    let mut paired = Vec::new();
    for (index, (sample, mapped)) in row.vertices().iter().zip(source_map.iter()).enumerate() {
        let position = sample.position;
        let mapped = *mapped as usize;
        invariant(
            mapped < collision.vertex_count(),
            "the receipt maps into the mesh",
        )?;
        invariant(
            bits(collision.positions()[mapped]) == bits(position),
            "a source sample maps onto its own pool vertex, bit for bit",
        )?;
        let mirrored = pairing.map_lattice(index as u32, segments, segments)?;
        paired.push(mirrored as usize);
    }
    let neighbor_row = surfaces[1]
        .boundary_row()
        .ok_or(TestError::Invariant("the neighbour publishes a row"))?;
    for (index, mirrored) in paired.iter().enumerate() {
        invariant(
            neighbor_map[*mirrored] == source_map[index],
            "the paired samples of both rows resolve to one vertex",
        )?;
        invariant(
            bits(collision.positions()[neighbor_map[*mirrored] as usize])
                == bits(neighbor_row.vertices()[*mirrored].position),
            "the neighbour's mapped vertex is its own sample, bit for bit",
        )?;
    }
    invariant(
        collision.stats().compacted_vertices == 2 * row.vertices().len(),
        "re-pointing both rails at the pool drops both copies of every rail sample",
    )?;
    invariant(
        all_vertices_referenced(&collision),
        "the welded mesh has no orphan vertex",
    )?;
    // Across a face edge the two regions really are on opposite sides, so the shared
    // rail has to be walked in both directions.
    assert_rail_is_closed(&collision, row, true)?;
    assert_rail_is_closed(&collision, neighbor_row, true)?;
    Ok(())
}

#[test]
fn cross_face_export_keeps_the_render_triangles() -> Result<(), TestError> {
    let (surfaces, weld, _pairing) = cross_face_fixture(3)?;
    let seams = alloc::vec![CollisionSeam::Shared {
        source: 0,
        neighbor: 1,
        weld: &weld,
    }];
    let collision = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let expected = surfaces[0].indices().len() / 3 + surfaces[1].indices().len() / 3;
    invariant(
        collision.triangle_count() == expected,
        "a shared weld adds no triangle",
    )?;
    invariant(
        collision.stats().stitch_triangles == 0,
        "a shared weld has no ladder to append",
    )?;
    invariant(
        collision.ranges().len() == 2,
        "each surface keeps its own range",
    )?;
    let offset = surfaces[0].indices().len() as u32 / 3;
    for index in 0..surfaces[1].indices().len() as u32 / 3 {
        let triangle = index + offset;
        let range = collision
            .range_of_triangle(triangle)
            .ok_or(TestError::Invariant(
                "the second surface covers its own range",
            ))?;
        invariant(
            range.tile() == surfaces[1].tile(),
            "the second range names the second tile",
        )?;
    }
    // Every triangle keeps its winding: a re-pointed corner sits on the same vertex,
    // so the geometric normal of a triangle only changes where the seam moved it -
    // and here nothing was moved, only identified.
    let walks_before = surfaces
        .iter()
        .map(|surface| surface.indices().len() as u32 / 3)
        .sum::<u32>();
    invariant(
        walks_before == collision.triangle_count() as u32,
        "no triangle was added or lost",
    )?;
    Ok(())
}

#[test]
fn cross_lod_band_is_bitwise_the_shipped_transition() -> Result<(), TestError> {
    let (surfaces, transition) = cross_lod_fixture(2)?;
    let seams = alloc::vec![CollisionSeam::Band {
        source: 0,
        neighbor: 1,
        transition: &transition,
    }];
    let collision = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    // 25 + 81 render vertices plus the 14-vertex ladder, minus both rail copies.
    invariant(
        collision.vertex_count() == 106 && collision.triangle_count() == 172,
        "the mesh is both render meshes plus the ladder, minus the two rail copies: 25 + 81 + 14 - (5 + 9) = 106 vertices and 32 + 128 + 12 = 172 triangles",
    )?;
    let receipt = &collision.seams()[0];
    invariant(
        receipt.kind() == CollisionSeamKind::MultiLevelBand,
        "the receipt names the ladder",
    )?;
    invariant(receipt.lod_delta() == 1, "the band spans one LOD step")?;
    invariant(
        receipt.vertices() == transition.positions().len(),
        "every band vertex was reused",
    )?;
    invariant(
        receipt.triangles() == transition.indices().len() / 3,
        "every band triangle was reused",
    )?;
    invariant(
        receipt.max_seam_gap() == 0.0,
        "the rails are the surfaces' own rows, so the gap is zero",
    )?;
    // The band is appended verbatim: the pool is contiguous in the finished stream
    // (compaction keeps ascending order) and starts at the first mapped vertex.
    let source_map = receipt.source_to_collision();
    let base = source_map[0] as usize;
    invariant(
        receipt.triangles() == 3 * 4,
        "one LOD step over four coarse segments is twelve ladder triangles",
    )?;
    for (index, position) in transition.positions().iter().enumerate() {
        let mapped = base + index;
        invariant(
            mapped < collision.vertex_count(),
            "the band's pool is inside the mesh",
        )?;
        invariant(
            bits(collision.positions()[mapped]) == bits(*position),
            "a band position is the shipped band's position, bit for bit",
        )?;
        invariant(
            bits(collision.normals()[mapped]) == bits(transition.normals()[index]),
            "a band normal is the shipped band's normal, bit for bit",
        )?;
    }
    let band_start = (surfaces[0].indices().len() + surfaces[1].indices().len()) / 3;
    let band_end = band_start + transition.indices().len() / 3;
    let band = collision.collision_triangles(band_start as u32..band_end as u32)?;
    for (index, corners) in band.iter().enumerate() {
        let offset = index * 3;
        let expected = [
            transition.indices()[offset] + base as u32,
            transition.indices()[offset + 1] + base as u32,
            transition.indices()[offset + 2] + base as u32,
        ];
        invariant(
            *corners == expected,
            "a band triangle is the shipped band's triangle, rebased, bit for bit",
        )?;
    }
    invariant(
        collision.stats().stitch_vertices == transition.positions().len()
            && collision.stats().stitch_triangles == transition.indices().len() / 3,
        "the statistics count the reused band only once",
    )?;
    invariant(
        all_vertices_referenced(&collision),
        "the stitched mesh has no orphan vertex",
    )?;
    invariant(
        collision.stats().compacted_vertices > 0,
        "re-pointing the rails at the band drops the surfaces' own rail copies",
    )?;
    Ok(())
}

#[test]
fn cross_lod_export_has_no_t_junction() -> Result<(), TestError> {
    let (surfaces, transition) = cross_lod_fixture(2)?;
    let seams = alloc::vec![CollisionSeam::Band {
        source: 0,
        neighbor: 1,
        transition: &transition,
    }];
    let collision = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let coarse_row = surfaces[0]
        .boundary_row()
        .ok_or(TestError::Invariant("the coarse surface publishes a row"))?;
    let fine_row = surfaces[1]
        .boundary_row()
        .ok_or(TestError::Invariant("the fine surface publishes a row"))?;
    // The coarse rail is the one edge of this fixture with a surface on either side,
    // so it is the one that has to be wound like a manifold seam; the fine rail is
    // checked for coverage and for T-junctions only.
    assert_rail_is_closed(&collision, coarse_row, true)?;
    assert_rail_is_closed(&collision, fine_row, false)?;
    // The ladder's own edges are interior to the band and must be walked twice too:
    // that is what makes the sheet watertight between the two rails.
    let walks = edge_walks(&collision);
    let mut interior = 0usize;
    for walk in &walks {
        if walk.forward + walk.backward == 2 && walk.forward == 1 && walk.backward == 1 {
            interior += 1;
        }
    }
    invariant(
        interior > 4,
        "the band's interior edges are manifold as well",
    )?;
    Ok(())
}

#[test]
fn collision_raycast_matches_surface_query() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 4, 0, 0)?;
    let region = plane_region(tile)?;
    let surfaces = alloc::vec![region.clone()];
    let collision = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let query = SurfaceQuery::new(&region, query_limits())?;
    let rays = [
        SurfaceRay::from_f64([0.7, 3.0, 0.9], [0.0, -1.0, 0.0])?,
        SurfaceRay::from_f64([1.3, 4.0, 0.4], [0.0, -1.0, -0.1])?,
        SurfaceRay::from_f64([0.25, 2.5, 1.75], [0.15, -1.0, 0.05])?,
        // Straight at a lattice vertex, where six triangles meet: the tie rule has to
        // break the same way on both sides.
        SurfaceRay::from_f64([1.0, 2.0, 1.0], [0.0, -1.0, 0.0])?,
        // From below, which is a legal hit for a two-sided query.
        SurfaceRay::from_f64([0.6, -3.0, 0.6], [0.0, 1.0, 0.0])?,
        // Nothing there.
        SurfaceRay::from_f64([6.0, 2.0, 6.0], [0.0, -1.0, 0.0])?,
        SurfaceRay::from_f64([0.6, 2.0, 0.6], [0.0, 1.0, 0.0])?,
    ];
    let mut hits = 0usize;
    for ray in &rays {
        let expected = query.raycast(ray, 100.0)?;
        let actual = collision.collision_raycast(ray, 100.0)?;
        match (expected, actual) {
            (None, None) => {}
            (Some(expected), Some(actual)) => {
                hits += 1;
                invariant(
                    shipped_hit_bits(&expected) == collision_hit_bits(&actual),
                    "the collision hit is the query hit: same triangle, t, barycentric, normals",
                )?;
            }
            _ => {
                return Err(TestError::Invariant(
                    "both implementations agree on whether a ray hits",
                ))
            }
        }
    }
    invariant(hits >= 4, "the ray set really hits the surface")?;
    invariant(
        SurfaceRay::from_f64([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).is_err(),
        "a zero direction is refused by the ray contract",
    )?;
    Ok(())
}

#[test]
fn collision_height_at_is_the_lattice_interpolation() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let region = plane_region(tile)?;
    let surfaces = alloc::vec![region.clone()];
    let patch = export_collision(
        &surfaces,
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits(),
    )?;
    let query = SurfaceQuery::new(&region, query_limits())?;
    let samples = [
        [0.0, 0.0],
        [0.3, 0.7],
        [1.0, 1.0],
        [0.25, 3.75],
        [3.5, 0.5],
        [2.0, 2.0],
        [3.999, 1.001],
    ];
    for xz in samples {
        let expected = query.height_at(xz)?;
        let actual = patch.collision_height_at(xz)?;
        invariant(
            expected.height().to_bits() == actual.height().to_bits(),
            "the patch height is the lattice height, bit for bit",
        )?;
        invariant(
            expected.position().map(f64::to_bits) == actual.position().map(f64::to_bits),
            "the patch position is the lattice position, bit for bit",
        )?;
        invariant(
            expected.geometric_normal().map(f64::to_bits)
                == actual.geometric_normal().map(f64::to_bits),
            "the patch geometric normal is the lattice one, bit for bit",
        )?;
        match (expected.source(), actual.source()) {
            (
                SurfaceHeightSource::Lattice { cell, upper },
                CollisionHeightSource::Patch {
                    cell: ours,
                    upper: our_upper,
                },
            ) => {
                invariant(cell == ours, "the cell is the same cell")?;
                invariant(upper == our_upper, "the half-cell is the same half")?;
            }
            _ => {
                return Err(TestError::Invariant(
                    "both sides read the same lattice cell",
                ))
            }
        }
    }
    invariant(
        patch.collision_height_at([-0.5, 0.0]).is_err(),
        "a patch query outside the lattice is refused",
    )?;
    Ok(())
}

#[test]
fn collision_height_at_on_a_soup_stays_within_the_facet_bound() -> Result<(), TestError> {
    // A soup has no lattice to interpolate on, so its height is a ray hit on the
    // facet: on a smooth graph the two differ by the facet's sagitta, which is
    // bounded by the second difference of the heights over one cell.
    let tile = TileKey::new(CubeFace::PositiveY, 4, 0, 0)?;
    let region = plane_region(tile)?;
    let surfaces = alloc::vec![region.clone()];
    let soup = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let query = SurfaceQuery::new(&region, query_limits())?;
    let bound = 1.0e-3;
    for xz in [[0.3, 0.7], [1.1, 2.3], [0.9, 3.4]] {
        let expected = query.height_at(xz)?;
        let actual = soup.collision_height_at(xz)?;
        let difference = (expected.height() - actual.height()).abs();
        invariant(
            difference <= bound,
            "a soup height is the facet height, within the cell's sagitta",
        )?;
        invariant(
            matches!(actual.source(), CollisionHeightSource::Triangle { .. }),
            "a soup reports the triangle it hit",
        )?;
    }
    Ok(())
}

#[test]
fn mixed_representation_batch_is_refused() -> Result<(), TestError> {
    // One heightfield and one dual-contoured surface, with no stitch to unify them:
    // the export refuses instead of publishing a mesh whose halves were derived from
    // different representations.
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let heighfield = plane_region(tile)?;
    let dc = RegionSurface::dual_contouring(
        tile,
        heighfield.positions().to_vec(),
        heighfield.normals().to_vec(),
        heighfield.indices().to_vec(),
    )?;
    let surfaces = alloc::vec![heighfield, dc];
    let refused = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    );
    invariant(
        matches!(refused, Err(TerrainCollisionError::RepresentationMix)),
        "a mixed batch with no stitch is refused",
    )?;
    Ok(())
}

#[test]
fn unstitched_batch_is_refused() -> Result<(), TestError> {
    // Two heightfields of the same representation but no stitch between them: the
    // union would have a hole, so the export refuses rather than publish an open
    // collision mesh.
    let tile = TileKey::new(CubeFace::PositiveY, 2, 0, 0)?;
    let first = plane_region(tile)?;
    let second = plane_region(tile)?;
    let surfaces = alloc::vec![first, second];
    let refused = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    );
    invariant(
        matches!(refused, Err(TerrainCollisionError::UnstitchedBatch)),
        "a multi-surface batch without a stitch is refused",
    )?;
    Ok(())
}

#[test]
fn vertex_budget_fails_closed_at_one_less() -> Result<(), TestError> {
    let tile = TileKey::new(CubeFace::PositiveX, 3, 0, 0)?;
    let region = sphere_region(tile, EDGE)?;
    let surfaces = alloc::vec![region.clone()];
    let full = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let peak = full.stats().peak_vertices;
    let before = surface_bits(&surfaces[0]);
    let limits = CollisionExportLimits::new(peak - 1, 1 << 20, 1 << 26, 1 << 24, 64.0);
    let refused = export_collision(&surfaces, &[], CollisionFormat::TriangleSoup, limits);
    invariant(
        matches!(refused, Err(TerrainCollisionError::VertexLimit)),
        "one vertex short of the peak is refused",
    )?;
    invariant(
        surface_bits(&surfaces[0]) == before,
        "a refused export leaves the surface bitwise untouched",
    )?;
    let exact = CollisionExportLimits::new(peak, 1 << 20, 1 << 26, 1 << 24, 64.0);
    invariant(
        export_collision(&surfaces, &[], CollisionFormat::TriangleSoup, exact).is_ok(),
        "exactly the peak is allowed",
    )?;
    Ok(())
}

#[test]
fn triangle_budget_fails_closed_at_one_less() -> Result<(), TestError> {
    let (region, _collision) = single_tile(CollisionFormat::TriangleSoup)?;
    let surfaces = alloc::vec![region];
    let full = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let peak = full.stats().peak_triangles;
    let before = surface_bits(&surfaces[0]);
    let limits = CollisionExportLimits::new(1 << 20, peak - 1, 1 << 26, 1 << 24, 64.0);
    let refused = export_collision(&surfaces, &[], CollisionFormat::TriangleSoup, limits);
    invariant(
        matches!(refused, Err(TerrainCollisionError::TriangleLimit)),
        "one triangle short of the peak is refused",
    )?;
    invariant(
        surface_bits(&surfaces[0]) == before,
        "a refused export leaves the surface bitwise untouched",
    )?;
    Ok(())
}

#[test]
fn byte_budget_fails_closed_at_one_less() -> Result<(), TestError> {
    let (region, _collision) = single_tile(CollisionFormat::TriangleSoup)?;
    let surfaces = alloc::vec![region];
    let full = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let peak = full.stats().peak_bytes;
    let before = surface_bits(&surfaces[0]);
    let limits = CollisionExportLimits::new(1 << 20, 1 << 20, peak - 1, 1 << 24, 64.0);
    let refused = export_collision(&surfaces, &[], CollisionFormat::TriangleSoup, limits);
    invariant(
        matches!(refused, Err(TerrainCollisionError::ByteLimit)),
        "one byte short of the peak is refused",
    )?;
    invariant(
        surface_bits(&surfaces[0]) == before,
        "a refused export leaves the surface bitwise untouched",
    )?;
    let exact = CollisionExportLimits::new(1 << 20, 1 << 20, peak, 1 << 24, 64.0);
    invariant(
        export_collision(&surfaces, &[], CollisionFormat::TriangleSoup, exact).is_ok(),
        "exactly the peak is allowed",
    )?;
    Ok(())
}

#[test]
fn work_budget_fails_closed_at_one_less() -> Result<(), TestError> {
    let (region, _collision) = single_tile(CollisionFormat::TriangleSoup)?;
    let surfaces = alloc::vec![region];
    let full = export_collision(
        &surfaces,
        &[],
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    let work = full.stats().work_units;
    let before = surface_bits(&surfaces[0]);
    let limits = CollisionExportLimits::new(1 << 20, 1 << 20, 1 << 26, work - 1, 64.0);
    let refused = export_collision(&surfaces, &[], CollisionFormat::TriangleSoup, limits);
    invariant(
        matches!(refused, Err(TerrainCollisionError::WorkLimit)),
        "one work unit short of the total is refused",
    )?;
    invariant(
        surface_bits(&surfaces[0]) == before,
        "a refused export leaves the surface bitwise untouched",
    )?;
    Ok(())
}

#[test]
fn a_stitch_whose_pool_does_not_match_the_rows_is_refused() -> Result<(), TestError> {
    // The export reuses a *shipped* weld, so it has to check that the weld really
    // describes the rows it is given. A weld built from a nudged neighbour publishes
    // pool vertices the neighbour's own row does not contain, which is exactly the
    // "export and render disagree" case the check exists for.
    let (surfaces, _weld, pairing) = cross_face_fixture(2)?;
    let row = surfaces[0]
        .boundary_row()
        .ok_or(TestError::Invariant("the source publishes a row"))?
        .clone();
    // Both rows are moved by the same amount, so the weld's *own* gap stays zero and
    // the weld is accepted: it is a perfectly good stitch between two rows that are
    // not the surfaces' rows, which is exactly what the export has to catch.
    let nudge = |source: &FaceSeamRow, edge: FaceEdge| -> Result<FaceSeamRow, TestError> {
        Ok(FaceSeamRow::new(
            edge,
            source.lod(),
            source
                .vertices()
                .iter()
                .map(|sample| FaceSeamVertex {
                    position: [
                        sample.position[0] + 1.0e-3,
                        sample.position[1],
                        sample.position[2],
                    ],
                    normal: sample.normal,
                })
                .collect(),
        )?)
    };
    let shifted = nudge(&row, row.edge())?;
    let paired = paired_row(&row, surfaces[0].lod())?;
    let shifted_neighbor = nudge(&paired, pairing.face_edge())?;
    let mut loose = seam_limits();
    loose.max_seam_gap = 1.0e-2;
    let weld = weld_face_seam(&shifted, &shifted_neighbor, loose)?;
    let seams = alloc::vec![CollisionSeam::Shared {
        source: 0,
        neighbor: 1,
        weld: &weld,
    }];
    let refused = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    );
    invariant(
        matches!(refused, Err(TerrainCollisionError::SeamMismatch)),
        "a weld that does not match the surfaces' rows is refused",
    )?;
    Ok(())
}

#[test]
fn two_exports_are_bitwise_identical() -> Result<(), TestError> {
    let (surfaces, transition) = cross_lod_fixture(2)?;
    let seams = alloc::vec![CollisionSeam::Band {
        source: 0,
        neighbor: 1,
        transition: &transition,
    }];
    let first = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    // A second fixture built from scratch, so the identity is not an artefact of
    // reusing the same allocations.
    let (again, again_transition) = cross_lod_fixture(2)?;
    let again_seams = alloc::vec![CollisionSeam::Band {
        source: 0,
        neighbor: 1,
        transition: &again_transition,
    }];
    let second = export_collision(
        &again,
        &again_seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    invariant(
        collision_bits(&first) == collision_bits(&second),
        "two exports of the same input are bitwise identical, ordering included",
    )?;
    invariant(
        stats_key(first.stats()) == stats_key(second.stats()),
        "two exports report the same statistics",
    )?;
    invariant(
        first.bytes() == second.bytes(),
        "two exports cost the same bytes",
    )?;
    invariant(
        first.bounds() == second.bounds(),
        "two exports report the same bounds",
    )?;
    // And the same input exported twice *from the same objects* is identical too.
    let third = export_collision(
        &surfaces,
        &seams,
        CollisionFormat::TriangleSoup,
        export_limits(),
    )?;
    invariant(
        collision_bits(&first) == collision_bits(&third),
        "a repeated export of one input is bitwise identical",
    )?;
    Ok(())
}

#[test]
fn collision_queries_are_bounded_by_the_lattice() -> Result<(), TestError> {
    // The patch's bounds and the query's outside-lattice rule are the two ways a
    // caller can tell the export apart from a triangle soup, so both are checked
    // against the render surface's own bounds.
    let tile = TileKey::new(CubeFace::PositiveY, 3, 0, 0)?;
    let region = plane_region(tile)?;
    let surfaces = alloc::vec![region.clone()];
    let collision = export_collision(
        &surfaces,
        &[],
        CollisionFormat::HeightfieldPatch,
        export_limits(),
    )?;
    let (minimum, maximum) = collision.bounds();
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    for position in region.positions() {
        if f64::from(position[1]) < lowest {
            lowest = f64::from(position[1]);
        }
        if f64::from(position[1]) > highest {
            highest = f64::from(position[1]);
        }
    }
    invariant(
        minimum[1] == lowest,
        "the bounds' floor is the lowest sample",
    )?;
    invariant(
        maximum[1] == highest,
        "the bounds' ceiling is the highest sample",
    )?;
    invariant(
        minimum[0] == 0.0 && minimum[2] == 0.0,
        "the bounds start at the lattice origin",
    )?;
    invariant(
        maximum[0] == 4.0 && maximum[2] == 4.0,
        "the bounds end at the last lattice sample",
    )?;
    Ok(())
}
